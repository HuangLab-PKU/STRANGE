// read_mzml_mex.cpp
//
// Narrow mzML reader (v8 production speed-focused) for MATLAB MEX.
//
// Reads, for every <spectrum>, the following fields:
//   - injection time (ms), cvParam MS:1000927
//   - scan number used by this reader: mzML spectrum index + 1
//   - retention time (s), cvParam MS:1000016
//   - scan-window mass range, cvParams MS:1000501 and MS:1000500
//   - concatenated m/z and intensity arrays
//
// Output:
//   [n, inj, scanNo, rt, id1, id2, mz, intensity] = read_mzml_mex(file)
//   [n, inj, scanNo, rt, id1, id2, mz, intensity, massRange] = read_mzml_mex(file)
//   massRange is 2-by-n: column k is [configured lower m/z; configured upper m/z]
//   for spectrum k, aligned with inj/scanNo/rt. Missing limits give [NaN; NaN].
//   Multiple scan windows in one spectrum are represented by their outer bounds.
//   These are scan-window settings, never extrema of the observed m/z array.
//
// v8 production changes:
//   - Removed debug/diagnostic outputs: intensity precision and timing.
//   - Removed user-specified thread-count input; thread count is adaptive.
//
// v7 speed changes retained:
//   - C Matrix API output arrays are filled through raw double* pointers.
//   - 64-bit float binary arrays are copied with memcpy into MATLAB double arrays.
//   - base64 decode and inflate scratch buffers are reused across spectra.
//   - file is read into memory up front, then indexed/parsed in memory.
//   - speed priority over memory: this version keeps whole mzML text in RAM while parsing.
//   - parallel spectrum parsing with adaptive thread count.
//
// Requirements:
//   - MATLAB MEX C Matrix API, built with -R2018a
//   - miniz single-file source pair: miniz.c/miniz.h
//   - mzML binary arrays: no compression or zlib compression
//   - mzML binary data type: 64-bit float or 32-bit float
//   - no MS-Numpress support

#include "mex.h"
#include "matrix.h"
#include "miniz.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <atomic>
#include <mutex>
#include <vector>

namespace {

struct ReaderError : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct SpectrumSpan {
    size_t start = 0;
    size_t end = 0;              // one past </spectrum>
    size_t defaultArrayLength = 0;
    long long index0 = 0;
};

struct FileIndex {
    std::vector<SpectrumSpan> spectra;
    size_t totalPeaks = 0;
};

struct ScratchBuffers {
    std::vector<unsigned char> decoded;
    std::vector<unsigned char> inflated;
};


static bool hasToken(std::string_view s, std::string_view token) {
    return s.find(token) != std::string_view::npos;
}

static std::string toLowerCopy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
        [](unsigned char c){ return static_cast<char>(std::tolower(c)); });
    return s;
}

static std::string viewToString(std::string_view v) {
    return std::string(v.data(), v.size());
}

static std::string getAttribute(std::string_view tag, std::string_view name) {
    // Exact XML-attribute lookup for a single start/self-closing tag.
    // Avoids accidental matches inside attribute values or longer names.
    size_t p = 0;
    while (true) {
        p = tag.find(name, p);
        if (p == std::string_view::npos) return {};

        bool leftOk = (p == 0) ||
            std::isspace(static_cast<unsigned char>(tag[p - 1])) ||
            tag[p - 1] == '<';
        size_t q = p + name.size();
        while (q < tag.size() && std::isspace(static_cast<unsigned char>(tag[q]))) ++q;

        if (leftOk && q < tag.size() && tag[q] == '=') {
            ++q;
            while (q < tag.size() && std::isspace(static_cast<unsigned char>(tag[q]))) ++q;
            if (q >= tag.size()) return {};
            char quote = tag[q];
            if (quote != '"' && quote != '\'') return {};
            ++q;
            size_t stop = tag.find(quote, q);
            if (stop == std::string_view::npos) return {};
            return viewToString(tag.substr(q, stop - q));
        }

        p += name.size();
    }
}

static double parseDoubleOrNaN(const std::string& s) {
    if (s.empty()) return std::numeric_limits<double>::quiet_NaN();
    try {
        size_t pos = 0;
        double v = std::stod(s, &pos);
        (void)pos;
        return v;
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}

static long long parseLongOrDefault(const std::string& s, long long fallback) {
    if (s.empty()) return fallback;
    try {
        size_t pos = 0;
        long long v = std::stoll(s, &pos);
        (void)pos;
        return v;
    } catch (...) {
        return fallback;
    }
}

static bool isLittleEndianHost() {
    const uint16_t x = 1;
    return *reinterpret_cast<const unsigned char*>(&x) == 1;
}

static bool isSpectrumStartAt(std::string_view s, size_t p) {
    constexpr std::string_view prefix = "<spectrum";
    if (p + prefix.size() > s.size()) return false;
    if (s.compare(p, prefix.size(), prefix) != 0) return false;
    if (p + prefix.size() == s.size()) return false;
    char next = s[p + prefix.size()];
    return std::isspace(static_cast<unsigned char>(next)) || next == '>';
}

static size_t findSpectrumStart(std::string_view s, size_t from = 0) {
    size_t p = from;
    while (true) {
        p = s.find("<spectrum", p);
        if (p == std::string_view::npos) return p;
        if (isSpectrumStartAt(s, p)) return p;
        ++p;
    }
}

static std::string readWholeFile(const std::string& filePath) {
    std::ifstream in(filePath, std::ios::binary | std::ios::ate);
    if (!in) {
        throw ReaderError("Cannot open file: " + filePath);
    }

    std::ifstream::pos_type endPos = in.tellg();
    if (endPos < 0) {
        throw ReaderError("Cannot determine file size: " + filePath);
    }

    const uint64_t fileSize64 = static_cast<uint64_t>(endPos);
    if (fileSize64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        throw ReaderError("File is too large for this process address space.");
    }

    std::string data;
    data.resize(static_cast<size_t>(fileSize64));
    in.seekg(0, std::ios::beg);

    if (!data.empty()) {
        in.read(data.data(), static_cast<std::streamsize>(data.size()));
        if (static_cast<size_t>(in.gcount()) != data.size()) {
            throw ReaderError("Failed to read the complete mzML file into memory.");
        }
    }
    return data;
}

static FileIndex indexSpectra(std::string_view data) {
    FileIndex idx;
    constexpr std::string_view endTag = "</spectrum>";

    size_t pos = 0;
    size_t order = 0;
    while (true) {
        size_t start = findSpectrumStart(data, pos);
        if (start == std::string_view::npos) break;

        size_t tagEnd = data.find('>', start);
        if (tagEnd == std::string_view::npos) {
            throw ReaderError("Malformed <spectrum> start tag while indexing.");
        }
        std::string_view specTag = data.substr(start, tagEnd - start + 1);

        size_t end = data.find(endTag, tagEnd + 1);
        if (end == std::string_view::npos) {
            throw ReaderError("Malformed mzML: unterminated <spectrum> block.");
        }
        end += endTag.size();

        std::string lenText = getAttribute(specTag, "defaultArrayLength");
        if (lenText.empty()) {
            throw ReaderError("Spectrum is missing required defaultArrayLength attribute.");
        }

        long long lenLL = parseLongOrDefault(lenText, -1);
        if (lenLL < 0) {
            throw ReaderError("Invalid negative defaultArrayLength.");
        }
        size_t len = static_cast<size_t>(lenLL);

        std::string indexText = getAttribute(specTag, "index");
        long long index0 = parseLongOrDefault(indexText, static_cast<long long>(order));

        idx.spectra.push_back(SpectrumSpan{start, end, len, index0});
        idx.totalPeaks += len;

        pos = end;
        ++order;
    }

    return idx;
}

static bool findCvParamTag(std::string_view text, std::string_view accession, std::string_view& tagOut) {
    const std::string accessionStr(accession);
    size_t pos = 0;
    while (true) {
        pos = text.find("<cvParam", pos);
        if (pos == std::string_view::npos) return false;
        size_t end = text.find('>', pos);
        if (end == std::string_view::npos) return false;
        std::string_view tag = text.substr(pos, end - pos + 1);
        if (getAttribute(tag, "accession") == accessionStr) {
            tagOut = tag;
            return true;
        }
        pos = end + 1;
    }
}

static double cvValueWithUnit(std::string_view block,
                              std::string_view accession,
                              const std::string& targetUnit) {
    std::string_view tag;
    if (!findCvParamTag(block, accession, tag)) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    double value = parseDoubleOrNaN(getAttribute(tag, "value"));
    if (std::isnan(value)) return value;

    std::string unit = toLowerCopy(getAttribute(tag, "unitName"));
    std::string target = toLowerCopy(targetUnit);

    if (target == "second") {
        if (unit.find("millisecond") != std::string::npos) return value / 1000.0;
        if (unit.find("minute")      != std::string::npos) return value * 60.0;
        return value;
    }

    if (target == "millisecond") {
        if (unit.find("minute")      != std::string::npos) return value * 60000.0;
        if (unit.find("second")      != std::string::npos &&
            unit.find("millisecond") == std::string::npos) return value * 1000.0;
        return value;
    }

    return value;
}

static void readMassRangeFromScanWindow(std::string_view spectrumBlock,
                                        double& minScanWindowMz,
                                        double& maxScanWindowMz) {
    minScanWindowMz = std::numeric_limits<double>::infinity();
    maxScanWindowMz = -std::numeric_limits<double>::infinity();
    constexpr std::string_view startTag = "<scanWindow";
    constexpr std::string_view endTag = "</scanWindow>";
    size_t pos = 0;
    while (true) {
        pos = spectrumBlock.find(startTag, pos);
        if (pos == std::string_view::npos) break;
        const size_t afterName = pos + startTag.size();
        if (afterName >= spectrumBlock.size()) break;
        const char next = spectrumBlock[afterName];
        if (next != '>' && next != '/' && !std::isspace(static_cast<unsigned char>(next))) {
            pos = afterName; // Skip <scanWindowList> and longer element names.
            continue;
        }
        const size_t gt = spectrumBlock.find('>', afterName);
        if (gt == std::string_view::npos) throw ReaderError("Malformed <scanWindow> element.");
        size_t slash = gt;
        while (slash > afterName && std::isspace(static_cast<unsigned char>(spectrumBlock[slash - 1]))) --slash;
        if (slash > afterName && spectrumBlock[slash - 1] == '/') {
            pos = gt + 1;
            continue;
        }
        const size_t end = spectrumBlock.find(endTag, gt + 1);
        if (end == std::string_view::npos) throw ReaderError("Missing </scanWindow> element.");
        const std::string_view window = spectrumBlock.substr(gt + 1, end - gt - 1);
        std::string_view tag;
        if (findCvParamTag(window, "MS:1000501", tag)) {
            const double value = parseDoubleOrNaN(getAttribute(tag, "value"));
            if (std::isfinite(value)) minScanWindowMz = std::min(minScanWindowMz, value);
        }
        if (findCvParamTag(window, "MS:1000500", tag)) {
            const double value = parseDoubleOrNaN(getAttribute(tag, "value"));
            if (std::isfinite(value)) maxScanWindowMz = std::max(maxScanWindowMz, value);
        }
        pos = end + endTag.size();
    }
    if (!std::isfinite(minScanWindowMz) || !std::isfinite(maxScanWindowMz)) {
        minScanWindowMz = std::numeric_limits<double>::quiet_NaN();
        maxScanWindowMz = std::numeric_limits<double>::quiet_NaN();
    }
}

// ---- Base64 decoder -------------------------------------------------------

static int b64Value(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return static_cast<int>(c - 'A');
    if (c >= 'a' && c <= 'z') return static_cast<int>(c - 'a') + 26;
    if (c >= '0' && c <= '9') return static_cast<int>(c - '0') + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    if (c == '=') return -2;
    return -1;
}

static std::string describeByte(unsigned char c) {
    if (std::isprint(c)) {
        return std::string("'") + static_cast<char>(c) + "'";
    }
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%02X", static_cast<unsigned int>(c));
    return std::string(buf);
}

static void base64DecodeClean(std::string_view input,
                              std::vector<unsigned char>& out,
                              bool allowWhitespace) {
    // Trim leading/trailing whitespace. MSConvert normally writes one compact base64 line.
    size_t begin = 0;
    size_t end = input.size();
    while (begin < end && std::isspace(static_cast<unsigned char>(input[begin]))) ++begin;
    while (end > begin && std::isspace(static_cast<unsigned char>(input[end - 1]))) --end;

    if (begin == end) {
        out.clear();
        return;
    }

    if (!allowWhitespace) {
        const size_t len = end - begin;
        if (len % 4 != 0) {
            throw ReaderError("Invalid base64 length: " + std::to_string(len) + ".");
        }

        size_t padding = 0;
        if (input[end - 1] == '=') ++padding;
        if (len >= 2 && input[end - 2] == '=') ++padding;

        const size_t outLen = (len / 4) * 3 - padding;
        out.resize(outLen);

        size_t w = 0;
        for (size_t p = begin; p < end; p += 4) {
            int q0 = b64Value(static_cast<unsigned char>(input[p]));
            int q1 = b64Value(static_cast<unsigned char>(input[p + 1]));
            int q2 = b64Value(static_cast<unsigned char>(input[p + 2]));
            int q3 = b64Value(static_cast<unsigned char>(input[p + 3]));
            if (q0 < 0 || q1 < 0 || q2 == -1 || q3 == -1) {
                throw ReaderError("Invalid base64 character near offset " + std::to_string(p - begin) + ".");
            }
            uint32_t triple =
                (static_cast<uint32_t>(q0) << 18) |
                (static_cast<uint32_t>(q1) << 12) |
                (static_cast<uint32_t>(q2 < 0 ? 0 : q2) << 6) |
                (static_cast<uint32_t>(q3 < 0 ? 0 : q3));

            if (w < outLen) out[w++] = static_cast<unsigned char>((triple >> 16) & 0xFF);
            if (w < outLen) out[w++] = static_cast<unsigned char>((triple >> 8) & 0xFF);
            if (w < outLen) out[w++] = static_cast<unsigned char>(triple & 0xFF);
        }
        return;
    }

    // Fallback path when base64 has internal whitespace.
    size_t cleanedLen = 0;
    unsigned char last1 = 0, last2 = 0;
    for (size_t i = begin; i < end; ++i) {
        unsigned char c = static_cast<unsigned char>(input[i]);
        if (std::isspace(c)) continue;
        last2 = last1;
        last1 = c;
        ++cleanedLen;
    }
    if (cleanedLen % 4 != 0) {
        throw ReaderError("Invalid base64 length after whitespace removal: " + std::to_string(cleanedLen) + ".");
    }
    size_t padding = 0;
    if (last1 == '=') ++padding;
    if (last2 == '=') ++padding;
    out.clear();
    out.reserve((cleanedLen / 4) * 3 - padding);

    int q[4] = {0, 0, 0, 0};
    size_t qn = 0;
    size_t cleanedOffset = 0;
    for (size_t i = begin; i < end; ++i) {
        unsigned char c = static_cast<unsigned char>(input[i]);
        if (std::isspace(c)) continue;
        int v = b64Value(c);
        if (v == -1) {
            throw ReaderError("Invalid base64 character " + describeByte(c) +
                              " at cleaned-base64 offset " + std::to_string(cleanedOffset) + ".");
        }
        q[qn++] = v;
        ++cleanedOffset;
        if (qn == 4) {
            if (q[0] < 0 || q[1] < 0 || q[2] == -1 || q[3] == -1) {
                throw ReaderError("Invalid base64 padding.");
            }
            uint32_t triple =
                (static_cast<uint32_t>(q[0]) << 18) |
                (static_cast<uint32_t>(q[1]) << 12) |
                (static_cast<uint32_t>(q[2] < 0 ? 0 : q[2]) << 6) |
                (static_cast<uint32_t>(q[3] < 0 ? 0 : q[3]));
            out.push_back(static_cast<unsigned char>((triple >> 16) & 0xFF));
            if (q[2] != -2) out.push_back(static_cast<unsigned char>((triple >> 8) & 0xFF));
            if (q[3] != -2) out.push_back(static_cast<unsigned char>(triple & 0xFF));
            qn = 0;
        }
    }
}

static void base64DecodeToBuffer(std::string_view input, std::vector<unsigned char>& out) {
    // Fast path: MSConvert binary text normally contains no internal whitespace.
    bool hasInternalWhitespace = false;
    size_t begin = 0;
    size_t end = input.size();
    while (begin < end && std::isspace(static_cast<unsigned char>(input[begin]))) ++begin;
    while (end > begin && std::isspace(static_cast<unsigned char>(input[end - 1]))) --end;
    for (size_t i = begin; i < end; ++i) {
        if (std::isspace(static_cast<unsigned char>(input[i]))) {
            hasInternalWhitespace = true;
            break;
        }
    }
    base64DecodeClean(input, out, hasInternalWhitespace);
}

// ---- miniz inflate --------------------------------------------------------

static void minizInflateExpectedTo(const std::vector<unsigned char>& compressed,
                                   size_t expectedBytes,
                                   std::vector<unsigned char>& out) {
    out.resize(expectedBytes);
    if (expectedBytes == 0) return;

    mz_ulong destLen = static_cast<mz_ulong>(expectedBytes);
    int ret = mz_uncompress(out.data(),
                            &destLen,
                            compressed.data(),
                            static_cast<mz_ulong>(compressed.size()));

    if (ret != MZ_OK) {
        const char* desc = mz_error(ret);
        std::string detail = desc ? std::string(desc) : std::string("unknown error");
        throw ReaderError("miniz mz_uncompress failed. return code: " +
                          std::to_string(ret) + " (" + detail + ")");
    }
    if (static_cast<size_t>(destLen) != expectedBytes) {
        throw ReaderError("miniz uncompressed length mismatch.");
    }
}

// ---- endian-safe numeric conversion ---------------------------------------

static double readFloat64LE(const unsigned char* p) {
    uint64_t u =
        (static_cast<uint64_t>(p[0])      ) |
        (static_cast<uint64_t>(p[1]) <<  8) |
        (static_cast<uint64_t>(p[2]) << 16) |
        (static_cast<uint64_t>(p[3]) << 24) |
        (static_cast<uint64_t>(p[4]) << 32) |
        (static_cast<uint64_t>(p[5]) << 40) |
        (static_cast<uint64_t>(p[6]) << 48) |
        (static_cast<uint64_t>(p[7]) << 56);
    double d;
    std::memcpy(&d, &u, sizeof(double));
    return d;
}

static double readFloat32LEAsDouble(const unsigned char* p) {
    uint32_t u =
        (static_cast<uint32_t>(p[0])      ) |
        (static_cast<uint32_t>(p[1]) <<  8) |
        (static_cast<uint32_t>(p[2]) << 16) |
        (static_cast<uint32_t>(p[3]) << 24);
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return static_cast<double>(f);
}

// ---- mzML binary array parsing --------------------------------------------

static bool isBinaryDataArrayStartAt(std::string_view s, size_t p) {
    constexpr std::string_view prefix = "<binaryDataArray";
    if (p + prefix.size() > s.size()) return false;
    if (s.compare(p, prefix.size(), prefix) != 0) return false;
    if (p + prefix.size() == s.size()) return false;
    char next = s[p + prefix.size()];
    return std::isspace(static_cast<unsigned char>(next)) || next == '>';
}

static size_t findBinaryDataArrayStart(std::string_view s, size_t from = 0) {
    size_t p = from;
    while (true) {
        p = s.find("<binaryDataArray", p);
        if (p == std::string_view::npos) return p;
        if (isBinaryDataArrayStartAt(s, p)) return p;
        ++p;
    }
}

static bool isBinaryElementStartAt(std::string_view s, size_t p) {
    constexpr std::string_view name = "<binary";
    if (p + name.size() > s.size()) return false;
    if (s.compare(p, name.size(), name) != 0) return false;
    if (p + name.size() >= s.size()) return false;
    char next = s[p + name.size()];
    return next == '>' || next == '/' || std::isspace(static_cast<unsigned char>(next));
}

static size_t findBinaryElementStart(std::string_view s, size_t from = 0) {
    size_t p = from;
    while (true) {
        p = s.find("<binary", p);
        if (p == std::string_view::npos) return p;
        if (isBinaryElementStartAt(s, p)) return p;
        ++p;
    }
}

static std::string_view extractBinaryText(std::string_view arrayBlock) {
    size_t b0 = findBinaryElementStart(arrayBlock);
    if (b0 == std::string_view::npos) {
        throw ReaderError("binaryDataArray has no <binary> element.");
    }

    size_t gt = arrayBlock.find('>', b0);
    if (gt == std::string_view::npos) {
        throw ReaderError("Malformed <binary> element.");
    }

    size_t slash = gt;
    while (slash > b0 && std::isspace(static_cast<unsigned char>(arrayBlock[slash - 1]))) {
        --slash;
    }
    if (slash > b0 && arrayBlock[slash - 1] == '/') {
        return std::string_view{};
    }

    size_t b1 = arrayBlock.find("</binary>", gt + 1);
    if (b1 == std::string_view::npos) {
        throw ReaderError("Missing </binary> element.");
    }

    return arrayBlock.substr(gt + 1, b1 - (gt + 1));
}

static void parseNumericBinaryArrayToOutput(std::string_view arrayBlock,
                                            size_t expectedLength,
                                            double* destination,
                                            size_t destinationOffset,
                                            int& precisionOut,
                                            ScratchBuffers& scratch,
                                            bool littleEndianHost) {
    if (hasToken(arrayBlock, "MS:1002312") ||
        hasToken(arrayBlock, "MS:1002313") ||
        hasToken(arrayBlock, "MS:1002314")) {
        throw ReaderError("MS-Numpress compression is not supported by this reader.");
    }

    bool is64 = hasToken(arrayBlock, "MS:1000523");
    bool is32 = hasToken(arrayBlock, "MS:1000521");
    if (!is64 && !is32) {
        throw ReaderError("Unsupported binary precision: neither 32-bit nor 64-bit float was found.");
    }

    precisionOut = is64 ? 64 : 32;
    const size_t bytesPerValue = is64 ? 8 : 4;
    const size_t expectedBytes = expectedLength * bytesPerValue;

    bool zlibCompressed = hasToken(arrayBlock, "MS:1000574");
    bool noCompression  = hasToken(arrayBlock, "MS:1000576");
    if (!zlibCompressed && !noCompression) {
        throw ReaderError("Unsupported or missing compression term. Expected zlib or no compression.");
    }

    std::string_view encoded = extractBinaryText(arrayBlock);
    base64DecodeToBuffer(encoded, scratch.decoded);

    const unsigned char* bytes = scratch.decoded.data();
    size_t bytesSize = scratch.decoded.size();

    if (zlibCompressed) {
        minizInflateExpectedTo(scratch.decoded, expectedBytes, scratch.inflated);
        bytes = scratch.inflated.data();
        bytesSize = scratch.inflated.size();
    }

    if (bytesSize != expectedBytes) {
        throw ReaderError("Binary array length mismatch. Expected " +
                          std::to_string(expectedBytes) + " bytes, got " +
                          std::to_string(bytesSize) + " bytes.");
    }

    double* out = destination + destinationOffset;
    if (is64 && littleEndianHost) {
        // mzML float64 is little-endian; MATLAB double is native double.
        // On Windows/x64 this is a direct byte copy and much faster than per-element assignment.
        std::memcpy(out, bytes, expectedBytes);
    } else if (is64) {
        for (size_t i = 0; i < expectedLength; ++i) {
            out[i] = readFloat64LE(bytes + i * 8);
        }
    } else {
        for (size_t i = 0; i < expectedLength; ++i) {
            out[i] = readFloat32LEAsDouble(bytes + i * 4);
        }
    }
}

static void parseSpectrumArraysToOutput(std::string_view spectrumBlock,
                                        size_t expectedLength,
                                        double* mzOut,
                                        double* intensityOut,
                                        size_t peakOffset,
                                        int& mzPrecision,
                                        int& intensityPrecision,
                                        ScratchBuffers& scratch,
                                        bool littleEndianHost) {
    mzPrecision = 0;
    intensityPrecision = 0;
    bool foundMz = false;
    bool foundIntensity = false;

    size_t pos = 0;
    while (true) {
        size_t start = findBinaryDataArrayStart(spectrumBlock, pos);
        if (start == std::string_view::npos) break;

        size_t end = spectrumBlock.find("</binaryDataArray>", start);
        if (end == std::string_view::npos) {
            throw ReaderError("Malformed mzML: missing </binaryDataArray>.");
        }
        end += std::string_view("</binaryDataArray>").size();

        std::string_view arrayBlock = spectrumBlock.substr(start, end - start);
        bool isMz        = hasToken(arrayBlock, "MS:1000514");
        bool isIntensity = hasToken(arrayBlock, "MS:1000515");

        if (isMz) {
            int prec = 0;
            parseNumericBinaryArrayToOutput(arrayBlock, expectedLength,
                                            mzOut, peakOffset, prec, scratch, littleEndianHost);
            mzPrecision = prec;
            foundMz = true;
        } else if (isIntensity) {
            int prec = 0;
            parseNumericBinaryArrayToOutput(arrayBlock, expectedLength,
                                            intensityOut, peakOffset, prec, scratch, littleEndianHost);
            intensityPrecision = prec;
            foundIntensity = true;
        }

        pos = end;
    }

    if (expectedLength != 0) {
        if (!foundMz) {
            throw ReaderError("No m/z array was found in a non-empty spectrum.");
        }
        if (!foundIntensity) {
            throw ReaderError("No intensity array was found in a non-empty spectrum.");
        }
    }
}

static void checkSizeForMwSize(size_t x, const char* what) {
    if (x > static_cast<size_t>(std::numeric_limits<mwSize>::max())) {
        throw ReaderError(std::string(what) + " exceeds mwSize range.");
    }
}

static size_t chooseParseThreadCount(size_t nScan) {
    if (nScan == 0) return 1;

    unsigned int hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 4;

    // Adaptive default: use the available logical worker count, but never create
    // more workers than spectra.
    return std::max<size_t>(1, std::min<size_t>(static_cast<size_t>(hw), nScan));
}

} // namespace

void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    if (nrhs != 1) {
        mexErrMsgIdAndTxt("read_mzml_mex:usage",
            "Usage: [n, inj, scanNo, rt, id1, id2, mz, intensity, massRange] = read_mzml_mex(file).");
    }
    if (nlhs < 8 || nlhs > 9) {
        mexErrMsgIdAndTxt("read_mzml_mex:nargout",
            "Need 8 or 9 outputs: [n, inj, scanNo, rt, id1, id2, mz, intensity, massRange].");
    }
    if (!mxIsChar(prhs[0])) {
        mexErrMsgIdAndTxt("read_mzml_mex:input",
            "Input file path must be a MATLAB char vector. Use read_mzml_mex(char(path)).");
    }

    char* fileCString = mxArrayToString(prhs[0]);
    if (!fileCString) {
        mexErrMsgIdAndTxt("read_mzml_mex:input", "Failed to convert input path to C string.");
    }
    std::string filePath(fileCString);
    mxFree(fileCString);

    try {
        const std::string fileData = readWholeFile(filePath);

        std::string_view dataView(fileData.data(), fileData.size());

        FileIndex fileIndex = indexSpectra(dataView);

        const size_t nScan = fileIndex.spectra.size();
        const size_t totalPeaks = fileIndex.totalPeaks;

        checkSizeForMwSize(nScan, "nScan");
        checkSizeForMwSize(totalPeaks, "totalPeaks");

        const mwSize nScanMw = static_cast<mwSize>(nScan);
        const mwSize totalPeaksMw = static_cast<mwSize>(totalPeaks);

        plhs[0] = mxCreateDoubleScalar(static_cast<double>(nScan));
        plhs[1] = mxCreateDoubleMatrix(1, nScanMw, mxREAL);
        plhs[2] = mxCreateDoubleMatrix(1, nScanMw, mxREAL);
        plhs[3] = mxCreateDoubleMatrix(1, nScanMw, mxREAL);
        plhs[4] = mxCreateDoubleMatrix(1, nScanMw, mxREAL);
        plhs[5] = mxCreateDoubleMatrix(1, nScanMw, mxREAL);
        plhs[6] = mxCreateDoubleMatrix(1, totalPeaksMw, mxREAL);
        plhs[7] = mxCreateDoubleMatrix(1, totalPeaksMw, mxREAL);

        double* injOut       = mxGetDoubles(plhs[1]);
        double* scanNoOut    = mxGetDoubles(plhs[2]);
        double* rtOut        = mxGetDoubles(plhs[3]);
        double* id1Out       = mxGetDoubles(plhs[4]);
        double* id2Out       = mxGetDoubles(plhs[5]);
        double* mzOut        = mxGetDoubles(plhs[6]);
        double* intensityOut = mxGetDoubles(plhs[7]);

        double* massRange = nullptr;
        if (nlhs >= 9) {
            plhs[8] = mxCreateDoubleMatrix(2, nScanMw, mxREAL);
            massRange = mxGetDoubles(plhs[8]);
        }

        // Prefix offsets let each spectrum write into a disjoint peak range.
        std::vector<size_t> peakOffsets(nScan + 1, 0);
        for (size_t i = 0; i < nScan; ++i) {
            peakOffsets[i + 1] = peakOffsets[i] + fileIndex.spectra[i].defaultArrayLength;
        }

        const size_t nThreads = chooseParseThreadCount(nScan);

        std::atomic<bool> hasError(false);
        std::mutex errorMutex;
        std::string firstError;

        const bool littleEndianHost = isLittleEndianHost();

        auto worker = [&](size_t beginScan, size_t endScan) {
            ScratchBuffers scratch;

            for (size_t i = beginScan; i < endScan; ++i) {
                if (hasError.load(std::memory_order_relaxed)) break;
                try {
                    const SpectrumSpan& span = fileIndex.spectra[i];
                    std::string_view block = dataView.substr(span.start, span.end - span.start);

                    injOut[i]    = cvValueWithUnit(block, "MS:1000927", "millisecond");
                    scanNoOut[i] = static_cast<double>(span.index0 + 1);
                    rtOut[i]     = cvValueWithUnit(block, "MS:1000016", "second");

                    if (massRange) {
                        // MATLAB stores each [lower; upper] column contiguously.
                        readMassRangeFromScanWindow(block, massRange[2 * i], massRange[2 * i + 1]);
                    }

                    const size_t peakOffset = peakOffsets[i];
                    id1Out[i] = static_cast<double>(peakOffset + 1);
                    id2Out[i] = static_cast<double>(peakOffset + span.defaultArrayLength);

                    int mzPrec = 0;
                    int intPrec = 0;
                    parseSpectrumArraysToOutput(block,
                                                span.defaultArrayLength,
                                                mzOut,
                                                intensityOut,
                                                peakOffset,
                                                mzPrec,
                                                intPrec,
                                                scratch,
                                                littleEndianHost);
                    (void)mzPrec;
                    (void)intPrec;
                } catch (const std::exception& e) {
                    bool expected = false;
                    if (hasError.compare_exchange_strong(expected, true)) {
                        std::lock_guard<std::mutex> lock(errorMutex);
                        firstError = "spectrum #" + std::to_string(i + 1) + ": " + e.what();
                    }
                    break;
                } catch (...) {
                    bool expected = false;
                    if (hasError.compare_exchange_strong(expected, true)) {
                        std::lock_guard<std::mutex> lock(errorMutex);
                        firstError = "spectrum #" + std::to_string(i + 1) + ": unknown error";
                    }
                    break;
                }
            }

        };

        std::vector<std::thread> threads;
        threads.reserve(nThreads);
        const size_t chunk = (nScan + nThreads - 1) / nThreads;
        for (size_t tid = 0; tid < nThreads; ++tid) {
            const size_t beginScan = std::min(nScan, tid * chunk);
            const size_t endScan   = std::min(nScan, beginScan + chunk);
            threads.emplace_back(worker, beginScan, endScan);
        }
        for (auto& th : threads) th.join();

        if (hasError.load(std::memory_order_relaxed)) {
            throw ReaderError(firstError.empty() ? "Parallel parse failed." : firstError);
        }

    } catch (const std::exception& e) {
        mexErrMsgIdAndTxt("read_mzml_mex:failed", "read_mzml_mex failed: %s", e.what());
    }
}
