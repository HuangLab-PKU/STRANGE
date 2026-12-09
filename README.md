# STRANGE

Official data processing software package accompanying the manuscript:
> *Single-ion super-resolution native mass spectrometry enables proteoform-resolved interaction interrogation of heterogeneous glycoprotein systems* by  Tiancheng Lai, Xinyang Shao, Yanxi Zhu, Xiang Xu, Jingpeng Zhang, Haotian Wang, Albert J. R. Heck, Yanyi Huang, and Guanbo Wang.

STRANGE processes single-ion super-resolution (SR) native mass spectrometry data of intact heterogeneous proteins and protein complexes into charge-resolved and isotopologue-resolved mass distributions. Within this workflow, charge detection mass spectrometry (CDMS) signals are used solely to select analyte subpopulation of interest, filter out interferant signals and prevent FFT harmonic interference, rather than for final mass determination.

Depending on analytical objectives, the software operates in two modes:
- **Rapid Profiling Mode (`FFT Mode`, `STRANGE_FFT.m`):** Deconvolves ROI-filtered super-resolution *m/z* histograms via sliding-window Fast Fourier Transform (FFT), yielding charge-resolved proteoform mass profiles at $R_{m,\text{FFT}} \approx w \times z$ Da resolution (~10–20 Da) within minutes.
- **Isotopologue-Resolving Mode (`FFT–MLR Mode`, `STRANGE_MLR_calc.m` & `STRANGE_MLR_reconv.m`):** Refines FFT results via GPU-accelerated non-negative least-squares Multivariate Linear Regression (MLR) of component-specific isotopic patterns, achieving sub-Dalton isotopologue resolution (<0.4 ppm mass precision).

---

## 1. Directory Structure

```text
STRANGE_v1.0.0/
├── CITATION.cff                     # Machine-readable citation metadata
├── LICENSE                          # PolyForm Noncommercial License 1.0.0
├── README.md                        # Quick-start guide and system requirements (this file)
├── STRANGE_Software_Manual.pdf      # Detailed user guide & parameter reference
├── THIRD_PARTY_NOTICES.txt          # Third-party software attributions and license summary
├── bin/                             # Executable MATLAB scripts (.m) and pre-compiled Windows x64 binaries
│   ├── STRANGE_FFT.m                # Main script for preprocessing, 3D CDMS ROI filtering, and FFT mode
│   ├── STRANGE_MLR_calc.m           # Main script for windowed GPU MLR fitting (with CPU fallback block)
│   ├── STRANGE_MLR_reconv.m         # Main script for isotopologue reconstruction and window stitching
│   ├── CDMS_pre_process.m           # Single-ion preprocessing function calling read_mzml_mex.mexw64
│   ├── read_mzml_mex.mexw64         # Compiled 64-bit C++ mzML reader plugin (statically incorporating miniz)
│   ├── Deconv_iso.exe               # Standalone CUDA 12.4 GPU-accelerated NNLS solver
│   ├── cublas64_12.dll              # NVIDIA CUDA 12.4 BLAS runtime library (omitted in lightweight archive)
│   ├── cublasLt64_12.dll            # NVIDIA CUDA 12.4 lightweight BLAS library (omitted in lightweight archive)
│   ├── cufft64_11.dll               # NVIDIA CUDA 12.4 FFT runtime library (omitted in lightweight archive)
│   ├── cusolver64_11.dll            # NVIDIA CUDA 12.4 linear solver library (omitted in lightweight archive)
│   ├── cusparse64_12.dll            # NVIDIA CUDA 12.4 sparse matrix library (omitted in lightweight archive)
│   ├── nvJitLink_120_0.dll          # NVIDIA CUDA 12.4 JIT linker library (omitted in lightweight archive)
│   ├── msvcp140.dll                 # Microsoft VC++ x64 standard library runtime (v14.51.36247.0)
│   ├── vcruntime140.dll             # Microsoft VC++ x64 C/C++ runtime (v14.51.36247.0)
│   └── vcruntime140_1.dll           # Microsoft VC++ x64 exception-handling runtime (v14.51.36247.0)
├── demo_data/                       # Ready-to-run demonstration input files (human AGP + 5 eq. warfarin)
│   ├── AGP+5warfarin.mzML           # Example centroided 64-bit single-ion super-resolution mzML dataset
│   └── roi.mat                      # Pre-saved polygon ROI definition ('roi' variable) for STRANGE_FFT.m
├── expected_output/                 # Reference figures (.fig) and pre-computed MLR results for demo_data
│   ├── FFT/                         # Reference MATLAB figures from STRANGE_FFT.m (Sections 2–8)
│   │   ├── Section2_CDMS_3D.fig
│   │   ├── Section3_SR_mz.fig
│   │   ├── Section4_CDMS_mass.fig
│   │   ├── Section5_FFT_3D.fig
│   │   ├── Section6_FFT_mass.fig
│   │   ├── Section7_FFT_mass_ensemble.fig
│   │   └── Section8_FFT_mz.fig
│   ├── MLR/                         # Pre-computed per-window GPU MLR outputs (fit_range = 123:38:1453)
│   │   └── res123.txt ... res1453.txt   # 36 window result files (res<offset>.txt)
│   └── MLR_reconv/                  # Reference MATLAB figures from STRANGE_MLR_reconv.m (charges 8+ to 12+)
│       ├── mass_seg_8.fig ... mass_seg_12.fig   # Charge-specific un-stitched per-window overlaid mass distribution plots
│       └── mz_8.fig ... mz_12.fig               # Charge-specific isotopologue-resolved m/z distribution plots
├── licenses/                        # Full license texts and version metadata for third-party components
│   ├── CUDA-component-versions.json # Exact version manifest for CUDA 12.4.0 SDK components
│   ├── Microsoft-runtime-notice.txt # Redistribution notice for Microsoft VC++ x64 Runtime (14.51.36247.0)
│   ├── miniz-3.1.1.txt              # MIT License for miniz 3.1.1
│   └── NVIDIA-CUDA-12.4-EULA.txt    # NVIDIA CUDA Toolkit 12.4 End User License Agreement
└── src/                             # C++ and CUDA source code for compiled binaries
    ├── kernel.cu                    # CUDA C++ source code for Deconv_iso.exe
    ├── read_mzml_mex.cpp            # C++ MEX source code for read_mzml_mex.mexw64
    ├── miniz.c                      # miniz 3.1.1 lossless decompression implementation
    └── miniz.h                      # miniz 3.1.1 header file
```

---

## 2. System Requirements

### Operating System & Software
- **Operating System:** 64-bit Windows 10 or Windows 11.
- **Raw Data Converter:** ProteoWizard **MSConvert** (for converting Thermo `.raw` files to 64-bit centroided `mzML` format).
- **MATLAB:** MathWorks MATLAB (tested on **R2024b**; newer releases theoretically compatible).
- **Required MATLAB Toolboxes:**
  - `Image Processing Toolbox`
  - `Statistics and Machine Learning Toolbox`
  - *(Note: MATLAB `Parallel Computing Toolbox` is **not** required, as GPU acceleration is executed via the standalone `Deconv_iso.exe` binary.)*

### Hardware & Runtime Dependencies
- **Rapid Profiling / FFT Mode (`STRANGE_FFT.m`):**
  - Standard desktop computer (≥16 GB system RAM recommended).
- **Isotopologue-Resolving / FFT–MLR Mode (`STRANGE_MLR_calc.m` & `STRANGE_MLR_reconv.m`):**
  - **Dedicated NVIDIA GPU:** ≥8 GB VRAM, 2nd-generation Maxwell architecture or newer (Compute Capability ≥5.2, e.g., GTX TITAN X Maxwell or newer GTX/RTX series).
  - **NVIDIA CUDA Runtime:** Tested on **CUDA 12.4** (`cublas64_12.dll`, `cublasLt64_12.dll`, `cufft64_11.dll`, `cusolver64_11.dll`, `cusparse64_12.dll`, `nvJitLink_120_0.dll`; `cudart` is statically linked).
  - **Microsoft Visual C++ x64 Runtime:** Tested on **`v14.51.36247.0`** (`msvcp140.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`).

---

## 3. Installation Guide

1. **Extract Archive:** Unzip `STRANGE_v1.0.0.zip` to a local folder on 64-bit Windows. No compilation is required (`read_mzml_mex.mexw64` and `Deconv_iso.exe` are pre-compiled).
2. **Verify CUDA Runtime DLLs (for FFT–MLR Mode):**
   - If you downloaded the full archive, all 9 required runtime DLLs (6 CUDA 12.4 DLLs + 3 MSVC v14.51 DLLs) are already placed inside `bin/`.
   - If you downloaded the lightweight archive (which bundles only the 3 MSVC runtime DLLs in `bin/` and omits large CUDA DLLs due to file-size limits), ensure **NVIDIA CUDA Runtime 12.4** is installed system-wide on your Windows `PATH` (or copy the 6 CUDA 12.4 DLLs from the full archive into `bin/`).
3. **Set Working Directory in MATLAB:** Launch MATLAB and set the **`bin/`** folder as the **Current Folder** (all `.m` scripts and compiled binaries are co-located in `bin/`).

**Typical Install Time on a Standard Desktop Computer:**
- **STRANGE package itself:** **< 1 minute** (unzip and open `bin/` in MATLAB, assuming prerequisite environments are already installed).
- **Prerequisite environments (if installing from scratch):** ~20–40 minutes for MATLAB R2024b and the two toolboxes, plus ~10–15 minutes for ProteoWizard MSConvert, NVIDIA CUDA Runtime 12.4, and Microsoft Visual C++ x64 Runtime.

---

## 4. Demo & Expected Runtime

A ready-to-run demonstration dataset (**`AGP+5warfarin.mzML`**, matching the default parameters pre-filled in the scripts) is provided in `demo_data/`, with pre-computed MLR window outputs and reference MATLAB `.fig` figures organized in `expected_output/`.

1. **Run FFT Mode (`STRANGE_FFT.m`):**
   - Set `bin/` as the Current Folder in MATLAB and open `STRANGE_FFT.m`.
   - In Section 1, set `file_path = '..\demo_data\AGP+5warfarin.mzML';` and run Sections 1–2 via **Run Section (`Ctrl+Enter`)**.
   - In Section 3, load the pre-saved ROI by running `load('..\demo_data\roi.mat');` in the Command Window and commenting out `roi=drawpolygon;` (or draw a polygon ROI interactively on the 3D CDMS map, keeping $z_{\max}/z_{\min} < 2$ at every *m/z*), then run Sections 3–8 sequentially.
   - **Verify FFT Outputs:** Compare the resulting plots from Sections 2–8 against `expected_output/FFT/Section2_CDMS_3D.fig` through `Section8_FFT_mz.fig`.
2. **Run MLR Fitting (`STRANGE_MLR_calc.m`):**
   - **Without clearing workspace variables** (`do NOT run clear`), open `STRANGE_MLR_calc.m`.
   - For a quick single-window GPU test, set `fit_range = 921;` (a single 40-*m/z* window covering *m/z* 3921–3961) and run Sections 1–2. Upon completion, `res921.txt` is written to disk and can be verified against `expected_output/MLR/res921.txt`.
3. **Run Isotopologue Reconstruction & Stitching (`STRANGE_MLR_reconv.m`):**
   - To inspect the full stitched isotopologue-resolved spectra across all 36 windows (`fit_range = 123:38:1453`) immediately without waiting for full-spectrum MLR fitting, add the pre-computed MLR output folder to the MATLAB Path (`addpath('..\expected_output\MLR');` or set `expected_output/MLR/` as the Current Folder) and run `STRANGE_MLR_reconv.m` (Sections 1–3).
   - **Verify MLR Outputs:** Compare the generated charge-specific isotopologue-resolved *m/z* spectra and mass distributions (for charge states 8+ to 12+) against `mz_8.fig`–`mz_12.fig` and `mass_seg_8.fig`–`mass_seg_12.fig` in `expected_output/MLR_reconv/`.

**Expected Runtime on a Standard Desktop Computer (e.g., consumer GPU with ≥8 GB VRAM):**
- `STRANGE_FFT.m` (Sections 1–8): **~3–5 minutes** (`2–5 min` for `mzML` import & preprocessing; `< 1 min` each for 3D CDMS-map, ROI histogram binning, and sliding-window FFT deconvolution).
- `STRANGE_MLR_calc.m`: **~10–30 minutes per 40-*m/z* window** on GPU (~several to >10 hours for all 36 windows). *(Note: A native MATLAB CPU fallback via `lsqnonneg` is commented out at the bottom of `STRANGE_MLR_calc.m` for numerical verification, but takes >10 hours and tens of GB of RAM per 40-m/z window—use strictly for narrow-window tests.)*
- `STRANGE_MLR_reconv.m` (reconstruction & multi-window stitching): **< 1 minute**.

---

## 5. Instructions for Use on Custom Data

### Step 1: Convert Raw Files via MSConvert (10–20 min)
Convert raw single-ion `.raw` files to centroided **64-bit `mzML`** format in MSConvert:
- **Filters:** Enable `Peak Picking` (`Vendor` algorithm recommended, though other centroiding algorithms are compatible).
- **Options:** Output format = `mzML`; Binary encoding precision = **`64-bit`**; check `Write index` and `Use zlib compression`; **leave unchecked** `Package in gzip` and all `Numpress` options.

### Step 2: Configure Parameters & Run Section-by-Section
Execute `STRANGE_FFT.m` $\rightarrow$ (optional) `STRANGE_MLR_calc.m` (without clearing workspace) $\rightarrow$ `STRANGE_MLR_reconv.m`. Full parameter descriptions are provided in `STRANGE_Software_Manual.docx` and inline script comments:

| Script & Variable | Example  | Description & Tuning Guideline |
| :--- | :--- | :--- |
| `mz_min` / `mz_max` (`FFT` Sec. 1) | `3000` / `4500` | Imported *m/z* bounds (Th); set to the MS acquisition scan range or narrow as needed (`mz_min` also serves as the zero-offset reference for MLR). |
| `int_min` / `int_max` (`FFT` Sec. 1) | `40` / `300` | Per-scan injection-time (IT)-normalized single-ion signal intensity filter bounds. |
| `times_FWHM` / `MSresolution` (`FFT` Sec. 1) | `2` / `200000` | FWHM-fold criterion for transient fragmentation signal filtering and orbitrap resolution (`@ m/z 400`). |
| `cal_k` / `cal_b` (`FFT` Sec. 2) | `10.596` / `21.742` | Linear intensity-to-charge coefficients (`intensity = z*cal_k - cal_b`). Affects **only** CDMS plots, not STRANGE results (`cal_k = 1, cal_b = 0` plots raw intensity). |
| `resolution` (`FFT` Sec. 3) | `2000` | Histogram bins per 1 *m/z* (`2000` = `0.0005 m/z` bin width; rarely modified). |
| `STFT_dmz` / `STFT_step` (`FFT` Sec. 5) | `1` / `1` (or `0.1`) | Sliding FFT window width $w$ (`1–16` Th; avoid `≥32`) and step size (`≤ STFT_dmz`, e.g., `0.1` or `1` Th for `w = 1`, `1` Th for `w = 4–16`). |
| `res_mz` / `sigma_iso` (`MLR` Sec. 1–2) | `0.003` / `0.004` | Gaussian pre-smoothing SD (`≈ 0.7 * sigma_iso`) and calibrated single-isotopic peak SD ($\sigma_{\text{iso}} = \text{FWHM}/2.3548$, in Th). |
| `mz_lr_charge` (`MLR` Sec. 2) | `5×2` matrix | Active `[lower, upper]` *m/z* offsets **relative to `mz_min`** (`actual_mz - mz_min`) for each charge state from `charge_min` to `charge_max`. |
| `fit_length` / `fit_range` (`MLR` Sec. 2) | `40` / `123:38:1453` | Window width (`40` Th) and starting offsets relative to `mz_min` (step `38` leaves `2` Th overlap). Outputs are saved as `res<offset>.txt` (e.g., `res123.txt`, `res161.txt`). |
| `mass_chain` / `Carbon_chain` (`MLR` Sec. 2) | `21588` / `967` | Average molecular mass (Da) and carbon atom count of the **unmodified (glycan-free) polypeptide backbone**. |

---

## 6. License and Third-Party Notices

- **License:** Original STRANGE source code, MATLAB scripts, and compiled STRANGE binaries are licensed under the **PolyForm Noncommercial License 1.0.0** (see [`LICENSE`](./LICENSE) or <https://polyformproject.org/licenses/noncommercial/1.0.0>), permitting use, modification, and redistribution for noncommercial purposes (including academic research, educational institutions, public research organizations, and peer-review evaluation). Commercial use requires a separate commercial license from the authors.
  > `Required Notice: Copyright (c) 2026 [Peking University]. All rights reserved.`
- **Third-Party Notices:** Third-party software and runtime libraries incorporated into or distributed alongside STRANGE are **not** licensed under the PolyForm Noncommercial License 1.0.0 and remain governed exclusively by their respective owners' license terms: `read_mzml_mex.mexw64` statically incorporates **miniz 3.1.1** (MIT License, [`licenses/miniz-3.1.1.txt`](./licenses/miniz-3.1.1.txt)); GPU and runtime execution interact with **NVIDIA CUDA 12.4 Runtime** libraries ([`licenses/NVIDIA-CUDA-12.4-EULA.txt`](./licenses/NVIDIA-CUDA-12.4-EULA.txt), [`licenses/CUDA-component-versions.json`](./licenses/CUDA-component-versions.json)) and **Microsoft Visual C++ x64 Runtime 14.51.36247.0** ([`licenses/Microsoft-runtime-notice.txt`](./licenses/Microsoft-runtime-notice.txt)). See [`THIRD_PARTY_NOTICES.txt`](./THIRD_PARTY_NOTICES.txt) for full details.
