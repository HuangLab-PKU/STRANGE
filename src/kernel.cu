#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include "cufft.h"
#include "cusparse.h"
#include "cusolverSp.h"
#include "cublas_v2.h"
#include <thrust/device_vector.h>
#include <thrust/extrema.h>
#include <thrust/scan.h>
#include <thrust/find.h>
#include <thrust/remove.h>
#include <thrust/set_operations.h>
#include <thrust/fill.h>


#include "stdio.h"
#include "malloc.h"
#include "iostream"
#include "fstream"

#include <chrono>

#define conv_core_threshold 0.01
//4 charges, CD44 result, 2x for  
#define max_nnz 20000000
#define max_CP_T_CP_nnz 6000000
#define max_buffersize1 300000000
#define max_buffersize2 250000000
#define max_buffersize3 5500000000
#define max_buffersize4 600000
#define max_buffersize5 40000000

struct greater_then_zero
{
	__host__ __device__ bool operator()(double x)
	{
		return x > 0;
	}
};

struct not_less_then_zero
{
	__host__ __device__ bool operator()(double x)
	{
		return x >= 0;
	}
};

__global__ void init_idx_zero(int* idx_zero, const int n)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < n)
	{
		idx_zero[idx] = idx;
	}
}

__global__ void init_idx_positive(int* idx_positive, const int n)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if ((idx < n) && (idx > 0))
	{
		idx_positive[idx] = n;
	}
	else if (idx == 0)
	{
		idx_positive[idx] = -1;
	}
}

__global__ void times_complex(cuDoubleComplex* a, cuDoubleComplex* b, cuDoubleComplex* c, const int n)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < n)
	{
		c[idx] = cuCmul(a[idx], b[idx]);
	}
}

__global__ void cal_wz(double* w, double* wz, int* idx_zero, int idx_zero_count)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < idx_zero_count) {
		wz[idx] = w[idx_zero[idx]];
	}
}

__global__ void cal_idx_max_wz(int* idx_zero, int idx_max, int* idx_max_dev, double* max_wz_dev, double* wz)
{
	idx_max_dev[0] = idx_zero[idx_max - 1];
	max_wz_dev[0] = wz[idx_max - 1];
}

__global__ void cal_idx_positive(int* idx_positive, int* idx_positive_temp, int* idx_max_wz_dev, int* matCP_T_csrRowOffsets, int* matCP_T_csrRowOffsets_temp, int* conv_matrix_Sp_idx_start_dev, int* conv_matrix_Sp_idx_end_dev, int count)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < count)
	{
		if (idx_positive[idx] < idx_max_wz_dev[0])
		{
			idx_positive_temp[idx] = idx_positive[idx];
			matCP_T_csrRowOffsets_temp[idx] = matCP_T_csrRowOffsets[idx];
			if ((idx_positive[idx + 1] > idx_max_wz_dev[0]))
			{
				idx_positive_temp[idx + 1] = idx_max_wz_dev[0];
				matCP_T_csrRowOffsets_temp[idx + 1] = matCP_T_csrRowOffsets[idx] + 1 + conv_matrix_Sp_idx_end_dev[idx_max_wz_dev[0]] - conv_matrix_Sp_idx_start_dev[idx_max_wz_dev[0]];
			}
		}
		else
		{
			idx_positive_temp[idx + 1] = idx_positive[idx];
			matCP_T_csrRowOffsets_temp[idx + 1] = matCP_T_csrRowOffsets[idx] + 1 + conv_matrix_Sp_idx_end_dev[idx_max_wz_dev[0]] - conv_matrix_Sp_idx_start_dev[idx_max_wz_dev[0]];
		}
	}
}

__global__ void cal_idx_zero(int* idx_zero, int* idx_zero_temp, int* idx_max_wz_dev, int count)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < count)
	{
		if (idx_zero[idx] < idx_max_wz_dev[0])
		{
			idx_zero_temp[idx] = idx_zero[idx];
		}
		else if (idx_zero[idx] > idx_max_wz_dev[0])
		{
			idx_zero_temp[idx - 1] = idx_zero[idx];
		}
	}
}

__global__ void cal_matCP_T(int* matCP_T_csrRowOffsets, int* matCP_T_csrColInd, double* matCP_T_csrValues, int* conv_matrix_Sp_idx_start_dev, int* conv_matrix_Sp_idx_end_dev, int* idx_positive, double* conv_core_Sp_dev, int* conv_core_Sp_idx_dev, int* conv_matrix_offset_dev)
{
	int idx = blockIdx.y * blockDim.x + threadIdx.x;
	int idx0 = idx_positive[blockIdx.x + 1];
	int idx1 = conv_matrix_Sp_idx_start_dev[idx0] + idx;
	int idx2 = matCP_T_csrRowOffsets[blockIdx.x] + idx;
	if (idx1 <= conv_matrix_Sp_idx_end_dev[idx0])
	{
		matCP_T_csrValues[idx2] = conv_core_Sp_dev[idx1];
		matCP_T_csrColInd[idx2] = conv_core_Sp_idx_dev[idx1] + conv_matrix_offset_dev[idx0];
	}
}

__global__ void cal_result(int* idx_positive, double* CP_T_spectrum, double* result_dev, int n)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < n)
	{
		result_dev[idx_positive[idx + 1]] = CP_T_spectrum[idx];
	}
}

__global__ void cal_alpha_Q(double* result_dev, double* CP_T_spectrum, double* alpha_Q, int* idx_positive, int* idx_Q, int Q_count)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < Q_count)
	{
		alpha_Q[idx] = result_dev[idx_positive[idx_Q[idx] + 1]] / (result_dev[idx_positive[idx_Q[idx] + 1]] - CP_T_spectrum[idx_Q[idx]]);
	}
}

__global__ void recalc_result(double* result_dev, double* CP_T_spectrum, double* alpha_Q_min, int* idx_positive, int n, double tol)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < n)
	{
		CP_T_spectrum[idx] = fabs(result_dev[idx_positive[idx + 1]] + alpha_Q_min[0] * (CP_T_spectrum[idx] - result_dev[idx_positive[idx + 1]])) - tol;
	}
}

__global__ void cal_idx_new_Z(int* idx_new_Z, int* idx_positive, double* result_dev, int n)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < n)
	{
		idx_new_Z[idx] = idx_positive[idx_new_Z[idx] + 1];
		result_dev[idx_new_Z[idx]] = 0;
	}
}

__global__ void recal_matCP_T_csrRowOffsets(int* matCP_T_csrRowOffsets, int* idx_positive, int* conv_matrix_Sp_idx_start_dev, int* conv_matrix_Sp_idx_end_dev, int n)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x + 1;
	if (idx < n + 1)
	{
		matCP_T_csrRowOffsets[idx] = 1 + conv_matrix_Sp_idx_end_dev[idx_positive[idx]] - conv_matrix_Sp_idx_start_dev[idx_positive[idx]];
	}
}


int get_fft_size(int x) {
	/***************************
	256	135	0.52734375
	16	9	0.5625
	128	75	0.5859375
	8	5	0.625
	128	81	0.6328125
	64	45	0.703125
	4	3	0.75
	32	25	0.78125
	32	27	0.84375
	256	225	0.87890625
	********************/
	int temp1;
	double temp2;
	temp1 = ceil(log2(x));
	temp1 = 1 << temp1;
	temp2 = 1.0 * x / temp1;
	if (temp2 < 135.0 / 256)
	{
		return(temp1 / 256 * 135);
	}
	else if (temp2 < 9.0 / 16)
	{
		return(temp1 / 16 * 9);
	}
	else if (temp2 < 75.0 / 128)
	{
		return(temp1 / 128 * 75);
	}
	else if (temp2 < 5.0 / 8)
	{
		return(temp1 / 8 * 5);
	}
	else if (temp2 < 81.0 / 128)
	{
		return(temp1 / 128 * 81);
	}
	else if (temp2 < 45.0 / 64)
	{
		return(temp1 / 64 * 45);
	}
	else if (temp2 < 3.0 / 4)
	{
		return(temp1 / 4 * 3);
	}
	else if (temp2 < 25.0 / 32)
	{
		return(temp1 / 32 * 25);
	}
	else if (temp2 < 27.0 / 32)
	{
		return(temp1 / 32 * 27);
	}
	else if (temp2 < 225.0 / 256)
	{
		return(temp1 / 256 * 225);
	}
	else
	{
		return(temp1);
	}
}



void deconv(int n_conv_core, int* length_conv_core, double* conv_core, int length_spectrum, double* spectrum, double* result) {
	auto timestart = std::chrono::system_clock::now();
	cudaError_t cudaStatus;
	cufftResult_t cufft_res;
	cublasStatus_t cublas_res;
	cublasHandle_t cublas_handle;
	cusparseStatus_t cusparse_res;
	cusparseHandle_t cusparse_handle;
	cusolverStatus_t cusolver_res;
	cusolverSpHandle_t cusolverSp_handle;

	// Choose which GPU to run on, change this on a multi-GPU system.
	cudaStatus = cudaSetDevice(0);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaSetDevice failed!  Do you have a CUDA-capable GPU installed?");
	}
	cublas_res = cublasCreate(&cublas_handle);
	if (cublas_res != CUBLAS_STATUS_SUCCESS) {
		fprintf(stderr, "cublasCreate failed!");
	}
	cusparse_res = cusparseCreate(&cusparse_handle);
	if (cusparse_res != CUSPARSE_STATUS_SUCCESS)
	{
		fprintf(stderr, "cusparseCreate failed!");
	}
	cusolver_res = cusolverSpCreate(&cusolverSp_handle);
	if (cusolver_res != CUSOLVER_STATUS_SUCCESS)
	{
		fprintf(stderr, "cusolverSpCreate failed!");
	}
	/****
	* length_conv_core[0]=0
	* conv_core[length_conv_core[0]:length_conv_core[1]-1]
	* conv_core[length_conv_core[1]:length_conv_core[2]-1]
	* ......
	* conv_core[length_conv_core[n_conv_core-1]:length_conv_core[n_conv_core]-1]
	****/

	double* conv_core_Sp, * conv_core_Sp_dev, * conv_core_inv;
	double norm_1_conv_core = 0;
	int* conv_core_Sp_idx, * conv_core_Sp_idx_dev, * length_conv_core_Sp, * conv_matrix_Sp_idx_start, * conv_matrix_Sp_idx_end, * conv_matrix_Sp_idx_start_dev, * conv_matrix_Sp_idx_end_dev, * conv_matrix_offset, * conv_matrix_offset_dev;
	int max_length_conv_core_Sp;
	int n_result = length_spectrum * n_conv_core;
	conv_core_Sp = (double*)malloc(sizeof(double) * (length_conv_core[n_conv_core]));
	conv_core_inv = (double*)malloc(sizeof(double) * (length_conv_core[n_conv_core]));
	conv_core_Sp_idx = (int*)malloc(sizeof(int) * (length_conv_core[n_conv_core]));
	length_conv_core_Sp = (int*)malloc(sizeof(int) * (n_conv_core + 1));
	length_conv_core_Sp[0] = 0;
	conv_matrix_Sp_idx_start = (int*)malloc(sizeof(int) * n_result);
	conv_matrix_Sp_idx_end = (int*)malloc(sizeof(int) * n_result);
	conv_matrix_offset = (int*)malloc(sizeof(int) * n_result);
	max_length_conv_core_Sp = 0;
	for (int i = 1; i <= n_conv_core; i++)		//1:n_conv_core
	{
		int k = 0;
		int temp = length_conv_core[i - 1] + length_conv_core[i] - 1;
		double sum = 0;
		for (int j = length_conv_core[i - 1]; j < length_conv_core[i]; j++) 		//length_conv_core[i-1]:length_conv_core[i]-1
		{
			if (conv_core[j] > conv_core_threshold)
			{
				conv_core_inv[temp - j] = conv_core[j];
				int temp = length_conv_core[i - 1] + k;
				conv_core_Sp[temp] = conv_core[j];
				conv_core_Sp_idx[temp] = j - length_conv_core[i - 1];
				k++;
				sum = sum + conv_core[j];
			}
			else {
				conv_core_inv[temp - j] = 0;
				conv_core[j] = 0;
			}
		}
		if (sum > norm_1_conv_core)
		{
			norm_1_conv_core = sum;
		}
		length_conv_core_Sp[i] = k - 1;
		if (length_conv_core_Sp[i] > max_length_conv_core_Sp)
		{
			max_length_conv_core_Sp = length_conv_core_Sp[i];
		}
	}
	max_length_conv_core_Sp++;
	for (int i = 0; i < n_conv_core; i++)
	{
		int idx1 = length_conv_core[i];
		int len = (length_conv_core[i + 1] - length_conv_core[i]);
		while (conv_core_Sp_idx[idx1] <= (len / 2))
		{
			idx1++;
		}
		int idx2 = length_conv_core[i] + length_conv_core_Sp[i + 1];
		while (conv_core_Sp_idx[idx2] >= (len / 2))
		{
			idx2--;
		}
		for (int j = i * length_spectrum; j < (len / 2) + 1 + i * length_spectrum; j++)
		{
			if (idx1 > length_conv_core[i])
			{
				if (((len / 2) + i * length_spectrum - j) == conv_core_Sp_idx[idx1 - 1])
				{
					idx1--;
				}
			}
			conv_matrix_Sp_idx_start[j] = idx1;
			conv_matrix_Sp_idx_end[j] = length_conv_core[i] + length_conv_core_Sp[i + 1];
		}
		for (int j = (len / 2) + 1 + i * length_spectrum; j < (i + 1) * length_spectrum - (len + 1) / 2; j++)
		{
			conv_matrix_Sp_idx_start[j] = length_conv_core[i];
			conv_matrix_Sp_idx_end[j] = length_conv_core[i] + length_conv_core_Sp[i + 1];
		}
		for (int j = (i + 1) * length_spectrum - 1; j >= (i + 1) * length_spectrum - (len + 1) / 2; j--)
		{
			if (idx2 < length_conv_core[i] + length_conv_core_Sp[i + 1])
			{
				if (((i + 1) * length_spectrum - j + (len / 2) - 1) == conv_core_Sp_idx[idx2 + 1])
				{
					idx2++;
				}
			}
			conv_matrix_Sp_idx_start[j] = length_conv_core[i];
			conv_matrix_Sp_idx_end[j] = idx2;
		}
		for (int j = 0; j < length_spectrum; j++)
		{
			conv_matrix_offset[i * length_spectrum + j] = j - len / 2;
		}
	}

	cudaStatus = cudaMalloc((void**)&conv_matrix_Sp_idx_start_dev, sizeof(int) * n_result);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc conv_matrix_Sp_idx_start_dev failed!");
	}
	cudaStatus = cudaMalloc((void**)&conv_matrix_Sp_idx_end_dev, sizeof(int) * n_result);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc conv_matrix_Sp_idx_end_dev failed!");
	}
	cudaStatus = cudaMalloc((void**)&conv_matrix_offset_dev, sizeof(int) * n_result);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc conv_matrix_offset_dev failed!");
	}
	cudaStatus = cudaMalloc((void**)&conv_core_Sp_dev, sizeof(double) * length_conv_core[n_conv_core]);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc conv_core_Sp_dev failed!");
	}
	cudaStatus = cudaMalloc((void**)&conv_core_Sp_idx_dev, sizeof(int) * length_conv_core[n_conv_core]);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc conv_core_Sp_idx_dev failed!");
	}

	cudaStatus = cudaMemcpy(conv_matrix_Sp_idx_start_dev, conv_matrix_Sp_idx_start, sizeof(int) * n_result, cudaMemcpyHostToDevice);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemcpy spectrum_dev failed!");
	}
	cudaStatus = cudaMemcpy(conv_matrix_Sp_idx_end_dev, conv_matrix_Sp_idx_end, sizeof(int) * n_result, cudaMemcpyHostToDevice);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemcpy spectrum_dev failed!");
	}
	cudaStatus = cudaMemcpy(conv_matrix_offset_dev, conv_matrix_offset, sizeof(int) * n_result, cudaMemcpyHostToDevice);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemcpy conv_matrix_offset_dev failed!");
	}
	cudaStatus = cudaMemcpy(conv_core_Sp_dev, conv_core_Sp, sizeof(double) * length_conv_core[n_conv_core], cudaMemcpyHostToDevice);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemcpy conv_core_Sp_dev failed!");
	}
	cudaStatus = cudaMemcpy(conv_core_Sp_idx_dev, conv_core_Sp_idx, sizeof(int) * length_conv_core[n_conv_core], cudaMemcpyHostToDevice);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemcpy conv_core_Sp_idx_dev failed!");
	}
	int length_fft;
	length_fft = 0;
	for (int i = 1; i <= n_conv_core; i++)
	{
		int temp = length_conv_core[i] - length_conv_core[i - 1];
		if (length_fft < temp)
		{
			length_fft = temp;
		}
	}
	length_fft = length_fft + length_spectrum - 1;
	length_fft = get_fft_size(length_fft);

	cufftHandle fft_plan_D2Z, fft_plan_Z2D;
	cufft_res = cufftPlan1d(&fft_plan_D2Z, length_fft, CUFFT_D2Z, 1);
	if (cufft_res != CUFFT_SUCCESS) {
		fprintf(stderr, "cufftPlan1d_R2C failed!");
	}
	cufft_res = cufftPlan1d(&fft_plan_Z2D, length_fft, CUFFT_Z2D, 1);
	if (cufft_res != CUFFT_SUCCESS) {
		fprintf(stderr, "cufftPlan1d_C2R failed!");
	}
	cufftDoubleComplex* conv_core_fft, * conv_core_inv_fft;
	cufftDoubleReal* conv_core_dev, * conv_core_inv_dev, * conv_res_dev;
	cudaStatus = cudaMalloc((void**)&conv_core_fft, sizeof(cufftDoubleComplex) * length_fft * n_conv_core);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc conv_core_fft failed!");
	}
	cudaStatus = cudaMalloc((void**)&conv_core_inv_fft, sizeof(cufftDoubleComplex) * length_fft * n_conv_core);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc conv_core_inv_fft failed!");
	}
	cudaStatus = cudaMalloc((void**)&conv_core_dev, sizeof(cufftDoubleReal) * length_fft * n_conv_core);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc conv_core_dev failed!");
	}
	cudaStatus = cudaMalloc((void**)&conv_core_inv_dev, sizeof(cufftDoubleReal) * length_fft * n_conv_core);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc conv_core_inv_dev failed!");
	}
	cudaStatus = cudaMalloc((void**)&conv_res_dev, sizeof(cufftDoubleReal) * length_fft * n_conv_core);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc conv_res_dev failed!");
	}
	cudaStatus = cudaMemset(conv_core_dev, 0, sizeof(cufftDoubleReal) * length_fft * n_conv_core);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemset conv_core_dev failed!");
	}
	cudaStatus = cudaMemset(conv_core_inv_dev, 0, sizeof(cufftDoubleReal) * length_fft * n_conv_core);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemset conv_core_inv_dev failed!");
	}
	cudaStatus = cudaDeviceSynchronize();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemset failed!");
	}
	for (int i = 0; i < n_conv_core; i++)
	{
		cudaStatus = cudaMemcpy(&conv_core_dev[i * length_fft], &conv_core[length_conv_core[i]], sizeof(cufftDoubleReal) * (length_conv_core[i + 1] - length_conv_core[i]), cudaMemcpyHostToDevice);
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "cudaMemcpy failed!");
		}
	}
	for (int i = 0; i < n_conv_core; i++)
	{
		cudaStatus = cudaMemcpy(&conv_core_inv_dev[i * length_fft], &conv_core_inv[length_conv_core[i]], sizeof(cufftDoubleReal) * (length_conv_core[i + 1] - length_conv_core[i]), cudaMemcpyHostToDevice);
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "cudaMemcpy failed!");
		}
	}
	for (int i = 0; i < n_conv_core; i++)
	{
		cufft_res = cufftExecD2Z(fft_plan_D2Z, &conv_core_dev[i * length_fft], &conv_core_fft[i * length_fft]);
		if (cufft_res != CUFFT_SUCCESS) {
			fprintf(stderr, "cufftExecR2C conv_core_dev failed!");
		}
		cufft_res = cufftExecD2Z(fft_plan_D2Z, &conv_core_inv_dev[i * length_fft], &conv_core_inv_fft[i * length_fft]);
		if (cufft_res != CUFFT_SUCCESS) {
			fprintf(stderr, "cufftExecR2C conv_core_inv_dev failed!");
		}
	}
	cudaStatus = cudaDeviceSynchronize();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cuFFT failed!");
	}
	double tol = 10 * (2.2204e-16) * norm_1_conv_core * length_spectrum * n_conv_core;
	double* result_dev, * resid, * w, * conv_temp_in, * conv_temp_out, * spectrum_dev;
	int* idx_positive, * idx_zero, * idx_positive_temp, * idx_zero_temp, idx_zero_count;
	cufftDoubleComplex* fft_temp1, * fft_temp2;
	int* matCP_csrRowOffsets, * matCP_csrColInd, * matCP_T_csrRowOffsets, * matCP_T_csrColInd, * matCP_T_csrRowOffsets_temp, * matCP_T_CP_csrRowOffsets, * matCP_T_CP_csrColInd;
	double* matCP_csrValues, * matCP_T_csrValues, * matCP_T_CP_csrValues, * CP_T_spectrum;
	cudaStatus = cudaMalloc((void**)&result_dev, sizeof(double) * n_result);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc result_dev failed!");
	}
	cudaStatus = cudaMalloc((void**)&resid, sizeof(double) * length_spectrum);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc resid failed!");
	}
	cudaStatus = cudaMalloc((void**)&w, sizeof(double) * n_result);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc w failed!");
	}
	cudaStatus = cudaMalloc((void**)&conv_temp_in, sizeof(double) * length_fft);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc conv_temp_in failed!");
	}
	cudaStatus = cudaMalloc((void**)&conv_temp_out, sizeof(double) * length_fft);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc conv_temp_out failed!");
	}
	cudaStatus = cudaMalloc((void**)&spectrum_dev, sizeof(double) * length_spectrum);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc spectrum_dev failed!");
	}
	cudaStatus = cudaMalloc((void**)&idx_positive, sizeof(int) * (n_result + 2));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc idx_positive failed!");
	}
	cudaStatus = cudaMalloc((void**)&idx_zero, sizeof(int) * (n_result + 1));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc idx_zero failed!");
	}
	cudaStatus = cudaMalloc((void**)&idx_positive_temp, sizeof(int) * (n_result + 2));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc idx_positive_temp failed!");
	}
	cudaStatus = cudaMalloc((void**)&idx_zero_temp, sizeof(int) * (n_result + 1));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc idx_zero_temp failed!");
	}
	cudaStatus = cudaMalloc((void**)&fft_temp1, sizeof(cufftDoubleComplex) * length_fft);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc fft_temp1 failed!");
	}
	cudaStatus = cudaMalloc((void**)&fft_temp2, sizeof(cufftDoubleComplex) * length_fft);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc fft_temp2 failed!");
	}
	cudaStatus = cudaMalloc((void**)&matCP_csrRowOffsets, sizeof(int) * (length_spectrum + 1));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc matCP_csrRowOffsets failed!");
	}
	cudaStatus = cudaMalloc((void**)&matCP_csrColInd, sizeof(int) * max_nnz);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc matCP_csrColInd failed!");
	}
	cudaStatus = cudaMalloc((void**)&matCP_csrValues, sizeof(double) * max_nnz);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc matCP_csrValues failed!");
	}
	cudaStatus = cudaMalloc((void**)&matCP_T_csrRowOffsets, sizeof(int) * (n_result + 1));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc matCP_T_csrRowOffsets failed!");
	}
	cudaStatus = cudaMalloc((void**)&matCP_T_csrRowOffsets_temp, sizeof(int) * (n_result + 1));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc matCP_T_csrRowOffsets_temp failed!");
	}
	cudaStatus = cudaMalloc((void**)&matCP_T_csrColInd, sizeof(int) * max_nnz);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc matCP_T_csrColInd failed!");
	}
	cudaStatus = cudaMalloc((void**)&matCP_T_csrValues, sizeof(double) * max_nnz);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc matCP_T_csrValues failed!");
	}
	cudaStatus = cudaMalloc((void**)&matCP_T_CP_csrRowOffsets, sizeof(int) * (n_result + 1));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc matCP_T_CP_csrRowOffsets failed!");
	}
	cudaStatus = cudaMalloc((void**)&matCP_T_CP_csrColInd, sizeof(int) * max_CP_T_CP_nnz);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc matCP_T_CP_csrColInd failed!");
	}
	cudaStatus = cudaMalloc((void**)&matCP_T_CP_csrValues, sizeof(double) * max_CP_T_CP_nnz);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc matCP_T_CP_csrValues failed!");
	}
	cudaStatus = cudaMalloc((void**)&CP_T_spectrum, sizeof(double) * length_spectrum);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc CP_T_spectrum failed!");
	}
	cudaStatus = cudaMemset(result_dev, 0, sizeof(double) * n_result);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemset result_dev failed!");
	}
	cudaStatus = cudaMemset(matCP_csrRowOffsets, 0, sizeof(int) * (length_spectrum + 1));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemset matCP_csrRowOffsets failed!");
	}
	cudaStatus = cudaMemset(matCP_csrColInd, 0, sizeof(int) * max_nnz);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemset matCP_csrColInd failed!");
	}
	cudaStatus = cudaMemset(matCP_csrValues, 0, sizeof(double) * max_nnz);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemset matCP_csrValues failed!");
	}
	cudaStatus = cudaMemset(matCP_T_csrRowOffsets, 0, sizeof(int) * (n_result + 1));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemset matCP_T_csrRowOffsets failed!");
	}
	cudaStatus = cudaMemset(matCP_T_csrRowOffsets_temp, 0, sizeof(int) * (n_result + 1));
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemset matCP_T_csrRowOffsets_temp failed!");
	}
	cudaStatus = cudaMemset(matCP_T_csrColInd, 0, sizeof(int) * max_nnz);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemset matCP_T_csrColInd failed!");
	}
	cudaStatus = cudaMemset(matCP_T_csrValues, 0, sizeof(double) * max_nnz);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemset matCP_T_csrValues failed!");
	}
	cudaStatus = cudaMemset(conv_temp_in, 0, sizeof(double) * length_fft);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemset conv_temp_in failed!");
	}
	cudaStatus = cudaDeviceSynchronize();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemset failed!");
	}
	cudaStatus = cudaMemcpy(spectrum_dev, spectrum, sizeof(double) * length_spectrum, cudaMemcpyHostToDevice);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemcpy spectrum_dev failed!");
	}
	init_idx_zero << <(n_result + 191) / 192, 192 >> > (idx_zero, n_result);
	idx_zero_count = n_result;
	init_idx_positive << <(n_result + 192) / 192, 192 >> > (idx_positive, n_result + 2);
	cudaStatus = cudaDeviceSynchronize();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "init_idx_zero init_idx_positive failed!");
	}
	cudaStatus = cudaMemcpy(idx_zero_temp, idx_zero, sizeof(int) * (n_result + 1), cudaMemcpyDeviceToDevice);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemcpy idx_zero_temp failed!");
	}
	cudaStatus = cudaMemcpy(idx_positive_temp, idx_positive, sizeof(int) * (n_result + 2), cudaMemcpyDeviceToDevice);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemcpy idx_positive_temp failed!");
	}
	int outeriter = 0;
	int iter = 0;
	int itmax = 3 * n_result;
	cudaStatus = cudaMemcpy(resid, spectrum_dev, sizeof(double) * length_spectrum, cudaMemcpyDeviceToDevice);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemcpy resid failed!");
	}
	double* alpha;
	alpha = (double*)malloc(sizeof(double) * 3);
	alpha[0] = 1.0;
	alpha[1] = -1.0 / length_fft;
	alpha[2] = 0.0;
	for (int i = 0; i < n_conv_core; i++)
	{
		cudaStatus = cudaMemcpy(conv_temp_in, &result_dev[i * length_spectrum], sizeof(double) * length_spectrum, cudaMemcpyDeviceToDevice);
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "cudaMemcpy conv_temp_in failed!");
		}
		cufft_res = cufftExecD2Z(fft_plan_D2Z, conv_temp_in, fft_temp1);
		if (cufft_res != CUFFT_SUCCESS) {
			fprintf(stderr, "cufftExecR2C conv_temp_in failed!");
		}
		cudaStatus = cudaDeviceSynchronize();
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "cuFFT failed!");
		}
		times_complex << <(length_fft / 2 + 192) / 192, 192 >> > (fft_temp1, &conv_core_fft[i * length_fft], fft_temp2, length_fft / 2 + 1);
		cudaStatus = cudaDeviceSynchronize();
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "times_complex failed!");
		}
		cufft_res = cufftExecZ2D(fft_plan_Z2D, fft_temp2, conv_temp_out);
		if (cufft_res != CUFFT_SUCCESS) {
			fprintf(stderr, "cufftExecC2R fft_temp2 failed!");
		}
		cudaStatus = cudaDeviceSynchronize();
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "cuFFT failed!");
		}
		cublas_res = cublasDaxpy(cublas_handle, length_spectrum, &alpha[1], &conv_temp_out[(length_conv_core[i + 1] - length_conv_core[i]) / 2], 1, resid, 1);
		if (cublas_res != CUBLAS_STATUS_SUCCESS) {
			fprintf(stderr, "cublasSaxpy failed!");
		}
	}
	cudaStatus = cudaMemcpy(conv_temp_in, resid, sizeof(double) * length_spectrum, cudaMemcpyDeviceToDevice);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemcpy conv_temp_in failed!");
	}
	cufft_res = cufftExecD2Z(fft_plan_D2Z, conv_temp_in, fft_temp1);
	if (cufft_res != CUFFT_SUCCESS) {
		fprintf(stderr, "cufftExecR2C conv_temp_in failed!");
	}
	cudaStatus = cudaDeviceSynchronize();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cuFFT failed!");
	}
	for (int i = 0; i < n_conv_core; i++)
	{
		times_complex << <(length_fft / 2 + 192) / 192, 192 >> > (fft_temp1, &conv_core_inv_fft[i * length_fft], fft_temp2, length_fft / 2 + 1);
		cudaStatus = cudaDeviceSynchronize();
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "times_complex failed!");
		}
		cufft_res = cufftExecZ2D(fft_plan_Z2D, fft_temp2, conv_temp_out);
		if (cufft_res != CUFFT_SUCCESS) {
			fprintf(stderr, "cufftExecC2R fft_temp2 failed!");
		}
		cudaStatus = cudaDeviceSynchronize();
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "cuFFT failed!");
		}
		cudaStatus = cudaMemcpy(&w[i * length_spectrum], &conv_temp_out[(length_conv_core[i + 1] - length_conv_core[i] - 1) / 2], sizeof(double) * length_spectrum, cudaMemcpyDeviceToDevice);
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "cudaMemcpy w failed!");
		}
	}
	int idx_max_wz[1], * idx_max_wz_dev;
	double max_wz[1], * max_wz_dev, * wz;
	thrust::device_ptr<double> wz_ptr, max_wz_ptr;
	cudaStatus = cudaMalloc((void**)&wz, sizeof(double) * n_result);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc wz failed!");
	}
	cudaStatus = cudaMalloc((void**)&idx_max_wz_dev, sizeof(int) * 1);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc idx_max_wz_dev failed!");
	}
	cudaStatus = cudaMalloc((void**)&max_wz_dev, sizeof(double) * 1);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc max_wz_dev failed!");
	}
	wz_ptr = thrust::device_pointer_cast(wz);
	cusparseSpMatDescr_t matCP, matCP_T, matCP_T_CP;
	cusparseMatDescr_t descr_matCP_T_CP;
	cusparseSpGEMMDescr_t spgemmDesc;
	cusparseDnVecDescr_t vec_spectrum, vec_CP_T_spectrum;
	thrust::device_ptr<double> CP_T_spectrum_ptr, CP_T_spectrum_min_ptr;
	thrust::counting_iterator<int> count_iter(0);
	thrust::device_ptr<int> idx_Q_ptr, idx_new_Z_ptr, idx_positive_ptr, idx_zero_ptr, idx_positive_temp_ptr, idx_zero_temp_ptr, matCP_T_csrRowOffsets_ptr;
	thrust::device_ptr<double> alpha_Q_ptr, alpha_Q_min_ptr;
	int Q_count, * idx_Q, * idx_new_Z, new_Z_count;
	double* alpha_Q, * alpha_Q_min;
	int matCP_nnz[1];
	bool recalc = false;
	cusparse_res = cusparseCreateMatDescr(&descr_matCP_T_CP);
	if (cusparse_res != CUSOLVER_STATUS_SUCCESS)
	{
		fprintf(stderr, "cusparseCreateMatDescr failed!");
	}
	cusparse_res = cusparseSetMatIndexBase(descr_matCP_T_CP, CUSPARSE_INDEX_BASE_ZERO);
	if (cusparse_res != CUSOLVER_STATUS_SUCCESS)
	{
		fprintf(stderr, "cusparseCreateMatDescr failed!");
	}
	cusparse_res = cusparseSetMatType(descr_matCP_T_CP, CUSPARSE_MATRIX_TYPE_GENERAL);
	if (cusparse_res != CUSOLVER_STATUS_SUCCESS)
	{
		fprintf(stderr, "cusparseCreateMatDescr failed!");
	}
	cusparse_res = cusparseSpGEMM_createDescr(&spgemmDesc);
	if (cusparse_res != CUSPARSE_STATUS_SUCCESS)
	{
		fprintf(stderr, "cusparseSpGEMM_createDescr failed!");
	}

	cudaStatus = cudaMalloc((void**)&idx_Q, sizeof(int) * n_result);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc idx_Q failed!");
	}
	cudaStatus = cudaMalloc((void**)&alpha_Q, sizeof(double) * n_result);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc alpha_Q failed!");
	}
	cudaStatus = cudaMalloc((void**)&idx_new_Z, sizeof(int) * n_result);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc idx_new_Z failed!");
	}
	CP_T_spectrum_ptr = thrust::device_pointer_cast(CP_T_spectrum);
	idx_Q_ptr = thrust::device_pointer_cast(idx_Q);
	alpha_Q_ptr = thrust::device_pointer_cast(alpha_Q);
	idx_new_Z_ptr = thrust::device_pointer_cast(idx_new_Z);
	idx_positive_ptr = thrust::device_pointer_cast(idx_positive);
	idx_zero_ptr = thrust::device_pointer_cast(idx_zero);
	idx_positive_temp_ptr = thrust::device_pointer_cast(idx_positive_temp);
	idx_zero_temp_ptr = thrust::device_pointer_cast(idx_zero_temp);
	matCP_T_csrRowOffsets_ptr = thrust::device_pointer_cast(matCP_T_csrRowOffsets);
	cal_wz << <(idx_zero_count + 191) / 192, 192 >> > (w, wz, idx_zero, idx_zero_count);
	cudaStatus = cudaDeviceSynchronize();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cal_wz failed!");
	}
	max_wz_ptr = thrust::max_element(wz_ptr, wz_ptr + idx_zero_count);
	idx_max_wz[0] = max_wz_ptr - wz_ptr;
	idx_max_wz[0]++;
	cal_idx_max_wz << <1, 1 >> > (idx_zero, idx_max_wz[0], idx_max_wz_dev, max_wz_dev, wz);
	cudaStatus = cudaDeviceSynchronize();
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cal_idx_max_wz failed!");
	}
	cudaStatus = cudaMemcpy(max_wz, max_wz_dev, sizeof(double) * 1, cudaMemcpyDeviceToHost);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemcpy max_wz failed!");
	}
	size_t buffersize1, buffersize2, buffersize3, buffersize4, buffersize5;
	void* csr2csc_buffer, * SpGEMM_buffer1, * SpGEMM_buffer2, * SpGEMM_buffer3, * SpMV_buffer;
	cudaStatus = cudaMalloc((void**)&csr2csc_buffer, max_buffersize1);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc csr2csc_buffer failed!");
	}
	cudaStatus = cudaMalloc((void**)&SpGEMM_buffer1, max_buffersize2);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc SpGEMM_buffer1 failed!");
	}
	cudaStatus = cudaMalloc((void**)&SpGEMM_buffer2, max_buffersize3);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc SpGEMM_buffer2 failed!");
	}
	cudaStatus = cudaMalloc((void**)&SpGEMM_buffer3, max_buffersize5);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc SpGEMM_buffer3 failed!");
	}
	cudaStatus = cudaMalloc((void**)&SpMV_buffer, max_buffersize4);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMalloc SpMV_buffer failed!");
	}
	int64_t matCP_T_CP_rows, matCP_T_CP_cols, matCP_T_CP_nnz;
	while ((idx_zero_count > 0) && (max_wz[0] > tol * length_fft))
	{
		outeriter += 1;
		cal_idx_positive << <(n_result - idx_zero_count + 192) / 192, 192 >> > (idx_positive, idx_positive_temp, idx_max_wz_dev, matCP_T_csrRowOffsets, matCP_T_csrRowOffsets_temp, conv_matrix_Sp_idx_start_dev, conv_matrix_Sp_idx_end_dev, n_result - idx_zero_count + 1);
		cal_idx_zero << <(idx_zero_count + 191) / 192, 192 >> > (idx_zero, idx_zero_temp, idx_max_wz_dev, idx_zero_count);
		cudaStatus = cudaDeviceSynchronize();
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "cal_idx_positive cal_idx_zero failed!");
		}
		idx_zero_count--;
		cudaStatus = cudaMemcpy(idx_zero, idx_zero_temp, sizeof(int) * (n_result + 1), cudaMemcpyDeviceToDevice);
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "cudaMemcpy idx_zero_temp failed!");
		}
		cudaStatus = cudaMemcpy(idx_positive, idx_positive_temp, sizeof(int) * (n_result + 2), cudaMemcpyDeviceToDevice);
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "cudaMemcpy idx_positive_temp failed!");
		}
		cudaStatus = cudaMemcpy(matCP_T_csrRowOffsets, matCP_T_csrRowOffsets_temp, sizeof(int) * (n_result + 1), cudaMemcpyDeviceToDevice);
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "cudaMemcpy idx_positive_temp failed!");
		}
		do
		{
			cudaStatus = cudaMemcpy(matCP_nnz, &matCP_T_csrRowOffsets[n_result - idx_zero_count], sizeof(int), cudaMemcpyDeviceToHost);
			if (cudaStatus != cudaSuccess) {
				fprintf(stderr, "cudaMemcpy matCP_nnz failed!");
			}
			cal_matCP_T << <dim3(n_result - idx_zero_count, (max_length_conv_core_Sp + 191) / 192, 1), 192 >> > (matCP_T_csrRowOffsets, matCP_T_csrColInd, matCP_T_csrValues, conv_matrix_Sp_idx_start_dev, conv_matrix_Sp_idx_end_dev, idx_positive, conv_core_Sp_dev, conv_core_Sp_idx_dev, conv_matrix_offset_dev);
			cudaStatus = cudaDeviceSynchronize();
			if (cudaStatus != cudaSuccess) {
				fprintf(stderr, "cal_matCP_T failed!");
			}
			//void* csr2csc_buffer;

			buffersize1 = 0;
			buffersize2 = 0;
			buffersize3 = 0;
			buffersize4 = 0;
			buffersize5 = 0;
			cusparse_res = cusparseCsr2cscEx2_bufferSize(cusparse_handle, n_result - idx_zero_count, length_spectrum, matCP_nnz[0], matCP_T_csrValues, matCP_T_csrRowOffsets, matCP_T_csrColInd, matCP_csrValues, matCP_csrRowOffsets, matCP_csrColInd, CUDA_R_64F, CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ZERO, CUSPARSE_CSR2CSC_ALG1, &buffersize1);
			if (cusparse_res != CUSPARSE_STATUS_SUCCESS)
			{
				fprintf(stderr, "cusparseCreate failed!");
			}
			//cudaStatus = cudaMalloc((void**)&csr2csc_buffer, buffersize1);
			//if (cudaStatus != cudaSuccess) {
			//	fprintf(stderr, "cudaMalloc csr2csc_buffer failed!");
			//}
			cusparse_res = cusparseCsr2cscEx2(cusparse_handle, n_result - idx_zero_count, length_spectrum, matCP_nnz[0], matCP_T_csrValues, matCP_T_csrRowOffsets, matCP_T_csrColInd, matCP_csrValues, matCP_csrRowOffsets, matCP_csrColInd, CUDA_R_64F, CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ZERO, CUSPARSE_CSR2CSC_ALG1, csr2csc_buffer);
			if (cusparse_res != CUSPARSE_STATUS_SUCCESS)
			{
				fprintf(stderr, "cusparseCsr2cscEx2 failed!");
			}
			//cudaStatus = cudaFree(csr2csc_buffer);
			//if (cudaStatus != cudaSuccess) {
			//	fprintf(stderr, "cudaFree csr2csc_buffer failed!");
			//}
			//void* SpGEMM_buffer1, * SpGEMM_buffer2;
			//cudaStatus = cudaFree(matCP_T_CP_csrColInd);
			//if (cudaStatus != cudaSuccess) {
			//	fprintf(stderr, "cudaFree matCP_T_CP_csrColInd failed!");
			//}
			//cudaStatus = cudaFree(matCP_T_CP_csrValues);
			//if (cudaStatus != cudaSuccess) {
			//	fprintf(stderr, "cudaFree matCP_T_CP_csrValues failed!");
			//}

			cusparse_res = cusparseCreateCsr(&matCP, length_spectrum, n_result - idx_zero_count, matCP_nnz[0], matCP_csrRowOffsets, matCP_csrColInd, matCP_csrValues, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F);
			if (cusparse_res != CUSPARSE_STATUS_SUCCESS)
			{
				fprintf(stderr, "cusparseCreateCsr matCP failed!");
			}
			cusparse_res = cusparseCreateCsr(&matCP_T, n_result - idx_zero_count, length_spectrum, matCP_nnz[0], matCP_T_csrRowOffsets, matCP_T_csrColInd, matCP_T_csrValues, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F);
			if (cusparse_res != CUSPARSE_STATUS_SUCCESS)
			{
				fprintf(stderr, "cusparseCreateCsr matCP_T failed!");
			}
			cusparse_res = cusparseCreateCsr(&matCP_T_CP, n_result - idx_zero_count, n_result - idx_zero_count, 0, matCP_T_CP_csrRowOffsets, NULL, NULL, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F);
			if (cusparse_res != CUSPARSE_STATUS_SUCCESS)
			{
				fprintf(stderr, "cusparseCreateCsr matCP_T_CP failed!");
			}
			cusparse_res = cusparseSpGEMM_workEstimation(cusparse_handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha[0], matCP_T, matCP, &alpha[2], matCP_T_CP, CUDA_R_64F, CUSPARSE_SPGEMM_ALG2, spgemmDesc, &buffersize2, NULL);
			if (cusparse_res != CUSPARSE_STATUS_SUCCESS)
			{
				fprintf(stderr, "cusparseSpGEMM_workEstimation failed!");
			}
			//cudaStatus = cudaMalloc((void**)&SpGEMM_buffer1, buffersize2);
			//if (cudaStatus != cudaSuccess) {
			//	fprintf(stderr, "cudaMalloc SpGEMM_buffer1 failed!");
			//}
			cusparse_res = cusparseSpGEMM_workEstimation(cusparse_handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha[0], matCP_T, matCP, &alpha[2], matCP_T_CP, CUDA_R_64F, CUSPARSE_SPGEMM_ALG2, spgemmDesc, &buffersize2, SpGEMM_buffer1);
			if (cusparse_res != CUSPARSE_STATUS_SUCCESS)
			{
				fprintf(stderr, "cusparseSpGEMM_workEstimation failed!");
			}
			cusparse_res = cusparseSpGEMM_estimateMemory(cusparse_handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha[0], matCP_T, matCP, &alpha[2], matCP_T_CP, CUDA_R_64F, CUSPARSE_SPGEMM_ALG2, spgemmDesc, 0.1, &buffersize5, NULL, NULL);
			if (cusparse_res != CUSPARSE_STATUS_SUCCESS)
			{
				fprintf(stderr, "cusparseSpGEMM_estimateMemory failed!");
			}
			cusparse_res = cusparseSpGEMM_estimateMemory(cusparse_handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha[0], matCP_T, matCP, &alpha[2], matCP_T_CP, CUDA_R_64F, CUSPARSE_SPGEMM_ALG2, spgemmDesc, 0.1, &buffersize5, SpGEMM_buffer3, &buffersize3);
			if (cusparse_res != CUSPARSE_STATUS_SUCCESS)
			{
				fprintf(stderr, "cusparseSpGEMM_estimateMemory failed!");
			}
			//cudaStatus = cudaMalloc((void**)&SpGEMM_buffer2, buffersize3);
			//if (cudaStatus != cudaSuccess) {
			//	fprintf(stderr, "cudaMalloc SpGEMM_buffer2 failed!");
			//}
			cusparse_res = cusparseSpGEMM_compute(cusparse_handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha[0], matCP_T, matCP, &alpha[2], matCP_T_CP, CUDA_R_64F, CUSPARSE_SPGEMM_ALG2, spgemmDesc, &buffersize3, SpGEMM_buffer2);
			if (cusparse_res != CUSPARSE_STATUS_SUCCESS)
			{
				fprintf(stderr, "cusparseSpGEMM_compute failed!");
			}
			cusparse_res = cusparseSpMatGetSize(matCP_T_CP, &matCP_T_CP_rows, &matCP_T_CP_cols, &matCP_T_CP_nnz);
			if (cusparse_res != CUSPARSE_STATUS_SUCCESS)
			{
				fprintf(stderr, "cusparseSpMatGetSize matCP_T_CP failed!");
			}

			//cudaStatus = cudaMalloc((void**)&matCP_T_CP_csrColInd, sizeof(int) * matCP_T_CP_nnz);
			//if (cudaStatus != cudaSuccess) {
			//	fprintf(stderr, "cudaMalloc matCP_T_CP_csrColInd failed!");
			//}
			//cudaStatus = cudaMalloc((void**)&matCP_T_CP_csrValues, sizeof(double) * matCP_T_CP_nnz);
			//if (cudaStatus != cudaSuccess) {
			//	fprintf(stderr, "cudaMalloc matCP_T_CP_csrValues failed!");
			//}
			cusparse_res = cusparseCsrSetPointers(matCP_T_CP, matCP_T_CP_csrRowOffsets, matCP_T_CP_csrColInd, matCP_T_CP_csrValues);
			if (cusparse_res != CUSPARSE_STATUS_SUCCESS)
			{
				fprintf(stderr, "cusparseCsrSetPointers matCP_T_CP failed!");
			}
			cusparse_res = cusparseSpGEMM_copy(cusparse_handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha[0], matCP_T, matCP, &alpha[2], matCP_T_CP, CUDA_R_64F, CUSPARSE_SPGEMM_ALG2, spgemmDesc);
			if (cusparse_res != CUSPARSE_STATUS_SUCCESS)
			{
				fprintf(stderr, "cusparseCsrSetPointers matCP_T_CP failed!");
			}
			//cudaStatus = cudaFree(SpGEMM_buffer1);
			//if (cudaStatus != cudaSuccess) {
			//	fprintf(stderr, "cudaFree SpGEMM_buffer1 failed!");
			//}
			//cudaStatus = cudaFree(SpGEMM_buffer2);
			//if (cudaStatus != cudaSuccess) {
			//	fprintf(stderr, "cudaFree SpGEMM_buffer2 failed!");
			//}
			//void* SpMV_buffer;
			cusparse_res = cusparseCreateDnVec(&vec_spectrum, length_spectrum, spectrum_dev, CUDA_R_64F);
			if (cusparse_res != CUSPARSE_STATUS_SUCCESS)
			{
				fprintf(stderr, "cusparseCreateDnVec vec_spectrum failed!");
			}
			cusparse_res = cusparseCreateDnVec(&vec_CP_T_spectrum, n_result - idx_zero_count, CP_T_spectrum, CUDA_R_64F);
			if (cusparse_res != CUSPARSE_STATUS_SUCCESS)
			{
				fprintf(stderr, "cusparseCreateDnVec vec_CP_T_spectrum failed!");
			}
			cusparse_res = cusparseSpMV_bufferSize(cusparse_handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha[0], matCP_T, vec_spectrum, &alpha[2], vec_CP_T_spectrum, CUDA_R_64F, CUSPARSE_SPMV_CSR_ALG2, &buffersize4);
			if (cusparse_res != CUSPARSE_STATUS_SUCCESS)
			{
				fprintf(stderr, "cusparseSpMV_bufferSize failed!");
			}
			//cudaStatus = cudaMalloc((void**)&SpMV_buffer, buffersize4);
			//if (cudaStatus != cudaSuccess) {
			//	fprintf(stderr, "cudaMalloc SpMV_buffer failed!");
			//}
			cusparse_res = cusparseSpMV(cusparse_handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha[0], matCP_T, vec_spectrum, &alpha[2], vec_CP_T_spectrum, CUDA_R_64F, CUSPARSE_SPMV_CSR_ALG2, SpMV_buffer);
			if (cusparse_res != CUSPARSE_STATUS_SUCCESS)
			{
				fprintf(stderr, "cusparseSpMV failed!");
			}
			//cudaStatus = cudaFree(SpMV_buffer);
			//if (cudaStatus != cudaSuccess) {
			//	fprintf(stderr, "cudaFree SpMV_buffer failed!");
			//}
			int cusolver_singularity;
			cusolver_res = cusolverSpDcsrlsvchol(cusolverSp_handle, n_result - idx_zero_count, matCP_T_CP_nnz, descr_matCP_T_CP, matCP_T_CP_csrValues, matCP_T_CP_csrRowOffsets, matCP_T_CP_csrColInd, CP_T_spectrum, tol, 2, CP_T_spectrum, &cusolver_singularity);
			if (cusolver_res != CUSOLVER_STATUS_SUCCESS)
			{
				fprintf(stderr, "cusolverSpDcsrlsvchol failed!");
			}
			CP_T_spectrum_min_ptr = thrust::min_element(CP_T_spectrum_ptr, CP_T_spectrum_ptr + n_result - idx_zero_count);
			recalc = false;
			if (*CP_T_spectrum_min_ptr <= 0)
			{
				iter++;
				recalc = true;
				if (iter > itmax)
				{
					cal_result << <(n_result - idx_zero_count + 191) / 192, 192 >> > (idx_positive, CP_T_spectrum, result_dev, n_result - idx_zero_count);
					cudaStatus = cudaDeviceSynchronize();
					if (cudaStatus != cudaSuccess) {
						fprintf(stderr, "cal_result failed!");
					}
					cudaStatus = cudaMemcpy(result, result_dev, sizeof(double) * n_result, cudaMemcpyDeviceToHost);
					if (cudaStatus != cudaSuccess) {
						fprintf(stderr, "cudaMemcpy result failed!");
					}
					auto timeend1 = std::chrono::system_clock::now();
					std::chrono::duration<double> dt = (timeend1 - timestart);
					std::cout << "max iters" << std::endl;
					std::cout << outeriter << "  " << max_wz[0] << "   " << dt.count() << std::endl;
					std::cout << matCP_nnz[0] << "  " << matCP_T_CP_nnz << "  " << buffersize1 << "  " << buffersize2 << "  " << buffersize3 << "  " << buffersize4 << "  " << buffersize5 << std::endl;
				}
				Q_count = thrust::remove_copy_if(count_iter, count_iter + n_result - idx_zero_count, CP_T_spectrum_ptr, idx_Q_ptr, greater_then_zero()) - idx_Q_ptr;
				cal_alpha_Q << <(Q_count + 191) / 192, 192 >> > (result_dev, CP_T_spectrum, alpha_Q, idx_positive, idx_Q, Q_count);
				cudaStatus = cudaDeviceSynchronize();
				if (cudaStatus != cudaSuccess) {
					fprintf(stderr, "cal_alpha_Q failed!");
				}
				alpha_Q_min_ptr = thrust::min_element(alpha_Q_ptr, alpha_Q_ptr + Q_count);
				alpha_Q_min = thrust::raw_pointer_cast(alpha_Q_min_ptr);
				recalc_result << <(n_result - idx_zero_count + 191) / 192, 192 >> > (result_dev, CP_T_spectrum, alpha_Q_min, idx_positive, n_result - idx_zero_count, tol);
				cudaStatus = cudaDeviceSynchronize();
				if (cudaStatus != cudaSuccess) {
					fprintf(stderr, "recalc_result failed!");
				}
				new_Z_count = thrust::remove_copy_if(count_iter, count_iter + n_result - idx_zero_count, CP_T_spectrum_ptr, idx_new_Z_ptr, not_less_then_zero()) - idx_new_Z_ptr;
				cal_idx_new_Z << < (new_Z_count + 191) / 192, 192 >> > (idx_new_Z, idx_positive, result_dev, new_Z_count);
				cudaStatus = cudaDeviceSynchronize();
				if (cudaStatus != cudaSuccess) {
					fprintf(stderr, "cal_idx_new_Z failed!");
				}
				thrust::set_union(idx_zero_ptr, idx_zero_ptr + idx_zero_count, idx_new_Z_ptr, idx_new_Z_ptr + new_Z_count, idx_zero_temp_ptr);
				thrust::set_difference(idx_positive_ptr, idx_positive_ptr + n_result - idx_zero_count + 1, idx_new_Z_ptr, idx_new_Z_ptr + new_Z_count, idx_positive_temp_ptr);
				thrust::fill(idx_positive_temp_ptr + n_result - idx_zero_count + 1 - new_Z_count, idx_positive_temp_ptr + n_result - idx_zero_count + 1, n_result + 2);
				idx_zero_count = idx_zero_count + new_Z_count;
				cudaStatus = cudaMemcpy(idx_zero, idx_zero_temp, sizeof(int) * idx_zero_count, cudaMemcpyDeviceToDevice);
				if (cudaStatus != cudaSuccess) {
					fprintf(stderr, "cudaMemcpy idx_zero_temp failed!");
				}
				cudaStatus = cudaMemcpy(idx_positive, idx_positive_temp, sizeof(int) * (n_result + 2 - idx_zero_count), cudaMemcpyDeviceToDevice);
				if (cudaStatus != cudaSuccess) {
					fprintf(stderr, "cudaMemcpy idx_positive_temp failed!");
				}
				recal_matCP_T_csrRowOffsets << < (n_result - idx_zero_count + 191) / 192, 192 >> > (matCP_T_csrRowOffsets, idx_positive, conv_matrix_Sp_idx_start_dev, conv_matrix_Sp_idx_end_dev, n_result - idx_zero_count);
				cudaStatus = cudaDeviceSynchronize();
				if (cudaStatus != cudaSuccess) {
					fprintf(stderr, "recal_matCP_T_csrRowOffsets failed!");
				}
				thrust::inclusive_scan(matCP_T_csrRowOffsets_ptr, matCP_T_csrRowOffsets_ptr + n_result - idx_zero_count + 1, matCP_T_csrRowOffsets_ptr);
			}
		} while (recalc);
		cal_result << <(n_result - idx_zero_count + 191) / 192, 192 >> > (idx_positive, CP_T_spectrum, result_dev, n_result - idx_zero_count);
		cudaStatus = cudaDeviceSynchronize();
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "cal_result failed!");
		}
		cudaStatus = cudaMemcpy(resid, spectrum_dev, sizeof(double) * length_spectrum, cudaMemcpyDeviceToDevice);
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "cudaMemcpy resid failed!");
		}
		for (int i = 0; i < n_conv_core; i++)
		{
			cudaStatus = cudaMemcpy(conv_temp_in, &result_dev[i * length_spectrum], sizeof(double) * length_spectrum, cudaMemcpyDeviceToDevice);
			if (cudaStatus != cudaSuccess) {
				fprintf(stderr, "cudaMemcpy conv_temp_in failed!");
			}
			cufft_res = cufftExecD2Z(fft_plan_D2Z, conv_temp_in, fft_temp1);
			if (cufft_res != CUFFT_SUCCESS) {
				fprintf(stderr, "cufftExecR2C conv_temp_in failed!");
			}
			cudaStatus = cudaDeviceSynchronize();
			if (cudaStatus != cudaSuccess) {
				fprintf(stderr, "cuFFT failed!");
			}
			times_complex << <(length_fft / 2 + 192) / 192, 192 >> > (fft_temp1, &conv_core_fft[i * length_fft], fft_temp2, length_fft / 2 + 1);
			cudaStatus = cudaDeviceSynchronize();
			if (cudaStatus != cudaSuccess) {
				fprintf(stderr, "times_complex failed!");
			}
			cufft_res = cufftExecZ2D(fft_plan_Z2D, fft_temp2, conv_temp_out);
			if (cufft_res != CUFFT_SUCCESS) {
				fprintf(stderr, "cufftExecC2R fft_temp2 failed!");
			}
			cudaStatus = cudaDeviceSynchronize();
			if (cudaStatus != cudaSuccess) {
				fprintf(stderr, "cuFFT failed!");
			}
			cublas_res = cublasDaxpy(cublas_handle, length_spectrum, &alpha[1], &conv_temp_out[(length_conv_core[i + 1] - length_conv_core[i]) / 2], 1, resid, 1);
			if (cublas_res != CUBLAS_STATUS_SUCCESS) {
				fprintf(stderr, "cublasSaxpy failed!");
			}
		}
		cudaStatus = cudaMemcpy(conv_temp_in, resid, sizeof(double) * length_spectrum, cudaMemcpyDeviceToDevice);
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "cudaMemcpy conv_temp_in failed!");
		}
		cufft_res = cufftExecD2Z(fft_plan_D2Z, conv_temp_in, fft_temp1);
		if (cufft_res != CUFFT_SUCCESS) {
			fprintf(stderr, "cufftExecR2C conv_temp_in failed!");
		}
		cudaStatus = cudaDeviceSynchronize();
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "cuFFT failed!");
		}
		for (int i = 0; i < n_conv_core; i++)
		{
			times_complex << <(length_fft / 2 + 192) / 192, 192 >> > (fft_temp1, &conv_core_inv_fft[i * length_fft], fft_temp2, length_fft / 2 + 1);
			cudaStatus = cudaDeviceSynchronize();
			if (cudaStatus != cudaSuccess) {
				fprintf(stderr, "times_complex failed!");
			}
			cufft_res = cufftExecZ2D(fft_plan_Z2D, fft_temp2, conv_temp_out);
			if (cufft_res != CUFFT_SUCCESS) {
				fprintf(stderr, "cufftExecC2R fft_temp2 failed!");
			}
			cudaStatus = cudaDeviceSynchronize();
			if (cudaStatus != cudaSuccess) {
				fprintf(stderr, "cuFFT failed!");
			}
			cudaStatus = cudaMemcpy(&w[i * length_spectrum], &conv_temp_out[(length_conv_core[i + 1] - length_conv_core[i] - 1) / 2], sizeof(double) * length_spectrum, cudaMemcpyDeviceToDevice);
			if (cudaStatus != cudaSuccess) {
				fprintf(stderr, "cudaMemcpy w failed!");
			}
		}
		cal_wz << <(idx_zero_count + 191) / 192, 192 >> > (w, wz, idx_zero, idx_zero_count);
		cudaStatus = cudaDeviceSynchronize();
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "cal_wz failed!");
		}
		max_wz_ptr = thrust::max_element(wz_ptr, wz_ptr + idx_zero_count);
		idx_max_wz[0] = max_wz_ptr - wz_ptr;
		idx_max_wz[0]++;
		cal_idx_max_wz << <1, 1 >> > (idx_zero, idx_max_wz[0], idx_max_wz_dev, max_wz_dev, wz);
		cudaStatus = cudaDeviceSynchronize();
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "cal_idx_max_wz failed!");
		}
		cudaStatus = cudaMemcpy(max_wz, max_wz_dev, sizeof(double) * 1, cudaMemcpyDeviceToHost);
		if (cudaStatus != cudaSuccess) {
			fprintf(stderr, "cudaMemcpy max_wz failed!");
		}
	}
	auto timeend = std::chrono::system_clock::now();
	std::chrono::duration<double> dt = (timeend - timestart);
	std::cout << outeriter << "  " << max_wz[0] << "   " << dt.count() << std::endl;
	std::cout << matCP_nnz[0] << "  " << matCP_T_CP_nnz << "  " << buffersize1 << "  " << buffersize2 << "  " << buffersize3 << "  " << buffersize4 << "  " << buffersize5 << std::endl;
	cudaStatus = cudaMemcpy(result, result_dev, sizeof(double) * n_result, cudaMemcpyDeviceToHost);
	if (cudaStatus != cudaSuccess) {
		fprintf(stderr, "cudaMemcpy result failed!");
	}
}


int main()
{
	int n_conv_core, * length_conv_core, length_spectrum;
	double* conv_core, * spectrum, * result;
	std::ifstream fin("data.txt");
	if (fin.is_open()) {
		fin >> n_conv_core;
		length_conv_core = (int*)malloc(sizeof(int) * (n_conv_core + 1));
		length_conv_core[0] = 0;
		for (int i = 0; i < n_conv_core; i++) {
			fin >> length_conv_core[i + 1];
			length_conv_core[i + 1] = length_conv_core[i] + length_conv_core[i + 1];
		}
		conv_core = (double*)malloc(sizeof(double) * length_conv_core[n_conv_core]);
		for (int i = 0; i < length_conv_core[n_conv_core]; i++) {
			fin >> conv_core[i];
		}
		fin >> length_spectrum;
		spectrum = (double*)malloc(sizeof(double) * length_spectrum);
		for (int i = 0; i < length_spectrum; i++) {
			fin >> spectrum[i];
		}
		result = (double*)malloc(sizeof(double) * length_spectrum * n_conv_core);
		fin.close();
		deconv(n_conv_core, length_conv_core, conv_core, length_spectrum, spectrum, result);
		std::ofstream fout("result.txt");
		fout.precision(20);
		for (int i = 0; i < length_spectrum * n_conv_core; i++) {
			fout << result[i] << std::endl;
		}
	}

}