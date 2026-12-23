#include "layer.hpp"
#include "backend/cuda/kernels/pool.cuh"

using namespace CUDANet;

template __global__ void Kernels::max_pool<float>(
    const float* __restrict__ d_input,
    float* __restrict__ d_output,
    const Shape input_shape,
    const Shape output_shape,
    const Shape pool_shape,
    const Shape stride_shape,
    const Shape padding_shape
);

template <typename T>
__global__ void Kernels::max_pool(
    const T* __restrict__ d_input,
    T* __restrict__ d_output,
    const Shape input_shape,
    const Shape output_shape,
    const Shape pool_shape,
    const Shape stride_shape,
    const Shape padding_shape
) {
    int j = blockDim.x * blockIdx.x + threadIdx.x;
    int i = blockDim.y * blockIdx.y + threadIdx.y;
    int c = blockDim.z * blockIdx.z + threadIdx.z;

    if (c >= output_shape[0] || i >= output_shape[1] || j >= output_shape[2]) {
        return;
    }

    T max = -1e38f;

    for (int k = 0; k < pool_shape[0]; k++) {
        for (int l = 0; l < pool_shape[1]; l++) {
            int input_row = i * stride_shape[0] + k - padding_shape[0];
            int input_col = j * stride_shape[1] + l - padding_shape[1];

            if (input_row >= 0 && input_row < input_shape[1] && input_col >= 0 &&
                input_col < input_shape[2]) {
                int input_idx = c * input_shape[1] * input_shape[2] +
                                 input_row * input_shape[2] + input_col;
                if (d_input[input_idx] > max) {
                    max = d_input[input_idx];
                }
            }
        }
    }

    d_output
        [c * output_shape[1] * output_shape[2] + i * output_shape[2] + j] =
            max;
}

template __global__ void Kernels::avg_pool<float>(
    const float* __restrict__ d_input,
    float* __restrict__ d_output,
    const Shape input_shape,
    const Shape output_shape,
    const Shape pool_shape,
    const Shape stride_shape,
    const Shape padding_shape
);

template <typename T>
__global__ void Kernels::avg_pool(
    const T* __restrict__ d_input,
    T* __restrict__ d_output,
    const Shape input_shape,
    const Shape output_shape,
    const Shape pool_shape,
    const Shape stride_shape,
    const Shape padding_shape
) {
    int j = blockDim.x * blockIdx.x + threadIdx.x;
    int i = blockDim.y * blockIdx.y + threadIdx.y;
    int c = blockDim.z * blockIdx.z + threadIdx.z;

    if (c >= output_shape[0] || i >= output_shape[1] || j >= output_shape[2]) {
        return;
    }

    T sum = static_cast<T>(0);

    for (int k = 0; k < pool_shape[0]; k++) {
        for (int l = 0; l < pool_shape[1]; l++) {
            int input_row = i * stride_shape[0] + k - padding_shape[0];
            int input_col = j * stride_shape[1] + l - padding_shape[1];

            if (input_row >= 0 && input_row < input_shape[1] && input_col >= 0 &&
                input_col < input_shape[2]) {
                int input_idx = c * input_shape[1] * input_shape[2] +
                                 input_row * input_shape[2] + input_col;
                sum += d_input[input_idx];
            }
        }
    }

    d_output
        [c * output_shape[1] * output_shape[2] + i * output_shape[2] + j] =
            sum / (pool_shape[0] * pool_shape[1]);
}