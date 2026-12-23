#include "backend/cpu/cpu.hpp"
#include "tensor.hpp"

using namespace CUDANet::Backends;

CUDANet::Tensor& CPU::conv2d(
    const CUDANet::Tensor& weights,
    const CUDANet::Tensor& biases,
    const CUDANet::Tensor& input,
    CUDANet::Tensor&       output,
    const CUDANet::Shape   in_shape,
    const CUDANet::Shape   padding_shape,
    const CUDANet::Shape   kernel_shape,
    const CUDANet::Shape   stride_shape,
    const CUDANet::Shape   out_shape
) {
    switch (input.get_dtype()) {
        case DType::FLOAT32:
            return conv2d_impl<float>(
                weights, biases, input, output, in_shape, padding_shape,
                kernel_shape, stride_shape, out_shape
            );
            break;

        default:
            throw std::runtime_error("Unsupported dtype");
            break;
    }
}

template CUDANet::Tensor& CPU::conv2d_impl<float>(
    const CUDANet::Tensor& weights,
    const CUDANet::Tensor& biases,
    const CUDANet::Tensor& input,
    CUDANet::Tensor&       output,
    const CUDANet::Shape   in_shape,
    const CUDANet::Shape   padding_shape,
    const CUDANet::Shape   kernel_shape,
    const CUDANet::Shape   stride_shape,
    const CUDANet::Shape   out_shape
);

template <typename T>
CUDANet::Tensor& CPU::conv2d_impl(
    const CUDANet::Tensor& weights,
    const CUDANet::Tensor& biases,
    const CUDANet::Tensor& input,
    CUDANet::Tensor&       output,
    const CUDANet::Shape   in_shape,
    const CUDANet::Shape   padding_shape,
    const CUDANet::Shape   kernel_shape,
    const CUDANet::Shape   stride_shape,
    const CUDANet::Shape   out_shape
) {
    T* d_weights = static_cast<T*>(weights.device_ptr());
    T* d_biases = static_cast<T*>(biases.device_ptr());
    T* d_input = static_cast<T*>(input.device_ptr());
    T* d_output = static_cast<T*>(output.device_ptr());

    auto in_channels = in_shape[0];
    auto in_height = in_shape[1];
    auto in_width = in_shape[2];

    auto padding_height = padding_shape[0];
    auto padding_width = padding_shape[1];

    auto num_filters = kernel_shape[0];
    auto kernel_height = kernel_shape[1];
    auto kernel_width = kernel_shape[2];

    auto stride_height = stride_shape[0];
    auto stride_width = stride_shape[1];

    auto output_height = out_shape[1];
    auto output_width = out_shape[2];

    for (size_t f = 0; f < num_filters; f++) {
        for (size_t i = 0; i < output_height; i++) {
            for (size_t j = 0; j < output_width; j++) {
                T sum = static_cast<T>(0);

                for (size_t c = 0; c < in_channels; c++) {
                    for (size_t k = 0; k < kernel_height; k++) {
                        for (size_t l = 0; l < kernel_width; l++) {

                            // if i, j is in the padding region
                            if (i * stride_height + k < padding_height ||
                                i * stride_height + k >=
                                    (in_height + padding_height) ||
                                j * stride_width + l < padding_width ||
                                j * stride_width + l >=
                                    (in_width + padding_width)) {
                                continue;
                            }

                            size_t kernel_idx =
                                f * in_channels * kernel_height * kernel_width +
                                c * kernel_height * kernel_width +
                                k * kernel_width + l;
                            size_t input_idx = c * in_height * in_width +
                                            (i * stride_height + k - padding_height) *
                                                in_width +
                                            (j * stride_width + l - padding_width);

                            sum += d_weights[kernel_idx] * d_input[input_idx];
                            
                        }
                    }
                }

                size_t output_idx = f * output_height * output_width + i * output_width + j;
                d_output[output_idx] = d_biases[f] + sum;
            }
        }
    }

    return output;
}
