#include "backend/cpu/cpu.hpp"
#include "tensor.hpp"

using namespace CUDANet::Backends;

CUDANet::Tensor& CPU::avg_pool2d(
    const CUDANet::Tensor& input,
    CUDANet::Tensor&       output,
    CUDANet::Shape         input_shape,
    CUDANet::Shape         pool_shape,
    CUDANet::Shape         stride_shape,
    CUDANet::Shape         padding_shape,
    CUDANet::Shape         output_shape
) {
    switch (input.get_dtype()) {
        case DType::FLOAT32:
            return avg_pool2d_impl<float>(
                input, output, input_shape, pool_shape, stride_shape,
                padding_shape, output_shape
            );
            break;

        default:
            throw std::runtime_error("Unsupported dtype");
            break;
    }
}

template CUDANet::Tensor& CPU::avg_pool2d_impl<float>(
    const CUDANet::Tensor& input,
    CUDANet::Tensor&       output,
    CUDANet::Shape         input_shape,
    CUDANet::Shape         pool_shape,
    CUDANet::Shape         stride_shape,
    CUDANet::Shape         padding_shape,
    CUDANet::Shape         output_shape
);

template <typename T>
CUDANet::Tensor& CPU::avg_pool2d_impl(
    const CUDANet::Tensor& input,
    CUDANet::Tensor&       output,
    CUDANet::Shape         input_shape,
    CUDANet::Shape         pool_shape,
    CUDANet::Shape         stride_shape,
    CUDANet::Shape         padding_shape,
    CUDANet::Shape         output_shape
) {

    T* d_input = static_cast<T*>(input.device_ptr());
    T* d_output = static_cast<T*>(output.device_ptr());

    auto in_channels = input_shape[0];
    auto in_height = input_shape[1];
    auto in_width = input_shape[2];

    auto pool_height = pool_shape[0];
    auto pool_width = pool_shape[1];

    auto stride_height = stride_shape[0];
    auto stride_width = stride_shape[1];

    auto padding_height = padding_shape[0];
    auto padding_width = padding_shape[1];

    auto out_height = output_shape[1];
    auto out_width = output_shape[2];

    for (size_t c = 0; c < in_channels; c++) {
        for (size_t i = 0; i < out_height; i++) {
            for (size_t j = 0; j < out_width; j++) {
                T sum = static_cast<T>(0);

                for (size_t k = 0; k < pool_height; k++) {
                    for (size_t l = 0; l < pool_width; l++) {
                        size_t input_row = i * stride_height + k - padding_height;
                        size_t input_col = j * stride_width + l - padding_width;

                        if (input_row >= 0 && input_row < in_height && input_col >= 0 &&
                            input_col < in_width) {
                            size_t input_idx = c * in_height * in_width +
                                            input_row * in_width + input_col;
                            sum += d_input[input_idx];
                        }
                    }
                }

                d_output[c * out_height * out_width + i * out_width + j] =
                    sum / (pool_height * pool_width);
            }
        }
    }

    return output;

}
