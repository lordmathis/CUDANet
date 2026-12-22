#include "backend/cpu/cpu.hpp"
#include "tensor.hpp"

using namespace CUDANet::Backends;

CUDANet::Tensor& CPU::dense(
    const CUDANet::Tensor& weights,
    const CUDANet::Tensor& biases,
    const CUDANet::Tensor& input,
    CUDANet::Tensor&       output,
    const size_t           input_size,
    const size_t           output_size
) {
    switch (input.get_dtype()) {
        case DType::FLOAT32:
            return dense_impl<float>(
                weights, biases, input, output, input_size, output_size
            );
            break;

        default:
            throw std::runtime_error("Unsupported dtype");
            break;
    }
}

template CUDANet::Tensor& CPU::dense_impl<float>(
    const CUDANet::Tensor& weights,
    const CUDANet::Tensor& biases,
    const CUDANet::Tensor& input,
    CUDANet::Tensor&       output,
    const size_t           input_size,
    const size_t           output_size
);

template <typename T>
CUDANet::Tensor& CPU::dense_impl(
    const CUDANet::Tensor& weights,
    const CUDANet::Tensor& biases,
    const CUDANet::Tensor& input,
    CUDANet::Tensor&       output,
    const size_t           input_size,
    const size_t           output_size
) {
    T* d_weights = static_cast<T*>(weights.device_ptr());
    T* d_biases  = static_cast<T*>(biases.device_ptr());
    T* d_input   = static_cast<T*>(input.device_ptr());
    T* d_output  = static_cast<T*>(output.device_ptr());

    for (size_t o = 0; o < output_size; o++) {
        T out_acc = 0;
        for (size_t i = 0; i < input_size; i++) {
            out_acc += 
                d_weights[o * input_size + i] * d_input[i];
        }
        d_output[o] = out_acc + d_biases[o];
    }

    return output;
}