#include "backend/cpu/cpu.hpp"
#include "tensor.hpp"

using namespace CUDANet::Backends;

CUDANet::Tensor& CPU::add(
    CUDANet::Tensor& input_a,
    CUDANet::Tensor& input_b,
    CUDANet::Tensor& output
) {
    switch (input_a.get_dtype()) {
        case DType::FLOAT32:
            return add_impl<float>(
                input_a, input_b, output
            );
            break;

        default:
            throw std::runtime_error("Unsupported dtype");
            break;
    }
}

template CUDANet::Tensor& CPU::add_impl<float>(
    CUDANet::Tensor& input_a,
    CUDANet::Tensor& input_b,
    CUDANet::Tensor& output
);

template <typename T>
CUDANet::Tensor& CPU::add_impl(
    CUDANet::Tensor& input_a,
    CUDANet::Tensor& input_b,
    CUDANet::Tensor& output
) {
    T* d_input_a = static_cast<T*>(input_a.device_ptr());
    T* d_input_b = static_cast<T*>(input_b.device_ptr());
    T* d_output = static_cast<T*>(output.device_ptr());

    auto lenght = input_a.numel();
    
    for (size_t i = 0; i < lenght; i++) {
        d_output[i] = d_input_a[i] + d_input_b[i];
    }

    return output;
}
