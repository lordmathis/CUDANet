#include <cmath>

#include "backend/cpu/cpu.hpp"
#include "tensor.hpp"

using namespace CUDANet::Backends;

void CPU::relu(Tensor& tensor) {
    switch (tensor.get_dtype()) {
        case DType::FLOAT32:
            relu_impl<float>(tensor);
            break;

        default:
            throw std::runtime_error("Unsupported dtype");
            break;
    }
}

template void CPU::relu_impl<float>(Tensor& tensor);

template <typename T>
void CPU::relu_impl(Tensor& tensor) {
    auto lenght = tensor.numel();
    T* d_ptr = static_cast<T*>(tensor.device_ptr());

    for (size_t i = 0; i < lenght; i++) {
        if (d_ptr[i] < 0) {
            d_ptr[i] = 0;
        }
    }
}

void CPU::sigmoid(CUDANet::Tensor& tensor) {
    switch (tensor.get_dtype()) {
        case DType::FLOAT32:
            sigmoid_impl<float>(tensor);
            break;

        default:
            throw std::runtime_error("Unsupported dtype");
            break;
    }
}

template void CPU::sigmoid_impl<float>(Tensor& tensor);

template <typename T>
void CPU::sigmoid_impl(CUDANet::Tensor& tensor) {
    auto lenght = tensor.numel();
    T* d_ptr = static_cast<T*>(tensor.device_ptr());

    for (size_t i = 0; i < lenght; i++) {
        d_ptr[i] = 1 / (1 + exp(-d_ptr[i]));
    }
}

void CPU::softmax(Tensor& tensor, Tensor& temp_max, Tensor& temp_sum) {
    switch (tensor.get_dtype()) {
        case DType::FLOAT32:
            softmax_impl<float>(tensor, temp_max, temp_sum);
            break;

        default:
            throw std::runtime_error("Unsupported dtype");
            break;
    }
}

template void
CPU::softmax_impl<float>(Tensor& tensor, Tensor& temp_max, Tensor& temp_sum);

template <typename T>
void CPU::softmax_impl(Tensor& tensor, Tensor& temp_max, Tensor& temp_sum) {
    max(tensor, temp_max);

    auto lenght = tensor.numel();
    T* d_ptr = static_cast<T*>(tensor.device_ptr());
    T* max_ptr = static_cast<T*>(temp_max.device_ptr());

    for (size_t i = 0; i < lenght; i++) {
        d_ptr[i] = exp(d_ptr[i] - max_ptr[0]);
    }

    sum(tensor, temp_sum);
    T* sum_ptr = static_cast<T*>(temp_sum.device_ptr());

    for (size_t i = 0; i < lenght; i++) {
        d_ptr[i] /= sum_ptr[0];
    }


}
