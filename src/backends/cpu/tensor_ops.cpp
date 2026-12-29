#include <iostream>
#include <limits>
#include <cstring>

#include "backend.hpp"
#include "backend/cpu/cpu.hpp"

using namespace ZetaNet::Backends;

void CPU::print(const ZetaNet::Tensor &input) {
    switch (input.get_dtype()) {
    case DType::FLOAT32:
        print_impl<float>(input);
        break;

    default:
        throw std::runtime_error("Unsupported dtype");
        break;
    }
}

template void CPU::print_impl<float> (const ZetaNet::Tensor &input);

template <typename T>
void CPU::print_impl(const ZetaNet::Tensor &input) {
    auto length = input.numel();
    T* d_ptr = static_cast<T*>(input.device_ptr());
    for (size_t i = 0; i < length; ++i) {
        std::cout << d_ptr[i] << ", ";
    }

    std::cout << std::endl;
}

void CPU::zero(ZetaNet::Tensor &input) {
    fill(input, 0);
}

void CPU::fill(ZetaNet::Tensor &input, int value) {
    switch (input.get_dtype()) {
    case DType::FLOAT32:
        fill_impl<float>(input, value);
        break;

    default:
        throw std::runtime_error("Unsupported dtype");
        break;
    }
}

template void CPU::fill_impl<float>(ZetaNet::Tensor &input, int value);

template <typename T>
void CPU::fill_impl(ZetaNet::Tensor &input, int value) {
    auto length = input.numel();
    T* d_ptr = static_cast<T*>(input.device_ptr());
    for (size_t i = 0; i < length; ++i) {
        d_ptr[i] = value;
    }
}

void CPU::copy_to_device(ZetaNet::Tensor &tensor, const void *data, size_t size) {
    switch (tensor.get_dtype()) {
    case DType::FLOAT32:
        copy_to_device_impl<float>(tensor, data, size);
        break;

    default:
        throw std::runtime_error("Unsupported dtype");
        break;
    }
}

template void CPU::copy_to_device_impl<float>(ZetaNet::Tensor &tensor, const void *data, size_t size);

template <typename T>
void CPU::copy_to_device_impl(ZetaNet::Tensor &tensor, const void *data, size_t size) {
    if (size > tensor.size()) {
        throw std::runtime_error("Size of data exceeds tensor size");
    }
    auto d_ptr = tensor.device_ptr();
    std::memcpy(d_ptr, data, size);
}

void CPU::copy_to_host(ZetaNet::Tensor &tensor, void* output) {
    switch (tensor.get_dtype()) {
    case DType::FLOAT32:
        copy_to_host_impl<float>(tensor, output);
        break;
    default:
        throw std::runtime_error("Unsupported dtype");
        break;
    }
}

template void CPU::copy_to_host_impl<float>(ZetaNet::Tensor &tensor, void* output);

template <typename T>
void CPU::copy_to_host_impl(ZetaNet::Tensor &tensor, void* output) {
    std::memcpy(output, tensor.device_ptr(), tensor.size());
}

void CPU::sum(const ZetaNet::Tensor &input, ZetaNet::Tensor &sum) {
    switch (input.get_dtype()) {
    case DType::FLOAT32:
        sum_impl<float>(input, sum);
        break;

    default:
        throw std::runtime_error("Unsupported dtype");
        break;
    }
}

template void CPU::sum_impl<float>(const ZetaNet::Tensor &input, ZetaNet::Tensor &sum);

template <typename T>
void CPU::sum_impl(const ZetaNet::Tensor &input, ZetaNet::Tensor &sum) {
    auto length = input.numel();
    T result = 0;
    T* input_ptr = static_cast<T*>(input.device_ptr());

    for (size_t i = 0; i < length; i++) {
        result += input_ptr[i];
    }

    T* sum_ptr = static_cast<T*>(sum.device_ptr());
    sum_ptr[0] = result;
}

void CPU::max(const ZetaNet::Tensor &input, ZetaNet::Tensor &max) {
    switch (input.get_dtype()) {
    case DType::FLOAT32:
        max_impl<float>(input, max);
        break;

    default:
        throw std::runtime_error("Unsupported dtype");
        break;
    }
}

template void CPU::max_impl<float>(const ZetaNet::Tensor &input, ZetaNet::Tensor &max);

template <typename T>
void CPU::max_impl(const ZetaNet::Tensor &input, ZetaNet::Tensor &max) {
    auto length = input.numel();
    T result = std::numeric_limits<T>::lowest();
    T* input_ptr = static_cast<T*>(input.device_ptr());

    for (size_t i = 0; i < length; i++) {
        if (input_ptr[i] > result) {
            result = input_ptr[i];
        }
    }

    T* max_ptr = static_cast<T*>(max.device_ptr());
    max_ptr[0] = result;
}
