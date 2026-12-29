#include <cstring>

#include "backend/cpu/cpu.hpp"
#include "tensor.hpp"

using namespace ZetaNet::Backends;

ZetaNet::Tensor& CPU::concat(
    ZetaNet::Tensor& input_a,
    ZetaNet::Tensor& input_b,
    ZetaNet::Tensor& output
) {
    switch (input_a.get_dtype()) {
        case DType::FLOAT32:
            return concat_impl<float>(
                input_a, input_b, output
            );
            break;

        default:
            throw std::runtime_error("Unsupported dtype");
            break;
    }
}

template ZetaNet::Tensor& CPU::concat_impl<float>(
    ZetaNet::Tensor& input_a,
    ZetaNet::Tensor& input_b,
    ZetaNet::Tensor& output
);

template <typename T>
ZetaNet::Tensor& CPU::concat_impl(
    ZetaNet::Tensor& input_a,
    ZetaNet::Tensor& input_b,
    ZetaNet::Tensor& output
) {
    T* d_input_a = static_cast<T*>(input_a.device_ptr());
    T* d_input_b = static_cast<T*>(input_b.device_ptr());
    T* d_output = static_cast<T*>(output.device_ptr());

    std::memcpy(d_output, d_input_a, input_a.size());
    std::memcpy(d_output + input_a.numel(), d_input_b, input_b.size());

    return output;
}
