#include <cmath>

#include "backend/cpu/cpu.hpp"
#include "tensor.hpp"

using namespace ZetaNet::Backends;

ZetaNet::Tensor& CPU::batch_norm(
    const ZetaNet::Tensor& input,
    ZetaNet::Tensor&       output,
    ZetaNet::Shape         input_shape,
    ZetaNet::Tensor&       weights,
    ZetaNet::Tensor&       biases,
    ZetaNet::Tensor&       running_mean,
    ZetaNet::Tensor&       running_var,
    ZetaNet::Tensor&       epsilon
) {
    switch (input.get_dtype()) {
        case DType::FLOAT32:
            return batch_norm_impl<float>(
                input, output, input_shape, weights, biases, running_mean,
                running_var, epsilon
            );
            break;

        default:
            throw std::runtime_error("Unsupported dtype");
            break;
    }
}

template ZetaNet::Tensor& CPU::batch_norm_impl<float>(
    const ZetaNet::Tensor& input,
    ZetaNet::Tensor&       output,
    ZetaNet::Shape         input_shape,
    ZetaNet::Tensor&       weights,
    ZetaNet::Tensor&       biases,
    ZetaNet::Tensor&       running_mean,
    ZetaNet::Tensor&       running_var,
    ZetaNet::Tensor&       epsilon
);

template <typename T>
ZetaNet::Tensor& CPU::batch_norm_impl(
    const ZetaNet::Tensor& input,
    ZetaNet::Tensor&       output,
    ZetaNet::Shape         input_shape,
    ZetaNet::Tensor&       weights,
    ZetaNet::Tensor&       biases,
    ZetaNet::Tensor&       running_mean,
    ZetaNet::Tensor&       running_var,
    ZetaNet::Tensor&       epsilon
) {
    T* d_input = static_cast<T*>(input.device_ptr());
    T* d_output = static_cast<T*>(output.device_ptr());

    T* d_weights = static_cast<T*>(weights.device_ptr());
    T* d_biases = static_cast<T*>(biases.device_ptr());

    T* d_run_mean = static_cast<T*>(running_mean.device_ptr());
    T* d_run_var = static_cast<T*>(running_var.device_ptr());

    T* d_epsilon = static_cast<T*>(epsilon.device_ptr());

    auto in_channels = input_shape[0];
    auto in_height = input_shape[1];
    auto in_width = input_shape[2];

    for (size_t c = 0; c < in_channels; c++) {
        for (size_t i = 0; i < in_height * in_width; i++) {
            auto input_idx = c * in_height * in_width + i;
            T x_hat = (d_input[input_idx] - d_run_mean[c]) / std::sqrt(d_run_var[c] + d_epsilon[0]);
            d_output[input_idx] = d_weights[c] * x_hat + d_biases[c];
        }
    }

    return output;
}
