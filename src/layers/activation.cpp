#include <format>
#include <stdexcept>
#include <vector>

#include "layers/activation.hpp"
#include "tensor.hpp"


using namespace ZetaNet::Layers;

Activation::Activation(
    ActivationType        activation,
    const ZetaNet::Shape& shape,
    ZetaNet::Backend*     backend
)
    : Activation(activation, shape, backend->get_default_dtype(), backend) {}

Activation::Activation(
    ActivationType        activation,
    const ZetaNet::Shape& shape,
    ZetaNet::DType        dtype,
    ZetaNet::Backend*     backend
)
    : activation_type(activation),
      shape(shape),
      backend(backend) {
    this->dtype = dtype;
    
    if (shape.size() != 1) {
        throw InvalidShapeException("input", 1, shape.size());
    }

    auto length = shape[0];

    if (activation_type == SOFTMAX) {
        softmax_sum =
            ZetaNet::Tensor({static_cast<size_t>(length)}, dtype, backend);
        tensor_max =
            ZetaNet::Tensor({static_cast<size_t>(length)}, dtype, backend);
    }
}

ZetaNet::Tensor& Activation::forward(ZetaNet::Tensor& input) {
    switch (activation_type) {
        case ActivationType::SIGMOID:
            backend->sigmoid(input);
            break;
        case ActivationType::RELU:
            backend->relu(input);
            break;
        case ActivationType::SOFTMAX:
            backend->softmax(input, tensor_max, softmax_sum);
            break;
        default:
            break;
    }

    return input;
}

ZetaNet::Shape Activation::input_shape() {
    return shape;
}

ZetaNet::Shape Activation::output_shape() {
    return shape;
}

size_t Activation::input_size() {
    return shape[0] * dtype_size(dtype);
}

size_t Activation::output_size() {
    return shape[0] * dtype_size(dtype);
}

void Activation::set_weights(const void* input) {}

size_t Activation::get_weights_size() {
    return 0;
}

void Activation::set_biases(const void* input) {}

size_t Activation::get_biases_size() {
    return 0;
}

ZetaNet::DType Activation::get_dtype() {
    return dtype;
}