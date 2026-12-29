#include <stdexcept>
#include <vector>

#include "layers/batch_norm.hpp"
#include "layer.hpp"

using namespace ZetaNet::Layers;

BatchNorm2d::BatchNorm2d(
    ZetaNet::Shape input_shape,
    float          eps,
    ZetaNet::Backend *backend
)
    : BatchNorm2d(input_shape, eps, backend->get_default_dtype(), backend) {}

BatchNorm2d::BatchNorm2d(
    ZetaNet::Shape input_shape,
    float          eps,
    ZetaNet::DType dtype,
    ZetaNet::Backend *backend
)
    : in_shape(input_shape), backend(backend)  {

    if (in_shape.size() != 3) {
        throw InvalidShapeException("input", 3, in_shape.size());
    }

    this->dtype = dtype;

    epsilon = ZetaNet::Tensor({1}, dtype, backend);
    epsilon.set_data(&eps);

    running_mean = ZetaNet::Tensor({in_shape[0]}, dtype, backend);
    running_mean.zero();

    running_var = ZetaNet::Tensor({in_shape[0]}, dtype, backend);
    running_var.fill(1);

    weights = ZetaNet::Tensor({in_shape[0]}, dtype, backend);
    weights.fill(1);

    biases = ZetaNet::Tensor({in_shape[0]}, dtype, backend);
    biases.zero();

    output = ZetaNet::Tensor(in_shape, dtype, backend);
}

BatchNorm2d::~BatchNorm2d() {}

ZetaNet::Tensor& BatchNorm2d::forward(ZetaNet::Tensor& input) {
    output.zero();
    backend->batch_norm(
        input,
        output,
        in_shape,
        weights,
        biases,
        running_mean,
        running_var,
        epsilon
    );
    return output;
}

ZetaNet::Shape BatchNorm2d::input_shape() {
    return in_shape;
}

ZetaNet::Shape BatchNorm2d::output_shape() {
    return in_shape;
}

size_t BatchNorm2d::input_size() {
    return dtype_size(dtype) * in_shape[0] * in_shape[1] * in_shape[2];
}

size_t BatchNorm2d::output_size() {
    return dtype_size(dtype) * in_shape[0] * in_shape[1] * in_shape[2];
}

void BatchNorm2d::set_weights(const void* input) {
    weights.set_data(input);
}

size_t BatchNorm2d::get_weights_size() {
    return weights.size();
}

void BatchNorm2d::set_biases(const void* input) {
    biases.set_data(input);
}

size_t BatchNorm2d::get_biases_size() {
    return biases.size();
}

ZetaNet::DType BatchNorm2d::get_dtype() {
    return dtype;
}

void BatchNorm2d::set_running_mean(const void* input) {
    running_mean.set_data(input);
}

size_t BatchNorm2d::get_running_mean_size() {
    return running_mean.size();
}

void BatchNorm2d::set_running_var(const void* input) {
    running_var.set_data(input);
}

size_t BatchNorm2d::get_running_var_size() {
    return running_var.size();
}