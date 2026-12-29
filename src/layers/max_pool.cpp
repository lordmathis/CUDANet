#include <stdexcept>

#include "layers/max_pool.hpp"

using namespace ZetaNet::Layers;

MaxPool2d::MaxPool2d(
    ZetaNet::Shape    input_shape,
    ZetaNet::Shape    pool_shape,
    ZetaNet::Shape    stride_shape,
    ZetaNet::Shape    padding_shape,
    ZetaNet::Backend* backend
)
    : MaxPool2d(input_shape, pool_shape, stride_shape, padding_shape, backend->get_default_dtype(), backend) {}

MaxPool2d::MaxPool2d(
    ZetaNet::Shape    input_shape,
    ZetaNet::Shape    pool_shape,
    ZetaNet::Shape    stride_shape,
    ZetaNet::Shape    padding_shape,
    ZetaNet::DType    dtype,
    ZetaNet::Backend* backend
)
    : in_shape(input_shape),
      pool_shape(pool_shape),
      stride_shape(stride_shape),
      padding_shape(padding_shape),
      backend(backend) {
    if (in_shape.size() != 3) {
        throw InvalidShapeException("input", 3, in_shape.size());
    }

    if (pool_shape.size() != 2) {
        throw InvalidShapeException("pool", 2, pool_shape.size());
    }

    if (stride_shape.size() != 2) {
        throw InvalidShapeException("stride", 2, stride_shape.size());
    }

    if (padding_shape.size() != 2) {
        throw InvalidShapeException("padding", 2, padding_shape.size());
    }

    this->dtype = dtype;

    out_shape = {
        in_shape[0],
        (in_shape[1] + 2 * padding_shape[0] - pool_shape[0]) / stride_shape[0] +
            1,
        (in_shape[2] + 2 * padding_shape[1] - pool_shape[1]) / stride_shape[1] +
            1
    };

    output = ZetaNet::Tensor(
        Shape{out_shape[0], out_shape[1], out_shape[2]},
        dtype, backend
    );
}

MaxPool2d::~MaxPool2d() {}

ZetaNet::Tensor& MaxPool2d::forward(ZetaNet::Tensor& input) {
    output.zero();
    backend->max_pool2d(
        input, output, in_shape, pool_shape, stride_shape, padding_shape,
        out_shape
    );
    return output;
}

ZetaNet::Shape MaxPool2d::input_shape() {
    return in_shape;
}

ZetaNet::Shape MaxPool2d::output_shape() {
    return out_shape;
}

size_t MaxPool2d::input_size() {
    return dtype_size(dtype) * in_shape[0] * in_shape[1] * in_shape[2];
}

size_t MaxPool2d::output_size() {
    return dtype_size(dtype) * out_shape[0] * out_shape[1] * out_shape[2];
}

void MaxPool2d::set_weights(const void* input) {}

size_t MaxPool2d::get_weights_size() {
    return 0;
}

void MaxPool2d::set_biases(const void* input) {}

size_t MaxPool2d::get_biases_size() {
    return 0;
}

ZetaNet::DType MaxPool2d::get_dtype() {
    return dtype;
}