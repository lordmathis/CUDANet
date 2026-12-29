#include "layers/add.hpp"

using namespace ZetaNet::Layers;


Add::Add(ZetaNet::Shape a_shape, ZetaNet::Shape b_shape, ZetaNet::Backend* backend)
    : Add(a_shape, b_shape, backend->get_default_dtype(), backend) {}

Add::Add(ZetaNet::Shape a_shape, ZetaNet::Shape b_shape, ZetaNet::DType dtype, ZetaNet::Backend* backend)
    : backend(backend), dtype(dtype) {
    if (a_shape != b_shape) {
        throw InvalidShapeException(
            "Add requires matching dimensions", a_shape, b_shape
        );
    }

    out_shape = a_shape;
    output = ZetaNet::Tensor(out_shape, dtype, backend);
}

Add::~Add() {}

ZetaNet::Tensor&
Add::forward(ZetaNet::Tensor& input_a, ZetaNet::Tensor& input_b) {
    output.zero();
    backend->add(
        input_a,
        input_b,
        output
    );
    return output;
}
