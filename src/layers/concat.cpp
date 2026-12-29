#include "layers/concat.hpp"

using namespace ZetaNet::Layers;

Concat::Concat(const ZetaNet::Shape a_shape, const ZetaNet::Shape b_shape, ZetaNet::Backend *backend)
    : Concat(a_shape, b_shape, backend->get_default_dtype(), backend) {}

Concat::Concat(const ZetaNet::Shape a_shape, const ZetaNet::Shape b_shape, ZetaNet::DType dtype, ZetaNet::Backend *backend)
    : a_shape(a_shape), b_shape(b_shape), backend(backend), dtype(dtype) {
    if (a_shape[1] != b_shape[1] || a_shape[2] != b_shape[2]) {
        throw InvalidShapeException(
            "Concat requires matching height and width dimensions", a_shape,
            b_shape
        );
    }

    out_shape = {a_shape[0] + b_shape[0], a_shape[1], a_shape[2]};
    output = ZetaNet::Tensor(out_shape, dtype, backend);
}

Concat::~Concat() {}

ZetaNet::Tensor& Concat::forward(ZetaNet::Tensor& input_a, ZetaNet::Tensor& input_b) {
    output.zero();
    backend->concat(
        input_a,
        input_b,
        output
    );
    return output;
}

ZetaNet::Shape Concat::output_shape() {
    return out_shape;
}