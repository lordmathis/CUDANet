#pragma once

#include "shape.hpp"
#include "tensor.hpp"

namespace ZetaNet::Layers {

class Add {
  public:
    Add(ZetaNet::Shape a_shape, ZetaNet::Shape b_shape, ZetaNet::Backend* backend);
    Add(ZetaNet::Shape a_shape, ZetaNet::Shape b_shape, ZetaNet::DType dtype, ZetaNet::Backend* backend);

    ~Add();

    ZetaNet::Tensor&
    forward(ZetaNet::Tensor& input_a, ZetaNet::Tensor& input_b);

  private:
    ZetaNet::Shape out_shape;
    ZetaNet::Tensor output;

    ZetaNet::Backend *backend;

    ZetaNet::DType dtype;
};

}  // namespace ZetaNet::Layers
