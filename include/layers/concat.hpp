#pragma once

#include "layer.hpp"

namespace ZetaNet::Layers {

/**
 * @brief Concatenate layers
 *
 */
class Concat {
  public:

    Concat(const ZetaNet::Shape a_shape, const ZetaNet::Shape b_shape, ZetaNet::Backend *backend);
    Concat(const ZetaNet::Shape a_shape, const ZetaNet::Shape b_shape, ZetaNet::DType dtype, ZetaNet::Backend *backend);

    ~Concat();

    ZetaNet::Tensor& forward(ZetaNet::Tensor& input_a, ZetaNet::Tensor& input_b);

    ZetaNet::Shape output_shape();

  private:
    ZetaNet::Shape a_shape;
    ZetaNet::Shape b_shape;

    ZetaNet::Shape out_shape;
    ZetaNet::Tensor output;

    ZetaNet::Backend *backend;

    ZetaNet::DType dtype;
};

}  // namespace ZetaNet::Layers

