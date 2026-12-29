#pragma once

#include <vector>

#include "shape.hpp"
#include "tensor.hpp"

#define ZETANET_SAME_PADDING(inputSize, kernelSize, stride) \
    ((stride - 1) * inputSize - stride + kernelSize) / 2;


namespace ZetaNet {

/**
 * @brief Basic Layer
 *
 */
class Layer {
  protected:
    ZetaNet::DType dtype;
  public:

    virtual ~Layer(){};

    virtual ZetaNet::Tensor& forward(ZetaNet::Tensor &input) = 0;
    
    virtual ZetaNet::Shape input_shape() = 0;

    virtual ZetaNet::Shape output_shape() = 0;

    virtual size_t input_size() = 0;

    virtual size_t output_size() = 0;

    virtual void set_weights(const void *input) = 0;

    virtual size_t get_weights_size() = 0;

    virtual void set_biases(const void *input) = 0;

    virtual size_t get_biases_size() = 0;

    virtual ZetaNet::DType get_dtype() = 0;
};

}  // namespace ZetaNet
