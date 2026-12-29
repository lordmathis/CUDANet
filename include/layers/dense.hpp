#pragma once

#include "backend.hpp"
#include "layer.hpp"

namespace ZetaNet::Layers {

/**
 * @brief Dense (fully connected) layer
 *
 */
class Dense : public ZetaNet::Layer {
  public:

    Dense(ZetaNet::Shape input_shape, ZetaNet::Shape output_shape, ZetaNet::Backend *backend);
    Dense(ZetaNet::Shape input_shape, ZetaNet::Shape output_shape, ZetaNet::DType dtype, ZetaNet::Backend *backend);

    ~Dense();

    ZetaNet::Tensor& forward(ZetaNet::Tensor &input) override;

    ZetaNet::Shape input_shape() override;

    ZetaNet::Shape output_shape() override;

    size_t input_size() override;

    size_t output_size() override;

    void set_weights(const void *input) override;

    size_t get_weights_size() override;

    void set_biases(const void *input) override;

    size_t get_biases_size() override;

    ZetaNet::DType get_dtype() override;

  private:
    ZetaNet::Backend *backend;

    ZetaNet::Shape in_shape;
    ZetaNet::Shape out_shape;

    ZetaNet::Tensor weights;
    ZetaNet::Tensor biases;

    ZetaNet::Tensor output;
};

}  // namespace ZetaNet::Layers

