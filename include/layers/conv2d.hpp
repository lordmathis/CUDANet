#pragma once

#include "layer.hpp"

namespace ZetaNet::Layers {

/**
 * @brief 2D convolutional layer
 *
 */
class Conv2d : public ZetaNet::Layer {
  public:
    Conv2d(
        ZetaNet::Shape    input_shape,
        ZetaNet::Shape    kernel_shape,
        ZetaNet::Shape    stride_shape,
        ZetaNet::Shape    padding_shape,
        ZetaNet::Backend* backend
    );
    Conv2d(
        ZetaNet::Shape    input_shape,
        ZetaNet::Shape    kernel_shape,
        ZetaNet::Shape    stride_shape,
        ZetaNet::Shape    padding_shape,
        ZetaNet::DType    dtype,
        ZetaNet::Backend* backend
    );

    ~Conv2d();

    ZetaNet::Tensor& forward(ZetaNet::Tensor& input) override;

    ZetaNet::Shape input_shape() override;

    ZetaNet::Shape output_shape() override;

    size_t input_size() override;

    size_t output_size();

    void set_weights(const void* input) override;

    size_t get_weights_size() override;

    void set_biases(const void* input) override;

    size_t get_biases_size() override;

    ZetaNet::DType get_dtype() override;

    ZetaNet::Shape get_padding_shape();

  private:
    ZetaNet::Backend* backend;

    ZetaNet::Shape in_shape;
    ZetaNet::Shape out_shape;

    ZetaNet::Shape kernel_shape;
    ZetaNet::Shape stride_shape;
    ZetaNet::Shape padding_shape;

    ZetaNet::Tensor weights;
    ZetaNet::Tensor biases;

    ZetaNet::Tensor output;
};

}  // namespace ZetaNet::Layers
