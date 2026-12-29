#pragma once

#include "layer.hpp"

namespace ZetaNet::Layers {

class MaxPool2d : public ZetaNet::Layer {
  public:
    MaxPool2d(
        ZetaNet::Shape        input_shape,
        ZetaNet::Shape        pool_shape,
        ZetaNet::Shape        stride_shape,
        ZetaNet::Shape        padding_shape,
        ZetaNet::Backend* backend
    );
    MaxPool2d(
        ZetaNet::Shape        input_shape,
        ZetaNet::Shape        pool_shape,
        ZetaNet::Shape        stride_shape,
        ZetaNet::Shape        padding_shape,
        ZetaNet::DType        dtype,
        ZetaNet::Backend* backend
    );
    ~MaxPool2d();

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
    ZetaNet::Shape in_shape;

    ZetaNet::Shape pool_shape;
    ZetaNet::Shape stride_shape;
    ZetaNet::Shape padding_shape;

    ZetaNet::Shape out_shape;
    ZetaNet::Tensor output;

    ZetaNet::Backend *backend;
};

}  // namespace ZetaNet::Layers
