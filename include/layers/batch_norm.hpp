#pragma once

#include "layer.hpp"

namespace ZetaNet::Layers {

class BatchNorm2d : public ZetaNet::Layer {
  public:
    BatchNorm2d(ZetaNet::Shape input_shape, float epsilon, ZetaNet::Backend *backend);
    BatchNorm2d(ZetaNet::Shape input_shape, float epsilon, ZetaNet::DType dtype, ZetaNet::Backend *backend);

    ~BatchNorm2d();

    ZetaNet::Tensor& forward(ZetaNet::Tensor& input) override;

    ZetaNet::Shape input_shape() override;

    ZetaNet::Shape output_shape() override;

    size_t input_size() override;

    size_t output_size() override;

    void set_weights(const void* input) override;

    size_t get_weights_size() override;

    void set_biases(const void* input) override;

    size_t get_biases_size() override;

    ZetaNet::DType get_dtype() override;

    void set_running_mean(const void* input);

    size_t get_running_mean_size();

    void set_running_var(const void* input);

    size_t get_running_var_size();

  private:
    ZetaNet::Shape  in_shape;
    ZetaNet::Tensor epsilon;

    ZetaNet::Tensor running_mean;
    ZetaNet::Tensor running_var;

    ZetaNet::Tensor weights;
    ZetaNet::Tensor biases;

    ZetaNet::Tensor output;

    ZetaNet::Backend *backend;
};

}  // namespace ZetaNet::Layers
