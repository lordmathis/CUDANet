#pragma once

#include <array>
#include <stdexcept>
#include <string>

#include "tensor.hpp"
#include "backend.hpp"
#include "layer.hpp"

namespace ZetaNet::Layers {

/**
 * @brief Activation functions
 * 
 * SIGMOID: Sigmoid
 * RELU: Rectified Linear Unit
 * SOFTMAX: Softmax
 *
 */
enum ActivationType { SIGMOID, RELU, SOFTMAX, NONE };

/**
 * @brief Array of all activation functions
 * 
 */
constexpr std::array ALL_ACTIVATIONS = {
    SIGMOID,
    RELU,
    SOFTMAX,
    NONE,
};

inline ActivationType str2at(const std::string& activation_type) {
    if (activation_type == "sigmoid") {
        return SIGMOID;
    }
    if (activation_type == "relu") {
        return RELU;
    }
    if (activation_type == "softmax") {
        return SOFTMAX;
    }
    if (activation_type == "none") {
        return NONE;
    }
    throw std::runtime_error("Unknown activation type: " + activation_type);
}

/**
 * @brief Utility class that performs activation
 * 
 */
class Activation : public ZetaNet::Layer {
  public:

    Activation() = default;

    Activation(ActivationType activation, const ZetaNet::Shape &shape, ZetaNet::Backend* backend);
    Activation(ActivationType activation, const ZetaNet::Shape &shape, ZetaNet::DType dtype, ZetaNet::Backend* backend);

    ~Activation() = default;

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
    ZetaNet::Backend* backend;
    ActivationType activation_type;
    ZetaNet::Shape shape;

    ZetaNet::Tensor softmax_sum;
    ZetaNet::Tensor tensor_max;
};

}  // namespace ZetaNet::Layers
