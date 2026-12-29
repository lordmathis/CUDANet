#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "layer.hpp"
#include "module.hpp"

namespace ZetaNet {

enum TensorType {
    WEIGHT,
    BIAS,
    RUNNING_MEAN,
    RUNNING_VAR,
    UNKNOWN
};

struct TensorInfo {
    std::string name;
    TensorType  type;
    int         size;
    int         offset;
};

class Model {
  public:
    Model(const ZetaNet::Shape input_shape, const ZetaNet::Shape output_shape);
    ~Model();

    virtual ZetaNet::Tensor& predict(ZetaNet::Tensor& input);

    ZetaNet::Layer* get_layer(const std::string& name);

    void register_layer(const std::string& name, Layer* layer);

    void register_module(Module& module);

    void load_weights(const std::string& path);

    bool validate();

    void print_summary();

  protected:
    ZetaNet::Shape in_shape;
    ZetaNet::Shape out_shape;

    ZetaNet::Tensor output;

    std::vector<std::pair<std::string, Layer*>> layers;
    std::unordered_map<std::string, Layer*>     layer_map;
};

}  // namespace ZetaNet
