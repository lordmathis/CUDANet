#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "layer.hpp"

namespace ZetaNet {

class Module {
  public:
    ZetaNet::Shape input_shape();

    ZetaNet::Shape output_shape();

    void register_layer(const std::string& name, Layer* layer);

    void register_module(Module& module);

    const std::vector<std::pair<std::string, Layer*>>& get_layers() const;

  protected:
    std::vector<std::pair<std::string, Layer*>> layers;

    ZetaNet::Shape in_shape;
    ZetaNet::Shape out_shape;
};

}  // namespace ZetaNet
