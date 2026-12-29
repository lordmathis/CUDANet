#include <algorithm>

#include "module.hpp"

using namespace ZetaNet;

ZetaNet::Shape Module::input_shape() {
    return in_shape;
}

ZetaNet::Shape Module::output_shape() {
    return out_shape;
}

void Module::register_layer(const std::string& name, Layer* layer) {
    layers.push_back({name, layer});
}

void Module::register_module(Module& module) {
    for (const auto& moduleLayer : module.get_layers()) {
        layers.push_back({moduleLayer.first, moduleLayer.second});
    }
}

const std::vector<std::pair<std::string, Layer*>>&
Module::get_layers() const {
    return layers;
}
