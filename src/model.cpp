#include <fstream>
#include <iostream>
#include <iomanip>
#include <string>
#include <unordered_map>
#include <vector>

#include "layer.hpp"
#include "layers/batch_norm.hpp"
#include "safetensors.hpp"

#include "model.hpp"

using namespace ZetaNet;

Model::Model(
    const ZetaNet::Shape input_shape,
    const ZetaNet::Shape output_shape
)
    : in_shape(input_shape),
      out_shape(output_shape),
      layers(std::vector<std::pair<std::string, Layer*>>()),
      layer_map(std::unordered_map<std::string, Layer*>()) {};

Model::~Model() {};

ZetaNet::Tensor& Model::predict(ZetaNet::Tensor& input) {
    ZetaNet::Tensor* current = &input;
    for (const auto& [name, layer_ptr] : layers) {
        current = &(layer_ptr->forward(*current));
    }
    return *current;
}

void Model::register_layer(const std::string& name, Layer* layer) {
    layers.push_back({name, layer});
    layer_map[name] = layer;
}

void Model::register_module(Module& module) {
    for (const auto& [name, layer_ptr] : module.get_layers()) {
        layer_map[name] = layer_ptr;
        layers.push_back({name, layer_ptr});
    }

    return;
}

Layer* Model::get_layer(const std::string& name) {
    return layer_map[name];
}

void Model::load_weights(const std::string& path) {

    std::unordered_map<std::string, safetensors::TensorData> tensor_map = safetensors::load_safetensors(path);

    auto get_tensor_type = [](const std::string& type_str) {
        if (type_str == "weight") return TensorType::WEIGHT;
        if (type_str == "bias") return TensorType::BIAS;
        if (type_str == "running_mean") return TensorType::RUNNING_MEAN;
        if (type_str == "running_var") return TensorType::RUNNING_VAR;
        return TensorType::UNKNOWN;
    };

    for (const auto& [t_name, t_data] : tensor_map) {
        size_t dot = t_name.rfind('.');
        if (dot == std::string::npos) { continue; }

        std::string layer_name = t_name.substr(0, dot);
        std::string type       = t_name.substr(dot + 1);
        auto t_type = get_tensor_type(type);

        if (t_type == TensorType::UNKNOWN) {
            std::cerr << "Unknown tensor type " << type << ", skipping" << std::endl;
            continue;
        }

        if (!layer_map.contains(layer_name)) {
            std::cerr << "Layer: " << t_name
                      << " does not exist, skipping" << std::endl;

            continue;
        }

        Layer* layer = layer_map[layer_name];

        if (layer->get_dtype() != t_data.dtype) {
            std::cerr << "Layer: " << t_name
                      << " dtype (" << to_string(layer->get_dtype())
                      << ") does not match tensor dtype (" << to_string(t_data.dtype)
                      << "), skipping" << std::endl;

            continue;
        }

        const auto& values = t_data.data;

        if (t_type == TensorType::WEIGHT) {
            if (layer->get_weights_size() != values.size()) {
                std::cerr << "Layer: " << layer_name
                            << " has incorrect number of weights, expected "
                            << layer->get_weights_size() << " but got "
                            << values.size() << ", skipping" << std::endl;
                continue;
            }

            layer->set_weights(values.data());
            continue;
        } else if (t_type == TensorType::BIAS) {
            if (layer->get_biases_size() != values.size()) {
                std::cerr << "Layer: " << layer_name
                            << " has incorrect number of biases, expected "
                            << layer->get_biases_size() << " but got "
                            << values.size() << ", skipping" << std::endl;
                continue;
            }

            layer->set_biases(values.data());
            continue;
        }

        Layers::BatchNorm2d* bn_layer = dynamic_cast<Layers::BatchNorm2d*>(layer);
        if (bn_layer == nullptr) {
            continue;
        }

        if (t_type == TensorType::RUNNING_MEAN) {
            if (bn_layer->get_running_mean_size() != values.size()) {
                std::cerr << "Layer: " << layer_name << " has incorrect number of running mean values, expected "
                            << bn_layer->get_running_mean_size() << " but got " << values.size() << ", skipping" << std::endl;
                continue;
            }
            bn_layer->set_running_mean(values.data());
            continue;
        } else if (t_type == TensorType::RUNNING_VAR) {
            if (bn_layer->get_running_var_size() != values.size()) {
                std::cerr << "Layer: " << layer_name << " has incorrect number of running var values, expected "
                            << bn_layer->get_running_var_size() << " but got " << values.size() << ", skipping" << std::endl;
                continue;
            }
            bn_layer->set_running_var(values.data());
            continue;
        }

    }
}

bool Model::validate() {
    bool valid = true;
    ZetaNet::Shape shape = in_shape;

    for (const auto& [name, layer_ptr] : layers) {
        if (layer_ptr->input_shape() != shape) {
            valid = false;
            std::cerr << "Layer: " << name
                      << " has incorrect input shape, expected " << format_shape(shape)
                      << " but got " << format_shape(layer_ptr->input_shape())
                      << std::endl;
            break;
        }

        shape = layer_ptr->output_shape();
    }

    return valid;
}

void Model::print_summary() {
    struct layer_info {
        std::string name;
        std::string input_shape;
        std::string output_shape;
    };

    std::vector<layer_info> layer_infos;

    int max_name_length   = 0;
    int max_input_length  = 0;
    int max_output_length = 0;

    for (const auto& [name, layer_ptr] : layers) {
        layer_info li = {
            name, format_shape(layer_ptr->input_shape()),
            format_shape(layer_ptr->output_shape())
        };
        layer_infos.push_back(li);

        max_name_length = std::max(max_name_length, (int)li.name.size());
        max_input_length =
            std::max(max_input_length, (int)li.input_shape.size());
        max_output_length =
            std::max(max_output_length, (int)li.output_shape.size());
    }

    int row_length = max_name_length + max_input_length + max_output_length + 6;

    std::cout << "Model Summary:" << std::endl              
              << std::string(row_length, '-') << std::endl;

    for (const auto& li : layer_infos) {
        std::cout << std::left
                  << std::setw(max_name_length) << li.name
                  << " | " << std::right
                  << std::setw(max_input_length) << li.input_shape
                  << " | "
                  << std::setw(max_output_length) << li.output_shape
                  << std::endl;
    }
}