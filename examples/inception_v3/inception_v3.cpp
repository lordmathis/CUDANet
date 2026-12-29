#include <cudanet.hpp>

#include <iostream>
#include <string>
#include <vector>

#include "inception_v3.hpp"

int main(int argc, const char *const argv[]) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << "<model_weights_path> <image_path>"
                  << std::endl;
        return 1;
    }

    std::string model_weights_path = argv[1];
    std::string image_path         = argv[2];

    const CUDANet::Shape input_shape{3, 299, 299};
    const int            num_classes = 1000;

    auto backend = CUDANet::BackendFactory::create(
        CUDANet::BackendType::CPU_BACKEND, CUDANet::BackendConfig()
    );

    InceptionV3 net{input_shape, num_classes, backend.get()};

    net.load_weights(model_weights_path);

    std::vector<float> image_data =
        read_and_normalize_image(image_path, 299, input_shape[1]);

    CUDANet::Tensor input{input_shape, backend.get()};
    input.set_data(image_data.data());

    CUDANet::Tensor& output = net.predict(input);
    std::vector<float> output_data = output.to_host<float>();

    int max_index = 0;
    for (size_t i = 1; i < output_data.size(); i++) {
        if (output_data[i] > output_data[max_index]) {
            max_index = i;
        }
    }

    std::string class_label = CUDANet::Utils::IMAGENET_CLASS_MAP.at(max_index);

    std::cout << "Prediction: " << max_index << " " << class_label << std::endl;
    return 0;
}
