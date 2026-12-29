#include <zetanet.hpp>
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

std::vector<float>
read_and_normalize_image(const std::string &image_path, int resize_size, int crop_size) {
    // Read the image using OpenCV
    cv::Mat image = cv::imread(image_path, cv::IMREAD_COLOR);
    // Convert the image from BGR to RGB
    cv::cvtColor(image, image, cv::COLOR_BGR2RGB);

    // Calculate the scaling factor
    double scale = std::max(static_cast<double>(resize_size) / image.cols, static_cast<double>(resize_size) / image.rows);

    // Resize the image
    cv::Mat resized;
    cv::resize(image, resized, cv::Size(), scale, scale, cv::INTER_AREA);

    // Calculate the cropping coordinates
    int x = (resized.cols - crop_size) / 2;
    int y = (resized.rows - crop_size) / 2;

    // Perform center cropping
    cv::Rect roi(x, y, crop_size, crop_size);
    image = resized(roi);

    // Normalize the image
    image.convertTo(image, CV_32FC3, 1.0 / 255.0);

    cv::Mat mean(image.size(), CV_32FC3, cv::Scalar(0.485, 0.456, 0.406));
    cv::Mat std(image.size(), CV_32FC3, cv::Scalar(0.229, 0.224, 0.225));
    cv::subtract(image, mean, image);
    cv::divide(image, std, image);

    // Convert the 3D image matrix to a 1D array of floats
    std::vector<float> image_data;
    for (int c = 0; c < image.channels(); ++c) {
        for (int i = 0; i < image.rows; ++i) {
            for (int j = 0; j < image.cols; ++j) {
                image_data.push_back(image.at<cv::Vec3f>(i, j)[c]);
            }
        }
    }

    return image_data;
}

struct AlexNet {
    std::unique_ptr<ZetaNet::Backend> backend;
    std::vector<std::unique_ptr<ZetaNet::Layer>> layers;
    std::unique_ptr<ZetaNet::Model> model;
};

AlexNet create_model(
    const ZetaNet::Shape input_shape,
    const ZetaNet::Shape output_shape
) {
    AlexNet net;
    net.backend = ZetaNet::BackendFactory::create(
        ZetaNet::BackendType::CPU_BACKEND,
        ZetaNet::BackendConfig()
    );
    ZetaNet::Backend* backend = net.backend.get();

    net.model = std::make_unique<ZetaNet::Model>(input_shape, output_shape);
    ZetaNet::Model& model = *net.model;

    auto add_layer = [&](const std::string& name, auto layer) {
        ZetaNet::Layer* layer_ptr = layer.get();
        net.layers.push_back(std::move(layer));
        model.register_layer(name, layer_ptr);
    };

    // Block 1
    add_layer(
        "features.0", std::make_unique<ZetaNet::Layers::Conv2d>(
            input_shape, ZetaNet::Shape{64, 11, 11}, ZetaNet::Shape{4, 4},
            ZetaNet::Shape{2, 2}, backend
        )
    );
    add_layer(
        "features.1", std::make_unique<ZetaNet::Layers::Activation>(
            ZetaNet::Layers::RELU, ZetaNet::Shape{64 * 56 * 56}, backend
        )
    );
    add_layer(
        "pool1", std::make_unique<ZetaNet::Layers::MaxPool2d>(
            ZetaNet::Shape{64, 56, 56}, ZetaNet::Shape{3, 3},
            ZetaNet::Shape{2, 2}, ZetaNet::Shape{0, 0}, backend
        )
    );

    // Block 2
    add_layer(
        "features.3", std::make_unique<ZetaNet::Layers::Conv2d>(
            ZetaNet::Shape{64, 27, 27}, ZetaNet::Shape{192, 5, 5},
            ZetaNet::Shape{1, 1}, ZetaNet::Shape{2, 2}, backend
        )
    );
    add_layer(
        "features.4", std::make_unique<ZetaNet::Layers::Activation>(
            ZetaNet::Layers::RELU, ZetaNet::Shape{192 * 27 * 27}, backend
        )
    );
    add_layer(
        "pool2", std::make_unique<ZetaNet::Layers::MaxPool2d>(
            ZetaNet::Shape{192, 27, 27}, ZetaNet::Shape{3, 3},
            ZetaNet::Shape{2, 2}, ZetaNet::Shape{0, 0}, backend
        )
    );

    // Block 3
    add_layer(
        "features.6", std::make_unique<ZetaNet::Layers::Conv2d>(
            ZetaNet::Shape{192, 13, 13}, ZetaNet::Shape{384, 3, 3},
            ZetaNet::Shape{1, 1}, ZetaNet::Shape{1, 1}, backend
        )
    );
    add_layer(
        "features.7", std::make_unique<ZetaNet::Layers::Activation>(
            ZetaNet::Layers::RELU, ZetaNet::Shape{384 * 13 * 13}, backend
        )
    );

    // Block 4
    add_layer(
        "features.8", std::make_unique<ZetaNet::Layers::Conv2d>(
            ZetaNet::Shape{384, 13, 13}, ZetaNet::Shape{256, 3, 3},
            ZetaNet::Shape{1, 1}, ZetaNet::Shape{1, 1}, backend
        )
    );
    add_layer(
        "features.9", std::make_unique<ZetaNet::Layers::Activation>(
            ZetaNet::Layers::RELU, ZetaNet::Shape{256 * 13 * 13}, backend
        )
    );

    // Block 5
    add_layer(
        "features.10", std::make_unique<ZetaNet::Layers::Conv2d>(
            ZetaNet::Shape{256, 13, 13}, ZetaNet::Shape{256, 3, 3},
            ZetaNet::Shape{1, 1}, ZetaNet::Shape{1, 1}, backend
        )
    );
    add_layer(
        "features.11", std::make_unique<ZetaNet::Layers::Activation>(
            ZetaNet::Layers::RELU, ZetaNet::Shape{256 * 13 * 13}, backend
        )
    );
    add_layer(
        "pool5", std::make_unique<ZetaNet::Layers::MaxPool2d>(
            ZetaNet::Shape{256, 13, 13}, ZetaNet::Shape{3, 3},
            ZetaNet::Shape{2, 2}, ZetaNet::Shape{0, 0}, backend
        )
    );

    // Classifier
    add_layer(
        "classifier.1", std::make_unique<ZetaNet::Layers::Dense>(
            ZetaNet::Shape{256 * 6 * 6}, ZetaNet::Shape{4096}, backend
        )
    );
    add_layer(
        "classifier.2", std::make_unique<ZetaNet::Layers::Activation>(
            ZetaNet::Layers::RELU, ZetaNet::Shape{4096}, backend
        )
    );
    add_layer(
        "classifier.4", std::make_unique<ZetaNet::Layers::Dense>(
            ZetaNet::Shape{4096}, ZetaNet::Shape{4096}, backend
        )
    );
    add_layer(
        "classifier.5", std::make_unique<ZetaNet::Layers::Activation>(
            ZetaNet::Layers::RELU, ZetaNet::Shape{4096}, backend
        )
    );
    add_layer(
        "classifier.6", std::make_unique<ZetaNet::Layers::Dense>(
            ZetaNet::Shape{4096}, output_shape, backend
        )
    );

    return net;
}

int main(int argc, const char *const argv[]) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << "<model_weights_path> <image_path>"
                  << std::endl;
        return 1;  // Return error code indicating incorrect usage
    }

    // Path to the image file
    std::string model_weights_path = argv[1];
    std::string image_path        = argv[2];

    const ZetaNet::Shape input_shape{3, 227, 227};
    const ZetaNet::Shape output_shape{1000};

    AlexNet net = create_model(input_shape, output_shape);

    net.model->load_weights(model_weights_path);

    // Read and normalize the image
    std::vector<float> image_data =
        read_and_normalize_image(image_path, 256, input_shape[1]);

    ZetaNet::Tensor input{input_shape, net.backend.get()};
    input.set_data(image_data.data());

    ZetaNet::Tensor& output = net.model->predict(input);
    std::vector<float> output_data = output.to_host<float>();

    // Get max index
    int max_index = 0;
    for (size_t i = 1; i < output_data.size(); i++) {
        if (output_data[i] > output_data[max_index]) {
            max_index = i;
        }
    }

    std::string class_label = ZetaNet::Utils::IMAGENET_CLASS_MAP.at(max_index);

    std::cout << "Prediction: " << max_index << " " << class_label << std::endl;
    return 0;
}
