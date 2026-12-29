#include <cudanet.hpp>
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

std::vector<float>
readAndNormalizeImage(const std::string &imagePath, int resizeSize, int cropSize) {
    // Read the image using OpenCV
    cv::Mat image = cv::imread(imagePath, cv::IMREAD_COLOR);
    // Convert the image from BGR to RGB
    cv::cvtColor(image, image, cv::COLOR_BGR2RGB);

    // Calculate the scaling factor
    double scale = std::max(static_cast<double>(resizeSize) / image.cols, static_cast<double>(resizeSize) / image.rows);

    // Resize the image
    cv::Mat resized;
    cv::resize(image, resized, cv::Size(), scale, scale, cv::INTER_AREA);

    // Calculate the cropping coordinates
    int x = (resized.cols - cropSize) / 2;
    int y = (resized.rows - cropSize) / 2;

    // Perform center cropping
    cv::Rect roi(x, y, cropSize, cropSize);
    image = resized(roi);

    // Normalize the image
    image.convertTo(image, CV_32FC3, 1.0 / 255.0);

    cv::Mat mean(image.size(), CV_32FC3, cv::Scalar(0.485, 0.456, 0.406));
    cv::Mat std(image.size(), CV_32FC3, cv::Scalar(0.229, 0.224, 0.225));
    cv::subtract(image, mean, image);
    cv::divide(image, std, image);

    // Convert the 3D image matrix to a 1D array of floats
    std::vector<float> imageData;
    for (int c = 0; c < image.channels(); ++c) {
        for (int i = 0; i < image.rows; ++i) {
            for (int j = 0; j < image.cols; ++j) {
                imageData.push_back(image.at<cv::Vec3f>(i, j)[c]);
            }
        }
    }

    return imageData;
}

struct AlexNet {
    std::unique_ptr<CUDANet::Backend> backend;
    std::vector<std::unique_ptr<CUDANet::Layer>> layers;
    std::unique_ptr<CUDANet::Model> model;
};

AlexNet createModel(
    const CUDANet::Shape input_shape,
    const CUDANet::Shape output_shape
) {
    AlexNet net;
    net.backend = CUDANet::BackendFactory::create(
        CUDANet::BackendType::CPU_BACKEND,
        CUDANet::BackendConfig()
    );
    CUDANet::Backend* backend = net.backend.get();

    net.model = std::make_unique<CUDANet::Model>(input_shape, output_shape);
    CUDANet::Model& model = *net.model;

    auto add_layer = [&](const std::string& name, auto layer) {
        CUDANet::Layer* layer_ptr = layer.get();
        net.layers.push_back(std::move(layer));
        model.register_layer(name, layer_ptr);
    };

    // Block 1
    add_layer(
        "features.0", std::make_unique<CUDANet::Layers::Conv2d>(
            input_shape, CUDANet::Shape{64, 11, 11}, CUDANet::Shape{4, 4},
            CUDANet::Shape{2, 2}, backend
        )
    );
    add_layer(
        "features.1", std::make_unique<CUDANet::Layers::Activation>(
            CUDANet::Layers::RELU, CUDANet::Shape{64 * 56 * 56}, backend
        )
    );
    add_layer(
        "pool1", std::make_unique<CUDANet::Layers::MaxPool2d>(
            CUDANet::Shape{64, 56, 56}, CUDANet::Shape{3, 3},
            CUDANet::Shape{2, 2}, CUDANet::Shape{0, 0}, backend
        )
    );

    // Block 2
    add_layer(
        "features.3", std::make_unique<CUDANet::Layers::Conv2d>(
            CUDANet::Shape{64, 27, 27}, CUDANet::Shape{192, 5, 5},
            CUDANet::Shape{1, 1}, CUDANet::Shape{2, 2}, backend
        )
    );
    add_layer(
        "features.4", std::make_unique<CUDANet::Layers::Activation>(
            CUDANet::Layers::RELU, CUDANet::Shape{192 * 27 * 27}, backend
        )
    );
    add_layer(
        "pool2", std::make_unique<CUDANet::Layers::MaxPool2d>(
            CUDANet::Shape{192, 13, 13}, CUDANet::Shape{3, 3},
            CUDANet::Shape{2, 2}, CUDANet::Shape{0, 0}, backend
        )
    );

    // Block 3
    add_layer(
        "features.6", std::make_unique<CUDANet::Layers::Conv2d>(
            CUDANet::Shape{192, 13, 13}, CUDANet::Shape{384, 3, 3},
            CUDANet::Shape{1, 1}, CUDANet::Shape{1, 1}, backend
        )
    );
    add_layer(
        "features.7", std::make_unique<CUDANet::Layers::Activation>(
            CUDANet::Layers::RELU, CUDANet::Shape{384 * 13 * 13}, backend
        )
    );

    // Block 4
    add_layer(
        "features.8", std::make_unique<CUDANet::Layers::Conv2d>(
            CUDANet::Shape{384, 13, 13}, CUDANet::Shape{256, 3, 3},
            CUDANet::Shape{1, 1}, CUDANet::Shape{1, 1}, backend
        )
    );
    add_layer(
        "features.9", std::make_unique<CUDANet::Layers::Activation>(
            CUDANet::Layers::RELU, CUDANet::Shape{256 * 13 * 13}, backend
        )
    );

    // Block 5
    add_layer(
        "features.10", std::make_unique<CUDANet::Layers::Conv2d>(
            CUDANet::Shape{256, 13, 13}, CUDANet::Shape{256, 3, 3},
            CUDANet::Shape{1, 1}, CUDANet::Shape{1, 1}, backend
        )
    );
    add_layer(
        "features.11", std::make_unique<CUDANet::Layers::Activation>(
            CUDANet::Layers::RELU, CUDANet::Shape{256 * 13 * 13}, backend
        )
    );
    add_layer(
        "pool5", std::make_unique<CUDANet::Layers::MaxPool2d>(
            CUDANet::Shape{256, 13, 13}, CUDANet::Shape{3, 3},
            CUDANet::Shape{2, 2}, CUDANet::Shape{0, 0}, backend
        )
    );

    // Classifier
    add_layer(
        "classifier.1", std::make_unique<CUDANet::Layers::Dense>(
            CUDANet::Shape{256 * 6 * 6}, CUDANet::Shape{4096}, backend
        )
    );
    add_layer(
        "classifier.2", std::make_unique<CUDANet::Layers::Activation>(
            CUDANet::Layers::RELU, CUDANet::Shape{4096}, backend
        )
    );
    add_layer(
        "classifier.4", std::make_unique<CUDANet::Layers::Dense>(
            CUDANet::Shape{4096}, CUDANet::Shape{4096}, backend
        )
    );
    add_layer(
        "classifier.5", std::make_unique<CUDANet::Layers::Activation>(
            CUDANet::Layers::RELU, CUDANet::Shape{4096}, backend
        )
    );
    add_layer(
        "classifier.6", std::make_unique<CUDANet::Layers::Dense>(
            CUDANet::Shape{4096}, output_shape, backend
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
    std::string modelWeightsPath = argv[1];
    std::string imagePath        = argv[2];

    const CUDANet::Shape input_shape{3, 227, 227};
    const CUDANet::Shape output_shape{1000};

    AlexNet net = createModel(input_shape, output_shape);

    net.model->load_weights(modelWeightsPath);

    // Read and normalize the image
    std::vector<float> imageData =
        readAndNormalizeImage(imagePath, input_shape[1], input_shape[2]);

    CUDANet::Tensor input{input_shape, net.backend.get()};
    input.set_data(imageData.data());

    CUDANet::Tensor& output = net.model->predict(input);
    std::vector<float> outputData = output.to_host<float>();

    // Get max index
    int maxIndex = 0;
    for (size_t i = 1; i < outputData.size(); i++) {
        if (outputData[i] > outputData[maxIndex]) {
            maxIndex = i;
        }
    }

    std::string classLabel = CUDANet::Utils::IMAGENET_CLASS_MAP.at(maxIndex);

    std::cout << "Prediction: " << maxIndex << " " << classLabel << std::endl;
    return 0;
}
