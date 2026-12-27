#include "cudanet.hpp"
#include "gtest/gtest.h"
#include "test_utils.hpp"

class ModelTest : public ::testing::TestWithParam<BackendParams> {};

TEST_P(ModelTest, LoadsWeights) {
    auto bp = GetParam();

    auto backend = CUDANet::BackendFactory::create(
        bp.type,
        bp.config
    );

    std::string weights_path = FIXTURE_PATH + "/model/model.safetensors";

    CUDANet::Model model{
        CUDANet::Shape{1, 28, 28},
        CUDANet::Shape{10}
    };

    CUDANet::Layers::Conv2d conv1{
        CUDANet::Shape{1, 28, 28},
        CUDANet::Shape{8, 3, 3},
        CUDANet::Shape{1, 1},
        CUDANet::Shape{1, 1},
        backend.get()
    };
    CUDANet::Layers::BatchNorm2d bn1{
        CUDANet::Shape{8, 28, 28},
        1e-5f,
        backend.get()
    };
    CUDANet::Layers::Activation relu1{
        CUDANet::Layers::RELU,
        CUDANet::Shape{8 * 28 * 28},
        backend.get()
    };

    CUDANet::Layers::Conv2d conv2{
        CUDANet::Shape{8, 28, 28},
        CUDANet::Shape{16, 3, 3},
        CUDANet::Shape{2, 2},
        CUDANet::Shape{1, 1},
        backend.get()
    };
    CUDANet::Layers::BatchNorm2d bn2{
        CUDANet::Shape{16, 14, 14},
        1e-5f,
        backend.get()
    };
    CUDANet::Layers::Activation relu2{
        CUDANet::Layers::RELU,
        CUDANet::Shape{16 * 14 * 14},
        backend.get()
    };

    CUDANet::Layers::Dense fc1{
        CUDANet::Shape{16 * 14 * 14},
        CUDANet::Shape{128},
        backend.get()
    };
    CUDANet::Layers::Activation relu3{
        CUDANet::Layers::RELU,
        CUDANet::Shape{128},
        backend.get()
    };
    CUDANet::Layers::Dense fc2{
        CUDANet::Shape{128},
        CUDANet::Shape{10},
        backend.get()
    };

    model.register_layer("conv1", &conv1);
    model.register_layer("bn1", &bn1);
    model.register_layer("relu1", &relu1);
    model.register_layer("conv2", &conv2);
    model.register_layer("bn2", &bn2);
    model.register_layer("relu2", &relu2);
    // TODO: flatten between conv feature map and Dense
    model.register_layer("fc1", &fc1);
    model.register_layer("relu3", &relu3);
    model.register_layer("fc2", &fc2);

    EXPECT_NO_THROW(model.load_weights(weights_path));
}

INSTANTIATE_TEST_SUITE_P(
    ModelTestCases,
    ModelTest,
    testing::ValuesIn(get_available_backends())
);