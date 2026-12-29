#include "zetanet.hpp"
#include "gtest/gtest.h"
#include "test_utils.hpp"

class ModelTest : public ::testing::TestWithParam<BackendParams> {};

TEST_P(ModelTest, LoadsWeights) {
    auto bp = GetParam();

    auto backend = ZetaNet::BackendFactory::create(
        bp.type,
        bp.config
    );

    std::string weights_path = FIXTURE_PATH + "/model/model.safetensors";

    ZetaNet::Model model{
        ZetaNet::Shape{1, 28, 28},
        ZetaNet::Shape{10}
    };

    ZetaNet::Layers::Conv2d conv1{
        ZetaNet::Shape{1, 28, 28},
        ZetaNet::Shape{8, 3, 3},
        ZetaNet::Shape{1, 1},
        ZetaNet::Shape{1, 1},
        backend.get()
    };
    ZetaNet::Layers::BatchNorm2d bn1{
        ZetaNet::Shape{8, 28, 28},
        1e-5f,
        backend.get()
    };
    ZetaNet::Layers::Activation relu1{
        ZetaNet::Layers::RELU,
        ZetaNet::Shape{8 * 28 * 28},
        backend.get()
    };

    ZetaNet::Layers::Conv2d conv2{
        ZetaNet::Shape{8, 28, 28},
        ZetaNet::Shape{16, 3, 3},
        ZetaNet::Shape{2, 2},
        ZetaNet::Shape{1, 1},
        backend.get()
    };
    ZetaNet::Layers::BatchNorm2d bn2{
        ZetaNet::Shape{16, 14, 14},
        1e-5f,
        backend.get()
    };
    ZetaNet::Layers::Activation relu2{
        ZetaNet::Layers::RELU,
        ZetaNet::Shape{16 * 14 * 14},
        backend.get()
    };

    ZetaNet::Layers::Dense fc1{
        ZetaNet::Shape{16 * 14 * 14},
        ZetaNet::Shape{128},
        backend.get()
    };
    ZetaNet::Layers::Activation relu3{
        ZetaNet::Layers::RELU,
        ZetaNet::Shape{128},
        backend.get()
    };
    ZetaNet::Layers::Dense fc2{
        ZetaNet::Shape{128},
        ZetaNet::Shape{10},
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