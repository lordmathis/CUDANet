#include "cudanet.hpp"
#include "gtest/gtest.h"
#include "test_utils.hpp"

class TestActivationLayer : public ::testing::TestWithParam<BackendParams> {};

TEST_P(TestActivationLayer, HandlesCorrectShape) {
    auto bp = GetParam();

    auto backend = CUDANet::BackendFactory::create(
        bp.type,
        bp.config
    );

    for (auto activation_type : CUDANet::Layers::ALL_ACTIVATIONS) {
        auto in_shape  = CUDANet::Shape{128};

        auto activation = CUDANet::Layers::Activation{
            activation_type,
            in_shape,
            backend.get()
        };

        EXPECT_EQ(activation.input_shape(), in_shape);
        EXPECT_EQ(activation.output_shape(), in_shape);

        auto dtype      = backend.get()->get_default_dtype();
        auto dtype_size = CUDANet::dtype_size(dtype);

        EXPECT_EQ(activation.input_size(), in_shape[0] * dtype_size);
        EXPECT_EQ(activation.output_size(), in_shape[0] * dtype_size);
    }
}

TEST_P(TestActivationLayer, ThrowsExceptionsForIncorrectShapes) {
    auto bp = GetParam();

    auto backend = CUDANet::BackendFactory::create(
        bp.type,
        bp.config
    );

    for (auto activation_type : CUDANet::Layers::ALL_ACTIVATIONS) {
        EXPECT_THROW(
            (CUDANet::Layers::Activation{
                activation_type,
                CUDANet::Shape{1, 1},
                backend.get()
            }),
            CUDANet::InvalidShapeException
        );
    }
}

INSTANTIATE_TEST_SUITE_P(
    TestActivationLayerCases,
    TestActivationLayer,
    testing::ValuesIn(get_available_backends())
);

struct ActivationParams {
    CUDANet::DType                  dtype;
    CUDANet::Layers::ActivationType activation_type;
    size_t                          size;
    std::string                     input_path;
    std::string                     expected_path;
};

std::vector<ActivationParams> initialize_activation_params(
    const std::string& csv_relative_path
) {
    std::vector<std::vector<std::string>> rows =
        load_csv(FIXTURE_PATH + csv_relative_path);
    std::vector<ActivationParams> params;
    for (const auto& row : rows) {
        params.push_back(
            {parse_dtype(row),
             CUDANet::Layers::str2at(row[1]), std::stoul(row[2]), row[3], row[4]}
        );
    }
    if (params.empty()) {
        throw std::runtime_error(
            "No test cases found in: " + FIXTURE_PATH + csv_relative_path
        );
    }
    return params;
}

class ActivationForwardTest
    : public ::testing::TestWithParam<std::tuple<ActivationParams, BackendParams>> {};

template <typename T>
void run_activation_forward_test(const ActivationParams params, const BackendParams bp) {
    auto backend = CUDANet::BackendFactory::create(
        bp.type,
        bp.config
    );

    auto input_data    = load_binary<T>(params.input_path);
    auto expected_data = load_binary<T>(params.expected_path);

    auto shape = CUDANet::Shape{params.size};

    auto input = create_tensor<T>(
        shape, params.dtype, backend.get(), input_data
    );
    auto expected = create_tensor<T>(
        shape, params.dtype, backend.get(), expected_data
    );

    auto activation = CUDANet::Layers::Activation{
        params.activation_type, shape, backend.get()
    };

    auto& output = activation.forward(input);

    verify_output<T>(output, expected);
}

template void run_activation_forward_test<float>(const ActivationParams params, const BackendParams bp);

TEST_P(ActivationForwardTest, LayerForward) {
    auto [param, bp] = GetParam();
    if (param.dtype == CUDANet::DType::FLOAT32) {
        try {
            run_activation_forward_test<float>(param, bp);
        } catch (const NotImplemented&) {
            GTEST_SKIP() << bp.name << ": activation not implemented";
        }
    } else {
        GTEST_SKIP() << "Unsupported dtype";
    }
}

INSTANTIATE_TEST_SUITE_P(
    ActivationForwardTestCases,
    ActivationForwardTest,
    testing::Combine(
        testing::ValuesIn(
            initialize_activation_params("/layers/activation/metadata.csv")
        ),
        testing::ValuesIn(get_available_backends())
    )
);
