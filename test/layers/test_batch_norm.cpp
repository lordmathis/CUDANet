#include "cudanet.hpp"
#include "gtest/gtest.h"
#include "test_utils.hpp"

TEST(TestBatchNorm2dLayer, HandlesCorrectShape) {
    auto backends = get_available_backends();

    for (auto& backend : backends) {
        auto input_shape = CUDANet::Shape{128, 128, 3};
        auto epsilon     = 1e-5f;

        auto batch_norm = CUDANet::Layers::BatchNorm2d{
            input_shape, epsilon, backend.get()
        };

        EXPECT_EQ(batch_norm.input_shape(), input_shape);
        EXPECT_EQ(batch_norm.output_shape(), input_shape);

        auto dtype      = backend.get()->get_default_dtype();
        auto dtype_size = CUDANet::dtype_size(dtype);

        EXPECT_EQ(batch_norm.get_weights_size(), dtype_size * 3);
        EXPECT_EQ(batch_norm.get_biases_size(), dtype_size * 3);
        EXPECT_EQ(batch_norm.get_running_mean_size(), dtype_size * 3);
        EXPECT_EQ(batch_norm.get_running_var_size(), dtype_size * 3);

        EXPECT_EQ(batch_norm.input_size(), dtype_size * 128 * 128 * 3);
        EXPECT_EQ(batch_norm.output_size(), dtype_size * 128 * 128 * 3);
    }
}

TEST(TestBatchNorm2dLayer, ThrowsExceptionsForIncorrectShapes) {
    auto backends = get_available_backends();
    for (auto& backend : backends) {
        EXPECT_THROW(
            (CUDANet::Layers::BatchNorm2d{
                CUDANet::Shape{8, 8},
                1e-5f,
                backend.get()
            }),
            CUDANet::InvalidShapeException
        );
    }
}

struct BatchNorm2dParams {
    CUDANet::DType dtype;
    size_t         input_0;
    size_t         input_1;
    size_t         input_2;
    float          epsilon;
    std::string    weights_path;
    std::string    biases_path;
    std::string    running_mean_path;
    std::string    running_var_path;
    std::string    input_path;
    std::string    expected_path;
};

std::vector<BatchNorm2dParams> initialize_batch_norm_params(
    const std::string& csv_relative_path
) {
    std::vector<std::vector<std::string>> rows =
        load_csv(FIXTURE_PATH + csv_relative_path);

    std::vector<BatchNorm2dParams> params;
    for (const auto& row : rows) {
        params.push_back({
            parse_dtype(row),
            std::stoul(row[1]),
            std::stoul(row[2]),
            std::stoul(row[3]),
            std::stof(row[4]),
            row[5],
            row[6],
            row[7],
            row[8],
            row[9],
            row[10]
        });
    }
    if (params.empty()) {
        throw std::runtime_error(
            "No test cases found in: " + FIXTURE_PATH + csv_relative_path
        );
    }
    return params;
}

class BatchNorm2dForwardTest
    : public ::testing::TestWithParam<BatchNorm2dParams> {};

template <typename T>
void run_batch_norm_forward_test(const BatchNorm2dParams params) {
    auto backends = get_available_backends();

    auto weights_data  = load_binary<T>(params.weights_path);
    auto bias_data     = load_binary<T>(params.biases_path);

    auto running_mean_data = load_binary<T>(params.running_mean_path);
    auto running_var_data  = load_binary<T>(params.running_var_path);

    auto input_data    = load_binary<T>(params.input_path);
    auto expected_data = load_binary<T>(params.expected_path);

    auto input_shape = CUDANet::Shape{params.input_0, params.input_1, params.input_2};

    for (auto& backend : backends) {
        auto batch_norm = CUDANet::Layers::BatchNorm2d{
            input_shape, params.epsilon, backend.get()
        };

        batch_norm.set_weights(weights_data.data());
        batch_norm.set_biases(bias_data.data());

        batch_norm.set_running_mean(running_mean_data.data());
        batch_norm.set_running_var(running_var_data.data());

        auto input = create_tensor<T>(
            input_shape, params.dtype, backend.get(),
            input_data
        );
        auto expected = create_tensor<T>(
            input_shape, params.dtype, backend.get(),
            expected_data
        );

        auto& output = batch_norm.forward(input);

        verify_output<T>(output, expected);
    }
}

template void run_batch_norm_forward_test<float>(const BatchNorm2dParams params);

TEST_P(BatchNorm2dForwardTest, LayerForward) {
    auto param = GetParam();
    if (param.dtype == CUDANet::DType::FLOAT32) {
        run_batch_norm_forward_test<float>(param);
    } else {
        GTEST_SKIP() << "Unsupported dtype";
    }
}

INSTANTIATE_TEST_SUITE_P(
    BatchNorm2dForwardTestCases,
    BatchNorm2dForwardTest,
    testing::ValuesIn(
        initialize_batch_norm_params("/layers/batch_norm/metadata.csv")
    )
);
