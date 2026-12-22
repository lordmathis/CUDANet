#include "cudanet.hpp"
#include "gtest/gtest.h"
#include "test_utils.hpp"

TEST(TestConcatLayer, HandlesCorrectShape) {
    auto backends = get_available_backends();

    for (auto& backend : backends) {
        auto in_shape_a = CUDANet::Shape{128, 128, 3};
        auto in_shape_b = CUDANet::Shape{128, 128, 64};

        auto concat =
            CUDANet::Layers::Concat{in_shape_a, in_shape_b, backend.get()};

        auto expected_shape = CUDANet::Shape{128, 128, 67};
        EXPECT_EQ(concat.output_shape(), expected_shape);
    }
}

TEST(TestConcatLayer, ThrowsExceptionsForIncorrectShapes) {
    auto backends = get_available_backends();

    for (auto& backend : backends) {
        EXPECT_THROW(
            (CUDANet::Layers::Concat{
                CUDANet::Shape{1, 128, 3},
                CUDANet::Shape{2, 128, 3},
                backend.get()
        }),
            CUDANet::InvalidShapeException
        );
        EXPECT_THROW(
            (CUDANet::Layers::Concat{
                CUDANet::Shape{128, 1, 3},
                CUDANet::Shape{128, 2, 3},
                backend.get()
        }),
            CUDANet::InvalidShapeException
        );
    }
}

struct ConcatParams {
    CUDANet::DType dtype;
    size_t         height;
    size_t         width;
    size_t         channels_a;
    size_t         channels_b;
    std::string    input_a_path;
    std::string    input_b_path;
    std::string    expected_path;
};

std::vector<ConcatParams> initialize_concat_params(
    const std::string& csv_relative_path
) {
    std::vector<std::vector<std::string>> rows =
        load_csv(FIXTURE_PATH + csv_relative_path);
    std::vector<ConcatParams> params;
    for (const auto& row : rows) {
        params.push_back(
            {parse_dtype(row), std::stoul(row[1]), std::stoul(row[2]),
             std::stoul(row[3]), std::stoul(row[4]), row[5], row[6], row[7]}
        );
    }
    if (params.empty()) {
        throw std::runtime_error(
            "No test cases found in: " + FIXTURE_PATH + csv_relative_path
        );
    }
    return params;
}

class ConcatForwardTest : public ::testing::TestWithParam<ConcatParams> {};

template <typename T>
void run_concat_forward_test(const ConcatParams params) {
    auto backends = get_available_backends();

    auto input_a_data = load_binary<T>(params.input_a_path);
    auto input_b_data = load_binary<T>(params.input_b_path);

    auto expected_data = load_binary<T>(params.expected_path);

    for (auto& backend : backends) {
        auto shape_a = CUDANet::Shape{
            params.height, params.width, params.channels_a
        };
        auto shape_b = CUDANet::Shape{
            params.height, params.width, params.channels_b
        };
        auto out_shape = CUDANet::Shape{
            params.height, params.width, params.channels_a + params.channels_b
        };

        auto input_a = create_tensor<T>(
            shape_a, params.dtype, backend.get(), input_a_data
        );
        auto input_b = create_tensor<T>(
            shape_b, params.dtype, backend.get(), input_b_data
        );
        auto expected = create_tensor<T>(
            out_shape, params.dtype, backend.get(), expected_data
        );

        auto concat = CUDANet::Layers::Concat(shape_a, shape_b, backend.get());
        auto& output = concat.forward(input_a, input_b);

        verify_output<T>(output, expected);
    }
}

template void run_concat_forward_test<float>(const ConcatParams params);

TEST_P(ConcatForwardTest, LayerForward) {
    auto param = GetParam();
    if (param.dtype == CUDANet::DType::FLOAT32) {
        run_concat_forward_test<float>(param);
    } else {
        GTEST_SKIP() << "Unsupported dtype";
    }
}

INSTANTIATE_TEST_SUITE_P(
    ConcatForwardTestCases,
    ConcatForwardTest,
    testing::ValuesIn(initialize_concat_params("/layers/concat/metadata.csv"))
);
