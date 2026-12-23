#include "cudanet.hpp"
#include "gtest/gtest.h"
#include "test_utils.hpp"

class TestConcatLayer : public ::testing::TestWithParam<BackendParams> {};

TEST_P(TestConcatLayer, HandlesCorrectShape) {
    auto bp = GetParam();

    auto backend = CUDANet::BackendFactory::create(
        bp.type,
        bp.config
    );

    auto in_shape_a = CUDANet::Shape{3, 128, 128};
    auto in_shape_b = CUDANet::Shape{64, 128, 128};

    auto concat =
        CUDANet::Layers::Concat{in_shape_a, in_shape_b, backend.get()};

    auto expected_shape = CUDANet::Shape{67, 128, 128};
    EXPECT_EQ(concat.output_shape(), expected_shape);
}

TEST_P(TestConcatLayer, ThrowsExceptionsForIncorrectShapes) {
    auto bp = GetParam();

    auto backend = CUDANet::BackendFactory::create(
        bp.type,
        bp.config
    );

    EXPECT_THROW(
        (CUDANet::Layers::Concat{
            CUDANet::Shape{3, 1, 128},
            CUDANet::Shape{3, 2, 128},
            backend.get()
        }),
        CUDANet::InvalidShapeException
    );
    EXPECT_THROW(
        (CUDANet::Layers::Concat{
            CUDANet::Shape{3, 128, 1},
            CUDANet::Shape{3, 128, 2},
            backend.get()
        }),
        CUDANet::InvalidShapeException
    );
}

INSTANTIATE_TEST_SUITE_P(
    TestConcatLayerCases,
    TestConcatLayer,
    testing::ValuesIn(get_available_backends())
);

struct ConcatParams {
    CUDANet::DType dtype;
    size_t         channels_a;
    size_t         channels_b;
    size_t         height;
    size_t         width;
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

class ConcatForwardTest
    : public ::testing::TestWithParam<std::tuple<ConcatParams, BackendParams>> {};

template <typename T>
void run_concat_forward_test(const ConcatParams params, const BackendParams bp) {
    auto backend = CUDANet::BackendFactory::create(
        bp.type,
        bp.config
    );

    auto input_a_data = load_binary<T>(params.input_a_path);
    auto input_b_data = load_binary<T>(params.input_b_path);

    auto expected_data = load_binary<T>(params.expected_path);

    auto shape_a = CUDANet::Shape{
        params.channels_a, params.height, params.width
    };
    auto shape_b = CUDANet::Shape{
        params.channels_b, params.height, params.width
    };
    auto out_shape = CUDANet::Shape{
        params.channels_a + params.channels_b, params.height, params.width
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

template void run_concat_forward_test<float>(const ConcatParams params, const BackendParams bp);

TEST_P(ConcatForwardTest, LayerForward) {
    auto [param, bp] = GetParam();
    if (param.dtype == CUDANet::DType::FLOAT32) {
        try {
            run_concat_forward_test<float>(param, bp);
        } catch (const NotImplemented&) {
            GTEST_SKIP() << bp.name << ": concat not implemented";
        }
    } else {
        GTEST_SKIP() << "Unsupported dtype";
    }
}

INSTANTIATE_TEST_SUITE_P(
    ConcatForwardTestCases,
    ConcatForwardTest,
    testing::Combine(
        testing::ValuesIn(initialize_concat_params("/layers/concat/metadata.csv")),
        testing::ValuesIn(get_available_backends())
    )
);
