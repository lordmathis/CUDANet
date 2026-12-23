#include "cudanet.hpp"
#include "gtest/gtest.h"
#include "test_utils.hpp"

class TestMaxPool2dLayer : public ::testing::TestWithParam<BackendParams> {};

TEST_P(TestMaxPool2dLayer, HandlesCorrectShape) {
    auto bp = GetParam();

    auto backend = CUDANet::BackendFactory::create(
        bp.type,
        bp.config
    );

    auto input_shape   = CUDANet::Shape{3, 128, 128};
    auto pool_shape    = CUDANet::Shape{2, 2};
    auto stride_shape  = CUDANet::Shape{2, 2};
    auto padding_shape = CUDANet::Shape{0, 0};

    auto max_pool = CUDANet::Layers::MaxPool2d{
        input_shape, pool_shape, stride_shape, padding_shape,
        backend.get()
    };

    EXPECT_EQ(max_pool.input_shape(), input_shape);

    auto expected_output_shape = CUDANet::Shape{3, 64, 64};
    EXPECT_EQ(max_pool.output_shape(), expected_output_shape);

    auto dtype      = backend.get()->get_default_dtype();
    auto dtype_size = CUDANet::dtype_size(dtype);

    EXPECT_EQ(max_pool.input_size(), dtype_size * 128 * 128 * 3);
    EXPECT_EQ(max_pool.output_size(), dtype_size * 64 * 64 * 3);

    EXPECT_EQ(max_pool.get_weights_size(), 0);
    EXPECT_EQ(max_pool.get_biases_size(), 0);
}

TEST_P(TestMaxPool2dLayer, ThrowsExceptionsForIncorrectShapes) {
    auto bp = GetParam();

    auto backend = CUDANet::BackendFactory::create(
        bp.type,
        bp.config
    );

    auto pool_shape    = CUDANet::Shape{2, 2};
    auto stride_shape  = CUDANet::Shape{2, 2};
    auto padding_shape = CUDANet::Shape{0, 0};

    EXPECT_THROW(
        (CUDANet::Layers::MaxPool2d{
            CUDANet::Shape{8, 8},
            pool_shape,
            stride_shape,
            padding_shape,
            backend.get()
        }),
        CUDANet::InvalidShapeException
    );

    auto input_shape = CUDANet::Shape{3, 8, 8};

    EXPECT_THROW(
        (CUDANet::Layers::MaxPool2d{
            input_shape,
            CUDANet::Shape{2, 2, 2},
            stride_shape,
            padding_shape,
            backend.get()
        }),
        CUDANet::InvalidShapeException
    );

    EXPECT_THROW(
        (CUDANet::Layers::MaxPool2d{
            input_shape,
            pool_shape,
            CUDANet::Shape{2, 2, 2},
            padding_shape,
            backend.get()
        }),
        CUDANet::InvalidShapeException
    );

    EXPECT_THROW(
        (CUDANet::Layers::MaxPool2d{
            input_shape,
            pool_shape,
            stride_shape,
            CUDANet::Shape{0},
            backend.get()
        }),
        CUDANet::InvalidShapeException
    );
}

INSTANTIATE_TEST_SUITE_P(
    TestMaxPool2dLayerCases,
    TestMaxPool2dLayer,
    testing::ValuesIn(get_available_backends())
);

struct MaxPool2dParams {
    CUDANet::DType dtype;
    size_t         input_0;
    size_t         input_1;
    size_t         input_2;
    size_t         pool_0;
    size_t         pool_1;
    size_t         stride_0;
    size_t         stride_1;
    size_t         padding_0;
    size_t         padding_1;
    std::string    input_path;
    std::string    expected_path;
};

std::vector<MaxPool2dParams> initialize_max_pool_params(
    const std::string& csv_relative_path
) {
    std::vector<std::vector<std::string>> rows =
        load_csv(FIXTURE_PATH + csv_relative_path);

    std::vector<MaxPool2dParams> params;
    for (const auto& row : rows) {
        params.push_back({
            parse_dtype(row),
            std::stoul(row[1]),
            std::stoul(row[2]),
            std::stoul(row[3]),
            std::stoul(row[4]),
            std::stoul(row[5]),
            std::stoul(row[6]),
            std::stoul(row[7]),
            std::stoul(row[8]),
            std::stoul(row[9]),
            row[10],
            row[11]
        });
    }
    if (params.empty()) {
        throw std::runtime_error(
            "No test cases found in: " + FIXTURE_PATH + csv_relative_path
        );
    }
    return params;
}

class MaxPool2dForwardTest
    : public ::testing::TestWithParam<std::tuple<MaxPool2dParams, BackendParams>> {};

template <typename T>
void run_max_pool_forward_test(const MaxPool2dParams params, const BackendParams bp) {
    auto backend = CUDANet::BackendFactory::create(
        bp.type,
        bp.config
    );

    auto input_data = load_binary<T>(params.input_path);
    auto expected_data = load_binary<T>(params.expected_path);

    auto input_shape = CUDANet::Shape{params.input_0, params.input_1, params.input_2};
    auto pool_shape = CUDANet::Shape{params.pool_0, params.pool_1};
    auto stride_shape = CUDANet::Shape{params.stride_0, params.stride_1};
    auto padding_shape = CUDANet::Shape{params.padding_0, params.padding_1};

    auto max_pool = CUDANet::Layers::MaxPool2d{
        input_shape, pool_shape, stride_shape, padding_shape, backend.get()
    };

    auto input = create_tensor<T>(
        input_shape, params.dtype, backend.get(),
        input_data
    );

    auto output_shape = max_pool.output_shape();
    auto expected = create_tensor<T>(
        output_shape, params.dtype, backend.get(),
        expected_data
    );

    auto& output = max_pool.forward(input);

    verify_output<T>(output, expected);
}

template void run_max_pool_forward_test<float>(const MaxPool2dParams params, const BackendParams bp);

TEST_P(MaxPool2dForwardTest, LayerForward) {
    auto [param, bp] = GetParam();
    if (param.dtype == CUDANet::DType::FLOAT32) {
        try {
            run_max_pool_forward_test<float>(param, bp);
        } catch (const NotImplemented&) {
            GTEST_SKIP() << bp.name << ": max pool not implemented";
        }
    } else {
        GTEST_SKIP() << "Unsupported dtype";
    }
}

INSTANTIATE_TEST_SUITE_P(
    MaxPool2dForwardTestCases,
    MaxPool2dForwardTest,
    testing::Combine(
        testing::ValuesIn(
            initialize_max_pool_params("/layers/max_pool/metadata.csv")
        ),
        testing::ValuesIn(get_available_backends())
    )
);
