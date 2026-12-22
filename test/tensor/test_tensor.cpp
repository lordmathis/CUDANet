#include <vector>

#include "cudanet.hpp"
#include "gtest/gtest.h"
#include "test_utils.hpp"

struct TensorParams {
    CUDANet::DType dtype;
    size_t         size;
    std::string    vector_path;
    std::string    expected_path;
};

std::vector<TensorParams> initialize_tensor_params(
    const std::string& csv_relative_path
) {
    std::vector<std::vector<std::string>> rows =
        load_csv(FIXTURE_PATH + csv_relative_path);
    std::vector<TensorParams> params;
    for (const auto& row : rows) {
        params.push_back(
            {parse_dtype(row), std::stoul(row[1]), row[2], row[3]}
        );
    }
    if (params.empty()) {
        throw std::runtime_error(
            "No test cases found in: " + FIXTURE_PATH + csv_relative_path
        );
    }
    return params;
}

/*

Tensor Max

*/

class TensorMaxTest
    : public ::testing::TestWithParam<std::tuple<TensorParams, BackendParams>> {};

template <typename T>
void run_tensor_max_test(const TensorParams params, const BackendParams bp) {
    auto backend = CUDANet::BackendFactory::create(
        bp.type,
        bp.config
    );

    auto vector_data   = load_binary<T>(params.vector_path);
    auto expected_data = load_binary<T>(params.expected_path);

    auto vector = create_tensor<T>(
        CUDANet::Shape{params.size}, params.dtype, backend.get(),
        vector_data
    );
    auto expected = create_tensor<T>(
        CUDANet::Shape{1}, params.dtype, backend.get(), expected_data
    );

    auto output = create_output_tensor<T>(
        CUDANet::Shape{1}, params.dtype, backend.get()
    );

    backend->max(vector, output);

    verify_output<T>(output, expected);
}

template void run_tensor_max_test<float>(const TensorParams params, const BackendParams bp);

TEST_P(TensorMaxTest, TensorMax) {
    auto [param, bp] = GetParam();
    if (param.dtype == CUDANet::DType::FLOAT32) {
        try {
            run_tensor_max_test<float>(param, bp);
        } catch (const NotImplemented&) {
            GTEST_SKIP() << bp.name << ": max not implemented";
        }
    } else {
        GTEST_SKIP() << "Unsupported dtype";
    }
}

INSTANTIATE_TEST_SUITE_P(
    TensorMaxTestCases,
    TensorMaxTest,
    testing::Combine(
        testing::ValuesIn(initialize_tensor_params("/tensor/max/metadata.csv")),
        testing::ValuesIn(get_available_backends())
    )
);

/*

Tensor Sum

*/

class TensorSumTest
    : public ::testing::TestWithParam<std::tuple<TensorParams, BackendParams>> {};

template <typename T>
void run_tensor_sum_test(const TensorParams params, const BackendParams bp) {
    auto backend = CUDANet::BackendFactory::create(
        bp.type,
        bp.config
    );

    auto vector_data   = load_binary<T>(params.vector_path);
    auto expected_data = load_binary<T>(params.expected_path);

    auto vector = create_tensor<T>(
        CUDANet::Shape{params.size}, params.dtype, backend.get(),
        vector_data
    );
    auto expected = create_tensor<T>(
        CUDANet::Shape{1}, params.dtype, backend.get(), expected_data
    );

    auto output = create_output_tensor<T>(
        CUDANet::Shape{1}, params.dtype, backend.get()
    );

    backend->sum(vector, output);

    verify_output<T>(output, expected);
}

template void run_tensor_sum_test<float>(const TensorParams params, const BackendParams bp);

TEST_P(TensorSumTest, TensorSum) {
    auto [param, bp] = GetParam();
    if (param.dtype == CUDANet::DType::FLOAT32) {
        try {
            run_tensor_sum_test<float>(param, bp);
        } catch (const NotImplemented&) {
            GTEST_SKIP() << bp.name << ": sum not implemented";
        }
    } else {
        GTEST_SKIP() << "Unsupported dtype";
    }
}

INSTANTIATE_TEST_SUITE_P(
    TensorSumTestCases,
    TensorSumTest,
    testing::Combine(
        testing::ValuesIn(initialize_tensor_params("/tensor/sum/metadata.csv")),
        testing::ValuesIn(get_available_backends())
    )
);
