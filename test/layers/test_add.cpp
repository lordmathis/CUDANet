#include "cudanet.hpp"
#include "gtest/gtest.h"
#include "test_utils.hpp"

TEST(TestAddLayer, HandlesCorrectShape) {
    auto backends = get_available_backends();

    for (auto& backend : backends) {
        auto shape = CUDANet::Shape{128};

        EXPECT_NO_THROW((CUDANet::Layers::Add{shape, shape, backend.get()}));
    }
}

TEST(TestAddLayer, ThrowsExceptionsForIncorrectShapes) {
    auto backends = get_available_backends();

    for (auto& backend : backends) {
        EXPECT_THROW(
            (CUDANet::Layers::Add{
                CUDANet::Shape{1},
                CUDANet::Shape{1, 1},
                backend.get()
        }),
            CUDANet::InvalidShapeException
        );
    }
}

struct AddParams {
    CUDANet::DType dtype;
    size_t         size;
    std::string    input_a_path;
    std::string    input_b_path;
    std::string    expected_path;
};

std::vector<AddParams> initialize_add_params(const std::string& csv_relative_path
) {
    std::vector<std::vector<std::string>> rows =
        load_csv(FIXTURE_PATH + csv_relative_path);
    std::vector<AddParams> params;
    for (const auto& row : rows) {
        params.push_back(
            {parse_dtype(row), std::stoul(row[1]), row[2], row[3], row[4]}
        );
    }
    if (params.empty()) {
        throw std::runtime_error(
            "No test cases found in: " + FIXTURE_PATH + csv_relative_path
        );
    }
    return params;
}

class AddForwardTest : public ::testing::TestWithParam<AddParams> {};

template <typename T>
void run_add_forward_test(const AddParams params) {
    auto backends = get_available_backends();

    auto input_a_data = load_binary<T>(params.input_a_path);
    auto input_b_data = load_binary<T>(params.input_b_path);

    auto expected_data = load_binary<T>(params.expected_path);

    for (auto& backend : backends) {
        auto shape = CUDANet::Shape{params.size};

        auto input_a = create_tensor<T>(
            shape, params.dtype, backend.get(), input_a_data
        );
        auto input_b = create_tensor<T>(
            shape, params.dtype, backend.get(), input_b_data
        );
        auto expected = create_tensor<T>(
            shape, params.dtype, backend.get(), expected_data
        );

        auto add = CUDANet::Layers::Add(shape, shape, backend.get());

        auto& output = add.forward(input_a, input_b);
        verify_output<T>(output, expected);
    }
}

template void run_add_forward_test<float>(const AddParams params);

TEST_P(AddForwardTest, LayerForward) {
    auto param = GetParam();
    if (param.dtype == CUDANet::DType::FLOAT32) {
        run_add_forward_test<float>(param);
    } else {
        GTEST_SKIP() << "Unsupported dtype";
    }
}

INSTANTIATE_TEST_SUITE_P(
    AddForwardTestCases,
    AddForwardTest,
    testing::ValuesIn(initialize_add_params("/layers/add/metadata.csv"))
);
