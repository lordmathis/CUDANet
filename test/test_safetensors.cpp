#include "cudanet.hpp"
#include "gtest/gtest.h"
#include "test_utils.hpp"

struct SafetensorsErrorParams {
    std::string name;
    std::string model_path;
    std::string exception;
};

class SafetensorsErrorTest : public ::testing::TestWithParam<std::tuple<SafetensorsErrorParams, BackendParams>> {};

TEST_P(SafetensorsErrorTest, RejectsInvalidFile) {
    auto [sp, bp] = GetParam();

    auto backend = CUDANet::BackendFactory::create(
        bp.type,
        bp.config
    );

    auto model_path = sp.model_path;

    try {
        CUDANet::safetensors::load_safetensors(model_path, *backend);
        FAIL() << "expected SafetensorsException";
    } catch (CUDANet::safetensors::SafetensorsException &e) {
        EXPECT_NE(std::string(e.what()).find(sp.exception), std::string::npos);
    }
}

std::vector<SafetensorsErrorParams> initialize_safetensor_params(
    const std::string& csv_relative_path
) {
    std::vector<std::vector<std::string>> rows =
        load_csv(FIXTURE_PATH + csv_relative_path);

    std::vector<SafetensorsErrorParams> params;
    for (const auto& row : rows) {
        params.push_back({
            row[0],
            row[1],
            row[2]
        });
    }
    if (params.empty()) {
        throw std::runtime_error(
            "No test cases found in: " + FIXTURE_PATH + csv_relative_path
        );
    }
    return params;
}

INSTANTIATE_TEST_SUITE_P(
    SafetensorsErrorCases,
    SafetensorsErrorTest,
    testing::Combine(
        testing::ValuesIn(initialize_safetensor_params("/safetensors/errors/metadata.csv")),
        testing::ValuesIn(get_available_backends())
    ),
    [](const testing::TestParamInfo<std::tuple<SafetensorsErrorParams, BackendParams>>& info) {
        return std::get<0>(info.param).name + "_" + std::get<1>(info.param).name;
    }
);

struct SafetensorsHealthyParams {
    std::string model_path;
};

class SafetensorsHealthyTest : public ::testing::TestWithParam<BackendParams> {};

TEST_P(SafetensorsHealthyTest, ParsesValidFile) {
    auto bp = GetParam();

    auto backend = CUDANet::BackendFactory::create(
        bp.type,
        bp.config
    );

    auto model_path = FIXTURE_PATH + "/safetensors/healthy.safetensors";

    try {
        std::unordered_map<std::string, CUDANet::Tensor> model = CUDANet::safetensors::load_safetensors(model_path, *backend);

        std::unordered_map<std::string, std::vector<size_t>> expected = {
            {"0.weight", {8, 3, 3, 3}},
            {"0.bias",   {8}},
            {"2.weight", {16, 8, 3, 3}},
            {"2.bias",   {16}},
            {"5.weight", {128, 784}},
            {"5.bias",   {128}},
            {"7.weight", {10, 128}},
            {"7.bias",   {10}},
        };

        for (const auto& [key, value] : expected) {
            EXPECT_TRUE(model.contains(key));

            auto parsed_shape = model[key].get_shape();
            auto expectet_shape = CUDANet::Shape{value};

            EXPECT_EQ(parsed_shape, expectet_shape);
        }

    } catch (CUDANet::safetensors::SafetensorsException &e) {
        FAIL() << "Expected no exceptions thrown";
    }
}

INSTANTIATE_TEST_SUITE_P(
    SafetensorsHealthyCases,
    SafetensorsHealthyTest,
    testing::ValuesIn(get_available_backends())
);