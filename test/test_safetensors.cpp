#include "cudanet.hpp"
#include "gtest/gtest.h"
#include "test_utils.hpp"

struct SafetensorsParams {
    std::string name;
    std::string model_path;
    std::string exception;
};

class SafetensorsErrorTest : public ::testing::TestWithParam<std::tuple<SafetensorsParams, BackendParams>> {};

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

std::vector<SafetensorsParams> initialize_safetensor_params(
    const std::string& csv_relative_path
) {
    std::vector<std::vector<std::string>> rows =
        load_csv(FIXTURE_PATH + csv_relative_path);

    std::vector<SafetensorsParams> params;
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
    [](const testing::TestParamInfo<std::tuple<SafetensorsParams, BackendParams>>& info) {
        return std::get<0>(info.param).name + "_" + std::get<1>(info.param).name;
    }
);