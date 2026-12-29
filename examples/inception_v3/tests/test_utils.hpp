#pragma once

#include <algorithm>
#include <cmath>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "cudanet.hpp"
#include "gtest/gtest.h"

#ifndef INCEPTION_FIXTURE_ROOT
#define INCEPTION_FIXTURE_ROOT "fixtures"
#endif

inline const std::string FIXTURES_PATH = INCEPTION_FIXTURE_ROOT;

template <typename T>
std::vector<T> load_binary(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open())
        throw std::runtime_error("Cannot open fixture: " + path);

    auto byte_count = static_cast<std::size_t>(file.tellg());
    file.seekg(0, std::ios::beg);
    std::vector<T>  data(byte_count / sizeof(T));
    file.read(
        reinterpret_cast<char*>(data.data()),
        static_cast<std::streamsize>(byte_count)
    );
    if (file.gcount() != static_cast<std::streamsize>(byte_count)) {
        throw std::runtime_error("Short read: " + path);
    }
    return data;
}

template <typename T>
void verify_output(CUDANet::Tensor& output, const std::vector<T>& expected) {
    auto actual = output.to_host<T>();
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        const float scale = std::max(1.0f, std::abs(expected[i]));
        EXPECT_NEAR(actual[i], expected[i], 1e-4f * scale);
    }
}

template <typename Block>
void run_block_test(
    std::unique_ptr<Block> block,
    CUDANet::Backend*      backend,
    const std::string&     name
) {
    auto input_shape = block->input_shape();

    auto input_data =
        load_binary<float>(FIXTURES_PATH + "/" + name + "/input.bin");
    auto expected_data =
        load_binary<float>(FIXTURES_PATH + "/" + name + "/expected.bin");

    CUDANet::Model model{input_shape, block->output_shape()};
    model.register_module(*block);
    model.load_weights(FIXTURES_PATH + "/" + name + "/weights.safetensors");

    auto input = CUDANet::Tensor(input_shape, CUDANet::DType::FLOAT32, backend);
    input.set_data(input_data.data());

    CUDANet::Tensor& output = block->forward(input);
    verify_output(output, expected_data);
}
