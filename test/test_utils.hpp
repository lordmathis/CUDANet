#pragma once

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "zetanet.hpp"
#include "gtest/gtest.h"

#ifdef USE_CUDA
#include <cuda_runtime.h>
#endif

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 128
#endif  // BLOCK_SIZE

const std::string FIXTURE_PATH = "fixtures";

struct BackendParams {
    ZetaNet::BackendType type;
    ZetaNet::BackendConfig config;
    std::string name;
};

inline std::vector<BackendParams> get_available_backends() {
    std::vector<BackendParams> backends;

#ifdef USE_CUDA
    backends.push_back({
        ZetaNet::BackendType::CUDA_BACKEND,
        ZetaNet::BackendConfig(),
        "CUDA"
    });
#endif

    backends.push_back({
        ZetaNet::BackendType::CPU_BACKEND,
        ZetaNet::BackendConfig(),
        "CPU"
    });

    return backends;
}

inline std::vector<std::vector<std::string>> load_csv(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open())
        throw std::runtime_error("Cannot open metadata: " + path);

    std::vector<std::vector<std::string>> rows;
    std::string                           line;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        std::istringstream       ss(line);
        std::vector<std::string> fields;
        std::string              field;
        while (std::getline(ss, field, ',')) fields.push_back(field);
        rows.push_back(std::move(fields));
    }
    return rows;
}

template <typename T>
std::vector<T> load_binary(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open())
        throw std::runtime_error("Cannot open fixture: " + path);

    auto byte_count = static_cast<std::size_t>(file.tellg());
    if (byte_count % sizeof(T) != 0)
        throw std::runtime_error(
            "File size not a multiple of element size: " + path
        );

    file.seekg(0);
    std::vector<T> data(byte_count / sizeof(T));
    file.read(
        reinterpret_cast<char*>(data.data()),
        static_cast<std::streamsize>(byte_count)
    );
    return data;
}

inline ZetaNet::DType parse_dtype(const std::vector<std::string>& row) {
    if (row[0] == "float32") return ZetaNet::DType::FLOAT32;
    throw std::runtime_error("Unknown dtype: " + row[0]);
}

template <typename T>
inline ZetaNet::Tensor create_tensor(
    const ZetaNet::Shape& shape,
    ZetaNet::DType        dtype,
    ZetaNet::Backend*     backend,
    const std::vector<T>& data
) {
    auto tensor = ZetaNet::Tensor(shape, dtype, backend);
    tensor.set_data(static_cast<void*>(const_cast<T*>(data.data())));
    return tensor;
}

template <typename T>
inline ZetaNet::Tensor create_output_tensor(
    const ZetaNet::Shape& shape,
    ZetaNet::DType        dtype,
    ZetaNet::Backend*     backend
) {
    auto tensor = ZetaNet::Tensor(shape, dtype, backend);
    tensor.zero();
    return tensor;
}

template <typename T>
using compare_as = std::conditional_t<std::is_same_v<T, double>, double, float>;

template <typename T>
inline constexpr compare_as<T> element_tolerance() {
    if constexpr (std::is_same_v<T, double>) {
        return 1e-6;
    } else if constexpr (sizeof(T) == 2) {  // float16 / __half
        return 1e-2f;
    } else {
        return 1e-4f;
    }
}

template <typename T>
inline void assert_elements_near(
    const std::vector<T>& actual,
    const std::vector<T>& expected
) {
    const compare_as<T> tolerance = element_tolerance<T>();
    for (size_t i = 0; i < actual.size(); ++i) {
        if constexpr (std::is_integral_v<T>) {
            EXPECT_EQ(actual[i], expected[i]);
        } else {
            const compare_as<T> scale = std::max(
                compare_as<T>(1),
                std::abs(static_cast<compare_as<T>>(expected[i]))
            );
            EXPECT_NEAR(
                static_cast<compare_as<T>>(actual[i]),
                static_cast<compare_as<T>>(expected[i]),
                tolerance * scale
            );
        }
    }
}

template <typename T>
inline void verify_output(ZetaNet::Tensor& output, ZetaNet::Tensor& expected) {
#ifdef USE_CUDA
    cudaDeviceSynchronize();
#endif
    auto h_output   = output.to_host<T>();
    auto h_expected = expected.to_host<T>();
    ASSERT_EQ(h_output.size(), h_expected.size());
    assert_elements_near(h_output, h_expected);
}
