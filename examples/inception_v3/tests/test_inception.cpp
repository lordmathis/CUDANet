#include <gtest/gtest.h>

#include <inception_v3.hpp>

#include "test_utils.hpp"

TEST(InceptionBlocks, BasicConv2d) {
    auto backend = CUDANet::BackendFactory::create(
        CUDANet::BackendType::CPU_BACKEND, CUDANet::BackendConfig()
    );
    auto block = std::make_unique<BasicConv2d>(
        CUDANet::Shape{3, 4, 4}, CUDANet::Shape{32, 3, 3}, CUDANet::Shape{2, 2},
        CUDANet::Shape{0, 0}, "", backend.get()
    );
    run_block_test(std::move(block), backend.get(), "basic_conv2d");
}

TEST(InceptionBlocks, InceptionA) {
    auto backend = CUDANet::BackendFactory::create(
        CUDANet::BackendType::CPU_BACKEND, CUDANet::BackendConfig()
    );
    auto block = std::make_unique<InceptionA>(
        CUDANet::Shape{3, 4, 4}, 6, "", backend.get()
    );
    run_block_test(std::move(block), backend.get(), "inception_a");
}

TEST(InceptionBlocks, InceptionB) {
    auto backend = CUDANet::BackendFactory::create(
        CUDANet::BackendType::CPU_BACKEND, CUDANet::BackendConfig()
    );
    auto block = std::make_unique<InceptionB>(
        CUDANet::Shape{3, 4, 4}, "", backend.get()
    );
    run_block_test(std::move(block), backend.get(), "inception_b");
}

TEST(InceptionBlocks, InceptionC) {
    auto backend = CUDANet::BackendFactory::create(
        CUDANet::BackendType::CPU_BACKEND, CUDANet::BackendConfig()
    );
    auto block = std::make_unique<InceptionC>(
        CUDANet::Shape{3, 4, 4}, 64, "", backend.get()
    );
    run_block_test(std::move(block), backend.get(), "inception_c");
}

TEST(InceptionBlocks, InceptionD) {
    auto backend = CUDANet::BackendFactory::create(
        CUDANet::BackendType::CPU_BACKEND, CUDANet::BackendConfig()
    );
    auto block = std::make_unique<InceptionD>(
        CUDANet::Shape{3, 4, 4}, "", backend.get()
    );
    run_block_test(std::move(block), backend.get(), "inception_d");
}

TEST(InceptionBlocks, InceptionE) {
    auto backend = CUDANet::BackendFactory::create(
        CUDANet::BackendType::CPU_BACKEND, CUDANet::BackendConfig()
    );
    auto block = std::make_unique<InceptionE>(
        CUDANet::Shape{3, 4, 4}, "", backend.get()
    );
    run_block_test(std::move(block), backend.get(), "inception_e");
}
