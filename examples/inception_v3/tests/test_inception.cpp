#include <gtest/gtest.h>

#include <inception_v3.hpp>

#include "test_utils.hpp"

TEST(InceptionBlocks, BasicConv2d) {
    auto backend = ZetaNet::BackendFactory::create(
        ZetaNet::BackendType::CPU_BACKEND, ZetaNet::BackendConfig()
    );
    auto block = std::make_unique<BasicConv2d>(
        ZetaNet::Shape{3, 4, 4}, ZetaNet::Shape{32, 3, 3}, ZetaNet::Shape{2, 2},
        ZetaNet::Shape{0, 0}, "", backend.get()
    );
    run_block_test(std::move(block), backend.get(), "basic_conv2d");
}

TEST(InceptionBlocks, InceptionA) {
    auto backend = ZetaNet::BackendFactory::create(
        ZetaNet::BackendType::CPU_BACKEND, ZetaNet::BackendConfig()
    );
    auto block = std::make_unique<InceptionA>(
        ZetaNet::Shape{3, 4, 4}, 6, "", backend.get()
    );
    run_block_test(std::move(block), backend.get(), "inception_a");
}

TEST(InceptionBlocks, InceptionB) {
    auto backend = ZetaNet::BackendFactory::create(
        ZetaNet::BackendType::CPU_BACKEND, ZetaNet::BackendConfig()
    );
    auto block = std::make_unique<InceptionB>(
        ZetaNet::Shape{3, 4, 4}, "", backend.get()
    );
    run_block_test(std::move(block), backend.get(), "inception_b");
}

TEST(InceptionBlocks, InceptionC) {
    auto backend = ZetaNet::BackendFactory::create(
        ZetaNet::BackendType::CPU_BACKEND, ZetaNet::BackendConfig()
    );
    auto block = std::make_unique<InceptionC>(
        ZetaNet::Shape{3, 4, 4}, 64, "", backend.get()
    );
    run_block_test(std::move(block), backend.get(), "inception_c");
}

TEST(InceptionBlocks, InceptionD) {
    auto backend = ZetaNet::BackendFactory::create(
        ZetaNet::BackendType::CPU_BACKEND, ZetaNet::BackendConfig()
    );
    auto block = std::make_unique<InceptionD>(
        ZetaNet::Shape{3, 4, 4}, "", backend.get()
    );
    run_block_test(std::move(block), backend.get(), "inception_d");
}

TEST(InceptionBlocks, InceptionE) {
    auto backend = ZetaNet::BackendFactory::create(
        ZetaNet::BackendType::CPU_BACKEND, ZetaNet::BackendConfig()
    );
    auto block = std::make_unique<InceptionE>(
        ZetaNet::Shape{3, 4, 4}, "", backend.get()
    );
    run_block_test(std::move(block), backend.get(), "inception_e");
}
