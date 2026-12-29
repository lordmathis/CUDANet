#pragma once

#include <cstdio>
#include <set>

#include "backend.hpp"
#include "tensor.hpp"

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 128
#endif  // BLOCK_SIZE

/**
 * @brief CUDA error checking macro
 *
 */
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t result = call;                                             \
        if (result != cudaSuccess) {                                           \
            fprintf(                                                           \
                stderr, "CUDA error at %s:%d code=%d(%s) \"%s\" \n", __FILE__, \
                __LINE__, static_cast<unsigned int>(result),                   \
                cudaGetErrorString(result), #call                              \
            );                                                                 \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

namespace ZetaNet::Backends {

template <DType dtype>
struct cuda_dtype_map;

template <>
struct cuda_dtype_map<DType::FLOAT32> {
    using type = float;
};

class CUDA : public Backend {
  public:
    CUDA(const BackendConfig& config);

    bool  supports_dtype(DType dtype) const override;
    void  set_default_dtype(DType dtype) override;
    DType get_default_dtype() const override;

    static bool is_cuda_available();
    void        initialize();

    // Memory management
    void* allocate(size_t bytes) override;
    void  deallocate(void* ptr) override;

    // Tensor ops dispatchers
    void print(const ZetaNet::Tensor& input) override;
    void zero(ZetaNet::Tensor& input) override;
    void fill(ZetaNet::Tensor& input, int value) override;

    void
    copy_to_device(ZetaNet::Tensor& tensor, const void* data, size_t size) override;

    void copy_to_host(ZetaNet::Tensor& tensor, void* output);

    void sum(const ZetaNet::Tensor& input, ZetaNet::Tensor& sum) override;
    void max(const ZetaNet::Tensor& input, ZetaNet::Tensor& max) override;

    // Layer ops dispatchers
    void relu(ZetaNet::Tensor& tensor) override;
    void sigmoid(ZetaNet::Tensor& tensor) override;
    void softmax(
        ZetaNet::Tensor& tensor,
        ZetaNet::Tensor& temp_max,
        ZetaNet::Tensor& temp_sum
    ) override;

    ZetaNet::Tensor& dense(
        const ZetaNet::Tensor& weights,
        const ZetaNet::Tensor& biases,
        const ZetaNet::Tensor& input,
        ZetaNet::Tensor&       output,
        const size_t           input_size,
        const size_t           output_size
    ) override;

    ZetaNet::Tensor& conv2d(
        const ZetaNet::Tensor& weights,
        const ZetaNet::Tensor& biases,
        const ZetaNet::Tensor& input,
        ZetaNet::Tensor&       output,
        const ZetaNet::Shape   in_shape,
        const ZetaNet::Shape   padding_shape,
        const ZetaNet::Shape   kernel_shape,
        const ZetaNet::Shape   stride_shape,
        const ZetaNet::Shape   out_shape
    ) override;

    ZetaNet::Tensor& max_pool2d(
        const ZetaNet::Tensor& input,
        ZetaNet::Tensor&       output,
        ZetaNet::Shape         input_shape,
        ZetaNet::Shape         pool_shape,
        ZetaNet::Shape         stride_shape,
        ZetaNet::Shape         padding_shape,
        ZetaNet::Shape         output_shape
    ) override;

    ZetaNet::Tensor& avg_pool2d(
        const ZetaNet::Tensor& input,
        ZetaNet::Tensor&       output,
        ZetaNet::Shape         input_shape,
        ZetaNet::Shape         pool_shape,
        ZetaNet::Shape         stride_shape,
        ZetaNet::Shape         padding_shape,
        ZetaNet::Shape         output_shape
    ) override;

    ZetaNet::Tensor& batch_norm(
        const ZetaNet::Tensor& input,
        ZetaNet::Tensor&       output,
        ZetaNet::Shape         input_shape,
        ZetaNet::Tensor&       weights,
        ZetaNet::Tensor&       biases,
        ZetaNet::Tensor&       running_mean,
        ZetaNet::Tensor&       running_var,
        ZetaNet::Tensor&       epsilon
    ) override;

    ZetaNet::Tensor& concat(
        ZetaNet::Tensor& input_a,
        ZetaNet::Tensor& input_b,
        ZetaNet::Tensor& output
    ) override;

    ZetaNet::Tensor& add(
        ZetaNet::Tensor& input_a,
        ZetaNet::Tensor& input_b,
        ZetaNet::Tensor& output
    ) override;

  private:
    int             device_id;
    std::set<DType> supported_dtypes;

    // Tensor ops template impls
    template <typename T>
    void print_impl(const ZetaNet::Tensor& input);

    template <typename T>
    void fill_impl(ZetaNet::Tensor& input, int value);

    template <typename T>
    void copy_to_device_impl(ZetaNet::Tensor& tensor, const void* data, size_t size);

    template <typename T>
    void copy_to_host_impl(ZetaNet::Tensor& tensor, void* data);

    template <typename T>
    void sum_impl(const ZetaNet::Tensor& input, ZetaNet::Tensor& sum);

    template <typename T>
    void max_impl(const ZetaNet::Tensor& input, ZetaNet::Tensor& max);

    // Layer ops template impls
    template <typename T>
    void relu_impl(ZetaNet::Tensor& tensor);

    template <typename T>
    void sigmoid_impl(ZetaNet::Tensor& tensor);

    template <typename T>
    void softmax_impl(
        ZetaNet::Tensor& tensor,
        ZetaNet::Tensor& temp_max,
        ZetaNet::Tensor& temp_sum
    );

    template <typename T>
    ZetaNet::Tensor& dense_impl(
        const ZetaNet::Tensor& weights,
        const ZetaNet::Tensor& biases,
        const ZetaNet::Tensor& input,
        ZetaNet::Tensor&       output,
        const size_t           input_size,
        const size_t           output_size
    );

    template <typename T>
    ZetaNet::Tensor& conv2d_impl(
        const ZetaNet::Tensor& weights,
        const ZetaNet::Tensor& biases,
        const ZetaNet::Tensor& input,
        ZetaNet::Tensor&       output,
        const ZetaNet::Shape   in_shape,
        const ZetaNet::Shape   padding_shape,
        const ZetaNet::Shape   kernel_shape,
        const ZetaNet::Shape   stride_shape,
        const ZetaNet::Shape   out_shape
    );

    template <typename T>
    ZetaNet::Tensor& max_pool2d_impl(
        const ZetaNet::Tensor& input,
        ZetaNet::Tensor&       output,
        ZetaNet::Shape         input_shape,
        ZetaNet::Shape         pool_shape,
        ZetaNet::Shape         stride_shape,
        ZetaNet::Shape         padding_shape,
        ZetaNet::Shape         output_shape
    );

    template <typename T>
    ZetaNet::Tensor& avg_pool2d_impl(
        const ZetaNet::Tensor& input,
        ZetaNet::Tensor&       output,
        ZetaNet::Shape         input_shape,
        ZetaNet::Shape         pool_shape,
        ZetaNet::Shape         stride_shape,
        ZetaNet::Shape         padding_shape,
        ZetaNet::Shape         output_shape
    );

    template <typename T>
    ZetaNet::Tensor& batch_norm_impl(
        const ZetaNet::Tensor& input,
        ZetaNet::Tensor&       output,
        ZetaNet::Shape         input_shape,
        ZetaNet::Tensor&       weights,
        ZetaNet::Tensor&       biases,
        ZetaNet::Tensor&       running_mean,
        ZetaNet::Tensor&       running_var,
        ZetaNet::Tensor&       epsilon
    );

    template <typename T>
    ZetaNet::Tensor& concat_impl(
        ZetaNet::Tensor& input_a,
        ZetaNet::Tensor& input_b,
        ZetaNet::Tensor& output
    );

    template <typename T>
    ZetaNet::Tensor& add_impl(
        ZetaNet::Tensor& input_a,
        ZetaNet::Tensor& input_b,
        ZetaNet::Tensor& output
    );
};

}  // namespace ZetaNet::Backends