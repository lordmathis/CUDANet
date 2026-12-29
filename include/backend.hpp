#pragma once

#include <memory>
#include <optional>

#include "shape.hpp"
#include "exceptions.hpp"

namespace ZetaNet {

// Forward declarations
class Backend;
class Tensor;
enum class DType;

enum BackendType { CUDA_BACKEND, CPU_BACKEND };

struct BackendConfig {
    int device_id = 0;
};

class BackendFactory {
  public:
    static std::unique_ptr<Backend> create(BackendType backend_type, const BackendConfig& config);
};

class Backend {
  protected:
    std::optional<DType> default_dtype;
  public:

    // Dtypes
    virtual bool supports_dtype(DType dtype) const = 0;
    virtual void set_default_dtype(DType dtype) = 0;
    virtual DType get_default_dtype() const = 0;

    // Memory management
    virtual void* allocate(size_t bytes) = 0;
    virtual void  deallocate(void* ptr)  = 0;

    // Tensor ops
    virtual void print(const ZetaNet::Tensor& input) = 0;
    virtual void zero(ZetaNet::Tensor& input)        = 0;
    virtual void fill(ZetaNet::Tensor& input, int data) = 0;

    virtual void
    copy_to_device(ZetaNet::Tensor& tensor, const void* data, size_t size) = 0;
    virtual void
    copy_to_host(ZetaNet::Tensor& tensor, void* output) = 0;

    virtual void sum(const ZetaNet::Tensor& input, ZetaNet::Tensor& sum) {
        throw NotImplemented();
    };
    virtual void max(const ZetaNet::Tensor& input, ZetaNet::Tensor& max) {
        throw NotImplemented();
    }

    // Layer ops
    virtual void relu(ZetaNet::Tensor& tensor) {
        throw NotImplemented();
    }
    virtual void sigmoid(ZetaNet::Tensor& tensor) {
        throw NotImplemented();
    }
    virtual void softmax(
        ZetaNet::Tensor& tensor,
        ZetaNet::Tensor& temp_max,
        ZetaNet::Tensor& temp_sum
    ) {
        throw NotImplemented();
    }

    virtual ZetaNet::Tensor& dense(
        const ZetaNet::Tensor& weights,
        const ZetaNet::Tensor& biases,
        const ZetaNet::Tensor& input,
        ZetaNet::Tensor& output,
        const size_t           input_size,
        const size_t           output_size
    ) {
        throw NotImplemented();
    }

    virtual ZetaNet::Tensor& conv2d(
        const ZetaNet::Tensor& weights,
        const ZetaNet::Tensor& biases,
        const ZetaNet::Tensor& input,
        ZetaNet::Tensor& output,
        const ZetaNet::Shape in_shape,
        const ZetaNet::Shape padding_shape,
        const ZetaNet::Shape kernel_shape,
        const ZetaNet::Shape stride_shape,
        const ZetaNet::Shape out_shape
    ) {
        throw NotImplemented();
    }

    virtual ZetaNet::Tensor& max_pool2d(
        const ZetaNet::Tensor& input,
        ZetaNet::Tensor& output,
        ZetaNet::Shape input_shape,
        ZetaNet::Shape pool_shape,
        ZetaNet::Shape stride_shape,
        ZetaNet::Shape padding_shape,
        ZetaNet::Shape output_shape
    ) {
        throw NotImplemented();
    }

    virtual ZetaNet::Tensor& avg_pool2d(
        const ZetaNet::Tensor& input,
        ZetaNet::Tensor& output,
        ZetaNet::Shape input_shape,
        ZetaNet::Shape pool_shape,
        ZetaNet::Shape stride_shape,
        ZetaNet::Shape padding_shape,
        ZetaNet::Shape output_shape
    ) {
        throw NotImplemented();
    }

    virtual ZetaNet::Tensor& batch_norm(
        const ZetaNet::Tensor& input,
        ZetaNet::Tensor& output,
        ZetaNet::Shape input_shape,
        ZetaNet::Tensor& weights,
        ZetaNet::Tensor& biases,
        ZetaNet::Tensor& running_mean,
        ZetaNet::Tensor& running_var,
        ZetaNet::Tensor& epsilon
    ) {
        throw NotImplemented();
    }

    virtual ZetaNet::Tensor& concat(
        ZetaNet::Tensor& input_a,
        ZetaNet::Tensor& input_b,
        ZetaNet::Tensor& output
    ) {
        throw NotImplemented();
    }

    virtual ZetaNet::Tensor& add(
        ZetaNet::Tensor& input_a,
        ZetaNet::Tensor& input_b,
        ZetaNet::Tensor& output
    ) {
        throw NotImplemented();
    }
};

}  // namespace ZetaNet