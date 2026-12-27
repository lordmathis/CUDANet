#pragma once

#include <cstddef>

#include "backend.hpp"
#include "shape.hpp"

namespace CUDANet {

enum class DType {
    FLOAT32,
    INT64,
    // FLOAT16,  // Not implemented yet
    // INT32,  // Not implemented yet
};

inline const char* to_string(DType dtype) {
    switch (dtype) {
        case DType::FLOAT32:
            return "float32";
        case DType::INT64:
            return "int64";
        default:
            throw std::runtime_error("Unknown dtype");
    };
};

size_t dtype_size(DType dtype);

// Forward declaration
class Backend;

class Tensor {
  public:
    Tensor() = default;
    Tensor(Shape shape, CUDANet::Backend* backend);
    Tensor(Shape shape, DType dtype, CUDANet::Backend* backend);

    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(Tensor&& other) noexcept;
    Tensor(const Tensor&)            = delete;
    Tensor& operator=(const Tensor&) = delete;

    ~Tensor();

    DType get_dtype() const;

    Shape get_shape() const;

    size_t size() const;
    size_t numel() const;

    void* device_ptr() const;
    void* device_ptr();

    void zero();

    void fill(int value);

    void set_data(const void* data);

    template <typename T>
    std::vector<T> to_host() {
        std::vector<T> h_vec(numel());
        backend->copy_to_host(*this, h_vec.data());
        return h_vec;
    }

  private:
    Shape shape{};
    DType dtype = DType::FLOAT32;

    size_t total_elms = 0;
    size_t total_size = 0;

    CUDANet::Backend* backend = nullptr;
    void*             d_ptr   = nullptr;
};

}  // namespace CUDANet