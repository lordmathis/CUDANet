#include <stdexcept>

#include "backend/cpu/cpu.hpp"
#include "tensor.hpp"

using namespace CUDANet::Backends;


CPU::CPU(const BackendConfig& config) {
    (void)config;
    supported_dtypes = {DType::FLOAT32};
    default_dtype = DType::FLOAT32;
}

bool CPU::supports_dtype(DType dtype) const {
    return supported_dtypes.contains(dtype);
}

void CPU::set_default_dtype(DType dtype) {
    if (!supported_dtypes.contains(dtype)) {
        throw std::runtime_error("Unsupported dtype");
    }

    default_dtype = dtype;
}

CUDANet::DType CPU::get_default_dtype() const {
    if (default_dtype) {
        return default_dtype.value();
    }
    
    const_cast<CPU*>(this)->default_dtype = DType::FLOAT32;
    return DType::FLOAT32;
}

void* CPU::allocate(size_t bytes) {
    void* d_ptr = malloc(bytes);
    return d_ptr;
}

void CPU::deallocate(void* ptr) {
    free(ptr);
}
