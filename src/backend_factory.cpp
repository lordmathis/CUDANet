#include <memory>
#include <stdexcept>

#ifdef USE_CUDA
#include "backend/cuda/cuda.cuh"
#endif
#include "backend.hpp"
#include "backend/cpu/cpu.hpp"

namespace ZetaNet {

std::unique_ptr<Backend>
BackendFactory::create(BackendType backend_type, const BackendConfig& config) {
    switch (backend_type) {
        case BackendType::CUDA_BACKEND: {
#ifdef USE_CUDA

            if (!ZetaNet::Backends::CUDA::is_cuda_available()) {
                throw std::runtime_error("No CUDA devices found");
            }

            auto cuda = std::make_unique<ZetaNet::Backends::CUDA>(config);
            return cuda;

#else
            throw std::runtime_error(
                "Library was compiled without CUDA support."
            );
#endif
        } break;
        case BackendType::CPU_BACKEND: {
            auto cpu = std::make_unique<ZetaNet::Backends::CPU>(config);
            return cpu;
            break;
        }

        default:
            throw std::runtime_error("Invalid backend");
            break;
    }

    return nullptr;
}

}  // namespace ZetaNet