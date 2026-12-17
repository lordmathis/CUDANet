#include "backend/cpu/cpu.hpp"
#include "tensor.hpp"

using namespace CUDANet::Backends;

CUDANet::Tensor& CPU::concat(
    CUDANet::Tensor& input_a,
    CUDANet::Tensor& input_b,
    CUDANet::Tensor& output
) {
    switch (input_a.get_dtype()) {
        case DType::FLOAT32:
            return concat_impl<float>(
                input_a, input_b, output
            );
            break;

        default:
            throw std::runtime_error("Unsupported dtype");
            break;
    }
}

template CUDANet::Tensor& CPU::concat_impl<float>(
    CUDANet::Tensor& input_a,
    CUDANet::Tensor& input_b,
    CUDANet::Tensor& output
);

template <typename T>
CUDANet::Tensor& CPU::concat_impl(
    CUDANet::Tensor& input_a,
    CUDANet::Tensor& input_b,
    CUDANet::Tensor& output
) {

}
