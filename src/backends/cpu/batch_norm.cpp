// #include "backend/cpu/cpu.hpp"
// #include "tensor.hpp"

// using namespace CUDANet::Backends;

// CUDANet::Tensor& CPU::batch_norm(
//     const CUDANet::Tensor& input,
//     CUDANet::Tensor&       output,
//     CUDANet::Shape         input_shape,
//     CUDANet::Tensor&       weights,
//     CUDANet::Tensor&       biases,
//     CUDANet::Tensor&       running_mean,
//     CUDANet::Tensor&       running_var,
//     CUDANet::Tensor&       epsilon
// ) {
//     switch (input.get_dtype()) {
//         case DType::FLOAT32:
//             return batch_norm_impl<float>(
//                 input, output, input_shape, weights, biases, running_mean,
//                 running_var, epsilon
//             );
//             break;

//         default:
//             throw std::runtime_error("Unsupported dtype");
//             break;
//     }
// }

// template CUDANet::Tensor& CPU::batch_norm_impl<float>(
//     const CUDANet::Tensor& input,
//     CUDANet::Tensor&       output,
//     CUDANet::Shape         input_shape,
//     CUDANet::Tensor&       weights,
//     CUDANet::Tensor&       biases,
//     CUDANet::Tensor&       running_mean,
//     CUDANet::Tensor&       running_var,
//     CUDANet::Tensor&       epsilon
// );

// template <typename T>
// CUDANet::Tensor& CPU::batch_norm_impl(
//     const CUDANet::Tensor& input,
//     CUDANet::Tensor&       output,
//     CUDANet::Shape         input_shape,
//     CUDANet::Tensor&       weights,
//     CUDANet::Tensor&       biases,
//     CUDANet::Tensor&       running_mean,
//     CUDANet::Tensor&       running_var,
//     CUDANet::Tensor&       epsilon
// ) {

// }
