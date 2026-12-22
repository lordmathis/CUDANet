// #include "backend/cpu/cpu.hpp"
// #include "tensor.hpp"

// using namespace CUDANet::Backends;

// CUDANet::Tensor& CPU::avg_pool2d(
//     const CUDANet::Tensor& input,
//     CUDANet::Tensor&       output,
//     CUDANet::Shape         input_shape,
//     CUDANet::Shape         pool_shape,
//     CUDANet::Shape         stride_shape,
//     CUDANet::Shape         padding_shape,
//     CUDANet::Shape         output_shape
// ) {
//     switch (input.get_dtype()) {
//         case DType::FLOAT32:
//             return avg_pool2d_impl<float>(
//                 input, output, input_shape, pool_shape, stride_shape,
//                 padding_shape, output_shape
//             );
//             break;

//         default:
//             throw std::runtime_error("Unsupported dtype");
//             break;
//     }
// }

// template CUDANet::Tensor& CPU::avg_pool2d_impl<float>(
//     const CUDANet::Tensor& input,
//     CUDANet::Tensor&       output,
//     CUDANet::Shape         input_shape,
//     CUDANet::Shape         pool_shape,
//     CUDANet::Shape         stride_shape,
//     CUDANet::Shape         padding_shape,
//     CUDANet::Shape         output_shape
// );

// template <typename T>
// CUDANet::Tensor& CPU::avg_pool2d_impl(
//     const CUDANet::Tensor& input,
//     CUDANet::Tensor&       output,
//     CUDANet::Shape         input_shape,
//     CUDANet::Shape         pool_shape,
//     CUDANet::Shape         stride_shape,
//     CUDANet::Shape         padding_shape,
//     CUDANet::Shape         output_shape
// ) {

// }
