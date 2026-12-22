// #include "backend/cpu/cpu.hpp"
// #include "tensor.hpp"

// using namespace CUDANet::Backends;

// CUDANet::Tensor& CPU::conv2d(
//     const CUDANet::Tensor& weights,
//     const CUDANet::Tensor& biases,
//     const CUDANet::Tensor& input,
//     CUDANet::Tensor&       output,
//     const CUDANet::Shape   in_shape,
//     const CUDANet::Shape   padding_shape,
//     const CUDANet::Shape   kernel_shape,
//     const CUDANet::Shape   stride_shape,
//     const CUDANet::Shape   out_shape
// ) {
//     switch (input.get_dtype()) {
//         case DType::FLOAT32:
//             return conv2d_impl<float>(
//                 weights, biases, input, output, in_shape, padding_shape,
//                 kernel_shape, stride_shape, out_shape
//             );
//             break;

//         default:
//             throw std::runtime_error("Unsupported dtype");
//             break;
//     }
// }

// template CUDANet::Tensor& CPU::conv2d_impl<float>(
//     const CUDANet::Tensor& weights,
//     const CUDANet::Tensor& biases,
//     const CUDANet::Tensor& input,
//     CUDANet::Tensor&       output,
//     const CUDANet::Shape   in_shape,
//     const CUDANet::Shape   padding_shape,
//     const CUDANet::Shape   kernel_shape,
//     const CUDANet::Shape   stride_shape,
//     const CUDANet::Shape   out_shape
// );

// template <typename T>
// CUDANet::Tensor& CPU::conv2d_impl(
//     const CUDANet::Tensor& weights,
//     const CUDANet::Tensor& biases,
//     const CUDANet::Tensor& input,
//     CUDANet::Tensor&       output,
//     const CUDANet::Shape   in_shape,
//     const CUDANet::Shape   padding_shape,
//     const CUDANet::Shape   kernel_shape,
//     const CUDANet::Shape   stride_shape,
//     const CUDANet::Shape   out_shape
// ) {

// }
