# CUDANet

Deep learning inference library written from scratch with CUDA and CPU backends.

## Quickstart Guide

**requirements**
- [cmake](https://cmake.org/)
- [CUDA](https://developer.nvidia.com/cuda-downloads)
- [Google Test](https://github.com/google/googletest) (for testing only)

**build**

```sh
mkdir build
cd build
cmake -S .. -DCMAKE_CUDA_ARCHITECTURES=75  # Replace with you cuda architecture
make
```

**build and run tests**

```sh
cmake -S .. -DCMAKE_CUDA_ARCHITECTURES=75 -DBUILD_TESTS=ON  # Replace with you cuda architecture
make
./test/test_main
```

### Create Layers and Model

Layers run on a backend. Create one first, then pass it to every layer you construct.

```cpp
auto backend = CUDANet::BackendFactory::create(
    CUDANet::CUDA_BACKEND,
    CUDANet::BackendConfig{}
);

CUDANet::Model model{
    CUDANet::Shape{1, 28, 28},
    CUDANet::Shape{10}
};

// Conv2d
CUDANet::Layers::Conv2d conv1{
    CUDANet::Shape{1, 28, 28},  // input shape
    CUDANet::Shape{8, 3, 3},    // kernel shape
    CUDANet::Shape{1, 1},       // stride
    CUDANet::Shape{1, 1},       // padding
    backend.get()
};

// Activations are layers of their own
CUDANet::Layers::Activation relu1{
    CUDANet::Layers::RELU,
    CUDANet::Shape{8, 28, 28},
    backend.get()
};

conv1.set_weights(weights.data());
model.register_layer("conv1", &conv1);
model.register_layer("relu1", &relu1);
```

### Sequential and Functional API

Run prediction by passing the input through the layers in the order they have been added.

```cpp
CUDANet::Tensor input{CUDANet::Shape{1, 28, 28}, backend.get()};
input.set_data(data.data());

CUDANet::Tensor& output = model.predict(input);
```

If you want to use more complex forward pass, using `Concat` or `Add` layers, you can subclass the model class and override the default `predict` function

```cpp
class MyModel : public CUDANet::Model {
    ...
}

...

CUDANet::Tensor& MyModel::predict(CUDANet::Tensor& input) {
    CUDANet::Tensor& d_input = input;

    CUDANet::Tensor& d_conv1 = get_layer("conv1")->forward(d_input);
    CUDANet::Tensor& d_conv2 = get_layer("conv2")->forward(d_input);

    CUDANet::Tensor& d_output = concatLayer->forward(d_conv1, d_conv2);

    return outputLayer->forward(d_output);
}
```

### Load Pre-trained Weights

CUDANet uses the safetensors format to load weights and biases.

```
[u_int64 header size, JSON header, tensor values]
```

where `header` is a JSON object mapping tensor names to their dtype, shape and data offsets. Tensor names are matched to registered layers as `<layer_name>.<weight|bias|running_mean|running_var>`.

To load weights call `load_weights` function on Model object. Currently float32 and int64 weights are supported.