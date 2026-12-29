# ZetaNet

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
auto backend = ZetaNet::BackendFactory::create(
    ZetaNet::CUDA_BACKEND,
    ZetaNet::BackendConfig{}
);

ZetaNet::Model model{
    ZetaNet::Shape{1, 28, 28},
    ZetaNet::Shape{10}
};

// Conv2d
ZetaNet::Layers::Conv2d conv1{
    ZetaNet::Shape{1, 28, 28},  // input shape
    ZetaNet::Shape{8, 3, 3},    // kernel shape
    ZetaNet::Shape{1, 1},       // stride
    ZetaNet::Shape{1, 1},       // padding
    backend.get()
};

// Activations are layers of their own
ZetaNet::Layers::Activation relu1{
    ZetaNet::Layers::RELU,
    ZetaNet::Shape{8, 28, 28},
    backend.get()
};

conv1.set_weights(weights.data());
model.register_layer("conv1", &conv1);
model.register_layer("relu1", &relu1);
```

### Sequential and Functional API

Run prediction by passing the input through the layers in the order they have been added.

```cpp
ZetaNet::Tensor input{ZetaNet::Shape{1, 28, 28}, backend.get()};
input.set_data(data.data());

ZetaNet::Tensor& output = model.predict(input);
```

If you want to use more complex forward pass, using `Concat` or `Add` layers, you can subclass the model class and override the default `predict` function

```cpp
class MyModel : public ZetaNet::Model {
    ...
}

...

ZetaNet::Tensor& MyModel::predict(ZetaNet::Tensor& input) {
    ZetaNet::Tensor& d_input = input;

    ZetaNet::Tensor& d_conv1 = get_layer("conv1")->forward(d_input);
    ZetaNet::Tensor& d_conv2 = get_layer("conv2")->forward(d_input);

    ZetaNet::Tensor& d_output = concatLayer->forward(d_conv1, d_conv2);

    return outputLayer->forward(d_output);
}
```

### Load Pre-trained Weights

ZetaNet uses the safetensors format to load weights and biases.

```
[u_int64 header size, JSON header, tensor values]
```

where `header` is a JSON object mapping tensor names to their dtype, shape and data offsets. Tensor names are matched to registered layers as `<layer_name>.<weight|bias|running_mean|running_var>`.

To load weights call `load_weights` function on Model object. Currently float32 and int64 weights are supported.