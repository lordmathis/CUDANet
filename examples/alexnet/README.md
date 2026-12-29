# AlexNet

AlexNet Inference on CUDANet

## Usage

1. Export pytorch AlexNet weight pretrained on ImageNet (requires pytorch and torchvision). This writes `alexnet.safetensors`:

```sh
python alexnet.py
```

Optionally run the prediction with pytorch on an image to compare against the
CUDANet result:

```sh
python alexnet.py --image ../image.jpg
```

2. Follow the instructions from repository root to build CUDANet library.

3. Build AlexNet (requires [OpenCV](https://opencv.org/) for image loading and normalization)

```sh
mkdir build
cd build
cmake -S ..
make
```

4. Run AlexNet inference

```sh
alexnet ../alexnet.safetensors ../image.jpg
```