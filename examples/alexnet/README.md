# AlexNet

AlexNet Inference on ZetaNet

## Usage

1. Export pytorch AlexNet weight pretrained on ImageNet (requires pytorch and torchvision). This writes `alexnet.safetensors`:

```sh
python alexnet.py
```

Optionally run the prediction with pytorch on an image to compare against the
ZetaNet result:

```sh
python alexnet.py --image ../image.jpg
```

2. Follow the instructions from repository root to build ZetaNet library.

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