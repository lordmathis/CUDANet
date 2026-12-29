# Inception v3

Inception v3 Inference on CUDANet

## Usage

1. Export pytorch Inception v3 weights pretrained on ImageNet (requires pytorch and torchvision). This writes `inception_v3.safetensors`:

```sh
python inception_v3.py
```

Optionally run the prediction with pytorch on an image to compare against the
CUDANet result:

```sh
python inception_v3.py --image ../image.jpg
```

2. Follow the instructions from repository root to build CUDANet library.

3. Build Inception v3 (requires [OpenCV](https://opencv.org/) for image loading and normalization)

```sh
mkdir build
cd build
cmake -S ..
make
```

4. Run tests

Or run everything (build, fixtures, tests) with:

```sh
./run_tests.sh
```

Generate test fixtures by running `generate_fixtures.py` in the `tests` folder
(requires pytorch and torchvision):

```sh
cd tests
python generate_fixtures.py
```

Build and run tests (requires [Google Test](https://github.com/google/googletest))

```sh
make test_inception_v3
./tests/test_inception_v3
```

5. Run Inception v3 inference

```sh
inception_v3 ../inception_v3.safetensors ../image.jpg
```

## Note on Preprocessing

The image preprocessing in this implementation uses OpenCV, which may produce slightly different results compared to PyTorch's Pillow-based preprocessing due to differences in interpolation methods during resizing.
