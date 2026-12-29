#ifndef INCEPTION_V3_HPP
#define INCEPTION_V3_HPP

#include <cudanet.hpp>

#include <memory>
#include <string>
#include <vector>

std::vector<float>
read_and_normalize_image(const std::string &image_path, int resize_size, int crop_size);

class BasicConv2d : public CUDANet::Module {
  public:
    BasicConv2d(
        CUDANet::Shape     input_shape,
        CUDANet::Shape     kernel_shape,
        CUDANet::Shape     stride_shape,
        CUDANet::Shape     padding_shape,
        const std::string &prefix,
        CUDANet::Backend  *backend
    );

    CUDANet::Tensor& forward(CUDANet::Tensor& input);

    std::unique_ptr<CUDANet::Layers::Conv2d>      conv;
    std::unique_ptr<CUDANet::Layers::BatchNorm2d> bn;

  private:
    std::unique_ptr<CUDANet::Layers::Activation> relu;
};

class InceptionA : public CUDANet::Module {
  public:
    InceptionA(
        CUDANet::Shape     input_shape,
        int                pool_features,
        const std::string &prefix,
        CUDANet::Backend  *backend
    );

    CUDANet::Tensor& forward(CUDANet::Tensor& input);

  private:
    std::unique_ptr<BasicConv2d> branch1x1;

    std::unique_ptr<BasicConv2d> branch5x5_1;
    std::unique_ptr<BasicConv2d> branch5x5_2;

    std::unique_ptr<BasicConv2d> branch3x3dbl_1;
    std::unique_ptr<BasicConv2d> branch3x3dbl_2;
    std::unique_ptr<BasicConv2d> branch3x3dbl_3;

    std::unique_ptr<CUDANet::Layers::AvgPool2d>  branch_pool_1;
    std::unique_ptr<BasicConv2d>                 branch_pool_2;

    std::unique_ptr<CUDANet::Layers::Concat> concat_1;
    std::unique_ptr<CUDANet::Layers::Concat> concat_2;
    std::unique_ptr<CUDANet::Layers::Concat> concat_3;
};

class InceptionB : public CUDANet::Module {
  public:
    InceptionB(
        CUDANet::Shape     input_shape,
        const std::string &prefix,
        CUDANet::Backend  *backend
    );

    CUDANet::Tensor& forward(CUDANet::Tensor& input);

  private:
    std::unique_ptr<BasicConv2d> branch3x3;

    std::unique_ptr<BasicConv2d> branch3x3dbl_1;
    std::unique_ptr<BasicConv2d> branch3x3dbl_2;
    std::unique_ptr<BasicConv2d> branch3x3dbl_3;

    std::unique_ptr<CUDANet::Layers::MaxPool2d> branch_pool;

    std::unique_ptr<CUDANet::Layers::Concat> concat_1;
    std::unique_ptr<CUDANet::Layers::Concat> concat_2;
};

class InceptionC : public CUDANet::Module {
  public:
    InceptionC(
        CUDANet::Shape     input_shape,
        int                channels_7x7,
        const std::string &prefix,
        CUDANet::Backend  *backend
    );

    CUDANet::Tensor& forward(CUDANet::Tensor& input);

  private:
    std::unique_ptr<BasicConv2d> branch1x1;

    std::unique_ptr<BasicConv2d> branch7x7_1;
    std::unique_ptr<BasicConv2d> branch7x7_2;
    std::unique_ptr<BasicConv2d> branch7x7_3;

    std::unique_ptr<BasicConv2d> branch7x7dbl_1;
    std::unique_ptr<BasicConv2d> branch7x7dbl_2;
    std::unique_ptr<BasicConv2d> branch7x7dbl_3;
    std::unique_ptr<BasicConv2d> branch7x7dbl_4;
    std::unique_ptr<BasicConv2d> branch7x7dbl_5;

    std::unique_ptr<CUDANet::Layers::AvgPool2d>  branch_pool_1;
    std::unique_ptr<BasicConv2d>                 branch_pool_2;

    std::unique_ptr<CUDANet::Layers::Concat> concat_1;
    std::unique_ptr<CUDANet::Layers::Concat> concat_2;
    std::unique_ptr<CUDANet::Layers::Concat> concat_3;
};

class InceptionD : public CUDANet::Module {
  public:
    InceptionD(
        CUDANet::Shape     input_shape,
        const std::string &prefix,
        CUDANet::Backend  *backend
    );

    CUDANet::Tensor& forward(CUDANet::Tensor& input);

  private:
    std::unique_ptr<BasicConv2d> branch3x3_1;
    std::unique_ptr<BasicConv2d> branch3x3_2;

    std::unique_ptr<BasicConv2d> branch7x7x3_1;
    std::unique_ptr<BasicConv2d> branch7x7x3_2;
    std::unique_ptr<BasicConv2d> branch7x7x3_3;
    std::unique_ptr<BasicConv2d> branch7x7x3_4;

    std::unique_ptr<CUDANet::Layers::MaxPool2d> branch_pool;

    std::unique_ptr<CUDANet::Layers::Concat> concat_1;
    std::unique_ptr<CUDANet::Layers::Concat> concat_2;
};

class InceptionE : public CUDANet::Module {
  public:
    InceptionE(
        CUDANet::Shape     input_shape,
        const std::string &prefix,
        CUDANet::Backend  *backend
    );

    CUDANet::Tensor& forward(CUDANet::Tensor& input);

  private:
    std::unique_ptr<BasicConv2d> branch1x1;

    std::unique_ptr<BasicConv2d> branch3x3_1;
    std::unique_ptr<BasicConv2d> branch3x3_2a;
    std::unique_ptr<BasicConv2d> branch3x3_2b;
    std::unique_ptr<CUDANet::Layers::Concat> branch_3x3_2_concat;

    std::unique_ptr<BasicConv2d> branch3x3dbl_1;
    std::unique_ptr<BasicConv2d> branch3x3dbl_2;
    std::unique_ptr<BasicConv2d> branch3x3dbl_3a;
    std::unique_ptr<BasicConv2d> branch3x3dbl_3b;
    std::unique_ptr<CUDANet::Layers::Concat> branch_3x3dbl_3_concat;

    std::unique_ptr<CUDANet::Layers::AvgPool2d>  branch_pool_1;
    std::unique_ptr<BasicConv2d>                 branch_pool_2;

    std::unique_ptr<CUDANet::Layers::Concat> concat_1;
    std::unique_ptr<CUDANet::Layers::Concat> concat_2;
    std::unique_ptr<CUDANet::Layers::Concat> concat_3;
};

class InceptionV3 : public CUDANet::Model {
  public:
    InceptionV3(
        CUDANet::Shape    input_shape,
        int               num_classes,
        CUDANet::Backend *backend
    );

    CUDANet::Tensor& predict(CUDANet::Tensor& input) override;

  private:
    std::unique_ptr<BasicConv2d> conv2d_1a_3x3;
    std::unique_ptr<BasicConv2d> conv2d_2a_3x3;
    std::unique_ptr<BasicConv2d> conv2d_2b_3x3;

    std::unique_ptr<CUDANet::Layers::MaxPool2d> maxpool_1;

    std::unique_ptr<BasicConv2d> conv2d_3b_1x1;
    std::unique_ptr<BasicConv2d> conv2d_4a_3x3;

    std::unique_ptr<CUDANet::Layers::MaxPool2d> maxpool_2;

    std::unique_ptr<InceptionA> mixed_5b;
    std::unique_ptr<InceptionA> mixed_5c;
    std::unique_ptr<InceptionA> mixed_5d;

    std::unique_ptr<InceptionB> mixed_6a;

    std::unique_ptr<InceptionC> mixed_6b;
    std::unique_ptr<InceptionC> mixed_6c;
    std::unique_ptr<InceptionC> mixed_6d;
    std::unique_ptr<InceptionC> mixed_6e;

    std::unique_ptr<InceptionD> mixed_7a;

    std::unique_ptr<InceptionE> mixed_7b;
    std::unique_ptr<InceptionE> mixed_7c;

    std::unique_ptr<CUDANet::Layers::AdaptiveAvgPool2d> avg_pool;

    std::unique_ptr<CUDANet::Layers::Dense> fc;
};

#endif
