#ifndef INCEPTION_V3_HPP
#define INCEPTION_V3_HPP

#include <zetanet.hpp>

#include <memory>
#include <string>
#include <vector>

std::vector<float>
read_and_normalize_image(const std::string &image_path, int resize_size, int crop_size);

class BasicConv2d : public ZetaNet::Module {
  public:
    BasicConv2d(
        ZetaNet::Shape     input_shape,
        ZetaNet::Shape     kernel_shape,
        ZetaNet::Shape     stride_shape,
        ZetaNet::Shape     padding_shape,
        const std::string &prefix,
        ZetaNet::Backend  *backend
    );

    ZetaNet::Tensor& forward(ZetaNet::Tensor& input);

    std::unique_ptr<ZetaNet::Layers::Conv2d>      conv;
    std::unique_ptr<ZetaNet::Layers::BatchNorm2d> bn;

  private:
    std::unique_ptr<ZetaNet::Layers::Activation> relu;
};

class InceptionA : public ZetaNet::Module {
  public:
    InceptionA(
        ZetaNet::Shape     input_shape,
        int                pool_features,
        const std::string &prefix,
        ZetaNet::Backend  *backend
    );

    ZetaNet::Tensor& forward(ZetaNet::Tensor& input);

  private:
    std::unique_ptr<BasicConv2d> branch1x1;

    std::unique_ptr<BasicConv2d> branch5x5_1;
    std::unique_ptr<BasicConv2d> branch5x5_2;

    std::unique_ptr<BasicConv2d> branch3x3dbl_1;
    std::unique_ptr<BasicConv2d> branch3x3dbl_2;
    std::unique_ptr<BasicConv2d> branch3x3dbl_3;

    std::unique_ptr<ZetaNet::Layers::AvgPool2d>  branch_pool_1;
    std::unique_ptr<BasicConv2d>                 branch_pool_2;

    std::unique_ptr<ZetaNet::Layers::Concat> concat_1;
    std::unique_ptr<ZetaNet::Layers::Concat> concat_2;
    std::unique_ptr<ZetaNet::Layers::Concat> concat_3;
};

class InceptionB : public ZetaNet::Module {
  public:
    InceptionB(
        ZetaNet::Shape     input_shape,
        const std::string &prefix,
        ZetaNet::Backend  *backend
    );

    ZetaNet::Tensor& forward(ZetaNet::Tensor& input);

  private:
    std::unique_ptr<BasicConv2d> branch3x3;

    std::unique_ptr<BasicConv2d> branch3x3dbl_1;
    std::unique_ptr<BasicConv2d> branch3x3dbl_2;
    std::unique_ptr<BasicConv2d> branch3x3dbl_3;

    std::unique_ptr<ZetaNet::Layers::MaxPool2d> branch_pool;

    std::unique_ptr<ZetaNet::Layers::Concat> concat_1;
    std::unique_ptr<ZetaNet::Layers::Concat> concat_2;
};

class InceptionC : public ZetaNet::Module {
  public:
    InceptionC(
        ZetaNet::Shape     input_shape,
        int                channels_7x7,
        const std::string &prefix,
        ZetaNet::Backend  *backend
    );

    ZetaNet::Tensor& forward(ZetaNet::Tensor& input);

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

    std::unique_ptr<ZetaNet::Layers::AvgPool2d>  branch_pool_1;
    std::unique_ptr<BasicConv2d>                 branch_pool_2;

    std::unique_ptr<ZetaNet::Layers::Concat> concat_1;
    std::unique_ptr<ZetaNet::Layers::Concat> concat_2;
    std::unique_ptr<ZetaNet::Layers::Concat> concat_3;
};

class InceptionD : public ZetaNet::Module {
  public:
    InceptionD(
        ZetaNet::Shape     input_shape,
        const std::string &prefix,
        ZetaNet::Backend  *backend
    );

    ZetaNet::Tensor& forward(ZetaNet::Tensor& input);

  private:
    std::unique_ptr<BasicConv2d> branch3x3_1;
    std::unique_ptr<BasicConv2d> branch3x3_2;

    std::unique_ptr<BasicConv2d> branch7x7x3_1;
    std::unique_ptr<BasicConv2d> branch7x7x3_2;
    std::unique_ptr<BasicConv2d> branch7x7x3_3;
    std::unique_ptr<BasicConv2d> branch7x7x3_4;

    std::unique_ptr<ZetaNet::Layers::MaxPool2d> branch_pool;

    std::unique_ptr<ZetaNet::Layers::Concat> concat_1;
    std::unique_ptr<ZetaNet::Layers::Concat> concat_2;
};

class InceptionE : public ZetaNet::Module {
  public:
    InceptionE(
        ZetaNet::Shape     input_shape,
        const std::string &prefix,
        ZetaNet::Backend  *backend
    );

    ZetaNet::Tensor& forward(ZetaNet::Tensor& input);

  private:
    std::unique_ptr<BasicConv2d> branch1x1;

    std::unique_ptr<BasicConv2d> branch3x3_1;
    std::unique_ptr<BasicConv2d> branch3x3_2a;
    std::unique_ptr<BasicConv2d> branch3x3_2b;
    std::unique_ptr<ZetaNet::Layers::Concat> branch_3x3_2_concat;

    std::unique_ptr<BasicConv2d> branch3x3dbl_1;
    std::unique_ptr<BasicConv2d> branch3x3dbl_2;
    std::unique_ptr<BasicConv2d> branch3x3dbl_3a;
    std::unique_ptr<BasicConv2d> branch3x3dbl_3b;
    std::unique_ptr<ZetaNet::Layers::Concat> branch_3x3dbl_3_concat;

    std::unique_ptr<ZetaNet::Layers::AvgPool2d>  branch_pool_1;
    std::unique_ptr<BasicConv2d>                 branch_pool_2;

    std::unique_ptr<ZetaNet::Layers::Concat> concat_1;
    std::unique_ptr<ZetaNet::Layers::Concat> concat_2;
    std::unique_ptr<ZetaNet::Layers::Concat> concat_3;
};

class InceptionV3 : public ZetaNet::Model {
  public:
    InceptionV3(
        ZetaNet::Shape    input_shape,
        int               num_classes,
        ZetaNet::Backend *backend
    );

    ZetaNet::Tensor& predict(ZetaNet::Tensor& input) override;

  private:
    std::unique_ptr<BasicConv2d> conv2d_1a_3x3;
    std::unique_ptr<BasicConv2d> conv2d_2a_3x3;
    std::unique_ptr<BasicConv2d> conv2d_2b_3x3;

    std::unique_ptr<ZetaNet::Layers::MaxPool2d> maxpool_1;

    std::unique_ptr<BasicConv2d> conv2d_3b_1x1;
    std::unique_ptr<BasicConv2d> conv2d_4a_3x3;

    std::unique_ptr<ZetaNet::Layers::MaxPool2d> maxpool_2;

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

    std::unique_ptr<ZetaNet::Layers::AdaptiveAvgPool2d> avg_pool;

    std::unique_ptr<ZetaNet::Layers::Dense> fc;
};

#endif
