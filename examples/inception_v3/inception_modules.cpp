#include "inception_v3.hpp"

// Inception Basic Convolution 2D
BasicConv2d::BasicConv2d(
    ZetaNet::Shape     input_shape,
    ZetaNet::Shape     kernel_shape,
    ZetaNet::Shape     stride_shape,
    ZetaNet::Shape     padding_shape,
    const std::string &prefix,
    ZetaNet::Backend  *backend
) {
    conv = std::make_unique<ZetaNet::Layers::Conv2d>(
        input_shape, kernel_shape, stride_shape, padding_shape, backend
    );

    bn = std::make_unique<ZetaNet::Layers::BatchNorm2d>(
        conv->output_shape(), 1e-3f, backend
    );

    ZetaNet::Shape bn_shape = bn->output_shape();
    relu = std::make_unique<ZetaNet::Layers::Activation>(
        ZetaNet::Layers::RELU,
        ZetaNet::Shape{bn_shape[0] * bn_shape[1] * bn_shape[2]},
        backend
    );

    in_shape = input_shape;
    out_shape = bn_shape;

    register_layer(prefix + "conv", conv.get());
    register_layer(prefix + "bn", bn.get());
}

ZetaNet::Tensor& BasicConv2d::forward(ZetaNet::Tensor& input) {
    ZetaNet::Tensor& conv_out = conv->forward(input);
    ZetaNet::Tensor& bn_out   = bn->forward(conv_out);
    return relu->forward(bn_out);
}

// Inception Block A
InceptionA::InceptionA(
    ZetaNet::Shape     input_shape,
    int                pool_features,
    const std::string &prefix,
    ZetaNet::Backend  *backend
) {
    in_shape = input_shape;

    // Branch 1x1
    branch1x1 = std::make_unique<BasicConv2d>(
        input_shape, ZetaNet::Shape{64, 1, 1}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{0, 0}, prefix + "branch1x1.", backend
    );

    // Branch 5x5
    branch5x5_1 = std::make_unique<BasicConv2d>(
        input_shape, ZetaNet::Shape{48, 1, 1}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{0, 0}, prefix + "branch5x5_1.", backend
    );
    branch5x5_2 = std::make_unique<BasicConv2d>(
        branch5x5_1->output_shape(), ZetaNet::Shape{64, 5, 5}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{2, 2}, prefix + "branch5x5_2.", backend
    );

    // Branch 3x3 double
    branch3x3dbl_1 = std::make_unique<BasicConv2d>(
        input_shape, ZetaNet::Shape{64, 1, 1}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{0, 0}, prefix + "branch3x3dbl_1.", backend
    );
    branch3x3dbl_2 = std::make_unique<BasicConv2d>(
        branch3x3dbl_1->output_shape(), ZetaNet::Shape{96, 3, 3}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{1, 1}, prefix + "branch3x3dbl_2.", backend
    );
    branch3x3dbl_3 = std::make_unique<BasicConv2d>(
        branch3x3dbl_2->output_shape(), ZetaNet::Shape{96, 3, 3}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{1, 1}, prefix + "branch3x3dbl_3.", backend
    );

    // Branch Pool
    branch_pool_1 = std::make_unique<ZetaNet::Layers::AvgPool2d>(
        input_shape, ZetaNet::Shape{3, 3}, ZetaNet::Shape{1, 1}, ZetaNet::Shape{1, 1},
        backend
    );
    branch_pool_2 = std::make_unique<BasicConv2d>(
        branch_pool_1->output_shape(),
        ZetaNet::Shape{static_cast<size_t>(pool_features), 1, 1}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{0, 0}, prefix + "branch_pool.", backend
    );

    // Concat
    concat_1 = std::make_unique<ZetaNet::Layers::Concat>(
        branch1x1->output_shape(), branch5x5_2->output_shape(), backend
    );
    concat_2 = std::make_unique<ZetaNet::Layers::Concat>(
        concat_1->output_shape(), branch3x3dbl_3->output_shape(), backend
    );
    concat_3 = std::make_unique<ZetaNet::Layers::Concat>(
        concat_2->output_shape(), branch_pool_2->output_shape(), backend
    );

    out_shape = concat_3->output_shape();

    register_module(*branch1x1);
    register_module(*branch5x5_1);
    register_module(*branch5x5_2);
    register_module(*branch3x3dbl_1);
    register_module(*branch3x3dbl_2);
    register_module(*branch3x3dbl_3);
    register_module(*branch_pool_2);
}

ZetaNet::Tensor& InceptionA::forward(ZetaNet::Tensor& input) {
    ZetaNet::Tensor* branch1x1_out = &branch1x1->forward(input);

    ZetaNet::Tensor* branch5x5_out = &branch5x5_2->forward(branch5x5_1->forward(input));

    ZetaNet::Tensor* branch3x3dbl_out =
        &branch3x3dbl_3->forward(branch3x3dbl_2->forward(branch3x3dbl_1->forward(input)));

    ZetaNet::Tensor* branch_pool_out = &branch_pool_2->forward(branch_pool_1->forward(input));

    ZetaNet::Tensor* out = &concat_1->forward(*branch1x1_out, *branch5x5_out);
    out = &concat_2->forward(*out, *branch3x3dbl_out);
    out = &concat_3->forward(*out, *branch_pool_out);

    return *out;
}

// Inception Block B
InceptionB::InceptionB(
    ZetaNet::Shape     input_shape,
    const std::string &prefix,
    ZetaNet::Backend  *backend
) {
    in_shape = input_shape;

    // Branch 3x3
    branch3x3 = std::make_unique<BasicConv2d>(
        input_shape, ZetaNet::Shape{384, 3, 3}, ZetaNet::Shape{2, 2},
        ZetaNet::Shape{0, 0}, prefix + "branch3x3.", backend
    );

    // Branch 3x3 double
    branch3x3dbl_1 = std::make_unique<BasicConv2d>(
        input_shape, ZetaNet::Shape{64, 1, 1}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{0, 0}, prefix + "branch3x3dbl_1.", backend
    );
    branch3x3dbl_2 = std::make_unique<BasicConv2d>(
        branch3x3dbl_1->output_shape(), ZetaNet::Shape{96, 3, 3}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{1, 1}, prefix + "branch3x3dbl_2.", backend
    );
    branch3x3dbl_3 = std::make_unique<BasicConv2d>(
        branch3x3dbl_2->output_shape(), ZetaNet::Shape{96, 3, 3}, ZetaNet::Shape{2, 2},
        ZetaNet::Shape{0, 0}, prefix + "branch3x3dbl_3.", backend
    );

    branch_pool = std::make_unique<ZetaNet::Layers::MaxPool2d>(
        input_shape, ZetaNet::Shape{3, 3}, ZetaNet::Shape{2, 2}, ZetaNet::Shape{0, 0},
        backend
    );

    concat_1 = std::make_unique<ZetaNet::Layers::Concat>(
        branch3x3->output_shape(), branch3x3dbl_3->output_shape(), backend
    );
    concat_2 = std::make_unique<ZetaNet::Layers::Concat>(
        concat_1->output_shape(), branch_pool->output_shape(), backend
    );

    out_shape = concat_2->output_shape();

    register_module(*branch3x3);
    register_module(*branch3x3dbl_1);
    register_module(*branch3x3dbl_2);
    register_module(*branch3x3dbl_3);
}

ZetaNet::Tensor& InceptionB::forward(ZetaNet::Tensor& input) {
    ZetaNet::Tensor* branch3x3_out = &branch3x3->forward(input);

    ZetaNet::Tensor* branch3x3dbl_out =
        &branch3x3dbl_3->forward(branch3x3dbl_2->forward(branch3x3dbl_1->forward(input)));

    ZetaNet::Tensor* branch_pool_out = &branch_pool->forward(input);

    ZetaNet::Tensor* out = &concat_1->forward(*branch3x3_out, *branch3x3dbl_out);
    out = &concat_2->forward(*out, *branch_pool_out);

    return *out;
}

// Inception Block C
InceptionC::InceptionC(
    ZetaNet::Shape     input_shape,
    int                channels_7x7,
    const std::string &prefix,
    ZetaNet::Backend  *backend
) {
    in_shape = input_shape;
    size_t n = static_cast<size_t>(channels_7x7);

    // Branch 1x1
    branch1x1 = std::make_unique<BasicConv2d>(
        input_shape, ZetaNet::Shape{192, 1, 1}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{0, 0}, prefix + "branch1x1.", backend
    );

    // Branch 7x7
    branch7x7_1 = std::make_unique<BasicConv2d>(
        input_shape, ZetaNet::Shape{n, 1, 1}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{0, 0}, prefix + "branch7x7_1.", backend
    );
    branch7x7_2 = std::make_unique<BasicConv2d>(
        branch7x7_1->output_shape(), ZetaNet::Shape{n, 1, 7}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{0, 3}, prefix + "branch7x7_2.", backend
    );
    branch7x7_3 = std::make_unique<BasicConv2d>(
        branch7x7_2->output_shape(), ZetaNet::Shape{192, 7, 1}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{3, 0}, prefix + "branch7x7_3.", backend
    );

    // Branch 7x7 double
    branch7x7dbl_1 = std::make_unique<BasicConv2d>(
        input_shape, ZetaNet::Shape{n, 1, 1}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{0, 0}, prefix + "branch7x7dbl_1.", backend
    );
    branch7x7dbl_2 = std::make_unique<BasicConv2d>(
        branch7x7dbl_1->output_shape(), ZetaNet::Shape{n, 7, 1}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{3, 0}, prefix + "branch7x7dbl_2.", backend
    );
    branch7x7dbl_3 = std::make_unique<BasicConv2d>(
        branch7x7dbl_2->output_shape(), ZetaNet::Shape{n, 1, 7}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{0, 3}, prefix + "branch7x7dbl_3.", backend
    );
    branch7x7dbl_4 = std::make_unique<BasicConv2d>(
        branch7x7dbl_3->output_shape(), ZetaNet::Shape{n, 7, 1}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{3, 0}, prefix + "branch7x7dbl_4.", backend
    );
    branch7x7dbl_5 = std::make_unique<BasicConv2d>(
        branch7x7dbl_4->output_shape(), ZetaNet::Shape{192, 1, 7}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{0, 3}, prefix + "branch7x7dbl_5.", backend
    );

    // Branch Pool
    branch_pool_1 = std::make_unique<ZetaNet::Layers::AvgPool2d>(
        input_shape, ZetaNet::Shape{3, 3}, ZetaNet::Shape{1, 1}, ZetaNet::Shape{1, 1},
        backend
    );
    branch_pool_2 = std::make_unique<BasicConv2d>(
        branch_pool_1->output_shape(), ZetaNet::Shape{192, 1, 1}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{0, 0}, prefix + "branch_pool.", backend
    );

    // Concat
    concat_1 = std::make_unique<ZetaNet::Layers::Concat>(
        branch1x1->output_shape(), branch7x7_3->output_shape(), backend
    );
    concat_2 = std::make_unique<ZetaNet::Layers::Concat>(
        concat_1->output_shape(), branch7x7dbl_5->output_shape(), backend
    );
    concat_3 = std::make_unique<ZetaNet::Layers::Concat>(
        concat_2->output_shape(), branch_pool_2->output_shape(), backend
    );

    out_shape = concat_3->output_shape();

    register_module(*branch1x1);
    register_module(*branch7x7_1);
    register_module(*branch7x7_2);
    register_module(*branch7x7_3);
    register_module(*branch7x7dbl_1);
    register_module(*branch7x7dbl_2);
    register_module(*branch7x7dbl_3);
    register_module(*branch7x7dbl_4);
    register_module(*branch7x7dbl_5);
    register_module(*branch_pool_2);
}

ZetaNet::Tensor& InceptionC::forward(ZetaNet::Tensor& input) {
    ZetaNet::Tensor* branch1x1_out = &branch1x1->forward(input);

    ZetaNet::Tensor* branch7x7_out =
        &branch7x7_3->forward(branch7x7_2->forward(branch7x7_1->forward(input)));

    ZetaNet::Tensor* branch7x7dbl_out = &branch7x7dbl_5->forward(
        branch7x7dbl_4->forward(branch7x7dbl_3->forward(
            branch7x7dbl_2->forward(branch7x7dbl_1->forward(input))))
    );

    ZetaNet::Tensor* branch_pool_out = &branch_pool_2->forward(branch_pool_1->forward(input));

    ZetaNet::Tensor* out = &concat_1->forward(*branch1x1_out, *branch7x7_out);
    out = &concat_2->forward(*out, *branch7x7dbl_out);
    out = &concat_3->forward(*out, *branch_pool_out);

    return *out;
}

// Inception Block D
InceptionD::InceptionD(
    ZetaNet::Shape     input_shape,
    const std::string &prefix,
    ZetaNet::Backend  *backend
) {
    in_shape = input_shape;

    // Branch 3x3
    branch3x3_1 = std::make_unique<BasicConv2d>(
        input_shape, ZetaNet::Shape{192, 1, 1}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{0, 0}, prefix + "branch3x3_1.", backend
    );
    branch3x3_2 = std::make_unique<BasicConv2d>(
        branch3x3_1->output_shape(), ZetaNet::Shape{320, 3, 3}, ZetaNet::Shape{2, 2},
        ZetaNet::Shape{0, 0}, prefix + "branch3x3_2.", backend
    );

    // Branch 7x7x3
    branch7x7x3_1 = std::make_unique<BasicConv2d>(
        input_shape, ZetaNet::Shape{192, 1, 1}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{0, 0}, prefix + "branch7x7x3_1.", backend
    );
    branch7x7x3_2 = std::make_unique<BasicConv2d>(
        branch7x7x3_1->output_shape(), ZetaNet::Shape{192, 1, 7}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{0, 3}, prefix + "branch7x7x3_2.", backend
    );
    branch7x7x3_3 = std::make_unique<BasicConv2d>(
        branch7x7x3_2->output_shape(), ZetaNet::Shape{192, 7, 1}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{3, 0}, prefix + "branch7x7x3_3.", backend
    );
    branch7x7x3_4 = std::make_unique<BasicConv2d>(
        branch7x7x3_3->output_shape(), ZetaNet::Shape{192, 3, 3}, ZetaNet::Shape{2, 2},
        ZetaNet::Shape{0, 0}, prefix + "branch7x7x3_4.", backend
    );

    // Branch Pool
    branch_pool = std::make_unique<ZetaNet::Layers::MaxPool2d>(
        input_shape, ZetaNet::Shape{3, 3}, ZetaNet::Shape{2, 2}, ZetaNet::Shape{0, 0},
        backend
    );

    // Concat
    concat_1 = std::make_unique<ZetaNet::Layers::Concat>(
        branch3x3_2->output_shape(), branch7x7x3_4->output_shape(), backend
    );
    concat_2 = std::make_unique<ZetaNet::Layers::Concat>(
        concat_1->output_shape(), branch_pool->output_shape(), backend
    );

    out_shape = concat_2->output_shape();

    register_module(*branch3x3_1);
    register_module(*branch3x3_2);
    register_module(*branch7x7x3_1);
    register_module(*branch7x7x3_2);
    register_module(*branch7x7x3_3);
    register_module(*branch7x7x3_4);
}

ZetaNet::Tensor& InceptionD::forward(ZetaNet::Tensor& input) {
    ZetaNet::Tensor* branch3x3_out = &branch3x3_2->forward(branch3x3_1->forward(input));

    ZetaNet::Tensor* branch7x7x3_out = &branch7x7x3_4->forward(
        branch7x7x3_3->forward(branch7x7x3_2->forward(branch7x7x3_1->forward(input)))
    );

    ZetaNet::Tensor* branch_pool_out = &branch_pool->forward(input);

    ZetaNet::Tensor* out = &concat_1->forward(*branch3x3_out, *branch7x7x3_out);
    out = &concat_2->forward(*out, *branch_pool_out);

    return *out;
}

// Inception Block E
InceptionE::InceptionE(
    ZetaNet::Shape     input_shape,
    const std::string &prefix,
    ZetaNet::Backend  *backend
) {
    in_shape = input_shape;

    // Branch 1x1
    branch1x1 = std::make_unique<BasicConv2d>(
        input_shape, ZetaNet::Shape{320, 1, 1}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{0, 0}, prefix + "branch1x1.", backend
    );

    // Branch 3x3
    branch3x3_1 = std::make_unique<BasicConv2d>(
        input_shape, ZetaNet::Shape{384, 1, 1}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{0, 0}, prefix + "branch3x3_1.", backend
    );
    branch3x3_2a = std::make_unique<BasicConv2d>(
        branch3x3_1->output_shape(), ZetaNet::Shape{384, 1, 3}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{0, 1}, prefix + "branch3x3_2a.", backend
    );
    branch3x3_2b = std::make_unique<BasicConv2d>(
        branch3x3_1->output_shape(), ZetaNet::Shape{384, 3, 1}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{1, 0}, prefix + "branch3x3_2b.", backend
    );
    branch_3x3_2_concat = std::make_unique<ZetaNet::Layers::Concat>(
        branch3x3_2a->output_shape(), branch3x3_2b->output_shape(), backend
    );

    // Branch 3x3 double
    branch3x3dbl_1 = std::make_unique<BasicConv2d>(
        input_shape, ZetaNet::Shape{448, 1, 1}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{0, 0}, prefix + "branch3x3dbl_1.", backend
    );
    branch3x3dbl_2 = std::make_unique<BasicConv2d>(
        branch3x3dbl_1->output_shape(), ZetaNet::Shape{384, 3, 3}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{1, 1}, prefix + "branch3x3dbl_2.", backend
    );
    branch3x3dbl_3a = std::make_unique<BasicConv2d>(
        branch3x3dbl_2->output_shape(), ZetaNet::Shape{384, 1, 3}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{0, 1}, prefix + "branch3x3dbl_3a.", backend
    );
    branch3x3dbl_3b = std::make_unique<BasicConv2d>(
        branch3x3dbl_2->output_shape(), ZetaNet::Shape{384, 3, 1}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{1, 0}, prefix + "branch3x3dbl_3b.", backend
    );
    branch_3x3dbl_3_concat = std::make_unique<ZetaNet::Layers::Concat>(
        branch3x3dbl_3a->output_shape(), branch3x3dbl_3b->output_shape(), backend
    );

    // Branch Pool
    branch_pool_1 = std::make_unique<ZetaNet::Layers::AvgPool2d>(
        input_shape, ZetaNet::Shape{3, 3}, ZetaNet::Shape{1, 1}, ZetaNet::Shape{1, 1},
        backend
    );
    branch_pool_2 = std::make_unique<BasicConv2d>(
        branch_pool_1->output_shape(), ZetaNet::Shape{192, 1, 1}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{0, 0}, prefix + "branch_pool.", backend
    );

    // Concat
    concat_1 = std::make_unique<ZetaNet::Layers::Concat>(
        branch1x1->output_shape(), branch_3x3_2_concat->output_shape(), backend
    );
    concat_2 = std::make_unique<ZetaNet::Layers::Concat>(
        concat_1->output_shape(), branch_3x3dbl_3_concat->output_shape(), backend
    );
    concat_3 = std::make_unique<ZetaNet::Layers::Concat>(
        concat_2->output_shape(), branch_pool_2->output_shape(), backend
    );

    out_shape = concat_3->output_shape();

    register_module(*branch1x1);
    register_module(*branch3x3_1);
    register_module(*branch3x3_2a);
    register_module(*branch3x3_2b);
    register_module(*branch3x3dbl_1);
    register_module(*branch3x3dbl_2);
    register_module(*branch3x3dbl_3a);
    register_module(*branch3x3dbl_3b);
    register_module(*branch_pool_2);
}

ZetaNet::Tensor& InceptionE::forward(ZetaNet::Tensor& input) {
    ZetaNet::Tensor* branch1x1_out = &branch1x1->forward(input);

    ZetaNet::Tensor* branch3x3_out = &branch3x3_1->forward(input);
    ZetaNet::Tensor* branch3x3_2a_out = &branch3x3_2a->forward(*branch3x3_out);
    ZetaNet::Tensor* branch3x3_2b_out = &branch3x3_2b->forward(*branch3x3_out);
    branch3x3_out = &branch_3x3_2_concat->forward(*branch3x3_2a_out, *branch3x3_2b_out);

    ZetaNet::Tensor* branch3x3dbl_out = &branch3x3dbl_2->forward(branch3x3dbl_1->forward(input));
    ZetaNet::Tensor* branch3x3dbl_3a_out = &branch3x3dbl_3a->forward(*branch3x3dbl_out);
    ZetaNet::Tensor* branch3x3dbl_3b_out = &branch3x3dbl_3b->forward(*branch3x3dbl_out);
    branch3x3dbl_out = &branch_3x3dbl_3_concat->forward(*branch3x3dbl_3a_out, *branch3x3dbl_3b_out);

    ZetaNet::Tensor* branch_pool_out = &branch_pool_2->forward(branch_pool_1->forward(input));

    ZetaNet::Tensor* out = &concat_1->forward(*branch1x1_out, *branch3x3_out);
    out = &concat_2->forward(*out, *branch3x3dbl_out);
    out = &concat_3->forward(*out, *branch_pool_out);

    return *out;
}

// InceptionV3 Model
InceptionV3::InceptionV3(
    ZetaNet::Shape    input_shape,
    int               num_classes,
    ZetaNet::Backend *backend
)
    : ZetaNet::Model(input_shape, ZetaNet::Shape{static_cast<size_t>(num_classes)}) {
    conv2d_1a_3x3 = std::make_unique<BasicConv2d>(
        input_shape, ZetaNet::Shape{32, 3, 3}, ZetaNet::Shape{2, 2}, ZetaNet::Shape{0, 0},
        "Conv2d_1a_3x3.", backend
    );
    conv2d_2a_3x3 = std::make_unique<BasicConv2d>(
        conv2d_1a_3x3->output_shape(), ZetaNet::Shape{32, 3, 3}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{0, 0}, "Conv2d_2a_3x3.", backend
    );
    conv2d_2b_3x3 = std::make_unique<BasicConv2d>(
        conv2d_2a_3x3->output_shape(), ZetaNet::Shape{64, 3, 3}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{1, 1}, "Conv2d_2b_3x3.", backend
    );

    maxpool_1 = std::make_unique<ZetaNet::Layers::MaxPool2d>(
        conv2d_2b_3x3->output_shape(), ZetaNet::Shape{3, 3}, ZetaNet::Shape{2, 2},
        ZetaNet::Shape{0, 0}, backend
    );

    conv2d_3b_1x1 = std::make_unique<BasicConv2d>(
        maxpool_1->output_shape(), ZetaNet::Shape{80, 1, 1}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{0, 0}, "Conv2d_3b_1x1.", backend
    );
    conv2d_4a_3x3 = std::make_unique<BasicConv2d>(
        conv2d_3b_1x1->output_shape(), ZetaNet::Shape{192, 3, 3}, ZetaNet::Shape{1, 1},
        ZetaNet::Shape{0, 0}, "Conv2d_4a_3x3.", backend
    );

    maxpool_2 = std::make_unique<ZetaNet::Layers::MaxPool2d>(
        conv2d_4a_3x3->output_shape(), ZetaNet::Shape{3, 3}, ZetaNet::Shape{2, 2},
        ZetaNet::Shape{0, 0}, backend
    );

    mixed_5b = std::make_unique<InceptionA>(maxpool_2->output_shape(), 32, "Mixed_5b.", backend);
    mixed_5c = std::make_unique<InceptionA>(mixed_5b->output_shape(), 64, "Mixed_5c.", backend);
    mixed_5d = std::make_unique<InceptionA>(mixed_5c->output_shape(), 64, "Mixed_5d.", backend);

    mixed_6a = std::make_unique<InceptionB>(mixed_5d->output_shape(), "Mixed_6a.", backend);

    mixed_6b = std::make_unique<InceptionC>(mixed_6a->output_shape(), 128, "Mixed_6b.", backend);
    mixed_6c = std::make_unique<InceptionC>(mixed_6b->output_shape(), 160, "Mixed_6c.", backend);
    mixed_6d = std::make_unique<InceptionC>(mixed_6c->output_shape(), 160, "Mixed_6d.", backend);
    mixed_6e = std::make_unique<InceptionC>(mixed_6d->output_shape(), 192, "Mixed_6e.", backend);

    mixed_7a = std::make_unique<InceptionD>(mixed_6e->output_shape(), "Mixed_7a.", backend);

    mixed_7b = std::make_unique<InceptionE>(mixed_7a->output_shape(), "Mixed_7b.", backend);
    mixed_7c = std::make_unique<InceptionE>(mixed_7b->output_shape(), "Mixed_7c.", backend);

    size_t out_channels = mixed_7c->output_shape()[0];
    avg_pool = std::make_unique<ZetaNet::Layers::AdaptiveAvgPool2d>(
        mixed_7c->output_shape(), ZetaNet::Shape{out_channels, 1, 1}, backend
    );

    fc = std::make_unique<ZetaNet::Layers::Dense>(
        ZetaNet::Shape{out_channels},
        ZetaNet::Shape{static_cast<size_t>(num_classes)},
        backend
    );

    register_module(*conv2d_1a_3x3);
    register_module(*conv2d_2a_3x3);
    register_module(*conv2d_2b_3x3);
    register_module(*conv2d_3b_1x1);
    register_module(*conv2d_4a_3x3);
    register_module(*mixed_5b);
    register_module(*mixed_5c);
    register_module(*mixed_5d);
    register_module(*mixed_6a);
    register_module(*mixed_6b);
    register_module(*mixed_6c);
    register_module(*mixed_6d);
    register_module(*mixed_6e);
    register_module(*mixed_7a);
    register_module(*mixed_7b);
    register_module(*mixed_7c);
    register_layer("fc", fc.get());
}

ZetaNet::Tensor& InceptionV3::predict(ZetaNet::Tensor& input) {
    ZetaNet::Tensor* x = &input;

    x = &conv2d_1a_3x3->forward(*x);
    x = &conv2d_2a_3x3->forward(*x);
    x = &conv2d_2b_3x3->forward(*x);
    x = &maxpool_1->forward(*x);
    x = &conv2d_3b_1x1->forward(*x);
    x = &conv2d_4a_3x3->forward(*x);
    x = &maxpool_2->forward(*x);
    x = &mixed_5b->forward(*x);
    x = &mixed_5c->forward(*x);
    x = &mixed_5d->forward(*x);
    x = &mixed_6a->forward(*x);
    x = &mixed_6b->forward(*x);
    x = &mixed_6c->forward(*x);
    x = &mixed_6d->forward(*x);
    x = &mixed_6e->forward(*x);
    x = &mixed_7a->forward(*x);
    x = &mixed_7b->forward(*x);
    x = &mixed_7c->forward(*x);
    x = &avg_pool->forward(*x);
    x = &fc->forward(*x);

    return *x;
}
