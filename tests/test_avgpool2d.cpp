#include "test_common.hpp"
#include "nn/ops/avgpool2d.hpp"
#include "nn/device.hpp"
using namespace nn;

// f32 CPU 精确
static void t_fwd_2x2() {
    auto in = Tensor::create({1,1,4,4}, DType::Float32);
    for(int i=0;i<16;i++) in->f32()[i]=(float)i;
    AvgPool2D p(2,2,0); auto out=p.forward({in})[0];
    auto* o=out->f32();
    CHECK_CLOSE(o[0],2.5f,1e-5f); CHECK_CLOSE(o[1],4.5f,1e-5f);
    CHECK_CLOSE(o[2],10.5f,1e-5f); CHECK_CLOSE(o[3],12.5f,1e-5f);
}
static void t_bwd_2x2() {
    auto in = Tensor::create({1,1,4,4}, DType::Float32);
    for(int i=0;i<16;i++) in->f32()[i]=(float)i;
    AvgPool2D p(2,2,0); p.forward({in});
    auto go = Tensor::create({1,1,2,2}, DType::Float32);
    for(int i=0;i<4;i++) go->f32()[i]=4.0f;
    auto gi = p.backward({go})[0];
    CHECK(gi->shape()==in->shape());
    // 每个输出 grad=4, /4 = 1 散到 4 个输入；总和守恒
    float sum=0; for(int i=0;i<16;i++) sum+=gi->f32()[i];
    CHECK_CLOSE(sum, 16.0f, 1e-4f);
    CHECK_CLOSE(gi->f32()[0], 1.0f, 1e-5f);
}
static void t_pad_same() {
    // kernel=3 stride=1 pad=1 -> 输出与输入同空间尺寸
    auto in = Tensor::create({1,1,3,3}, DType::Float32);
    for(int i=0;i<9;i++) in->f32()[i]=1.0f;
    AvgPool2D p(3,1,1); auto out=p.forward({in})[0];
    CHECK_EQ(out->dim(2),3); CHECK_EQ(out->dim(3),3);
    // 角点: 4 个有效 1 / 9 ; count_include_pad
    CHECK_CLOSE(out->f32()[0], 4.0f/9.0f, 1e-5f);
    // 中心: 9 个有效 1 / 9 = 1
    CHECK_CLOSE(out->f32()[4], 1.0f, 1e-5f);
}
static void t_infer_shape() {
    auto in = Tensor::create({2,3,8,8}, DType::Float32);
    AvgPool2D p(2,2,0);
    auto os = p.infer_output_shapes({in});
    CHECK_EQ(os[0]->dim(0),2); CHECK_EQ(os[0]->dim(1),3);
    CHECK_EQ(os[0]->dim(2),4); CHECK_EQ(os[0]->dim(3),4);
}
// f16 GPU
static void t_fwd_f16_gpu() {
    Device::instance().init();
    if(!Device::instance().gpu_ok()) SKIP("no gpu");
    auto in = Tensor::create({1,1,4,4}, DType::Float16);
    for(int i=0;i<16;i++) in->f16()[i]=(float16)(float)i;
    AvgPool2D p(2,2,0); auto out=p.forward({in})[0];
    Device::instance().finish();
    CHECK_CLOSE((float)out->f16()[0],2.5f,1e-2f);
    CHECK_CLOSE((float)out->f16()[3],12.5f,5e-2f);
}

int main() {
    std::cout << "=== test_avgpool2d ===\n";
    RUN_TEST(t_fwd_2x2,     "forward_2x2");
    RUN_TEST(t_bwd_2x2,     "backward_uniform");
    RUN_TEST(t_pad_same,    "kernel3_stride1_pad1");
    RUN_TEST(t_infer_shape, "infer_output_shapes");
    RUN_TEST(t_fwd_f16_gpu, "forward_f16_gpu");
    std::cout << "\nResults: " << _tests_passed << " passed, "
              << _tests_failed << " failed, " << _tests_skipped << " skipped\n";
    return _tests_failed > 0 ? 1 : 0;
}
