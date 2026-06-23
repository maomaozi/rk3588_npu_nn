#include "test_common.hpp"
#include "nn/ops/concat.hpp"
#include "nn/device.hpp"
using namespace nn;

// 通道维拼接 (axis=1), f32 CPU
static void t_fwd_channel() {
    auto a = Tensor::create({1,2,2,2}, DType::Float32);  // 8
    auto b = Tensor::create({1,1,2,2}, DType::Float32);  // 4
    for(int i=0;i<8;i++) a->f32()[i]=1.0f;
    for(int i=0;i<4;i++) b->f32()[i]=2.0f;
    Concat c(1); auto out=c.forward({a,b})[0];
    CHECK_EQ(out->dim(1),3);
    auto* o=out->f32();
    for(int i=0;i<8;i++) CHECK_CLOSE(o[i],1.0f,1e-6f);   // a 的通道在前
    for(int i=8;i<12;i++) CHECK_CLOSE(o[i],2.0f,1e-6f);  // b 的通道在后
}
static void t_bwd_split() {
    auto a = Tensor::create({1,2,2,2}, DType::Float32);
    auto b = Tensor::create({1,1,2,2}, DType::Float32);
    Concat c(1); auto out=c.forward({a,b})[0];
    auto go = Tensor::create(out->shape(), DType::Float32);
    for(int i=0;i<12;i++) go->f32()[i]=(float)i;
    auto grads = c.backward({go});
    CHECK_EQ((int)grads.size(),2);
    CHECK(grads[0]->shape()==a->shape());
    CHECK(grads[1]->shape()==b->shape());
    for(int i=0;i<8;i++) CHECK_CLOSE(grads[0]->f32()[i],(float)i,1e-6f);
    for(int i=0;i<4;i++) CHECK_CLOSE(grads[1]->f32()[i],(float)(8+i),1e-6f);
}
static void t_infer() {
    auto a = Tensor::create({2,3,4,4}, DType::Float32);
    auto b = Tensor::create({2,5,4,4}, DType::Float32);
    Concat c(1);
    auto os = c.infer_output_shapes({a,b});
    CHECK_EQ(os[0]->dim(1),8);
}
static void t_three_inputs() {
    auto a=Tensor::create({1,1,1,2},DType::Float32);
    auto b=Tensor::create({1,2,1,2},DType::Float32);
    auto d=Tensor::create({1,1,1,2},DType::Float32);
    Concat c(1); auto out=c.forward({a,b,d})[0];
    CHECK_EQ(out->dim(1),4);
}
// f16 GPU
static void t_fwd_f16_gpu() {
    Device::instance().init();
    if(!Device::instance().gpu_ok()) SKIP("no gpu");
    auto a = Tensor::create({1,2,2,2}, DType::Float16);
    auto b = Tensor::create({1,1,2,2}, DType::Float16);
    for(int i=0;i<8;i++) a->f16()[i]=(float16)1.0f;
    for(int i=0;i<4;i++) b->f16()[i]=(float16)2.0f;
    Concat c(1); auto out=c.forward({a,b})[0];
    Device::instance().finish();
    CHECK_CLOSE((float)out->f16()[0],1.0f,1e-2f);
    CHECK_CLOSE((float)out->f16()[8],2.0f,1e-2f);
}

int main() {
    std::cout << "=== test_concat ===\n";
    RUN_TEST(t_fwd_channel,  "forward_channel");
    RUN_TEST(t_bwd_split,    "backward_split");
    RUN_TEST(t_infer,        "infer_output_shapes");
    RUN_TEST(t_three_inputs, "three_inputs");
    RUN_TEST(t_fwd_f16_gpu,  "forward_f16_gpu");
    std::cout << "\nResults: " << _tests_passed << " passed, "
              << _tests_failed << " failed, " << _tests_skipped << " skipped\n";
    return _tests_failed > 0 ? 1 : 0;
}
