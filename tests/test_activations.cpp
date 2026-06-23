#include "test_common.hpp"
#include "nn/ops/activations.hpp"
#include "nn/device.hpp"
#include <cmath>
using namespace nn;

// ── CPU (f32) 精确路径 ──
static void t_sigmoid_f32() {
    auto in = Tensor::create({3}, DType::Float32);
    in->f32()[0]=0; in->f32()[1]=2; in->f32()[2]=-2;
    Sigmoid s; auto out = s.forward({in})[0];
    CHECK_CLOSE(out->f32()[0], 0.5f, 1e-5f);
    CHECK_CLOSE(out->f32()[1], 1.0f/(1.0f+std::exp(-2.0f)), 1e-5f);
    // bwd: g * y*(1-y)
    auto go = Tensor::create({3}, DType::Float32);
    go->f32()[0]=1; go->f32()[1]=1; go->f32()[2]=1;
    auto gi = s.backward({go})[0];
    float y=0.5f; CHECK_CLOSE(gi->f32()[0], y*(1-y), 1e-5f);
}
static void t_tanh_f32() {
    auto in = Tensor::create({2}, DType::Float32);
    in->f32()[0]=0; in->f32()[1]=1;
    Tanh t; auto out = t.forward({in})[0];
    CHECK_CLOSE(out->f32()[0], 0.0f, 1e-5f);
    CHECK_CLOSE(out->f32()[1], std::tanh(1.0f), 1e-5f);
    auto go = Tensor::create({2}, DType::Float32);
    go->f32()[0]=2; go->f32()[1]=2;
    auto gi = t.backward({go})[0];
    CHECK_CLOSE(gi->f32()[0], 2.0f*(1.0f-0.0f), 1e-5f);
    float y=std::tanh(1.0f); CHECK_CLOSE(gi->f32()[1], 2.0f*(1.0f-y*y), 1e-5f);
}
static void t_leaky_f32() {
    auto in = Tensor::create({2}, DType::Float32);
    in->f32()[0]=3; in->f32()[1]=-4;
    LeakyReLU l(0.1f); auto out = l.forward({in})[0];
    CHECK_CLOSE(out->f32()[0], 3.0f, 1e-5f);
    CHECK_CLOSE(out->f32()[1], -0.4f, 1e-5f);
    auto go = Tensor::create({2}, DType::Float32);
    go->f32()[0]=1; go->f32()[1]=1;
    auto gi = l.backward({go})[0];
    CHECK_CLOSE(gi->f32()[0], 1.0f, 1e-5f);
    CHECK_CLOSE(gi->f32()[1], 0.1f, 1e-5f);
}
static void t_gelu_f32() {
    auto in = Tensor::create({3}, DType::Float32);
    in->f32()[0]=0; in->f32()[1]=1; in->f32()[2]=-1;
    GELU g; auto out = g.forward({in})[0];
    CHECK_CLOSE(out->f32()[0], 0.0f, 1e-5f);
    CHECK_CLOSE(out->f32()[1], 0.8411919f, 1e-3f);   // gelu(1) tanh 近似
    CHECK_CLOSE(out->f32()[2], -0.1588080f, 1e-3f);
    auto go = Tensor::create({3}, DType::Float32);
    for(int i=0;i<3;i++) go->f32()[i]=1;
    auto gi = g.backward({go})[0];
    CHECK(gi->f32()[1] > 0.0f);   // x=1 处梯度为正
}

// ── GPU (f16) 路径 sanity ──
static void t_sigmoid_f16_gpu() {
    Device::instance().init();
    if (!Device::instance().gpu_ok()) SKIP("no gpu");
    auto in = Tensor::create({4}, DType::Float16);
    float vals[4]={0,2,-2,1};
    for(int i=0;i<4;i++) in->f16()[i]=(float16)vals[i];
    Sigmoid s; auto out = s.forward({in})[0];
    Device::instance().finish();
    CHECK_CLOSE((float)out->f16()[0], 0.5f, 2e-2f);
    CHECK_CLOSE((float)out->f16()[1], 1.0f/(1.0f+std::exp(-2.0f)), 2e-2f);
}

int main() {
    std::cout << "=== test_activations ===\n";
    RUN_TEST(t_sigmoid_f32,     "sigmoid_f32");
    RUN_TEST(t_tanh_f32,        "tanh_f32");
    RUN_TEST(t_leaky_f32,       "leaky_relu_f32");
    RUN_TEST(t_gelu_f32,        "gelu_f32");
    RUN_TEST(t_sigmoid_f16_gpu, "sigmoid_f16_gpu");
    std::cout << "\nResults: " << _tests_passed << " passed, "
              << _tests_failed << " failed, " << _tests_skipped << " skipped\n";
    return _tests_failed > 0 ? 1 : 0;
}
