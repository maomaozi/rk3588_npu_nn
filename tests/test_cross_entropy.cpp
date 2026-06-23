#include "test_common.hpp"
#include "nn/ops/cross_entropy.hpp"
#include "nn/device.hpp"
#include <cmath>
using namespace nn;

// probs [[0.7,0.2,0.1],[0.1,0.3,0.6]], labels [0,2]
static void fill(Tensor::Ptr p, Tensor::Ptr lab) {
    float v[6]={0.7f,0.2f,0.1f, 0.1f,0.3f,0.6f};
    for(int i=0;i<6;i++) p->f32()[i]=v[i];
    lab->i32()[0]=0; lab->i32()[1]=2;
}
static void t_loss_f32() {
    auto p = Tensor::create({2,3}, DType::Float32);
    auto lab = Tensor::create({2}, DType::Int32);
    fill(p,lab);
    CrossEntropy ce; auto l = ce.forward({p,lab})[0];
    float exp = 0.5f*(-std::log(0.7f) - std::log(0.6f));
    CHECK_CLOSE(l->f32()[0], exp, 1e-4f);
    CHECK_CLOSE(ce.accuracy(), 100.0f, 1e-3f);   // 两行 argmax 命中
}
static void t_grad_f32() {
    auto p = Tensor::create({2,3}, DType::Float32);
    auto lab = Tensor::create({2}, DType::Int32);
    fill(p,lab);
    CrossEntropy ce; ce.forward({p,lab});
    auto g = ce.backward({})[0];
    // 仅 label 位非零: grad = -1/(B*p)
    CHECK_CLOSE(g->f32()[0], -1.0f/(2.0f*0.7f), 1e-4f);  // [0,label0]
    CHECK_CLOSE(g->f32()[1], 0.0f, 1e-6f);
    CHECK_CLOSE(g->f32()[2], 0.0f, 1e-6f);
    CHECK_CLOSE(g->f32()[5], -1.0f/(2.0f*0.6f), 1e-4f);  // [1,label2]
    CHECK_CLOSE(g->f32()[3], 0.0f, 1e-6f);
}
static void t_loss_f16_gpu() {
    Device::instance().init();
    if(!Device::instance().gpu_ok()) SKIP("no gpu");
    auto p = Tensor::create({2,3}, DType::Float16);
    auto lab = Tensor::create({2}, DType::Int32);
    float v[6]={0.7f,0.2f,0.1f, 0.1f,0.3f,0.6f};
    for(int i=0;i<6;i++) p->f16()[i]=(float16)v[i];
    lab->i32()[0]=0; lab->i32()[1]=2;
    CrossEntropy ce; ce.forward({p,lab});
    Device::instance().finish();
    float exp = 0.5f*(-std::log(0.7f) - std::log(0.6f));
    CHECK_CLOSE(ce.loss(), exp, 3e-2f);
    CHECK_CLOSE(ce.accuracy(), 100.0f, 1e-3f);
    auto g = ce.backward({})[0];
    CHECK_CLOSE((float)g->f16()[1], 0.0f, 1e-3f);   // 非 label 位清零
}

int main() {
    std::cout << "=== test_cross_entropy ===\n";
    RUN_TEST(t_loss_f32,     "loss_f32");
    RUN_TEST(t_grad_f32,     "grad_f32");
    RUN_TEST(t_loss_f16_gpu, "loss_f16_gpu");
    std::cout << "\nResults: " << _tests_passed << " passed, "
              << _tests_failed << " failed, " << _tests_skipped << " skipped\n";
    return _tests_failed > 0 ? 1 : 0;
}
