#include "test_common.hpp"
#include "nn/ops/mse.hpp"
#include "nn/device.hpp"
#include <cmath>
using namespace nn;

static void t_loss_grad_f32() {
    auto pred = Tensor::create({1,3}, DType::Float32);
    auto tgt  = Tensor::create({1,3}, DType::Float32);
    pred->f32()[0]=1; pred->f32()[1]=2; pred->f32()[2]=3;
    tgt->f32()[0]=0;  tgt->f32()[1]=0;  tgt->f32()[2]=0;
    MSELoss m; auto l = m.forward({pred,tgt})[0];
    CHECK_CLOSE(l->f32()[0], 14.0f/3.0f, 1e-4f);
    CHECK_CLOSE(m.loss(), 14.0f/3.0f, 1e-4f);
    auto g = m.backward({})[0];   // grad = 2(p-t)/N
    CHECK_CLOSE(g->f32()[0], 2.0f/3.0f, 1e-4f);
    CHECK_CLOSE(g->f32()[1], 4.0f/3.0f, 1e-4f);
    CHECK_CLOSE(g->f32()[2], 6.0f/3.0f, 1e-4f);
}
static void t_zero_loss() {
    auto pred = Tensor::create({4}, DType::Float32);
    auto tgt  = Tensor::create({4}, DType::Float32);
    for(int i=0;i<4;i++){ pred->f32()[i]=2.5f; tgt->f32()[i]=2.5f; }
    MSELoss m; m.forward({pred,tgt});
    CHECK_CLOSE(m.loss(), 0.0f, 1e-6f);
}
static void t_loss_f16_gpu() {
    Device::instance().init();
    if(!Device::instance().gpu_ok()) SKIP("no gpu");
    int N=1024;
    auto pred = Tensor::create({N}, DType::Float16);
    auto tgt  = Tensor::create({N}, DType::Float16);
    for(int i=0;i<N;i++){ pred->f16()[i]=(float16)1.0f; tgt->f16()[i]=(float16)0.0f; }
    MSELoss m; m.forward({pred,tgt});
    CHECK_CLOSE(m.loss(), 1.0f, 1e-2f);   // mean of 1^2
    auto g = m.backward({})[0];
    Device::instance().finish();
    CHECK_CLOSE((float)g->f16()[0], 2.0f/(float)N, 1e-3f);
}

int main() {
    std::cout << "=== test_mse ===\n";
    RUN_TEST(t_loss_grad_f32, "loss_grad_f32");
    RUN_TEST(t_zero_loss,     "zero_loss");
    RUN_TEST(t_loss_f16_gpu,  "loss_f16_gpu");
    std::cout << "\nResults: " << _tests_passed << " passed, "
              << _tests_failed << " failed, " << _tests_skipped << " skipped\n";
    return _tests_failed > 0 ? 1 : 0;
}
