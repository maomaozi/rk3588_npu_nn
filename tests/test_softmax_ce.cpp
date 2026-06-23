#include "test_common.hpp"
#include "nn/ops/softmax_ce.hpp"
#include "nn/device.hpp"
#include <cmath>
using namespace nn;

static void t_perfect() {
    Device::instance().init();
    auto logits=Tensor::create({2,3},DType::Float16);
    auto*l=logits->f16();
    l[0]=(float16)10.0f;l[1]=(float16)0.0f;l[2]=(float16)0.0f;
    l[3]=(float16)0.0f;l[4]=(float16)10.0f;l[5]=(float16)0.0f;
    auto labels=Tensor::create({2},DType::Int32);
    labels->i32()[0]=0;labels->i32()[1]=1;
    SoftmaxCrossEntropy fn;auto lt=fn.forward({logits,labels})[0];
    CHECK(lt->f32()[0]<0.001f); CHECK_CLOSE(fn.accuracy(),100.0f,1e-3f);
}
static void t_wrong() {
    Device::instance().init();
    auto logits=Tensor::create({1,3},DType::Float16);
    logits->f16()[0]=(float16)0.0f;logits->f16()[1]=(float16)0.0f;logits->f16()[2]=(float16)10.0f;
    auto labels=Tensor::create({1},DType::Int32);labels->i32()[0]=0;
    SoftmaxCrossEntropy fn;auto lt=fn.forward({logits,labels})[0];
    CHECK(lt->f32()[0]>1.0f);
}
static void t_grad_sum() {
    Device::instance().init();
    auto logits=Tensor::create({1,5},DType::Float16);
    for(int i=0;i<5;i++)logits->f16()[i]=(float16)(float)i;
    auto labels=Tensor::create({1},DType::Int32);labels->i32()[0]=2;
    SoftmaxCrossEntropy fn;fn.forward({logits,labels});
    float s=0;for(int i=0;i<5;i++)s+=test::to_float(logits->f16()[i]);
    CHECK(std::fabs(s)<5e-3f);  // float16 精度限制
}

int main() {
    std::cout << "=== test_softmax_ce ===\n";
    RUN_TEST(t_perfect,  "loss_perfect");
    RUN_TEST(t_wrong,    "loss_wrong");
    RUN_TEST(t_grad_sum, "gradient_sum_zero");
    std::cout << "\nResults: " << _tests_passed << " passed, "
              << _tests_failed << " failed, " << _tests_skipped << " skipped\n";
    return _tests_failed > 0 ? 1 : 0;
}
