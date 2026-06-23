#include "test_common.hpp"
#include "nn/ops/elementwise.hpp"
#include "nn/device.hpp"
using namespace nn;

static void t_add() {
    Device::instance().init();
    auto a=Tensor::create({6},DType::Float32),b=Tensor::create({6},DType::Float32);
    for(int i=0;i<6;i++){a->f32()[i]=(float)(i+1);b->f32()[i]=(float)(i*2);}
    Add add;auto out=add.forward({a,b})[0];
    Device::instance().finish();
    for(int i=0;i<6;i++)CHECK_CLOSE(out->f32()[i],(float)(i+1+i*2),1e-5f);
}
static void t_add_bwd() {
    Device::instance().init();
    auto a=Tensor::create({3},DType::Float32),b=Tensor::create({3},DType::Float32);
    Add add;add.forward({a,b});
    auto go=Tensor::create({3},DType::Float32);
    go->f32()[0]=1.0f;go->f32()[1]=2.0f;go->f32()[2]=3.0f;
    auto g=add.backward({go});
    for(int i=0;i<3;i++){CHECK_CLOSE(g[0]->f32()[i],go->f32()[i],1e-5f);CHECK_CLOSE(g[1]->f32()[i],go->f32()[i],1e-5f);}
}
static void t_mul() {
    Device::instance().init();
    auto a=Tensor::create({4},DType::Float32),b=Tensor::create({4},DType::Float32);
    a->f32()[0]=2.0f;a->f32()[1]=3.0f;a->f32()[2]=0.0f;a->f32()[3]=-1.0f;
    b->f32()[0]=4.0f;b->f32()[1]=5.0f;b->f32()[2]=6.0f;b->f32()[3]=2.0f;
    Mul mul;auto out=mul.forward({a,b})[0];
    Device::instance().finish();
    CHECK_CLOSE(out->f32()[0],8.0f,1e-5f);CHECK_CLOSE(out->f32()[1],15.0f,1e-5f);
    CHECK_CLOSE(out->f32()[2],0.0f,1e-5f);CHECK_CLOSE(out->f32()[3],-2.0f,1e-5f);
}

int main() {
    std::cout << "=== test_elementwise ===\n";
    RUN_TEST(t_add,     "add_forward");
    RUN_TEST(t_add_bwd, "add_backward");
    RUN_TEST(t_mul,     "mul_forward");
    std::cout << "\nResults: " << _tests_passed << " passed, "
              << _tests_failed << " failed, " << _tests_skipped << " skipped\n";
    return _tests_failed > 0 ? 1 : 0;
}
