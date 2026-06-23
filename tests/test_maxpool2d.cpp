#include "test_common.hpp"
#include "nn/ops/maxpool2d.hpp"
#include "nn/device.hpp"
using namespace nn;

static void t_fwd() {
    Device::instance().init();
    auto in = Tensor::create({1,1,4,4}, DType::Float32);
    for(int i=0;i<16;i++) in->f32()[i]=(float)(i+1);
    MaxPool2D pool(2,2,0); auto out=pool.forward({in})[0];
    Device::instance().finish();
    auto* o=out->f32();
    CHECK_CLOSE(o[0],6.0f,1e-5f);CHECK_CLOSE(o[1],8.0f,1e-5f);
    CHECK_CLOSE(o[2],14.0f,1e-5f);CHECK_CLOSE(o[3],16.0f,1e-5f);
}
static void t_argmax() {
    Device::instance().init();
    auto in=Tensor::create({1,2,2},DType::Float32);
    in->f32()[0]=5.0f;in->f32()[1]=2.0f;in->f32()[2]=3.0f;in->f32()[3]=4.0f;
    MaxPool2D pool(2,2,0); pool.forward({in});
    Device::instance().finish();
    CHECK_EQ(pool.saved_for_backward_[0]->i32()[0], 0);
}
static void t_bwd() {
    Device::instance().init();
    auto in=Tensor::create({1,1,4,4},DType::Float32);
    for(int i=0;i<16;i++) in->f32()[i]=(float)i;
    MaxPool2D pool(2,2,0); pool.forward({in});
    auto go=Tensor::create({1,1,2,2},DType::Float32);
    go->f32()[0]=1.0f;go->f32()[1]=2.0f;go->f32()[2]=3.0f;go->f32()[3]=4.0f;
    auto gi=pool.backward({go})[0];
    Device::instance().finish();
    int nz=0;for(int i=0;i<16;i++)if(gi->f32()[i]!=0.0f)nz++;
    CHECK_EQ(nz,4);
}

int main() {
    std::cout << "=== test_maxpool2d ===\n";
    RUN_TEST(t_fwd,    "forward_2x2");
    RUN_TEST(t_argmax, "argmax_correct");
    RUN_TEST(t_bwd,    "backward_scatter");
    std::cout << "\nResults: " << _tests_passed << " passed, "
              << _tests_failed << " failed, " << _tests_skipped << " skipped\n";
    return _tests_failed > 0 ? 1 : 0;
}
