#include "test_common.hpp"
#include "nn/ops/relu.hpp"
#include "nn/device.hpp"
using namespace nn;

static void t_fwd_f32() {
    Device::instance().init();
    auto in = Tensor::create({6}, DType::Float32);
    auto* d = in->f32();
    d[0]=1.0f;d[1]=-2.0f;d[2]=3.0f;d[3]=-4.0f;d[4]=0.0f;d[5]=5.0f;
    ReLU relu; auto out = relu.forward({in})[0];
    Device::instance().finish();
    std::vector<float> ref(6);
    test::cpu_ref::relu_fwd(d, ref.data(), 6);
    for (int i=0;i<6;i++) CHECK_CLOSE(out->f32()[i], ref[i], 1e-5f);
}
static void t_fwd_f16() {
    Device::instance().init();
    auto in = Tensor::create({4}, DType::Float16);
    auto* d=in->f16();
    d[0]=(float16)1.5f;d[1]=(float16)(-0.5f);d[2]=(float16)0.0f;d[3]=(float16)(-3.0f);
    ReLU relu; auto out=relu.forward({in})[0];
    Device::instance().finish();
    auto* o=out->f16();
    CHECK(test::to_float(o[0])==1.5f); CHECK(test::to_float(o[1])==0.0f);
    CHECK(test::to_float(o[2])==0.0f); CHECK(test::to_float(o[3])==0.0f);
}
static void t_bwd() {
    Device::instance().init();
    auto in = Tensor::create({4}, DType::Float32);
    in->f32()[0]=2.0f;in->f32()[1]=-1.0f;in->f32()[2]=0.0f;in->f32()[3]=-3.0f;
    ReLU relu;relu.forward({in});
    auto go=Tensor::create({4},DType::Float32);
    go->f32()[0]=1.0f;go->f32()[1]=2.0f;go->f32()[2]=3.0f;go->f32()[3]=4.0f;
    auto gi=relu.backward({go})[0];
    Device::instance().finish();
    CHECK_CLOSE(gi->f32()[0],1.0f,1e-5f); CHECK_CLOSE(gi->f32()[1],0.0f,1e-5f);
    CHECK_CLOSE(gi->f32()[2],0.0f,1e-5f); CHECK_CLOSE(gi->f32()[3],0.0f,1e-5f);
}

int main() {
    std::cout << "=== test_relu ===\n";
    RUN_TEST(t_fwd_f32, "forward_f32");
    RUN_TEST(t_fwd_f16, "forward_f16");
    RUN_TEST(t_bwd,     "backward");
    std::cout << "\nResults: " << _tests_passed << " passed, "
              << _tests_failed << " failed, " << _tests_skipped << " skipped\n";
    return _tests_failed > 0 ? 1 : 0;
}
