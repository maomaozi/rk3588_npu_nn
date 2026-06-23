#include "test_common.hpp"
#include "nn/ops/dropout.hpp"
#include "nn/device.hpp"
using namespace nn;

static void t_eval() {
    Device::instance().init();
    Dropout drop(0.5f);drop.eval();
    auto in=Tensor::create({10},DType::Float32);
    for(int i=0;i<10;i++)in->f32()[i]=(float)i;
    auto out=drop.forward({in})[0];
    Device::instance().finish();
    for(int i=0;i<10;i++)CHECK_CLOSE(out->f32()[i],(float)i,1e-5f);
}
static void t_train_shape() {
    Dropout drop(0.3f);drop.train();
    auto in=Tensor::create({20},DType::Float16);
    auto out=drop.forward({in})[0];
    CHECK(out->shape()==in->shape());
}

int main() {
    std::cout << "=== test_dropout ===\n";
    RUN_TEST(t_eval,        "eval_mode_passthrough");
    RUN_TEST(t_train_shape, "train_output_shape");
    std::cout << "\nResults: " << _tests_passed << " passed, "
              << _tests_failed << " failed, " << _tests_skipped << " skipped\n";
    return _tests_failed > 0 ? 1 : 0;
}
