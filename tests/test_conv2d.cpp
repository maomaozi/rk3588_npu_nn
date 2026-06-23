#include "test_common.hpp"
#include "nn/ops/conv2d.hpp"
#include "nn/device.hpp"
using namespace nn;

static void t_same() {
    Device::instance().init();
    Conv2D conv(1,2,3,1,1);
    auto in=Tensor::create({1,1,4,4},DType::Float16);
    auto out=conv.forward({in})[0];
    CHECK_EQ(out->dim(0),1);CHECK_EQ(out->dim(1),2);
    CHECK_EQ(out->dim(2),4);CHECK_EQ(out->dim(3),4);
}
static void t_valid() {
    Device::instance().init();
    Conv2D conv(1,1,3,1,0);
    auto in=Tensor::create({1,1,6,6},DType::Float16);
    auto out=conv.forward({in})[0];
    CHECK_EQ(out->dim(2),4);CHECK_EQ(out->dim(3),4);
}
static void t_params() {
    Conv2D conv(1,4,3,1,1);
    CHECK(conv.params_.size()==1);
}

int main() {
    std::cout << "=== test_conv2d ===\n";
    RUN_TEST(t_same,   "same_padding_shape");
    RUN_TEST(t_valid,  "valid_padding_shape");
    RUN_TEST(t_params, "has_params");
    std::cout << "\nResults: " << _tests_passed << " passed, "
              << _tests_failed << " failed, " << _tests_skipped << " skipped\n";
    return _tests_failed > 0 ? 1 : 0;
}
