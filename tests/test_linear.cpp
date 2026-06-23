#include "test_common.hpp"
#include "nn/ops/linear.hpp"
#include "nn/device.hpp"
using namespace nn;

static void t_shape() {
    Device::instance().init();
    Linear fc(4,3,false,false);
    auto in=Tensor::create({2,4},DType::Float16);
    auto out=fc.forward({in})[0];
    Device::instance().finish();
    CHECK_EQ(out->dim(0),2);CHECK_EQ(out->dim(1),3);
}
static void t_params() {
    Linear fc(4,3,true,false);
    CHECK(fc.params_.size()>=1);CHECK(fc.grad_params_.size()>=1);
}

int main() {
    std::cout << "=== test_linear ===\n";
    RUN_TEST(t_shape,  "forward_output_shape");
    RUN_TEST(t_params, "has_params");
    std::cout << "\nResults: " << _tests_passed << " passed, "
              << _tests_failed << " failed, " << _tests_skipped << " skipped\n";
    return _tests_failed > 0 ? 1 : 0;
}
