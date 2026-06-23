#include "test_common.hpp"
#include "nn/ops/batchnorm2d.hpp"
#include "nn/device.hpp"
using namespace nn;

static void t_shape() {
    Device::instance().init();
    BatchNorm2D bn(3);
    auto in=Tensor::create({2,3,4,4},DType::Float16);
    auto out=bn.forward({in})[0];
    CHECK(out->shape()==in->shape());
}
static void t_params() {
    BatchNorm2D bn(4);
    CHECK(bn.params_.size()==2);
}

int main() {
    std::cout << "=== test_batchnorm2d ===\n";
    RUN_TEST(t_shape,  "forward_output_shape");
    RUN_TEST(t_params, "has_params");
    std::cout << "\nResults: " << _tests_passed << " passed, "
              << _tests_failed << " failed, " << _tests_skipped << " skipped\n";
    return _tests_failed > 0 ? 1 : 0;
}
