#include "test_common.hpp"
#include "nn/ops/flatten.hpp"
using namespace nn;

static void t_shape() {
    auto in=Tensor::create({2,3,4,5},DType::Float32);
    Flatten flat(1); auto out=flat.forward({in})[0];
    CHECK_EQ(out->ndim(),2);CHECK_EQ(out->dim(0),2);CHECK_EQ(out->dim(1),60);
}
static void t_start_dim0() {
    auto in=Tensor::create({2,3,4},DType::Float32);
    Flatten flat(0); auto out=flat.forward({in})[0];
    CHECK_EQ(out->ndim(),1);CHECK_EQ(out->dim(0),24);
}
static void t_zero_copy() {
    auto in=Tensor::create({4,4},DType::Float32);
    for(int i=0;i<16;i++)in->f32()[i]=(float)i;
    Flatten flat; auto out=flat.forward({in})[0];
    out->f32()[0]=99.0f; CHECK_EQ(in->f32()[0],99.0f);
}
static void t_bwd() {
    auto in=Tensor::create({2,3,4},DType::Float32);
    Flatten flat(1); auto out=flat.forward({in})[0];
    auto go=Tensor::create(out->shape(),DType::Float32);
    auto gi=flat.backward({go})[0];
    CHECK(gi->shape()==in->shape());
}

int main() {
    std::cout << "=== test_flatten ===\n";
    RUN_TEST(t_shape,    "forward_shape");
    RUN_TEST(t_start_dim0,"forward_start_dim_0");
    RUN_TEST(t_zero_copy,"zero_copy_share");
    RUN_TEST(t_bwd,      "backward_shape");
    std::cout << "\nResults: " << _tests_passed << " passed, "
              << _tests_failed << " failed, " << _tests_skipped << " skipped\n";
    return _tests_failed > 0 ? 1 : 0;
}
