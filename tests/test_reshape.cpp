#include "test_common.hpp"
#include "nn/ops/reshape.hpp"
using namespace nn;

static void t_shape() {
    auto in = Tensor::create({2,3,4}, DType::Float32);
    Reshape r({6,4}); auto out = r.forward({in})[0];
    CHECK_EQ(out->ndim(), 2); CHECK_EQ(out->dim(0), 6); CHECK_EQ(out->dim(1), 4);
}
static void t_infer_neg1() {
    auto in = Tensor::create({2,3,4}, DType::Float32);
    Reshape r({2,-1}); auto out = r.forward({in})[0];
    CHECK_EQ(out->ndim(), 2); CHECK_EQ(out->dim(0), 2); CHECK_EQ(out->dim(1), 12);
}
static void t_infer_via_shapes() {
    auto in = Tensor::create({4,5}, DType::Float32);
    Reshape r({-1});
    auto os = r.infer_output_shapes({in});
    CHECK_EQ(os[0]->ndim(), 1); CHECK_EQ(os[0]->dim(0), 20);
}
static void t_zero_copy() {
    auto in = Tensor::create({4,4}, DType::Float32);
    for (int i=0;i<16;i++) in->f32()[i]=(float)i;
    Reshape r({2,8}); auto out = r.forward({in})[0];
    out->f32()[0] = 99.0f;
    CHECK_EQ(in->f32()[0], 99.0f);   // 共享 buffer
}
static void t_bwd_shape() {
    auto in = Tensor::create({2,3,4}, DType::Float32);
    Reshape r({6,4}); auto out = r.forward({in})[0];
    auto go = Tensor::create(out->shape(), DType::Float32);
    auto gi = r.backward({go})[0];
    CHECK(gi->shape() == in->shape());
}
static void t_mismatch_throws() {
    auto in = Tensor::create({2,3}, DType::Float32);
    Reshape r({5});
    bool threw = false;
    try { r.forward({in}); } catch (...) { threw = true; }
    CHECK(threw);
}

int main() {
    std::cout << "=== test_reshape ===\n";
    RUN_TEST(t_shape,           "forward_shape");
    RUN_TEST(t_infer_neg1,      "infer_-1_dim");
    RUN_TEST(t_infer_via_shapes,"infer_output_shapes");
    RUN_TEST(t_zero_copy,       "zero_copy_share");
    RUN_TEST(t_bwd_shape,       "backward_shape");
    RUN_TEST(t_mismatch_throws, "mismatch_throws");
    std::cout << "\nResults: " << _tests_passed << " passed, "
              << _tests_failed << " failed, " << _tests_skipped << " skipped\n";
    return _tests_failed > 0 ? 1 : 0;
}
