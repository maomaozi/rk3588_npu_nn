#include "test_common.hpp"
#include "nn/tensor.hpp"
using namespace nn;

static void t_create_f16() {
    auto t = Tensor::create({2, 3, 4}, DType::Float16);
    CHECK(t->ndim() == 3);
    CHECK(t->dim(0) == 2); CHECK(t->dim(1) == 3); CHECK(t->dim(2) == 4);
    CHECK(t->numel() == 24); CHECK(t->bytes() == 48);
    CHECK(t->dtype() == DType::Float16); CHECK(t->has_buf());
}
static void t_create_f32() {
    auto t = Tensor::create({10, 5}, DType::Float32);
    CHECK(t->numel() == 50); CHECK(t->bytes() == 200);
}
static void t_strides() {
    auto t = Tensor::create({2, 3, 4});
    CHECK(t->is_contiguous());
    CHECK(t->strides()[0] == 12); CHECK(t->strides()[1] == 4); CHECK(t->strides()[2] == 1);
}
static void t_reshape() {
    auto t = Tensor::create({2, 3, 4}); t->reshape({6, 4});
    CHECK(t->ndim() == 2); CHECK(t->dim(0) == 6); CHECK(t->dim(1) == 4);
    bool caught=false; try{t->reshape({5,5});}catch(const std::runtime_error&){caught=true;} CHECK(caught);
}
static void t_flatten() {
    auto t = Tensor::create({2, 3, 4});
    auto f = t->flatten(); CHECK(f.ndim() == 1); CHECK(f.dim(0) == 24);
    CHECK(t->use_count() >= 2); // 零拷贝共享
    auto f2 = t->flatten(1); CHECK(f2.ndim() == 2); CHECK(f2.dim(1) == 12);
}
static void t_zero_init() {
    auto t = Tensor::create({4, 4}, DType::Float32);
    for (int i = 0; i < 16; i++) CHECK(t->f32()[i] == 0.0f);
}
static void t_write_read() {
    auto t = Tensor::create({3}, DType::Float32);
    t->f32()[0] = 1.5f; t->f32()[1] = -2.0f; t->f32()[2] = 3.0f;
    CHECK(t->f32()[0] == 1.5f); CHECK(t->f32()[1] == -2.0f); CHECK(t->f32()[2] == 3.0f);
}
static void t_shape_str() {
    auto t = Tensor::create({2, 3, 4});
    CHECK(t->shape_str() == "[2, 3, 4]");
}
static void t_view() {
    auto t = Tensor::create({2, 3, 4});
    auto v = t->view({6, 4});
    CHECK(v.ndim() == 2); CHECK(v.dim(0) == 6); CHECK(v.numel() == 24);
}

int main() {
    std::cout << "=== test_tensor ===\n";
    RUN_TEST(t_create_f16,   "create_f16");
    RUN_TEST(t_create_f32,   "create_f32");
    RUN_TEST(t_strides,      "strides_contiguous");
    RUN_TEST(t_reshape,      "reshape");
    RUN_TEST(t_flatten,      "flatten");
    RUN_TEST(t_zero_init,    "zero_initialized");
    RUN_TEST(t_write_read,   "write_read_f32");
    RUN_TEST(t_shape_str,    "shape_str");
    RUN_TEST(t_view,         "view");
    std::cout << "\nResults: " << _tests_passed << " passed, "
              << _tests_failed << " failed, "
              << _tests_skipped << " skipped\n";
    return _tests_failed > 0 ? 1 : 0;
}
