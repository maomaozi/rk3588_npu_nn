/**
 * Conv2dGpu 单元测试 —— GPU CLBlast GEMM vs CPU 参考实现
 */
#include "test_common.hpp"
#include "nn/ops/conv2d_gpu.hpp"
#include "nn/device.hpp"
#include <cmath>
#include <cstring>
#include <cstdio>
#include <unistd.h>
using namespace nn;

// CPU 参考: Conv2D forward
static void cpu_conv2d_fwd(const float* in, const float* W, float* out,
                            int B, int Ci, int H, int W_, int Co,
                            int kh, int kw, int s, int p) {
    int OH = (H + 2 * p - kh) / s + 1;
    int OW = (W_ + 2 * p - kw) / s + 1;
    int Kd = Ci * kh * kw;
    for (int b = 0; b < B; b++)
        for (int oc = 0; oc < Co; oc++)
            for (int oh = 0; oh < OH; oh++)
                for (int ow = 0; ow < OW; ow++) {
                    float sum = 0;
                    for (int ci = 0; ci < Ci; ci++)
                        for (int r = 0; r < kh; r++)
                            for (int kc = 0; kc < kw; kc++) {
                                int hi = oh * s - p + r;
                                int wi = ow * s - p + kc;
                                if (hi >= 0 && hi < H && wi >= 0 && wi < W_) {
                                    float iv = in[((b * Ci + ci) * H + hi) * W_ + wi];
                                    float wv = W[oc * Kd + (ci * kh + r) * kw + kc];
                                    sum += iv * wv;
                                }
                            }
                    out[((b * Co + oc) * OH + oh) * OW + ow] = sum;
                }
}

static void t_conv2d_gpu_output_shape() {
    Device::instance().init();
    auto in = Tensor::create({2, 1, 8, 8}, DType::Float16);
    Conv2dGpu conv(1, 2, 3, 1, 1);
    auto out = conv.forward({in})[0];
    // same padding: OH=8, OW=8
    CHECK_EQ(out->dim(0), 2);
    CHECK_EQ(out->dim(1), 2);
    CHECK_EQ(out->dim(2), 8);
    CHECK_EQ(out->dim(3), 8);
}

static void t_conv2d_gpu_forward_values() {
    Device::instance().init();
    int B = 1, Ci = 1, H = 4, W_ = 4, Co = 1;
    int kh = 2, kw = 2, s = 2, p = 0;
    // OH=2, OW=2

    auto in = Tensor::create({B, Ci, H, W_}, DType::Float16);
    auto* ip = in->f16();
    for (int i = 0; i < B * Ci * H * W_; i++)
        ip[i] = (float16)((float)(i + 1));

    Conv2dGpu conv(Ci, Co, kh, s, p);
    auto W = conv.params_[0];
    auto* wp = W->f16();
    for (int i = 0; i < Co * Ci * kh * kw; i++)
        wp[i] = (float16)0.5f;

    auto out = conv.forward({in})[0];
    Device::instance().finish();

    // CPU 参考
    std::vector<float> f_in(B * Ci * H * W_);
    for (int i = 0; i < B * Ci * H * W_; i++) f_in[i] = (float)ip[i];
    std::vector<float> f_W(Co * Ci * kh * kw);
    for (int i = 0; i < Co * Ci * kh * kw; i++) f_W[i] = (float)wp[i];
    std::vector<float> f_ref(B * Co * 2 * 2);
    cpu_conv2d_fwd(f_in.data(), f_W.data(), f_ref.data(), B, Ci, H, W_, Co, kh, kw, s, p);

    auto* op = out->f16();
    bool ok = true;
    for (int i = 0; i < B * Co * 2 * 2; i++) {
        float diff = std::fabs((float)op[i] - f_ref[i]);
        if (diff > 0.05f) { ok = false; break; }
    }
    CHECK(ok);
}

static void t_conv2d_gpu_backward_no_crash() {
    Device::instance().init();
    int B = 1, Ci = 1, H = 6, W_ = 6, Co = 2;
    int kh = 2, kw = 2, s = 2, p = 0;
    // OH=3, OW=3

    auto in = Tensor::create({B, Ci, H, W_}, DType::Float16);
    auto* ip = in->f16();
    for (int i = 0; i < B * Ci * H * W_; i++)
        ip[i] = (float16)((float)(i % 10) * 0.1f);

    Conv2dGpu conv(Ci, Co, kh, s, p);
    auto out = conv.forward({in})[0];

    auto go = Tensor::create(out->shape(), DType::Float16);
    auto* gop = go->f16();
    for (int i = 0; i < go->numel(); i++) gop[i] = (float16)0.1f;

    auto gi = conv.backward({go})[0];
    Device::instance().finish();

    CHECK_EQ(gi->dim(0), B);
    CHECK_EQ(gi->dim(1), Ci);
    CHECK_EQ(gi->dim(2), H);
    CHECK_EQ(gi->dim(3), W_);

    // dW 应非零
    auto& dW = conv.grad_params_[0];
    float max_grad = 0;
    for (int i = 0; i < dW->numel(); i++)
        max_grad = std::max(max_grad, std::fabs(dW->f32()[i]));
    CHECK(max_grad > 0.0f);
}

int main() {
    std::cout << "=== test_conv2d_gpu ===\n";
    RUN_TEST(t_conv2d_gpu_output_shape,     "output_shape");
    RUN_TEST(t_conv2d_gpu_forward_values,   "forward_values");
    RUN_TEST(t_conv2d_gpu_backward_no_crash,"backward_no_crash");
    std::cout << "\nResults: " << _tests_passed << " passed, "
              << _tests_failed << " failed, " << _tests_skipped << " skipped\n";
    fflush(stdout); fflush(stderr);
    _exit(_tests_failed > 0 ? 1 : 0);
}
