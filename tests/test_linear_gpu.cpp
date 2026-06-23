/**
 * LinearGpu 单元测试 —— GPU CLBlast GEMM vs CPU 参考实现
 */
#include "test_common.hpp"
#include "nn/ops/linear_gpu.hpp"
#include "nn/device.hpp"
#include <cmath>
#include <cstring>
#include <cstdio>
#include <unistd.h>
using namespace nn;

// CPU 参考: Linear forward
static void cpu_linear_fwd(const float16* in, const float16* W, const float16* bias,
                            float16* out, int B, int inf, int outf, bool relu) {
    for (int b = 0; b < B; b++) {
        for (int o = 0; o < outf; o++) {
            float sum = bias ? (float)bias[o] : 0.0f;
            for (int i = 0; i < inf; i++)
                sum += (float)in[b * inf + i] * (float)W[o * inf + i];
            out[b * outf + o] = (float16)(relu && sum < 0.0f ? 0.0f : sum);
        }
    }
}

// CPU 参考: Linear backward dX
static void cpu_linear_bwd_dx(const float16* go, const float16* W,
                               float16* gi, int B, int inf, int outf) {
    for (int b = 0; b < B; b++) {
        for (int i = 0; i < inf; i++) {
            float sum = 0;
            for (int o = 0; o < outf; o++)
                sum += (float)go[b * outf + o] * (float)W[o * inf + i];
            gi[b * inf + i] = (float16)sum;
        }
    }
}

// CPU 参考: Linear backward dW
static void cpu_linear_bwd_dw(const float16* go, const float16* in,
                               float* dW, int B, int inf, int outf) {
    for (int o = 0; o < outf; o++)
        for (int i = 0; i < inf; i++)
            for (int b = 0; b < B; b++)
                dW[o * inf + i] += (float)go[b * outf + o] * (float)in[b * inf + i];
}

static void t_linear_gpu_output_shape() {
    Device::instance().init();
    auto in = Tensor::create({4, 8}, DType::Float16);
    LinearGpu fc(8, 16, true, false);
    auto out = fc.forward({in})[0];
    CHECK_EQ(out->dim(0), 4);
    CHECK_EQ(out->dim(1), 16);
}

static void t_linear_gpu_forward_values() {
    Device::instance().init();
    int B = 2, inf = 4, outf = 3;

    // 手动设置输入和权重
    auto in = Tensor::create({B, inf}, DType::Float16);
    auto* ip = in->f16();
    for (int i = 0; i < B * inf; i++) ip[i] = (float16)((float)(i + 1) * 0.1f);

    LinearGpu fc(inf, outf, true, false);
    // 覆盖为确定值
    auto W = fc.params_[0];
    auto bias = fc.params_[1];
    auto* wp = W->f16();
    auto* bp = bias->f16();
    for (int o = 0; o < outf; o++) {
        bp[o] = (float16)((float)o * 0.1f);
        for (int i = 0; i < inf; i++)
            wp[o * inf + i] = (float16)((float)(o * inf + i + 1) * 0.1f);
    }

    auto out = fc.forward({in})[0];
    Device::instance().finish();

    // CPU 参考
    auto ref = Tensor::create({B, outf}, DType::Float16);
    cpu_linear_fwd(ip, wp, bp, ref->f16(), B, inf, outf, false);

    // 比较
    auto* op = out->f16();
    auto* rp = ref->f16();
    bool ok = true;
    for (int i = 0; i < B * outf; i++) {
        float diff = std::fabs((float)op[i] - (float)rp[i]);
        if (diff > 0.02f) { ok = false; break; }  // FP16 容差
    }
    CHECK(ok);
}

static void t_linear_gpu_relu() {
    Device::instance().init();
    int B = 1, inf = 2, outf = 2;

    auto in = Tensor::create({B, inf}, DType::Float16);
    auto* ip = in->f16();
    ip[0] = (float16)1.0f; ip[1] = (float16)-1.0f;

    LinearGpu fc(inf, outf, false, true);
    auto W = fc.params_[0];
    auto* wp = W->f16();
    wp[0] = (float16)-1.0f; wp[1] = (float16)0.0f;
    wp[2] = (float16)1.0f;  wp[3] = (float16)0.0f;

    auto out = fc.forward({in})[0];
    Device::instance().finish();

    // C = in × Wᵀ = [1,-1] × [[-1,0],[1,0]] = [1* -1 + -1*0, 1*1 + -1*0] = [-1, 1]
    // ReLU: [0, 1]
    auto* op = out->f16();
    CHECK((float)op[0] <= 0.01f);  // ~0
    CHECK_CLOSE((float)op[1], 1.0f, 0.02f);
}

static void t_linear_gpu_backward_dx() {
    Device::instance().init();
    int B = 2, inf = 3, outf = 2;

    auto in = Tensor::create({B, inf}, DType::Float16);
    auto* ip = in->f16();
    for (int i = 0; i < B * inf; i++) ip[i] = (float16)((float)(i + 1) * 0.1f);

    LinearGpu fc(inf, outf, false, false);
    auto W = fc.params_[0];
    auto* wp = W->f16();
    for (int i = 0; i < outf * inf; i++) wp[i] = (float16)((float)(i + 1) * 0.1f);

    auto out = fc.forward({in})[0];
    fc.saved_for_backward_.clear();
    fc.saved_for_backward_.push_back(in);

    // 构造 go
    auto go = Tensor::create({B, outf}, DType::Float16);
    auto* gop = go->f16();
    for (int i = 0; i < B * outf; i++) gop[i] = (float16)1.0f;

    auto gi = fc.backward({go})[0];
    Device::instance().finish();

    // CPU 参考
    auto ref = Tensor::create({B, inf}, DType::Float16);
    cpu_linear_bwd_dx(gop, wp, ref->f16(), B, inf, outf);

    auto* gip = gi->f16();
    auto* rp = ref->f16();
    bool ok = true;
    for (int i = 0; i < B * inf; i++) {
        float diff = std::fabs((float)gip[i] - (float)rp[i]);
        if (diff > 0.05f) { ok = false; break; }
    }
    CHECK(ok);
}

static void t_linear_gpu_sgd() {
    Device::instance().init();
    int inf = 4, outf = 2;

    LinearGpu fc(inf, outf, true, false);
    auto W = fc.params_[0];
    float16 w0 = W->f16()[0];

    // 伪造梯度
    auto& dW = fc.grad_params_[0];
    auto* dwp = dW->f32();
    for (int i = 0; i < outf * inf; i++) dwp[i] = 0.1f;

    fc.optimizer_step(0.01f, 0.0f, 0.0f);
    Device::instance().finish();  // 等 GPU 完成 SGD

    // 权重应变化
    float16 w1 = W->f16()[0];
    CHECK((float)w0 != (float)w1);
}

int main() {
    std::cout << "=== test_linear_gpu ===\n";
    RUN_TEST(t_linear_gpu_output_shape, "output_shape");
    RUN_TEST(t_linear_gpu_forward_values, "forward_values");
    RUN_TEST(t_linear_gpu_relu,          "relu");
    RUN_TEST(t_linear_gpu_backward_dx,   "backward_dx");
    RUN_TEST(t_linear_gpu_sgd,           "sgd_update");
    std::cout << "\nResults: " << _tests_passed << " passed, "
              << _tests_failed << " failed, " << _tests_skipped << " skipped\n";
    fflush(stdout); fflush(stderr);
    _exit(_tests_failed > 0 ? 1 : 0);
}
