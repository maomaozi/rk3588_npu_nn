/**
 * 激活函数实现 —— GPU 零拷贝，CPU fallback
 * 通用 helper 收敛 fwd/bwd 的样板（acquire/release + 双 dtype fallback）。
 */
#include "nn/ops/activations.hpp"
#include "nn/device.hpp"

#include <cmath>

namespace nn {
namespace {

// 逐元素前向: out = f(in[, param])
Tensor::Ptr act_fwd(const char* kname, const Tensor::Ptr& in, Tensor::Ptr& cache,
                    bool has_param, float param, float (*cpu)(float, float)) {
    int N = in->numel();
    if (!cache || cache->numel() != N || cache->dtype() != in->dtype())
        cache = Tensor::create(in->shape(), in->dtype());
    auto out = cache;

    auto& dev = Device::instance();
    if (dev.gpu_ok() && in->dtype() == DType::Float16) {
        cl_kernel k = dev.get_kernel(kname);
        dev.acquire(*in); dev.acquire(*out);
        int idx = 0;
        detail::sArg(k, idx, in->gpu_buf());
        detail::sArg(k, idx, out->gpu_buf());
        detail::sVal(k, idx, N);
        if (has_param) detail::sVal(k, idx, param);
        // 显式 local size 256: 实测在 N≈2^18 等尺寸下比驱动自选快 ~3×，其余尺寸持平
        size_t local = 256;
        size_t nvec = ((size_t)N + 7) / 8;  // half8: 每线程 8 元素
        size_t global = ((nvec + local - 1) / local) * local;
        clEnqueueNDRangeKernel(dev.queue(), k, 1, nullptr, &global, &local, 0, nullptr, nullptr);
        dev.release(*in); dev.release(*out);
    } else if (in->dtype() == DType::Float32) {
        auto* s = in->f32(); auto* d = out->f32();
        for (int i = 0; i < N; i++) d[i] = cpu(s[i], param);
    } else {
        auto* s = in->f16(); auto* d = out->f16();
        for (int i = 0; i < N; i++) d[i] = (float16)cpu((float)s[i], param);
    }
    return out;
}

// 逐元素反向: 原地修改梯度 g, saved 为前向保存的 y 或 x
Tensor::Ptr act_bwd(const char* kname, const Tensor::Ptr& saved, const Tensor::Ptr& g,
                    bool has_param, float param, float (*cpu)(float, float, float)) {
    int N = g->numel();
    auto& dev = Device::instance();
    if (dev.gpu_ok() && g->dtype() == DType::Float16) {
        cl_kernel k = dev.get_kernel(kname);
        dev.acquire(*saved); dev.acquire(*g);
        int idx = 0;
        detail::sArg(k, idx, saved->gpu_buf());
        detail::sArg(k, idx, g->gpu_buf());
        detail::sVal(k, idx, N);
        if (has_param) detail::sVal(k, idx, param);
        size_t local = 256;
        size_t nvec = ((size_t)N + 7) / 8;  // half8: 每线程 8 元素
        size_t global = ((nvec + local - 1) / local) * local;
        clEnqueueNDRangeKernel(dev.queue(), k, 1, nullptr, &global, &local, 0, nullptr, nullptr);
        dev.release(*saved); dev.release(*g);
    } else if (g->dtype() == DType::Float32) {
        auto* sv = saved->f32(); auto* gg = g->f32();
        for (int i = 0; i < N; i++) gg[i] = cpu(sv[i], gg[i], param);
    } else {
        auto* sv = saved->f16(); auto* gg = g->f16();
        for (int i = 0; i < N; i++) gg[i] = (float16)cpu((float)sv[i], (float)gg[i], param);
    }
    return g;
}

// CPU 参考 (fwd: (x,param)->y ; bwd: (saved,g,param)->g')
float f_sigmoid(float x, float)        { return 1.0f / (1.0f + std::exp(-x)); }
float b_sigmoid(float y, float g, float) { return g * y * (1.0f - y); }
float f_tanh(float x, float)           { return std::tanh(x); }
float b_tanh(float y, float g, float)  { return g * (1.0f - y * y); }
float f_leaky(float x, float s)        { return x > 0.0f ? x : s * x; }
float b_leaky(float x, float g, float s) { return x > 0.0f ? g : s * g; }
float f_gelu(float x, float) {
    float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + std::tanh(u));
}
float b_gelu(float x, float g, float) {
    float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    float t = std::tanh(u);
    float du = 0.7978845608028654f * (1.0f + 3.0f * 0.044715f * x * x);
    return g * (0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * du);
}

} // namespace

// ──── Sigmoid (反向保存输出 y) ────
Sigmoid::Sigmoid() { name_ = "sigmoid"; }
std::vector<Tensor::Ptr> Sigmoid::forward(const std::vector<Tensor::Ptr>& in) {
    auto out = act_fwd("sigmoid_fwd", in[0], fwd_cache_, false, 0.0f, f_sigmoid);
    saved_for_backward_.clear(); saved_for_backward_.push_back(out);
    return {out};
}
std::vector<Tensor::Ptr> Sigmoid::backward(const std::vector<Tensor::Ptr>& go) {
    auto g = act_bwd("sigmoid_bwd", saved_for_backward_[0], go[0], false, 0.0f, b_sigmoid);
    saved_for_backward_.clear(); return {g};
}

// ──── Tanh (反向保存输出 y) ────
Tanh::Tanh() { name_ = "tanh"; }
std::vector<Tensor::Ptr> Tanh::forward(const std::vector<Tensor::Ptr>& in) {
    auto out = act_fwd("tanh_fwd", in[0], fwd_cache_, false, 0.0f, f_tanh);
    saved_for_backward_.clear(); saved_for_backward_.push_back(out);
    return {out};
}
std::vector<Tensor::Ptr> Tanh::backward(const std::vector<Tensor::Ptr>& go) {
    auto g = act_bwd("tanh_bwd", saved_for_backward_[0], go[0], false, 0.0f, b_tanh);
    saved_for_backward_.clear(); return {g};
}

// ──── LeakyReLU (反向保存输入 x) ────
LeakyReLU::LeakyReLU(float negative_slope) : slope_(negative_slope) { name_ = "leaky_relu"; }
std::vector<Tensor::Ptr> LeakyReLU::forward(const std::vector<Tensor::Ptr>& in) {
    auto out = act_fwd("leaky_relu_fwd", in[0], fwd_cache_, true, slope_, f_leaky);
    saved_for_backward_.clear(); saved_for_backward_.push_back(in[0]);
    return {out};
}
std::vector<Tensor::Ptr> LeakyReLU::backward(const std::vector<Tensor::Ptr>& go) {
    auto g = act_bwd("leaky_relu_bwd", saved_for_backward_[0], go[0], true, slope_, b_leaky);
    saved_for_backward_.clear(); return {g};
}

// ──── GELU (反向保存输入 x) ────
GELU::GELU() { name_ = "gelu"; }
std::vector<Tensor::Ptr> GELU::forward(const std::vector<Tensor::Ptr>& in) {
    auto out = act_fwd("gelu_fwd", in[0], fwd_cache_, false, 0.0f, f_gelu);
    saved_for_backward_.clear(); saved_for_backward_.push_back(in[0]);
    return {out};
}
std::vector<Tensor::Ptr> GELU::backward(const std::vector<Tensor::Ptr>& go) {
    auto g = act_bwd("gelu_bwd", saved_for_backward_[0], go[0], false, 0.0f, b_gelu);
    saved_for_backward_.clear(); return {g};
}

} // namespace nn
