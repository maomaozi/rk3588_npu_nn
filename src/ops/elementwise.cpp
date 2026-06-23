/**
 * 逐元素算子实现 —— GPU 零拷贝
 */
#include "nn/ops/elementwise.hpp"
#include "nn/device.hpp"

namespace nn {

// ──── Add ────

Add::Add() { name_ = "add"; }

std::vector<Tensor::Ptr> Add::forward(const std::vector<Tensor::Ptr>& inputs) {
    auto& a = inputs[0], &b = inputs[1];
    int N = a->numel();
    if (!fwd_cache_ || fwd_cache_->numel() != N || fwd_cache_->dtype() != a->dtype()) {
        fwd_cache_ = Tensor::create(a->shape(), a->dtype());
    }
    auto out = fwd_cache_;

    auto& dev = Device::instance();

    if (dev.gpu_ok() && a->dtype() == DType::Float16) {
        cl_kernel k = dev.get_kernel("add_fwd");
        dev.acquire(*a); dev.acquire(*b); dev.acquire(*out);
        int idx = 0;
        detail::sArg(k, idx, a->gpu_buf());
        detail::sArg(k, idx, b->gpu_buf());
        detail::sArg(k, idx, out->gpu_buf());
        detail::sVal(k, idx, N);
        size_t gs = ((size_t)N + 7) / 8;  // half8: 每线程 8 元素
        clEnqueueNDRangeKernel(dev.queue(), k, 1, nullptr, &gs, nullptr, 0, nullptr, nullptr);
        dev.release(*a); dev.release(*b); dev.release(*out);
    } else if (a->dtype() == DType::Float32) {
        auto* pa = a->f32(); auto* pb = b->f32(); auto* po = out->f32();
        for (int i = 0; i < N; i++) po[i] = pa[i] + pb[i];
    } else {
        auto* pa = a->f16(); auto* pb = b->f16(); auto* po = out->f16();
        for (int i = 0; i < N; i++) po[i] = (float16)((float)pa[i] + (float)pb[i]);
    }

    // 保存两个输入用于反向
    saved_for_backward_.clear();
    saved_for_backward_.push_back(a);
    saved_for_backward_.push_back(b);
    return {out};
}

std::vector<Tensor::Ptr> Add::backward(const std::vector<Tensor::Ptr>& grad_outputs) {
    // 梯度直传：d(a+b)/da = 1, d(a+b)/db = 1
    auto& go = grad_outputs[0];
    saved_for_backward_.clear();
    return {go, go};
}

// ──── Mul ────

Mul::Mul() { name_ = "mul"; }

std::vector<Tensor::Ptr> Mul::forward(const std::vector<Tensor::Ptr>& inputs) {
    auto& a = inputs[0], &b = inputs[1];
    int N = a->numel();
    if (!fwd_cache_ || fwd_cache_->numel() != N || fwd_cache_->dtype() != a->dtype()) {
        fwd_cache_ = Tensor::create(a->shape(), a->dtype());
    }
    auto out = fwd_cache_;

    auto& dev = Device::instance();

    if (dev.gpu_ok() && inputs[0]->dtype() == DType::Float16) {
        cl_kernel k = dev.get_kernel("mul_fwd");
        dev.acquire(*a); dev.acquire(*b); dev.acquire(*out);
        int idx = 0;
        detail::sArg(k, idx, a->gpu_buf());
        detail::sArg(k, idx, b->gpu_buf());
        detail::sArg(k, idx, out->gpu_buf());
        detail::sVal(k, idx, N);
        size_t gs = ((size_t)N + 7) / 8;  // half8: 每线程 8 元素
        clEnqueueNDRangeKernel(dev.queue(), k, 1, nullptr, &gs, nullptr, 0, nullptr, nullptr);
        dev.release(*a); dev.release(*b); dev.release(*out);
    } else if (a->dtype() == DType::Float32) {
        auto* pa = a->f32(); auto* pb = b->f32(); auto* po = out->f32();
        for (int i = 0; i < N; i++) po[i] = pa[i] * pb[i];
    } else {
        auto* pa = a->f16(); auto* pb = b->f16(); auto* po = out->f16();
        for (int i = 0; i < N; i++) po[i] = (float16)((float)pa[i] * (float)pb[i]);
    }

    saved_for_backward_.clear();
    saved_for_backward_.push_back(a);
    saved_for_backward_.push_back(b);
    return {out};
}

std::vector<Tensor::Ptr> Mul::backward(const std::vector<Tensor::Ptr>& grad_outputs) {
    // d(a*b)/da = b, d(a*b)/db = a
    // 需要计算 go ⊙ b 和 go ⊙ a，简化版：创建新 tensor 并逐元素乘
    // 这里使用 GPU mul_fwd 核
    auto& go = grad_outputs[0];
    auto a = saved_for_backward_[0], b = saved_for_backward_[1];

    auto ga = Tensor::create(a->shape(), a->dtype());
    auto gb = Tensor::create(b->shape(), b->dtype());

    auto& dev = Device::instance();
    int N = a->numel();

    if (dev.gpu_ok() && go->dtype() == DType::Float16) {
        cl_kernel k = dev.get_kernel("mul_fwd");
        // ga = go * b
        dev.acquire(*go); dev.acquire(*b); dev.acquire(*ga);
        int idx = 0;
        detail::sArg(k, idx, go->gpu_buf());
        detail::sArg(k, idx, b->gpu_buf());
        detail::sArg(k, idx, ga->gpu_buf());
        detail::sVal(k, idx, N);
        size_t gs = ((size_t)N + 7) / 8;  // half8: 每线程 8 元素
        clEnqueueNDRangeKernel(dev.queue(), k, 1, nullptr, &gs, nullptr, 0, nullptr, nullptr);
        dev.release(*go); dev.release(*b); dev.release(*ga);

        // gb = go * a
        dev.acquire(*go); dev.acquire(*a); dev.acquire(*gb);
        idx = 0;
        detail::sArg(k, idx, go->gpu_buf());
        detail::sArg(k, idx, a->gpu_buf());
        detail::sArg(k, idx, gb->gpu_buf());
        detail::sVal(k, idx, N);
        clEnqueueNDRangeKernel(dev.queue(), k, 1, nullptr, &gs, nullptr, 0, nullptr, nullptr);
        dev.release(*go); dev.release(*a); dev.release(*gb);
    } else if (go->dtype() == DType::Float32) {
        auto* pgo = go->f32(); auto* pa = a->f32(); auto* pb = b->f32();
        auto* pga = ga->f32(); auto* pgb = gb->f32();
        for (int i = 0; i < N; i++) {
            pga[i] = pgo[i] * pb[i];
            pgb[i] = pgo[i] * pa[i];
        }
    } else {
        auto* pgo = go->f16(); auto* pa = a->f16(); auto* pb = b->f16();
        auto* pga = ga->f16(); auto* pgb = gb->f16();
        for (int i = 0; i < N; i++) {
            pga[i] = (float16)((float)pgo[i] * (float)pb[i]);
            pgb[i] = (float16)((float)pgo[i] * (float)pa[i]);
        }
    }

    saved_for_backward_.clear();
    return {ga, gb};
}

} // namespace nn
