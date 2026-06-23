/**
 * Dropout 实现 —— GPU 掩码乘法
 */
#include "nn/ops/dropout.hpp"
#include "nn/device.hpp"

#include <random>
#include <cstring>

namespace nn {

Dropout::Dropout(float p) : p_(p) {
    name_ = "dropout";
}

std::vector<Tensor::Ptr> Dropout::forward(const std::vector<Tensor::Ptr>& inputs) {
    auto& in = inputs[0];
    int N = in->numel();

    if (!fwd_cache_ || fwd_cache_->numel() != N || fwd_cache_->dtype() != in->dtype()) {
        fwd_cache_ = Tensor::create(in->shape(), in->dtype());
    }
    auto out = fwd_cache_;

    if (!training_) {
        // 推理模式：直通
        size_t sz = std::min(in->bytes(), out->bytes());
        memcpy(out->f16(), in->f16(), sz);
        saved_for_backward_.clear();
        return {out};
    }

    // 训练模式：生成随机 mask（CPU 生成，写入 DMA-BUF）
    mask_ = Tensor::create({N}, DType::Float32);
    auto* mask_data = mask_->f32();

    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    for (int i = 0; i < N; i++)
        mask_data[i] = dist(rng);

    auto& dev = Device::instance();
    float keep_prob = 1.0f - p_;

    if (dev.gpu_ok() && inputs[0]->dtype() == DType::Float16) {
        cl_kernel k = dev.get_kernel("dropout_fwd");
        dev.acquire(*in); dev.acquire(*out); dev.acquire(*mask_);
        int idx = 0;
        detail::sArg(k, idx, in->gpu_buf());
        detail::sArg(k, idx, out->gpu_buf());
        detail::sArg(k, idx, mask_->gpu_buf());
        detail::sVal(k, idx, N);
        detail::sVal(k, idx, p_);  // scale = p (mask > p → keep)
        // 显式 local size 256: 避免驱动在某些尺寸自选次优 local size (参见 relu/激活调优)
        size_t local = 256;
        size_t nvec = ((size_t)N + 7) / 8;  // half8: 每线程 8 元素
        size_t gs = ((nvec + local - 1) / local) * local;
        clEnqueueNDRangeKernel(dev.queue(), k, 1, nullptr, &gs, &local, 0, nullptr, nullptr);
        dev.release(*in); dev.release(*out); dev.release(*mask_);
    } else {
        // CPU fallback
        auto* src = in->f16(); auto* dst = out->f16();
        float scale = 1.0f / keep_prob;
        for (int i = 0; i < N; i++)
            dst[i] = (float16)(mask_data[i] > p_ ? (float)src[i] * scale : 0.0f);
    }

    saved_for_backward_.clear();
    saved_for_backward_.push_back(mask_);
    return {out};
}

std::vector<Tensor::Ptr> Dropout::backward(const std::vector<Tensor::Ptr>& grad_outputs) {
    if (!training_) {
        saved_for_backward_.clear();
        return grad_outputs;
    }

    auto& go = grad_outputs[0];
    auto mask = saved_for_backward_[0];
    int N = go->numel();

    auto& dev = Device::instance();
    if (dev.gpu_ok() && go->dtype() == DType::Float16) {
        cl_kernel k = dev.get_kernel("dropout_bwd");
        dev.acquire(*go); dev.acquire(*mask);
        int idx = 0;
        detail::sArg(k, idx, go->gpu_buf());
        detail::sArg(k, idx, go->gpu_buf());  // 原地修改
        detail::sArg(k, idx, mask->gpu_buf());
        detail::sVal(k, idx, N);
        detail::sVal(k, idx, p_);
        // 显式 local size 256: 避免驱动在某些尺寸自选次优 local size (参见 relu/激活调优)
        size_t local = 256;
        size_t nvec = ((size_t)N + 7) / 8;  // half8: 每线程 8 元素
        size_t gs = ((nvec + local - 1) / local) * local;
        clEnqueueNDRangeKernel(dev.queue(), k, 1, nullptr, &gs, &local, 0, nullptr, nullptr);
        dev.release(*go); dev.release(*mask);
    }

    saved_for_backward_.clear();
    return {go};
}

} // namespace nn
