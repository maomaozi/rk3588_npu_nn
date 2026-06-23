/**
 * ReLU 实现 —— GPU 零拷贝
 */
#include "nn/ops/relu.hpp"
#include "nn/device.hpp"

namespace nn {

ReLU::ReLU() {
    name_ = "relu";
}

std::vector<Tensor::Ptr> ReLU::forward(const std::vector<Tensor::Ptr>& inputs) {
    auto& in = inputs[0];
    int N = in->numel();
    // 复用输出张量缓存
    if (!fwd_cache_ || fwd_cache_->numel() != N || fwd_cache_->dtype() != in->dtype()) {
        fwd_cache_ = Tensor::create(in->shape(), in->dtype());
    }
    auto out = fwd_cache_;

    auto& dev = Device::instance();
    if (dev.gpu_ok() && in->dtype() == DType::Float16) {
        cl_kernel k = dev.get_kernel("relu_fwd");

        dev.acquire(*in);
        dev.acquire(*out);

        int idx = 0;
        detail::sArg(k, idx, in->gpu_buf());
        detail::sArg(k, idx, out->gpu_buf());
        detail::sVal(k, idx, N);

        // 显式 local size 256: 实测在 N=2^20 等尺寸下比驱动自选快 ~2.7×，其余尺寸持平
        // half8 向量化: 每线程 8 元素，launch ceil(N/8)
        size_t local = 256;
        size_t nvec = ((size_t)N + 7) / 8;
        size_t gs = ((nvec + local - 1) / local) * local;
        clEnqueueNDRangeKernel(dev.queue(), k, 1, nullptr, &gs, &local, 0, nullptr, nullptr);

        dev.release(*in);
        dev.release(*out);
    } else {
        // CPU fallback
        if (in->dtype() == DType::Float32) {
            auto* src = in->f32(); auto* dst = out->f32();
            for (int i = 0; i < N; i++) dst[i] = src[i] > 0.0f ? src[i] : 0.0f;
        } else {
            auto* src = in->f16(); auto* dst = out->f16();
            for (int i = 0; i < N; i++) {
                float v = (float)src[i];
                dst[i] = (float16)(v > 0.0f ? v : 0.0f);
            }
        }
    }

    saved_for_backward_.clear();
    saved_for_backward_.push_back(in);  // 保存输入用于反向 mask
    return {out};
}

std::vector<Tensor::Ptr> ReLU::backward(const std::vector<Tensor::Ptr>& grad_outputs) {
    auto& go = grad_outputs[0];
    auto in = saved_for_backward_[0];  // 前向保存的输入

    auto& dev = Device::instance();
    if (dev.gpu_ok() && in->dtype() == DType::Float16) {
        cl_kernel k = dev.get_kernel("relu_bwd");
        int N = go->numel();

        dev.acquire(*in);
        dev.acquire(*go);

        int idx = 0;
        detail::sArg(k, idx, in->gpu_buf());
        detail::sArg(k, idx, go->gpu_buf());
        detail::sVal(k, idx, N);

        // 显式 local size 256: 实测在 N=2^20 等尺寸下比驱动自选快 ~2.7×，其余尺寸持平
        // half8 向量化: 每线程 8 元素，launch ceil(N/8)
        size_t local = 256;
        size_t nvec = ((size_t)N + 7) / 8;
        size_t gs = ((nvec + local - 1) / local) * local;
        clEnqueueNDRangeKernel(dev.queue(), k, 1, nullptr, &gs, &local, 0, nullptr, nullptr);

        dev.release(*in);
        dev.release(*go);
    } else {
        // CPU fallback
        int N = go->numel();
        if (in->dtype() == DType::Float32) {
            auto* act = in->f32(); auto* grad = go->f32();
            for (int i = 0; i < N; i++) if (act[i] <= 0.0f) grad[i] = 0.0f;
        } else {
            auto* act = in->f16(); auto* grad = go->f16();
            for (int i = 0; i < N; i++) if ((float)act[i] <= 0.0f) grad[i] = (float16)0.0f;
        }
    }

    // go 已被原地修改为输入梯度，直接返回
    saved_for_backward_.clear();
    return {go};
}

} // namespace nn
