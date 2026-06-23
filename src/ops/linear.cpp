/**
 * Linear 实现 —— NPU GEMM + GPU 周边算子，全零拷贝
 * 端口自 cnn_train.cpp:447-487
 */
#include "nn/ops/linear.hpp"
#include "nn/device.hpp"

#include <random>
#include <cmath>
#include <cstring>

namespace nn {

Linear::Linear(int in_features, int out_features, bool bias, bool relu)
    : in_features_(in_features), out_features_(out_features),
      bias_enabled_(bias), use_relu_(relu) {
    name_ = "linear";

    int Kp = up(in_features_, 32);
    int Np = up(out_features_, 16);

    // 权重 W[outf][Kp]  (float16)
    auto W = Tensor::create({out_features_, Kp}, DType::Float16);
    // 转置 WT[inf][Np]  (float16)
    WT_ = Tensor::create({in_features_, Np}, DType::Float16);

    // He 初始化
    float st = std::sqrt(2.0f / in_features_);
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0, st);

    auto* wp = W->f16();
    auto* wtp = WT_->f16();
    for (int o = 0; o < out_features_; o++)
        for (int i = 0; i < in_features_; i++) {
            float16 v = (float16)dist(rng);
            wp[o * Kp + i] = v;
            wtp[i * Np + o] = v;
        }

    add_param(W);  // params_[0] = W

    if (bias_enabled_) {
        auto bias = Tensor::create({out_features_}, DType::Float16);
        add_param(bias);  // params_[1] = bias
    }

    npu_ = std::make_unique<NpuCtx>();
}

std::vector<Tensor::Ptr> Linear::forward(const std::vector<Tensor::Ptr>& inputs) {
    auto& in = inputs[0];
    int B = in->dim(0);
    int Kp = up(in_features_, 32);
    int Np = up(out_features_, 16);

    if (!fwd_cache_ || fwd_cache_->dim(0) != B || fwd_cache_->dim(1) != out_features_) {
        fwd_cache_ = Tensor::create({B, out_features_}, DType::Float16);
    }
    auto out = fwd_cache_;

    auto& dev = Device::instance();
    auto W = params_[0];

    // Lazy-init NPU GEMM
    uint64_t key = NpuGemmZc::make_key(B, in_features_, out_features_);
    if (key != npu_->fwd_key || !npu_->fwd || !npu_->fwd->ok) {
        npu_->fwd = dev.create_gemm(B, in_features_, out_features_, true);
        npu_->fwd_key = key;
    }

    if (npu_->fwd && npu_->fwd->ok) {
        // GPU: packA_nat(in) → A buffer
        {
            cl_kernel k = dev.get_kernel("packA_nat");
            dev.acquire(*in); dev.acquire(npu_->fwd->dA);
            int idx = 0;
            detail::sArg(k, idx, in->gpu_buf());
            detail::sArg(k, idx, npu_->fwd->dA.gpu());
            int in_stride = (int)in->strides()[0];
            int ar[] = {B, Kp, in_features_, in_stride};
            detail::sInt(k, idx, ar, 4);
            size_t gs[2] = {(size_t)Kp, (size_t)B};
            clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, nullptr);
            dev.release(*in); dev.release(npu_->fwd->dA);
        }
        // GPU: packB_nat(WT) → B buffer
        {
            cl_kernel k = dev.get_kernel("packB_nat");
            dev.acquire(*WT_); dev.acquire(npu_->fwd->dB);
            int idx = 0;
            detail::sArg(k, idx, WT_->gpu_buf());
            detail::sArg(k, idx, npu_->fwd->dB.gpu());
            int ar[] = {in_features_, out_features_, Kp, Np, Np};
            detail::sInt(k, idx, ar, 5);
            size_t gs[2] = {(size_t)Kp, (size_t)Np};
            clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, nullptr);
            dev.release(*WT_); dev.release(npu_->fwd->dB);
        }
        // NPU GEMM
        npu_->fwd->run();

        // GPU: bias_act_nat(C, bias, out)
        {
            cl_kernel k = dev.get_kernel("bias_act_nat");
            dev.acquire(npu_->fwd->dC);
            if (bias_enabled_) dev.acquire(*params_[1]);
            dev.acquire(*out);

            int idx = 0;
            detail::sArg(k, idx, npu_->fwd->dC.gpu());
            detail::sArg(k, idx, bias_enabled_ ? params_[1]->gpu_buf() : nullptr);
            detail::sArg(k, idx, out->gpu_buf());
            int ar[] = {B, out_features_, use_relu_ ? 1 : 0};
            detail::sInt(k, idx, ar, 3);
            size_t gs[2] = {(size_t)out_features_, (size_t)B};
            clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, nullptr);

            dev.release(npu_->fwd->dC);
            if (bias_enabled_) dev.release(*params_[1]);
            dev.release(*out);
        }
    }

    saved_for_backward_.clear();
    saved_for_backward_.push_back(in);  // 保存输入供反向 dW 用
    return {out};
}

std::vector<Tensor::Ptr> Linear::backward(const std::vector<Tensor::Ptr>& grad_outputs) {
    auto& go = grad_outputs[0];
    auto in = saved_for_backward_[0];

    int B = go->dim(0);
    int Kp = up(in_features_, 32);
    int Np = up(out_features_, 16);

    auto& dev = Device::instance();
    auto W = params_[0];

    // ─── dW = goᵀ[B×outf] · in[B×inf] ───
    uint64_t dw_key = NpuGemmZc::make_key(out_features_, B, in_features_);
    if (dw_key != npu_->dw_key || !npu_->dw || !npu_->dw->ok) {
        npu_->dw = dev.create_gemm(out_features_, B, in_features_, true);
        npu_->dw_key = dw_key;
    }

    if (npu_->dw && npu_->dw->ok) {
        // GPU: transposeA_nat(go) → dWg.dA (A = goᵀ)
        {
            cl_kernel k = dev.get_kernel("transposeA_nat");
            dev.acquire(*go); dev.acquire(npu_->dw->dA);
            int idx = 0;
            detail::sArg(k, idx, go->gpu_buf());
            detail::sArg(k, idx, npu_->dw->dA.gpu());
            int ar[] = {out_features_, B, up(B, 32)};
            detail::sInt(k, idx, ar, 3);
            size_t gs[2] = {(size_t)up(B, 32), (size_t)out_features_};
            clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, nullptr);
            dev.release(*go); dev.release(npu_->dw->dA);
        }
        // GPU: packB_nat(in) → dWg.dB (B = in)
        {
            cl_kernel k = dev.get_kernel("packB_nat");
            dev.acquire(*in); dev.acquire(npu_->dw->dB);
            int idx = 0;
            detail::sArg(k, idx, in->gpu_buf());
            detail::sArg(k, idx, npu_->dw->dB.gpu());
            int in_stride = (int)in->strides()[0];
            int ar[] = {B, in_features_, up(B, 32), up(in_features_, 16), in_stride};
            detail::sInt(k, idx, ar, 5);
            size_t gs[2] = {(size_t)up(B, 32), (size_t)up(in_features_, 16)};
            clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, nullptr);
            dev.release(*in); dev.release(npu_->dw->dB);
        }
        // NPU GEMM
        npu_->dw->run();

        // GPU: dw_pack_nat(C → dW)
        {
            cl_kernel k = dev.get_kernel("dw_pack_nat");
            dev.acquire(npu_->dw->dC);
            dev.acquire(*grad_params_[0]);
            int idx = 0;
            detail::sArg(k, idx, npu_->dw->dC.gpu());
            detail::sArg(k, idx, grad_params_[0]->gpu_buf());
            int ar[] = {out_features_, in_features_};
            detail::sInt(k, idx, ar, 2);
            size_t gs[2] = {(size_t)in_features_, (size_t)out_features_};
            clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, nullptr);
            dev.release(npu_->dw->dC);
            dev.release(*grad_params_[0]);
        }
    }

    // ─── db = sum_b go[b][o] ───
    if (bias_enabled_) {
        cl_kernel k = dev.get_kernel("reduce_db");
        dev.acquire(*go); dev.acquire(*grad_params_[1]);
        int idx = 0;
        detail::sArg(k, idx, go->gpu_buf());
        detail::sArg(k, idx, grad_params_[1]->gpu_buf());
        int ar[] = {B, out_features_};
        detail::sInt(k, idx, ar, 2);
        size_t gs = out_features_;
        clEnqueueNDRangeKernel(dev.queue(), k, 1, nullptr, &gs, nullptr, 0, nullptr, nullptr);
        dev.release(*go); dev.release(*grad_params_[1]);
    }

    // ─── dX = go[B×outf] · W[outf×inf] ───
    uint64_t dx_key = NpuGemmZc::make_key(B, out_features_, in_features_);
    if (dx_key != npu_->dx_key || !npu_->dx || !npu_->dx->ok) {
        npu_->dx = dev.create_gemm(B, out_features_, in_features_, true);
        npu_->dx_key = dx_key;
    }

    if (!bwd_cache_ || bwd_cache_->dim(0) != B || bwd_cache_->dim(1) != in_features_) {
        bwd_cache_ = Tensor::create({B, in_features_}, DType::Float16);
    }
    auto gi = bwd_cache_;

    if (npu_->dx && npu_->dx->ok) {
        // GPU: packA_nat(go) → dX.dA
        {
            cl_kernel k = dev.get_kernel("packA_nat");
            dev.acquire(*go); dev.acquire(npu_->dx->dA);
            int idx = 0;
            detail::sArg(k, idx, go->gpu_buf());
            detail::sArg(k, idx, npu_->dx->dA.gpu());
            int ar[] = {B, up(out_features_, 32), out_features_, out_features_};
            detail::sInt(k, idx, ar, 4);
            size_t gs[2] = {(size_t)up(out_features_, 32), (size_t)B};
            clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, nullptr);
            dev.release(*go); dev.release(npu_->dx->dA);
        }
        // GPU: packB_nat(W) → dX.dB
        {
            cl_kernel k = dev.get_kernel("packB_nat");
            dev.acquire(*W); dev.acquire(npu_->dx->dB);
            int idx = 0;
            detail::sArg(k, idx, W->gpu_buf());
            detail::sArg(k, idx, npu_->dx->dB.gpu());
            int ar[] = {out_features_, in_features_, up(out_features_, 32), up(in_features_, 16), Kp};
            detail::sInt(k, idx, ar, 5);
            size_t gs[2] = {(size_t)up(out_features_, 32), (size_t)up(in_features_, 16)};
            clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, nullptr);
            dev.release(*W); dev.release(npu_->dx->dB);
        }
        // NPU GEMM
        npu_->dx->run();

        // GPU: unpack_nat(C → gi)
        {
            cl_kernel k = dev.get_kernel("unpack_nat");
            dev.acquire(npu_->dx->dC); dev.acquire(*gi);
            int idx = 0;
            detail::sArg(k, idx, npu_->dx->dC.gpu());
            detail::sArg(k, idx, gi->gpu_buf());
            int ar[] = {B, in_features_};
            detail::sInt(k, idx, ar, 2);
            size_t gs[2] = {(size_t)in_features_, (size_t)B};
            clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, nullptr);
            dev.release(npu_->dx->dC); dev.release(*gi);
        }
    }

    saved_for_backward_.clear();
    return {gi};
}

void Linear::optimizer_step(float lr, float momentum, float weight_decay) {
    auto& dev = Device::instance();
    if (!dev.gpu_ok()) return;

    auto& W  = params_[0];
    auto& dW = grad_params_[0];
    auto& vW = state_[0];

    int rows = out_features_, cols = in_features_;
    int Wstride = up(in_features_, 32);
    int WTstride = up(out_features_, 16);

    // sgd_w
    {
        cl_kernel k = dev.get_kernel("sgd_w");
        dev.acquire(*W); dev.acquire(*dW); dev.acquire(*vW);
        int idx = 0;
        detail::sArg(k, idx, W->gpu_buf());
        detail::sArg(k, idx, dW->gpu_buf());
        detail::sArg(k, idx, vW->gpu_buf());
        int ar[] = {rows, cols, Wstride};
        detail::sInt(k, idx, ar, 3);
        detail::sVal(k, idx, lr);
        detail::sVal(k, idx, momentum);
        detail::sVal(k, idx, weight_decay);
        size_t gs = rows * cols;
        clEnqueueNDRangeKernel(dev.queue(), k, 1, nullptr, &gs, nullptr, 0, nullptr, nullptr);
        dev.release(*W); dev.release(*dW); dev.release(*vW);
    }

    // sgd_bias
    if (bias_enabled_ && params_.size() >= 2) {
        auto& b  = params_[1];
        auto& db = grad_params_[1];
        auto& vb = state_[1];
        int n = out_features_;

        cl_kernel k = dev.get_kernel("sgd_bias");
        dev.acquire(*b); dev.acquire(*db); dev.acquire(*vb);
        int idx = 0;
        detail::sArg(k, idx, b->gpu_buf());
        detail::sArg(k, idx, db->gpu_buf());
        detail::sArg(k, idx, vb->gpu_buf());
        detail::sVal(k, idx, n);
        detail::sVal(k, idx, lr);
        detail::sVal(k, idx, momentum);
        size_t gs = n;
        clEnqueueNDRangeKernel(dev.queue(), k, 1, nullptr, &gs, nullptr, 0, nullptr, nullptr);
        dev.release(*b); dev.release(*db); dev.release(*vb);
    }

    // wt_build: 从 W 重建 WT
    {
        cl_kernel k = dev.get_kernel("wt_build");
        dev.acquire(*W); dev.acquire(*WT_);
        int idx = 0;
        detail::sArg(k, idx, W->gpu_buf());
        detail::sArg(k, idx, WT_->gpu_buf());
        int ar[] = {rows, cols, Wstride, WTstride};
        detail::sInt(k, idx, ar, 4);
        size_t gs[2] = {(size_t)cols, (size_t)rows};
        clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, nullptr);
        dev.release(*W); dev.release(*WT_);
    }
}

} // namespace nn
