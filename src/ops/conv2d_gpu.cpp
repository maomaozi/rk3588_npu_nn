/**
 * Conv2dGpu 实现 —— GPU CLBlast GEMM 2D 卷积
 */
#include "nn/ops/conv2d_gpu.hpp"
#include "nn/device.hpp"

#include <random>
#include <cmath>
#include <cstring>

namespace nn {

Conv2dGpu::Conv2dGpu(int in_c, int out_c, int k, int s, int p)
    : in_channels_(in_c), out_channels_(out_c),
      kh_(k), kw_(k), stride_(s), pad_(p),
      Kdim_(in_c * k * k) {
    name_ = "conv2d_gpu";

    // 权重 W[out_c][Kdim] FP16，无需 padding
    auto W = Tensor::create({out_channels_, Kdim_}, DType::Float16);

    // He 初始化
    float st = std::sqrt(2.0f / (in_channels_ * kh_ * kw_));
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0, st);
    auto* wp = W->f16();
    for (int oc = 0; oc < out_channels_; oc++)
        for (int kk = 0; kk < Kdim_; kk++)
            wp[oc * Kdim_ + kk] = (float16)dist(rng);

    add_param(W);  // params_[0] = W
    gemm_ = std::make_unique<ClBlastGemm>();
}

std::vector<Tensor::Ptr> Conv2dGpu::forward(const std::vector<Tensor::Ptr>& inputs) {
    auto& in = inputs[0];
    int B = in->dim(0), Ci = in->dim(1), H_ = in->dim(2), W_ = in->dim(3);
    int OH_ = OH(H_), OW_ = OW(W_);
    int Nt = B * OH_ * OW_;
    int Co = out_channels_, Kd = Kdim_;

    if (!fwd_cache_ || fwd_cache_->dim(0) != B || fwd_cache_->dim(1) != Co
        || fwd_cache_->dim(2) != OH_ || fwd_cache_->dim(3) != OW_) {
        fwd_cache_ = Tensor::create({B, Co, OH_, OW_}, DType::Float16);
    }
    auto out = fwd_cache_;

    // 分配/复用中间缓冲
    if (!col_buf_ || col_buf_->dim(0) != Nt || col_buf_->dim(1) != Kd) {
        col_buf_ = Tensor::create({Nt, Kd}, DType::Float16);
    }
    if (!C_buf_ || C_buf_->dim(0) != Nt || C_buf_->dim(1) != Co) {
        C_buf_ = Tensor::create({Nt, Co}, DType::Float16);
    }

    auto& dev = Device::instance();
    auto W = params_[0];

    if (!gemm_->ok) gemm_->init();

    if (gemm_->ok && dev.gpu_ok()) {
        // Step 1: im2col_std
        {
            cl_kernel k = dev.get_kernel("im2col_std");
            dev.acquire(*in); dev.acquire(*col_buf_);
            int idx = 0;
            detail::sArg(k, idx, in->gpu_buf());
            detail::sArg(k, idx, col_buf_->gpu_buf());
            int ar[] = {B, Ci, H_, W_, kh_, kw_, stride_, pad_, OH_, OW_, Kd};
            detail::sInt(k, idx, ar, 11);
            size_t gs[2] = {(size_t)Kd, (size_t)Nt};
            clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, nullptr);
            dev.release(*in); dev.release(*col_buf_);
        }

        // Step 2: CLBlast GEMM C = col × Wᵀ
        dev.acquire(*col_buf_); dev.acquire(*W); dev.acquire(*C_buf_);
        gemm_->run(false, true, Nt, Co, Kd,
                   col_buf_->gpu_buf(), Kd,
                   W->gpu_buf(), Kd,
                   C_buf_->gpu_buf(), Co);
        dev.release(*col_buf_); dev.release(*W); dev.release(*C_buf_);

        // Step 3: C → out（reshape view，直接 memcpy 因为连续）
        // C[Nt][Co] is contiguous, out[B][Co][OH][OW] is also contiguous
        // out->reshape({Nt, Co}) then memcpy
        {
            dev.acquire(*C_buf_); dev.acquire(*out);
            // 简单拷贝：C 和 out 都是 Nt*Co 个 half
            auto out_flat = out->view({Nt, Co});
            cl_kernel k = dev.get_kernel("bias_act_std"); // bias=null -> pure copy
            int idx = 0;
            detail::sArg(k, idx, C_buf_->gpu_buf());
            detail::sArg(k, idx, nullptr); // no bias
            detail::sArg(k, idx, out_flat.gpu_buf());
            int ar[] = {Nt, Co, 0}; // act=0
            detail::sInt(k, idx, ar, 3);
            size_t gs[2] = {(size_t)Co, (size_t)Nt};
            clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, nullptr);
            dev.release(*C_buf_); dev.release(*out);
        }
    }

    saved_for_backward_.clear();
    saved_for_backward_.push_back(in);   // 供反向 im2col 用
    saved_for_backward_.push_back(col_buf_); // 保存 col 供 dW 用
    return {out};
}

std::vector<Tensor::Ptr> Conv2dGpu::backward(const std::vector<Tensor::Ptr>& grad_outputs) {
    auto& go = grad_outputs[0];
    auto in = saved_for_backward_[0];
    auto col = saved_for_backward_[1];

    int B = in->dim(0), Ci = in->dim(1), H_ = in->dim(2), W_ = in->dim(3);
    int OH_ = OH(H_), OW_ = OW(W_);
    int Nt = B * OH_ * OW_;
    int Co = out_channels_, Kd = Kdim_;

    auto& dev = Device::instance();
    auto W = params_[0];

    // go 扁平化视图: [B][Co][OH][OW] → [Nt][Co]
    auto go_flat = go->view({Nt, Co});

    // ─── dW: C[Co][Kd] += go_flatᵀ[Co][Nt] × col[Nt][Kd] ───
    if (!dwC_buf_ || dwC_buf_->dim(0) != Co || dwC_buf_->dim(1) != Kd) {
        dwC_buf_ = Tensor::create({Co, Kd}, DType::Float16);
    }
    {
        dev.acquire(*go); dev.acquire(*col);
        dev.acquire(*dwC_buf_);
        gemm_->run(true, false, Co, Kd, Nt,
                   go_flat.gpu_buf(), Co,
                   col->gpu_buf(), Kd,
                   dwC_buf_->gpu_buf(), Kd);

        // 累加 FP16 → FP32 dW
        dev.acquire(*grad_params_[0]);
        cl_kernel k = dev.get_kernel("acc_fp16_to_fp32");
        int idx = 0;
        detail::sArg(k, idx, dwC_buf_->gpu_buf());
        detail::sArg(k, idx, grad_params_[0]->gpu_buf());
        int ar[] = {Co, Kd, Kd};
        detail::sInt(k, idx, ar, 3);
        size_t gs[2] = {(size_t)Kd, (size_t)Co};
        clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, nullptr);
        dev.release(*grad_params_[0]);
        dev.release(*go); dev.release(*col); dev.release(*dwC_buf_);
    }

    // ─── dX: col_grad[Nt][Kd] = go_flat[Nt][Co] × W[Co][Kd] → col2im ───
    if (!bwd_cache_ || bwd_cache_->dim(0) != B || bwd_cache_->dim(1) != Ci
        || bwd_cache_->dim(2) != H_ || bwd_cache_->dim(3) != W_) {
        bwd_cache_ = Tensor::create({B, Ci, H_, W_}, DType::Float16);
    }
    auto gi = bwd_cache_;

    if (!dxC_buf_ || dxC_buf_->dim(0) != Nt || dxC_buf_->dim(1) != Kd) {
        dxC_buf_ = Tensor::create({Nt, Kd}, DType::Float16);
    }
    {
        dev.acquire(*go); dev.acquire(*W);
        dev.acquire(*dxC_buf_);
        gemm_->run(false, false, Nt, Kd, Co,
                   go_flat.gpu_buf(), Co,
                   W->gpu_buf(), Kd,
                   dxC_buf_->gpu_buf(), Kd);
        dev.release(*go); dev.release(*W); dev.release(*dxC_buf_);

        // col2im_std
        dev.acquire(*dxC_buf_); dev.acquire(*gi);
        cl_kernel k = dev.get_kernel("col2im_std");
        int idx = 0;
        detail::sArg(k, idx, dxC_buf_->gpu_buf());
        detail::sArg(k, idx, gi->gpu_buf());
        int ar[] = {B, Ci, H_, W_, kh_, kw_, stride_, pad_, OH_, OW_, Kd};
        detail::sInt(k, idx, ar, 11);
        size_t gs[3] = {(size_t)W_, (size_t)H_, (size_t)(B * Ci)};
        clEnqueueNDRangeKernel(dev.queue(), k, 3, nullptr, gs, nullptr, 0, nullptr, nullptr);
        dev.release(*dxC_buf_); dev.release(*gi);
    }

    saved_for_backward_.clear();
    return {gi};
}

void Conv2dGpu::optimizer_step(float lr, float momentum, float weight_decay) {
    auto& dev = Device::instance();
    if (!dev.gpu_ok()) return;
    ensure_master();

    auto& W  = params_[0];
    auto& dW = grad_params_[0];
    auto& vW = state_[0];

    int rows = out_channels_, cols = Kdim_;

    // sgd_w (无 wt_build，GPU 路径不需要转置)
    {
        cl_kernel k = dev.get_kernel("sgd_w");
        dev.acquire(*W); dev.acquire(*dW); dev.acquire(*vW); dev.acquire(*master_[0]);
        int idx = 0;
        detail::sArg(k, idx, W->gpu_buf());
        detail::sArg(k, idx, dW->gpu_buf());
        detail::sArg(k, idx, vW->gpu_buf());
        detail::sArg(k, idx, master_[0]->gpu_buf());
        int ar[] = {rows, cols, cols};  // stride = cols (无 padding)
        detail::sInt(k, idx, ar, 3);
        detail::sVal(k, idx, lr);
        detail::sVal(k, idx, momentum);
        detail::sVal(k, idx, weight_decay);
        size_t gs = rows * cols;
        clEnqueueNDRangeKernel(dev.queue(), k, 1, nullptr, &gs, nullptr, 0, nullptr, nullptr);
        dev.release(*W); dev.release(*dW); dev.release(*vW); dev.release(*master_[0]);
    }
}

void Conv2dGpu::adam_step(float lr, float beta1, float beta2, float eps,
                          float weight_decay, float bc1, float bc2) {
    auto& dev = Device::instance();
    if (!dev.gpu_ok()) return;
    ensure_adam_state();
    ensure_master();

    auto& W  = params_[0];
    auto& dW = grad_params_[0];
    auto& mW = state_[0];
    auto& vW = state2_[0];
    int rows = out_channels_, cols = Kdim_;

    {
        cl_kernel k = dev.get_kernel("adam_w");
        dev.acquire(*W); dev.acquire(*dW); dev.acquire(*mW); dev.acquire(*vW); dev.acquire(*master_[0]);
        int idx = 0;
        detail::sArg(k, idx, W->gpu_buf());
        detail::sArg(k, idx, dW->gpu_buf());
        detail::sArg(k, idx, mW->gpu_buf());
        detail::sArg(k, idx, vW->gpu_buf());
        detail::sArg(k, idx, master_[0]->gpu_buf());
        int ar[] = {rows, cols, cols};   // stride = cols (无 padding)
        detail::sInt(k, idx, ar, 3);
        detail::sVal(k, idx, lr);   detail::sVal(k, idx, beta1); detail::sVal(k, idx, beta2);
        detail::sVal(k, idx, eps);  detail::sVal(k, idx, weight_decay);
        detail::sVal(k, idx, bc1);  detail::sVal(k, idx, bc2);
        size_t gs = (size_t)rows * cols;
        clEnqueueNDRangeKernel(dev.queue(), k, 1, nullptr, &gs, nullptr, 0, nullptr, nullptr);
        dev.release(*W); dev.release(*dW); dev.release(*mW); dev.release(*vW); dev.release(*master_[0]);
    }
}

} // namespace nn
