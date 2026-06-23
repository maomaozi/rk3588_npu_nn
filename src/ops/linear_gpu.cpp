/**
 * LinearGpu 实现 —— GPU CLBlast GEMM 全连接层
 */
#include "nn/ops/linear_gpu.hpp"
#include "nn/device.hpp"

#include <random>
#include <cmath>
#include <cstring>

namespace nn {

LinearGpu::LinearGpu(int in_features, int out_features, bool bias, bool relu)
    : in_features_(in_features), out_features_(out_features),
      bias_enabled_(bias), use_relu_(relu) {
    name_ = "linear_gpu";

    // 权重 W[outf][inf] FP16，无需 padding
    auto W = Tensor::create({out_features_, in_features_}, DType::Float16);

    // He 初始化
    float st = std::sqrt(2.0f / in_features_);
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0, st);
    auto* wp = W->f16();
    for (int o = 0; o < out_features_; o++)
        for (int i = 0; i < in_features_; i++)
            wp[o * in_features_ + i] = (float16)dist(rng);

    add_param(W);  // params_[0] = W

    if (bias_enabled_) {
        auto bias = Tensor::create({out_features_}, DType::Float16);
        add_param(bias);  // params_[1] = bias
    }

    gemm_ = std::make_unique<ClBlastGemm>();
}

std::vector<Tensor::Ptr> LinearGpu::forward(const std::vector<Tensor::Ptr>& inputs) {
    auto& in = inputs[0];
    int B = in->dim(0);
    int inf = in_features_, outf = out_features_;

    if (!fwd_cache_ || fwd_cache_->dim(0) != B || fwd_cache_->dim(1) != outf) {
        fwd_cache_ = Tensor::create({B, outf}, DType::Float16);
    }
    auto out = fwd_cache_;

    // GEMM 输出缓冲区 C[B][outf] FP16
    if (!fwd_C_buf_ || fwd_C_buf_->dim(0) != B || fwd_C_buf_->dim(1) != outf) {
        fwd_C_buf_ = Tensor::create({B, outf}, DType::Float16);
    }
    auto C_buf = fwd_C_buf_;

    auto& dev = Device::instance();
    auto W = params_[0];

    // 懒初始化 CLBlastGemm
    if (!gemm_->ok) gemm_->init();

    if (gemm_->ok && dev.gpu_ok()) {
        // Acquire 所有缓冲区
        dev.acquire(*in); dev.acquire(*W); dev.acquire(*C_buf);
        dev.acquire(*out);
        if (bias_enabled_) dev.acquire(*params_[1]);

        // CLBlast GEMM: C = in[B][inf] × W[outf][inf]ᵀ
        gemm_->run(false, true, B, outf, inf,
                   in->gpu_buf(), inf,
                   W->gpu_buf(), inf,
                   C_buf->gpu_buf(), outf);

        // bias + relu
        {
            cl_kernel k = dev.get_kernel("bias_act_std");
            int idx = 0;
            detail::sArg(k, idx, C_buf->gpu_buf());
            detail::sArg(k, idx, bias_enabled_ ? params_[1]->gpu_buf() : nullptr);
            detail::sArg(k, idx, out->gpu_buf());
            int ar[] = {B, outf, use_relu_ ? 1 : 0};
            detail::sInt(k, idx, ar, 3);
            size_t gs[2] = {(size_t)outf, (size_t)B};
            clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, nullptr);
        }

        dev.release(*in); dev.release(*W); dev.release(*C_buf);
        dev.release(*out);
        if (bias_enabled_) dev.release(*params_[1]);
    }

    saved_for_backward_.clear();
    saved_for_backward_.push_back(in);
    return {out};
}

std::vector<Tensor::Ptr> LinearGpu::backward(const std::vector<Tensor::Ptr>& grad_outputs) {
    auto& go = grad_outputs[0];
    auto in = saved_for_backward_[0];

    int B = go->dim(0);
    int inf = in_features_, outf = out_features_;

    auto& dev = Device::instance();
    auto W = params_[0];

    if (!bwd_cache_ || bwd_cache_->dim(0) != B || bwd_cache_->dim(1) != inf) {
        bwd_cache_ = Tensor::create({B, inf}, DType::Float16);
    }
    auto gi = bwd_cache_;

    if (!gemm_->ok) gemm_->init();

    if (gemm_->ok && dev.gpu_ok()) {
        // ─── dW: C[outf][inf] += goᵀ[outf][B] × in[B][inf] ───
        if (!dw_C_buf_ || dw_C_buf_->dim(0) != outf || dw_C_buf_->dim(1) != inf) {
            dw_C_buf_ = Tensor::create({outf, inf}, DType::Float16);
        }
        {
            dev.acquire(*go); dev.acquire(*in);
            dev.acquire(*dw_C_buf_);
            gemm_->run(true, false, outf, inf, B,
                       go->gpu_buf(), outf,
                       in->gpu_buf(), inf,
                       dw_C_buf_->gpu_buf(), inf);

            // 累加 FP16 → FP32 dW
            dev.acquire(*grad_params_[0]);
            cl_kernel k = dev.get_kernel("acc_fp16_to_fp32");
            int idx = 0;
            detail::sArg(k, idx, dw_C_buf_->gpu_buf());
            detail::sArg(k, idx, grad_params_[0]->gpu_buf());
            int ar[] = {outf, inf, inf};
            detail::sInt(k, idx, ar, 3);
            size_t gs[2] = {(size_t)inf, (size_t)outf};
            clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, nullptr);
            dev.release(*grad_params_[0]);

            dev.release(*go); dev.release(*in); dev.release(*dw_C_buf_);
        }

        // ─── db = sum_b go[b][o] ───
        if (bias_enabled_) {
            cl_kernel k = dev.get_kernel("reduce_db");
            dev.acquire(*go); dev.acquire(*grad_params_[1]);
            int idx = 0;
            detail::sArg(k, idx, go->gpu_buf());
            detail::sArg(k, idx, grad_params_[1]->gpu_buf());
            int ar[] = {B, outf};
            detail::sInt(k, idx, ar, 2);
            size_t gs = outf;
            clEnqueueNDRangeKernel(dev.queue(), k, 1, nullptr, &gs, nullptr, 0, nullptr, nullptr);
            dev.release(*go); dev.release(*grad_params_[1]);
        }

        // ─── dX: C[B][inf] = go[B][outf] × W[outf][inf] ───
        if (!dx_C_buf_ || dx_C_buf_->dim(0) != B || dx_C_buf_->dim(1) != inf) {
            dx_C_buf_ = Tensor::create({B, inf}, DType::Float16);
        }
        {
            dev.acquire(*go); dev.acquire(*W);
            dev.acquire(*dx_C_buf_); dev.acquire(*gi);
            gemm_->run(false, false, B, inf, outf,
                       go->gpu_buf(), outf,
                       W->gpu_buf(), inf,
                       dx_C_buf_->gpu_buf(), inf);
            // 直接拷贝 C → gi (FP16 到 FP16)
            // C 和 gi 都是 [B][inf] 行主序，直接 memcpy 或 GPU copy
            // 这里复用 bias_act_std (bias=null, act=0) 做拷贝
            {
                cl_kernel k = dev.get_kernel("bias_act_std");
                int idx = 0;
                detail::sArg(k, idx, dx_C_buf_->gpu_buf());
                detail::sArg(k, idx, nullptr);
                detail::sArg(k, idx, gi->gpu_buf());
                int ar[] = {B, inf, 0};
                detail::sInt(k, idx, ar, 3);
                size_t gs[2] = {(size_t)inf, (size_t)B};
                clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, nullptr);
            }
            dev.release(*go); dev.release(*W);
            dev.release(*dx_C_buf_); dev.release(*gi);
        }
    }

    saved_for_backward_.clear();
    return {gi};
}

void LinearGpu::optimizer_step(float lr, float momentum, float weight_decay) {
    auto& dev = Device::instance();
    if (!dev.gpu_ok()) return;
    ensure_master();

    auto& W  = params_[0];
    auto& dW = grad_params_[0];
    auto& vW = state_[0];

    int rows = out_features_, cols = in_features_;

    // sgd_w (无 wt_build，GPU 路径不需要转置权重)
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

    // sgd_bias
    if (bias_enabled_ && params_.size() >= 2) {
        auto& b  = params_[1];
        auto& db = grad_params_[1];
        auto& vb = state_[1];
        int n = out_features_;

        cl_kernel k = dev.get_kernel("sgd_bias");
        dev.acquire(*b); dev.acquire(*db); dev.acquire(*vb); dev.acquire(*master_[1]);
        int idx = 0;
        detail::sArg(k, idx, b->gpu_buf());
        detail::sArg(k, idx, db->gpu_buf());
        detail::sArg(k, idx, vb->gpu_buf());
        detail::sArg(k, idx, master_[1]->gpu_buf());
        detail::sVal(k, idx, n);
        detail::sVal(k, idx, lr);
        detail::sVal(k, idx, momentum);
        size_t gs = n;
        clEnqueueNDRangeKernel(dev.queue(), k, 1, nullptr, &gs, nullptr, 0, nullptr, nullptr);
        dev.release(*b); dev.release(*db); dev.release(*vb); dev.release(*master_[1]);
    }
}

void LinearGpu::adam_step(float lr, float beta1, float beta2, float eps,
                          float weight_decay, float bc1, float bc2) {
    auto& dev = Device::instance();
    if (!dev.gpu_ok()) return;
    ensure_adam_state();
    ensure_master();

    auto& W  = params_[0];
    auto& dW = grad_params_[0];
    auto& mW = state_[0];
    auto& vW = state2_[0];
    int rows = out_features_, cols = in_features_;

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

    if (bias_enabled_ && params_.size() >= 2) {
        auto& b  = params_[1];
        auto& db = grad_params_[1];
        auto& mb = state_[1];
        auto& vb = state2_[1];
        int n = out_features_;
        cl_kernel k = dev.get_kernel("adam_bias");
        dev.acquire(*b); dev.acquire(*db); dev.acquire(*mb); dev.acquire(*vb); dev.acquire(*master_[1]);
        int idx = 0;
        detail::sArg(k, idx, b->gpu_buf());
        detail::sArg(k, idx, db->gpu_buf());
        detail::sArg(k, idx, mb->gpu_buf());
        detail::sArg(k, idx, vb->gpu_buf());
        detail::sArg(k, idx, master_[1]->gpu_buf());
        detail::sVal(k, idx, n);
        detail::sVal(k, idx, lr);  detail::sVal(k, idx, beta1); detail::sVal(k, idx, beta2);
        detail::sVal(k, idx, eps); detail::sVal(k, idx, bc1);   detail::sVal(k, idx, bc2);
        size_t gs = n;
        clEnqueueNDRangeKernel(dev.queue(), k, 1, nullptr, &gs, nullptr, 0, nullptr, nullptr);
        dev.release(*b); dev.release(*db); dev.release(*mb); dev.release(*vb); dev.release(*master_[1]);
    }
}

} // namespace nn
