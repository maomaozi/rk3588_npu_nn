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

    // 小矩阵阈值: 总 MACs < 5M 时 GPU 直算比 NPU 流水线更快
    bool use_direct = dev.gpu_ok() && ((long)B * in_features_ * out_features_ < 5000000L);

    if (use_direct) {
        // GPU 直算: 单核完成 matmul + bias + ReLU
        cl_kernel k = dev.get_kernel("linear_fwd_direct");
        dev.acquire(*in); dev.acquire(*W); dev.acquire(*out);
        if (bias_enabled_) dev.acquire(*params_[1]);

        int idx = 0;
        detail::sArg(k, idx, in->gpu_buf());
        detail::sArg(k, idx, W->gpu_buf());
        detail::sArg(k, idx, bias_enabled_ ? params_[1]->gpu_buf() : nullptr);
        detail::sArg(k, idx, out->gpu_buf());
        int ar[] = {B, in_features_, out_features_, Kp, use_relu_ ? 1 : 0};
        detail::sInt(k, idx, ar, 5);
        size_t gs[2] = {(size_t)out_features_, (size_t)B};
        clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, nullptr);

        dev.release(*in); dev.release(*W); dev.release(*out);
        if (bias_enabled_) dev.release(*params_[1]);
    } else {
        // NPU GEMM 路径
        uint64_t key = NpuGemmZc::make_key(B, in_features_, out_features_);
        if (key != npu_->fwd_key || !npu_->fwd || !npu_->fwd->ok) {
            npu_->fwd = dev.create_gemm(B, in_features_, out_features_, true);
            npu_->fwd_key = key;
            fwd_pack_valid_ = false;
        }

        cl_event evt_a = nullptr, evt_b = nullptr;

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
                clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, &evt_a);
                dev.release(*in); dev.release(npu_->fwd->dA);
            }
            // GPU: packB_nat(WT) → B buffer 【仅权重变化时执行】
            if (!fwd_pack_valid_) {
                cl_kernel k = dev.get_kernel("packB_nat");
                dev.acquire(*WT_); dev.acquire(npu_->fwd->dB);
                int idx = 0;
                detail::sArg(k, idx, WT_->gpu_buf());
                detail::sArg(k, idx, npu_->fwd->dB.gpu());
                int ar[] = {in_features_, out_features_, Kp, Np, Np};
                detail::sInt(k, idx, ar, 5);
                size_t gs[2] = {(size_t)Kp, (size_t)Np};
                clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, &evt_b);
                dev.release(*WT_); dev.release(npu_->fwd->dB);
                fwd_pack_valid_ = true;
            }
            npu_->fwd->set_write_events(evt_a, evt_b);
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

    if (!bwd_cache_ || bwd_cache_->dim(0) != B || bwd_cache_->dim(1) != in_features_) {
        bwd_cache_ = Tensor::create({B, in_features_}, DType::Float16);
    }
    auto gi = bwd_cache_;

    bool use_direct = dev.gpu_ok() && ((long)B * in_features_ * out_features_ < 5000000L);

    if (use_direct) {
        // ─── dW direct ───
        {
            cl_kernel k = dev.get_kernel("linear_bwd_dw_direct");
            dev.acquire(*go); dev.acquire(*in);
            dev.acquire(*grad_params_[0]);
            int idx = 0;
            detail::sArg(k, idx, go->gpu_buf());
            detail::sArg(k, idx, in->gpu_buf());
            detail::sArg(k, idx, grad_params_[0]->gpu_buf());
            int ar[] = {B, in_features_, out_features_};
            detail::sInt(k, idx, ar, 3);
            size_t gs[2] = {(size_t)in_features_, (size_t)out_features_};
            clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, nullptr);
            dev.release(*go); dev.release(*in);
            dev.release(*grad_params_[0]);
        }
        // ─── db ───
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
        // ─── dX direct ─── (首层无需输入梯度则跳过)
        if (needs_input_grad_) {
            cl_kernel k = dev.get_kernel("linear_bwd_dx_direct");
            dev.acquire(*go); dev.acquire(*W); dev.acquire(*gi);
            int idx = 0;
            detail::sArg(k, idx, go->gpu_buf());
            detail::sArg(k, idx, W->gpu_buf());
            detail::sArg(k, idx, gi->gpu_buf());
            int ar[] = {B, in_features_, out_features_, Kp};
            detail::sInt(k, idx, ar, 4);
            size_t gs[2] = {(size_t)in_features_, (size_t)B};
            clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, nullptr);
            dev.release(*go); dev.release(*W); dev.release(*gi);
        }
    } else {
        // ─── dW = goᵀ · in (NPU) ───
        uint64_t dw_key = NpuGemmZc::make_key(out_features_, B, in_features_);
        if (dw_key != npu_->dw_key || !npu_->dw || !npu_->dw->ok) {
            npu_->dw = dev.create_gemm(out_features_, B, in_features_, true);
            npu_->dw_key = dw_key;
        }

        cl_event dw_evt_a = nullptr, dw_evt_b = nullptr;

        if (npu_->dw && npu_->dw->ok) {
            {
                cl_kernel k = dev.get_kernel("transposeA_nat");
                dev.acquire(*go); dev.acquire(npu_->dw->dA);
                int idx = 0;
                detail::sArg(k, idx, go->gpu_buf());
                detail::sArg(k, idx, npu_->dw->dA.gpu());
                int ar[] = {out_features_, B, up(B, 32)};
                detail::sInt(k, idx, ar, 3);
                size_t gs[2] = {(size_t)up(B, 32), (size_t)out_features_};
                clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, &dw_evt_a);
                dev.release(*go); dev.release(npu_->dw->dA);
            }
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
                clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, &dw_evt_b);
                dev.release(*in); dev.release(npu_->dw->dB);
            }
            npu_->dw->set_write_events(dw_evt_a, dw_evt_b);
            npu_->dw->run();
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

        // ─── dX = go · W (NPU) ─── (首层无需输入梯度则跳过)
        uint64_t dx_key = NpuGemmZc::make_key(B, out_features_, in_features_);
        if (needs_input_grad_ && (dx_key != npu_->dx_key || !npu_->dx || !npu_->dx->ok)) {
            npu_->dx = dev.create_gemm(B, out_features_, in_features_, true);
            npu_->dx_key = dx_key;
            dx_pack_valid_ = false;
        }

        cl_event dx_evt_a = nullptr, dx_evt_b = nullptr;

        if (needs_input_grad_ && npu_->dx && npu_->dx->ok) {
            {
                cl_kernel k = dev.get_kernel("packA_nat");
                dev.acquire(*go); dev.acquire(npu_->dx->dA);
                int idx = 0;
                detail::sArg(k, idx, go->gpu_buf());
                detail::sArg(k, idx, npu_->dx->dA.gpu());
                int ar[] = {B, up(out_features_, 32), out_features_, out_features_};
                detail::sInt(k, idx, ar, 4);
                size_t gs[2] = {(size_t)up(out_features_, 32), (size_t)B};
                clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, &dx_evt_a);
                dev.release(*go); dev.release(npu_->dx->dA);
            }
            if (!dx_pack_valid_) {
                cl_kernel k = dev.get_kernel("packB_nat");
                dev.acquire(*W); dev.acquire(npu_->dx->dB);
                int idx = 0;
                detail::sArg(k, idx, W->gpu_buf());
                detail::sArg(k, idx, npu_->dx->dB.gpu());
                int ar[] = {out_features_, in_features_, up(out_features_, 32), up(in_features_, 16), Kp};
                detail::sInt(k, idx, ar, 5);
                size_t gs[2] = {(size_t)up(out_features_, 32), (size_t)up(in_features_, 16)};
                clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, &dx_evt_b);
                dev.release(*W); dev.release(npu_->dx->dB);
                dx_pack_valid_ = true;
            }
            npu_->dx->set_write_events(dx_evt_a, dx_evt_b);
            npu_->dx->run();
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
    }

    saved_for_backward_.clear();
    return {gi};
}

void Linear::optimizer_step(float lr, float momentum, float weight_decay) {
    auto& dev = Device::instance();
    if (!dev.gpu_ok()) return;
    ensure_master();

    auto& W  = params_[0];
    auto& dW = grad_params_[0];
    auto& vW = state_[0];

    int rows = out_features_, cols = in_features_;
    int Wstride = up(in_features_, 32);
    int WTstride = up(out_features_, 16);

    // 融合 sgd_w + wt_build: 一次内核完成 SGD 更新 + 转置
    {
        cl_kernel k = dev.get_kernel("sgd_wt_fuse");
        dev.acquire(*W); dev.acquire(*dW); dev.acquire(*vW);
        dev.acquire(*master_[0]); dev.acquire(*WT_);
        int idx = 0;
        detail::sArg(k, idx, W->gpu_buf());
        detail::sArg(k, idx, dW->gpu_buf());
        detail::sArg(k, idx, vW->gpu_buf());
        detail::sArg(k, idx, master_[0]->gpu_buf());
        detail::sArg(k, idx, WT_->gpu_buf());
        int ar[] = {rows, cols, Wstride, WTstride};
        detail::sInt(k, idx, ar, 4);
        detail::sVal(k, idx, lr);
        detail::sVal(k, idx, momentum);
        detail::sVal(k, idx, weight_decay);
        size_t gs[2] = {(size_t)cols, (size_t)rows};
        clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, nullptr);
        dev.release(*W); dev.release(*dW); dev.release(*vW);
        dev.release(*master_[0]); dev.release(*WT_);
    }

    // sgd_bias (偏置无转置，保持独立)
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

    // 权重已更新，pack 缓存失效
    fwd_pack_valid_ = false;
    dx_pack_valid_  = false;
}

void Linear::adam_step(float lr, float beta1, float beta2, float eps,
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
    int Wstride = up(in_features_, 32);
    int WTstride = up(out_features_, 16);

    // 融合 adam + wt_build
    {
        cl_kernel k = dev.get_kernel("adam_wt_fuse");
        dev.acquire(*W); dev.acquire(*dW); dev.acquire(*mW); dev.acquire(*vW);
        dev.acquire(*master_[0]); dev.acquire(*WT_);
        int idx = 0;
        detail::sArg(k, idx, W->gpu_buf());
        detail::sArg(k, idx, dW->gpu_buf());
        detail::sArg(k, idx, mW->gpu_buf());
        detail::sArg(k, idx, vW->gpu_buf());
        detail::sArg(k, idx, master_[0]->gpu_buf());
        detail::sArg(k, idx, WT_->gpu_buf());
        int ar[] = {rows, cols, Wstride, WTstride};
        detail::sInt(k, idx, ar, 4);
        detail::sVal(k, idx, lr);   detail::sVal(k, idx, beta1); detail::sVal(k, idx, beta2);
        detail::sVal(k, idx, eps);  detail::sVal(k, idx, weight_decay);
        detail::sVal(k, idx, bc1);  detail::sVal(k, idx, bc2);
        size_t gs[2] = {(size_t)cols, (size_t)rows};
        clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, nullptr);
        dev.release(*W); dev.release(*dW); dev.release(*mW); dev.release(*vW);
        dev.release(*master_[0]); dev.release(*WT_);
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

    fwd_pack_valid_ = false;
    dx_pack_valid_  = false;
}

void Linear::sync_derived_weights() {
    // 权重被外部写入(如 load_weights)后，重建转置 WT 并使 pack 缓存失效
    fwd_pack_valid_ = false;
    dx_pack_valid_  = false;
    auto& dev = Device::instance();
    if (!dev.gpu_ok()) return;
    auto& W = params_[0];
    int rows = out_features_, cols = in_features_;
    int Wstride = up(in_features_, 32), WTstride = up(out_features_, 16);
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
    dev.finish();
}

} // namespace nn
