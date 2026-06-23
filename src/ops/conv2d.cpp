/**
 * Conv2D 实现 —— NPU GEMM + GPU 周边算子，全零拷贝
 * 端口自 cnn_train.cpp:392-445
 */
#include "nn/ops/conv2d.hpp"
#include "nn/device.hpp"

#include <random>
#include <cmath>
#include <cstring>

namespace nn {

Conv2D::Conv2D(int in_c, int out_c, int k, int s, int p)
    : in_channels_(in_c), out_channels_(out_c),
      kh_(k), kw_(k), stride_(s), pad_(p),
      Kdim_(in_c * k * k) {
    name_ = "conv2d";

    int Kp = up(Kdim_, 32);
    int OCp = up(out_channels_, 32);

    auto W = Tensor::create({out_channels_, Kp}, DType::Float16);
    WT_ = Tensor::create({Kdim_, OCp}, DType::Float16);

    // He 初始化
    float st = std::sqrt(2.0f / (in_channels_ * kh_ * kw_));
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0, st);

    auto* wp = W->f16();
    auto* wtp = WT_->f16();
    for (int oc = 0; oc < out_channels_; oc++)
        for (int kk = 0; kk < Kdim_; kk++) {
            float16 v = (float16)dist(rng);
            wp[oc * Kp + kk] = v;
            wtp[kk * OCp + oc] = v;
        }

    add_param(W);  // params_[0] = W

    // kernel-index 解码表: n∈[0,Kdim) → (c, r, kc)，im2col_t_nat 用以免去运行时除法
    ndec_ = Tensor::create({Kdim_, 3}, DType::Int32);
    int* nd = ndec_->i32();
    for (int n = 0; n < Kdim_; n++) {
        nd[n * 3]     = n / (kh_ * kw_);
        nd[n * 3 + 1] = (n / kw_) % kh_;
        nd[n * 3 + 2] = n % kw_;
    }

    npu_ = std::make_unique<NpuCtx>();
}

std::vector<Tensor::Ptr> Conv2D::forward(const std::vector<Tensor::Ptr>& inputs) {
    auto& in = inputs[0];
    // 输入布局: [B, Ci, H, W]
    int B = in->dim(0);
    int Ci = in->dim(1), H_ = in->dim(2), W_ = in->dim(3);
    int OH_ = OH(H_), OW_ = OW(W_);
    int Nt = B * OH_ * OW_;
    int Kp = up(Kdim_, 32);
    int Np = up(Nt, 16);

    if (!fwd_cache_ || fwd_cache_->dim(0) != B || fwd_cache_->dim(1) != out_channels_
        || fwd_cache_->dim(2) != OH_ || fwd_cache_->dim(3) != OW_) {
        fwd_cache_ = Tensor::create({B, out_channels_, OH_, OW_}, DType::Float16);
    }
    auto out = fwd_cache_;

    auto& dev = Device::instance();
    auto W = params_[0];

    uint64_t key = NpuGemmZc::make_key(out_channels_, Kdim_, Nt);
    if (key != npu_->fwd_key || !npu_->fwd || !npu_->fwd->ok) {
        npu_->fwd = dev.create_gemm(out_channels_, Kdim_, Nt, true);
        npu_->fwd_key = key;
        fwd_pack_valid_ = false;  // 新 NPU 上下文，需重新 pack
    }

    cl_event evt_a = nullptr, evt_b = nullptr;

    if (npu_->fwd && npu_->fwd->ok) {
        // GPU: packA_nat(W) → fwd.dA  (权重 → native A) 【仅权重变化时执行】
        if (!fwd_pack_valid_) {
            cl_kernel k = dev.get_kernel("packA_nat");
            dev.acquire(*W); dev.acquire(npu_->fwd->dA);
            int idx = 0;
            detail::sArg(k, idx, W->gpu_buf());
            detail::sArg(k, idx, npu_->fwd->dA.gpu());
            int ar[] = {out_channels_, Kp, Kp, Kp};
            detail::sInt(k, idx, ar, 4);
            size_t gs[2] = {(size_t)Kp, (size_t)out_channels_};
            clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, &evt_a);
            dev.release(*W); dev.release(npu_->fwd->dA);
            fwd_pack_valid_ = true;
        }

        // GPU: im2col_nat(in) → fwd.dB  (输入 → native B)
        {
            cl_kernel k = dev.get_kernel("im2col_nat");
            dev.acquire(*in); dev.acquire(npu_->fwd->dB);
            int idx = 0;
            detail::sArg(k, idx, in->gpu_buf());
            detail::sArg(k, idx, npu_->fwd->dB.gpu());
            int ar[] = {B, Ci, H_, W_, kh_, kw_, stride_, pad_, OH_, OW_, Kdim_, Nt, Kp, Np, Kp / 32};
            detail::sInt(k, idx, ar, 15);
            // 仅启动有效 K 线程 (k<Kdim)：[Kdim,Kp) 零填充区由 NpuGemmZc::init 预置零保持
            size_t gs[2] = {(size_t)Kdim_, (size_t)Np};
            clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, &evt_b);
            dev.release(*in); dev.release(npu_->fwd->dB);
        }

        // NPU GEMM (使用 event 精确同步替代 clFinish)
        npu_->fwd->set_write_events(evt_a, evt_b);
        npu_->fwd->run();

        // GPU: scatter_nat(C → out, 融 ReLU)
        {
            cl_kernel k = dev.get_kernel("scatter_nat");
            dev.acquire(npu_->fwd->dC); dev.acquire(*out);
            int idx = 0;
            detail::sArg(k, idx, npu_->fwd->dC.gpu());
            detail::sArg(k, idx, out->gpu_buf());
            int ar[] = {B, out_channels_, OH_, OW_};
            detail::sInt(k, idx, ar, 4);
            size_t gs[2] = {(size_t)(OH_ * OW_), (size_t)(B * out_channels_)};
            clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, nullptr);
            dev.release(npu_->fwd->dC); dev.release(*out);
        }
    }

    saved_for_backward_.clear();
    saved_for_backward_.push_back(in);   // 输入供反向 im2col_t 用
    return {out};
}

std::vector<Tensor::Ptr> Conv2D::backward(const std::vector<Tensor::Ptr>& grad_outputs) {
    auto& go = grad_outputs[0];
    auto in = saved_for_backward_[0];

    int B = in->dim(0);
    int Ci = in->dim(1), H_ = in->dim(2), W_ = in->dim(3);
    int OH_ = OH(H_), OW_ = OW(W_);
    int Nt = B * OH_ * OW_;
    int Kp = up(Kdim_, 32);
    int OCp = up(out_channels_, 32);
    int NtA = up(Nt, 32);
    int Np = up(Nt, 16);
    int Klw = up(Kdim_, 16);

    auto& dev = Device::instance();
    auto W = params_[0];

    // ─── dW = goM[Co×Nt] · colT[Nt×Kdim] ───
    uint64_t dw_key = NpuGemmZc::make_key(out_channels_, Nt, Kdim_);
    if (dw_key != npu_->dw_key || !npu_->dw || !npu_->dw->ok) {
        npu_->dw = dev.create_gemm(out_channels_, Nt, Kdim_, true);
        npu_->dw_key = dw_key;
    }

    cl_event dw_evt_a = nullptr, dw_evt_b = nullptr;

    if (npu_->dw && npu_->dw->ok) {
        // GPU: gather_nat(go) → dWg.dA  (梯度 → native A)
        {
            cl_kernel k = dev.get_kernel("gather_nat");
            dev.acquire(*go); dev.acquire(npu_->dw->dA);
            int idx = 0;
            detail::sArg(k, idx, go->gpu_buf());
            detail::sArg(k, idx, npu_->dw->dA.gpu());
            int ar[] = {B, out_channels_, OH_, OW_, NtA};
            detail::sInt(k, idx, ar, 5);
            size_t gs[2] = {(size_t)NtA, (size_t)out_channels_};
            clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, &dw_evt_a);
            dev.release(*go); dev.release(npu_->dw->dA);
        }

        // GPU: im2col_t_nat(in) → dWg.dB  (输入 → native B, 含 T 段拆分)
        {
            cl_kernel k = dev.get_kernel("im2col_t_nat");
            dev.acquire(*in); dev.acquire(npu_->dw->dB); dev.acquire(*ndec_);
            int idx = 0;
            detail::sArg(k, idx, in->gpu_buf());
            detail::sArg(k, idx, npu_->dw->dB.gpu());
            detail::sArg(k, idx, ndec_->gpu_buf());
            int ar[] = {B, Ci, H_, W_, stride_, pad_, OH_, OW_, Nt, NtA, Klw};
            detail::sInt(k, idx, ar, 11);
            // 仅启动有效线程 (k<Nt, n<Kdim)：填充区由预置零保持
            size_t gs[2] = {(size_t)Nt, (size_t)Kdim_};
            clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, &dw_evt_b);
            dev.release(*in); dev.release(npu_->dw->dB); dev.release(*ndec_);
        }

        // NPU GEMM (使用 event 精确同步)
        npu_->dw->set_write_events(dw_evt_a, dw_evt_b);
        npu_->dw->run();

        // GPU: dw_pack_nat(C → dW)
        {
            cl_kernel k = dev.get_kernel("dw_pack_nat");
            dev.acquire(npu_->dw->dC); dev.acquire(*grad_params_[0]);
            int idx = 0;
            detail::sArg(k, idx, npu_->dw->dC.gpu());
            detail::sArg(k, idx, grad_params_[0]->gpu_buf());
            int ar[] = {out_channels_, Kdim_};
            detail::sInt(k, idx, ar, 2);
            size_t gs[2] = {(size_t)Kdim_, (size_t)out_channels_};
            clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, nullptr);
            dev.release(npu_->dw->dC); dev.release(*grad_params_[0]);
        }
    }

    // 首层无需输入梯度：dX 不会被消费，跳过整段 (省 gatherB + NPU dx + col2im + 一次同步)
    if (!needs_input_grad_) {
        saved_for_backward_.clear();
        return {};
    }

    // ─── dX = WT[Kdim×Co] · goP[Co×Nt] → col2im ───
    uint64_t dx_key = NpuGemmZc::make_key(Kdim_, out_channels_, Nt);
    if (dx_key != npu_->dx_key || !npu_->dx || !npu_->dx->ok) {
        npu_->dx = dev.create_gemm(Kdim_, out_channels_, Nt, true);
        npu_->dx_key = dx_key;
        dx_pack_valid_ = false;  // 新 NPU 上下文，需重新 pack
    }

    if (!bwd_cache_ || bwd_cache_->dim(0) != B || bwd_cache_->dim(1) != Ci
        || bwd_cache_->dim(2) != H_ || bwd_cache_->dim(3) != W_) {
        bwd_cache_ = Tensor::create({B, Ci, H_, W_}, DType::Float16);
    }
    auto gi = bwd_cache_;

    cl_event dx_evt_a = nullptr, dx_evt_b = nullptr;

    if (npu_->dx && npu_->dx->ok) {
        // GPU: packA_nat(WT) → dX.dA 【仅权重变化时执行】
        if (!dx_pack_valid_) {
            cl_kernel k = dev.get_kernel("packA_nat");
            dev.acquire(*WT_); dev.acquire(npu_->dx->dA);
            int idx = 0;
            detail::sArg(k, idx, WT_->gpu_buf());
            detail::sArg(k, idx, npu_->dx->dA.gpu());
            int ar[] = {Kdim_, OCp, OCp, OCp};
            detail::sInt(k, idx, ar, 4);
            size_t gs[2] = {(size_t)OCp, (size_t)Kdim_};
            clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, &dx_evt_a);
            dev.release(*WT_); dev.release(npu_->dx->dA);
            dx_pack_valid_ = true;
        }

        // GPU: gatherB_nat(go) → dX.dB
        {
            cl_kernel k = dev.get_kernel("gatherB_nat");
            dev.acquire(*go); dev.acquire(npu_->dx->dB);
            int idx = 0;
            detail::sArg(k, idx, go->gpu_buf());
            detail::sArg(k, idx, npu_->dx->dB.gpu());
            int ar[] = {B, out_channels_, OH_, OW_, OCp, Np};
            detail::sInt(k, idx, ar, 6);
            // 仅启动有效 K 线程 (k<Co)：[Co,OCp) 零填充区由预置零保持
            size_t gs[2] = {(size_t)out_channels_, (size_t)Np};
            clEnqueueNDRangeKernel(dev.queue(), k, 2, nullptr, gs, nullptr, 0, nullptr, &dx_evt_b);
            dev.release(*go); dev.release(npu_->dx->dB);
        }

        // NPU GEMM (使用 event 精确同步)
        npu_->dx->set_write_events(dx_evt_a, dx_evt_b);
        npu_->dx->run();

        // GPU: col2im_nat(C → gi)
        {
            cl_kernel k = dev.get_kernel("col2im_nat");
            dev.acquire(npu_->dx->dC); dev.acquire(*gi);
            int idx = 0;
            detail::sArg(k, idx, npu_->dx->dC.gpu());
            detail::sArg(k, idx, gi->gpu_buf());
            int ar[] = {B, Ci, H_, W_, kh_, kw_, stride_, pad_, OH_, OW_, Kdim_};
            detail::sInt(k, idx, ar, 11);
            size_t gs[3] = {(size_t)W_, (size_t)H_, (size_t)(B * Ci)};
            clEnqueueNDRangeKernel(dev.queue(), k, 3, nullptr, gs, nullptr, 0, nullptr, nullptr);
            dev.release(npu_->dx->dC); dev.release(*gi);
        }
    }

    saved_for_backward_.clear();
    return {gi};
}

void Conv2D::optimizer_step(float lr, float momentum, float weight_decay) {
    auto& dev = Device::instance();
    if (!dev.gpu_ok()) return;
    ensure_master();

    auto& W  = params_[0];
    auto& dW = grad_params_[0];
    auto& vW = state_[0];

    int rows = out_channels_, cols = Kdim_;
    int Wstride = up(Kdim_, 32);
    int WTstride = up(out_channels_, 32);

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

    // 权重已更新，pack 缓存失效
    fwd_pack_valid_ = false;
    dx_pack_valid_  = false;
}

void Conv2D::adam_step(float lr, float beta1, float beta2, float eps,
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
    int Wstride = up(Kdim_, 32);
    int WTstride = up(out_channels_, 32);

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

    fwd_pack_valid_ = false;
    dx_pack_valid_  = false;
}

void Conv2D::sync_derived_weights() {
    fwd_pack_valid_ = false;
    dx_pack_valid_  = false;
    auto& dev = Device::instance();
    if (!dev.gpu_ok()) return;
    auto& W = params_[0];
    int rows = out_channels_, cols = Kdim_;
    int Wstride = up(Kdim_, 32), WTstride = up(out_channels_, 32);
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
