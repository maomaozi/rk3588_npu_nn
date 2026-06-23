/**
 * BatchNorm2D 实现 —— GPU 零拷贝
 */
#include "nn/ops/batchnorm2d.hpp"
#include "nn/device.hpp"

#include <cmath>
#include <cstring>

namespace nn {

BatchNorm2D::BatchNorm2D(int channels, float eps, float momentum)
    : channels_(channels), eps_(eps), momentum_(momentum) {
    name_ = "batchnorm2d";

    auto gamma = Tensor::create({channels_}, DType::Float16);
    auto beta  = Tensor::create({channels_}, DType::Float16);

    // 初始 gamma=1, beta=0
    auto* gp = gamma->f16();
    auto* bp = beta->f16();
    for (int c = 0; c < channels_; c++) {
        gp[c] = (float16)1.0f;
        bp[c] = (float16)0.0f;
    }

    add_param(gamma);  // params_[0]
    add_param(beta);   // params_[1]

    running_mean_ = Tensor::create({channels_}, DType::Float32);
    running_var_  = Tensor::create({channels_}, DType::Float32);
    memset(running_mean_->f32(), 0, channels_ * sizeof(float));
    auto* rv = running_var_->f32();
    for (int c = 0; c < channels_; c++) rv[c] = 1.0f;
}

std::vector<Tensor::Ptr> BatchNorm2D::forward(const std::vector<Tensor::Ptr>& inputs) {
    auto& in = inputs[0];
    // 输入布局: [N, C, H, W]
    int N = in->dim(0), C = in->dim(1), H = in->dim(2), W = in->dim(3);
    int NHW = N * H * W;
    int total = C * NHW;

    if (!fwd_cache_ || fwd_cache_->dim(0) != N || fwd_cache_->dim(1) != C
        || fwd_cache_->dtype() != in->dtype()) {
        fwd_cache_ = Tensor::create(in->shape(), in->dtype());
    }
    auto out = fwd_cache_;
    auto mean_buf = Tensor::create({C}, DType::Float32);
    auto var_buf  = Tensor::create({C}, DType::Float32);

    auto& dev = Device::instance();
    auto gamma = params_[0], beta = params_[1];

    if (dev.gpu_ok() && inputs[0]->dtype() == DType::Float16) {
        // 归约使用 BN_WG_SIZE=128 的工作组
        size_t local_size = 128;
        size_t num_groups = (size_t)C;
        size_t global_size = num_groups * local_size;

        // Step 1: 并行归约 mean
        {
            cl_kernel k = dev.get_kernel("bn_reduce_mean");
            dev.acquire(*in); dev.acquire(*mean_buf);
            int idx = 0;
            detail::sArg(k, idx, in->gpu_buf());
            detail::sArg(k, idx, mean_buf->gpu_buf());
            int ar[] = {C, NHW};
            detail::sInt(k, idx, ar, 2);
            clEnqueueNDRangeKernel(dev.queue(), k, 1, nullptr,
                                   &global_size, &local_size, 0, nullptr, nullptr);
            dev.release(*in); dev.release(*mean_buf);
        }

        // Step 2: 并行归约 var
        {
            cl_kernel k = dev.get_kernel("bn_reduce_var");
            dev.acquire(*in); dev.acquire(*mean_buf); dev.acquire(*var_buf);
            int idx = 0;
            detail::sArg(k, idx, in->gpu_buf());
            detail::sArg(k, idx, mean_buf->gpu_buf());
            detail::sArg(k, idx, var_buf->gpu_buf());
            int ar[] = {C, NHW};
            detail::sInt(k, idx, ar, 2);
            clEnqueueNDRangeKernel(dev.queue(), k, 1, nullptr,
                                   &global_size, &local_size, 0, nullptr, nullptr);
            dev.release(*in); dev.release(*mean_buf); dev.release(*var_buf);
        }

        // Step 3: 标准化 + gamma/beta
        {
            cl_kernel k = dev.get_kernel("bn_fwd");
            dev.acquire(*in); dev.acquire(*out);
            dev.acquire(*mean_buf); dev.acquire(*var_buf);
            dev.acquire(*gamma); dev.acquire(*beta);
            int idx = 0;
            detail::sArg(k, idx, in->gpu_buf());
            detail::sArg(k, idx, out->gpu_buf());
            detail::sArg(k, idx, mean_buf->gpu_buf());
            detail::sArg(k, idx, var_buf->gpu_buf());
            detail::sArg(k, idx, gamma->gpu_buf());
            detail::sArg(k, idx, beta->gpu_buf());
            int ar[] = {C, NHW};
            detail::sInt(k, idx, ar, 2);
            detail::sVal(k, idx, eps_);
            size_t gs = total;
            clEnqueueNDRangeKernel(dev.queue(), k, 1, nullptr, &gs, nullptr, 0, nullptr, nullptr);
            dev.release(*in); dev.release(*out);
            dev.release(*mean_buf); dev.release(*var_buf);
            dev.release(*gamma); dev.release(*beta);
        }

        // 更新 running stats (可选，CPU 端简单做)
        Device::instance().finish();
        auto* rm = running_mean_->f32();
        auto* rv = running_var_->f32();
        auto* cm = mean_buf->f32();
        auto* cv = var_buf->f32();
        for (int c = 0; c < C; c++) {
            rm[c] = momentum_ * cm[c] + (1.0f - momentum_) * rm[c];
            rv[c] = momentum_ * cv[c] + (1.0f - momentum_) * rv[c];
        }
    } else {
        // CPU fallback
        auto* src = in->f16(); auto* dst = out->f16();
        auto* cm = mean_buf->f32(); auto* cv = var_buf->f32();
        // Compute mean
        std::vector<float> fsrc(total);
        for (int i = 0; i < total; i++) fsrc[i] = (float)src[i];
        memset(cm, 0, C * sizeof(float));
        for (int c = 0; c < C; c++)
            for (int j = 0; j < NHW; j++)
                cm[c] += fsrc[c * NHW + j] / NHW;
        memset(cv, 0, C * sizeof(float));
        for (int c = 0; c < C; c++)
            for (int j = 0; j < NHW; j++) {
                float d = fsrc[c * NHW + j] - cm[c];
                cv[c] += d * d / NHW;
            }
        auto* gp = gamma->f16(); auto* bp = beta->f16();
        for (int c = 0; c < C; c++) {
            float inv_std = 1.0f / std::sqrt(cv[c] + eps_);
            for (int j = 0; j < NHW; j++) {
                float x_hat = (fsrc[c * NHW + j] - cm[c]) * inv_std;
                dst[c * NHW + j] = (float16)(x_hat * (float)gp[c] + (float)bp[c]);
            }
        }
    }

    saved_for_backward_.clear();
    saved_for_backward_.push_back(in);
    saved_for_backward_.push_back(mean_buf);
    saved_for_backward_.push_back(var_buf);
    return {out};
}

std::vector<Tensor::Ptr> BatchNorm2D::backward(const std::vector<Tensor::Ptr>& grad_outputs) {
    auto& go = grad_outputs[0];
    auto in = saved_for_backward_[0];
    auto mean_buf = saved_for_backward_[1];
    auto var_buf  = saved_for_backward_[2];
    auto gamma = params_[0], beta = params_[1];

    int N = in->dim(0), C = in->dim(1), H = in->dim(2), W = in->dim(3);
    int NHW = N * H * W;

    auto gi = Tensor::create(in->shape(), in->dtype());

    auto& dev = Device::instance();
    if (dev.gpu_ok() && go->dtype() == DType::Float16) {
        cl_kernel k = dev.get_kernel("bn_bwd");
        dev.acquire(*go); dev.acquire(*in); dev.acquire(*gi);
        dev.acquire(*grad_params_[0]); dev.acquire(*grad_params_[1]);
        dev.acquire(*mean_buf); dev.acquire(*var_buf);
        dev.acquire(*gamma);

        int idx = 0;
        detail::sArg(k, idx, go->gpu_buf());
        detail::sArg(k, idx, in->gpu_buf());
        detail::sArg(k, idx, gi->gpu_buf());
        detail::sArg(k, idx, grad_params_[0]->gpu_buf());
        detail::sArg(k, idx, grad_params_[1]->gpu_buf());
        detail::sArg(k, idx, mean_buf->gpu_buf());
        detail::sArg(k, idx, var_buf->gpu_buf());
        detail::sArg(k, idx, gamma->gpu_buf());
        int ar[] = {C, NHW};
        detail::sInt(k, idx, ar, 2);
        detail::sVal(k, idx, eps_);
        size_t local_size = 128;
        size_t global_size = (size_t)C * local_size;
        clEnqueueNDRangeKernel(dev.queue(), k, 1, nullptr,
                               &global_size, &local_size, 0, nullptr, nullptr);

        dev.release(*go); dev.release(*in); dev.release(*gi);
        dev.release(*grad_params_[0]); dev.release(*grad_params_[1]);
        dev.release(*mean_buf); dev.release(*var_buf);
        dev.release(*gamma);
    }

    saved_for_backward_.clear();
    return {gi};
}

void BatchNorm2D::optimizer_step(float lr, float momentum, float weight_decay) {
    // gamma/beta 更新使用 sgd_bias-like 逻辑（无 weight decay）
    auto& dev = Device::instance();
    if (!dev.gpu_ok()) return;
    ensure_master();

    for (size_t pi = 0; pi < params_.size(); pi++) {
        auto& p  = params_[pi];
        auto& dp = grad_params_[pi];
        auto& v  = state_[pi];
        auto& ms = master_[pi];
        int n = p->numel();

        cl_kernel k = dev.get_kernel("sgd_bias");
        dev.acquire(*p); dev.acquire(*dp); dev.acquire(*v); dev.acquire(*ms);
        int idx = 0;
        detail::sArg(k, idx, p->gpu_buf());
        detail::sArg(k, idx, dp->gpu_buf());
        detail::sArg(k, idx, v->gpu_buf());
        detail::sArg(k, idx, ms->gpu_buf());
        detail::sVal(k, idx, n);
        detail::sVal(k, idx, lr);
        detail::sVal(k, idx, momentum);
        size_t gs = n;
        clEnqueueNDRangeKernel(dev.queue(), k, 1, nullptr, &gs, nullptr, 0, nullptr, nullptr);
        dev.release(*p); dev.release(*dp); dev.release(*v); dev.release(*ms);
    }
}

void BatchNorm2D::adam_step(float lr, float beta1, float beta2, float eps,
                            float weight_decay, float bc1, float bc2) {
    auto& dev = Device::instance();
    if (!dev.gpu_ok()) return;
    ensure_adam_state();
    ensure_master();

    for (size_t pi = 0; pi < params_.size(); pi++) {
        auto& p  = params_[pi];
        auto& dp = grad_params_[pi];
        auto& m  = state_[pi];
        auto& v  = state2_[pi];
        auto& ms = master_[pi];
        int n = p->numel();

        cl_kernel k = dev.get_kernel("adam_bias");
        dev.acquire(*p); dev.acquire(*dp); dev.acquire(*m); dev.acquire(*v); dev.acquire(*ms);
        int idx = 0;
        detail::sArg(k, idx, p->gpu_buf());
        detail::sArg(k, idx, dp->gpu_buf());
        detail::sArg(k, idx, m->gpu_buf());
        detail::sArg(k, idx, v->gpu_buf());
        detail::sArg(k, idx, ms->gpu_buf());
        detail::sVal(k, idx, n);
        detail::sVal(k, idx, lr);  detail::sVal(k, idx, beta1); detail::sVal(k, idx, beta2);
        detail::sVal(k, idx, eps); detail::sVal(k, idx, bc1);   detail::sVal(k, idx, bc2);
        size_t gs = n;
        clEnqueueNDRangeKernel(dev.queue(), k, 1, nullptr, &gs, nullptr, 0, nullptr, nullptr);
        dev.release(*p); dev.release(*dp); dev.release(*m); dev.release(*v); dev.release(*ms);
    }
}

} // namespace nn
