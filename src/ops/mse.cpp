/**
 * MSELoss 实现 —— GPU 归约 + 梯度，CPU fallback
 */
#include "nn/ops/mse.hpp"
#include "nn/device.hpp"

#include <algorithm>
#include <cstring>

namespace nn {

static constexpr int MSE_WG = 256;
static constexpr int MSE_MAX_GROUPS = 256;

MSELoss::MSELoss() { name_ = "mse"; }

std::vector<Tensor::Ptr> MSELoss::forward(const std::vector<Tensor::Ptr>& inputs) {
    auto pred = inputs[0];
    auto target = inputs[1];
    int N = pred->numel();

    if (!grad_cache_ || grad_cache_->numel() != N || grad_cache_->dtype() != pred->dtype())
        grad_cache_ = Tensor::create(pred->shape(), pred->dtype());
    auto grad = grad_cache_;
    if (!loss_out_) loss_out_ = Tensor::create({1}, DType::Float32);

    auto& dev = Device::instance();
    if (dev.gpu_ok() && pred->dtype() == DType::Float16) {
        // 每线程处理 ~ELEMS 个元素，避免小 N 时启动过多工作组导致归约开销。
        // 实测: 小 N (64K) 用少量工作组比 256 上限快 ~2×；大 N 仍逼近上限。
        constexpr int ELEMS = 8;
        int groups = std::min((N + MSE_WG * ELEMS - 1) / (MSE_WG * ELEMS), MSE_MAX_GROUPS);
        if (groups < 1) groups = 1;
        if (!partial_ || partial_->numel() < groups)
            partial_ = Tensor::create({MSE_MAX_GROUPS}, DType::Float32);

        cl_kernel k = dev.get_kernel("mse_fwd");
        dev.acquire(*pred); dev.acquire(*target); dev.acquire(*grad); dev.acquire(*partial_);
        int idx = 0;
        detail::sArg(k, idx, pred->gpu_buf());
        detail::sArg(k, idx, target->gpu_buf());
        detail::sArg(k, idx, grad->gpu_buf());
        detail::sArg(k, idx, partial_->gpu_buf());
        detail::sVal(k, idx, N);
        size_t local = MSE_WG;
        size_t global = (size_t)groups * MSE_WG;
        clEnqueueNDRangeKernel(dev.queue(), k, 1, nullptr, &global, &local, 0, nullptr, nullptr);
        dev.release(*pred); dev.release(*target); dev.release(*grad); dev.release(*partial_);

        dev.finish();
        auto* pp = partial_->f32();
        double sum = 0;
        for (int i = 0; i < groups; i++) sum += pp[i];
        loss_ = (float)(sum / (double)N);
    } else if (pred->dtype() == DType::Float32) {
        auto* p = pred->f32(); auto* t = target->f32(); auto* g = grad->f32();
        float invN = 1.0f / (float)N;
        double sum = 0;
        for (int i = 0; i < N; i++) {
            float d = p[i] - t[i];
            g[i] = 2.0f * d * invN;
            sum += (double)d * d;
        }
        loss_ = (float)(sum / (double)N);
    } else {
        auto* p = pred->f16(); auto* t = target->f16(); auto* g = grad->f16();
        float invN = 1.0f / (float)N;
        double sum = 0;
        for (int i = 0; i < N; i++) {
            float d = (float)p[i] - (float)t[i];
            g[i] = (float16)(2.0f * d * invN);
            sum += (double)d * d;
        }
        loss_ = (float)(sum / (double)N);
    }

    loss_out_->f32()[0] = loss_;
    saved_for_backward_.clear();
    return {loss_out_};
}

std::vector<Tensor::Ptr> MSELoss::backward(const std::vector<Tensor::Ptr>&) {
    saved_for_backward_.clear();
    return {grad_cache_};
}

} // namespace nn
