/**
 * CrossEntropy（概率输入）实现 —— GPU 零拷贝，CPU fallback
 */
#include "nn/ops/cross_entropy.hpp"
#include "nn/device.hpp"

#include <cmath>
#include <algorithm>

namespace nn {

CrossEntropy::CrossEntropy() { name_ = "cross_entropy"; }

std::vector<Tensor::Ptr> CrossEntropy::forward(const std::vector<Tensor::Ptr>& inputs) {
    auto probs = inputs[0];   // [B, C]
    auto labels = inputs[1];  // [B]
    int B = probs->dim(0);
    int C = probs->dim(1);

    if (!grad_cache_ || grad_cache_->shape() != probs->shape() || grad_cache_->dtype() != probs->dtype())
        grad_cache_ = Tensor::create(probs->shape(), probs->dtype());
    if (!row_loss_ || row_loss_->numel() < B) row_loss_ = Tensor::create({B}, DType::Float32);
    if (!row_pred_ || row_pred_->numel() < B) row_pred_ = Tensor::create({B}, DType::Int32);
    if (!loss_out_) loss_out_ = Tensor::create({1}, DType::Float32);
    auto grad = grad_cache_;

    auto& dev = Device::instance();
    if (dev.gpu_ok() && probs->dtype() == DType::Float16) {
        cl_kernel k = dev.get_kernel("ce_prob_fwd");
        dev.acquire(*probs); dev.acquire(*row_loss_); dev.acquire(*row_pred_);
        dev.acquire(*labels); dev.acquire(*grad);
        int idx = 0;
        detail::sArg(k, idx, probs->gpu_buf());
        detail::sArg(k, idx, row_loss_->gpu_buf());
        detail::sArg(k, idx, row_pred_->gpu_buf());
        detail::sArg(k, idx, labels->gpu_buf());
        detail::sArg(k, idx, grad->gpu_buf());
        int ar[] = {B, C};
        detail::sInt(k, idx, ar, 2);
        size_t local = 128;
        size_t global = (size_t)B * local;
        clEnqueueNDRangeKernel(dev.queue(), k, 1, nullptr, &global, &local, 0, nullptr, nullptr);
        dev.release(*probs); dev.release(*row_loss_); dev.release(*row_pred_);
        dev.release(*labels); dev.release(*grad);
    } else {
        // CPU fallback
        dev.finish();
        auto* lbl = labels->i32();
        auto* rl = row_loss_->f32();
        auto* rp = row_pred_->i32();
        bool f32 = probs->dtype() == DType::Float32;
        for (int b = 0; b < B; b++) {
            float mx = -1e30f; int ai = 0;
            for (int j = 0; j < C; j++) {
                float p = f32 ? probs->f32()[b * C + j] : (float)probs->f16()[b * C + j];
                if (p > mx) { mx = p; ai = j; }
                if (f32) grad->f32()[b * C + j] = 0.0f;
                else     grad->f16()[b * C + j] = (float16)0.0f;
            }
            rp[b] = ai;
            int lb = lbl[b];
            float p = (lb >= 0 && lb < C)
                      ? (f32 ? probs->f32()[b * C + lb] : (float)probs->f16()[b * C + lb])
                      : 1.0f;
            p = std::max(p, 1e-7f);
            rl[b] = -std::log(p);
            float gv = -1.0f / ((float)B * p);
            if (lb >= 0 && lb < C) {
                if (f32) grad->f32()[b * C + lb] = gv;
                else     grad->f16()[b * C + lb] = (float16)gv;
            }
        }
    }

    dev.finish();
    auto* rl = row_loss_->f32();
    auto* rp = row_pred_->i32();
    auto* lbl = labels->i32();
    loss_ = 0; int correct = 0;
    for (int b = 0; b < B; b++) {
        loss_ += rl[b];
        if (rp[b] == lbl[b]) correct++;
    }
    loss_ /= B;
    accuracy_ = 100.0f * correct / B;

    loss_out_->f32()[0] = loss_;
    saved_for_backward_.clear();
    return {loss_out_};
}

std::vector<Tensor::Ptr> CrossEntropy::backward(const std::vector<Tensor::Ptr>&) {
    saved_for_backward_.clear();
    return {grad_cache_};
}

} // namespace nn
