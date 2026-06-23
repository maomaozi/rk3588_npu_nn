/**
 * SoftmaxCrossEntropy 实现 —— GPU 零拷贝
 * GPU 内核: workgroup per row 计算 softmax + CE loss + 梯度 + 精度
 */
#include "nn/ops/softmax_ce.hpp"
#include "nn/device.hpp"

#include <cmath>
#include <vector>
#include <cstring>

namespace nn {

SoftmaxCrossEntropy::SoftmaxCrossEntropy() {
    name_ = "softmax_ce";
}

std::vector<Tensor::Ptr> SoftmaxCrossEntropy::forward(const std::vector<Tensor::Ptr>& inputs) {
    auto logits = inputs[0];  // [B, C] float16
    auto labels = inputs[1];  // [B] int32

    int B = logits->dim(0);
    int C = logits->dim(1);
    int total = B * C;

    auto& dev = Device::instance();

    // 分配/复用 row_loss 和 row_pred 缓冲区
    if (!row_loss_ || row_loss_->numel() < B) {
        row_loss_ = Tensor::create({B}, DType::Float32);
    }
    if (!row_pred_ || row_pred_->numel() < B) {
        row_pred_ = Tensor::create({B}, DType::Int32);
    }

    if (dev.gpu_ok() && logits->dtype() == DType::Float16) {
        cl_kernel k = dev.get_kernel("softmax_ce_fwd");

        dev.acquire(*logits);
        dev.acquire(*row_loss_);
        dev.acquire(*row_pred_);
        dev.acquire(*labels);

        int idx = 0;
        detail::sArg(k, idx, logits->gpu_buf());
        detail::sArg(k, idx, row_loss_->gpu_buf());
        detail::sArg(k, idx, row_pred_->gpu_buf());
        detail::sArg(k, idx, labels->gpu_buf());
        int ar[] = {B, C};
        detail::sInt(k, idx, ar, 2);

        size_t local_size = 128;
        size_t global_size = (size_t)B * local_size;
        clEnqueueNDRangeKernel(dev.queue(), k, 1, nullptr,
                               &global_size, &local_size, 0, nullptr, nullptr);

        dev.release(*logits);
        dev.release(*row_loss_);
        dev.release(*row_pred_);
        dev.release(*labels);
    } else {
        // CPU fallback
        Device::instance().finish();
        auto* lgt = logits->f16();
        auto* lbl = labels->i32();
        auto* rl  = row_loss_->f32();
        auto* rp  = row_pred_->i32();

        for (int b = 0; b < B; b++) {
            float mx = -1e30f;
            int argmax = 0;
            for (int j = 0; j < C; j++) {
                float v = (float)lgt[b * C + j];
                if (v > mx) { mx = v; argmax = j; }
            }
            rp[b] = argmax;

            float sum = 0;
            for (int j = 0; j < C; j++)
                sum += std::exp((float)lgt[b * C + j] - mx);
            float inv_sum = 1.0f / std::max(sum, 1e-7f);

            float lp = std::exp((float)lgt[b * C + lbl[b]] - mx) * inv_sum;
            rl[b] = -std::log(std::max(lp, 1e-7f));

            float inv_B = 1.0f / (float)B;
            for (int j = 0; j < C; j++) {
                float prob = std::exp((float)lgt[b * C + j] - mx) * inv_sum;
                lgt[b * C + j] = (float16)((prob - (float)(j == lbl[b] ? 1 : 0)) * inv_B);
            }
        }
    }

    // CPU 端汇总 loss 和 accuracy（从 DMA-BUF 读回，需 finish）
    Device::instance().finish();
    auto* rl = row_loss_->f32();
    auto* rp = row_pred_->i32();
    auto* lbl = labels->i32();

    loss_ = 0;
    int correct = 0;
    for (int b = 0; b < B; b++) {
        loss_ += rl[b];
        if (rp[b] == lbl[b]) correct++;
    }
    loss_ /= B;
    accuracy_ = 100.0f * correct / B;

    // 梯度已在 logits DMA-BUF 中
    saved_for_backward_.clear();
    saved_for_backward_.push_back(logits);

    if (!fwd_cache_) {
        fwd_cache_ = Tensor::create({1}, DType::Float32);
    }
    fwd_cache_->f32()[0] = loss_;
    return {fwd_cache_};
}

std::vector<Tensor::Ptr> SoftmaxCrossEntropy::backward(const std::vector<Tensor::Ptr>& grad_outputs) {
    auto logits = saved_for_backward_[0];
    saved_for_backward_.clear();
    return {logits};
}

} // namespace nn
