/**
 * SoftmaxCrossEntropy 实现
 * CPU 读回 logits → softmax/CE，写回梯度（唯一边界：GPU→CPU→GPU）
 * 端口自 cnn_train.cpp:515-529
 */
#include "nn/ops/softmax_ce.hpp"
#include "nn/device.hpp"

#include <cmath>
#include <vector>

namespace nn {

SoftmaxCrossEntropy::SoftmaxCrossEntropy() {
    name_ = "softmax_ce";
}

std::vector<Tensor::Ptr> SoftmaxCrossEntropy::forward(const std::vector<Tensor::Ptr>& inputs) {
    auto logits = inputs[0];  // [B, C] float16
    auto labels = inputs[1];  // [B] int32

    int B = logits->dim(0);
    int C = logits->dim(1);

    // clFinish: 等 GPU 写完 logits 再 CPU 读
    Device::instance().finish();

    auto* lgt = logits->f16();
    auto* lbl = labels->i32();

    // 转换为 float 计算
    std::vector<float> fl(B * C);
    for (int i = 0; i < B * C; i++) fl[i] = (float)lgt[i];

    // Softmax + CrossEntropy
    loss_ = 0;
    int correct = 0;
    for (int b = 0; b < B; b++) {
        float mx = -1e30f;
        for (int j = 0; j < C; j++) mx = std::max(mx, fl[b * C + j]);

        float sum = 0;
        for (int j = 0; j < C; j++) {
            float v = std::exp(fl[b * C + j] - mx);
            fl[b * C + j] = v;
            sum += v;
        }
        for (int j = 0; j < C; j++) fl[b * C + j] /= sum;

        loss_ += -std::log(std::max(fl[b * C + lbl[b]], 1e-7f));

        int pred = 0;
        float mp = -1;
        for (int j = 0; j < C; j++)
            if (fl[b * C + j] > mp) { mp = fl[b * C + j]; pred = j; }
        if (pred == lbl[b]) correct++;
    }
    loss_ /= B;
    accuracy_ = 100.0f * correct / B;

    // 梯度: (softmax_output - one_hot) / B, 写回 logits DMA-BUF
    for (int b = 0; b < B; b++)
        for (int j = 0; j < C; j++)
            lgt[b * C + j] = (float16)((fl[b * C + j] - (j == lbl[b] ? 1.0f : 0.0f)) / B);

    // 保存 logits (梯度已在其 DMA-BUF 内)，供 backward 返回
    saved_for_backward_.clear();
    saved_for_backward_.push_back(logits);

    if (!fwd_cache_) {
        fwd_cache_ = Tensor::create({1}, DType::Float32);
    }
    fwd_cache_->f32()[0] = loss_;
    return {fwd_cache_};
}

std::vector<Tensor::Ptr> SoftmaxCrossEntropy::backward(const std::vector<Tensor::Ptr>& grad_outputs) {
    // 梯度已在前向中写入 logits DMA-BUF
    // 返回 logits 作为第一个输入的梯度（labels 不需要梯度）
    auto logits = saved_for_backward_[0];
    saved_for_backward_.clear();
    return {logits};
}

} // namespace nn
