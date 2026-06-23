#pragma once
/**
 * SoftmaxCrossEntropy —— 损失函数
 *
 * 前向: CPU 读回 logits → softmax → cross-entropy → CPU 写回梯度到 logits DMA-BUF
 * 反向: 梯度已在前向中写入 logits，backward 直接返回
 *
 * inputs[0] = logits [B, C] (float16 DMA-BUF)
 * inputs[1] = labels [B] (int, 需从 CPU 传入，或 int32 DMA-BUF)
 *
 * 端口自 cnn_train.cpp:515-529
 */
#include "nn/op.hpp"

namespace nn {

class SoftmaxCrossEntropy : public Op {
    float loss_ = 0.0f;
    float accuracy_ = 0.0f;
    Tensor::Ptr fwd_cache_;

public:
    SoftmaxCrossEntropy();

    float loss() const { return loss_; }
    float accuracy() const { return accuracy_; }

    std::vector<Tensor::Ptr> forward(const std::vector<Tensor::Ptr>& inputs) override;
    std::vector<Tensor::Ptr> backward(const std::vector<Tensor::Ptr>& grad_outputs) override;
    std::vector<Tensor::Ptr> infer_output_shapes(const std::vector<Tensor::Ptr>& inputs) override {
        return {Tensor::create({1}, DType::Float32)};
    }
};

} // namespace nn
