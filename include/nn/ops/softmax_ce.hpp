#pragma once
/**
 * SoftmaxCrossEntropy —— 损失函数
 *
 * 前向: GPU workgroup per row 计算 softmax + CE loss + 梯度 + 精度
 * 反向: 梯度已在前向中写入 logits，backward 直接返回
 *
 * inputs[0] = logits [B, C] (float16 DMA-BUF)
 * inputs[1] = labels [B] (int32 DMA-BUF)
 */
#include "nn/op.hpp"
#include "nn/loss.hpp"

namespace nn {

class SoftmaxCrossEntropy : public Op, public Loss {
    float loss_ = 0.0f;
    float accuracy_ = 0.0f;
    Tensor::Ptr fwd_cache_;
    Tensor::Ptr row_loss_;   // [B] float32 每行 CE loss
    Tensor::Ptr row_pred_;   // [B] int32 每行预测类别

public:
    SoftmaxCrossEntropy();

    float loss() const override { return loss_; }
    float accuracy() const { return accuracy_; }
    std::vector<MetricVal> metrics() const override { return {{"acc", accuracy_}}; }

    std::vector<Tensor::Ptr> forward(const std::vector<Tensor::Ptr>& inputs) override;
    std::vector<Tensor::Ptr> backward(const std::vector<Tensor::Ptr>& grad_outputs) override;
    std::vector<Tensor::Ptr> infer_output_shapes(const std::vector<Tensor::Ptr>& inputs) override {
        return {Tensor::create({1}, DType::Float32)};
    }
};

} // namespace nn
