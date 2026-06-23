#pragma once
/**
 * CrossEntropy —— 接受**概率**输入的交叉熵损失（NLL 风格）
 *
 * inputs[0] = probs  [B, C] 概率（已 softmax，各行非负，建议和为 1）
 * inputs[1] = labels [B]    int32 类别
 * loss = mean_b( -log(probs[b, label_b]) )
 * 梯度: grad[b, label] = -1/(B·probs[b,label])，其余 0。
 * (若需 logits→softmax 融合，请用 SoftmaxCrossEntropy。)
 */
#include "nn/op.hpp"
#include "nn/loss.hpp"

namespace nn {

class CrossEntropy : public Op, public Loss {
    float loss_ = 0.0f;
    float accuracy_ = 0.0f;
    Tensor::Ptr grad_cache_;   // [B, C] 梯度
    Tensor::Ptr row_loss_;     // [B] f32
    Tensor::Ptr row_pred_;     // [B] i32 argmax
    Tensor::Ptr loss_out_;     // [1] f32

public:
    CrossEntropy();

    float loss() const override { return loss_; }
    float accuracy() const { return accuracy_; }
    std::vector<MetricVal> metrics() const override { return {{"acc", accuracy_}}; }

    std::vector<Tensor::Ptr> forward(const std::vector<Tensor::Ptr>& inputs) override;
    std::vector<Tensor::Ptr> backward(const std::vector<Tensor::Ptr>& grad_outputs) override;
    std::vector<Tensor::Ptr> infer_output_shapes(const std::vector<Tensor::Ptr>&) override {
        return {Tensor::create({1}, DType::Float32)};
    }
};

} // namespace nn
