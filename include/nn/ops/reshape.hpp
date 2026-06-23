#pragma once
/**
 * Reshape —— 重塑形状（纯元数据，零拷贝视图）
 * 支持目标形状中含一个 -1 自动推断维（PyTorch 约定）。
 * fwd: 连续输入返回共享 DMA-BUF 的新形状视图；非连续走拷贝。
 * bwd: 将梯度视图回输入原始形状。
 */
#include "nn/op.hpp"

namespace nn {

class Reshape : public Op {
    std::vector<int> target_;   // 目标形状，可含一个 -1

public:
    explicit Reshape(std::vector<int> shape);

    std::vector<Tensor::Ptr> forward(const std::vector<Tensor::Ptr>& inputs) override;
    std::vector<Tensor::Ptr> backward(const std::vector<Tensor::Ptr>& grad_outputs) override;
    std::vector<Tensor::Ptr> infer_output_shapes(const std::vector<Tensor::Ptr>& inputs) override {
        return {Tensor::create(resolve(inputs[0]->numel()), inputs[0]->dtype())};
    }

private:
    std::vector<int> resolve(int numel) const;   // 解析 -1，校验元素总数
};

} // namespace nn
