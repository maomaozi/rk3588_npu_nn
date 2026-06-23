#pragma once
/**
 * MaxPool2D —— 2×2 最大池化 (stride=2, padding=0)
 * fwd: GPU pool 核, 输出池化结果 + argmax 索引
 * bwd: GPU pool_bwd 核, 根据 argmax 散射梯度
 */
#include "nn/op.hpp"

namespace nn {

class MaxPool2D : public Op {
    int kh_ = 2, kw_ = 2;
    int stride_ = 2, pad_ = 0;

public:
    MaxPool2D(int kernel = 2, int stride = 2, int pad = 0);

    std::vector<Tensor::Ptr> forward(const std::vector<Tensor::Ptr>& inputs) override;
    std::vector<Tensor::Ptr> backward(const std::vector<Tensor::Ptr>& grad_outputs) override;

    int OH(int H) const { return (H + 2 * pad_ - kh_) / stride_ + 1; }
    int OW(int W) const { return (W + 2 * pad_ - kw_) / stride_ + 1; }
};

} // namespace nn
