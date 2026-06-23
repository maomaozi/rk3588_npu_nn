#pragma once
/**
 * Flatten —— 展平操作（纯元数据，零拷贝视图）
 * fwd: 返回共享 DMA-BUF 的展平视图
 * bwd: 恢复形状
 */
#include "nn/op.hpp"

namespace nn {

class Flatten : public Op {
    int start_dim_ = 1;

public:
    Flatten(int start_dim = 1);

    std::vector<Tensor::Ptr> forward(const std::vector<Tensor::Ptr>& inputs) override;
    std::vector<Tensor::Ptr> backward(const std::vector<Tensor::Ptr>& grad_outputs) override;
};

} // namespace nn
