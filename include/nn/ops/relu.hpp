#pragma once
/**
 * ReLU 激活函数
 * fwd: out = max(0, in)       [GPU: relu_fwd 核]
 * bwd: grad_in = grad_out if in>0 else 0   [GPU: relu_bwd 核]
 */
#include "nn/op.hpp"

namespace nn {

class ReLU : public Op {
public:
    ReLU();

    std::vector<Tensor::Ptr> forward(const std::vector<Tensor::Ptr>& inputs) override;
    std::vector<Tensor::Ptr> backward(const std::vector<Tensor::Ptr>& grad_outputs) override;
};

} // namespace nn
