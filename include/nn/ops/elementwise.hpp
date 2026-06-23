#pragma once
/**
 * 逐元素算子: Add, Mul
 * fwd: out = a + b  (或 a * b)   [GPU: add_fwd / mul_fwd 核]
 * bwd: 梯度直传给两个输入
 */
#include "nn/op.hpp"

namespace nn {

class Add : public Op {
public:
    Add();

    std::vector<Tensor::Ptr> forward(const std::vector<Tensor::Ptr>& inputs) override;
    std::vector<Tensor::Ptr> backward(const std::vector<Tensor::Ptr>& grad_outputs) override;
};

class Mul : public Op {
public:
    Mul();

    std::vector<Tensor::Ptr> forward(const std::vector<Tensor::Ptr>& inputs) override;
    std::vector<Tensor::Ptr> backward(const std::vector<Tensor::Ptr>& grad_outputs) override;
};

} // namespace nn
