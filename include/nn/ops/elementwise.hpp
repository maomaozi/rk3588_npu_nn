#pragma once
/**
 * 逐元素算子: Add, Mul
 * fwd: out = a + b  (或 a * b)   [GPU: add_fwd / mul_fwd 核]
 * bwd: 梯度直传给两个输入
 */
#include "nn/op.hpp"

namespace nn {

class Add : public Op {
    Tensor::Ptr fwd_cache_;
public:
    Add();

    std::vector<Tensor::Ptr> forward(const std::vector<Tensor::Ptr>& inputs) override;
    std::vector<Tensor::Ptr> backward(const std::vector<Tensor::Ptr>& grad_outputs) override;
    std::vector<Tensor::Ptr> infer_output_shapes(const std::vector<Tensor::Ptr>& inputs) override {
        return {Tensor::create(inputs[0]->shape(), inputs[0]->dtype())};
    }
};

class Mul : public Op {
    Tensor::Ptr fwd_cache_;
public:
    Mul();

    std::vector<Tensor::Ptr> forward(const std::vector<Tensor::Ptr>& inputs) override;
    std::vector<Tensor::Ptr> backward(const std::vector<Tensor::Ptr>& grad_outputs) override;
    std::vector<Tensor::Ptr> infer_output_shapes(const std::vector<Tensor::Ptr>& inputs) override {
        return {Tensor::create(inputs[0]->shape(), inputs[0]->dtype())};
    }
};

} // namespace nn
