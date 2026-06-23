#pragma once
/**
 * 激活函数: Sigmoid / Tanh / LeakyReLU / GELU
 *
 * fwd: 逐元素 [GPU xxx_fwd 核]
 * bwd: 原地修改上游梯度 [GPU xxx_bwd 核]
 *   Sigmoid/Tanh 反向用前向**输出 y**（省一次 exp）；
 *   LeakyReLU/GELU 反向用前向**输入 x**。
 */
#include "nn/op.hpp"

namespace nn {

class Sigmoid : public Op {
    Tensor::Ptr fwd_cache_;
public:
    Sigmoid();
    std::vector<Tensor::Ptr> forward(const std::vector<Tensor::Ptr>& inputs) override;
    std::vector<Tensor::Ptr> backward(const std::vector<Tensor::Ptr>& grad_outputs) override;
    std::vector<Tensor::Ptr> infer_output_shapes(const std::vector<Tensor::Ptr>& in) override {
        return {Tensor::create(in[0]->shape(), in[0]->dtype())};
    }
};

class Tanh : public Op {
    Tensor::Ptr fwd_cache_;
public:
    Tanh();
    std::vector<Tensor::Ptr> forward(const std::vector<Tensor::Ptr>& inputs) override;
    std::vector<Tensor::Ptr> backward(const std::vector<Tensor::Ptr>& grad_outputs) override;
    std::vector<Tensor::Ptr> infer_output_shapes(const std::vector<Tensor::Ptr>& in) override {
        return {Tensor::create(in[0]->shape(), in[0]->dtype())};
    }
};

class LeakyReLU : public Op {
    float slope_;
    Tensor::Ptr fwd_cache_;
public:
    explicit LeakyReLU(float negative_slope = 0.01f);
    std::vector<Tensor::Ptr> forward(const std::vector<Tensor::Ptr>& inputs) override;
    std::vector<Tensor::Ptr> backward(const std::vector<Tensor::Ptr>& grad_outputs) override;
    std::vector<Tensor::Ptr> infer_output_shapes(const std::vector<Tensor::Ptr>& in) override {
        return {Tensor::create(in[0]->shape(), in[0]->dtype())};
    }
};

class GELU : public Op {
    Tensor::Ptr fwd_cache_;
public:
    GELU();
    std::vector<Tensor::Ptr> forward(const std::vector<Tensor::Ptr>& inputs) override;
    std::vector<Tensor::Ptr> backward(const std::vector<Tensor::Ptr>& grad_outputs) override;
    std::vector<Tensor::Ptr> infer_output_shapes(const std::vector<Tensor::Ptr>& in) override {
        return {Tensor::create(in[0]->shape(), in[0]->dtype())};
    }
};

} // namespace nn
