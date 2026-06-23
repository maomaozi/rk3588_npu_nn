#pragma once
/**
 * MSELoss —— 均方误差损失
 *
 * inputs[0] = pred   [任意形状]
 * inputs[1] = target [同形状]
 * loss = mean((pred - target)^2)
 * 前向用 GPU 归约算标量 loss，同时把梯度 2(pred-target)/N 写入梯度缓存。
 * backward 直接返回该梯度（与 softmax_ce 风格一致）。
 */
#include "nn/op.hpp"
#include "nn/loss.hpp"

namespace nn {

class MSELoss : public Op, public Loss {
    float loss_ = 0.0f;
    Tensor::Ptr grad_cache_;   // 梯度，与 pred 同形状/同 dtype
    Tensor::Ptr partial_;      // [num_groups] f32 归约中间量
    Tensor::Ptr loss_out_;     // [1] f32 输出

public:
    MSELoss();

    float loss() const override { return loss_; }

    std::vector<Tensor::Ptr> forward(const std::vector<Tensor::Ptr>& inputs) override;
    std::vector<Tensor::Ptr> backward(const std::vector<Tensor::Ptr>& grad_outputs) override;
    std::vector<Tensor::Ptr> infer_output_shapes(const std::vector<Tensor::Ptr>&) override {
        return {Tensor::create({1}, DType::Float32)};
    }
};

} // namespace nn
