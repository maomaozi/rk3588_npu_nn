#pragma once
/**
 * BatchNorm2D —— 批归一化 (通道级)
 *
 * 前向: GPU 归约 mean/var → 标准化 → gamma*hat + beta
 * 反向: GPU 计算 dgamma/dbeta/dx
 */
#include "nn/op.hpp"

namespace nn {

class BatchNorm2D : public Op {
    int channels_;
    float eps_ = 1e-5f;
    float momentum_ = 0.1f;

    // running_mean / running_var 用于推理
    Tensor::Ptr running_mean_;
    Tensor::Ptr running_var_;
    Tensor::Ptr fwd_cache_;

    // 前向中间结果 (saved for backward)
    // 各通道 mean, var, inv_std, x_hat 保存在临时 GPU buffer 中

public:
    BatchNorm2D(int channels, float eps = 1e-5f, float momentum = 0.1f);

    std::vector<Tensor::Ptr> forward(const std::vector<Tensor::Ptr>& inputs) override;
    std::vector<Tensor::Ptr> backward(const std::vector<Tensor::Ptr>& grad_outputs) override;
    std::vector<Tensor::Ptr> infer_output_shapes(const std::vector<Tensor::Ptr>& inputs) override {
        return {Tensor::create(inputs[0]->shape(), inputs[0]->dtype())};
    }
    void optimizer_step(float lr, float momentum, float weight_decay) override;
    void adam_step(float lr, float beta1, float beta2, float eps,
                   float weight_decay, float bc1, float bc2) override;

    // running_mean/var 随权重一同保存，保证加载后推理(eval)正确
    std::vector<Tensor::Ptr> persistent_buffers() override {
        std::vector<Tensor::Ptr> out;
        if (running_mean_) out.push_back(running_mean_);
        if (running_var_)  out.push_back(running_var_);
        return out;
    }
};

} // namespace nn
