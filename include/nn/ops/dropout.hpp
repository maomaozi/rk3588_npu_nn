#pragma once
/**
 * Dropout —— 随机失活正则化
 *
 * 训练: 以概率 p 随机清零，剩余值 × 1/(1-p) 保持期望不变
 * 推理: 直通（不操作）
 */
#include "nn/op.hpp"

namespace nn {

class Dropout : public Op {
    float p_ = 0.5f;
    Tensor::Ptr mask_;       // 随机掩码 [0,1] float32
    Tensor::Ptr fwd_cache_;

public:
    Dropout(float p = 0.5f);

    std::vector<Tensor::Ptr> forward(const std::vector<Tensor::Ptr>& inputs) override;
    std::vector<Tensor::Ptr> backward(const std::vector<Tensor::Ptr>& grad_outputs) override;
    std::vector<Tensor::Ptr> infer_output_shapes(const std::vector<Tensor::Ptr>& inputs) override {
        return {Tensor::create(inputs[0]->shape(), inputs[0]->dtype())};
    }
};

} // namespace nn
