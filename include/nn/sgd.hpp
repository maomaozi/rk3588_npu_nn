#pragma once
/**
 * SGD 优化器 —— 全部在 GPU 上原地更新 DMA-BUF 驻留权重
 *
 * 端口自 cnn_train.cpp:546-555
 * 对每个 Op 的 params_/grad_params_/state_ 执行 GPU sgd_w/sgd_bias 核
 * 然后重建 WT（wt_build 核）
 */
#include "nn/op.hpp"
#include "nn/optimizer.hpp"

#include <vector>

namespace nn {

class SGD : public Optimizer {
    float lr_;
    float momentum_;
    float weight_decay_;

public:
    SGD(float lr, float momentum = 0.9f, float weight_decay = 1e-4f);

    /// 更新所有 Op 的可训练参数
    void step(const std::vector<OpPtr>& ops) override;

    /// 清零所有梯度
    void zero_grad(const std::vector<OpPtr>& ops) override;
};

} // namespace nn
