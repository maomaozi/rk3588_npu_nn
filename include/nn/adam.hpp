#pragma once
/**
 * Adam 优化器 —— 全部在 GPU 上原地更新 DMA-BUF 驻留权重
 *
 * 与 SGD 平级：遍历每个 Op 的 params_/grad_params_/state_(一阶矩 m)/state2_(二阶矩 v)，
 * 调用 op->adam_step()，由各算子用 GPU adam_wt_fuse / adam_w / adam_bias 核更新。
 * 偏置校正 bc1=1-β1^t、bc2=1-β2^t 按全局步数 t 在 step() 内计算后传入。
 *
 * 权重衰减以 L2 方式并入梯度 (g = dW + wd·W)，与框架 SGD 行为一致。
 */
#include "nn/op.hpp"
#include "nn/optimizer.hpp"

#include <vector>

namespace nn {

class Adam : public Optimizer {
    float lr_;
    float beta1_;
    float beta2_;
    float eps_;
    float weight_decay_;
    int   t_ = 0;   // 全局步数（从 1 开始计入偏置校正）

public:
    Adam(float lr = 1e-3f, float beta1 = 0.9f, float beta2 = 0.999f,
         float eps = 1e-8f, float weight_decay = 0.0f);

    /// 更新所有 Op 的可训练参数（自增步数 t 并计算偏置校正）
    void step(const std::vector<OpPtr>& ops) override;

    /// 清零所有梯度
    void zero_grad(const std::vector<OpPtr>& ops) override;

    /// 当前步数
    int step_count() const { return t_; }
};

} // namespace nn
