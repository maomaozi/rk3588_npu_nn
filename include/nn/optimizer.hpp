#pragma once
/**
 * Optimizer —— 优化器抽象基类
 *
 * Adam / SGD 继承本类，对外提供统一的 step / zero_grad 接口（均遍历每个 Op 的
 * params_ / grad_params_ / state_ ... 在 GPU 上原地更新 DMA-BUF 驻留权重）。
 *
 * 上层驱动器（如 Trainer）只需持有 Optimizer&，即可与具体优化器解耦：
 * 每步一次虚调用，位于 GPU 内核之外，开销可忽略；逐元素更新仍在各算子的
 * optimizer_step / adam_step 内以 GPU 内核完成，无额外运行时开销。
 *
 * 扩展新优化器：继承 Optimizer 并实现 step / zero_grad 即可。
 */
#include "nn/op.hpp"

#include <vector>

namespace nn {

class Optimizer {
public:
    virtual ~Optimizer() = default;

    /// 更新所有 Op 的可训练参数。
    virtual void step(const std::vector<OpPtr>& ops) = 0;

    /// 清零所有梯度。
    virtual void zero_grad(const std::vector<OpPtr>& ops) = 0;
};

} // namespace nn
