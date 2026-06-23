#pragma once
/**
 * Op 基类 —— 所有神经网络算子的抽象接口
 *
 * 每个算子:
 *   forward(inputs) → outputs    前向计算
 *   backward(grad_outputs) → grad_inputs  反向传播
 *
 * 算子可持有 params_/grad_params_/state_（可训练参数及优化器状态），
 *   SGD 优化器通过遍历 Op 的这些 vector 统一更新权重。
 */
#include "nn/tensor.hpp"

#include <vector>
#include <memory>
#include <string>

namespace nn {

class Op {
public:
    std::string name_;

    /// 可训练参数（权重、偏置等）
    std::vector<Tensor::Ptr> params_;

    /// 参数梯度（与 params_ 一一对应）
    std::vector<Tensor::Ptr> grad_params_;

    /// 优化器状态（SGD momentum 速度 / Adam 一阶矩 m，与 params_ 一一对应）
    std::vector<Tensor::Ptr> state_;

    /// 优化器第二状态（Adam 二阶矩 v，与 params_ 一一对应；SGD 不用，惰性分配）
    std::vector<Tensor::Ptr> state2_;

    /// fp32 主权重（混合精度：优化器在此累积更新，params_ 的 fp16 计算权重每步由它 cast 得到）
    /// 与 params_ 同形状/同布局；首次优化器步惰性初始化。
    std::vector<Tensor::Ptr> master_;

    /// 前向保存的张量，供反向使用
    /// 调用者应在每次 forward 前 clear，backward 后 clear
    std::vector<Tensor::Ptr> saved_for_backward_;

    virtual ~Op() = default;

    /// 前向计算
    /// @param inputs 输入张量列表
    /// @return 输出张量列表
    virtual std::vector<Tensor::Ptr> forward(
        const std::vector<Tensor::Ptr>& inputs) = 0;

    /// 反向传播
    /// @param grad_outputs 上游传来的梯度列表
    /// @return 输入梯度列表（与 forward inputs 一一对应）
    virtual std::vector<Tensor::Ptr> backward(
        const std::vector<Tensor::Ptr>& grad_outputs) = 0;

    /// 推断输出张量形状（纯 CPU，不启动 GPU 内核）
    /// 用于 Graph 惰性构建：add_op 阶段无需真正执行前向，仅创建正确形状的占位符
    /// 默认实现调用 forward() 取形状；各子类应 override 为 CPU-only 计算
    /// @param inputs 输入张量列表（仅使用 shape/dtype 信息）
    /// @return 输出占位符张量列表（正确形状，未初始化数据）
    virtual std::vector<Tensor::Ptr> infer_output_shapes(
        const std::vector<Tensor::Ptr>& inputs);

    /// 清零所有梯度
    virtual void zero_grad();

    /// SGD 优化器步进：更新权重、重建转置
    /// 每个 Op 子类实现自己的更新逻辑（GPU sgd_w / sgd_bias / wt_build）
    virtual void optimizer_step(float lr, float momentum, float weight_decay);

    /// Adam 优化器步进。bc1=1-β1^t, bc2=1-β2^t 由 Adam 按全局步数算好传入。
    /// 默认空实现（无参数算子）；含参算子 override，镜像各自 optimizer_step 的布局/转置逻辑。
    virtual void adam_step(float lr, float beta1, float beta2, float eps,
                           float weight_decay, float bc1, float bc2);

    /// 是否需要计算输入梯度 (dX)。
    /// Graph::build 对"所有输入均为外部"的节点 (如首层) 置 false，
    /// 这些节点的 dX 不会被任何上游消费，跳过可省去一次 NPU 往返 + pack/col2im。
    bool needs_input_grad_ = true;

    /// 权重被外部写入后（如 load_weights）重建派生量：转置权重 WT、pack 缓存失效等。
    /// 默认空实现；Linear/Conv2D 等 override。
    virtual void sync_derived_weights() {}

    /// 需随权重一同序列化、但非可训练参数的持久缓冲（如 BatchNorm 的 running_mean/var）。
    /// 默认无；BatchNorm2D override。保存/加载时按其原生 dtype 原样读写。
    virtual std::vector<Tensor::Ptr> persistent_buffers() { return {}; }

    /// 训练/评估模式
    bool training_ = true;
    virtual void train() { training_ = true; }
    virtual void eval()  { training_ = false; }

protected:
    /// 便捷方法：添加参数及对应梯度和状态
    void add_param(Tensor::Ptr param);

    /// 惰性分配 Adam 二阶矩 state2_（与 state_ 同形状/同布局，置零）。
    /// 含参算子在 adam_step 开头调用一次。
    void ensure_adam_state();

    /// 惰性分配 fp32 主权重 master_（与 params_ 同形状，从当前 fp16 权重 cast 初始化）。
    /// 含参算子在每次优化器步开头调用；首次建立，之后为空操作。
    void ensure_master();
};

using OpPtr = std::shared_ptr<Op>;

} // namespace nn
