#pragma once
/**
 * Concat —— 沿指定 axis 拼接 N 个输入（多输入 / 多输出反向）
 * fwd: 逐输入 concat_slice 拷入输出对应偏移
 * bwd: 按各输入在 axis 上的尺寸把梯度切回，返回 N 个梯度
 */
#include "nn/op.hpp"

namespace nn {

class Concat : public Op {
    int axis_;
    std::vector<std::vector<int>> in_shapes_;  // 反向切分用
    Tensor::Ptr fwd_cache_;
    std::vector<Tensor::Ptr> bwd_caches_;

public:
    explicit Concat(int axis = 1);

    std::vector<Tensor::Ptr> forward(const std::vector<Tensor::Ptr>& inputs) override;
    std::vector<Tensor::Ptr> backward(const std::vector<Tensor::Ptr>& grad_outputs) override;
    std::vector<Tensor::Ptr> infer_output_shapes(const std::vector<Tensor::Ptr>& inputs) override;
};

} // namespace nn
