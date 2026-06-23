/**
 * Op 基类实现
 */
#include "nn/op.hpp"

#include <cstring>

namespace nn {

void Op::zero_grad() {
    for (auto& g : grad_params_) {
        if (g && g->has_buf()) {
            memset(g->f32(), 0, g->bytes());
        }
    }
}

void Op::add_param(Tensor::Ptr param) {
    // 梯度: 与参数同形状、同大小，但 dtype=Float32
    auto grad = Tensor::create(param->shape(), DType::Float32);
    memset(grad->f32(), 0, grad->bytes());

    // 动量状态: 同梯度形状
    auto st = Tensor::create(param->shape(), DType::Float32);
    memset(st->f32(), 0, st->bytes());

    params_.push_back(param);
    grad_params_.push_back(grad);
    state_.push_back(st);
}

void Op::optimizer_step(float lr, float momentum, float weight_decay) {
    // 默认空实现：无参数算子不需要更新
}

std::vector<Tensor::Ptr> Op::infer_output_shapes(
    const std::vector<Tensor::Ptr>& inputs) {
    // 默认回退：调用 forward() 获取形状（会启动 GPU 内核）
    // 各子类应 override 为纯 CPU 计算
    return forward(inputs);
}

} // namespace nn
