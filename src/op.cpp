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

void Op::ensure_adam_state() {
    if (state2_.size() == state_.size()) return;
    state2_.clear();
    for (auto& s : state_) {
        // v 与 m(state_) 同形状/同布局，置零
        auto v = Tensor::create(s->shape(), DType::Float32);
        memset(v->f32(), 0, v->bytes());
        state2_.push_back(v);
    }
}

void Op::adam_step(float lr, float beta1, float beta2, float eps,
                   float weight_decay, float bc1, float bc2) {
    // 默认空实现：无参数算子不需要更新
}

void Op::ensure_master() {
    if (master_.size() == params_.size()) return;
    master_.clear();
    for (auto& p : params_) {
        auto m = Tensor::create(p->shape(), DType::Float32);
        // 从当前 fp16 权重 cast 初始化（调用时机在优化器步开头，GPU 已 idle，host 可读）
        int n = p->numel();
        auto* src = p->f16();
        auto* dst = m->f32();
        for (int k = 0; k < n; k++) dst[k] = (float)src[k];
        master_.push_back(m);
    }
}

std::vector<Tensor::Ptr> Op::infer_output_shapes(
    const std::vector<Tensor::Ptr>& inputs) {
    // 默认回退：调用 forward() 获取形状（会启动 GPU 内核）
    // 各子类应 override 为纯 CPU 计算
    return forward(inputs);
}

} // namespace nn
