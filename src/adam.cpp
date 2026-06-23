/**
 * Adam 实现 —— 调用各 Op 的 adam_step 虚方法
 */
#include "nn/adam.hpp"

#include <cmath>

namespace nn {

Adam::Adam(float lr, float beta1, float beta2, float eps, float weight_decay)
    : lr_(lr), beta1_(beta1), beta2_(beta2), eps_(eps), weight_decay_(weight_decay) {}

void Adam::step(const std::vector<OpPtr>& ops) {
    t_++;
    float bc1 = 1.0f - std::pow(beta1_, (float)t_);   // 1 - β1^t
    float bc2 = 1.0f - std::pow(beta2_, (float)t_);   // 1 - β2^t
    for (auto& op : ops) {
        op->adam_step(lr_, beta1_, beta2_, eps_, weight_decay_, bc1, bc2);
    }
}

void Adam::zero_grad(const std::vector<OpPtr>& ops) {
    for (auto& op : ops) {
        op->zero_grad();
    }
}

} // namespace nn
