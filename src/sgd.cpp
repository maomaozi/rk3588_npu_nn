/**
 * SGD 实现 —— 调用各 Op 的 optimizer_step 虚方法
 * 端口自 cnn_train.cpp:546-555
 */
#include "nn/sgd.hpp"

namespace nn {

SGD::SGD(float lr, float momentum, float weight_decay)
    : lr_(lr), momentum_(momentum), weight_decay_(weight_decay) {}

void SGD::step(const std::vector<OpPtr>& ops) {
    for (auto& op : ops) {
        op->optimizer_step(lr_, momentum_, weight_decay_);
    }
}

void SGD::zero_grad(const std::vector<OpPtr>& ops) {
    for (auto& op : ops) {
        op->zero_grad();
    }
}

} // namespace nn
