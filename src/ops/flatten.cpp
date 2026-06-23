/**
 * Flatten 实现 —— 零拷贝元数据操作
 */
#include "nn/ops/flatten.hpp"
#include <cstring>

namespace nn {

Flatten::Flatten(int start_dim) : start_dim_(start_dim) {
    name_ = "flatten";
}

std::vector<Tensor::Ptr> Flatten::forward(const std::vector<Tensor::Ptr>& inputs) {
    auto& in = inputs[0];
    auto flat = std::make_shared<Tensor>(in->flatten(start_dim_));

    saved_for_backward_.clear();
    saved_for_backward_.push_back(in);  // 保存原始形状
    return {flat};
}

std::vector<Tensor::Ptr> Flatten::backward(const std::vector<Tensor::Ptr>& grad_outputs) {
    auto& go = grad_outputs[0];
    auto in = saved_for_backward_[0];

    // 将展平梯度恢复为原始输入形状
    Tensor::Ptr gi;
    if (go->is_contiguous() && go->numel() == in->numel()) {
        // 零拷贝：创建用原始形状解释梯度数据的视图
        gi = std::make_shared<Tensor>(go->view(in->shape()));
    } else {
        // 拷贝路径
        gi = Tensor::create(in->shape(), go->dtype());
        size_t sz = std::min(go->bytes(), gi->bytes());
        memcpy(gi->f16(), go->f16(), sz);
    }

    saved_for_backward_.clear();
    return {gi};
}

} // namespace nn
