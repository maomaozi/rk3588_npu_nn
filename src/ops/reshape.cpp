/**
 * Reshape 实现 —— 零拷贝元数据操作（对标 Flatten）
 */
#include "nn/ops/reshape.hpp"

#include <stdexcept>
#include <cstring>
#include <algorithm>

namespace nn {

Reshape::Reshape(std::vector<int> shape) : target_(std::move(shape)) {
    name_ = "reshape";
}

std::vector<int> Reshape::resolve(int numel) const {
    std::vector<int> out = target_;
    int infer = -1;
    long prod = 1;
    for (size_t i = 0; i < out.size(); i++) {
        if (out[i] == -1) {
            if (infer >= 0) throw std::runtime_error("Reshape: 最多允许一个 -1 维");
            infer = (int)i;
        } else {
            prod *= out[i];
        }
    }
    if (infer >= 0) {
        if (prod <= 0 || numel % prod != 0)
            throw std::runtime_error("Reshape: 无法从总数 " + std::to_string(numel) + " 推断 -1 维");
        out[infer] = (int)(numel / prod);
    } else if (prod != numel) {
        throw std::runtime_error("Reshape: 元素总数不匹配 (" + std::to_string(prod)
                                 + " vs " + std::to_string(numel) + ")");
    }
    return out;
}

std::vector<Tensor::Ptr> Reshape::forward(const std::vector<Tensor::Ptr>& inputs) {
    auto& in = inputs[0];
    auto shape = resolve(in->numel());

    Tensor::Ptr out;
    if (in->is_contiguous()) {
        out = std::make_shared<Tensor>(in->view(shape));        // 零拷贝视图
    } else {
        out = Tensor::create(shape, in->dtype());               // 非连续：拷贝
        memcpy(out->f16(), in->f16(), std::min(out->bytes(), in->bytes()));
    }

    saved_for_backward_.clear();
    saved_for_backward_.push_back(in);   // 保存原始形状
    return {out};
}

std::vector<Tensor::Ptr> Reshape::backward(const std::vector<Tensor::Ptr>& grad_outputs) {
    auto& go = grad_outputs[0];
    auto in = saved_for_backward_[0];

    Tensor::Ptr gi;
    if (go->is_contiguous() && go->numel() == in->numel()) {
        gi = std::make_shared<Tensor>(go->view(in->shape()));   // 零拷贝
    } else {
        gi = Tensor::create(in->shape(), go->dtype());
        memcpy(gi->f16(), go->f16(), std::min(go->bytes(), gi->bytes()));
    }

    saved_for_backward_.clear();
    return {gi};
}

} // namespace nn
