#pragma once
/**
 * Flatten —— 展平操作（纯元数据，零拷贝视图）
 * fwd: 返回共享 DMA-BUF 的展平视图
 * bwd: 恢复形状
 */
#include "nn/op.hpp"

namespace nn {

class Flatten : public Op {
    int start_dim_ = 1;

public:
    Flatten(int start_dim = 1);

    std::vector<Tensor::Ptr> forward(const std::vector<Tensor::Ptr>& inputs) override;
    std::vector<Tensor::Ptr> backward(const std::vector<Tensor::Ptr>& grad_outputs) override;
    std::vector<Tensor::Ptr> infer_output_shapes(const std::vector<Tensor::Ptr>& inputs) override {
        auto& in = inputs[0];
        int nd = in->ndim(), sd = start_dim_ < 0 ? nd + start_dim_ : start_dim_;
        if (sd >= nd) sd = nd - 1;
        std::vector<int> os;
        for (int i = 0; i < sd; i++) os.push_back(in->dim(i));
        int flat = 1;
        for (int i = sd; i < nd; i++) flat *= in->dim(i);
        os.push_back(flat);
        return {Tensor::create(os, in->dtype())};
    }
};

} // namespace nn
