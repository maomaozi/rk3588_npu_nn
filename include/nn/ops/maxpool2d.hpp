#pragma once
/**
 * MaxPool2D —— 2×2 最大池化 (stride=2, padding=0)
 * fwd: GPU pool 核, 输出池化结果 + argmax 索引
 * bwd: GPU pool_bwd 核, 根据 argmax 散射梯度
 */
#include "nn/op.hpp"

namespace nn {

class MaxPool2D : public Op {
    int kh_ = 2, kw_ = 2;
    int stride_ = 2, pad_ = 0;
    Tensor::Ptr fwd_cache_;
    Tensor::Ptr bwd_cache_;
    Tensor::Ptr am_cache_;   // argmax 索引缓存，避免每次 forward 重新分配 DMA-BUF

public:
    MaxPool2D(int kernel = 2, int stride = 2, int pad = 0);

    std::vector<Tensor::Ptr> forward(const std::vector<Tensor::Ptr>& inputs) override;
    std::vector<Tensor::Ptr> backward(const std::vector<Tensor::Ptr>& grad_outputs) override;
    std::vector<Tensor::Ptr> infer_output_shapes(const std::vector<Tensor::Ptr>& inputs) override {
        auto& in = inputs[0];
        int nd = in->ndim(), H, W;
        if (nd >= 4)      { H = in->dim(nd-2); W = in->dim(nd-1); }
        else if (nd == 3) { H = in->dim(1); W = in->dim(2); }
        else              { H = in->dim(0); W = in->dim(1); }
        int oh = OH(H), ow = OW(W);
        std::vector<int> os = in->shape();
        os[os.size()-2] = oh; os[os.size()-1] = ow;
        return {Tensor::create(os, in->dtype())};
    }

    int OH(int H) const { return (H + 2 * pad_ - kh_) / stride_ + 1; }
    int OW(int W) const { return (W + 2 * pad_ - kw_) / stride_ + 1; }
};

} // namespace nn
