#pragma once
/**
 * AvgPool2D —— 平均池化（任意 kernel/stride/pad，count_include_pad=true）
 * fwd: GPU avgpool 核，输出窗口均值（除数固定为 kh*kw）
 * bwd: GPU avgpool_bwd 核，梯度均匀回灌覆盖该像素的所有窗口
 */
#include "nn/op.hpp"

namespace nn {

class AvgPool2D : public Op {
    int kh_, kw_, sh_, sw_, ph_, pw_;
    Tensor::Ptr fwd_cache_;
    Tensor::Ptr bwd_cache_;

    void dims(const Tensor::Ptr& in, int& C, int& H, int& W) const {
        int nd = in->ndim();
        if (nd == 4)      { C = in->dim(0) * in->dim(1); H = in->dim(2); W = in->dim(3); }
        else if (nd == 3) { C = in->dim(0);              H = in->dim(1); W = in->dim(2); }
        else              { C = 1;                        H = in->dim(0); W = in->dim(1); }
    }

public:
    AvgPool2D(int kernel = 2, int stride = 2, int pad = 0);

    std::vector<Tensor::Ptr> forward(const std::vector<Tensor::Ptr>& inputs) override;
    std::vector<Tensor::Ptr> backward(const std::vector<Tensor::Ptr>& grad_outputs) override;
    std::vector<Tensor::Ptr> infer_output_shapes(const std::vector<Tensor::Ptr>& inputs) override {
        auto& in = inputs[0];
        int nd = in->ndim(), H, W;
        if (nd >= 4)      { H = in->dim(nd - 2); W = in->dim(nd - 1); }
        else if (nd == 3) { H = in->dim(1); W = in->dim(2); }
        else              { H = in->dim(0); W = in->dim(1); }
        std::vector<int> os = in->shape();
        os[os.size() - 2] = OH(H); os[os.size() - 1] = OW(W);
        return {Tensor::create(os, in->dtype())};
    }

    int OH(int H) const { return (H + 2 * ph_ - kh_) / sh_ + 1; }
    int OW(int W) const { return (W + 2 * pw_ - kw_) / sw_ + 1; }
};

} // namespace nn
