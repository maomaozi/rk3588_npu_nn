#pragma once
/**
 * Conv2dGpu —— GPU CLBlast 2D 卷积（替代 NPU 路径）
 *
 * 与 Conv2D 功能等价，但使用 GPU CLBlast GEMM 替代 NPU。
 * 标准 im2col + CLBlast GEMM + view，无需 native tiled packing。
 *
 * 前向: im2col_std → CLBlast GEMM → view
 * 反向 dW: go_viewᵀ × col → dW (CLBlast)
 * 反向 dX: go_view × W → col2im (CLBlast + col2im_std)
 */
#include "nn/op.hpp"
#include "nn/clblast_gemm.hpp"

#include <memory>

namespace nn {

class Conv2dGpu : public Op {
    int in_channels_, out_channels_;
    int kh_, kw_, stride_, pad_;
    int Kdim_;  // = in_channels * kh * kw

    // CLBlast GEMM 上下文（复用同一实例）
    std::unique_ptr<ClBlastGemm> gemm_;
    Tensor::Ptr fwd_cache_;
    Tensor::Ptr bwd_cache_;

    // 中间缓冲区（复用）
    Tensor::Ptr col_buf_;    // [Nt][Kdim] FP16 im2col 输出
    Tensor::Ptr C_buf_;      // [Nt][out_c] FP16 GEMM 输出
    Tensor::Ptr dwC_buf_;    // [out_c][Kdim] FP16 dW GEMM 输出
    Tensor::Ptr dxC_buf_;    // [Nt][Kdim] FP16 dX GEMM 输出

public:
    Conv2dGpu(int in_c, int out_c, int k, int s = 1, int p = 0);

    int OH(int H) const { return (H + 2 * pad_ - kh_) / stride_ + 1; }
    int OW(int W) const { return (W + 2 * pad_ - kw_) / stride_ + 1; }

    std::vector<Tensor::Ptr> forward(const std::vector<Tensor::Ptr>& inputs) override;
    std::vector<Tensor::Ptr> backward(const std::vector<Tensor::Ptr>& grad_outputs) override;
    std::vector<Tensor::Ptr> infer_output_shapes(const std::vector<Tensor::Ptr>& inputs) override {
        auto& in = inputs[0];
        return {Tensor::create({in->dim(0), out_channels_, OH(in->dim(2)), OW(in->dim(3))}, DType::Float16)};
    }
    void optimizer_step(float lr, float momentum, float weight_decay) override;
    void adam_step(float lr, float beta1, float beta2, float eps,
                   float weight_decay, float bc1, float bc2) override;

    int in_channels()  const { return in_channels_; }
    int out_channels() const { return out_channels_; }
    int Kdim() const { return Kdim_; }
};

} // namespace nn
