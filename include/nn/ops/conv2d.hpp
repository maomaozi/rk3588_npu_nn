#pragma once
/**
 * Conv2D —— 2D 卷积
 *
 * 计算分解: im2col + NPU GEMM + scatter
 * 前向: GPU im2col→native B + NPU GEMM + GPU scatter(融ReLU)
 * 反向 dW: GPU gather(grad→native A) + im2col_t(native B) + NPU GEMM + dw_pack
 * 反向 dX: GPU packA(WT) + gatherB(grad→native B) + NPU GEMM + col2im
 *
 * 端口自 cnn_train.cpp:392-445
 */
#include "nn/op.hpp"
#include "nn/npu_gemm_zc.hpp"

#include <memory>

namespace nn {

class Conv2D : public Op {
    int in_channels_, out_channels_;
    int kh_, kw_, stride_, pad_;
    int Kdim_;  // = in_channels * kh * kw

    // NPU GEMM 上下文 (hash-based 懒初始化)
    struct NpuCtx {
        std::unique_ptr<NpuGemmZc> fwd, dw, dx;
        uint64_t fwd_key = 0, dw_key = 0, dx_key = 0;
    };
    std::unique_ptr<NpuCtx> npu_;

    // Pack 缓存: 仅 SGD 更新权重后才需重新 pack
    bool fwd_pack_valid_ = false;   // packA_nat(W) → fwd.dA
    bool dx_pack_valid_  = false;   // packA_nat(WT) → dx.dA

    // 权重转置 WT[Kdim][up(Co,32)] (GPU 常驻 DMA-BUF)
    Tensor::Ptr WT_;
    Tensor::Ptr fwd_cache_;
    Tensor::Ptr bwd_cache_;
    // kernel-index 解码表 [Kdim][3] = {c, r, kc}，供 im2col_t_nat 避免运行时整数除法。
    // 仅依赖 (Ci,kh,kw)，构造时填一次，GPU 只读。
    Tensor::Ptr ndec_;

public:
    /// @param in_c  输入通道数
    /// @param out_c 输出通道数
    /// @param k     卷积核大小 (方形)
    /// @param s     步长
    /// @param p     padding
    Conv2D(int in_c, int out_c, int k, int s = 1, int p = 0);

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
    void sync_derived_weights() override;

    // 供 SGD 使用的维度信息
    int in_channels()  const { return in_channels_; }
    int out_channels() const { return out_channels_; }
    int Kdim() const { return Kdim_; }
};

} // namespace nn
