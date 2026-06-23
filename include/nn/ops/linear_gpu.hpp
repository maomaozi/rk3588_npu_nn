#pragma once
/**
 * LinearGpu —— GPU CLBlast 全连接层（替代 NPU 路径）
 *
 * 与 Linear 功能等价，但使用 GPU CLBlast GEMM 替代 NPU。
 * 标准行主序布局，无需 native tiled packing。
 *
 * 前向: in[B][inf] × W[outf][inf]ᵀ + bias → out[B][outf]
 * 反向 dW: goᵀ[outf][B] × in[B][inf] → dW
 * 反向 db: reduce_db(go)
 * 反向 dX: go[B][outf] × W[outf][inf] → gi
 */
#include "nn/op.hpp"
#include "nn/clblast_gemm.hpp"

#include <memory>

namespace nn {

class LinearGpu : public Op {
    int in_features_, out_features_;
    bool bias_enabled_;
    bool use_relu_;

    // CLBlast GEMM 上下文（复用同一实例，temp buffer 共享）
    std::unique_ptr<ClBlastGemm> gemm_;
    Tensor::Ptr fwd_cache_;
    Tensor::Ptr bwd_cache_;
    Tensor::Ptr fwd_C_buf_;    // 前向 GEMM 输出 [B][outf] FP16
    Tensor::Ptr dw_C_buf_;     // dW GEMM 输出 [outf][inf] FP16
    Tensor::Ptr dx_C_buf_;     // dX GEMM 输出 [B][inf] FP16

public:
    LinearGpu(int in_features, int out_features, bool bias = true, bool relu = true);

    std::vector<Tensor::Ptr> forward(const std::vector<Tensor::Ptr>& inputs) override;
    std::vector<Tensor::Ptr> backward(const std::vector<Tensor::Ptr>& grad_outputs) override;
    std::vector<Tensor::Ptr> infer_output_shapes(const std::vector<Tensor::Ptr>& inputs) override {
        return {Tensor::create({inputs[0]->dim(0), out_features_}, DType::Float16)};
    }
    void optimizer_step(float lr, float momentum, float weight_decay) override;
    void adam_step(float lr, float beta1, float beta2, float eps,
                   float weight_decay, float bc1, float bc2) override;

    int in_features()  const { return in_features_; }
    int out_features() const { return out_features_; }
};

} // namespace nn
