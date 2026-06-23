#pragma once
/**
 * Linear / 全连接层
 *
 * 前向: input[B×inf] · WT[inf×outf] + bias → output[B×outf]
 *   GPU packA_nat(in) + packB_nat(WT) + NPU GEMM + GPU bias_act_nat
 * 反向:
 *   dW: GPU transposeA_nat(go) + packB_nat(in) + NPU GEMM + GPU dw_pack_nat
 *   db: GPU reduce_db(go)
 *   dX: GPU packA_nat(go) + packB_nat(W) + NPU GEMM + GPU unpack_nat
 *
 * 端口自 cnn_train.cpp:447-487
 */
#include "nn/op.hpp"
#include "nn/npu_gemm_zc.hpp"

#include <memory>

namespace nn {

class Linear : public Op {
    int in_features_, out_features_;
    bool bias_enabled_;
    bool use_relu_;   // 前向是否接 ReLU

    // NPU GEMM 上下文 (hash-based 懒初始化)
    struct NpuCtx {
        std::unique_ptr<NpuGemmZc> fwd, dw, dx;
        uint64_t fwd_key = 0, dw_key = 0, dx_key = 0;
    };
    std::unique_ptr<NpuCtx> npu_;

    // Pack 缓存: 仅 SGD 更新权重后才需重新 pack
    bool fwd_pack_valid_ = false;   // packB_nat(WT) → fwd.dB
    bool dx_pack_valid_  = false;   // packB_nat(W) → dx.dB

    // 权重转置 (GPU 常驻 DMA-BUF)
    Tensor::Ptr WT_;
    Tensor::Ptr fwd_cache_;
    Tensor::Ptr bwd_cache_;

public:
    Linear(int in_features, int out_features, bool bias = true, bool relu = true);

    std::vector<Tensor::Ptr> forward(const std::vector<Tensor::Ptr>& inputs) override;
    std::vector<Tensor::Ptr> backward(const std::vector<Tensor::Ptr>& grad_outputs) override;
    std::vector<Tensor::Ptr> infer_output_shapes(const std::vector<Tensor::Ptr>& inputs) override {
        return {Tensor::create({inputs[0]->dim(0), out_features_}, DType::Float16)};
    }
    void optimizer_step(float lr, float momentum, float weight_decay) override;
    void adam_step(float lr, float beta1, float beta2, float eps,
                   float weight_decay, float bc1, float bc2) override;
    void sync_derived_weights() override;

    // 供 SGD 使用的维度信息
    int in_features()  const { return in_features_; }
    int out_features() const { return out_features_; }
    int Kdim() const { return in_features_; }
};

} // namespace nn
