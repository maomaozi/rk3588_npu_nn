#pragma once
/**
 * NpuGemmZc —— NPU 矩阵乘法零拷贝封装
 *
 * 端口自 cnn_train.cpp:61-104
 * - 持有 A/B/C 三块 DMA-BUF，通过 fd 绑定到 NPU
 * - 支持 Native 和 NORM 两种布局模式
 * - Hash-based 懒初始化：形状变化时自动重建 NPU 上下文
 *
 * Native 布局（RK3588 FP16→FP32）:
 *   A(M×K) → (K/8, M, 8):   dA[(k/8·M + i)·8 + k%8] = A[i][k]
 *   B(K×N) → (N/16,K/32,16,32): dB[((n/16·K/32 + k/32)·16 + n%16)·32 + k%32]
 *   C(M×N) → (N/4, M, 4):   C[i][n] = Cnat[(n/4·M + i)·4 + n%4]
 */
#include "nn/dma_buf.hpp"

#include <cstdint>

#ifdef NN_HAVE_RKNN
extern "C" {
#include "rknn_matmul_api.h"
}
#endif

namespace nn {

// 对齐工具
inline int up(int x, int a) { return (x + a - 1) & ~(a - 1); }

class NpuGemmZc {
public:
    bool ok = false;
    bool nat = false;       // 是否使用 native 布局
    int M_pad = 0;          // M (不补齐)
    int K_pad = 0;          // up(K, 32)
    int N_pad = 0;          // up(N, 16)

    DmaBuf dA, dB, dC;      // 三块 DMA-BUF（native 布局）

#ifdef NN_HAVE_RKNN
    const rknn_matmul_io_attr& attr() const { return attr_; }
#else
    // 无 NPU 时的占位
    struct DummyAttr { int A_size = 0, B_size = 0, C_size = 0; };
    const DummyAttr& attr() const { return dummy_attr_; }
    DummyAttr dummy_attr_;
#endif

    /// 初始化 NPU matmul 上下文
    /// @param M 行数 (不补齐)
    /// @param K 内维 (补齐到 up(K,32))
    /// @param N 列数 (补齐到 up(N,16))
    /// @param native 是否使用 native 布局（推荐 true）
    bool init(int M, int K, int N, bool native = true);

    /// 写 A 矩阵 (标准行主序) → dA
    void wA(const float16* src, int rows, int cols, int ld);

    /// 写 B 矩阵 (标准行主序) → dB
    void wB(const float16* src, int rows, int cols, int ld);

    /// 获取 C 矩阵 float32 指针
    float* C_ptr();

    /// 设置 GPU 写完成事件 (由 pack 内核调用者设置)
    /// run() 将等待这些事件而不是调用 clFinish
    void set_write_events(cl_event a, cl_event b);

    /// 执行 NPU GEMM: C = A * B
    /// 内部: 等待 GPU 写事件 → mem_sync → matmul_run → mem_sync
    int run();

    /// 显式销毁 NPU 上下文
    void destroy();

    /// Hash key：用于判断形状是否变化，决定是否需要重建
    uint64_t hash_key() const;
    static uint64_t make_key(int M, int K, int N);

    ~NpuGemmZc();

    // Move-only
    NpuGemmZc() = default;
    NpuGemmZc(NpuGemmZc&& other) noexcept;
    NpuGemmZc& operator=(NpuGemmZc&& other) noexcept;
    NpuGemmZc(const NpuGemmZc&) = delete;
    NpuGemmZc& operator=(const NpuGemmZc&) = delete;

private:
#ifdef NN_HAVE_RKNN
    rknn_matmul_ctx ctx_ = 0;
    rknn_matmul_info info_{};
    rknn_matmul_io_attr attr_{};
    rknn_tensor_mem* memA_ = nullptr;
    rknn_tensor_mem* memB_ = nullptr;
    rknn_tensor_mem* memC_ = nullptr;
#endif
    // GPU 写完成事件 (替代 clFinish)
    cl_event evt_a_ = nullptr;
    cl_event evt_b_ = nullptr;

    void clear_events();
};

} // namespace nn
