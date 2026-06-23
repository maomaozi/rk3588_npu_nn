/**
 * ClBlastGemm 实现 —— CLBlast FP16 GEMM 零拷贝封装
 * 使用 CLBlast C API (clblast_c.h) 以确保 FP16 类型兼容
 */
#include "nn/clblast_gemm.hpp"
#include "nn/device.hpp"

#ifdef NN_HAVE_CLBLAST
#include <clblast_c.h>
#include <clblast_half.h>
#endif

#include <cstring>
#include <iostream>

namespace nn {

ClBlastGemm::ClBlastGemm(ClBlastGemm&& other) noexcept
    : ok(other.ok), temp_dma_(std::move(other.temp_dma_)),
      temp_buffer_(other.temp_buffer_), temp_size_(other.temp_size_) {
    other.ok = false;
    other.temp_buffer_ = nullptr;
    other.temp_size_ = 0;
}

ClBlastGemm& ClBlastGemm::operator=(ClBlastGemm&& other) noexcept {
    if (this != &other) {
        destroy();
        ok = other.ok;
        temp_dma_ = std::move(other.temp_dma_);
        temp_buffer_ = other.temp_buffer_;
        temp_size_ = other.temp_size_;
        other.ok = false;
        other.temp_buffer_ = nullptr;
        other.temp_size_ = 0;
    }
    return *this;
}

bool ClBlastGemm::init() {
#ifdef NN_HAVE_CLBLAST
    if (ok) return true;
    auto& dev = Device::instance();
    if (!dev.gpu_ok()) return false;

    // 预热 CLBlast kernel cache (可能触发 auto-tune，首次调用较慢)
    static bool cache_warmed = false;
    if (!cache_warmed) {
        // CLBlastFillCache 可能在某些 Mali 驱动上不稳定，跳过预热
        // 首次 GEMM 调用时会自动完成 kernel 编译
        cache_warmed = true;
    }

    ok = true;
    return true;
#else
    std::cerr << "[ClBlastGemm] CLBlast not available\n";
    return false;
#endif
}

// 将 float alpha 转为 cl_half
static void set_half_scalar(cl_half* dst, float val) {
    *dst = FloatToHalf(val);  // from clblast_half.h (global namespace)
}

bool ClBlastGemm::run(bool transA, bool transB,
                       int M, int N, int K,
                       cl_mem A, int lda,
                       cl_mem B, int ldb,
                       cl_mem C, int ldc,
                       float alpha, float beta,
                       cl_event* event) {
#ifdef NN_HAVE_CLBLAST
    if (!ok) return false;
    auto& dev = Device::instance();

    auto clb_layout = CLBlastLayoutRowMajor;
    auto clb_transA = transA ? CLBlastTransposeYes : CLBlastTransposeNo;
    auto clb_transB = transB ? CLBlastTransposeYes : CLBlastTransposeNo;

    // 查询 temp buffer 大小
    size_t req_size = 0;
    auto cq = dev.queue();
    auto status = CLBlastHGemmTempBufferSize(
        clb_layout, clb_transA, clb_transB,
        (size_t)M, (size_t)N, (size_t)K,
        0, (size_t)lda, 0, (size_t)ldb, 0, (size_t)ldc,
        &cq, &req_size);

    if (status != CLBlastSuccess) return false;

    // 按需分配/扩展 temp buffer (DMA-BUF 背板, 避免 Mali clCreateBuffer 问题)
    if (req_size > temp_size_) {
        if (!temp_dma_.alloc(req_size)) return false;
        temp_buffer_ = temp_dma_.gpu();  // 懒导入 cl_mem
        if (!temp_buffer_) {
            temp_dma_.release();
            return false;
        }
        temp_size_ = req_size;
    }

    cl_half h_alpha, h_beta;
    set_half_scalar(&h_alpha, alpha);
    set_half_scalar(&h_beta, beta);

    status = CLBlastHgemm(
        clb_layout, clb_transA, clb_transB,
        (size_t)M, (size_t)N, (size_t)K,
        h_alpha,
        A, 0, (size_t)lda,
        B, 0, (size_t)ldb,
        h_beta,
        C, 0, (size_t)ldc,
        &cq, event);

    return status == CLBlastSuccess;
#else
    (void)transA; (void)transB; (void)M; (void)N; (void)K;
    (void)A; (void)lda; (void)B; (void)ldb; (void)C; (void)ldc;
    (void)alpha; (void)beta; (void)event;
    return false;
#endif
}

void ClBlastGemm::destroy() {
    temp_dma_.release();  // 释放 cl_mem + munmap + close(fd)
    temp_buffer_ = nullptr;
    temp_size_ = 0;
    ok = false;
}

} // namespace nn
