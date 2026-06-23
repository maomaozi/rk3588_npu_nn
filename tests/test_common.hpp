#pragma once
/**
 * 测试公共设施
 * - CPU 参考实现（用于验证算子正确性）
 * - 近似比较工具
 * - 简单测试宏
 */
#include "nn/tensor.hpp"
#include "nn/dma_buf.hpp"

#include <cmath>
#include <vector>
#include <cstring>
#include <iostream>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>

// ═══════════════════════════════════════════════════════
// 测试宏
// ═══════════════════════════════════════════════════════

static int _tests_passed = 0;
static int _tests_failed = 0;
static int _tests_skipped = 0;

#define CHECK(cond) \
    do { if (!(cond)) throw std::runtime_error(std::string("CHECK failed: ") + #cond); } while(0)

#define CHECK_EQ(a, b) \
    do { if ((a) != (b)) throw std::runtime_error("CHECK_EQ failed: " + std::to_string(a) + " vs " + std::to_string(b)); } while(0)

#define CHECK_CLOSE(a, b, tol) \
    do { if (std::fabs((float)(a) - (float)(b)) > (float)(tol)) { \
        throw std::runtime_error("CHECK_CLOSE failed: " + std::to_string(a) + " vs " + std::to_string(b)); \
    }} while(0)

#define SKIP(msg) \
    do { _tests_skipped++; std::cout << "SKIP (" << msg << ")\n"; return; } while(0)

#define RUN_TEST(fn, label) \
    do { \
        std::cout << "  [" << label << "] "; \
        try { fn(); _tests_passed++; std::cout << "OK\n"; } \
        catch (const std::exception& e) { _tests_failed++; std::cout << "FAIL: " << e.what() << "\n"; } \
        catch (...) { _tests_failed++; std::cout << "FAIL (unknown)\n"; } \
    } while(0)

// ═══════════════════════════════════════════════════════
// 近似比较
// ═══════════════════════════════════════════════════════

namespace nn {
namespace test {

inline float to_float(float16 v) {
#if defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC)
    return static_cast<float>(v);
#else
    return 0;
#endif
}

inline bool approx_eq(float a, float b, float rel_tol = 1e-4f, float abs_tol = 1e-6f) {
    return std::fabs(a - b) <= abs_tol + rel_tol * std::max(std::fabs(a), std::fabs(b));
}

/// 比较两个 Tensor 所有元素
inline bool tensor_allclose(const Tensor& expected, const Tensor& actual,
                             float rel_tol = 1e-3f, float abs_tol = 1e-5f) {
    if (expected.shape() != actual.shape()) return false;
    int n = expected.numel();
    if (n == 0) return true;

    if (expected.dtype() == DType::Float32 && actual.dtype() == DType::Float32) {
        auto* a = expected.f32(); auto* b = actual.f32();
        for (int i = 0; i < n; i++)
            if (!approx_eq(a[i], b[i], rel_tol, abs_tol)) return false;
        return true;
    }
    if (expected.dtype() == DType::Int32 && actual.dtype() == DType::Int32) {
        auto* a = expected.i32(); auto* b = actual.i32();
        for (int i = 0; i < n; i++)
            if (a[i] != b[i]) return false;
        return true;
    }
    auto* a = expected.f16(); auto* b = actual.f16();
    for (int i = 0; i < n; i++) {
        float fa = to_float(a[i]), fb = to_float(b[i]);
        if (!approx_eq(fa, fb, rel_tol, abs_tol * 10)) return false;
    }
    return true;
}

// ═══════════════════════════════════════════════════════
// CPU 参考实现
// ═══════════════════════════════════════════════════════
namespace cpu_ref {

inline void relu_fwd(const float* in, float* out, int n) {
    for (int i = 0; i < n; i++) out[i] = in[i] > 0 ? in[i] : 0;
}
inline void relu_bwd(const float* act, const float* grad, float* out, int n) {
    for (int i = 0; i < n; i++) out[i] = act[i] > 0 ? grad[i] : 0;
}

inline void maxpool2d_fwd(const float* in, float* out, int* argmax, int C, int H, int W) {
    int OH = H / 2, OW = W / 2;
    for (int c=0;c<C;c++) for (int oh=0;oh<OH;oh++) for (int ow=0;ow<OW;ow++) {
        float mx=-1e30f; int mi=0;
        for (int r=0;r<2;r++) for (int kc=0;kc<2;kc++) {
            float v=in[(c*H+oh*2+r)*W+ow*2+kc];
            if(v>mx){mx=v;mi=r*2+kc;}
        }
        int idx=(c*OH+oh)*OW+ow; out[idx]=mx; argmax[idx]=mi;
    }
}

inline void maxpool2d_bwd(const float* go, const int* argmax, float* gi, int C, int H, int W) {
    int OH=H/2,OW=W/2; memset(gi,0,C*H*W*sizeof(float));
    for (int c=0;c<C;c++) for (int oh=0;oh<OH;oh++) for (int ow=0;ow<OW;ow++) {
        int idx=(c*OH+oh)*OW+ow, pos=argmax[idx];
        int r=pos/2,kc=pos%2; gi[(c*H+oh*2+r)*W+ow*2+kc]=go[idx];
    }
}

} // namespace cpu_ref
} // namespace test
} // namespace nn
