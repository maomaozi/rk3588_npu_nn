/**
 * Device 单例实现 —— OpenCL GPU 上下文 + NPU 上下文管理
 *
 * 端口自 cnn_train.cpp:106-286
 * 内嵌全部 GPU 内核源码，运行时编译所有内核。
 */
#include "nn/device.hpp"
#include "nn/dma_buf.hpp"
#include "nn/tensor.hpp"
#include "nn/npu_gemm_zc.hpp"

#include <iostream>
#include <vector>
#include <cstring>

#ifdef NN_HAVE_CLBLAST
#include <clblast.h>
#endif

namespace nn {

// ═══════════════════════════════════════════════════════════════
// 内嵌 GPU 内核源码
// 端口自 cnn_train.cpp:140-264，新增 relu_fwd, add, batchnorm, dropout 系列
// ═══════════════════════════════════════════════════════════════

static constexpr const char* GPU_KERNEL_SRC = R"CLC(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// ──── 激活函数 ────

// half8 向量化: 每线程处理 8 元素 (Mali-G610 128-bit 访存); 尾部 (N%8) 标量补齐。
// launch 为 ceil(N/8) 线程。
__kernel void relu_fwd(__global const half* in, __global half* out, int N) {
    int i = get_global_id(0);
    int base = i * 8;
    if (base >= N) return;
    if (base + 8 <= N) {
        half8 v = vload8(i, in);
        vstore8(fmax(v, (half8)(0.0h)), i, out);
    } else {
        for (int j = base; j < N; j++) {
            float v = (float)in[j];
            out[j] = (half)(v < 0.0f ? 0.0f : v);
        }
    }
}

__kernel void relu_bwd(__global const half* act, __global half* g, int N) {
    int i = get_global_id(0);
    int base = i * 8;
    if (base >= N) return;
    if (base + 8 <= N) {
        half8 a = vload8(i, act);
        half8 gg = vload8(i, g);
        // act<=0 处梯度置零 (select: cond?b:a 按元素 MSB)
        gg = select(gg, (half8)(0.0h), a <= (half8)(0.0h));
        vstore8(gg, i, g);
    } else {
        for (int j = base; j < N; j++)
            if (act[j] <= (half)0) g[j] = (half)0;
    }
}

// ──── 池化 ────

__kernel void pool(__global const half* in, __global half* out,
                   __global int* am, int C, int H, int W, int OH, int OW) {
    int ow = get_global_id(0), oh = get_global_id(1), c = get_global_id(2);
    if (c >= C || oh >= OH || ow >= OW) return;
    float mx = -1e30f; int mi = 0;
    for (int r = 0; r < 2; r++)
        for (int kc = 0; kc < 2; kc++) {
            float v = (float)in[(c * H + oh * 2 + r) * W + ow * 2 + kc];
            if (v > mx) { mx = v; mi = r * 2 + kc; }
        }
    out[(c * OH + oh) * OW + ow] = (half)mx;
    am[(c * OH + oh) * OW + ow] = mi;
}

__kernel void pool_bwd(__global const half* go, __global const int* am,
                       __global half* gi, int C, int H, int W, int OH, int OW) {
    int w = get_global_id(0), h = get_global_id(1), c = get_global_id(2);
    if (c >= C || h >= H || w >= W) return;
    int oh = h / 2, ow = w / 2, pos = (h % 2) * 2 + (w % 2);
    half v = 0;
    if (oh < OH && ow < OW && am[(c * OH + oh) * OW + ow] == pos)
        v = go[(c * OH + oh) * OW + ow];
    gi[(c * H + h) * W + w] = v;
}

// ──── 逐元素运算 ────

// half8 向量化 (launch ceil(N/8)); float 中间值匹配标量精度，尾部标量补齐。
__kernel void add_fwd(__global const half* a, __global const half* b,
                      __global half* out, int N) {
    int i = get_global_id(0);
    int base = i * 8;
    if (base >= N) return;
    if (base + 8 <= N) {
        float8 va = convert_float8(vload8(i, a));
        float8 vb = convert_float8(vload8(i, b));
        vstore8(convert_half8(va + vb), i, out);
    } else {
        for (int j = base; j < N; j++)
            out[j] = (half)((float)a[j] + (float)b[j]);
    }
}

__kernel void mul_fwd(__global const half* a, __global const half* b,
                      __global half* out, int N) {
    int i = get_global_id(0);
    int base = i * 8;
    if (base >= N) return;
    if (base + 8 <= N) {
        float8 va = convert_float8(vload8(i, a));
        float8 vb = convert_float8(vload8(i, b));
        vstore8(convert_half8(va * vb), i, out);
    } else {
        for (int j = base; j < N; j++)
            out[j] = (half)((float)a[j] * (float)b[j]);
    }
}

// ──── 通用数据搬运 ────

// 跨步拷贝 + 零填充
__kernel void pack(__global const half* src, __global half* dst,
                   int totRows, int ds, int vr, int vc, int ss) {
    int c = get_global_id(0), r = get_global_id(1);
    if (r >= totRows || c >= ds) return;
    dst[r * ds + c] = (r < vr && c < vc) ? src[r * ss + c] : (half)0;
}

// bias 梯度: db[o] += sum_b go[b * outf + o]
__kernel void reduce_db(__global const half* go, __global float* db,
                        int B, int outf) {
    int o = get_global_id(0);
    if (o >= outf) return;
    float s = 0;
    for (int b = 0; b < B; b++) s += (float)go[b * outf + o];
    db[o] += s;
}

// ──── Dropout ────
// mask: float 值 ∈ [0,1], > scale 则保留，否则置零 (inverted dropout)
// half8 向量化 (launch ceil(N/8)); mask 为 float8。
__kernel void dropout_fwd(__global const half* in, __global half* out,
                          __global const float* mask, int N, float scale) {
    int i = get_global_id(0);
    int base = i * 8;
    if (base >= N) return;
    float inv = 1.0f / (1.0f - scale);
    if (base + 8 <= N) {
        float8 v = convert_float8(vload8(i, in));
        float8 m = vload8(i, mask);
        float8 r = select((float8)(0.0f), v * inv, m > (float8)scale);
        vstore8(convert_half8(r), i, out);
    } else {
        for (int j = base; j < N; j++)
            out[j] = (half)(mask[j] > scale ? (float)in[j] * inv : 0.0f);
    }
}

__kernel void dropout_bwd(__global const half* grad_out,
                          __global half* grad_in,
                          __global const float* mask, int N, float scale) {
    int i = get_global_id(0);
    int base = i * 8;
    if (base >= N) return;
    float inv = 1.0f / (1.0f - scale);
    if (base + 8 <= N) {
        float8 v = convert_float8(vload8(i, grad_out));
        float8 m = vload8(i, mask);
        float8 r = select((float8)(0.0f), v * inv, m > (float8)scale);
        vstore8(convert_half8(r), i, grad_in);
    } else {
        for (int j = base; j < N; j++)
            grad_in[j] = (half)(mask[j] > scale ? (float)grad_out[j] * inv : 0.0f);
    }
}

// ──── Batch Normalization (通道级) ────
// 输入布局: [N][C][H][W], 沿 N/H/W 归约
// 工作组大小 (Mali-G610 最优值, 经 profiling 调优)
#define BN_WG_SIZE 128

// 并行归约 mean: C 个工作组的树形归约
__kernel void bn_reduce_mean(__global const half* in,
                             __global float* out_mean,
                             int C, int NHW) {
    int c = get_group_id(0);
    int tid = get_local_id(0);
    int gs = get_local_size(0);
    if (c >= C) return;

    __local float lmem[BN_WG_SIZE];

    float sum = 0;
    int base = c * NHW;
    for (int j = tid; j < NHW; j += gs)
        sum += (float)in[base + j];

    lmem[tid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int s = gs / 2; s > 0; s >>= 1) {
        if (tid < s) lmem[tid] += lmem[tid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (tid == 0)
        out_mean[c] = lmem[0] / (float)NHW;
}

// 并行归约 var: C 个工作组的树形归约
__kernel void bn_reduce_var(__global const half* in,
                            __global const float* mean,
                            __global float* out_var,
                            int C, int NHW) {
    int c = get_group_id(0);
    int tid = get_local_id(0);
    int gs = get_local_size(0);
    if (c >= C) return;

    __local float lmem[BN_WG_SIZE];

    float m = mean[c];
    float sum_sq = 0;
    int base = c * NHW;
    for (int j = tid; j < NHW; j += gs)
        sum_sq += ((float)in[base + j] - m) * ((float)in[base + j] - m);

    lmem[tid] = sum_sq;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int s = gs / 2; s > 0; s >>= 1) {
        if (tid < s) lmem[tid] += lmem[tid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (tid == 0)
        out_var[c] = lmem[0] / (float)NHW;
}

__kernel void bn_fwd(__global const half* in, __global half* out,
                     __global const float* mean, __global const float* var,
                     __global const half* gamma, __global const half* beta,
                     int C, int NHW, float eps) {
    int i = get_global_id(0);
    if (i >= C * NHW) return;
    int c = i / NHW;
    float x_hat = ((float)in[i] - mean[c]) / sqrt(var[c] + eps);
    out[i] = (half)(x_hat * (float)gamma[c] + (float)beta[c]);
}

// 并行反向: C 个工作组, 组内树形归约 sum_dg/sum_dg_xh 后计算 grad_in
__kernel void bn_bwd(__global const half* grad_out, __global const half* in,
                     __global half* grad_in,
                     __global float* dgamma, __global float* dbeta,
                     __global const float* mean, __global const float* var,
                     __global const half* gamma,
                     int C, int NHW, float eps) {
    int c = get_group_id(0);
    int tid = get_local_id(0);
    int gs = get_local_size(0);
    if (c >= C) return;

    __local float lsum_dg[BN_WG_SIZE];
    __local float lsum_dg_xh[BN_WG_SIZE];
    __local float lmean_c, linv_std, lgamma_c;

    // 线程 0 加载通道级参数到 local memory
    if (tid == 0) {
        lmean_c = mean[c];
        linv_std = 1.0f / sqrt(var[c] + eps);
        lgamma_c = (float)gamma[c];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float m = lmean_c, inv_std = linv_std, g = lgamma_c;
    float my_dg = 0, my_dg_xh = 0;
    int base = c * NHW;
    for (int j = tid; j < NHW; j += gs) {
        float x_hat = ((float)in[base + j] - m) * inv_std;
        float dout = (float)grad_out[base + j];
        my_dg += dout;
        my_dg_xh += dout * x_hat;
    }

    lsum_dg[tid] = my_dg;
    lsum_dg_xh[tid] = my_dg_xh;
    barrier(CLK_LOCAL_MEM_FENCE);

    // 树形归约 sum_dg 和 sum_dg_xh
    for (int s = gs / 2; s > 0; s >>= 1) {
        if (tid < s) {
            lsum_dg[tid] += lsum_dg[tid + s];
            lsum_dg_xh[tid] += lsum_dg_xh[tid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float sum_dg = lsum_dg[0];
    float sum_dg_xh = lsum_dg_xh[0];

    // 累加 dgamma/dbeta
    if (tid == 0) {
        dgamma[c] += sum_dg_xh;
        dbeta[c] += sum_dg;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 计算 grad_in
    float factor = g * inv_std;
    float inv_NHW = 1.0f / (float)NHW;
    for (int j = tid; j < NHW; j += gs) {
        float x_hat = ((float)in[base + j] - m) * inv_std;
        float dout = (float)grad_out[base + j];
        grad_in[base + j] = (half)(factor * (dout - (sum_dg + x_hat * sum_dg_xh) * inv_NHW));
    }
}

// ──── SGD / 权重维护 ────

// 权重以 fp32 主副本(master)为准, 计算权重 W(fp16) 每步由 master cast 得到。
// master 与 W 同布局(同 Wstride padding), 故索引同为 wi。
__kernel void sgd_w(__global half* W, __global float* dW, __global float* vW,
                    __global float* master,
                    int rows, int cols, int Wstride,
                    float lr, float mom, float wd) {
    int i = get_global_id(0);
    if (i >= rows * cols) return;
    int r = i / cols, c = i % cols, wi = r * Wstride + c;
    float w = master[wi];
    float g = dW[i] + wd * w;
    float v = mom * vW[i] + g;
    vW[i] = v;
    float nw = w - lr * v;
    master[wi] = nw;
    W[wi] = (half)nw;
    dW[i] = 0;
}

__kernel void sgd_bias(__global half* b, __global float* db,
                       __global float* vb, __global float* master,
                       int n, float lr, float mom) {
    int o = get_global_id(0);
    if (o >= n) return;
    float v = mom * vb[o] + db[o];
    vb[o] = v;
    float nw = master[o] - lr * v;
    master[o] = nw;
    b[o] = (half)nw;
    db[o] = 0;
}

// 融合 sgd_w + wt_build: 更新 master + 计算权重 W + 转置 WT
__kernel void sgd_wt_fuse(__global half* W, __global float* dW, __global float* vW,
                           __global float* master, __global half* WT,
                           int rows, int cols, int Wstride, int WTstride,
                           float lr, float mom, float wd) {
    int c = get_global_id(0), r = get_global_id(1);
    if (r >= rows || c >= cols) return;
    int idx = r * cols + c;
    int wi = r * Wstride + c;

    float w = master[wi];
    float g = dW[idx] + wd * w;
    float v = mom * vW[idx] + g;
    vW[idx] = v;
    float nw = w - lr * v;
    master[wi] = nw;
    half new_w = (half)nw;
    W[wi] = new_w;
    dW[idx] = 0;
    WT[c * WTstride + r] = new_w;
}

__kernel void wt_build(__global const half* W, __global half* WT,
                       int rows, int cols, int Wstride, int WTstride) {
    int c = get_global_id(0), r = get_global_id(1);
    if (r >= rows || c >= cols) return;
    WT[c * WTstride + r] = W[r * Wstride + c];
}

// ──── NPU Native 布局内核 ────
// 参考: README_NPU_GPU.md §4.2

// A[M][Kl] -> native A(Kl/8, M, 8)
__kernel void packA_nat(__global const half* src, __global half* dA,
                        int M, int Kl, int Kv, int ss) {
    int k = get_global_id(0), i = get_global_id(1);
    if (i >= M || k >= Kl) return;
    half v = (k < Kv) ? src[i * ss + k] : (half)0;
    int kk = k / 8, k8 = k % 8;
    dA[(kk * M + i) * 8 + k8] = v;
}

// im2col 直接产出 native B (Nl/16, Kl/32, 16, 32)
// im2col 直接产出 native B (Nl/16, Kl/32, 16, 32)
__kernel void im2col_nat(__global const half* img, __global half* dB,
    int B, int Ci, int Hi, int Wi, int kh, int kw, int s, int p,
    int OH, int OW, int Kdim, int Nt, int Kl, int Nl, int K32) {
    int k = get_global_id(0), n = get_global_id(1);
    if (k >= Kl || n >= Nl) return;
    half v = 0;
    if (k < Kdim && n < Nt) {
        int ow = n % OW, t = n / OW, oh = t % OH, b = t / OH;
        int c = k / (kh * kw), r = (k / kw) % kh, kc = k % kw;
        int hi = oh * s - p + r, wi = ow * s - p + kc;
        if (hi >= 0 && hi < Hi && wi >= 0 && wi < Wi)
            v = img[((b * Ci + c) * Hi + hi) * Wi + wi];
    }
    int ni = n / 16, n16 = n % 16, ki = k / 32, k32 = k % 32;
    dB[((ni * K32 + ki) * 16 + n16) * 32 + k32] = v;
}

// native C (Nl/4, Co, 4) float -> scatter+relu 到 act[B*Co][OH][OW]
__kernel void scatter_nat(__global const float* C, __global half* act,
                          int B, int Co, int OH, int OW) {
    int sp = get_global_id(0), boc = get_global_id(1);
    if (boc >= B * Co || sp >= OH * OW) return;
    int oc = boc % Co, b = boc / Co, oh = sp / OW, ow = sp % OW;
    int n = (b * OH + oh) * OW + ow;
    int nj = n / 4, n4 = n % 4;
    float v = C[(nj * Co + oc) * 4 + n4];
    act[boc * OH * OW + sp] = (half)(v < 0.0f ? 0.0f : v);
}

// go[B*Co][OH][OW] -> native A (Kl/8, Co, 8)  [conv dW 用]
__kernel void gather_nat(__global const half* go, __global half* dA,
                         int B, int Co, int OH, int OW, int Kl) {
    int k = get_global_id(0), oc = get_global_id(1);
    if (oc >= Co || k >= Kl) return;
    int Nt = B * OH * OW;
    half v = 0;
    if (k < Nt) {
        int ow = k % OW, t = k / OW, oh = t % OH, b = t / OH;
        v = go[((b * Co + oc) * OH + oh) * OW + ow];
    }
    int kk = k / 8, k8 = k % 8;
    dA[(kk * Co + oc) * 8 + k8] = v;
}

// im2col 转置直接产出 native B（含 T 段拆分，K>8192）
// 优化: 闭式 segStart (消除 per-thread 循环) + kernel-index 解码表 ndec[n]={c,r,kc}
//       (消除 c/r/kc 运行时整数除法) + SEG/32/16 用 2 的幂移位。
// 调用方 launch (Nt, Kdim) 仅有效线程；[Nt,Kl)/[Kdim,Nl) 填充区由 NpuGemmZc::init 预置零保持。
__kernel void im2col_t_nat(__global const half* img, __global half* dB,
    __global const int* ndec,
    int B, int Ci, int Hi, int Wi, int s, int p,
    int OH, int OW, int Nt, int Kl, int Nl) {
    int k = get_global_id(0), n = get_global_id(1);
    if (k >= Nt || n >= Nl) return;
    int ow = k % OW, t = k / OW, oh = t % OH, b = t / OH;
    int c = ndec[n * 3], r = ndec[n * 3 + 1], kc = ndec[n * 3 + 2];
    int hi = oh * s - p + r, wi = ow * s - p + kc;
    half v = 0;
    if (hi >= 0 && hi < Hi && wi >= 0 && wi < Wi)
        v = img[((b * Ci + c) * Hi + hi) * Wi + wi];
    int seg = k >> 13, kl = k & 8191;                  // SEG = 8192 = 2^13
    int segKt = min(8192, Kl - (seg << 13)) >> 5;      // segKlen / 32
    long segStart = (long)seg * Nl * 8192;             // 闭式: 完整前序段长度恒为 SEG
    int ki = kl >> 5, k32 = kl & 31, ni = n >> 4, n16 = n & 15;
    dB[segStart + ((long)(ni * segKt + ki) * 16 + n16) * 32 + k32] = v;
}

// native C (Nl/4, Co, 4) -> dW[Co][Kdim] +=
__kernel void dw_pack_nat(__global const float* C, __global float* dW,
                          int Co, int Kdim) {
    int kk = get_global_id(0), oc = get_global_id(1);
    if (oc >= Co || kk >= Kdim) return;
    int nj = kk / 4, n4 = kk % 4;
    dW[oc * Kdim + kk] += C[(nj * Co + oc) * 4 + n4];
}

// 通用 NORM[K][ss] -> native B (Nl/16, Kl/32, 16, 32), K<=8192
__kernel void packB_nat(__global const half* src, __global half* dB,
                        int K, int N, int Kl, int Nl, int ss) {
    int k = get_global_id(0), n = get_global_id(1);
    if (k >= Kl || n >= Nl) return;
    half v = (k < K && n < N) ? src[k * ss + n] : (half)0;
    int K32 = Kl / 32, ni = n / 16, n16 = n % 16, ki = k / 32, k32 = k % 32;
    dB[((ni * K32 + ki) * 16 + n16) * 32 + k32] = v;
}

// go[B*Co][OH][OW] -> native B (Nl/16, Kl/32, 16, 32)  [conv dX 用]
__kernel void gatherB_nat(__global const half* go, __global half* dB,
                          int B, int Co, int OH, int OW, int Kl, int Nl) {
    int k = get_global_id(0), n = get_global_id(1);
    if (k >= Kl || n >= Nl) return;
    int Nt = B * OH * OW;
    half v = 0;
    if (k < Co && n < Nt) {
        int ow = n % OW, t = n / OW, oh = t % OH, b = t / OH;
        v = go[((b * Co + k) * OH + oh) * OW + ow];
    }
    int K32 = Kl / 32, ni = n / 16, n16 = n % 16, ki = k / 32, k32 = k % 32;
    dB[((ni * K32 + ki) * 16 + n16) * 32 + k32] = v;
}

// go[B][outf] -> native A (Kl/8, M=outf, 8) 转置 [FC dW 用]
__kernel void transposeA_nat(__global const half* go, __global half* dA,
                             int M, int K, int Kl) {
    int k = get_global_id(0), m = get_global_id(1);
    if (m >= M || k >= Kl) return;
    half v = (k < K) ? go[k * M + m] : (half)0;
    int kk = k / 8, k8 = k % 8;
    dA[(kk * M + m) * 8 + k8] = v;
}

// native C (Nl/4, M=B, 4) -> out[b*outf+o] = f(C+bias)  [FC 前向]
__kernel void bias_act_nat(__global const float* C, __global const half* bias,
                           __global half* out, int B, int outf, int act) {
    int o = get_global_id(0), b = get_global_id(1);
    if (b >= B || o >= outf) return;
    int nj = o / 4, n4 = o % 4;
    float v = C[(nj * B + b) * 4 + n4] + (float)bias[o];
    out[b * outf + o] = (half)(act && v < 0.0f ? 0.0f : v);
}

// native C (Nl/4, M=B, 4) -> gi[b*inf+i]  [FC dX 用]
__kernel void unpack_nat(__global const float* C, __global half* gi,
                         int B, int inf) {
    int i = get_global_id(0), b = get_global_id(1);
    if (b >= B || i >= inf) return;
    int nj = i / 4, n4 = i % 4;
    gi[b * inf + i] = (half)C[(nj * B + b) * 4 + n4];
}

// native C (Nl/4, M=Kdim, 4) -> col2im -> gi[B*Ci][Hi][Wi]  [conv dX 用]
__kernel void col2im_nat(__global const float* C, __global half* gi,
                         int B, int Ci, int Hi, int Wi,
                         int kh, int kw, int s, int p,
                         int OH, int OW, int Kdim) {
    int wi = get_global_id(0), hi = get_global_id(1), bc = get_global_id(2);
    if (bc >= B * Ci || hi >= Hi || wi >= Wi) return;
    int c = bc % Ci, b = bc / Ci;
    float acc = 0;
    for (int r = 0; r < kh; r++) {
        int on = hi + p - r;
        if (on % s) continue;
        int oh = on / s;
        if (oh < 0 || oh >= OH) continue;
        for (int kc = 0; kc < kw; kc++) {
            int om = wi + p - kc;
            if (om % s) continue;
            int ow = om / s;
            if (ow < 0 || ow >= OW) continue;
            int kk = (c * kh + r) * kw + kc;
            int n = (b * OH + oh) * OW + ow;
            int nj = n / 4, n4 = n % 4;
            acc += C[(nj * Kdim + kk) * 4 + n4];
        }
    }
    gi[((b * Ci + c) * Hi + hi) * Wi + wi] = (half)acc;
}

// ──── Softmax + CrossEntropy (GPU, workgroup per row) ────
// 前向: 计算 softmax, CE loss, 精度, 并将梯度原地写入 logits
#define SCE_WG_SIZE 128

__kernel void softmax_ce_fwd(__global half* logits,       // [B, C] in/out: 输入 logits, 输出梯度
                              __global float* row_loss,    // [B] 每行 CE loss
                              __global int* row_pred,      // [B] 每行预测类别
                              __global const int* labels,  // [B] 真实标签
                              int B, int C) {
    int b = get_group_id(0);
    int tid = get_local_id(0);
    int gs = get_local_size(0);
    if (b >= B) return;

    __local float lmax_val[SCE_WG_SIZE];
    __local int   lmax_idx[SCE_WG_SIZE];
    __local float lsum[SCE_WG_SIZE];
    __local int   llabel;

    if (tid == 0) llabel = labels[b];
    barrier(CLK_LOCAL_MEM_FENCE);
    int label = llabel;

    // Step 1: 找每行最大值及 argmax
    float mx = -1e30f;
    int argmax = -1;
    for (int j = tid; j < C; j += gs) {
        float v = (float)logits[b * C + j];
        if (v > mx) { mx = v; argmax = j; }
    }
    lmax_val[tid] = mx;
    lmax_idx[tid] = argmax;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int s = gs / 2; s > 0; s >>= 1) {
        if (tid < s && lmax_val[tid + s] > lmax_val[tid]) {
            lmax_val[tid] = lmax_val[tid + s];
            lmax_idx[tid] = lmax_idx[tid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    mx = lmax_val[0];
    if (tid == 0) row_pred[b] = lmax_idx[0];

    // Step 2: exp 并求和
    float my_sum = 0;
    for (int j = tid; j < C; j += gs) {
        float v = exp((float)logits[b * C + j] - mx);
        my_sum += v;
    }
    lsum[tid] = my_sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int s = gs / 2; s > 0; s >>= 1) {
        if (tid < s) lsum[tid] += lsum[tid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float sum = lsum[0];
    float inv_sum = 1.0f / fmax(sum, 1e-7f);
    float inv_B = 1.0f / (float)B;

    // Step 3: softmax prob → CE loss (线程 0 读取 label 概率)
    if (tid == 0) {
        float lp = (label >= 0 && label < C)
            ? exp((float)logits[b * C + label] - mx) * inv_sum
            : 0.0f;
        row_loss[b] = -log(fmax(lp, 1e-7f));
    }

    // Step 4: 原地写梯度 (softmax - onehot) / B
    for (int j = tid; j < C; j += gs) {
        float prob = exp((float)logits[b * C + j] - mx) * inv_sum;
        logits[b * C + j] = (half)((prob - (float)(j == label ? 1 : 0)) * inv_B);
    }
}

// ──── 小矩阵 GPU 直算（跳过 NPU 开销）────

// 简单 GPU matmul: out = in[B][K] * W[K][N] + bias[N], 可选 ReLU
__kernel void linear_fwd_direct(__global const half* in,  // [B][K]
                                 __global const half* W,   // [N][Kp], Kp=up(K,32)
                                 __global const half* bias, // [N] or null
                                 __global half* out,        // [B][N]
                                 int B, int K, int N, int Kstride, int act) {
    int n = get_global_id(0), b = get_global_id(1);
    if (b >= B || n >= N) return;
    float sum = bias ? (float)bias[n] : 0.0f;
    for (int k = 0; k < K; k++)
        sum += (float)in[b * K + k] * (float)W[n * Kstride + k];
    out[b * N + n] = (half)(act && sum < 0.0f ? 0.0f : sum);
}

// 简单 GPU matmul 反向 dX: gi = go[B][N] * WT[N][K]
__kernel void linear_bwd_dx_direct(__global const half* go,  // [B][N]
                                    __global const half* W,   // [N][Kp]
                                    __global half* gi,        // [B][K]
                                    int B, int K, int N, int Kstride) {
    int k = get_global_id(0), b = get_global_id(1);
    if (b >= B || k >= K) return;
    float sum = 0;
    for (int n = 0; n < N; n++)
        sum += (float)go[b * N + n] * (float)W[n * Kstride + k];
    gi[b * K + k] = (half)sum;
}

// 简单 GPU matmul 反向 dW: dW[N][K] += goT[N][B] * in[B][K]
__kernel void linear_bwd_dw_direct(__global const half* go,  // [B][N]
                                    __global const half* in,  // [B][K]
                                    __global float* dW,       // [N][K]
                                    int B, int K, int N) {
    int k = get_global_id(0), n = get_global_id(1);
    if (n >= N || k >= K) return;
    float sum = 0;
    for (int b = 0; b < B; b++)
        sum += (float)go[b * N + n] * (float)in[b * K + k];
    dW[n * K + k] += sum;
}

// ──── 标准 im2col/col2im（CLBlast GPU 路径用，非 native 布局）────

// 标准 im2col: 输出 col[Nt][Kdim] 行主序连续
__kernel void im2col_std(__global const half* img,
                          __global half* col,
                          int B, int Ci, int Hi, int Wi,
                          int kh, int kw, int s, int p,
                          int OH, int OW, int Kdim) {
    int k = get_global_id(0), n = get_global_id(1);
    int Nt = B * OH * OW;
    if (n >= Nt || k >= Kdim) return;
    int ow = n % OW, t = n / OW, oh = t % OH, b = t / OH;
    int c = k / (kh * kw), r = (k / kw) % kh, kc = k % kw;
    int hi = oh * s - p + r, wi = ow * s - p + kc;
    half v = 0;
    if (hi >= 0 && hi < Hi && wi >= 0 && wi < Wi)
        v = img[((b * Ci + c) * Hi + hi) * Wi + wi];
    col[n * Kdim + k] = v;
}

// 标准 col2im: 从 col[Nt][Kdim] 行主序累积到 gi[B][Ci][Hi][Wi]
__kernel void col2im_std(__global const half* col,
                          __global half* gi,
                          int B, int Ci, int Hi, int Wi,
                          int kh, int kw, int s, int p,
                          int OH, int OW, int Kdim) {
    int wi = get_global_id(0), hi = get_global_id(1), bc = get_global_id(2);
    if (bc >= B * Ci || hi >= Hi || wi >= Wi) return;
    int c = bc % Ci, b = bc / Ci;
    float acc = 0;
    for (int r = 0; r < kh; r++) {
        int on = hi + p - r;
        if (on % s) continue;
        int oh = on / s;
        if (oh < 0 || oh >= OH) continue;
        for (int kc = 0; kc < kw; kc++) {
            int om = wi + p - kc;
            if (om % s) continue;
            int ow = om / s;
            if (ow < 0 || ow >= OW) continue;
            int kk = (c * kh + r) * kw + kc;
            int n = (b * OH + oh) * OW + ow;
            acc += (float)col[n * Kdim + kk];
        }
    }
    gi[((b * Ci + c) * Hi + hi) * Wi + wi] = (half)acc;
}

// 标准 bias + 可选 ReLU（CLBlast C 矩阵为行主序 FP16）
__kernel void bias_act_std(__global const half* C,      // [M][N] FP16
                            __global const half* bias,    // [N] FP16 or null
                            __global half* out,           // [M][N] FP16
                            int M, int N, int act) {
    int n = get_global_id(0), m = get_global_id(1);
    if (m >= M || n >= N) return;
    float v = (float)C[m * N + n] + (bias ? (float)bias[n] : 0.0f);
    out[m * N + n] = (half)(act && v < 0.0f ? 0.0f : v);
}

// FP16 C 矩阵累加到 FP32 dW: dW[N][K] += (float)C[n * ldk + k]
__kernel void acc_fp16_to_fp32(__global const half* C,   // [N][ldk] FP16
                                __global float* dW,       // [N][K] FP32
                                int N, int K, int ldk) {
    int k = get_global_id(0), n = get_global_id(1);
    if (n >= N || k >= K) return;
    dW[n * K + k] += (float)C[n * ldk + k];
}

// ──── 更多激活函数 (Sigmoid / Tanh / LeakyReLU / GELU) ────
// fwd: 逐元素; bwd: 原地修改梯度 g。
// Sigmoid/Tanh 反向用前向输出 y; LeakyReLU/GELU 用前向输入 x。

// half8 向量化 (launch ceil(N/8)); 全程 float8 计算匹配标量精度，尾部标量补齐。
__kernel void sigmoid_fwd(__global const half* in, __global half* out, int N) {
    int i = get_global_id(0);
    int base = i * 8;
    if (base >= N) return;
    if (base + 8 <= N) {
        float8 v = convert_float8(vload8(i, in));
        vstore8(convert_half8(1.0f / (1.0f + exp(-v))), i, out);
    } else {
        for (int j = base; j < N; j++)
            out[j] = (half)(1.0f / (1.0f + exp(-(float)in[j])));
    }
}
__kernel void sigmoid_bwd(__global const half* y, __global half* g, int N) {
    int i = get_global_id(0);
    int base = i * 8;
    if (base >= N) return;
    if (base + 8 <= N) {
        float8 yy = convert_float8(vload8(i, y));
        float8 gg = convert_float8(vload8(i, g));
        vstore8(convert_half8(gg * yy * (1.0f - yy)), i, g);
    } else {
        for (int j = base; j < N; j++) {
            float yy = (float)y[j];
            g[j] = (half)((float)g[j] * yy * (1.0f - yy));
        }
    }
}

__kernel void tanh_fwd(__global const half* in, __global half* out, int N) {
    int i = get_global_id(0);
    int base = i * 8;
    if (base >= N) return;
    if (base + 8 <= N) {
        vstore8(convert_half8(tanh(convert_float8(vload8(i, in)))), i, out);
    } else {
        for (int j = base; j < N; j++) out[j] = (half)tanh((float)in[j]);
    }
}
__kernel void tanh_bwd(__global const half* y, __global half* g, int N) {
    int i = get_global_id(0);
    int base = i * 8;
    if (base >= N) return;
    if (base + 8 <= N) {
        float8 yy = convert_float8(vload8(i, y));
        float8 gg = convert_float8(vload8(i, g));
        vstore8(convert_half8(gg * (1.0f - yy * yy)), i, g);
    } else {
        for (int j = base; j < N; j++) {
            float yy = (float)y[j];
            g[j] = (half)((float)g[j] * (1.0f - yy * yy));
        }
    }
}

__kernel void leaky_relu_fwd(__global const half* in, __global half* out, int N, float slope) {
    int i = get_global_id(0);
    int base = i * 8;
    if (base >= N) return;
    if (base + 8 <= N) {
        float8 x = convert_float8(vload8(i, in));
        float8 r = select(slope * x, x, x > (float8)(0.0f));  // x>0?x:slope*x
        vstore8(convert_half8(r), i, out);
    } else {
        for (int j = base; j < N; j++) {
            float x = (float)in[j];
            out[j] = (half)(x > 0.0f ? x : slope * x);
        }
    }
}
__kernel void leaky_relu_bwd(__global const half* x, __global half* g, int N, float slope) {
    int i = get_global_id(0);
    int base = i * 8;
    if (base >= N) return;
    if (base + 8 <= N) {
        float8 xx = convert_float8(vload8(i, x));
        float8 gg = convert_float8(vload8(i, g));
        gg = select(gg * slope, gg, xx > (float8)(0.0f));  // x<=0 处 *slope
        vstore8(convert_half8(gg), i, g);
    } else {
        for (int j = base; j < N; j++)
            if ((float)x[j] <= 0.0f) g[j] = (half)((float)g[j] * slope);
    }
}

// GELU (tanh 近似): 0.5x(1+tanh(√(2/π)(x+0.044715x³)))
__kernel void gelu_fwd(__global const half* in, __global half* out, int N) {
    int i = get_global_id(0);
    int base = i * 8;
    if (base >= N) return;
    if (base + 8 <= N) {
        float8 x = convert_float8(vload8(i, in));
        float8 u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
        vstore8(convert_half8(0.5f * x * (1.0f + tanh(u))), i, out);
    } else {
        for (int j = base; j < N; j++) {
            float x = (float)in[j];
            float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
            out[j] = (half)(0.5f * x * (1.0f + tanh(u)));
        }
    }
}
__kernel void gelu_bwd(__global const half* xin, __global half* g, int N) {
    int i = get_global_id(0);
    int base = i * 8;
    if (base >= N) return;
    if (base + 8 <= N) {
        float8 x = convert_float8(vload8(i, xin));
        float8 gg = convert_float8(vload8(i, g));
        float8 u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
        float8 t = tanh(u);
        float8 du = 0.7978845608028654f * (1.0f + 3.0f * 0.044715f * x * x);
        float8 dgelu = 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * du;
        vstore8(convert_half8(gg * dgelu), i, g);
    } else {
        for (int j = base; j < N; j++) {
            float x = (float)xin[j];
            float u = 0.7978845608028654f * (x + 0.044715f * x * x * x);
            float t = tanh(u);
            float du = 0.7978845608028654f * (1.0f + 3.0f * 0.044715f * x * x);
            float dgelu = 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * du;
            g[j] = (half)((float)g[j] * dgelu);
        }
    }
}

// ──── 平均池化 (任意 kernel/stride/pad, count_include_pad) ────
__kernel void avgpool(__global const half* in, __global half* out,
                      int C, int H, int W, int OH, int OW,
                      int kh, int kw, int sh, int sw, int ph, int pw) {
    int ow = get_global_id(0), oh = get_global_id(1), c = get_global_id(2);
    if (c >= C || oh >= OH || ow >= OW) return;
    float sum = 0.0f;
    for (int r = 0; r < kh; r++)
        for (int kc = 0; kc < kw; kc++) {
            int hi = oh * sh - ph + r;
            int wi = ow * sw - pw + kc;
            if (hi >= 0 && hi < H && wi >= 0 && wi < W)
                sum += (float)in[(c * H + hi) * W + wi];
        }
    out[(c * OH + oh) * OW + ow] = (half)(sum / (float)(kh * kw));
}
__kernel void avgpool_bwd(__global const half* go, __global half* gi,
                          int C, int H, int W, int OH, int OW,
                          int kh, int kw, int sh, int sw, int ph, int pw) {
    int w = get_global_id(0), h = get_global_id(1), c = get_global_id(2);
    if (c >= C || h >= H || w >= W) return;
    float inv = 1.0f / (float)(kh * kw);
    // 仅遍历覆盖 (h,w) 的输出窗口范围
    int numh = h + ph - kh;
    int oh_lo = numh < 0 ? 0 : (numh / sh + 1);
    int oh_hi = (h + ph) / sh; if (oh_hi > OH - 1) oh_hi = OH - 1;
    int numw = w + pw - kw;
    int ow_lo = numw < 0 ? 0 : (numw / sw + 1);
    int ow_hi = (w + pw) / sw; if (ow_hi > OW - 1) ow_hi = OW - 1;
    float acc = 0.0f;
    for (int oh = oh_lo; oh <= oh_hi; oh++)
        for (int ow = ow_lo; ow <= ow_hi; ow++)
            acc += (float)go[(c * OH + oh) * OW + ow];
    gi[(c * H + h) * W + w] = (half)(acc * inv);
}

// ──── Concat: [outer,axA,inner] 与 [outer,axB,inner] 的 offB 处子块互拷 ────
// dir==0: a → b 区域 (前向拼接);  dir!=0: b 区域 → a (反向切分)
__kernel void concat_slice(__global half* a, __global half* b,
                           int outer, int axA, int inner, int axB, int offB, int dir) {
    int i  = get_global_id(0);   // inner
    int ax = get_global_id(1);   // A 的 axis 位置
    int o  = get_global_id(2);   // outer
    if (o >= outer || ax >= axA || i >= inner) return;
    int ia = (o * axA + ax) * inner + i;
    int ib = (o * axB + (ax + offB)) * inner + i;
    if (dir == 0) b[ib] = a[ia];
    else          a[ia] = b[ib];
}

// ──── MSE: 扁平归约 sum((p-t)²) + 写梯度 2(p-t)/N ────
#define MSE_WG_SIZE 256
__kernel void mse_fwd(__global const half* pred, __global const half* target,
                      __global half* grad, __global float* partial, int N) {
    int tid = get_local_id(0);
    int gid = get_global_id(0);
    int gsz = get_global_size(0);
    int lsz = get_local_size(0);
    __local float lmem[MSE_WG_SIZE];
    float invN = 1.0f / (float)N;
    float s = 0.0f;
    for (int i = gid; i < N; i += gsz) {
        float d = (float)pred[i] - (float)target[i];
        grad[i] = (half)(2.0f * d * invN);
        s += d * d;
    }
    lmem[tid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = lsz / 2; st > 0; st >>= 1) {
        if (tid < st) lmem[tid] += lmem[tid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) partial[get_group_id(0)] = lmem[0];
}

// ──── CrossEntropy (接受概率输入, NLL 风格), workgroup per row ────
// loss[b] = -log(p[b,label]);  grad[b,label] = -1/(B·p[b,label]), 其余 0
#define CE_WG_SIZE 128
__kernel void ce_prob_fwd(__global const half* probs,  // [B,C] 概率
                          __global float* row_loss,     // [B]
                          __global int* row_pred,       // [B] argmax (精度)
                          __global const int* labels,   // [B]
                          __global half* grad,          // [B,C] 输出梯度
                          int B, int C) {
    int b   = get_group_id(0);
    int tid = get_local_id(0);
    int gs  = get_local_size(0);
    if (b >= B) return;
    __local float lmax[CE_WG_SIZE];
    __local int   largi[CE_WG_SIZE];
    __local int   llabel;
    if (tid == 0) llabel = labels[b];
    barrier(CLK_LOCAL_MEM_FENCE);
    int label = llabel;

    float mx = -1e30f; int ai = -1;
    for (int j = tid; j < C; j += gs) {
        float p = (float)probs[b * C + j];
        if (p > mx) { mx = p; ai = j; }
        grad[b * C + j] = (half)0;          // 先清零全行
    }
    lmax[tid] = mx; largi[tid] = ai;
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);  // 保证清零对线程0可见

    for (int s = gs / 2; s > 0; s >>= 1) {
        if (tid < s && lmax[tid + s] > lmax[tid]) {
            lmax[tid] = lmax[tid + s]; largi[tid] = largi[tid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) {
        row_pred[b] = largi[0];
        float p = (label >= 0 && label < C) ? (float)probs[b * C + label] : 1.0f;
        p = fmax(p, 1e-7f);
        row_loss[b] = -log(p);
        grad[b * C + label] = (half)(-1.0f / ((float)B * p));
    }
}

// ──── Adam 优化器内核 ────
// m = state_[i] (一阶矩), v = state2_[i] (二阶矩), 均为 f32 且与 dW 同布局(连续)。
// W 可带 Wstride padding; 权重衰减以 L2 方式并入梯度 (g = dW + wd*W)，与 SGD 一致。
// bc1 = 1-β1^t, bc2 = 1-β2^t (host 端按步数 t 计算后传入)。

// 融合 adam + wt_build (Linear/Conv2D NPU 路径): 更新 W 并写转置
__kernel void adam_wt_fuse(__global half* W, __global float* dW,
                           __global float* mW, __global float* vW,
                           __global float* master, __global half* WT,
                           int rows, int cols, int Wstride, int WTstride,
                           float lr, float b1, float b2, float eps, float wd,
                           float bc1, float bc2) {
    int c = get_global_id(0), r = get_global_id(1);
    if (r >= rows || c >= cols) return;
    int idx = r * cols + c;
    int wi  = r * Wstride + c;
    float w = master[wi];
    float g = dW[idx] + wd * w;
    float m = b1 * mW[idx] + (1.0f - b1) * g;
    float v = b2 * vW[idx] + (1.0f - b2) * g * g;
    mW[idx] = m; vW[idx] = v;
    float mhat = m / bc1;
    float vhat = v / bc2;
    float nw = w - lr * mhat / (sqrt(vhat) + eps);
    master[wi] = nw;
    half hw = (half)nw;
    W[wi] = hw;
    dW[idx] = 0;
    WT[c * WTstride + r] = hw;
}

// adam 更新 W (GPU 路径, 无转置)
__kernel void adam_w(__global half* W, __global float* dW,
                     __global float* mW, __global float* vW, __global float* master,
                     int rows, int cols, int Wstride,
                     float lr, float b1, float b2, float eps, float wd,
                     float bc1, float bc2) {
    int i = get_global_id(0);
    if (i >= rows * cols) return;
    int r = i / cols, c = i % cols, wi = r * Wstride + c;
    float w = master[wi];
    float g = dW[i] + wd * w;
    float m = b1 * mW[i] + (1.0f - b1) * g;
    float v = b2 * vW[i] + (1.0f - b2) * g * g;
    mW[i] = m; vW[i] = v;
    float mhat = m / bc1, vhat = v / bc2;
    float nw = w - lr * mhat / (sqrt(vhat) + eps);
    master[wi] = nw;
    W[wi] = (half)nw;
    dW[i] = 0;
}

// adam 更新 bias / gamma / beta (1D 连续, 无权重衰减, 与 sgd_bias 对齐)
__kernel void adam_bias(__global half* b, __global float* db,
                        __global float* mb, __global float* vb, __global float* master,
                        int n, float lr, float b1, float b2, float eps,
                        float bc1, float bc2) {
    int o = get_global_id(0);
    if (o >= n) return;
    float g = db[o];
    float m = b1 * mb[o] + (1.0f - b1) * g;
    float v = b2 * vb[o] + (1.0f - b2) * g * g;
    mb[o] = m; vb[o] = v;
    float mhat = m / bc1, vhat = v / bc2;
    float nw = master[o] - lr * mhat / (sqrt(vhat) + eps);
    master[o] = nw;
    b[o] = (half)nw;
    db[o] = 0;
}

)CLC";

// ═══════════════════════════════════════════════════════════════
// Device 单例
// ═══════════════════════════════════════════════════════════════

Device& Device::instance() {
    static Device dev;
    return dev;
}

Device::~Device() {
    // Mali GPU 驱动在 clReleaseContext 时可能崩溃
    // 跳过显式清理，OS 在进程退出时回收资源
    // (如需干净退出，可设置环境变量 NN_CLEANUP=1)
    if (!std::getenv("NN_CLEANUP")) return;

    if (q_) clFinish(q_);
    for (auto& [name, k] : kernels_) {
        if (k) clReleaseKernel(k);
    }
    kernels_.clear();
    if (prog_) clReleaseProgram(prog_);
    if (q_)    clReleaseCommandQueue(q_);
    if (ctx_)  clReleaseContext(ctx_);
}

bool Device::init(const char* kernel_source) {
    if (ok_) return true;
    if (!init_gpu(kernel_source)) return false;
#ifdef NN_HAVE_RKNN
    init_npu();  // NPU 失败不阻止 GPU 使用
#endif
    ok_ = true;
    return true;
}

bool Device::init_gpu(const char* kernel_source) {
    cl_int err;
    cl_uint num_platforms;
    if (clGetPlatformIDs(1, &plat_, &num_platforms) != CL_SUCCESS || num_platforms == 0)
        return false;

    // 优先 GPU，回退 CPU
    err = clGetDeviceIDs(plat_, CL_DEVICE_TYPE_GPU, 1, &dev_, nullptr);
    if (err != CL_SUCCESS) {
        err = clGetDeviceIDs(plat_, CL_DEVICE_TYPE_CPU, 1, &dev_, nullptr);
        if (err != CL_SUCCESS) return false;
    }

    ctx_ = clCreateContext(nullptr, 1, &dev_, nullptr, nullptr, &err);
    if (err != CL_SUCCESS) return false;

    q_ = clCreateCommandQueueWithProperties(ctx_, dev_, nullptr, &err);
    if (err != CL_SUCCESS) return false;

    // 加载 DMA-BUF 导入扩展
    imp_ = (pfnImport)clGetExtensionFunctionAddressForPlatform(plat_, "clImportMemoryARM");
    acq_ = (pfnAcqRel)clGetExtensionFunctionAddressForPlatform(plat_, "clEnqueueAcquireExternalMemObjectsKHR");
    rel_ = (pfnAcqRel)clGetExtensionFunctionAddressForPlatform(plat_, "clEnqueueReleaseExternalMemObjectsKHR");

    if (!imp_ || !acq_ || !rel_) {
        std::cerr << "[nn::Device] cl_arm_import_memory 扩展不可用（需要 Mali GPU）\n";
        std::cerr << "[nn::Device] GPU 零拷贝不可用，将使用 CPU fallback\n";
        // 不设置 gpu_ok_ = true —— 让算子走 CPU fallback
        return true;  // 不算失败，CPU fallback 仍可用
    }

    // 编译 GPU 内核
    const char* src = kernel_source ? kernel_source : GPU_KERNEL_SRC;
    cl_int build_err;
    prog_ = clCreateProgramWithSource(ctx_, 1, &src, nullptr, &build_err);
    if (build_err != CL_SUCCESS) return false;

    build_err = clBuildProgram(prog_, 1, &dev_, "", nullptr, nullptr);
    if (build_err != CL_SUCCESS) {
        size_t log_len;
        clGetProgramBuildInfo(prog_, dev_, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_len);
        std::vector<char> log(log_len + 1);
        clGetProgramBuildInfo(prog_, dev_, CL_PROGRAM_BUILD_LOG, log_len, log.data(), nullptr);
        std::cerr << "[nn::Device] GPU 内核编译失败:\n" << log.data() << "\n";
        return false;
    }

    gpu_ok_ = true;
    return true;
}

bool Device::init_npu() {
#ifdef NN_HAVE_RKNN
    // NPU 初始化延迟到首次 create_gemm 调用
    npu_ok_ = true;
    return true;
#else
    return false;
#endif
}

cl_kernel Device::get_kernel(const std::string& name) {
    auto it = kernels_.find(name);
    if (it != kernels_.end()) return it->second;

    cl_int err;
    cl_kernel k = clCreateKernel(prog_, name.c_str(), &err);
    if (err != CL_SUCCESS) return nullptr;
    kernels_[name] = k;
    return k;
}

cl_mem Device::import_dmabuf(int fd, size_t size) {
    if (!imp_) return nullptr;
    cl_int err;
    cl_import_properties_arm props[] = {
        CL_IMPORT_TYPE_ARM, CL_IMPORT_TYPE_DMA_BUF_ARM, 0
    };
    cl_mem mem = imp_(ctx_, CL_MEM_READ_WRITE, props, &fd, size, &err);
    return (err == CL_SUCCESS) ? mem : nullptr;
}

void Device::acquire(cl_mem mem) {
    if (acq_ && mem) acq_(q_, 1, &mem, 0, nullptr, nullptr);
}

void Device::release(cl_mem mem) {
    if (rel_ && mem) rel_(q_, 1, &mem, 0, nullptr, nullptr);
}

void Device::acquire(DmaBuf& buf) {
    acquire(buf.gpu());
}

void Device::release(DmaBuf& buf) {
    release(buf.gpu());
}

void Device::acquire(Tensor& t) {
    if (t.has_buf()) acquire(t.gpu_buf());
}

void Device::release(Tensor& t) {
    if (t.has_buf()) release(t.gpu_buf());
}

void Device::finish() {
    if (q_) clFinish(q_);
}

std::unique_ptr<NpuGemmZc> Device::create_gemm(int M, int K, int N, bool native) {
    auto gemm = std::make_unique<NpuGemmZc>();
    if (!gemm->init(M, K, N, native)) return nullptr;
    return gemm;
}

} // namespace nn
