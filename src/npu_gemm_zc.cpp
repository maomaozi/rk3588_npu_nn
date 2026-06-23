/**
 * NpuGemmZc 实现
 * 端口自 cnn_train.cpp:61-104
 */
#include "nn/npu_gemm_zc.hpp"
#include "nn/device.hpp"

#include <cstring>
#include <chrono>
#include <iostream>

namespace nn {

uint64_t NpuGemmZc::hash_key() const {
    return make_key(M_pad, K_pad, N_pad);
}

uint64_t NpuGemmZc::make_key(int M, int K, int N) {
    // 使用大质数组合，避免碰撞 (端口自 cnn_train.cpp 的 hash 模式)
    return (static_cast<uint64_t>(M) * 31ULL + static_cast<uint64_t>(K)) * 31ULL
           + static_cast<uint64_t>(N);
}

NpuGemmZc::~NpuGemmZc() {
    clear_events();
    destroy();
}

void NpuGemmZc::clear_events() {
    if (evt_a_) { clReleaseEvent(evt_a_); evt_a_ = nullptr; }
    if (evt_b_) { clReleaseEvent(evt_b_); evt_b_ = nullptr; }
}

void NpuGemmZc::set_write_events(cl_event a, cl_event b) {
    clear_events();
    evt_a_ = a;
    evt_b_ = b;
}

NpuGemmZc::NpuGemmZc(NpuGemmZc&& other) noexcept
    : ok(other.ok), nat(other.nat),
      M_pad(other.M_pad), K_pad(other.K_pad), N_pad(other.N_pad),
      dA(std::move(other.dA)), dB(std::move(other.dB)), dC(std::move(other.dC)),
      evt_a_(other.evt_a_), evt_b_(other.evt_b_)
#ifdef NN_HAVE_RKNN
    , ctx_(other.ctx_), info_(other.info_), attr_(other.attr_),
      memA_(other.memA_), memB_(other.memB_), memC_(other.memC_)
#endif
{
    other.evt_a_ = nullptr;
    other.evt_b_ = nullptr;
    other.ok = false;
#ifdef NN_HAVE_RKNN
    other.ctx_ = 0;
    other.memA_ = other.memB_ = other.memC_ = nullptr;
#endif
}

NpuGemmZc& NpuGemmZc::operator=(NpuGemmZc&& other) noexcept {
    if (this != &other) {
        clear_events();
        destroy();
        ok = other.ok; nat = other.nat;
        M_pad = other.M_pad; K_pad = other.K_pad; N_pad = other.N_pad;
        dA = std::move(other.dA); dB = std::move(other.dB); dC = std::move(other.dC);
        evt_a_ = other.evt_a_; evt_b_ = other.evt_b_;
        other.evt_a_ = nullptr;
        other.evt_b_ = nullptr;
#ifdef NN_HAVE_RKNN
        ctx_ = other.ctx_; info_ = other.info_; attr_ = other.attr_;
        memA_ = other.memA_; memB_ = other.memB_; memC_ = other.memC_;
        other.ctx_ = 0;
        other.memA_ = other.memB_ = other.memC_ = nullptr;
#endif
        other.ok = false;
    }
    return *this;
}

bool NpuGemmZc::init(int M, int K, int N, bool native) {
    destroy();
    nat = native;
    M_pad = M;
    K_pad = up(K, 32);
    N_pad = up(N, 16);

#ifdef NN_HAVE_RKNN
    memset(&info_, 0, sizeof(info_));
    info_.M = M_pad;
    info_.K = K_pad;
    info_.N = N_pad;
    info_.type = RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT32;
    auto layout = native ? RKNN_MM_LAYOUT_NATIVE : RKNN_MM_LAYOUT_NORM;
    info_.B_layout = layout;
    info_.AC_layout = layout;

    if (rknn_matmul_create(&ctx_, &info_, &attr_) != 0) {
        ok = false;
        return false;
    }

    if (!dA.alloc(attr_.A.size) || !dB.alloc(attr_.B.size) || !dC.alloc(attr_.C.size)) {
        destroy();
        ok = false;
        return false;
    }

    // 预置零 A/B：native pack 内核仅写有效区（k<Kdim 等），零填充区依赖此处一次性清零保持。
    // 这样 pack 内核可只启动有效线程，省去 ~72% 的零写访存（详见 conv2d.cpp launch 尺寸）。
    memset(dA.ptr(), 0, dA.size());
    memset(dB.ptr(), 0, dB.size());

    memA_ = rknn_create_mem_from_fd(ctx_, dA.fd(), dA.ptr(), attr_.A.size, 0);
    memB_ = rknn_create_mem_from_fd(ctx_, dB.fd(), dB.ptr(), attr_.B.size, 0);
    memC_ = rknn_create_mem_from_fd(ctx_, dC.fd(), dC.ptr(), attr_.C.size, 0);

    if (!memA_ || !memB_ || !memC_) {
        destroy();
        ok = false;
        return false;
    }

    // Native: set_io_mem 仅 init 时调用一次，之后每次 run 不重打包
    // NORM: 仅在此绑定 C；A/B 须每 run 在写数据后重新 set_io_mem
    if (native) {
        rknn_matmul_set_io_mem(ctx_, memA_, &attr_.A);
        rknn_matmul_set_io_mem(ctx_, memB_, &attr_.B);
        rknn_matmul_set_io_mem(ctx_, memC_, &attr_.C);
    } else {
        rknn_matmul_set_io_mem(ctx_, memC_, &attr_.C);
    }

    ok = true;
    return true;
#else
    // 无 NPU 时分配足够的缓冲供 CLBlast fallback 使用
    (void)native;
    size_t szA = (size_t)M_pad * K_pad * 2;  // float16
    size_t szB = (size_t)K_pad * N_pad * 2;
    size_t szC = (size_t)M_pad * N_pad * 4;  // float32
    if (!dA.alloc(szA) || !dB.alloc(szB) || !dC.alloc(szC)) {
        destroy();
        ok = false;
        return false;
    }
    ok = true;
    return true;
#endif
}

void NpuGemmZc::wA(const float16* src, int rows, int cols, int ld) {
    auto* d = dA.f16();
    if (!d) return;
    size_t size = dA.size();
    memset(d, 0, size);
    for (int i = 0; i < rows; i++)
        for (int k = 0; k < cols; k++)
            d[i * K_pad + k] = src[i * ld + k];
}

void NpuGemmZc::wB(const float16* src, int rows, int cols, int ld) {
    auto* d = dB.f16();
    if (!d) return;
    size_t size = dB.size();
    memset(d, 0, size);
    for (int k = 0; k < rows; k++)
        for (int n = 0; n < cols; n++)
            d[k * N_pad + n] = src[k * ld + n];
}

float* NpuGemmZc::C_ptr() {
    return dC.f32();
}

int NpuGemmZc::run() {
#ifdef NN_HAVE_RKNN
    static bool prof = (std::getenv("PROF") != nullptr);
    using clk = std::chrono::high_resolution_clock;
    auto MS = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };

    auto t0 = clk::now();

    // 精确等待 GPU 写 dA/dB 的内核完成（替代 clFinish 全局排空）
    int num_events = 0;
    cl_event wait_list[2];
    if (evt_a_) wait_list[num_events++] = evt_a_;
    if (evt_b_) wait_list[num_events++] = evt_b_;

    if (num_events > 0) {
        clWaitForEvents(num_events, wait_list);
    } else {
        Device::instance().finish();  // fallback: 无事件可用时全局同步
    }
    clear_events();  // 等待完成后释放事件
    auto t1 = clk::now();

    rknn_mem_sync(ctx_, memA_, RKNN_MEMORY_SYNC_TO_DEVICE);
    rknn_mem_sync(ctx_, memB_, RKNN_MEMORY_SYNC_TO_DEVICE);
    auto t2 = clk::now();

    if (!nat) {
        rknn_matmul_set_io_mem(ctx_, memA_, &attr_.A);
        rknn_matmul_set_io_mem(ctx_, memB_, &attr_.B);
    }
    auto t3 = clk::now();

    int ret = rknn_matmul_run(ctx_);
    auto t4 = clk::now();

    rknn_mem_sync(ctx_, memC_, RKNN_MEMORY_SYNC_FROM_DEVICE);
    auto t5 = clk::now();

    if (prof) {
        static double Tcf = 0, Tsy = 0, Tsi = 0, Tr = 0;
        static long Nc = 0;
        Tcf += MS(t0, t1); Tsy += MS(t1, t2) + MS(t4, t5);
        Tsi += MS(t2, t3); Tr += MS(t3, t4);
        if (++Nc % 220 == 0) {
            std::cerr << "[PROF/" << Nc << "] gpu_sync=" << (long)Tcf
                      << "ms memsync=" << (long)Tsy
                      << "ms set_io_mem=" << (long)Tsi
                      << "ms run(NPU)=" << (long)Tr << "ms\n";
        }
    }
    return ret;
#else
    // 无 NPU —— 调用者应使用 CLBlast fallback
    return -1;
#endif
}

void NpuGemmZc::destroy() {
#ifdef NN_HAVE_RKNN
    if (memC_) { rknn_destroy_mem(ctx_, memC_); memC_ = nullptr; }
    if (memB_) { rknn_destroy_mem(ctx_, memB_); memB_ = nullptr; }
    if (memA_) { rknn_destroy_mem(ctx_, memA_); memA_ = nullptr; }
    if (ctx_)  { rknn_matmul_destroy(ctx_); ctx_ = 0; }
#endif
    ok = false;
}

} // namespace nn
