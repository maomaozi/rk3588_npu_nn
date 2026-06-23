#pragma once
/**
 * Device 单例 —— 管理 OpenCL GPU 上下文 + NPU 上下文
 *
 * 端口自 cnn_train.cpp:106-286
 * - 单例持有 cl_context/cl_command_queue/cl_program
 * - 内嵌全部 GPU 内核源码，运行时编译
 * - 提供 acquire/release 管理外部 DMA-BUF 一致性
 * - 提供 create_gemm() 工厂创建 NpuGemmZc
 */
#include <string>
#include <unordered_map>
#include <memory>
#include <CL/cl.h>
#include <CL/cl_ext.h>

namespace nn {

class DmaBuf;
class Tensor;
class NpuGemmZc;

class Device {
public:
    // === OpenCL 扩展函数指针类型 ===
    using pfnImport = cl_mem (*)(cl_context, cl_mem_flags,
                                  const cl_import_properties_arm*,
                                  void*, size_t, cl_int*);
    using pfnAcqRel = cl_int (*)(cl_command_queue, cl_uint,
                                  const cl_mem*, cl_uint,
                                  const cl_event*, cl_event*);

    // === 单例 ===
    static Device& instance();

    // === 初始化 ===
    /// @param kernel_source 可选外部内核源码；nullptr 使用内嵌默认源码
    bool init(const char* kernel_source = nullptr);

    // === 状态 ===
    bool ok()     const { return ok_; }
    bool gpu_ok() const { return gpu_ok_; }
    bool npu_ok() const { return npu_ok_; }

    // === OpenCL 访问器 ===
    cl_context       context() const { return ctx_; }
    cl_command_queue queue()   const { return q_; }
    cl_device_id     device()  const { return dev_; }
    cl_program       program() const { return prog_; }

    // === 内核管理 ===
    /// 按名称获取已编译内核（首次访问时 lazy-create）
    cl_kernel get_kernel(const std::string& name);

    // === DMA-BUF ↔ GPU ===
    /// 将 DMA-BUF fd 导入为 OpenCL cl_mem（clImportMemoryARM）
    cl_mem import_dmabuf(int fd, size_t size);

    /// 获取外部内存对象所有权（GPU 开始读写 DMA-BUF 前）
    void acquire(cl_mem mem);
    /// 释放外部内存对象所有权（GPU 完成读写后）
    void release(cl_mem mem);

    /// DMA-BUF 便捷方法
    void acquire(DmaBuf& buf);
    void release(DmaBuf& buf);

    /// Tensor 便捷方法
    void acquire(Tensor& t);
    void release(Tensor& t);

    // === 同步 ===
    /// 排空 GPU 命令队列
    void finish();

    // === NPU ===
    /// 工厂：创建 NpuGemmZc（仅在 NN_HAVE_RKNN 时可用）
    std::unique_ptr<NpuGemmZc> create_gemm(int M, int K, int N, bool native = true);

    // === 析构 ===
    ~Device();

private:
    Device() = default;
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    bool init_gpu(const char* kernel_source);
    bool init_npu();

    // OpenCL 句柄
    cl_platform_id   plat_ = nullptr;
    cl_device_id     dev_  = nullptr;
    cl_context       ctx_  = nullptr;
    cl_command_queue q_    = nullptr;
    cl_program       prog_ = nullptr;

    // 扩展函数指针
    pfnImport imp_ = nullptr;
    pfnAcqRel acq_ = nullptr;
    pfnAcqRel rel_ = nullptr;

    // 内核缓存
    std::unordered_map<std::string, cl_kernel> kernels_;

    bool ok_     = false;
    bool gpu_ok_ = false;
    bool npu_ok_ = false;
};

// === 内核参数辅助函数 (在 device.cpp 中定义) ===
namespace detail {

inline void sArg(cl_kernel k, int& idx, cl_mem m) {
    clSetKernelArg(k, idx++, sizeof(cl_mem), &m);
}

inline void sInt(cl_kernel k, int& idx, const int* a, int n) {
    for (int j = 0; j < n; j++)
        clSetKernelArg(k, idx++, sizeof(int), &a[j]);
}

template<typename T>
inline void sVal(cl_kernel k, int& idx, const T& v) {
    clSetKernelArg(k, idx++, sizeof(T), &v);
}

} // namespace detail
} // namespace nn
