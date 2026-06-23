#pragma once
/**
 * DMA-BUF 零拷贝内存封装
 * 同一块物理内存被 CPU(mmap)、NPU(rknn_create_mem_from_fd)、GPU(clImportMemoryARM) 共享
 *
 * 端口自 cnn_train.cpp:44-57，增加 release() 和 operator bool()
 */
#include <cstddef>
#include <CL/cl.h>

#if defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC)
using float16 = _Float16;
#else
#warning "No _Float16 support on this platform; using uint16_t as placeholder"
#include <cstdint>
using float16 = uint16_t;
#endif

namespace nn {

class DmaBuf {
    int fd_   = -1;
    void* ptr_ = nullptr;
    size_t size_ = 0;
    cl_mem gpu_ = nullptr;

public:
    DmaBuf() = default;
    ~DmaBuf();

    DmaBuf(const DmaBuf&) = delete;
    DmaBuf& operator=(const DmaBuf&) = delete;

    DmaBuf(DmaBuf&& other) noexcept;
    DmaBuf& operator=(DmaBuf&& other) noexcept;

    /// 从 dma_heap 分配 size 字节，mmap 为 CPU 可访问
    /// @param heap 默认 /dev/dma_heap/system-uncached（必须 uncached 避免 GPU↔NPU 一致性 bug）
    bool alloc(size_t size, const char* heap = "/dev/dma_heap/system-uncached");

    /// 显式释放所有资源
    void release();

    /// 懒导入 GPU：首次调用时通过 clImportMemoryARM 导入 fd，后续复用缓存的 cl_mem
    cl_mem gpu();

    // 访问器
    void*  ptr()  const { return ptr_; }
    size_t size() const { return size_; }
    int    fd()   const { return fd_; }

    float16* f16() const { return static_cast<float16*>(ptr_); }
    float*   f32() const { return static_cast<float*>(ptr_); }
    int*     i32() const { return static_cast<int*>(ptr_); }

    explicit operator bool() const { return fd_ >= 0 && ptr_ != nullptr; }
};

} // namespace nn
