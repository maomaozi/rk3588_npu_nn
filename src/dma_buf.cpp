/**
 * DmaBuf 实现
 * 端口自 cnn_train.cpp:44-57
 */
#include "nn/dma_buf.hpp"
#include "nn/device.hpp"

#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <linux/dma-heap.h>

namespace nn {

DmaBuf::~DmaBuf() {
    release();
}

DmaBuf::DmaBuf(DmaBuf&& other) noexcept
    : fd_(other.fd_), ptr_(other.ptr_), size_(other.size_), gpu_(other.gpu_) {
    other.fd_  = -1;
    other.ptr_ = nullptr;
    other.size_ = 0;
    other.gpu_ = nullptr;
}

DmaBuf& DmaBuf::operator=(DmaBuf&& other) noexcept {
    if (this != &other) {
        release();
        fd_   = other.fd_;
        ptr_  = other.ptr_;
        size_ = other.size_;
        gpu_  = other.gpu_;
        other.fd_  = -1;
        other.ptr_ = nullptr;
        other.size_ = 0;
        other.gpu_ = nullptr;
    }
    return *this;
}

bool DmaBuf::alloc(size_t size, const char* heap) {
    release();

    size_ = size;
    int heap_fd = open(heap, O_RDWR | O_CLOEXEC);
    if (heap_fd < 0) return false;

    dma_heap_allocation_data d{};
    d.len = size;
    d.fd_flags = O_RDWR | O_CLOEXEC;
    if (ioctl(heap_fd, DMA_HEAP_IOCTL_ALLOC, &d) < 0) {
        close(heap_fd);
        return false;
    }
    fd_ = d.fd;

    ptr_ = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
    close(heap_fd);

    if (ptr_ == MAP_FAILED) {
        close(fd_);
        fd_  = -1;
        ptr_ = nullptr;
        size_ = 0;
        return false;
    }
    return true;
}

void DmaBuf::release() {
    if (gpu_) {
        clReleaseMemObject(gpu_);
        gpu_ = nullptr;
    }
    if (ptr_ && ptr_ != MAP_FAILED) {
        munmap(ptr_, size_);
        ptr_ = nullptr;
    }
    if (fd_ >= 0) {
        close(fd_);
        fd_ = -1;
    }
    size_ = 0;
}

cl_mem DmaBuf::gpu() {
    if (!gpu_) {
        gpu_ = Device::instance().import_dmabuf(fd_, size_);
    }
    return gpu_;
}

} // namespace nn
