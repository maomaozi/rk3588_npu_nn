#pragma once
#include "nn/dma_buf.hpp"
#include <CL/cl.h>
#include <cstddef>

namespace nn {

class ClBlastGemm {
public:
    bool ok = false;

    ClBlastGemm() = default;
    ~ClBlastGemm() { destroy(); }

    ClBlastGemm(const ClBlastGemm&) = delete;
    ClBlastGemm& operator=(const ClBlastGemm&) = delete;
    ClBlastGemm(ClBlastGemm&& other) noexcept;
    ClBlastGemm& operator=(ClBlastGemm&& other) noexcept;

    bool init();
    bool run(bool transA, bool transB,
             int M, int N, int K,
             cl_mem A, int lda,
             cl_mem B, int ldb,
             cl_mem C, int ldc,
             float alpha = 1.0f, float beta = 0.0f,
             cl_event* event = nullptr);
    void destroy();

private:
    DmaBuf temp_dma_;       // DMA-BUF 背板（保持 fd 存活）
    cl_mem temp_buffer_ = nullptr;
    size_t temp_size_ = 0;
};

} // namespace nn
