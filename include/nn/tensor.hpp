#pragma once
/**
 * Tensor —— DMA-BUF 背板的多维数组
 *
 * 核心设计:
 * - shared_ptr<DmaBuf> 共享物理内存，支持零拷贝视图
 * - 存储 shape + strides，Flatten ≈ 纯元数据操作
 * - 支持 Float16/Float32/Int32 三种 dtype
 */
#include "nn/dma_buf.hpp"

#include <vector>
#include <memory>
#include <string>
#include <initializer_list>

namespace nn {

enum class DType : uint8_t {
    Float16 = 0,
    Float32 = 1,
    Int32   = 2,
};

inline size_t dtype_size(DType t) {
    switch (t) {
        case DType::Float16: return 2;
        case DType::Float32: return 4;
        case DType::Int32:   return 4;
    }
    return 0;
}

inline const char* dtype_name(DType t) {
    switch (t) {
        case DType::Float16: return "f16";
        case DType::Float32: return "f32";
        case DType::Int32:   return "i32";
    }
    return "?";
}

class Tensor {
public:
    using Ptr = std::shared_ptr<Tensor>;

    // ──── 构造 ────

    /// 分配新 DMA-BUF 的 Tensor
    Tensor(std::vector<int> shape, DType dtype = DType::Float16);

    /// 共享已有 DMA-BUF 的视图 Tensor（offset 为字节偏移）
    Tensor(std::shared_ptr<DmaBuf> buf,
           std::vector<int> shape,
           std::vector<int> strides,
           DType dtype,
           size_t byte_offset = 0);

    /// 空 Tensor（用于容器）
    Tensor() = default;

    // ──── 形状 ────

    int ndim() const { return static_cast<int>(shape_.size()); }
    int dim(int i) const { return shape_[i]; }
    const std::vector<int>& shape()   const { return shape_; }
    const std::vector<int>& strides() const { return strides_; }

    int numel() const;       // 元素总数（product of dims）
    size_t bytes() const;    // 总字节数

    /// 重塑（仅当连续且总元素数一致时有效）
    void reshape(const std::vector<int>& new_shape);

    /// 平坦化视图（共享 buffer，零拷贝）
    Tensor flatten(int start_dim = 0) const;

    /// 创建任意形状的视图（共享 buffer，零拷贝），要求 numel 一致且连续
    Tensor view(const std::vector<int>& new_shape) const;

    // ──── 内存 ────

    DmaBuf& buf()       { return *buf_; }
    const DmaBuf& buf() const { return *buf_; }
    bool has_buf() const { return buf_ != nullptr; }
    cl_mem gpu_buf()    { return buf_ ? buf_->gpu() : nullptr; }
    size_t byte_offset() const { return byte_offset_; }

    /// 共享 DMA-BUF 的 shared_ptr（用于创建视图）
    std::shared_ptr<DmaBuf> shared_buf() const { return buf_; }

    // ──── 数据访问 ────

    float16* f16() const;
    float*   f32() const;
    int*     i32() const;

    DType dtype() const { return dtype_; }

    // ──── 工具 ────

    /// 引用计数（多少个 Tensor 共享同一 DMA-BUF）
    long use_count() const { return buf_.use_count(); }

    /// 是否连续（标准行主序 strides）
    bool is_contiguous() const;

    std::string shape_str() const;

    // ──── 工厂 ────
    static Ptr create(std::vector<int> shape, DType dtype = DType::Float16);
    static Ptr like(const Tensor& other);
    static Ptr zeros_like(const Tensor& other);

private:
    void compute_strides();

    std::shared_ptr<DmaBuf> buf_;
    std::vector<int> shape_;
    std::vector<int> strides_;
    DType dtype_ = DType::Float16;
    size_t byte_offset_ = 0;
};

} // namespace nn
