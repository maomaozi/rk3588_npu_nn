/**
 * Tensor 实现
 */
#include "nn/tensor.hpp"
#include "nn/dma_buf.hpp"

#include <numeric>
#include <sstream>
#include <cstring>
#include <stdexcept>

namespace nn {

Tensor::Tensor(std::vector<int> shape, DType dtype)
    : shape_(std::move(shape)), dtype_(dtype), byte_offset_(0) {
    compute_strides();
    size_t total_bytes = strides_.empty() ? 0 : (shape_[0] * strides_[0] * dtype_size(dtype_));
    // 特殊情况：标量 (shape_ 为空)
    if (shape_.empty()) total_bytes = dtype_size(dtype_);

    if (total_bytes > 0) {
        buf_ = std::make_shared<DmaBuf>();
        if (!buf_->alloc(total_bytes)) {
            throw std::runtime_error("Tensor: DMA-BUF alloc failed, size="
                                     + std::to_string(total_bytes));
        }
    }
}

Tensor::Tensor(std::shared_ptr<DmaBuf> buf,
               std::vector<int> shape,
               std::vector<int> strides,
               DType dtype,
               size_t byte_offset)
    : buf_(std::move(buf)), shape_(std::move(shape)),
      strides_(std::move(strides)), dtype_(dtype),
      byte_offset_(byte_offset) {}

int Tensor::numel() const {
    if (shape_.empty()) return 0;
    int n = 1;
    for (int d : shape_) n *= d;
    return n;
}

size_t Tensor::bytes() const {
    return numel() * dtype_size(dtype_);
}

void Tensor::compute_strides() {
    int nd = static_cast<int>(shape_.size());
    strides_.resize(nd);
    if (nd == 0) return;
    strides_[nd - 1] = 1;
    for (int i = nd - 2; i >= 0; i--) {
        strides_[i] = strides_[i + 1] * shape_[i + 1];
    }
}

bool Tensor::is_contiguous() const {
    std::vector<int> expected(shape_.size());
    if (!shape_.empty()) {
        expected.back() = 1;
        for (int i = static_cast<int>(shape_.size()) - 2; i >= 0; i--)
            expected[i] = expected[i + 1] * shape_[i + 1];
    }
    return strides_ == expected;
}

void Tensor::reshape(const std::vector<int>& new_shape) {
    int new_numel = 1;
    for (int d : new_shape) new_numel *= d;
    if (new_numel != numel()) {
        throw std::runtime_error("Tensor::reshape: total elements mismatch ("
                                 + std::to_string(numel()) + " vs "
                                 + std::to_string(new_numel) + ")");
    }
    shape_ = new_shape;
    compute_strides();
}

Tensor Tensor::view(const std::vector<int>& new_shape) const {
    int new_numel = 1;
    for (int d : new_shape) new_numel *= d;
    if (new_numel != numel()) {
        throw std::runtime_error("Tensor::view: total elements mismatch");
    }
    if (!is_contiguous()) {
        throw std::runtime_error("Tensor::view: tensor must be contiguous");
    }
    std::vector<int> new_strides(new_shape.size());
    if (!new_shape.empty()) {
        new_strides.back() = 1;
        for (int i = static_cast<int>(new_shape.size()) - 2; i >= 0; i--)
            new_strides[i] = new_strides[i + 1] * new_shape[i + 1];
    }
    return Tensor(buf_, new_shape, new_strides, dtype_, byte_offset_);
}

Tensor Tensor::flatten(int start_dim) const {
    int nd = ndim();
    if (start_dim < 0) start_dim = nd + start_dim;
    if (start_dim >= nd) start_dim = nd - 1;

    std::vector<int> new_shape;
    for (int i = 0; i < start_dim; i++)
        new_shape.push_back(shape_[i]);

    int flat = 1;
    for (int i = start_dim; i < nd; i++)
        flat *= shape_[i];
    new_shape.push_back(flat);

    // 如果连续且 start_dim=0，可以直接返回 view
    // 否则需要连续化（copy）或要求调用者做连续化
    std::vector<int> new_strides;
    for (int i = 0; i < start_dim; i++)
        new_strides.push_back(strides_[i]);
    new_strides.push_back(start_dim < nd ? strides_[start_dim] : 1);

    return Tensor(buf_, new_shape, new_strides, dtype_, byte_offset_);
}

float16* Tensor::f16() const {
    return reinterpret_cast<float16*>(
        static_cast<char*>(buf_->ptr()) + byte_offset_);
}

float* Tensor::f32() const {
    return reinterpret_cast<float*>(
        static_cast<char*>(buf_->ptr()) + byte_offset_);
}

int* Tensor::i32() const {
    return reinterpret_cast<int*>(
        static_cast<char*>(buf_->ptr()) + byte_offset_);
}

std::string Tensor::shape_str() const {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < shape_.size(); i++) {
        if (i > 0) oss << ", ";
        oss << shape_[i];
    }
    oss << "]";
    return oss.str();
}

Tensor::Ptr Tensor::create(std::vector<int> shape, DType dtype) {
    return std::make_shared<Tensor>(std::move(shape), dtype);
}

Tensor::Ptr Tensor::like(const Tensor& other) {
    return create(other.shape(), other.dtype());
}

Tensor::Ptr Tensor::zeros_like(const Tensor& other) {
    return create(other.shape(), other.dtype());
}

} // namespace nn
