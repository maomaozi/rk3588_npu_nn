/**
 * Concat 实现 —— GPU 零拷贝（concat_slice 核），CPU memcpy fallback
 */
#include "nn/ops/concat.hpp"
#include "nn/device.hpp"

#include <stdexcept>
#include <cstring>

namespace nn {

namespace {
int norm_axis(int axis, int nd) { return axis < 0 ? axis + nd : axis; }

void split_dims(const std::vector<int>& shape, int axis, int& outer, int& ax, int& inner) {
    outer = 1; inner = 1; ax = shape[axis];
    for (int i = 0; i < axis; i++) outer *= shape[i];
    for (int i = axis + 1; i < (int)shape.size(); i++) inner *= shape[i];
}

// 在 a[outer,axA,inner] 与 b[outer,axB,inner] 的 offB 处子块间拷贝
// dir==0: a -> b 区域;  dir!=0: b 区域 -> a
void slice_copy(const Tensor::Ptr& a, const Tensor::Ptr& b,
                int outer, int axA, int inner, int axB, int offB, int dir) {
    auto& dev = Device::instance();
    if (dev.gpu_ok() && a->dtype() == DType::Float16) {
        cl_kernel k = dev.get_kernel("concat_slice");
        dev.acquire(*a); dev.acquire(*b);
        int idx = 0;
        detail::sArg(k, idx, a->gpu_buf());
        detail::sArg(k, idx, b->gpu_buf());
        int ar[] = {outer, axA, inner, axB, offB, dir};
        detail::sInt(k, idx, ar, 6);
        size_t gs[3] = {(size_t)inner, (size_t)axA, (size_t)outer};
        clEnqueueNDRangeKernel(dev.queue(), k, 3, nullptr, gs, nullptr, 0, nullptr, nullptr);
        dev.release(*a); dev.release(*b);
    } else {
        // CPU: 每个 outer 切片是 axA*inner 连续元素，可整块拷贝
        size_t es = dtype_size(a->dtype());
        char* pa = (char*)a->f32();          // 仅取首地址，按字节搬运
        char* pb = (char*)b->f32();
        size_t blk = (size_t)axA * inner * es;
        for (int o = 0; o < outer; o++) {
            char* ra = pa + (size_t)o * axA * inner * es;
            char* rb = pb + ((size_t)o * axB + offB) * inner * es;
            if (dir == 0) memcpy(rb, ra, blk);
            else          memcpy(ra, rb, blk);
        }
    }
}
} // namespace

Concat::Concat(int axis) : axis_(axis) { name_ = "concat"; }

std::vector<Tensor::Ptr> Concat::infer_output_shapes(const std::vector<Tensor::Ptr>& inputs) {
    int nd = inputs[0]->ndim();
    int ax = norm_axis(axis_, nd);
    std::vector<int> os = inputs[0]->shape();
    int sum = 0;
    for (auto& in : inputs) sum += in->dim(ax);
    os[ax] = sum;
    return {Tensor::create(os, inputs[0]->dtype())};
}

std::vector<Tensor::Ptr> Concat::forward(const std::vector<Tensor::Ptr>& inputs) {
    if (inputs.empty()) throw std::runtime_error("Concat: 至少需要一个输入");
    int nd = inputs[0]->ndim();
    int ax = norm_axis(axis_, nd);

    int out_ax = 0;
    for (auto& in : inputs) out_ax += in->dim(ax);

    std::vector<int> out_shape = inputs[0]->shape();
    out_shape[ax] = out_ax;

    if (!fwd_cache_ || fwd_cache_->shape() != out_shape || fwd_cache_->dtype() != inputs[0]->dtype())
        fwd_cache_ = Tensor::create(out_shape, inputs[0]->dtype());
    auto out = fwd_cache_;

    int outer, inner, dummy;
    split_dims(out_shape, ax, outer, dummy, inner);

    in_shapes_.clear();
    int off = 0;
    for (auto& in : inputs) {
        int axA = in->dim(ax);
        slice_copy(in, out, outer, axA, inner, out_ax, off, /*dir=*/0);
        in_shapes_.push_back(in->shape());
        off += axA;
    }

    saved_for_backward_.clear();
    return {out};
}

std::vector<Tensor::Ptr> Concat::backward(const std::vector<Tensor::Ptr>& grad_outputs) {
    auto& go = grad_outputs[0];
    int nd = go->ndim();
    int ax = norm_axis(axis_, nd);
    int out_ax = go->dim(ax);

    int outer, inner, dummy;
    split_dims(go->shape(), ax, outer, dummy, inner);

    size_t n = in_shapes_.size();
    if (bwd_caches_.size() != n) bwd_caches_.assign(n, nullptr);

    std::vector<Tensor::Ptr> grads(n);
    int off = 0;
    for (size_t i = 0; i < n; i++) {
        auto& shp = in_shapes_[i];
        if (!bwd_caches_[i] || bwd_caches_[i]->shape() != shp || bwd_caches_[i]->dtype() != go->dtype())
            bwd_caches_[i] = Tensor::create(shp, go->dtype());
        auto gi = bwd_caches_[i];
        int axA = shp[ax];
        slice_copy(gi, go, outer, axA, inner, out_ax, off, /*dir=*/1);
        grads[i] = gi;
        off += axA;
    }

    saved_for_backward_.clear();
    return grads;
}

} // namespace nn
