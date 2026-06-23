/**
 * MaxPool2D 实现 —— GPU 零拷贝
 */
#include "nn/ops/maxpool2d.hpp"
#include "nn/device.hpp"
#include <cstring>

namespace nn {

MaxPool2D::MaxPool2D(int kernel, int stride, int pad)
    : kh_(kernel), kw_(kernel), stride_(stride), pad_(pad) {
    name_ = "maxpool2d";
}

std::vector<Tensor::Ptr> MaxPool2D::forward(const std::vector<Tensor::Ptr>& inputs) {
    auto& in = inputs[0];
    // 输入布局: [B*C, H, W]  或  [N, C, H, W]  (折叠 B*C 为通道)
    int nd = in->ndim();
    int total_C, H, W;
    if (nd == 4) {
        total_C = in->dim(0) * in->dim(1);  // B*C
        H = in->dim(2); W = in->dim(3);
    } else if (nd == 3) {
        total_C = in->dim(0);
        H = in->dim(1); W = in->dim(2);
    } else {
        total_C = 1;
        H = in->dim(0); W = in->dim(1);
    }

    int OH_ = OH(H), OW_ = OW(W);

    std::vector<int> out_shape;
    if (nd == 4) out_shape = {in->dim(0), in->dim(1), OH_, OW_};
    else if (nd == 3) out_shape = {total_C, OH_, OW_};
    else out_shape = {OH_, OW_};

    if (!fwd_cache_ || fwd_cache_->shape() != out_shape || fwd_cache_->dtype() != in->dtype()) {
        fwd_cache_ = Tensor::create(out_shape, in->dtype());
    }
    auto out = fwd_cache_;
    std::vector<int> am_shape = {total_C, OH_, OW_};
    if (!am_cache_ || am_cache_->shape() != am_shape) {
        am_cache_ = Tensor::create(am_shape, DType::Int32);  // argmax (缓存复用)
    }
    auto am = am_cache_;

    auto& dev = Device::instance();
    if (dev.gpu_ok() && in->dtype() == DType::Float16) {
        cl_kernel k = dev.get_kernel("pool");

        dev.acquire(*in);
        dev.acquire(*out);
        dev.acquire(*am);

        int idx = 0;
        detail::sArg(k, idx, in->gpu_buf());
        detail::sArg(k, idx, out->gpu_buf());
        detail::sArg(k, idx, am->gpu_buf());
        int ar[] = {total_C, H, W, OH_, OW_};
        detail::sInt(k, idx, ar, 5);

        size_t gs[3] = {(size_t)OW_, (size_t)OH_, (size_t)total_C};
        clEnqueueNDRangeKernel(dev.queue(), k, 3, nullptr, gs, nullptr, 0, nullptr, nullptr);

        dev.release(*in);
        dev.release(*out);
        dev.release(*am);
    } else {
        // CPU fallback
        auto* src = in->f32();
        auto* dst = out->f32();
        auto* amd = am->i32();
        for (int c = 0; c < total_C; c++)
            for (int oh = 0; oh < OH_; oh++)
                for (int ow = 0; ow < OW_; ow++) {
                    float mx = -1e30f; int mi = 0;
                    for (int r = 0; r < kh_; r++)
                        for (int kc = 0; kc < kw_; kc++) {
                            int hi = oh * stride_ - pad_ + r;
                            int wi = ow * stride_ - pad_ + kc;
                            float v = (hi >= 0 && hi < H && wi >= 0 && wi < W)
                                      ? src[(c * H + hi) * W + wi] : -1e30f;
                            if (v > mx) { mx = v; mi = r * kw_ + kc; }
                        }
                    dst[(c * OH_ + oh) * OW_ + ow] = mx;
                    amd[(c * OH_ + oh) * OW_ + ow] = mi;
                }
    }

    saved_for_backward_.clear();
    saved_for_backward_.push_back(am);        // argmax
    saved_for_backward_.push_back(in);        // 输入形状 (被 am 消费后还需要 H,W 信息)
    return {out};
}

std::vector<Tensor::Ptr> MaxPool2D::backward(const std::vector<Tensor::Ptr>& grad_outputs) {
    auto& go = grad_outputs[0];
    auto am = saved_for_backward_[0];
    auto in = saved_for_backward_[1];

    int nd = in->ndim();
    int total_C, H, W;
    if (nd == 4) {
        total_C = in->dim(0) * in->dim(1);
        H = in->dim(2); W = in->dim(3);
    } else if (nd == 3) {
        total_C = in->dim(0);
        H = in->dim(1); W = in->dim(2);
    } else {
        total_C = 1;
        H = in->dim(0); W = in->dim(1);
    }

    int OH_ = OH(H), OW_ = OW(W);

    auto in_shape = in->shape();
    if (!bwd_cache_ || bwd_cache_->shape() != in_shape || bwd_cache_->dtype() != go->dtype()) {
        bwd_cache_ = Tensor::create(in_shape, go->dtype());
    }
    auto gi = bwd_cache_;

    auto& dev = Device::instance();
    if (dev.gpu_ok() && go->dtype() == DType::Float16) {
        cl_kernel k = dev.get_kernel("pool_bwd");

        dev.acquire(*go);
        dev.acquire(*am);
        dev.acquire(*gi);

        int idx = 0;
        detail::sArg(k, idx, go->gpu_buf());
        detail::sArg(k, idx, am->gpu_buf());
        detail::sArg(k, idx, gi->gpu_buf());
        int ar[] = {total_C, H, W, OH_, OW_};
        detail::sInt(k, idx, ar, 5);

        size_t gs[3] = {(size_t)W, (size_t)H, (size_t)total_C};
        clEnqueueNDRangeKernel(dev.queue(), k, 3, nullptr, gs, nullptr, 0, nullptr, nullptr);

        dev.release(*go);
        dev.release(*am);
        dev.release(*gi);
    } else {
        // CPU fallback
        auto* gop = go->f32();
        auto* amp = am->i32();
        auto* gip = gi->f32();
        memset(gip, 0, gi->bytes());
        for (int c = 0; c < total_C; c++)
            for (int oh = 0; oh < OH_; oh++)
                for (int ow = 0; ow < OW_; ow++) {
                    int idx_ = (c * OH_ + oh) * OW_ + ow;
                    int pos = amp[idx_];
                    int r = pos / kw_, kc = pos % kw_;
                    int hi = oh * stride_ - pad_ + r;
                    int wi = ow * stride_ - pad_ + kc;
                    if (hi >= 0 && hi < H && wi >= 0 && wi < W)
                        gip[(c * H + hi) * W + wi] = gop[idx_];
                }
    }

    saved_for_backward_.clear();
    return {gi};
}

} // namespace nn
