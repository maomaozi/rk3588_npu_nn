/**
 * AvgPool2D 实现 —— GPU 零拷贝，CPU fallback
 */
#include "nn/ops/avgpool2d.hpp"
#include "nn/device.hpp"

#include <cstring>

namespace nn {

AvgPool2D::AvgPool2D(int kernel, int stride, int pad)
    : kh_(kernel), kw_(kernel), sh_(stride), sw_(stride), ph_(pad), pw_(pad) {
    name_ = "avgpool2d";
}

std::vector<Tensor::Ptr> AvgPool2D::forward(const std::vector<Tensor::Ptr>& inputs) {
    auto& in = inputs[0];
    int C, H, W; dims(in, C, H, W);
    int OH_ = OH(H), OW_ = OW(W);

    std::vector<int> out_shape;
    int nd = in->ndim();
    if (nd == 4)      out_shape = {in->dim(0), in->dim(1), OH_, OW_};
    else if (nd == 3) out_shape = {C, OH_, OW_};
    else              out_shape = {OH_, OW_};

    if (!fwd_cache_ || fwd_cache_->shape() != out_shape || fwd_cache_->dtype() != in->dtype())
        fwd_cache_ = Tensor::create(out_shape, in->dtype());
    auto out = fwd_cache_;

    auto& dev = Device::instance();
    if (dev.gpu_ok() && in->dtype() == DType::Float16) {
        cl_kernel k = dev.get_kernel("avgpool");
        dev.acquire(*in); dev.acquire(*out);
        int idx = 0;
        detail::sArg(k, idx, in->gpu_buf());
        detail::sArg(k, idx, out->gpu_buf());
        int ar[] = {C, H, W, OH_, OW_, kh_, kw_, sh_, sw_, ph_, pw_};
        detail::sInt(k, idx, ar, 11);
        size_t gs[3] = {(size_t)OW_, (size_t)OH_, (size_t)C};
        clEnqueueNDRangeKernel(dev.queue(), k, 3, nullptr, gs, nullptr, 0, nullptr, nullptr);
        dev.release(*in); dev.release(*out);
    } else {
        // CPU fallback (f32)
        auto* src = in->f32(); auto* dst = out->f32();
        float inv = 1.0f / (float)(kh_ * kw_);
        for (int c = 0; c < C; c++)
            for (int oh = 0; oh < OH_; oh++)
                for (int ow = 0; ow < OW_; ow++) {
                    float s = 0.0f;
                    for (int r = 0; r < kh_; r++)
                        for (int kc = 0; kc < kw_; kc++) {
                            int hi = oh * sh_ - ph_ + r;
                            int wi = ow * sw_ - pw_ + kc;
                            if (hi >= 0 && hi < H && wi >= 0 && wi < W)
                                s += src[(c * H + hi) * W + wi];
                        }
                    dst[(c * OH_ + oh) * OW_ + ow] = s * inv;
                }
    }

    saved_for_backward_.clear();
    saved_for_backward_.push_back(in);   // 反向需输入形状
    return {out};
}

std::vector<Tensor::Ptr> AvgPool2D::backward(const std::vector<Tensor::Ptr>& grad_outputs) {
    auto& go = grad_outputs[0];
    auto in = saved_for_backward_[0];
    int C, H, W; dims(in, C, H, W);
    int OH_ = OH(H), OW_ = OW(W);

    auto in_shape = in->shape();
    if (!bwd_cache_ || bwd_cache_->shape() != in_shape || bwd_cache_->dtype() != go->dtype())
        bwd_cache_ = Tensor::create(in_shape, go->dtype());
    auto gi = bwd_cache_;

    auto& dev = Device::instance();
    if (dev.gpu_ok() && go->dtype() == DType::Float16) {
        cl_kernel k = dev.get_kernel("avgpool_bwd");
        dev.acquire(*go); dev.acquire(*gi);
        int idx = 0;
        detail::sArg(k, idx, go->gpu_buf());
        detail::sArg(k, idx, gi->gpu_buf());
        int ar[] = {C, H, W, OH_, OW_, kh_, kw_, sh_, sw_, ph_, pw_};
        detail::sInt(k, idx, ar, 11);
        size_t gs[3] = {(size_t)W, (size_t)H, (size_t)C};
        clEnqueueNDRangeKernel(dev.queue(), k, 3, nullptr, gs, nullptr, 0, nullptr, nullptr);
        dev.release(*go); dev.release(*gi);
    } else {
        // CPU fallback (f32): 把每个输出梯度平均散射回窗口
        auto* gop = go->f32(); auto* gip = gi->f32();
        memset(gip, 0, gi->bytes());
        float inv = 1.0f / (float)(kh_ * kw_);
        for (int c = 0; c < C; c++)
            for (int oh = 0; oh < OH_; oh++)
                for (int ow = 0; ow < OW_; ow++) {
                    float g = gop[(c * OH_ + oh) * OW_ + ow] * inv;
                    for (int r = 0; r < kh_; r++)
                        for (int kc = 0; kc < kw_; kc++) {
                            int hi = oh * sh_ - ph_ + r;
                            int wi = ow * sw_ - pw_ + kc;
                            if (hi >= 0 && hi < H && wi >= 0 && wi < W)
                                gip[(c * H + hi) * W + wi] += g;
                        }
                }
    }

    saved_for_backward_.clear();
    return {gi};
}

} // namespace nn
