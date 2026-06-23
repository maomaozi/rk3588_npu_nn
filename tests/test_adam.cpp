#include "test_common.hpp"
#include "nn/ops/linear_gpu.hpp"
#include "nn/ops/linear.hpp"
#include "nn/adam.hpp"
#include "nn/device.hpp"
#include <vector>
#include <memory>
using namespace nn;

// 对常数梯度 g=1 (wd=0): t 步后 mhat/sqrt(vhat) ≈ 1，每步 ΔW ≈ -lr。
// 据此可精确预测权重位移，验证 adam_w / adam_wt_fuse / adam_bias 三个内核。

static void set_grad1(Tensor::Ptr g) { int n=g->numel(); for(int i=0;i<n;i++) g->f32()[i]=1.0f; }

// adam_w (GPU 路径, W 连续 [out,in])
static void t_adam_w() {
    Device::instance().init();
    if(!Device::instance().gpu_ok()) SKIP("no gpu");
    auto op = std::make_shared<LinearGpu>(4,3,false,false);
    int n = op->params_[0]->numel();
    std::vector<float> W0(n);
    for(int i=0;i<n;i++) W0[i]=(float)op->params_[0]->f16()[i];
    set_grad1(op->grad_params_[0]);
    Adam opt(0.1f);
    opt.step({op});
    Device::instance().finish();
    CHECK_EQ(opt.step_count(), 1);
    for(int i=0;i<n;i++) CHECK_CLOSE((float)op->params_[0]->f16()[i], W0[i]-0.1f, 2e-2f);
}

// adam_bias (偏置路径)
static void t_adam_bias() {
    Device::instance().init();
    if(!Device::instance().gpu_ok()) SKIP("no gpu");
    auto op = std::make_shared<LinearGpu>(4,3,true,false);
    int n = op->params_[1]->numel();
    std::vector<float> b0(n);
    for(int i=0;i<n;i++) b0[i]=(float)op->params_[1]->f16()[i];
    set_grad1(op->grad_params_[1]);
    set_grad1(op->grad_params_[0]);  // 权重梯度也置 1，避免未初始化
    Adam opt(0.1f);
    opt.step({op});
    Device::instance().finish();
    for(int i=0;i<n;i++) CHECK_CLOSE((float)op->params_[1]->f16()[i], b0[i]-0.1f, 2e-2f);
}

// adam_wt_fuse (Linear NPU 路径, W 带 Wstride padding)
static void t_adam_fused() {
    Device::instance().init();
    if(!Device::instance().gpu_ok()) SKIP("no gpu");
    int in=4, out=3, Kp=32;  // up(4,32)=32
    auto op = std::make_shared<Linear>(in,out,false,false);
    std::vector<float> W0(out*Kp);
    for(int i=0;i<out*Kp;i++) W0[i]=(float)op->params_[0]->f16()[i];
    set_grad1(op->grad_params_[0]);   // dW 连续 [out,in]
    Adam opt(0.1f);
    opt.step({op});
    Device::instance().finish();
    // 仅有效 (o,i) 被更新；padding 区不变
    for(int o=0;o<out;o++)
        for(int i=0;i<in;i++)
            CHECK_CLOSE((float)op->params_[0]->f16()[o*Kp+i], W0[o*Kp+i]-0.1f, 2e-2f);
}

// 多步: 常数梯度下 2 步后 ΔW ≈ -0.2, 且 t 递增
static void t_two_steps() {
    Device::instance().init();
    if(!Device::instance().gpu_ok()) SKIP("no gpu");
    auto op = std::make_shared<LinearGpu>(4,3,false,false);
    int n = op->params_[0]->numel();
    std::vector<float> W0(n);
    for(int i=0;i<n;i++) W0[i]=(float)op->params_[0]->f16()[i];
    Adam opt(0.1f);
    set_grad1(op->grad_params_[0]); opt.step({op});
    Device::instance().finish();   // 同步 GPU 清零，再从 CPU 重写梯度 (真实训练中梯度由 GPU backward 产生，无需此步)
    set_grad1(op->grad_params_[0]); opt.step({op});
    Device::instance().finish();
    CHECK_EQ(opt.step_count(), 2);
    for(int i=0;i<n;i++) CHECK_CLOSE((float)op->params_[0]->f16()[i], W0[i]-0.2f, 3e-2f);
}

// 梯度被清零 (与 SGD 行为一致)
static void t_grad_zeroed() {
    Device::instance().init();
    if(!Device::instance().gpu_ok()) SKIP("no gpu");
    auto op = std::make_shared<LinearGpu>(4,3,false,false);
    set_grad1(op->grad_params_[0]);
    Adam opt(0.1f);
    opt.step({op});
    Device::instance().finish();
    int n = op->grad_params_[0]->numel();
    for(int i=0;i<n;i++) CHECK_CLOSE(op->grad_params_[0]->f32()[i], 0.0f, 1e-6f);
}

int main() {
    std::cout << "=== test_adam ===\n";
    RUN_TEST(t_adam_w,     "adam_w_step");
    RUN_TEST(t_adam_bias,  "adam_bias_step");
    RUN_TEST(t_adam_fused, "adam_wt_fuse_step");
    RUN_TEST(t_two_steps,  "two_steps");
    RUN_TEST(t_grad_zeroed,"grad_zeroed");
    std::cout << "\nResults: " << _tests_passed << " passed, "
              << _tests_failed << " failed, " << _tests_skipped << " skipped\n";
    return _tests_failed > 0 ? 1 : 0;
}
