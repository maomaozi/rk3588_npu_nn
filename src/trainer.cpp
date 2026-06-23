/**
 * Trainer 实现 —— 见 trainer.hpp 的设计说明
 *
 * 关键：构造期一次性解析损失节点（dynamic_cast<Loss*>）；
 * train_step / eval_step 的同步点与手写训练循环逐行对应，封装本身零额外开销。
 */
#include "nn/trainer.hpp"
#include "nn/device.hpp"

#include <stdexcept>

namespace nn {

Trainer::Trainer(Graph& g, Optimizer& opt, OpPtr loss_op)
    : g_(&g), opt_(&opt) {
    // 未显式指定损失节点：自动取最后一个可转为 Loss 的算子（即图末端的损失层）。
    if (!loss_op) {
        const auto& ops = g_->ops();
        for (auto it = ops.rbegin(); it != ops.rend(); ++it) {
            if (dynamic_cast<Loss*>(it->get())) { loss_op = *it; break; }
        }
        if (!loss_op)
            throw std::runtime_error(
                "Trainer: 图中未找到损失节点（需有算子继承 nn::Loss，"
                "如 SoftmaxCrossEntropy）；或显式传入 loss_op。");
    }

    loss_ = dynamic_cast<Loss*>(loss_op.get());
    if (!loss_)
        throw std::runtime_error("Trainer: 传入的 loss_op 未继承 nn::Loss。");

    loss_op_ = std::move(loss_op);   // 持有所有权，保证 loss_ 指针存活

    g_->train();   // 与 training_=true 缓存对齐，避免外部遗留的 eval 模式不一致
}

StepResult Trainer::read_metrics() const {
    StepResult r;
    r.loss    = loss_->loss();
    r.metrics = loss_->metrics();
    return r;
}

StepResult Trainer::train_step(bool collect_metrics) {
    g_->forward();

    StepResult r;
    if (collect_metrics) {
        Device::instance().finish();   // 确保前向写完，CPU 可读 loss/指标
        r = read_metrics();
    }

    g_->backward();                    // 末尾已含 finish，梯度就绪
    opt_->step(g_->ops());
    Device::instance().finish();       // 等优化器在 GPU 上更新完权重
    opt_->zero_grad(g_->ops());

    return r;
}

StepResult Trainer::eval_step() {
    g_->forward();
    Device::instance().finish();
    return read_metrics();
}

void Trainer::train() {
    if (!training_) { g_->train(); training_ = true; }
}

void Trainer::eval() {
    if (training_) { g_->eval(); training_ = false; }
}

} // namespace nn
