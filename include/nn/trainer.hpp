#pragma once
/**
 * Trainer —— 训练驱动门面（类 Keras train_on_batch，但保留逐 step 手动推进）
 *
 * 把"构建好的计算图 + 优化器 + 损失节点"组合成一行式的训练/评估步进，
 * 屏蔽用户本不该关心的底层细节：GPU 同步（dev.finish）、损失张量裸指针读取、
 * 损失算子的 downcast、把 ops 传给优化器、forward/backward/step/zero_grad 的固定顺序。
 *
 * 用法（数据照旧零拷贝写入图的输入张量，再驱动一步）:
 *
 *   Graph g;
 *   auto logits = g.chain(img).then<...>()...out();
 *   auto lt = g.add(std::make_shared<SoftmaxCrossEntropy>(), logits, labels);
 *   g.build();
 *
 *   Adam opt(1e-3f);
 *   Trainer trainer(g, opt);          // 自动识别最后一个 Loss 节点
 *
 *   trainer.train();                  // 训练模式
 *   for (...) { load_batch(img, labels); auto r = trainer.train_step(); use(r.loss, r["acc"]); }
 *
 *   trainer.eval();                   // 推理模式
 *   for (...) { load_batch(img, labels); auto r = trainer.eval_step(); use(r.loss, r["acc"]); }
 *
 * 零运行时开销保证：损失节点的 dynamic_cast、损失张量定位均在**构造期**完成并缓存，
 * 每步热路径无 downcast / 容器查找 / 额外分配；finish() 次数与手写循环 1:1。
 *
 * 逃生舱：随时通过 graph() / optimizer() 取回底层对象，回到完全手动控制。
 */
#include "nn/graph.hpp"
#include "nn/loss.hpp"
#include "nn/optimizer.hpp"

#include <vector>
#include <cstring>

namespace nn {

/// 一步训练/评估的结果：标量损失 + 附带指标（如 acc）。
struct StepResult {
    float                   loss = 0.0f;
    std::vector<MetricVal>  metrics;

    /// 按名取指标值，未找到返回 0（便于 r["acc"] 直接累加）。
    float operator[](const char* name) const {
        for (auto& m : metrics)
            if (std::strcmp(m.name, name) == 0) return m.value;
        return 0.0f;
    }
};

class Trainer {
public:
    /// @param g    已 build() 的计算图
    /// @param opt  优化器（Adam/SGD 等）
    /// @param loss_op 损失节点；默认 nullptr 时自动取最后一个可转为 Loss 的算子。
    /// 构造期完成损失节点解析（dynamic_cast 一次）与损失张量定位。
    Trainer(Graph& g, Optimizer& opt, OpPtr loss_op = nullptr);

    /// 一步训练：forward → (读指标) → backward → optimizer.step → zero_grad。
    /// @param collect_metrics 为 false 时跳过前向后的 GPU 同步与损失读取，
    ///        让前向/反向在 GPU 队列上流水线（适合"每 N 步才记录"场景）；
    ///        此时返回的 StepResult.loss 为上一次读取值/0。
    StepResult train_step(bool collect_metrics = true);

    /// 一步评估：仅 forward + 读指标，不计算/应用梯度。
    StepResult eval_step();

    /// 切换全图训练/推理模式（转发到 Graph，带缓存避免重复传播）。
    void train();
    void eval();

    bool is_training() const { return training_; }

    /// 逃生舱：取回底层对象做完全手动控制。
    Graph&     graph()     { return *g_; }
    Optimizer& optimizer() { return *opt_; }

    /// 损失节点（已解析）。
    Loss* loss_node() const { return loss_; }

private:
    StepResult read_metrics() const;

    Graph*      g_;
    Optimizer*  opt_;
    Loss*       loss_  = nullptr;   // 构造期 downcast 一次，之后裸指针
    OpPtr       loss_op_;           // 持有所有权，保证 loss_ 不悬空
    bool        training_ = true;
};

} // namespace nn
