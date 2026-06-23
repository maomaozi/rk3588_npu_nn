#pragma once
/**
 * Graph —— 计算图
 *
 * 三种构图风格，可自由混用（全部构建于同一套 add_op 底座之上）:
 *
 *   1) 链式 (推荐，线性网络最简洁):
 *      auto logits = g.chain(img)
 *                     .then<Conv2D>(1, 8, 3, 1, 1)
 *                     .then<ReLU>()
 *                     .then<MaxPool2D>(2, 2, 0)
 *                     .then<Flatten>()
 *                     .then<Linear>(16*7*7, 10, true, false)
 *                     .out();
 *      auto loss = g.add(std::make_shared<SoftmaxCrossEntropy>(), logits, labels);
 *
 *   2) 单调用 add (多输入/分支，省去 {} 与 [0] 噪声):
 *      auto c1 = g.add(std::make_shared<Conv2D>(1, 8, 3, 1, 1), img);
 *      auto lt = g.add(std::make_shared<SoftmaxCrossEntropy>(), fc, labels);
 *
 *   3) 底层 add_op (多输出算子，返回全部输出张量):
 *      auto outs = g.add_op(op, {a, b});
 *
 *   g.build();
 *   g.train();  // 或 g.eval() —— 切换全图 Dropout/BatchNorm 等的训练/推理模式
 *   g.forward(); g.backward();
 */
#include "nn/op.hpp"

#include <vector>
#include <memory>
#include <string>
#include <functional>

namespace nn {

class Graph;

/// 链式构图游标（见 Graph::chain）。持有"当前张量"，then<>() 接一层并前移。
class Chain {
public:
    Chain(Graph* g, Tensor::Ptr cur) : g_(g), cur_(std::move(cur)) {}

    /// 接入一个算子（单输入，取当前张量），构造参数原样转发给算子构造函数。
    template<typename OpT, typename... Args>
    Chain& then(Args&&... args);

    /// 取当前（最后一层）输出张量。
    Tensor::Ptr out() const { return cur_; }
    operator Tensor::Ptr() const { return cur_; }

private:
    Graph* g_;
    Tensor::Ptr cur_;
};

class Graph {
public:
    Graph() = default;

    /// 添加算子（已构造的 op + 可变个输入张量），返回**首个**输出张量。
    /// 省去 add_op 的 {} 与 [0]。多输出算子请用 add_op。
    template<typename... Inputs>
    Tensor::Ptr add(OpPtr op, Inputs... inputs) {
        return add_op(std::move(op), {inputs...})[0];
    }

    /// 起始一条链式构图，input 为链首输入张量。
    Chain chain(Tensor::Ptr input) { return Chain(this, std::move(input)); }

    /// 底层：添加算子并记录边，返回算子的全部输出张量。
    std::vector<Tensor::Ptr> add_op(OpPtr op, const std::vector<Tensor::Ptr>& inputs);

    /// 拓扑排序并验证图结构（形状/连接合法性）。
    void build();

    /// 执行前向
    void forward();

    /// 执行反向
    void backward();

    /// 切换全图训练/推理模式（传播到每个算子，影响 Dropout/BatchNorm 等）。
    void train();
    void eval();

    /// 所有算子
    const std::vector<OpPtr>& ops() const { return ops_; }

    /// 拓扑序（build 后有效）
    const std::vector<OpPtr>& topo_order() const { return topo_order_; }

    /// 图输出（最后添加的算子的首个输出）
    Tensor::Ptr output() const;

    /// 打印各层类型、输入来源与输出形状，便于核对构图（纯 CPU，不执行内核）。
    std::string summary() const;

    /// 重置中间状态
    void reset();

    /// 节点数（构造顺序即拓扑序）
    size_t num_nodes() const { return nodes_.size(); }

    /// 测试/调试用：取第 i 个节点 backward 后对各输入的梯度（DAG 反向已正确累加 fan-out）。
    const std::vector<Tensor::Ptr>& node_grad_inputs(size_t i) const { return nodes_[i].grad_inputs; }

private:
    std::vector<OpPtr> ops_;
    std::vector<OpPtr> topo_order_;

    struct Node {
        OpPtr op;
        std::vector<Tensor::Ptr> orig_inputs;            // add_op 时传入的原始输入
        std::vector<std::pair<int,int>> input_sources;   // 每个输入的来源 (node_idx, out_idx)，(-1,-1) 表示外部输入
        std::vector<Tensor::Ptr> outputs;                // add_op 时创建的占位符，forward() 后持有实际输出
        std::vector<Tensor::Ptr> grad_inputs;            // backward 结果
    };
    std::vector<Node> nodes_;
};

template<typename OpT, typename... Args>
Chain& Chain::then(Args&&... args) {
    cur_ = g_->add(std::make_shared<OpT>(std::forward<Args>(args)...), cur_);
    return *this;
}

} // namespace nn
