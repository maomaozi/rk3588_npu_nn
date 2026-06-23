#pragma once
/**
 * Graph —— 计算图
 *
 * 链式添加算子 → build 拓扑排序 → forward/backward 顺序执行
 *
 * 使用示例:
 *   Graph g;
 *   auto c1 = g.add<Conv2D>(1, 8, 3, 1, 1, img);
 *   auto r1 = g.add<ReLU>(c1);
 *   auto p1 = g.add<MaxPool2D>(2, r1);
 *   g.build();
 *   g.forward();
 *   g.backward();
 */
#include "nn/op.hpp"

#include <vector>
#include <memory>
#include <string>
#include <functional>

namespace nn {

class Graph {
public:
    Graph() = default;

    /// 添加算子（单输入）
    /// @return 输出张量
    template<typename OpT, typename... Args>
    Tensor::Ptr add(Tensor::Ptr input, Args&&... args) {
        auto op = std::make_shared<OpT>(std::forward<Args>(args)...);
        return add_op(op, {input})[0];
    }

    /// 添加算子（多输入）
    template<typename OpT, typename... Args>
    std::vector<Tensor::Ptr> add_multi(const std::vector<Tensor::Ptr>& inputs, Args&&... args) {
        auto op = std::make_shared<OpT>(std::forward<Args>(args)...);
        return add_op(op, inputs);
    }

    /// 底层：添加算子并记录边
    std::vector<Tensor::Ptr> add_op(OpPtr op, const std::vector<Tensor::Ptr>& inputs);

    /// 拓扑排序并验证图结构
    void build();

    /// 执行前向
    void forward();

    /// 执行反向
    void backward();

    /// 所有算子
    const std::vector<OpPtr>& ops() const { return ops_; }

    /// 拓扑序（build 后有效）
    const std::vector<OpPtr>& topo_order() const { return topo_order_; }

    /// 图输出（最后添加的算子的输出）
    Tensor::Ptr output() const;

    /// 重置中间状态
    void reset();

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

} // namespace nn
