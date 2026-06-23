/**
 * Graph 实现 —— 计算图拓扑排序与前向/反向执行
 */
#include "nn/graph.hpp"
#include "nn/device.hpp"

#include <algorithm>
#include <stdexcept>

namespace nn {

std::vector<Tensor::Ptr> Graph::add_op(OpPtr op, const std::vector<Tensor::Ptr>& inputs) {
    Node node;
    node.op = op;
    node.inputs = inputs;
    // 不在此处 eagerly forward —— 延迟到 build() 后由 forward() 统一执行
    // 但为了链式 API 能获取输出形状，运行一次"干跑"来确定输出 tensor 的形状
    // 这里使用 forward() 来获取输出形状，之后 forward() 会重新运行
    node.outputs = op->forward(inputs);
    nodes_.push_back(node);
    ops_.push_back(op);
    return node.outputs;
}

void Graph::build() {
    topo_order_ = ops_;
}

void Graph::forward() {
    // 线性图：每个节点的输出成为下一个节点的输入
    // 重新运行所有节点，确保数据流正确传播
    for (size_t i = 0; i < nodes_.size(); i++) {
        nodes_[i].outputs = nodes_[i].op->forward(nodes_[i].inputs);
        // 传播输出到下游节点
        if (i + 1 < nodes_.size() && !nodes_[i].outputs.empty()) {
            // 简化：将当前输出连接到下一个节点的第一个输入
            if (!nodes_[i + 1].inputs.empty()) {
                nodes_[i + 1].inputs[0] = nodes_[i].outputs[0];
            }
        }
    }
}

void Graph::backward() {
    std::vector<Tensor::Ptr> grad;

    for (int i = static_cast<int>(nodes_.size()) - 1; i >= 0; i--) {
        if (i == static_cast<int>(nodes_.size()) - 1) {
            grad = nodes_[i].op->backward({});
        } else if (!grad.empty()) {
            grad = nodes_[i].op->backward(grad);
        } else {
            break;
        }
        nodes_[i].grad_inputs = grad;
    }

    // 关键同步点：确保所有 GPU 梯度计算完成后再进行 SGD
    // 否则 dw_pack_nat 等 GPU 内核可能尚未写完 dW，导致 SGD 读到旧值
    Device::instance().finish();
}

Tensor::Ptr Graph::output() const {
    if (nodes_.empty()) return nullptr;
    auto& outputs = nodes_.back().outputs;
    if (outputs.empty()) return nullptr;
    return outputs[0];
}

void Graph::reset() {
    nodes_.clear();
    ops_.clear();
    topo_order_.clear();
}

} // namespace nn
