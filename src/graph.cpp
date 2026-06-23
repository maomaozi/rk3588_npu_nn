/**
 * Graph 实现 —— 计算图拓扑排序与前向/反向执行
 *
 * 设计要点:
 * - add_op 执行一次前向以获取输出形状（数据值在 forward() 中被覆写）
 * - 记录 input_sources 建立节点间数据流关系，修复多输入节点连接
 * - forward 根据 input_sources 重建输入，执行后原地覆写输出张量
 * - backward 末尾强制 clFinish，确保 GPU 梯度写完后再 SGD
 */
#include "nn/graph.hpp"
#include "nn/device.hpp"

#include <algorithm>
#include <stdexcept>

namespace nn {

std::vector<Tensor::Ptr> Graph::add_op(OpPtr op, const std::vector<Tensor::Ptr>& inputs) {
    Node node;
    node.op = op;
    node.orig_inputs = inputs;

    // 确定每个输入的来源（producer node index, output index）
    // 逆序遍历节点，优先匹配最近的输出
    for (auto& inp : inputs) {
        bool found = false;
        for (int j = static_cast<int>(nodes_.size()) - 1; j >= 0; j--) {
            for (int k = 0; k < static_cast<int>(nodes_[j].outputs.size()); k++) {
                if (inp == nodes_[j].outputs[k]) {
                    node.input_sources.push_back({j, k});
                    found = true;
                    break;
                }
            }
            if (found) break;
        }
        if (!found) {
            node.input_sources.push_back({-1, -1});  // 外部输入
        }
    }

    // 仅推断输出形状（纯 CPU，不启动 GPU 内核）
    // 数据将在 forward() 中被覆写
    node.outputs = op->infer_output_shapes(inputs);

    nodes_.push_back(node);
    ops_.push_back(op);
    return node.outputs;
}

void Graph::build() {
    topo_order_ = ops_;

    // 死代码消除：若某节点的所有输入都是外部输入 (无上游 producer)，
    // 其输入梯度 dX 不会被任何节点消费，反向时可跳过 dX 计算。
    for (auto& node : nodes_) {
        bool any_internal = false;
        for (auto& src : node.input_sources)
            if (src.first >= 0) { any_internal = true; break; }
        node.op->needs_input_grad_ = any_internal;
    }
}

void Graph::forward() {
    for (size_t i = 0; i < nodes_.size(); i++) {
        // 根据 input_sources 重建运行时输入 —— 修复多输入节点连接
        std::vector<Tensor::Ptr> runtime_inputs;
        runtime_inputs.reserve(nodes_[i].orig_inputs.size());

        for (size_t j = 0; j < nodes_[i].orig_inputs.size(); j++) {
            auto [src_node, src_out] = nodes_[i].input_sources[j];
            if (src_node >= 0) {
                // 来自上游节点的输出 —— 使用 forward 后的实际张量
                runtime_inputs.push_back(nodes_[src_node].outputs[src_out]);
            } else {
                // 外部输入（数据标签等）—— 保持原始引用
                runtime_inputs.push_back(nodes_[i].orig_inputs[j]);
            }
        }

        // 执行前向
        auto actual = nodes_[i].op->forward(runtime_inputs);

        // 将实际输出数据原地覆写到原始输出张量中
        // 这样用户持有的 Tensor::Ptr 引用（c1, r1, f 等）会看到正确数据
        // 配合张量缓存：若 actual 复用同一 DmaBuf，跳过冗余拷贝
        for (size_t k = 0; k < actual.size() && k < nodes_[i].outputs.size(); k++) {
            if (nodes_[i].outputs[k]->shared_buf() != actual[k]->shared_buf()) {
                *nodes_[i].outputs[k] = *actual[k];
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
