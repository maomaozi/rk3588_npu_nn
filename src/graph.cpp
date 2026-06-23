/**
 * Graph 实现 —— 计算图拓扑排序与前向/反向执行
 *
 * 设计要点:
 * - add_op 仅推断输出形状（纯 CPU），数据值在 forward() 中被覆写
 * - 记录 input_sources 建立节点间数据流关系，修复多输入节点连接
 * - forward 根据 input_sources 重建输入，执行后原地覆写输出张量
 * - backward 末尾强制 clFinish，确保 GPU 梯度写完后再 SGD
 */
#include "nn/graph.hpp"
#include "nn/device.hpp"

#include <algorithm>
#include <stdexcept>
#include <sstream>
#include <iomanip>
#include <typeinfo>
#include <cxxabi.h>
#include <cstdlib>
#include <cstring>
#include <set>

namespace nn {

namespace {
// 创建与 tmpl 同形状/同 dtype 的零张量（zeros_like 仅分配不清零，故显式 memset）
Tensor::Ptr make_zero(const Tensor& tmpl) {
    auto t = Tensor::create(tmpl.shape(), tmpl.dtype());
    std::memset(t->f16(), 0, t->bytes());   // f16() 即基址指针，按字节清零适用所有 dtype
    return t;
}

// acc += g （原地）。GPU f16 走 add_fwd 同址累加，保持与反向其余内核同队列有序；否则 CPU。
void accumulate_into(const Tensor::Ptr& acc, const Tensor::Ptr& g) {
    auto& dev = Device::instance();
    int n = acc->numel();
    if (dev.gpu_ok() && acc->dtype() == DType::Float16 && g->dtype() == DType::Float16) {
        cl_kernel k = dev.get_kernel("add_fwd");
        dev.acquire(*acc); dev.acquire(*g);
        int idx = 0;
        detail::sArg(k, idx, acc->gpu_buf());
        detail::sArg(k, idx, g->gpu_buf());
        detail::sArg(k, idx, acc->gpu_buf());   // out == acc，逐元素同址安全
        detail::sVal(k, idx, n);
        size_t local = 256;
        size_t gs = (((size_t)n + local - 1) / local) * local;
        clEnqueueNDRangeKernel(dev.queue(), k, 1, nullptr, &gs, &local, 0, nullptr, nullptr);
        dev.release(*acc); dev.release(*g);
    } else if (acc->dtype() == DType::Float32) {
        auto* a = acc->f32(); auto* b = g->f32();
        for (int i = 0; i < n; i++) a[i] += b[i];
    } else {
        auto* a = acc->f16(); auto* b = g->f16();
        for (int i = 0; i < n; i++) a[i] = (float16)((float)a[i] + (float)b[i]);
    }
}
} // namespace

namespace {
// 去除 typeid 名字修饰，summary() 用于显示算子类型（冷路径）。
std::string demangle(const char* mangled) {
    int status = 0;
    char* d = abi::__cxa_demangle(mangled, nullptr, nullptr, &status);
    std::string out = (status == 0 && d) ? d : mangled;
    std::free(d);
    // 去掉 nn:: 前缀，简洁显示
    auto pos = out.rfind("::");
    if (pos != std::string::npos) out = out.substr(pos + 2);
    return out;
}
} // namespace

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

    // 构图合法性校验：尽早在 build 阶段报错，而非 forward 中段错误。
    for (size_t i = 0; i < nodes_.size(); i++) {
        auto& node = nodes_[i];
        for (size_t j = 0; j < node.orig_inputs.size(); j++) {
            auto& inp = node.orig_inputs[j];
            // 外部输入必须是已分配缓冲的真实张量（捕获空指针/未初始化占位符）。
            if (node.input_sources[j].first < 0 && (!inp || !inp->has_buf())) {
                std::ostringstream oss;
                oss << "Graph::build: node #" << i << " 的第 " << j
                    << " 个输入既非任何上游算子的输出，也不是有效的外部张量"
                    << "（空指针或未分配缓冲）——可能是构图时传错了张量。";
                throw std::runtime_error(oss.str());
            }
        }
        if (node.outputs.empty()) {
            std::ostringstream oss;
            oss << "Graph::build: node #" << i << " 未产生任何输出张量。";
            throw std::runtime_error(oss.str());
        }
    }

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
    // ── DAG 反向自动微分 ──
    // 按反向拓扑序(节点构造顺序的逆)遍历；每个算子的输入梯度沿 input_sources
    // 回灌到生产者节点对应输出的"梯度累加器"，分叉(fan-out)处求和。
    //
    // 别名处理：算子可能就地修改/复用梯度 buffer（如 ReLU 原地改 go、Add 把同一
    // buffer 同时返回给两个输入）。用 claimed 集合追踪已被"直传"占用的 buffer：
    //   - 首个贡献且 buffer 未占用 → 直传(零拷贝快路径)并占用；
    //   - buffer 已占用 → 分配独立累加器(零初始化)再加，避免污染另一路；
    //   - 后续贡献 → 原地累加。
    // 处理完某节点后释放其输入累加器的占用（已消费，下游可复用为快路径）。
    const int N = static_cast<int>(nodes_.size());
    if (N == 0) { Device::instance().finish(); return; }

    std::vector<std::vector<Tensor::Ptr>> gout(N);
    for (int i = 0; i < N; i++)
        gout[i].assign(nodes_[i].outputs.size(), nullptr);

    std::set<const void*> claimed;   // 已被直传占用的梯度 buffer (按 DmaBuf 指针)

    for (int i = N - 1; i >= 0; i--) {
        auto& node = nodes_[i];
        const int nout = static_cast<int>(node.outputs.size());

        bool any = false;
        for (int k = 0; k < nout; k++) if (gout[i][k]) { any = true; break; }

        std::vector<Tensor::Ptr> gi;
        if (!any) {
            // 无累计梯度：末端损失节点用 backward({}) 自带种子；其余(死输出)跳过。
            if (i == N - 1) gi = node.op->backward({});
            else continue;
        } else {
            std::vector<Tensor::Ptr> go(nout);
            for (int k = 0; k < nout; k++)
                go[k] = gout[i][k] ? gout[i][k] : make_zero(*node.outputs[k]);
            gi = node.op->backward(go);
        }
        node.grad_inputs = gi;

        // 释放本节点输入累加器的占用（已被 backward 消费）
        for (int k = 0; k < nout; k++)
            if (gout[i][k]) claimed.erase(gout[i][k]->shared_buf().get());

        // 回灌输入梯度到各生产者，分叉处累加
        const int M = std::min(gi.size(), node.input_sources.size());
        for (int j = 0; j < M; j++) {
            int src  = node.input_sources[j].first;
            int sout = node.input_sources[j].second;
            if (src < 0) continue;            // 外部输入(图像/标签等)，无需回传
            auto& g = gi[j];
            if (!g) continue;                 // 算子跳过了该输入梯度(如首层 dX)
            const void* key = g->shared_buf().get();
            if (!gout[src][sout]) {
                if (claimed.count(key)) {
                    // buffer 已被占用：独立累加器，避免别名污染
                    auto acc = make_zero(*g);
                    accumulate_into(acc, g);
                    gout[src][sout] = acc;
                } else {
                    gout[src][sout] = g;       // 直传(零拷贝快路径)
                    claimed.insert(key);
                }
            } else {
                accumulate_into(gout[src][sout], g);   // fan-out 累加
            }
        }
    }

    // 关键同步点：确保所有 GPU 梯度计算完成后再进行优化器步进
    Device::instance().finish();
}

void Graph::train() {
    for (auto& op : ops_) op->train();
}

void Graph::eval() {
    for (auto& op : ops_) op->eval();
}

Tensor::Ptr Graph::output() const {
    if (nodes_.empty()) return nullptr;
    auto& outputs = nodes_.back().outputs;
    if (outputs.empty()) return nullptr;
    return outputs[0];
}

std::string Graph::summary() const {
    std::ostringstream oss;
    oss << "Graph: " << nodes_.size() << " ops\n";
    oss << "  idx  layer              inputs        output shape\n";
    oss << "  ---  -----------------  ------------  ------------\n";
    for (size_t i = 0; i < nodes_.size(); i++) {
        auto& node = nodes_[i];
        std::string ty = demangle(typeid(*node.op).name());
        // 输入来源描述
        std::ostringstream src;
        for (size_t j = 0; j < node.input_sources.size(); j++) {
            if (j) src << ",";
            int sn = node.input_sources[j].first;
            if (sn < 0) src << "ext";
            else        src << "#" << sn;
        }
        oss << "  " << std::setw(3) << i << "  ";
        oss.width(0);
        oss << ty;
        for (size_t p = ty.size(); p < 17; p++) oss << ' ';
        std::string s = src.str();
        oss << "  " << s;
        for (size_t p = s.size(); p < 12; p++) oss << ' ';
        oss << "  " << (node.outputs.empty() ? "-" : node.outputs[0]->shape_str()) << "\n";
    }
    return oss.str();
}

void Graph::reset() {
    nodes_.clear();
    ops_.clear();
    topo_order_.clear();
}

} // namespace nn
