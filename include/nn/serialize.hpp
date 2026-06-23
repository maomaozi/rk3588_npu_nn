#pragma once
/**
 * 权重序列化 —— 保存/加载计算图的可训练参数与持久缓冲
 *
 * 按 Graph 中 op 的顺序、每个 op 内 params_ 再 persistent_buffers() 的顺序读写，
 * 加载到结构相同的图(positional 匹配，无需层名)。
 *
 * 保存精度(save_dtype)：
 *   Float32 —— 写 fp32 主权重(真精度；训练中混合精度维护的 master)。
 *   Float16 —— 写 fp16 计算权重(体积减半)。
 * 持久缓冲(如 BatchNorm running_mean/var)按其原生 dtype 原样读写，不受 save_dtype 影响。
 *
 * 加载时：参数同时写回 fp16 计算权重与 fp32 主权重，并调用 sync_derived_weights()
 * 重建转置权重 WT，使前向/继续训练均正确。
 */
#include "nn/graph.hpp"

#include <string>

namespace nn {

/// 保存全部权重到 path。save_dtype 仅作用于可训练参数。
void save_weights(const Graph& g, const std::string& path,
                  DType save_dtype = DType::Float32);

/// 从 path 加载权重到结构相同的图。
void load_weights(Graph& g, const std::string& path);

} // namespace nn
