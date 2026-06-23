#pragma once
/**
 * nn —— RK3588 NPU+GPU 零拷贝神经网络算子库
 *
 * 所有算子实现为独立模块，可链式拼装成计算图。
 * 全部数据通过 DMA-BUF 在 CPU/NPU/GPU 间零拷贝共享。
 */

// 基础设施
#include "nn/dma_buf.hpp"
#include "nn/tensor.hpp"
#include "nn/device.hpp"
#include "nn/npu_gemm_zc.hpp"
#include "nn/op.hpp"
#include "nn/loss.hpp"
#include "nn/graph.hpp"
#include "nn/optimizer.hpp"
#include "nn/sgd.hpp"
#include "nn/adam.hpp"
#include "nn/serialize.hpp"
#include "nn/trainer.hpp"

// 算子
#include "nn/ops/relu.hpp"
#include "nn/ops/maxpool2d.hpp"
#include "nn/ops/flatten.hpp"
#include "nn/ops/elementwise.hpp"
#include "nn/ops/linear.hpp"
#include "nn/ops/conv2d.hpp"
#include "nn/ops/softmax_ce.hpp"
#include "nn/ops/batchnorm2d.hpp"
#include "nn/ops/dropout.hpp"
#include "nn/ops/reshape.hpp"
#include "nn/ops/activations.hpp"
#include "nn/ops/avgpool2d.hpp"
#include "nn/ops/concat.hpp"
#include "nn/ops/mse.hpp"
#include "nn/ops/cross_entropy.hpp"

// GPU CLBlast 算子（可选替代 NPU 路径）
#include "nn/ops/linear_gpu.hpp"
#include "nn/ops/conv2d_gpu.hpp"
