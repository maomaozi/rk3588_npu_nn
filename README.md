# nn —— RK3588 NPU+GPU 零拷贝神经网络算子库

在 RK3588（Mali-G610 GPU + 3 核 NPU）上从零实现的模块化神经网络算子库。每个算子独立封装，可自由拼装成任意网络结构。

**核心设计**：矩阵乘法走 NPU，其余所有算子走 GPU，所有张量用 DMA-BUF 在 CPU/NPU/GPU 间共享，全程零拷贝。

## 硬件依赖

- RK3588（Orange Pi 5 Plus 或同类开发板）
- `/dev/dma_heap/system-uncached`（必须 uncached，避免 GPU↔NPU 一致性 bug）
- Mali-G610 GPU（需 `cl_arm_import_memory` 扩展）
- NPU（librknnrt，需 `rknn_matmul_api.h`）

## 编译

```bash
mkdir build && cd build
cmake .. -DNN_BUILD_TESTS=ON -DNN_BUILD_EXAMPLES=ON
make -j$(nproc)
```

依赖：`librknnrt`、OpenCL、CLBlast（可选 GPU GEMM 回退）、OpenMP、zlib

## 测试

```bash
cd build && ctest -j4
```

12 个独立单元测试，CPU 参考实现对比验证：

| 测试 | 覆盖内容 |
|------|---------|
| test_tensor | 创建、reshape、flatten、view、dtype |
| test_relu | 前向/反向，GPU 与 CPU 结果对比 |
| test_maxpool2d | argmax 正确性，反向散射 |
| test_flatten | 零拷贝视图，形状恢复 |
| test_elementwise | Add/Mul 前向与反向 |
| test_linear | 输出形状、参数管理 |
| test_conv2d | same/valid padding、输出形状 |
| test_softmax_ce | 完美预测/错误预测/梯度校验 |
| test_batchnorm2d | 输出形状、参数管理 |
| test_dropout | 推理直通/训练模式 |
| test_graph | 多输入连接/权重变化/数据流/梯度流 (9 个子测试) |
| test_integration | CNN 端到端前向+反向无崩溃 |

## 算子清单

### 基础算子

| 算子 | 调用 | 说明 |
|------|------|------|
| ReLU | `relu.forward({in})[0]` | `out = max(0, in)`，GPU 内核 |
| MaxPool2D | `pool.forward({in})[0]` | `[B,C,H,W] → [B,C,H/2,W/2]`，2×2 stride=2 |
| Flatten | `flat.forward({in})[0]` | `[B,C,H,W] → [B,C*H*W]`，零拷贝视图 |
| Add / Mul | `add.forward({a,b})[0]` | 逐元素加减乘，GPU 内核 |
| BatchNorm2D | `bn.forward({in})[0]` | 通道级归一化，GPU 归约 |
| Dropout | `drop.forward({in})[0]` | 训练随机失活，推理直通 |

### NPU 加速算子

| 算子 | 调用 | 说明 |
|------|------|------|
| Linear | `fc.forward({in})[0]` | GPU pack → NPU GEMM → GPU bias+激活 |
| Conv2D | `conv.forward({in})[0]` | GPU im2col → NPU GEMM → GPU scatter（融 ReLU） |

> **注意**：Conv2D 和 Linear（`relu=true`）已内部融合 ReLU，Graph 中无需额外添加 ReLU 层。

### 训练组件

| 组件 | 说明 |
|------|------|
| SoftmaxCrossEntropy | CPU softmax+CE，梯度写回 logits DMA-BUF |
| SGD | GPU 原地更新权重（sgd_w/sgd_bias）+ 重建转置 WT |

## 训练示例

完整可运行示例见 `examples/mnist_train.cpp`，使用 Graph API：

```cpp
#include "nn/nn.hpp"
using namespace nn;

int main() {
    Device::instance().init();
    int B = 128;

    auto img    = Tensor::create({B, 1, 28, 28}, DType::Float16);
    auto labels = Tensor::create({B}, DType::Int32);

    // 构建计算图
    Graph g;
    auto c1   = g.add_op(std::make_shared<Conv2D>(1, 8, 3, 1, 1), {img})[0];
    auto p1   = g.add_op(std::make_shared<MaxPool2D>(2, 2, 0), {c1})[0];
    auto c2   = g.add_op(std::make_shared<Conv2D>(8, 16, 3, 1, 1), {p1})[0];
    auto p2   = g.add_op(std::make_shared<MaxPool2D>(2, 2, 0), {c2})[0];
    auto f    = g.add_op(std::make_shared<Flatten>(), {p2})[0];
    auto fc1  = g.add_op(std::make_shared<Linear>(16*7*7, 128, true, true), {f})[0];
    auto fc2  = g.add_op(std::make_shared<Linear>(128, 10, true, false), {fc1})[0];
    auto loss = g.add_op(std::make_shared<SoftmaxCrossEntropy>(), {fc2, labels})[0];
    g.build();

    SGD sgd(0.01f, 0.9f, 1e-4f);

    for (int epoch = 0; epoch < 3; epoch++) {
        for (int bi = 0; bi < num_batches; bi++) {
            load_batch(img->f16(), labels->i32());

            g.forward();  dev.finish();
            float loss_val = loss->f32()[0];

            g.backward();  // 末尾已含 clFinish
            sgd.step(g.ops());  dev.finish();
            sgd.zero_grad(g.ops());
        }
    }
}
```

实测效果（B=128, RK3588）：

```
Epoch 1: Train loss=0.2605 acc=92.08% | Val acc=97.31% | 9.8s
Epoch 2: Train loss=0.0885 acc=97.24% | Val acc=97.57% | 9.8s
Epoch 3: Train loss=0.0645 acc=98.04% | Val acc=98.09% | 9.8s
```

## 性能

| 配置 | 吞吐量 | 耗时/epoch |
|------|--------|-----------|
| B=128, 当前 | **~7,100 samples/s** | 9.8s |
| B=64 | ~5,500 samples/s | 14.9s |
| 原始 cnn_train.cpp (B=128) | ~7,800 samples/s | ~8s |

### 关键优化

- **张量输出缓存**：所有 Op 的 forward/backward 输出张量首次分配后复用，每 epoch DmaBuf 分配从 ~10,000 次降至 ~22 次
- **惰性形状推断** (`Op::infer_output_shapes`)：`add_op` 阶段仅 CPU 推断形状，不启动 GPU 内核
- **多输入节点边表** (`input_sources`)：Graph 正确连接 SoftmaxCrossEntropy 等多输入算子

## 同步模型

训练循环只需三个显式同步边界：

```
前向完成 → dev.finish()  → 读 loss
反向完成 → (graph.backward 内含 clFinish)
SGD 完成 → dev.finish()  → 下一轮前向
```

GPU 内核间由有序命令队列保证顺序；NPU GEMM 内部 `clFinish` + `rknn_mem_sync` 自同步。

## 数据类型约定

- **激活、权重**：`Float16`（GPU 内核使用 `half` 类型）
- **梯度、动量**：`Float32`（保证累加精度）
- **argmax**：`Int32`（MaxPool 的 argmax 索引）

## 零拷贝架构

```
   CPU (mmap)
    ↕
  DMA-BUF ─── fd ──→ NPU (rknn_create_mem_from_fd)
    ↕
   GPU (clImportMemoryARM + acquire/release)
```

同一块物理内存，三方直接读写。全程无 `clCreateBuffer`、无 `memcpy`。

## NPU Native 布局

为避免 NPU 每次 `set_io_mem` 重打包，所有 NPU 输入/输出由 GPU 内核直接写成原生 tiled 布局：

| 矩阵 | 标准布局 | Native 布局 |
|------|---------|-------------|
| A (M×K) | 行主序 | `(K/8, M, 8)` |
| B (K×N) | 行主序 | `(N/16, K/32, 16, 32)` |
| C (M×N) | 行主序 | `(N/4, M, 4)` |

- B 矩阵 K>8192 时自动 T 段拆分（卷积 dW 反向需要）
- GPU 内核：`packA_nat`、`packB_nat`、`im2col_nat`、`scatter_nat`、`gather_nat` 等

## 许可

MIT
