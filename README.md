# nn —— RK3588 NPU+GPU 零拷贝神经网络算子库

在 RK3588（Mali-G610 GPU + 3 核 NPU）上从零实现的模块化神经网络算子库。
每个算子独立封装，可自由拼装成任意网络结构。

**核心设计**：DMA-BUF 在 CPU/NPU/GPU 间共享，全程零拷贝。
GEMM 可选 NPU 或 GPU CLBlast 两种后端，计算图构建时按需选择。

## 硬件依赖

- RK3588（Orange Pi 5 Plus 或同类开发板）
- `/dev/dma_heap/system-uncached`（必须 uncached，避免 GPU↔NPU 一致性 bug）
- Mali-G610 GPU（需 `cl_arm_import_memory` 扩展）
- NPU（librknnrt，需 `rknn_matmul_api.h`）
- CLBlast（可选，GPU GEMM 后端需要）

## 编译

```bash
mkdir build && cd build
cmake .. -DNN_BUILD_TESTS=ON -DNN_BUILD_EXAMPLES=ON
make -j$(nproc)
```

依赖：`librknnrt`、OpenCL、CLBlast（可选）、OpenMP、zlib

## 测试

```bash
cd build && ctest -j4
```

14 个独立单元测试，覆盖所有算子的正确性：

| 测试 | 覆盖内容 |
|------|---------|
| test_tensor | 创建、reshape、flatten、view、dtype |
| test_relu | 前向/反向，GPU 与 CPU 结果对比 |
| test_maxpool2d | argmax 正确性，反向散射 |
| test_flatten | 零拷贝视图，形状恢复 |
| test_elementwise | Add/Mul 前向与反向 |
| test_linear | NPU Linear 输出形状、参数管理 |
| test_conv2d | NPU Conv2D same/valid padding |
| test_softmax_ce | GPU softmax + CE 损失/精度/梯度 |
| test_batchnorm2d | 并行归约前向/反向 |
| test_dropout | 推理直通/训练模式 |
| test_graph | 多输入连接/权重/数据流/梯度流 + chain/add/train-eval (12 个子测试) |
| test_integration | CNN 端到端前向+反向无崩溃 |
| test_linear_gpu | GPU CLBlast Linear 前向/反向/ReLU/SGD |
| test_conv2d_gpu | GPU CLBlast Conv2D 前向/反向 |

## 算子清单

### 张量布局约定

| 张量 | 形状 | 含义 |
|------|------|------|
| 4D 特征图 | `[N, C, H, W]` (NCHW) | N=batch，C=channel，H/W=空间高宽 |
| 2D 张量 | `[B, F]` | B=batch，F=features |
| 标签 | `[B]` | Int32 类别索引 |

激活与权重用 `Float16`，梯度与动量用 `Float32`，索引/标签用 `Int32`。
卷积/池化输出空间尺寸：`OH = (H + 2·pad − k) / stride + 1`（OW 同理）。

### 基础算子

| 算子 | 构造签名 | 参数 | 输入 → 输出 |
|------|---------|------|------------|
| ReLU | `ReLU()` | 无 | `[…]` → 同形状；`out = max(0, in)` |
| MaxPool2D | `MaxPool2D(int k=2, int s=2, int p=0)` | `k` 窗口边长、`s` 步长、`p` padding | `[N,C,H,W]` → `[N,C,OH,OW]`；记录 argmax 供反向散射 |
| Flatten | `Flatten(int start_dim=1)` | `start_dim` 自该维起展平 | `[N,C,H,W]` → `[N, C·H·W]`；纯元数据零拷贝视图 |
| Add / Mul | `Add()` / `Mul()` | 无（两输入） | `(a, b)` 同形状 → 同形状逐元素 `a+b` / `a×b` |
| BatchNorm2D | `BatchNorm2D(int C, float eps=1e-5, float momentum=0.1)` | `C` 通道数、`eps` 数值稳定项、`momentum` running 统计动量 | `[N,C,H,W]` → 同形状；通道级归一化，`gamma/beta` 可训练；`eval()` 用 running_mean/var |
| Dropout | `Dropout(float p=0.5)` | `p` 丢弃概率 | `[…]` → 同形状；训练随机清零并 ×`1/(1−p)`，`eval()` 直通 |

### GEMM 算子（NPU 后端）

| 算子 | 构造签名 | 参数 | 输入 → 输出 |
|------|---------|------|------------|
| Conv2D | `Conv2D(int in_c, int out_c, int k, int s=1, int p=0)` | `in_c`/`out_c` 输入/输出通道、`k` 方形核边长、`s` 步长、`p` padding | `[N, in_c, H, W]` → `[N, out_c, OH, OW]`；**前向 scatter 阶段恒融合 ReLU**（输出已激活） |
| Linear | `Linear(int inf, int outf, bool bias=true, bool relu=true)` | `inf`/`outf` 输入/输出特征、`bias` 是否加偏置、`relu` 前向是否融合 ReLU | `[B, inf]` → `[B, outf]`；前接 4D 须先 `Flatten` |

NPU 路径使用 native tiled 布局（见下文），GPU 负责 pack/scatter，NPU 仅执行 GEMM。

### GEMM 算子（GPU CLBlast 后端）

| 算子 | 构造签名 | 参数 | 输入 → 输出 |
|------|---------|------|------------|
| Conv2dGpu | `Conv2dGpu(int in_c, int out_c, int k, int s=1, int p=0)` | 同 `Conv2D` | 同 `Conv2D`；标准 im2col + CLBlast，**不融合 ReLU**（需显式加 `ReLU` 层） |
| LinearGpu | `LinearGpu(int inf, int outf, bool bias=true, bool relu=true)` | 同 `Linear` | 同 `Linear`；标准行主序 + CLBlast，`relu=true` 时融合 ReLU |

构造参数与 NPU 版本一致，可在同一 `Graph` 中混用。

> **ReLU 融合差异（易踩坑）**：NPU `Conv2D` 输出**恒经 ReLU**；GPU `Conv2dGpu` **不**激活。
> `Linear`/`LinearGpu` 由 `relu` 参数控制。混用时注意据此决定是否显式添加 `ReLU` 层。

### 训练组件

| 组件 | 构造签名 | 输入 → 输出 | 说明 |
|------|---------|------------|------|
| SoftmaxCrossEntropy | `SoftmaxCrossEntropy()` | `(logits [B,C] f16, labels [B] i32)` → `loss [1] f32` | 前向一次算 softmax+CE+梯度（写回 logits）+`accuracy()`；反向直接返回 |
| SGD | `SGD(float lr, float momentum=0.9, float weight_decay=1e-4)` | `step(ops)` / `zero_grad(ops)` | GPU 原地更新 DMA-BUF 驻留权重 |

## 构图 API

`Graph` 提供三种可混用的构图风格，全部构建于同一套 `add_op` 底座，零运行时开销：

| 风格 | 适用 | 写法 |
|------|------|------|
| **链式** `chain().then<>()` | 线性主干（最简洁） | `g.chain(x).then<Conv2D>(1,8,3,1,1).then<ReLU>().out()` |
| **单调用** `add(op, in...)` | 分支 / 多输入 | `g.add(std::make_shared<SoftmaxCrossEntropy>(), logits, labels)` |
| **底层** `add_op(op, {in...})` | 多输出算子 | `g.add_op(op, {a, b})` 返回全部输出 |

`then<OpT>(args...)` 把构造参数原样转发给算子构造函数，输入自动取链上当前张量；
`add(op, in...)` 省去 `add_op` 的 `{}` 与 `[0]`，返回首个输出张量。

构图辅助：

- `g.train()` / `g.eval()` —— 一次切换全图 Dropout/BatchNorm 等的训练/推理模式（推理图必备）。
- `g.summary()` —— 打印各层类型、输入来源、输出形状，便于核对构图（纯 CPU）。
- `g.build()` —— 拓扑定序 + 合法性校验（空输入/未分配缓冲在此报错，而非 forward 段错误）+ 首层 dX 死代码消除。

## 训练示例

### NPU 后端（默认）

```cpp
#include "nn/nn.hpp"
using namespace nn;

int main() {
    Device::instance().init();
    int B = 128;

    auto img    = Tensor::create({B, 1, 28, 28}, DType::Float16);
    auto labels = Tensor::create({B}, DType::Int32);

    Graph g;
    // 链式构图：线性主干一条链；多输入的损失层用 add()
    auto logits = g.chain(img)
                    .then<Conv2D>(1, 8, 3, 1, 1)
                    .then<MaxPool2D>(2, 2, 0)
                    .then<Conv2D>(8, 16, 3, 1, 1)
                    .then<MaxPool2D>(2, 2, 0)
                    .then<Flatten>()
                    .then<Linear>(16*7*7, 128, true, true)
                    .then<Linear>(128, 10, true, false)
                    .out();
    auto lt = g.add(std::make_shared<SoftmaxCrossEntropy>(), logits, labels);
    g.build();
    g.train();              // 训练模式（默认）；推理时 g.eval()
    std::cout << g.summary();  // 可选：打印各层类型/连接/输出形状

    SGD sgd(0.01f, 0.9f, 1e-4f);

    for (int epoch = 0; epoch < 3; epoch++) {
        for (int bi = 0; bi < num_batches; bi++) {
            load_batch(img->f16(), labels->i32());

            g.forward();  dev.finish();
            float loss_val = lt->f32()[0];

            g.backward();
            sgd.step(g.ops());  dev.finish();
            sgd.zero_grad(g.ops());
        }
    }
}
```

### 混合 NPU/GPU 后端

大卷积走 NPU，全连接走 GPU——只需替换算子类名：

```cpp
// Conv 保留 NPU，FC 切换为 GPU CLBlast
auto c1  = g.add_op(std::make_shared<Conv2D>(1, 8, 3, 1, 1), {img})[0];   // NPU
auto c2  = g.add_op(std::make_shared<Conv2D>(8, 16, 3, 1, 1), {p1})[0];   // NPU
auto fc1 = g.add_op(std::make_shared<LinearGpu>(16*7*7, 128, true, true), {f})[0]; // GPU
auto fc2 = g.add_op(std::make_shared<LinearGpu>(128, 10, true, false), {fc1})[0];  // GPU
```

或者全部走 GPU：

```cpp
auto c1  = g.add_op(std::make_shared<Conv2dGpu>(1, 8, 3, 1, 1), {img})[0];
auto c2  = g.add_op(std::make_shared<Conv2dGpu>(8, 16, 3, 1, 1), {p1})[0];
auto fc1 = g.add_op(std::make_shared<LinearGpu>(16*7*7, 128, true, true), {f})[0];
auto fc2 = g.add_op(std::make_shared<LinearGpu>(128, 10, true, false), {fc1})[0];
```

完整可运行示例：`examples/mnist_train.cpp`（NPU）、`examples/mnist_mixed.cpp`（混合）、`examples/mnist_gpu.cpp`（GPU）。

## 性能

MNIST CNN 训练（B=128, RK3588），每 epoch（含验证）墙钟：

| 后端配置 | 耗时 | 吞吐量 |
|---------|------|--------|
| NPU (Conv2D + Linear) | ~7.2s | ~8,300 samples/s |
| Mixed (NPU Conv + GPU FC) | ~7.7s | ~7,800 samples/s |
| GPU (Conv2dGpu + LinearGpu) | ~44s | ~1,400 samples/s |

NPU 仍然是性能最优选择。GPU CLBlast 后端适合作为 NPU 不可用时的备选方案，
或在 NPU 被其他任务占用时分担小矩阵 GEMM。

> 瓶颈不在 NPU 计算（~2.1s/epoch），而在 GPU 端将数据打包成 NPU native 布局的 pack/im2col
> 搬运内核。一轮针对性优化（pack 仅 launch 有效线程、首层 dX 图级死代码消除、`im2col_t_nat`
> 消除每线程整数除法）将 `gpu_sync` 由 ~5.6s 降至 ~3.8s/epoch，端到端较早期版本（~9.6s）
> 提升约 27%。剖析用 `PROF=1 ./build/examples/mnist_train`；微基准见仓库根目录 `bench_*.cpp`。

其余优化：pack 权重缓存（仅 SGD 后重 pack）、OpenCL event 精准同步、BatchNorm 并行归约、
SGD+转置融合内核、GPU SoftmaxCE、张量输出缓存复用、`add_op` 惰性形状推断（不启动内核）。

## 同步模型

训练循环只需三个显式同步边界：

```
前向完成 → dev.finish()  → 读 loss
反向完成 → (graph.backward 内含 clFinish)
SGD 完成 → dev.finish()  → 下一轮前向
```

GPU 内核间由有序命令队列保证顺序。
NPU GEMM 内部通过 OpenCL event 等待写 dA/dB 的 GPU 内核完成后执行 `rknn_mem_sync`。

## 数据类型约定

| 用途 | 类型 | 说明 |
|------|------|------|
| 激活、权重 | `Float16` | GPU 内核使用 `half` |
| 梯度、动量 | `Float32` | 保证累加精度 |
| argmax | `Int32` | MaxPool 索引 |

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

为避免 NPU 每次 `set_io_mem` 重打包，NPU 输入/输出由 GPU 内核直接写成原生 tiled 布局：

| 矩阵 | 标准布局 | Native 布局 |
|------|---------|-------------|
| A (M×K) | 行主序 | `(K/8, M, 8)` |
| B (K×N) | 行主序 | `(N/16, K/32, 16, 32)` |
| C (M×N) | 行主序 | `(N/4, M, 4)` |

- B 矩阵 K>8192 时自动 T 段拆分（卷积 dW 反向需要）
- GPU 内核：`packA_nat`、`packB_nat`、`im2col_nat`、`scatter_nat`、`gather_nat` 等

GPU CLBlast 后端不需要 native 布局，使用标准行主序直接调用 CLBlast GEMM。

## GPU 内核清单

| 内核 | 用途 | 后端 |
|------|------|------|
| `relu_fwd/bwd` | ReLU 激活 | 通用 |
| `pool/pool_bwd` | 最大池化 + argmax | 通用 |
| `add_fwd/mul_fwd` | 逐元素运算 | 通用 |
| `dropout_fwd/bwd` | Dropout | 通用 |
| `bn_reduce_mean/var` | BN 并行归约 | 通用 |
| `bn_fwd/bwd` | BN 标准化 + 反向 | 通用 |
| `softmax_ce_fwd` | GPU Softmax + CE | 通用 |
| `sgd_w / sgd_bias` | 权重更新 | 通用 |
| `sgd_wt_fuse` | SGD + 转置融合 | NPU |
| `wt_build` | 权重转置重建 | NPU |
| `packA_nat / packB_nat` | 标准 → native A/B | NPU |
| `im2col_nat / im2col_t_nat` | 输入 → native B | NPU |
| `scatter_nat / gather_nat` | native C ↔ 标准 | NPU |
| `gatherB_nat / dw_pack_nat` | 梯度 ↔ native | NPU |
| `bias_act_nat / unpack_nat` | native C → 输出 | NPU |
| `col2im_nat` | native C → 输入梯度 | NPU |
| `transposeA_nat` | 转置 → native A | NPU |
| `reduce_db` | bias 梯度归约 | 通用 |
| `im2col_std / col2im_std` | 标准 im2col/col2im | GPU |
| `bias_act_std` | bias + ReLU（标准布局） | GPU |
| `acc_fp16_to_fp32` | FP16 → FP32 累积 | GPU |
| `linear_fwd_direct` | 小矩阵 GPU 直算 | GPU |
| `linear_bwd_dx/dw_direct` | 小矩阵 GPU 反向 | GPU |

## 许可

MIT
