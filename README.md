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
| test_graph | 多输入连接/权重变化/数据流/梯度流 (9 个子测试) |
| test_integration | CNN 端到端前向+反向无崩溃 |
| test_linear_gpu | GPU CLBlast Linear 前向/反向/ReLU/SGD |
| test_conv2d_gpu | GPU CLBlast Conv2D 前向/反向 |

## 算子清单

### 基础算子

| 算子 | 图构建 | 说明 |
|------|--------|------|
| ReLU | `make_shared<ReLU>()` | `out = max(0, in)`，GPU 内核 |
| MaxPool2D | `make_shared<MaxPool2D>(2, 2, 0)` | `[B,C,H,W] → [B,C,H/2,W/2]` |
| Flatten | `make_shared<Flatten>(1)` | 零拷贝视图 |
| Add / Mul | `make_shared<Add/Mul>()` | 逐元素运算，GPU 内核 |
| BatchNorm2D | `make_shared<BatchNorm2D>(C)` | 通道级归一化，GPU 并行归约 |
| Dropout | `make_shared<Dropout>(0.5)` | 训练随机失活，推理直通 |

### GEMM 算子（NPU 后端）

| 算子 | 图构建 | 说明 |
|------|--------|------|
| Conv2D | `make_shared<Conv2D>(in_c, out_c, k, s, p)` | im2col + NPU GEMM + scatter |
| Linear | `make_shared<Linear>(inf, outf, bias, relu)` | pack + NPU GEMM + bias+激活 |

NPU 路径使用 native tiled 布局（见下文），GPU 负责 pack/scatter，NPU 仅执行 GEMM 计算。

### GEMM 算子（GPU CLBlast 后端）

| 算子 | 图构建 | 说明 |
|------|--------|------|
| Conv2dGpu | `make_shared<Conv2dGpu>(in_c, out_c, k, s, p)` | 标准 im2col + CLBlast GEMM |
| LinearGpu | `make_shared<LinearGpu>(inf, outf, bias, relu)` | 标准行主序 + CLBlast GEMM |

GPU 路径使用标准行主序布局，无需 native tiled packing/unpacking，无 NPU 跨设备同步开销。
构造函数参数与 NPU 版本一致，可在同一 Graph 中混合使用。

> **注意**：`Conv2D` 和 `Linear`（`relu=true`）内部融合了 ReLU，Graph 中无需额外添加 ReLU 层。
> `Conv2dGpu` 和 `LinearGpu` 不融合 ReLU，需要显式添加 ReLU 层（或设置 `relu=true`）。

### 训练组件

| 组件 | 说明 |
|------|------|
| SoftmaxCrossEntropy | GPU workgroup-per-row softmax + CE + 梯度原地写回 |
| SGD | GPU 原地更新权重（sgd_w / sgd_wt_fuse / sgd_bias） |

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

> NPU 路径经下方"瓶颈定位与优化"一轮迭代后，相比早期版本（~9.6s/epoch）提升约 27%。
> 剖析发现瓶颈不在 NPU 计算（~2.1s/epoch），而在 GPU 端把数据打包成 NPU native 布局的
> pack/im2col 搬运内核（`PROF=1 ./build/examples/mnist_train` 可看 NPU GEMM 内部分解：
> `gpu_sync` 即等待这些 GPU 内核的时间，曾达 ~5.6s/epoch）。

### 已实施的优化

- **Pack 权重缓存**：`packA_nat(W)` / `packB_nat(WT)` 仅在 SGD 更新权重后执行一次
- **OpenCL Event 同步**：`clWaitForEvents` 精准等待，替代全局 `clFinish` 排空
- **BatchNorm2D 并行归约**：C 个工作组树形归约，替代单线程串行
- **SGD + 转置融合**：`sgd_wt_fuse` 内核一次完成权重更新和转置
- **GPU SoftmaxCE**：workgroup-per-row 并行计算 softmax + CE + 梯度
- **张量输出缓存**：首次分配后复用（含 Conv 输出与 MaxPool 的 argmax），每 epoch DMA-BUF 分配降至 ~20 次量级
- **惰性形状推断**：`add_op` 阶段仅 CPU 推断形状，不启动 GPU 内核

### 瓶颈定位与优化（GPU pack/im2col 搬运内核）

native 布局 pack 内核（`im2col_nat` / `im2col_t_nat` / `gatherB_nat` 等）是 GPU 端主要开销。
针对性优化（`gpu_sync` 5.6s → 3.8s/epoch，−32%）：

- **仅启动有效线程**：native pack 把 K 维补齐到 32 的倍数（如 conv1 `Kdim=9→32`，72% 线程在写零）。
  零填充区改由 `NpuGemmZc::init` 一次性预置零保持，pack 内核只 launch 有效线程
  （`gs` 维度 `Kp→Kdim`、`OCp→Co` 等）。conv1 `im2col_nat` 提速 **9.3×**。
- **图级死代码消除**：首层（输入全为外部）的输入梯度 dX 不被任何节点消费 →
  `Op::needs_input_grad_` 由 `Graph::build` 自动置位，`Conv2D`/`Linear` 反向跳过整段 dX
  （省一次 NPU 往返 + pack + col2im）。
- **`im2col_t_nat` 内核重写**（通用，适配任意 Ci/kernel/stride/pad）：
  闭式 `segStart = seg·Nl·SEG`（消除 per-thread 循环）+ kernel-index 解码表
  `ndec[n]={c,r,kc}`（`Conv2D` 构造时填一次，消除每线程 `c/r/kc` 运行时整数除法，
  Mali 无硬件整数除法）+ `SEG/32/16` 改用 2 的幂移位。多尺寸实测 1.1–3×。

> 微基准 `bench_kernels.cpp` / `bench_compare.cpp` / `bench_im2colt.cpp`（profiling 队列，
> 逐内核多尺寸计时 + 正确性校验）位于仓库根目录，可独立编译复跑。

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
