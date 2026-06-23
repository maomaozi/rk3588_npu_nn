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

每个算子有独立单元测试，CPU 参考实现对比验证：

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
| test_graph | 图构建/前向/重置 |
| test_integration | CNN 端到端前向+反向无崩溃 |

## 算子清单

### 基础算子

#### ReLU
```cpp
#include "nn/ops/relu.hpp"

ReLU relu;
auto out = relu.forward({input})[0];       // out = max(0, in)
auto grad = relu.backward({grad_out})[0];   // mask grad where in <= 0
```

#### MaxPool2D
```cpp
#include "nn/ops/maxpool2d.hpp"

MaxPool2D pool(2, 2, 0);  // kernel=2, stride=2, pad=0
auto out = pool.forward({input})[0];        // [B,C,H,W] → [B,C,H/2,W/2]
auto grad = pool.backward({grad_out})[0];   // 按 argmax 散射梯度
```

#### Flatten
```cpp
#include "nn/ops/flatten.hpp"

Flatten flat(1);  // start_dim=1
auto out = flat.forward({input})[0];        // [B,C,H,W] → [B,C*H*W]
auto grad = flat.backward({grad_out})[0];   // 恢复原始形状（零拷贝视图）
```

#### Add / Mul（逐元素）
```cpp
#include "nn/ops/elementwise.hpp"

Add add;
auto out = add.forward({a, b})[0];          // out = a + b
auto grads = add.backward({grad_out});       // 梯度直传两个输入

Mul mul;
auto out = mul.forward({a, b})[0];          // out = a ⊙ b
auto grads = mul.backward({grad_out});       // ga=go⊙b, gb=go⊙a
```

### NPU 加速算子

#### Linear（全连接层）
```cpp
#include "nn/ops/linear.hpp"

// inf=输入维度, outf=输出维度, bias=是否含偏置, relu=是否接ReLU
Linear fc(784, 128, true, true);

// 自动 He 初始化，权重常驻 DMA-BUF
// 前向: GPU pack → NPU GEMM → GPU bias+激活
auto out = fc.forward({input})[0];

// 反向: dW(NPU GEMM) + db(GPU reduce) + dX(NPU GEMM)
auto grad = fc.backward({grad_out})[0];

// SGD 更新（GPU 原地更新 + 重建转置 WT）
fc.optimizer_step(lr, momentum, weight_decay);
fc.zero_grad();
```

#### Conv2D（二维卷积）
```cpp
#include "nn/ops/conv2d.hpp"

// in_c=输入通道, out_c=输出通道, k=核大小, s=步长, p=padding
Conv2D conv(1, 8, 3, 1, 1);  // 1→8 ch, 3x3, same padding

// 计算分解: GPU im2col→native B + NPU GEMM + GPU scatter(融ReLU)
auto out = conv.forward({input})[0];

// 反向 dW: GPU gather + im2col_t + NPU GEMM + dw_pack (含T段拆分K>8192)
// 反向 dX: GPU packA(WT) + gatherB + NPU GEMM + col2im
auto grad = conv.backward({grad_out})[0];
```

### 训练组件

#### SoftmaxCrossEntropy（损失函数）
```cpp
#include "nn/ops/softmax_ce.hpp"

SoftmaxCrossEntropy loss_fn;

// inputs: logits [B, C] (float16) + labels [B] (int32)
auto loss = loss_fn.forward({logits, labels})[0];
float loss_val = loss->f32()[0];
float acc = loss_fn.accuracy();  // 百分比

// 梯度已在前向中写回 logits DMA-BUF
auto grad_logits = loss_fn.backward({})[0];  // 返回带梯度的 logits
```

#### SGD（优化器）
```cpp
#include "nn/sgd.hpp"

SGD sgd(lr, 0.9f, 1e-4f);  // lr, momentum, weight_decay

// 对 Conv2D/Linear 调用 GPU sgd_w/sgd_bias/wt_build 核
conv1.optimizer_step(lr, 0.9f, 1e-4f);
fc1.optimizer_step(lr, 0.9f, 1e-4f);

// 或批量调用
sgd.step({ops...});
sgd.zero_grad({ops...});
```

#### BatchNorm2D（批归一化）
```cpp
#include "nn/ops/batchnorm2d.hpp"

BatchNorm2D bn(16);  // 16 通道
auto out = bn.forward({input})[0];
auto grad = bn.backward({grad_out})[0];
```

#### Dropout（随机失活）
```cpp
#include "nn/ops/dropout.hpp"

Dropout drop(0.5f);  // 50% 失活率
drop.train();         // 训练模式（随机掩码）
drop.eval();          // 推理模式（直通）
auto out = drop.forward({input})[0];
auto grad = drop.backward({grad_out})[0];
```

## 完整训练示例

推荐使用**手动链式调用**，每个算子独立组合：

```cpp
#include "nn/nn.hpp"
using namespace nn;

int main() {
    Device::instance().init();

    int B = 64;
    auto img    = Tensor::create({B, 1, 28, 28}, DType::Float16);
    auto labels = Tensor::create({B}, DType::Int32);

    // 构建网络
    Conv2D conv1(1, 8, 3, 1, 1);
    ReLU relu1;
    MaxPool2D pool1(2, 2, 0);
    Conv2D conv2(8, 16, 3, 1, 1);
    ReLU relu2;
    MaxPool2D pool2(2, 2, 0);
    Flatten flat;
    Linear fc1(16 * 7 * 7, 128, true, true);
    ReLU relu3;
    Linear fc2(128, 10, true, false);
    SoftmaxCrossEntropy loss_fn;

    SGD sgd(0.01f, 0.9f, 1e-4f);

    // 训练循环
    for (int epoch = 0; epoch < 10; epoch++) {
        for (int bi = 0; bi < num_batches; bi++) {
            // 加载数据到 DMA-BUF
            load_batch(img->f16(), labels->i32());

            // ─── 前向 ───
            auto c1   = conv1.forward({img})[0];
            auto r1   = relu1.forward({c1})[0];
            auto p1   = pool1.forward({r1})[0];
            auto c2   = conv2.forward({p1})[0];
            auto r2   = relu2.forward({c2})[0];
            auto p2   = pool2.forward({r2})[0];
            auto f    = flat.forward({p2})[0];
            auto fc1o = fc1.forward({f})[0];
            auto r3   = relu3.forward({fc1o})[0];
            auto fc2o = fc2.forward({r3})[0];
            auto loss = loss_fn.forward({fc2o, labels})[0];
            Device::instance().finish();  // 等 GPU 完成，读 loss

            float loss_val = loss->f32()[0];
            float acc = loss_fn.accuracy();

            // ─── 反向 ───
            auto g = loss_fn.backward({})[0];
            g = fc2.backward({g})[0];
            g = relu3.backward({g})[0];
            g = fc1.backward({g})[0];
            g = flat.backward({g})[0];
            g = pool2.backward({g})[0];
            g = relu2.backward({g})[0];
            g = conv2.backward({g})[0];
            g = pool1.backward({g})[0];
            g = relu1.backward({g})[0];
            conv1.backward({g});
            Device::instance().finish();  // 确保 GPU 梯度写完

            // ─── SGD 更新 ───
            conv1.optimizer_step(0.01f, 0.9f, 1e-4f);
            conv2.optimizer_step(0.01f, 0.9f, 1e-4f);
            fc1.optimizer_step(0.01f, 0.9f, 1e-4f);
            fc2.optimizer_step(0.01f, 0.9f, 1e-4f);
            Device::instance().finish();  // 确保 SGD 写完权重

            // 清零梯度
            conv1.zero_grad(); conv2.zero_grad();
            fc1.zero_grad(); fc2.zero_grad();
        }
    }
}
```

完整可运行示例见 `examples/mnist_train.cpp`，实测效果：

```
Epoch 1: Train loss=0.1930 acc=94.05% | Val acc=97.29% | 14.9s
Epoch 2: Train loss=0.0690 acc=97.85% | Val acc=98.34% | 29.3s
Epoch 3: Train loss=0.0492 acc=98.50% | Val acc=98.32% | 43.8s
```

## 同步模型

整个训练流程只需要在 **三个边界** 显式同步：

```
前向完成 → dev.finish()  → 读 loss
反向完成 → dev.finish()  → SGD 更新
SGD 完成 → dev.finish()  → 下一轮前向
```

GPU 内部（连续 kernel 之间）和 NPU GEMM（`NpuGemmZc::run()` 内部 `clFinish`）自动保证顺序，无需额外同步。

## 数据类型约定

- **激活、权重**：`Float16`（GPU 内核使用 `half` 类型）
- **梯度、动量**：`Float32`（保证累加精度）
- **argmax**：`Int32`（MaxPool 的 argmax 索引）
- GPU 内核仅处理 Float16 输入；Float32 输入自动走 CPU fallback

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

为避免 NPU 每次 `set_io_mem` 重打包（原有 ~78% 时间花在这上面），所有 NPU 输入/输出由 GPU 内核直接写成 NPU 原生 tiled 布局：

| 矩阵 | 标准布局 | Native 布局 |
|------|---------|-------------|
| A (M×K) | 行主序 | `(K/8, M, 8)` |
| B (K×N) | 行主序 | `(N/16, K/32, 16, 32)` |
| C (M×N) | 行主序 | `(N/4, M, 4)` |

- B 矩阵 K>8192 时自动 T 段拆分（卷积 dW 反向需要）
- GPU 内核：`packA_nat`、`packB_nat`、`im2col_nat`、`scatter_nat`、`gather_nat` 等

## 性能参考（B=64，RK3588）

| 阶段 | 耗时/epoch | 说明 |
|------|-----------|------|
| 全部 NPU+GPU native | ~15s | 当前实现（手动链式） |
| 估计 B=128 | ~8s | 与原始 cnn_train.cpp 一致（~7800 样本/s） |

## 已知问题

### Graph（计算图）暂不可用于训练

`Graph` 类提供了链式添加算子的便利 API：

```cpp
Graph g;
auto c1 = g.add_op(std::make_shared<Conv2D>(1, 8, 3, 1, 1), {img})[0];
auto r1 = g.add_op(std::make_shared<ReLU>(), {c1})[0];
// ...
g.build();
g.forward();
g.backward();
```

**当前限制**：`Graph` 的前向/反向传播不能正确驱动训练。

#### 根因分析

`add_op()` 在算子加入图时 **立即执行（eager）前向**，此时输入数据尚未加载（全零），产生无意义的中间张量。训练循环中 `g.forward()` 重新执行时，节点连接更新逻辑 `nodes_[i+1].inputs[0] = nodes_[i].outputs[0]` 存在两个缺陷：

1. **多输入节点连接断裂**：只更新了紧邻下游节点的第一个输入。如 `SoftmaxCrossEntropy` 需要 `{logits, labels}` 两个输入，传播只重连了 `logits`，`labels` 的引用关系可能不正确。

2. **GPU 梯度同步缺失**：`g.backward()` 内部的 `dw_pack_nat` 等 GPU 内核将梯度写入 DMA-BUF 后，紧接着 `sgd.step()` 的 `sgd_w` 内核读取同一缓冲区。`g.backward()` 末尾虽有 `clFinish()`，但在图的多层嵌套调用中，部分 GPU 写操作可能未被正确刷出缓存，导致 SGD 读到旧梯度值（始终为 0），权重无法更新。

#### 现象

使用 Graph 训练时：
- Loss 始终 ≈ 2.30（ln10），等同于随机猜测
- 每个 epoch 的 train/val metrics 完全一致（小数点后 4 位不变）
- 梯度 `dW` 非零但 SGD 不产生权重更新

#### 临时方案

**使用手动链式调用替代 Graph**（如上文示例）。算子库本身完全正确，手动链式在关键同步边界显式调用 `dev.finish()` 即可正常训练。

#### 修复方向

- 将 `add_op` 改为完全惰性（仅在 `forward()` 时执行）
- 建立正确的节点间数据流图（producer→consumer 边表）
- 在 `backward()` 末尾增加强制 `clFinish` + NPU mem_sync

## 许可

MIT
