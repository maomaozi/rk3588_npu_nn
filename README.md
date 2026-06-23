# nn —— RK3588 NPU+GPU 零拷贝神经网络算子库

在 RK3588（Mali-G610 GPU + 3 核 NPU）上从零实现的模块化神经网络算子库。
每个算子独立封装，可自由拼装成任意网络结构（含残差等分支拓扑）。

**核心设计**：DMA-BUF 在 CPU/NPU/GPU 间共享，全程零拷贝。
GEMM 可选 NPU 或 GPU CLBlast 两种后端，计算图构建时按需选择。
计算图为 DAG，反向自动微分在分支汇合处正确累加梯度。
训练为混合精度（fp16 计算 + fp32 主权重），支持权重保存/加载（fp16 或真 fp32）。
高层 `Trainer` 门面提供类 Keras 的 `train_step()` / `eval_step()`，封装 GPU 同步与样板代码而零运行时开销。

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

24 个独立单元测试，覆盖所有算子的正确性、优化器、自动微分、权重序列化与训练驱动：

| 测试 | 覆盖内容 |
|------|---------|
| test_tensor | 创建、reshape、flatten、view、dtype |
| test_relu | 前向/反向，GPU 与 CPU 结果对比 |
| test_maxpool2d | argmax 正确性，反向散射 |
| test_avgpool2d | 任意 kernel/stride/pad 均值，梯度均匀回灌 |
| test_flatten | 零拷贝视图，形状恢复 |
| test_reshape | `-1` 推断、零拷贝、非连续拷贝、反向形状 |
| test_elementwise | Add/Mul 前向与反向 |
| test_concat | 任意 axis 拼接、多输出反向切分 |
| test_activations | Sigmoid/Tanh/LeakyReLU/GELU 前向与反向 |
| test_linear | NPU Linear 输出形状、参数管理 |
| test_conv2d | NPU Conv2D same/valid padding |
| test_softmax_ce | GPU softmax + CE 损失/精度/梯度 |
| test_mse | MSE 损失值与梯度 |
| test_cross_entropy | 概率输入交叉熵（NLL）损失/精度/梯度 |
| test_batchnorm2d | 并行归约前向/反向 |
| test_dropout | 推理直通/训练模式 |
| test_linear_gpu | GPU CLBlast Linear 前向/反向/ReLU/SGD |
| test_conv2d_gpu | GPU CLBlast Conv2D 前向/反向 |
| test_graph | 多输入连接/权重/数据流/梯度流 + chain/add/train-eval |
| test_autograd | DAG 反向：线性链、fan-out 累加、别名安全、残差块 GPU 收敛 |
| test_adam | adam_w/adam_bias/adam_wt_fuse 三内核 + 多步累积 |
| test_serialize | 权重保存/加载：fp32 bit 精确往返、fp16 往返、fp32 优于 fp16、BN running 统计、文件输出、错误处理 |
| test_integration | CNN 端到端前向+反向无崩溃 |
| test_trainer | Trainer 驱动：train_step 收敛、eval 不更新权重、指标语义、**与手写循环逐位等价**、损失节点自动识别 |

## 算子清单

### 张量布局约定

| 张量 | 形状 | 含义 |
|------|------|------|
| 4D 特征图 | `[N, C, H, W]` (NCHW) | N=batch，C=channel，H/W=空间高宽 |
| 2D 张量 | `[B, F]` | B=batch，F=features |
| 标签 | `[B]` | Int32 类别索引 |

前向/反向计算用 `Float16`（激活、计算权重）；梯度、优化器状态及 **fp32 主权重**用 `Float32`；索引/标签用 `Int32`。
即混合精度训练：权重以 fp32 主副本累积更新，每步 cast 出 fp16 供计算（见下文「优化器」）。
卷积/池化输出空间尺寸：`OH = (H + 2·pad − k) / stride + 1`（OW 同理）。

### 基础算子

| 算子 | 构造签名 | 输入 → 输出 |
|------|---------|------------|
| ReLU | `ReLU()` | `[…]` → 同形状；`max(0, in)` |
| Sigmoid / Tanh | `Sigmoid()` / `Tanh()` | `[…]` → 同形状；反向复用输出 |
| LeakyReLU | `LeakyReLU(float negative_slope=0.01)` | `[…]` → 同形状 |
| GELU | `GELU()` | `[…]` → 同形状（tanh 近似） |
| MaxPool2D | `MaxPool2D(int kernel=2, int stride=2, int pad=0)` | `[N,C,H,W]` → `[N,C,OH,OW]`；记录 argmax 供反向散射 |
| AvgPool2D | `AvgPool2D(int kernel=2, int stride=2, int pad=0)` | `[N,C,H,W]` → `[N,C,OH,OW]`；count_include_pad，梯度均匀回灌 |
| Flatten | `Flatten(int start_dim=1)` | `[N,C,H,W]` → `[N, C·H·W]`；纯元数据零拷贝视图 |
| Reshape | `Reshape({dims…})` | `[…]` → 目标形状（允许一个 `-1` 自动推断）；连续时零拷贝 |
| Concat | `Concat(int axis=1)` | N 个张量沿 `axis` 拼接 → 合并张量；反向按各输入尺寸切分 |
| Add / Mul | `Add()` / `Mul()` | `(a, b)` 同形状 → 逐元素 `a+b` / `a×b`（残差相加用 `Add`） |
| BatchNorm2D | `BatchNorm2D(int C, float eps=1e-5, float momentum=0.1)` | `[N,C,H,W]` → 同形状；通道级归一化，`gamma/beta` 可训练；`eval()` 用 running 统计 |
| Dropout | `Dropout(float p=0.5)` | `[…]` → 同形状；训练随机清零并 ×`1/(1−p)`，`eval()` 直通 |

### GEMM 算子（NPU 后端）

| 算子 | 构造签名 | 输入 → 输出 |
|------|---------|------------|
| Conv2D | `Conv2D(int in_c, int out_c, int k, int s=1, int p=0)` | `[N, in_c, H, W]` → `[N, out_c, OH, OW]`；无 bias；**前向 scatter 阶段恒融合 ReLU** |
| Linear | `Linear(int in_features, int out_features, bool bias=true, bool relu=true)` | `[B, in_features]` → `[B, out_features]`；前接 4D 须先 `Flatten` |

NPU 路径使用 native tiled 布局（见下文），GPU 负责 pack/scatter，NPU 仅执行 GEMM。

### GEMM 算子（GPU CLBlast 后端）

| 算子 | 构造签名 | 输入 → 输出 |
|------|---------|------------|
| Conv2dGpu | `Conv2dGpu(int in_c, int out_c, int k, int s=1, int p=0)` | 同 `Conv2D`；标准 im2col + CLBlast，**不融合 ReLU** |
| LinearGpu | `LinearGpu(int in_features, int out_features, bool bias=true, bool relu=true)` | 同 `Linear`；标准行主序 + CLBlast，`relu=true` 时融合 ReLU |

构造参数与 NPU 版本一致，可在同一 `Graph` 中混用。

> **ReLU 融合差异（易踩坑）**：NPU `Conv2D` 输出**恒经 ReLU**；GPU `Conv2dGpu` **不**激活。
> `Linear`/`LinearGpu` 由 `relu` 参数控制。残差主路第二个卷积后不应激活，
> 故残差块主路末段建议用 `Conv2dGpu`，把 ReLU 留到相加之后。

### 训练组件

| 组件 | 构造签名 | 说明 |
|------|---------|------|
| SoftmaxCrossEntropy | `SoftmaxCrossEntropy()` | `(logits [B,C] f16, labels [B] i32)` → `loss [1]`；前向一次算 softmax+CE+梯度(写回 logits)+`accuracy()` |
| CrossEntropy | `CrossEntropy()` | `(probs [B,C] f16, labels [B] i32)` → `loss [1]`；接受**概率**输入的 NLL 交叉熵 |
| MSELoss | `MSELoss()` | `(pred, target)` 同形状 → `loss [1]`；`loss()` 读标量，反向返回 `2(pred−target)/N` |
| SGD | `SGD(float lr, float momentum=0.9f, float weight_decay=1e-4f)` | `step(ops)` / `zero_grad(ops)`；GPU 原地更新 |
| Adam | `Adam(float lr=1e-3f, float beta1=0.9f, float beta2=0.999f, float eps=1e-8f, float weight_decay=0.0f)` | `step(ops)` / `zero_grad(ops)`；偏置校正按全局步数自动计算，GPU 原地更新 |
| Trainer | `Trainer(Graph&, Optimizer&, OpPtr loss_op=nullptr)` | 高层门面：`train_step()` / `eval_step()` 返回 `{loss, metrics}`，封装同步与样板代码（见下文「高层训练 API」） |

`SGD`/`Adam` 均继承 `Optimizer` 抽象基类（`step`/`zero_grad`），接口一致可直接替换；损失算子均实现 `Loss` 接口（`loss()` + `metrics()`）—— 二者共同支撑上层 `Trainer`。
两者复用各算子的 `state_`（Adam 额外惰性分配二阶矩 `state2_`），
并通过 `sgd_wt_fuse`/`adam_wt_fuse` 在更新权重的同时重建 NPU 所需的转置权重。

**fp32 主权重（混合精度）**：优化器在 fp32 主副本（`master_`，首次步进时从 fp16 权重惰性建立）上累积更新，
再 cast 出 fp16 计算权重。这避免了小更新量在 fp16 下的下溢，收敛更稳，并使保存真 fp32 精度成为可能。
前向/反向计算仍是纯 fp16；开销只落在权重规模的优化器步上，实测可忽略。

### 高层训练 API（Trainer）

`Trainer` 把「已 `build()` 的图 + 优化器 + 损失节点」组合成一行式的逐 step 训练/评估，
屏蔽用户本不该关心的底层细节：GPU 同步（`dev.finish`）、损失张量裸指针读取、损失算子
`dynamic_cast`、`opt.step(g.ops())` 耦合，以及 forward/backward/step/zero_grad 的固定顺序。

```cpp
Adam opt(1e-3f);
Trainer trainer(g, opt);          // 自动识别图末端的 Loss 节点（也可显式传入 loss_op）

trainer.train();                  // 训练模式（构造时默认）
auto r = trainer.train_step();    // 前向+反向+更新+清零，一步到位
use(r.loss, r["acc"]);            // 标量损失 + 附带指标（如 accuracy）

trainer.eval();                   // 推理模式
auto v = trainer.eval_step();     // 仅前向 + 读指标，不计算/应用梯度
```

- **零运行时开销**：损失节点的 `dynamic_cast`、损失张量定位均在 `Trainer` **构造期**完成；
  每步热路径无 downcast / 容器查找 / 额外分配，`dev.finish()` 次数与手写循环 1:1
  （`test_trainer` 实测两者每步 loss 逐位相同）。
- **可扩展**：新损失继承 `Loss`、新优化器继承 `Optimizer`，`Trainer` 无需任何改动。
- **保留灵活性**：`trainer.graph()` / `trainer.optimizer()` 随时取回底层对象做完全手动控制；
  旧的 `g.forward()` / `opt.step(g.ops())` 手动 API 完全不变。
- **可选优化**：`train_step(false)` 跳过前向后的同步与指标读取，让前向/反向在 GPU 队列上
  流水线（适合每 N 步才记录指标的场景）。

### 权重保存 / 加载

```cpp
#include "nn/serialize.hpp"

save_weights(g, "model.bin", DType::Float32);  // 保存 fp32 主权重（真精度）；Float16 则体积减半
load_weights(g, "model.bin");                  // 加载到结构相同的图：写回 fp16 计算权重 + fp32 主权重 + 重建 WT
```

- `Float32` 存的是 fp32 主权重（非 fp16 零填充），加载后可继续混合精度训练或推理；`Float16` 体积减半。
- 按 op/参数顺序定位（结构相同即可加载），含 magic 与形状校验，缺文件/结构不符抛异常。
- BatchNorm 的 `running_mean/var` 经 `persistent_buffers()` 一并存取，保证加载后 `eval()` 推理正确。

## 构图 API

`Graph` 提供三种可混用的构图风格，全部构建于同一套 `add_op` 底座，零运行时开销：

| 风格 | 适用 | 写法 |
|------|------|------|
| **链式** `chain().then<>()` | 线性主干（最简洁） | `g.chain(x).then<Conv2D>(1,8,3,1,1).then<ReLU>().out()` |
| **单调用** `add(op, in...)` | 分支 / 多输入 | `g.add(std::make_shared<Add>(), main, skip)` |
| **底层** `add_op(op, {in...})` | 多输出算子 | `g.add_op(op, {a, b})` 返回全部输出 |

构图辅助：

- `g.train()` / `g.eval()` —— 一次切换全图 Dropout/BatchNorm 等的训练/推理模式（推理图必备）。
- `g.summary()` —— 打印各层类型、输入来源、输出形状，便于核对构图（纯 CPU）。
- `g.build()` —— 拓扑定序 + 合法性校验（空输入/未分配缓冲在此报错）+ 首层 dX 死代码消除。

### 分支与残差（DAG）

计算图是任意 DAG：一个张量可被多个算子消费（fan-out），多个分支可用 `Add`/`Concat` 汇合。
前向按 `input_sources` 路由；**反向自动微分按反向拓扑遍历，在 fan-out 处累加各消费者回传的梯度**，
并对就地修改/别名的梯度 buffer 做安全拷贝。线性链保持零拷贝快路径。

```cpp
// 恒等残差块：x 同时喂主路与跳连，相加后激活
auto f = g.chain(x).then<Conv2D>(c,c,3,1,1).then<BatchNorm2D>(c).then<ReLU>()
                   .then<Conv2D>(c,c,3,1,1).then<BatchNorm2D>(c).out();
auto out = g.add(std::make_shared<ReLU>(), g.add(std::make_shared<Add>(), f, x));
```

完整网络见 `examples/mnist_resnet.cpp`。

## 训练示例

```cpp
#include "nn/nn.hpp"
using namespace nn;

int main() {
    auto& dev = Device::instance();
    dev.init();
    int B = 128;

    auto img    = Tensor::create({B, 1, 28, 28}, DType::Float16);
    auto labels = Tensor::create({B}, DType::Int32);

    Graph g;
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
    g.train();                 // 训练模式（默认）；推理时 g.eval()

    Adam opt(1e-3f);           // 或 SGD sgd(0.01f, 0.9f, 1e-4f);
    Trainer trainer(g, opt);   // 高层门面：自动识别损失节点

    for (int epoch = 0; epoch < 3; epoch++) {
        for (int bi = 0; bi < num_batches; bi++) {
            load_batch(img->f16(), labels->i32());

            auto r = trainer.train_step();        // 前向+反向+Adam更新+清零梯度
            float loss_val = r.loss, acc = r["acc"];
        }
    }
    // 需要完全手动控制时，底层 API 不变：
    //   g.forward(); dev.finish(); g.backward(); opt.step(g.ops()); dev.finish(); opt.zero_grad(g.ops());
}
```

混合后端：大卷积走 NPU、全连接走 GPU，只需替换算子类名（`LinearGpu`/`Conv2dGpu` 与 NPU 版可同图混用）。

完整可运行示例：

- `examples/mnist_train.cpp` —— 线性 CNN（NPU Conv + Linear，Adam）。
- `examples/mnist_resnet.cpp` —— 小型 ResNet（恒等残差块 + 1×1 投影残差块），验证 DAG 反向。

## 性能

每 epoch（含验证）墙钟，RK3588：

| 示例 | 配置 | 耗时/epoch | 验证精度 |
|------|------|-----------|---------|
| mnist_train | 线性 CNN，NPU，B=128 | ~7s | ~97.3% |
| mnist_resnet | 小型 ResNet，NPU，B=64 | ~82s | ~98.4% (1 epoch) |

NPU 是 GEMM 的性能最优后端；GPU CLBlast 后端（`Conv2dGpu`/`LinearGpu`）约慢 6×，
适合 NPU 不可用或被占用时的备选。

> CNN 路径瓶颈不在 NPU 计算（~2.1s/epoch），而在 GPU 端将数据打包成 NPU native 布局的
> pack/im2col 搬运内核。针对性优化（pack 仅 launch 有效线程、首层 dX 图级死代码消除、
> `im2col_t_nat` 消除每线程整数除法）将该部分由 ~5.6s 降至 ~3.8s/epoch，端到端较早期提升约 27%。
> 逐元素/归约内核另做了多尺寸调优（激活、ReLU、Dropout 显式 local size，MSE 归约工作组数按
> 元素量自适应），并对逐元素内核（ReLU/Sigmoid/Tanh/LeakyReLU/GELU/Add/Mul/Dropout）做 `half8`
> 向量化：每线程处理 8 元素以填满 Mali-G610 的 128-bit 访存总线（尾部 N%8 标量补齐），
> 实测带宽受限内核加速 ~1.5–2.8×。剖析用 `PROF=1 ./build/examples/mnist_train`；微基准见根目录 `bench_*.cpp`。

其余优化：pack 权重缓存（仅参数更新后重 pack）、OpenCL event 精准同步、BatchNorm 并行归约、
权重更新+转置融合内核、GPU SoftmaxCE、张量输出缓存复用、`add_op` 惰性形状推断、
DAG 反向对线性链保持零拷贝直传。

## 同步模型

训练循环只需三个显式同步边界（用 `Trainer` 时已自动封装，下列为手动 API 的约定）：

```
前向完成 → dev.finish()  → 读 loss
反向完成 → (graph.backward 内含 clFinish)
优化器完成 → dev.finish()  → 下一轮前向
```

GPU 内核间由有序命令队列保证顺序。
NPU GEMM 内部通过 OpenCL event 等待写 dA/dB 的 GPU 内核完成后执行 `rknn_mem_sync`。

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
| `sigmoid/tanh/leaky_relu/gelu _fwd/bwd` | 激活函数族 | 通用 |
| `pool/pool_bwd` | 最大池化 + argmax | 通用 |
| `avgpool/avgpool_bwd` | 平均池化 | 通用 |
| `add_fwd/mul_fwd` | 逐元素运算（反向梯度累加复用 `add_fwd`） | 通用 |
| `concat_slice` | 拼接 / 反向切分 | 通用 |
| `dropout_fwd/bwd` | Dropout | 通用 |
| `bn_reduce_mean/var` | BN 并行归约 | 通用 |
| `bn_fwd/bwd` | BN 标准化 + 反向 | 通用 |
| `softmax_ce_fwd` | GPU Softmax + CE | 通用 |
| `mse_fwd` | MSE 归约 + 梯度 | 通用 |
| `ce_prob_fwd` | 概率交叉熵（NLL） | 通用 |
| `sgd_w / sgd_bias` | SGD 更新 fp32 主权重 + cast 出 fp16 | 通用 |
| `adam_w / adam_bias` | Adam 更新 fp32 主权重 + cast 出 fp16 | 通用 |
| `sgd_wt_fuse / adam_wt_fuse` | 更新主权重 + cast fp16 + 转置融合 | NPU |
| `wt_build` | 权重转置重建（加载后同步） | NPU |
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
