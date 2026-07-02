# cnn_train —— RK3588 上 NPU+GPU 协同训练 MNIST CNN

在 RK3588（Orange Pi 5 Plus，Mali-G610 GPU + 3 核 NPU）上从零实现的 CNN 训练程序。
核心思想:**矩阵乘法（GEMM）走 NPU，其余所有算子走 GPU(OpenCL)，所有张量用 DMA-BUF 在
CPU/NPU/GPU 间共享、全程零拷贝**。CPU 只负责控制流和最后 10 类的 softmax/loss。

网络:Conv(1→8,3x3) → ReLU → MaxPool → Conv(8→16,3x3) → ReLU → MaxPool → FC(784→128) → ReLU → FC(128→10)。

实测:**~7800 样本/s，一个 epoch(~8s) 到 ~97% 验证准确率**，约为"NPU GEMM + CPU 其余"基线的 **~19×**。

---

## 1. 依赖与编译

依赖（开发板已装）:
- `librknnrt`（RKNN matmul API，头文件 `rknn_matmul_api.h` 在当前目录）
- OpenCL（Mali-G610，需 `cl_arm_import_memory` 扩展）
- CLBlast（仅 NPU 不可用时的 GPU GEMM 回退，正常不用）
- OpenMP、zlib（读 MNIST gz）

编译:
```bash
g++ -std=c++20 -O3 -march=armv8.2-a+fp16 -o cnn_train cnn_train.cpp \
    -lrknnrt -lOpenCL -lclblast -fopenmp -lz
```
`-march=armv8.2-a+fp16` 必须（用到 `_Float16` 标量运算）。

数据:`mnist_data/` 下需有 4 个标准 MNIST gz 文件
(`train-images-idx3-ubyte.gz` 等)。

---

## 2. 运行方式

```bash
./cnn_train train [--epochs N] [--batch N] [--lr F] [--save PATH]
```
- `--epochs`  训练轮数（默认 30，含早停 patience=5）
- `--batch`   批大小（默认 128）
- `--lr`      学习率（默认 0.01；**FP16 权重下 >0.02 易发散**，建议 ≤0.01）
- `--save`    最优模型保存路径（默认 `model.cnnf`）

例:
```bash
./cnn_train train --epochs 10 --batch 128 --lr 0.01
```

调试用环境变量:
- `PROF=1`  每 220 次 NPU 调用打印分段耗时（GPU等待 / memsync / set_io_mem / NPU run），
  用于定位瓶颈。

辅助探针（验证用，非必需）:
- `npu_probe`：探测 RKNN matmul 各形状是否可用。
- `native_probe`：用官方 `rknn_B_normal_layout_to_native_layout` 逐字节校验 native 打包公式。
- `gpu_kernels_test`：验证 GPU 写 DMA-BUF → NPU 读 的端到端正确性。

---

## 3. 架构:谁算什么

每层把卷积/全连接拆成"GEMM + 周边算子"。GEMM 在 NPU，周边在 GPU，数据靠共享 DMA-BUF 衔接:

```
卷积前向:  GPU im2col ─→ [NPU B缓冲] ─→ NPU GEMM ─→ [NPU C缓冲] ─→ GPU scatter+ReLU ─→ 激活
卷积反向:  GPU gather/im2col_t ─→ NPU GEMM(dW,dX) ─→ GPU col2im / 回读 ─→ 梯度
全连接:    GPU pack/transpose ─→ NPU GEMM ─→ GPU bias+激活 / 回读
池化/ReLU/转置/打包/SGD/权重转置: 全部 GPU kernel
softmax/loss/acc: CPU（仅读回 [batch×10]，必要的标量边界）
```

- **NPU 6 个 GEMM/batch**:conv×2、fc×2 的前向 + 各自的 dW、dX。
- **权重常驻 DMA-BUF**：GPU SGD 原地更新，GPU 重建转置 WT；NPU 直接把权重缓冲当 GEMM 操作数，无需每次拷贝。
- **全程 uncached DMA-BUF**（见坑点 3）。

---

## 4. 关键点（让 NPU+GPU 协同跑起来的核心技术）

### 4.1 DMA-BUF 三方零拷贝共享
同一块 `dma_heap` 分配的物理内存，三方各自导入、直接读写:
- CPU：`mmap` 得到虚拟地址。
- NPU：`rknn_create_mem_from_fd(ctx, fd, virt, size, 0)` 导入。
- GPU：`clImportMemoryARM` + `CL_IMPORT_TYPE_DMA_BUF_ARM` 导入为 `cl_mem`（需 `cl_arm_import_memory` 扩展）。

GPU 用前 `clEnqueueAcquireExternalMemObjectsKHR`、用后 `...Release...`。
代码里 `struct DmaBuf` 封装了 alloc/mmap/懒 GPU 导入。

### 4.2 NPU native 布局 —— 本项目最大的提速点
RKNN matmul 的 `RKNN_MM_LAYOUT_NORM`（普通行主序）下，**每次 `rknn_matmul_set_io_mem` 都会把
矩阵重新打包成 NPU 内部 tiled 布局**。实测这一步占了总时间的 ~78%（远超 NPU 实算的 11%）。

解法:改用 **`RKNN_MM_LAYOUT_NATIVE`**：
- `set_io_mem` 只在 `init` 调一次（之后每次 run 不再重打包）;
- **GPU kernel 直接把数据写成 NPU 原生 tiled 布局**（打包的活从"NPU 每次串行重排"挪到"GPU 顺手写"）。

RK3588 FP16(→FP32) 的 native 布局（已用官方 helper 逐字节验证，见 `native_probe`）:
- **A (M×K)** → `(K/8, M, 8)`：`dA[(k/8·M + i)·8 + k%8] = A[i][k]`
- **B (K×N)** → `(N/16, K/32, 16, 32)`：`dB[((n/16·(K/32) + k/32)·16 + n%16)·32 + k%32] = B[k][n]`
- **C (M×N, fp32)** → `(N/4, M, 4)`：`C[i][n] = Cnat[(n/4·M + i)·4 + n%4]`

> `subN=16, subK=32`（B）、`8`（A）、`4`（C）取自 `io_attr.X.dims[]`，对该数据类型固定。

### 4.3 K>8192 的 T 段拆分（反向 dW 的 GEMM 会用到）
当 B 的 K 维 > 8192（如卷积 dW 的 K=batch×spatial 可达十万），native B 会按 8192 切成
`T=ceil(K/8192)` 段，**段顺序拼接**，每段内部仍是 `(N/16, segK/32, 16, 32)`。
打包时按 `seg=k/8192` 定位段，偏移 = 前面各段大小之和 + 段内偏移。代码见 kernel `im2col_t_nat`。

### 4.4 同步模型
OpenCL 命令队列是顺序执行，连续 GPU kernel 之间无需 `clFinish`。
只在两个边界同步:
- **GPU→NPU**：`NpuGemmZc::run()` 开头一次 `clFinish`（确保 GPU 写完 NPU 要读的缓冲）。
- **GPU→CPU**：softmax 读 `fc2o` 前一次 `clFinish`。
其余 kernel 全部异步入队，靠队列顺序保证依赖。

---

## 5. 坑点（踩过的坑，按重要性）

1. **`set_io_mem` 时机（NORM 模式）**：它才是真正把矩阵打包成 NPU 布局的时刻，**必须在数据写入缓冲之后调用**。
   若在 `init` 里缓冲还空时就调用，NPU 永远在"全 0 快照"上算，`rknn_matmul_run` 返回 0(成功) 但**输出恒为 0**。
   （native 模式因数据已是原生布局，反而只需 init 调一次。）

2. **cached 堆会破坏 GPU↔NPU 一致性**：用 `/dev/dma_heap/system`(cached) 虽然 GPU 访问更快，但
   GPU 的 release+clFinish 无法可靠把 cached 写刷到内存供 NPU 的 DMA 读取，反之 NPU 写也无法让 GPU 失效旧缓存
   → **结果非确定、偶发错误**（首批 loss 抖动、偏离正确值）。本项目所有 DMA-BUF 一律用
   **`/dev/dma_heap/system-uncached`**。参考实现也是这个原因选 uncached。

3. **NPU 输出 C 的行步长是 `up(N,16)`**（FP16 模式 N 对齐 16、K 对齐 32）。NORM 模式回读 C 时
   用 `up(N,16)` 而非 `up(N,32)`，否则梯度全错（这个 bug 曾让训练卡在随机水平）。

4. **此运行时(librknnrt)的 matmul 不支持多核 core mask**：`rknn_matmul_set_core_mask(ctx, RKNN_NPU_CORE_0_1_2)`
   报 "Not support core mask: 7" 并回退单核。不要为 matmul 设核掩码（会刷错误，无收益）。

5. **小/偏形状的 matmul 完全可用**（M=8、K=9、N=10万 等都正确）。早期"小形状输出 0"其实都是坑点 1 的 set_io_mem 时机问题。

6. **模型层面的两个易错点**（与硬件无关，但影响收敛）：
   - softmax 梯度要按 batch 求平均（除以 B），否则等效学习率被放大 batch 倍而发散;
   - 输出层 FC 不要加 ReLU（会截断 logits）。

---

## 6. 性能（PROF 实测，batch=128）

| 阶段 | 样本/s | 说明 |
|---|---|---|
| NPU GEMM + CPU 其余（基线） | ~410 | set_io_mem 重打包 + CPU 胶水主导 |
| 全 GPU 卸载（NORM 布局） | ~580 | 消除 CPU 胶水，但 set_io_mem 仍占 78% |
| + 卷积前向 native | ~1100 | |
| + 卷积 dW native（含 T 段拆分） | ~2900 | |
| **+ 卷积 dX + 全部 FC native（最终）** | **~7800** | set_io_mem=0，瓶颈转为 GPU kernel 时间 |

最终构成（native 后）:`set_io_mem ≈ 0`，剩下是 GPU kernel + NPU 实算。
要再快只能靠**跨 batch 流水线**让 GPU 和 NPU 重叠工作（当前两者串行，一个算时另一个空等）。

---

## 7. 代码结构速览（cnn_train.cpp）

- `DmaBuf`：DMA-BUF 分配 + CPU mmap + 懒 GPU 导入。
- `NpuGemmZc`：一个 NPU matmul 上下文（NORM/native 双模），持有 A/B/C 三块 DMA-BUF。
- `GPU_SRC` / `gpu_init`：所有 OpenCL kernel（pool、relu_bwd、SGD、native 打包/读取系列等）。
- `gpu_*` 封装函数：每个 kernel 的入队封装（acquire→enqueue→release）。
- `Conv2D` / `Linear`：层的 fwd/bwd，编排 GPU 算子 + NPU GEMM。
- `CNN`：网络前向/反向，激活与梯度全用共享 DMA-BUF。
- `SGD`：GPU 上原地更新权重 + 重建转置 WT。
- `main`：训练循环、MNIST 读取、进度条、模型存取。

> 备份:原始版本在 `cnn_train.cpp.bak`。
