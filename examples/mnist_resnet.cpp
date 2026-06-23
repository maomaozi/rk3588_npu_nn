/**
 * MNIST 小型 ResNet 训练示例 —— 验证 DAG 计算图(残差连接)
 *
 * 网络结构:
 *   stem:  Conv(1→16,3) - BN - ReLU
 *   block1 (恒等跳连, 16→16):  [Conv-BN-ReLU-Conv-BN] + x, 再 ReLU
 *   pool1: MaxPool 2x2                       (28→14)
 *   block2 (1x1 投影跳连, 16→32): [Conv-BN-ReLU-Conv-BN] + Conv1x1(BN), 再 ReLU
 *   pool2: MaxPool 2x2                       (14→7)
 *   head:  Flatten - Linear(32*7*7→10) - SoftmaxCrossEntropy
 *
 * 两个残差块的输入张量均"一分为二"(喂主路 + 跳连),依赖 Graph 的 DAG 反向
 * 在 fan-out 处累加梯度。优化器用 Adam。
 */
#include "nn/nn.hpp"

#include <iostream>
#include <iomanip>
#include <vector>
#include <random>
#include <algorithm>
#include <numeric>
#include <chrono>
#include <cstring>
#include <zlib.h>

using namespace nn;

struct MNIST {
    std::vector<std::vector<float16>> imgs;
    std::vector<int> lbls;
    int n = 0;

    static std::vector<unsigned char> read_gz(const std::string& path) {
        gzFile g = gzopen(path.c_str(), "rb");
        if (!g) return {};
        std::vector<unsigned char> data;
        unsigned char buf[1 << 20];
        int nr;
        while ((nr = ::gzread(g, buf, sizeof(buf))) > 0)
            data.insert(data.end(), buf, buf + nr);
        gzclose(g);
        return data;
    }
    static int be32(const unsigned char* d, int off) {
        return (d[off] << 24) | (d[off + 1] << 16) | (d[off + 2] << 8) | d[off + 3];
    }
    bool load(const std::string& img_path, const std::string& lbl_path) {
        auto id = read_gz(img_path), ld = read_gz(lbl_path);
        if (id.empty() || ld.empty()) return false;
        if (be32(id.data(), 0) != 0x803 || be32(ld.data(), 0) != 0x801) return false;
        n = be32(id.data(), 4);
        int rows = be32(id.data(), 8), cols = be32(id.data(), 12);
        imgs.resize(n); lbls.resize(n);
        for (int i = 0; i < n; i++) {
            imgs[i].resize(rows * cols);
            for (int p = 0; p < rows * cols; p++)
                imgs[i][p] = (float16)(id[16 + i * rows * cols + p] / 255.0f);
            lbls[i] = ld[8 + i];
        }
        return true;
    }
    void batch(const std::vector<int>& idx, int start, int bs,
               float16* img, int* lb) {
        int end = std::min(start + bs, (int)idx.size());
        for (int i = 0; i < end - start; i++) {
            int ii = idx[start + i];
            memcpy(img + i * 28 * 28, imgs[ii].data(), 28 * 28 * 2);
            lb[i] = lbls[ii];
        }
    }
};

struct ProgressBar {
    int total, width;
    std::chrono::high_resolution_clock::time_point t0;
    double last_update = 0;
    ProgressBar(int t) : total(t), width(40),
        t0(std::chrono::high_resolution_clock::now()) {}
    void update(int cur, float loss, float acc) {
        auto now = std::chrono::high_resolution_clock::now();
        double elapsed = std::chrono::duration<double>(now - t0).count();
        if (elapsed - last_update < 0.1 && cur < total) return;
        last_update = elapsed;
        float pct = (float)cur / total;
        int filled = (int)(pct * width);
        std::cout << "\r  [";
        for (int i = 0; i < filled; i++) std::cout << "=";
        for (int i = filled; i < width; i++) std::cout << " ";
        std::cout << "] " << std::fixed << std::setprecision(1) << pct * 100
                  << "% | loss:" << std::setprecision(4) << loss
                  << " acc:" << std::setprecision(1) << acc << "%  " << std::flush;
    }
    void done() { std::cout << "\n"; }
};

int main(int argc, char** argv) {
    int epochs = 2, batch = 64;
    float lr = 1e-3f;
    if (argc > 1) epochs = std::atoi(argv[1]);
    if (argc > 2) batch  = std::atoi(argv[2]);
    if (argc > 3) lr     = std::atof(argv[3]);

    std::cout << "=== MNIST 小型 ResNet (DAG 计算图, Adam) ===\n\n";
    std::cout << "Config: epochs=" << epochs << " batch=" << batch << " lr=" << lr << "\n";

    auto& dev = Device::instance();
    if (!dev.init()) { std::cerr << "Device init failed\n"; return 1; }
    std::cout << "GPU: " << (dev.gpu_ok() ? "yes" : "no")
              << "  NPU: " << (dev.npu_ok() ? "yes" : "no") << "\n";

    MNIST train, test;
    if (!train.load("mnist_data/train-images-idx3-ubyte.gz",
                    "mnist_data/train-labels-idx1-ubyte.gz") ||
        !test.load("mnist_data/t10k-images-idx3-ubyte.gz",
                   "mnist_data/t10k-labels-idx1-ubyte.gz")) {
        std::cerr << "Failed to load MNIST data\n";
        return 1;
    }
    std::cout << "Train: " << train.n << "  Test: " << test.n << "\n\n";

    auto img    = Tensor::create({batch, 1, 28, 28}, DType::Float16);
    auto labels = Tensor::create({batch}, DType::Int32);

    Graph g;

    // 恒等残差块: 通道/空间不变, 跳连为恒等
    auto identity_block = [&](Tensor::Ptr in, int ch) {
        auto f = g.chain(in)
                   .then<Conv2D>(ch, ch, 3, 1, 1).then<BatchNorm2D>(ch).then<ReLU>()
                   .then<Conv2D>(ch, ch, 3, 1, 1).then<BatchNorm2D>(ch).out();
        auto add = g.add(std::make_shared<Add>(), f, in);   // in 在此 fan-out: 主路 + 跳连
        return g.add(std::make_shared<ReLU>(), add);
    };
    // 投影残差块: 通道 in_ch→out_ch (空间不变), 跳连用 1x1 卷积匹配通道
    auto proj_block = [&](Tensor::Ptr in, int in_ch, int out_ch) {
        auto f = g.chain(in)
                   .then<Conv2D>(in_ch, out_ch, 3, 1, 1).then<BatchNorm2D>(out_ch).then<ReLU>()
                   .then<Conv2D>(out_ch, out_ch, 3, 1, 1).then<BatchNorm2D>(out_ch).out();
        auto skip = g.chain(in)
                      .then<Conv2D>(in_ch, out_ch, 1, 1, 0).then<BatchNorm2D>(out_ch).out();
        auto add = g.add(std::make_shared<Add>(), f, skip);  // in fan-out: 主路 + 1x1 跳连
        return g.add(std::make_shared<ReLU>(), add);
    };

    // stem
    auto s = g.chain(img)
               .then<Conv2D>(1, 16, 3, 1, 1).then<BatchNorm2D>(16).then<ReLU>().out();
    auto b1 = identity_block(s, 16);                                  // [B,16,28,28]
    auto p1 = g.add(std::make_shared<MaxPool2D>(2, 2, 0), b1);         // [B,16,14,14]
    auto b2 = proj_block(p1, 16, 32);                                 // [B,32,14,14]
    auto p2 = g.add(std::make_shared<MaxPool2D>(2, 2, 0), b2);         // [B,32,7,7]
    auto logits = g.chain(p2)
                    .then<Flatten>()
                    .then<Linear>(32 * 7 * 7, 10, true, false).out();
    auto lt = g.add(std::make_shared<SoftmaxCrossEntropy>(), logits, labels);

    g.build();
    g.train();
    std::cout << g.summary() << "\n";

    auto loss_fn = std::static_pointer_cast<SoftmaxCrossEntropy>(g.ops().back());
    Adam opt(lr, 0.9f, 0.999f, 1e-8f, 0.0f);

    std::vector<int> train_idx(train.n), test_idx(test.n);
    std::iota(train_idx.begin(), train_idx.end(), 0);
    std::iota(test_idx.begin(), test_idx.end(), 0);
    std::mt19937 rng(42);

    auto total_start = std::chrono::high_resolution_clock::now();

    for (int epoch = 0; epoch < epochs; epoch++) {
        std::shuffle(train_idx.begin(), train_idx.end(), rng);
        float epoch_loss = 0, epoch_acc = 0;
        int num_batches = train.n / batch;   // 丢弃不足一个 batch 的尾部(BN 稳定)

        std::cout << "Epoch " << (epoch + 1) << "/" << epochs << "\n";
        ProgressBar bar(num_batches * batch);

        for (int bi = 0; bi < num_batches; bi++) {
            int start = bi * batch;
            train.batch(train_idx, start, batch, img->f16(), labels->i32());

            g.forward();
            dev.finish();
            float loss = lt->f32()[0];
            float acc  = loss_fn->accuracy();

            g.backward();
            opt.step(g.ops());
            dev.finish();
            opt.zero_grad(g.ops());

            epoch_loss += loss * batch;
            epoch_acc  += acc  * batch;
            bar.update(start + batch, loss, acc);
        }
        bar.done();
        epoch_loss /= num_batches * batch;
        epoch_acc  /= num_batches * batch;

        // 验证
        g.eval();
        float val_loss = 0, val_acc = 0;
        int val_batches = test.n / batch;
        for (int bi = 0; bi < val_batches; bi++) {
            test.batch(test_idx, bi * batch, batch, img->f16(), labels->i32());
            g.forward();
            dev.finish();
            val_loss += loss_fn->loss()     * batch;
            val_acc  += loss_fn->accuracy() * batch;
        }
        val_loss /= val_batches * batch;
        val_acc  /= val_batches * batch;
        g.train();

        double elapsed = std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - total_start).count();
        std::cout << "  Train loss:" << std::fixed << std::setprecision(4) << epoch_loss
                  << " acc:" << std::setprecision(2) << epoch_acc
                  << "% | Val loss:" << std::setprecision(4) << val_loss
                  << " acc:" << std::setprecision(2) << val_acc
                  << "% | " << std::setprecision(1) << elapsed << "s\n";
    }

    std::cout << "\nDone.\n";
    return 0;
}
