/**
 * MNIST CNN 训练示例 —— 使用 nn 模块化算子库（手动链式调用）
 */
#include "nn/nn.hpp"

#include <iostream>
#include <iomanip>
#include <vector>
#include <random>
#include <fstream>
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
    int total, current = 0, width;
    std::chrono::high_resolution_clock::time_point t0;
    double last_update = 0;
    ProgressBar(int t) : total(t), width(std::max(10, 40)),
        t0(std::chrono::high_resolution_clock::now()) {}
    void update(int cur, float loss, float acc) {
        current = cur;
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
    int epochs = 3, batch = 64;
    float lr = 0.01f;

    std::cout << "=== MNIST CNN Training (manual chain) ===\n\n";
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

    // 构建算子（手动链式调用）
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

    SGD sgd(lr, 0.9f, 1e-4f);

    auto img = Tensor::create({batch, 1, 28, 28}, DType::Float16);
    auto labels = Tensor::create({batch}, DType::Int32);

    std::vector<int> train_idx(train.n), test_idx(test.n);
    std::iota(train_idx.begin(), train_idx.end(), 0);
    std::iota(test_idx.begin(), test_idx.end(), 0);
    std::mt19937 rng(42);

    auto total_start = std::chrono::high_resolution_clock::now();

    for (int epoch = 0; epoch < epochs; epoch++) {
        std::shuffle(train_idx.begin(), train_idx.end(), rng);
        float epoch_loss = 0, epoch_acc = 0;
        int num_batches = (train.n + batch - 1) / batch;

        std::cout << "Epoch " << (epoch + 1) << "/" << epochs << "\n";
        ProgressBar bar(train.n);

        // 打印初始权重
        float w0 = (float)conv1.params_[0]->f16()[0];
        std::cerr << "  W_conv1[0]=" << w0 << std::endl;

        for (int bi = 0; bi < num_batches; bi++) {
            int start = bi * batch;
            int actual_batch = std::min(batch, train.n - start);
            train.batch(train_idx, start, actual_batch, img->f16(), labels->i32());

            // 前向
            auto c1 = conv1.forward({img})[0];
            auto r1 = relu1.forward({c1})[0];
            auto p1 = pool1.forward({r1})[0];
            auto c2 = conv2.forward({p1})[0];
            auto r2 = relu2.forward({c2})[0];
            auto p2 = pool2.forward({r2})[0];
            auto f  = flat.forward({p2})[0];
            auto fc1o = fc1.forward({f})[0];
            auto r3 = relu3.forward({fc1o})[0];
            auto fc2o = fc2.forward({r3})[0];
            auto lt = loss_fn.forward({fc2o, labels})[0];
            dev.finish();

            float loss = lt->f32()[0];
            float acc = loss_fn.accuracy();

            // 反向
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
            dev.finish();  // 确保 GPU 梯度写完

            // 更新参数
            conv1.optimizer_step(lr, 0.9f, 1e-4f);
            conv2.optimizer_step(lr, 0.9f, 1e-4f);
            fc1.optimizer_step(lr, 0.9f, 1e-4f);
            fc2.optimizer_step(lr, 0.9f, 1e-4f);
            dev.finish();

            conv1.zero_grad();
            conv2.zero_grad();
            fc1.zero_grad();
            fc2.zero_grad();

            epoch_loss += loss * actual_batch;
            epoch_acc += acc * actual_batch;
            bar.update(start + actual_batch, loss, acc);
        }
        bar.done();

        float w1 = (float)conv1.params_[0]->f16()[0];
        std::cerr << "  W_conv1[0] after epoch: " << w1;
        std::cerr << (w0 != w1 ? " (CHANGED)" : " (UNCHANGED)") << std::endl;

        epoch_loss /= train.n;
        epoch_acc /= train.n;

        // 验证
        float val_loss = 0, val_acc = 0;
        int val_batches = (test.n + batch - 1) / batch;
        for (int bi = 0; bi < val_batches; bi++) {
            int start = bi * batch;
            int actual_batch = std::min(batch, test.n - start);
            test.batch(test_idx, start, actual_batch, img->f16(), labels->i32());

            auto c1 = conv1.forward({img})[0];
            auto r1 = relu1.forward({c1})[0];
            auto p1 = pool1.forward({r1})[0];
            auto c2 = conv2.forward({p1})[0];
            auto r2 = relu2.forward({c2})[0];
            auto p2 = pool2.forward({r2})[0];
            auto f  = flat.forward({p2})[0];
            auto fc1o = fc1.forward({f})[0];
            auto r3 = relu3.forward({fc1o})[0];
            auto fc2o = fc2.forward({r3})[0];
            loss_fn.forward({fc2o, labels});
            dev.finish();

            val_loss += loss_fn.loss() * actual_batch;
            val_acc += loss_fn.accuracy() * actual_batch;
        }
        val_loss /= test.n;
        val_acc /= test.n;

        auto elapsed = std::chrono::duration<double>(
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
