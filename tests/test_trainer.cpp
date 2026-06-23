/**
 * test_trainer —— Trainer 门面单元测试
 *
 * 覆盖:
 *   1) train_step 真正驱动训练(固定 batch 过拟合, loss 大降)
 *   2) eval_step 不更新权重
 *   3) StepResult 指标读取(loss/acc 与损失节点一致, 未知键返回 0)
 *   4) 与手写 forward/backward/step/zero_grad 循环逐步等价
 *   5) 自动识别损失节点; 无损失节点时抛异常
 */
#include "test_common.hpp"
#include "nn/nn.hpp"

#include <iostream>
#include <random>
#include <cstdio>
#include <cmath>

using namespace nn;

// 小型 CNN: [B,1,8,8] -conv-> [B,8,8,8] -relu-pool-> [B,8,4,4] -flat-> 128 -linear-> 10
static std::shared_ptr<SoftmaxCrossEntropy>
build_model(Graph& g, Tensor::Ptr x, Tensor::Ptr labels) {
    auto logits = g.chain(x)
                    .then<Conv2D>(1, 8, 3, 1, 1)
                    .then<ReLU>()
                    .then<MaxPool2D>(2, 2, 0)
                    .then<Flatten>()
                    .then<Linear>(8 * 4 * 4, 10, true, false)
                    .out();
    g.add(std::make_shared<SoftmaxCrossEntropy>(), logits, labels);
    g.build();
    return std::static_pointer_cast<SoftmaxCrossEntropy>(g.ops().back());
}

static void fill_fixed_batch(Tensor::Ptr x, Tensor::Ptr labels, int B, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0, 1);
    std::uniform_int_distribution<int> ud(0, 9);
    for (int i = 0; i < x->numel(); i++) x->f16()[i] = (float16)nd(rng);
    for (int b = 0; b < B; b++) labels->i32()[b] = ud(rng);
}

// 1) train_step 驱动训练: loss 应从 ~ln(10) 大幅下降
static void t_train_step_converges() {
    auto& dev = Device::instance(); dev.init();
    if (!dev.gpu_ok()) SKIP("no gpu");

    int B = 16;
    auto x      = Tensor::create({B, 1, 8, 8}, DType::Float16);
    auto labels = Tensor::create({B}, DType::Int32);
    fill_fixed_batch(x, labels, B, 123);

    Graph g; build_model(g, x, labels);
    Adam opt(1e-3f);
    Trainer trainer(g, opt);

    float first = 0, last = 0, last_acc = 0;
    for (int step = 0; step < 50; step++) {
        auto r = trainer.train_step();
        if (step == 0) first = r.loss;
        last = r.loss; last_acc = r["acc"];
    }
    std::cout << "(loss " << first << "→" << last << ", acc " << last_acc << "%) ";
    CHECK(first > 1.5f);
    CHECK(last < first * 0.6f);
    CHECK(last_acc > 40.0f);          // 远高于 10 类随机(10%), 证明确在学习
}

// 2) eval_step 不更新权重
static void t_eval_step_no_update() {
    auto& dev = Device::instance(); dev.init();
    if (!dev.gpu_ok()) SKIP("no gpu");

    int B = 16;
    auto x      = Tensor::create({B, 1, 8, 8}, DType::Float16);
    auto labels = Tensor::create({B}, DType::Int32);
    fill_fixed_batch(x, labels, B, 7);

    Graph g; build_model(g, x, labels);
    Adam opt(1e-3f);
    Trainer trainer(g, opt);

    // 取卷积首权重做快照(eval 前 finish 确保读到稳定值)
    auto w = g.ops()[0]->params_[0];
    dev.finish();
    float before = (float)w->f16()[0];

    trainer.eval();
    for (int step = 0; step < 5; step++) {
        auto r = trainer.eval_step();
        CHECK(r.loss > 0.0f);
    }
    dev.finish();
    float after = (float)w->f16()[0];
    CHECK_EQ(before, after);          // eval 不应改动权重
    CHECK(!trainer.is_training());
}

// 3) StepResult 指标语义
static void t_metrics_semantics() {
    auto& dev = Device::instance(); dev.init();
    if (!dev.gpu_ok()) SKIP("no gpu");

    int B = 16;
    auto x      = Tensor::create({B, 1, 8, 8}, DType::Float16);
    auto labels = Tensor::create({B}, DType::Int32);
    fill_fixed_batch(x, labels, B, 99);

    Graph g; auto loss_fn = build_model(g, x, labels);
    Adam opt(1e-3f);
    Trainer trainer(g, opt);

    auto r = trainer.train_step();
    // loss 与损失节点一致
    CHECK_CLOSE(r.loss, loss_fn->loss(), 1e-6f);
    // metrics 含 acc 且与损失节点一致
    CHECK(!r.metrics.empty());
    CHECK_CLOSE(r["acc"], loss_fn->accuracy(), 1e-6f);
    CHECK(r["acc"] >= 0.0f && r["acc"] <= 100.0f);
    // 未知键返回 0
    CHECK_EQ(r["does_not_exist"], 0.0f);
    // loss_node() 解析正确
    CHECK(trainer.loss_node() == static_cast<Loss*>(loss_fn.get()));
}

// 4) 与手写循环逐步等价(同初始权重 + 同数据 + 同优化器 → 每步 loss 一致)
static void t_equivalence_with_manual() {
    auto& dev = Device::instance(); dev.init();
    if (!dev.gpu_ok()) SKIP("no gpu");

    int B = 16;
    auto xA = Tensor::create({B, 1, 8, 8}, DType::Float16);
    auto lA = Tensor::create({B}, DType::Int32);
    auto xB = Tensor::create({B, 1, 8, 8}, DType::Float16);
    auto lB = Tensor::create({B}, DType::Int32);
    fill_fixed_batch(xA, lA, B, 2024);
    fill_fixed_batch(xB, lB, B, 2024);   // 同 seed → 同数据

    Graph gA; auto lossA = build_model(gA, xA, lA);
    Graph gB; auto lossB = build_model(gB, xB, lB);

    // 用序列化把 A 的权重复制到 B, 保证两图初始权重逐位相同
    const char* path = "/tmp/_trainer_eq_weights.bin";
    save_weights(gA, path, DType::Float32);
    load_weights(gB, path);
    std::remove(path);

    Adam optA(1e-3f), optB(1e-3f);
    Trainer trainer(gA, optA);

    const int K = 20;
    float max_diff = 0;
    for (int step = 0; step < K; step++) {
        // A: 门面
        auto r = trainer.train_step();

        // B: 手写循环(与 trainer.train_step 内部完全对应)
        gB.forward(); dev.finish();
        float lossb = lossB->loss();
        gB.backward();
        optB.step(gB.ops()); dev.finish();
        optB.zero_grad(gB.ops());

        max_diff = std::max(max_diff, std::fabs(r.loss - lossb));
    }
    std::cout << "(max loss diff " << max_diff << ") ";
    CHECK(max_diff < 1e-2f);          // 同一硬件确定性路径, 应近乎逐位相同
}

// 5) 自动识别损失节点 + 无损失节点报错 + 显式传入
static void t_loss_detection() {
    auto& dev = Device::instance(); dev.init();

    int B = 4;
    auto x      = Tensor::create({B, 1, 8, 8}, DType::Float16);
    auto labels = Tensor::create({B}, DType::Int32);

    // (a) 自动识别
    {
        Graph g; auto loss_fn = build_model(g, x, labels);
        Adam opt(1e-3f);
        Trainer trainer(g, opt);
        CHECK(trainer.loss_node() == static_cast<Loss*>(loss_fn.get()));
    }
    // (b) 显式传入损失算子
    {
        Graph g; auto loss_fn = build_model(g, x, labels);
        Adam opt(1e-3f);
        Trainer trainer(g, opt, g.ops().back());
        CHECK(trainer.loss_node() == static_cast<Loss*>(loss_fn.get()));
    }
    // (c) 无损失节点 → 抛异常
    {
        Graph g;
        auto in = Tensor::create({B, 8}, DType::Float32);
        for (int i = 0; i < in->numel(); i++) in->f32()[i] = 1.0f;
        g.add(std::make_shared<ReLU>(), in);
        g.build();
        Adam opt(1e-3f);
        bool threw = false;
        try { Trainer trainer(g, opt); }
        catch (const std::exception&) { threw = true; }
        CHECK(threw);
    }
}

int main() {
    std::cout << "=== test_trainer ===\n";
    RUN_TEST(t_train_step_converges,   "train_step_converges");
    RUN_TEST(t_eval_step_no_update,    "eval_step_no_update");
    RUN_TEST(t_metrics_semantics,      "metrics_semantics");
    RUN_TEST(t_equivalence_with_manual,"equivalence_with_manual");
    RUN_TEST(t_loss_detection,         "loss_detection");

    std::cout << "\n" << _tests_passed << " passed, "
              << _tests_failed << " failed, "
              << _tests_skipped << " skipped\n";
    return _tests_failed > 0 ? 1 : 0;
}
