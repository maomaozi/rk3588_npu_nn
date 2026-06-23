// 权重保存/加载 + fp32 主权重单测
#include "test_common.hpp"
#include "nn/nn.hpp"
#include <memory>
#include <vector>
#include <cstdio>
#include <fstream>
using namespace nn;

static long fsize(const char* p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    return f ? (long)f.tellg() : -1;
}

static const char* PATH32 = "/tmp/nn_test_w_fp32.bin";
static const char* PATH16 = "/tmp/nn_test_w_fp16.bin";

// 构建 LinearGpu(4→3) + SoftmaxCE 的小图；返回损失算子
static std::shared_ptr<SoftmaxCrossEntropy>
build(Graph& g, Tensor::Ptr x, Tensor::Ptr labels) {
    auto logits = g.add(std::make_shared<LinearGpu>(4, 3, true, false), x);
    g.add(std::make_shared<SoftmaxCrossEntropy>(), logits, labels);
    g.build();
    return std::static_pointer_cast<SoftmaxCrossEntropy>(g.ops().back());
}

static void fill_input(Tensor::Ptr x, Tensor::Ptr labels, int B) {
    for (int i = 0; i < x->numel(); i++) x->f16()[i] = (float16)(0.1f * ((i % 7) - 3));
    for (int b = 0; b < B; b++) labels->i32()[b] = b % 3;
}

static void train(Graph& g, std::shared_ptr<SoftmaxCrossEntropy>&, Adam& opt, int steps) {
    auto& dev = Device::instance();
    for (int s = 0; s < steps; s++) {
        g.forward(); dev.finish();
        g.backward();
        opt.step(g.ops()); dev.finish();
        opt.zero_grad(g.ops());
    }
}

// 1) fp32 往返：保存的 master 加载后 bit-exact，且 fp16 计算权重一致
static void t_fp32_roundtrip() {
    auto& dev = Device::instance(); dev.init();
    if (!dev.gpu_ok()) SKIP("no gpu");
    int B = 8;
    auto x = Tensor::create({B,4}, DType::Float16);
    auto lb = Tensor::create({B}, DType::Int32);
    fill_input(x, lb, B);

    Graph g1; auto l1 = build(g1, x, lb);
    Adam opt1(1e-2f); train(g1, l1, opt1, 5);
    save_weights(g1, PATH32, DType::Float32);

    Graph g2; auto l2 = build(g2, x, lb);  // 全新随机初始化
    load_weights(g2, PATH32);
    dev.finish();

    auto& m1 = g1.ops()[0]->master_;
    auto& m2 = g2.ops()[0]->master_;
    CHECK_EQ((int)m2.size(), (int)m1.size());
    for (size_t pi = 0; pi < m1.size(); pi++) {
        int n = m1[pi]->numel();
        for (int k = 0; k < n; k++)
            CHECK_CLOSE(m2[pi]->f32()[k], m1[pi]->f32()[k], 0.0f);  // 精确
    }
    // 计算权重(fp16)也一致
    auto& W1 = g1.ops()[0]->params_[0]; auto& W2 = g2.ops()[0]->params_[0];
    for (int k = 0; k < W1->numel(); k++)
        CHECK_CLOSE((float)W2->f16()[k], (float)W1->f16()[k], 0.0f);

    // 前向等价：同输入下两图 loss 相同
    g1.eval(); g2.eval();
    g1.forward(); dev.finish(); float loss1 = l1->loss();
    g2.forward(); dev.finish(); float loss2 = l2->loss();
    CHECK_CLOSE(loss2, loss1, 1e-3f);
}

// 2) fp16 往返：保存 fp16 后计算权重精确一致
static void t_fp16_roundtrip() {
    auto& dev = Device::instance(); dev.init();
    if (!dev.gpu_ok()) SKIP("no gpu");
    int B = 8;
    auto x = Tensor::create({B,4}, DType::Float16);
    auto lb = Tensor::create({B}, DType::Int32);
    fill_input(x, lb, B);

    Graph g1; auto l1 = build(g1, x, lb);
    Adam opt1(1e-2f); train(g1, l1, opt1, 5);
    save_weights(g1, PATH16, DType::Float16);

    Graph g2; auto l2 = build(g2, x, lb);
    load_weights(g2, PATH16);
    dev.finish();

    auto& W1 = g1.ops()[0]->params_[0]; auto& W2 = g2.ops()[0]->params_[0];
    for (int k = 0; k < W1->numel(); k++)
        CHECK_CLOSE((float)W2->f16()[k], (float)W1->f16()[k], 0.0f);
}

// 3) fp32 比 fp16 保存精度更高：fp32 重载 master 与原 master 完全一致；fp16 重载有量化误差
static void t_fp32_more_precise() {
    auto& dev = Device::instance(); dev.init();
    if (!dev.gpu_ok()) SKIP("no gpu");
    int B = 8;
    auto x = Tensor::create({B,4}, DType::Float16);
    auto lb = Tensor::create({B}, DType::Int32);
    fill_input(x, lb, B);

    Graph g1; auto l1 = build(g1, x, lb);
    Adam opt1(1e-2f); train(g1, l1, opt1, 8);
    save_weights(g1, PATH32, DType::Float32);
    save_weights(g1, PATH16, DType::Float16);

    Graph g32; build(g32, x, lb); load_weights(g32, PATH32);
    Graph g16; build(g16, x, lb); load_weights(g16, PATH16);
    dev.finish();

    auto& m1  = g1.ops()[0]->master_[0];
    auto& m32 = g32.ops()[0]->master_[0];
    auto& m16 = g16.ops()[0]->master_[0];
    double err32 = 0, err16 = 0;
    int n = m1->numel();
    for (int k = 0; k < n; k++) {
        err32 += std::fabs(m32->f32()[k] - m1->f32()[k]);
        err16 += std::fabs(m16->f32()[k] - m1->f32()[k]);
    }
    CHECK_CLOSE((float)err32, 0.0f, 1e-7f);   // fp32 无损
    CHECK(err16 > err32);                      // fp16 有量化误差
}

// 4) BatchNorm running 统计随权重往返：加载后 eval loss 一致
static void t_bn_persistent() {
    auto& dev = Device::instance(); dev.init();
    if (!dev.gpu_ok()) SKIP("no gpu");
    int B = 16;
    auto img = Tensor::create({B,1,8,8}, DType::Float16);
    auto lb  = Tensor::create({B}, DType::Int32);
    for (int i = 0; i < img->numel(); i++) img->f16()[i] = (float16)(0.05f*((i%11)-5));
    for (int b = 0; b < B; b++) lb->i32()[b] = b % 10;

    auto build_bn = [&](Graph& g) {
        auto y = g.chain(img).then<Conv2D>(1,8,3,1,1).then<BatchNorm2D>(8).then<ReLU>()
                             .then<MaxPool2D>(2,2,0).then<Flatten>()
                             .then<Linear>(8*4*4,10,true,false).out();
        g.add(std::make_shared<SoftmaxCrossEntropy>(), y, lb);
        return std::static_pointer_cast<SoftmaxCrossEntropy>(g.ops().back());
    };

    Graph g1; auto l1 = build_bn(g1); g1.build(); g1.train();
    Adam opt(1e-3f);
    for (int s = 0; s < 8; s++) { g1.forward(); dev.finish(); g1.backward(); opt.step(g1.ops()); dev.finish(); opt.zero_grad(g1.ops()); }
    save_weights(g1, PATH32, DType::Float32);
    g1.eval(); g1.forward(); dev.finish(); float loss1 = l1->loss();

    Graph g2; auto l2 = build_bn(g2); g2.build();
    load_weights(g2, PATH32);
    g2.eval(); g2.forward(); dev.finish(); float loss2 = l2->loss();
    CHECK_CLOSE(loss2, loss1, 1e-2f);   // 含 BN running 统计全部正确恢复
}

// 0) save 直接校验(不经 load)：文件非空，且 fp32 输出恰好比 fp16 多 (参数标量数×2) 字节
static void t_save_output() {
    auto& dev = Device::instance(); dev.init();
    if (!dev.gpu_ok()) SKIP("no gpu");
    auto x = Tensor::create({8,4}, DType::Float16);
    auto lb = Tensor::create({8}, DType::Int32);
    fill_input(x, lb, 8);
    Graph g; build(g, x, lb);            // LinearGpu(4→3,bias): W[3,4]=12 + bias[3]=3 = 15 个标量

    save_weights(g, PATH32, DType::Float32);
    save_weights(g, PATH16, DType::Float16);
    long s32 = fsize(PATH32), s16 = fsize(PATH16);
    CHECK(s32 > 0);
    CHECK(s16 > 0);
    // 两次保存的 header 完全相同，仅参数数据宽度不同 → 大小差 = 15*(4-2)
    CHECK_EQ((int)(s32 - s16), 15 * 2);
}

// 5) 健壮性：缺文件 / 结构不符 抛异常
static void t_errors() {
    auto& dev = Device::instance(); dev.init();
    if (!dev.gpu_ok()) SKIP("no gpu");
    auto x = Tensor::create({8,4}, DType::Float16);
    auto lb = Tensor::create({8}, DType::Int32);
    fill_input(x, lb, 8);

    Graph g; build(g, x, lb);
    bool threw = false;
    try { load_weights(g, "/tmp/nn_does_not_exist_xyz.bin"); } catch (...) { threw = true; }
    CHECK(threw);

    // 结构不符：存一个 4→3 的，加载到 4→5 的应抛异常
    Graph gs; build(gs, x, lb);
    save_weights(gs, PATH32, DType::Float32);
    Graph gbad;
    auto lo = gbad.add(std::make_shared<LinearGpu>(4, 5, true, false), x);
    gbad.add(std::make_shared<SoftmaxCrossEntropy>(), lo, lb);
    bool threw2 = false;
    try { load_weights(gbad, PATH32); } catch (...) { threw2 = true; }
    CHECK(threw2);
}

int main() {
    std::cout << "=== test_serialize ===\n";
    RUN_TEST(t_save_output,       "save_file_output");
    RUN_TEST(t_fp32_roundtrip,    "fp32_roundtrip_exact");
    RUN_TEST(t_fp16_roundtrip,    "fp16_roundtrip");
    RUN_TEST(t_fp32_more_precise, "fp32_more_precise_than_fp16");
    RUN_TEST(t_bn_persistent,     "bn_running_stats_roundtrip");
    RUN_TEST(t_errors,            "error_handling");
    std::remove(PATH32); std::remove(PATH16);
    std::cout << "\nResults: " << _tests_passed << " passed, "
              << _tests_failed << " failed, " << _tests_skipped << " skipped\n";
    std::cout.flush();
    // 绕过 Mali/CLBlast 驱动在进程退出时(clReleaseContext)崩溃的已知问题——
    // 与 Device 析构跳过清理同理。断言已全部完成，直接终止避免 atexit 段错误。
    std::_Exit(_tests_failed > 0 ? 1 : 0);
}
