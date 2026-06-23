// DAG 反向自动微分单测
//  - f32 CPU 路径做精确解析校验(路由 / fan-out 累加 / 别名)
//  - f16 GPU 路径做残差网络收敛冒烟测试
#include "test_common.hpp"
#include "nn/nn.hpp"
#include <vector>
#include <memory>
#include <random>
using namespace nn;

static Tensor::Ptr vec(std::vector<float> v) {
    auto t = Tensor::create({(int)v.size()}, DType::Float32);
    for (size_t i = 0; i < v.size(); i++) t->f32()[i] = v[i];
    return t;
}
static Tensor::Ptr zeros(int n) {
    auto t = Tensor::create({n}, DType::Float32);
    for (int i = 0; i < n; i++) t->f32()[i] = 0.0f;
    return t;
}
static void expect(const Tensor::Ptr& g, std::vector<float> e, float tol = 1e-4f) {
    CHECK_EQ(g->numel(), (int)e.size());
    for (size_t i = 0; i < e.size(); i++) CHECK_CLOSE(g->f32()[i], e[i], tol);
}

// 1) 线性链路由回归: x→ReLU→ReLU→MSE, x>0 时 ReLU=恒等, dL/dx = 2x/N
static void t_linear_chain() {
    auto x = vec({1,2,3,4});
    auto tgt = zeros(4);
    Graph g;
    auto a = g.add(std::make_shared<ReLU>(), x);
    auto b = g.add(std::make_shared<ReLU>(), a);
    g.add(std::make_shared<MSELoss>(), b, tgt);
    g.build(); g.forward(); g.backward();
    expect(g.node_grad_inputs(0)[0], {0.5f,1.0f,1.5f,2.0f});  // 2x/4
}

// 2) 同张量 fan-out: out=Add(a,a)=2x, 累加使 dL/da = 2·(dL/dout)
static void t_fanout_same() {
    auto x = vec({1,2,3,4});
    auto tgt = zeros(4);
    Graph g;
    auto a = g.add(std::make_shared<ReLU>(), x);        // node0, =x
    auto o = g.add(std::make_shared<Add>(), a, a);       // node1, =2x
    g.add(std::make_shared<MSELoss>(), o, tgt);          // loss=mean(4x^2)
    g.build(); g.forward(); g.backward();
    // dL/dout=2·2x/4=x; 两路累加 → dL/da=2x
    expect(g.node_grad_inputs(0)[0], {2,4,6,8});
}

// 3) 残差 fan-out: a 同时喂主路 f(a) 与跳连 → out=Add(f(a),a)
static void t_residual_fanout() {
    auto x = vec({1,2,3,4});
    auto tgt = zeros(4);
    Graph g;
    auto a = g.add(std::make_shared<ReLU>(), x);        // node0 = x
    auto f = g.add(std::make_shared<ReLU>(), a);         // node1 = x (主路)
    auto o = g.add(std::make_shared<Add>(), f, a);       // node2 = 2x  (a fan-out 到 #1 和 #2)
    g.add(std::make_shared<MSELoss>(), o, tgt);
    g.build(); g.forward(); g.backward();
    expect(g.node_grad_inputs(0)[0], {2,4,6,8});         // 两路梯度求和
}

// 4) 别名关键用例: Add 把同一 buffer 返回给两输入, 其中一路 ReLU 就地置零,
//    若引擎不拷贝会污染另一路。Mul 让梯度可读且可区分对错。
static void t_aliasing() {
    auto x = vec({1,2,3,4});
    auto s = vec({1,-1,1,-1});
    auto tgt = zeros(4);
    Graph g;
    auto n0 = g.add(std::make_shared<Mul>(), x, s);      // node0 = [1,-2,3,-4]
    auto n1 = g.add(std::make_shared<ReLU>(), n0);        // node1 = [1,0,3,0]
    auto o  = g.add(std::make_shared<Add>(), n1, n0);     // node2 = [2,-2,6,-4]  (n0 fan-out)
    g.add(std::make_shared<MSELoss>(), o, tgt);           // dL/dout = out/2 = [1,-1,3,-2]
    g.build(); g.forward(); g.backward();
    // n0 累加梯度 = [1,-1,3,-2] + ReLU路[1,0,3,0] = [2,-1,6,-2]
    // Mul 反向: dx = gout·s, ds = gout·x
    expect(g.node_grad_inputs(0)[0], {2,1,6,2});          // wrt x
    expect(g.node_grad_inputs(0)[1], {2,-2,18,-8});       // wrt s
}

// 5) 菱形: a fan-out 到两条独立分支, 再 Add 合并 (跨生产者别名 + 累加)
static void t_diamond() {
    auto x = vec({1,2,3,4});
    auto tgt = zeros(4);
    Graph g;
    auto a = g.add(std::make_shared<ReLU>(), x);          // node0 = x
    auto b = g.add(std::make_shared<ReLU>(), a);          // node1
    auto c = g.add(std::make_shared<ReLU>(), a);          // node2  (a → #1,#2)
    auto o = g.add(std::make_shared<Add>(), b, c);        // node3 = 2x
    g.add(std::make_shared<MSELoss>(), o, tgt);
    g.build(); g.forward(); g.backward();
    expect(g.node_grad_inputs(0)[0], {2,4,6,8});
}

// 6) 乘法合并 (gating 风格): out=Mul(a,a)=a², a fan-out 到两输入, 梯度累加
static void t_mul_merge() {
    auto x = vec({1,2,3,4});
    auto tgt = zeros(4);
    Graph g;
    auto a = g.add(std::make_shared<ReLU>(), x);          // node0 = x (>0)
    auto o = g.add(std::make_shared<Mul>(), a, a);         // node1 = a²  (a fan-out)
    g.add(std::make_shared<MSELoss>(), o, tgt);            // loss=mean(x⁴)
    g.build(); g.forward(); g.backward();
    // dL/dout=2a²/N; Mul 两路各回传 go·a, 累加 → dL/da = 2·(2x²/N)·x = 4x³/N = x³
    expect(g.node_grad_inputs(0)[0], {1,8,27,64});
}

// 7) Concat 合并: out=Concat([a;a]), a fan-out 到两段, 反向切分后累加
static void t_concat_merge() {
    auto x = vec({1,2,3,4});
    auto tgt = zeros(8);
    Graph g;
    auto a = g.add(std::make_shared<ReLU>(), x);          // node0 = x
    auto o = g.add(std::make_shared<Concat>(0), a, a);     // node1 = [x;x] (8,)
    g.add(std::make_shared<MSELoss>(), o, tgt);            // loss=mean([x;x]²)
    g.build(); g.forward(); g.backward();
    // dL/dout=2·[x;x]/8=[x;x]/4; 两段切回 a 各 x/4, 累加 → x/2
    expect(g.node_grad_inputs(0)[0], {0.5f,1.0f,1.5f,2.0f});
}

// 8) GPU 残差网络收敛冒烟: 残差块(恒等跳连)在固定随机 batch 上过拟合, loss 应大降
static void t_resnet_block_converges() {
    auto& dev = Device::instance();
    dev.init();
    if (!dev.gpu_ok()) SKIP("no gpu");

    int B = 32;
    auto x = Tensor::create({B,1,8,8}, DType::Float16);
    auto labels = Tensor::create({B}, DType::Int32);
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0,1);
    std::uniform_int_distribution<int> ud(0,9);
    for (int i = 0; i < x->numel(); i++) x->f16()[i] = (float16)nd(rng);
    for (int b = 0; b < B; b++) labels->i32()[b] = ud(rng);

    Graph g;
    auto c0 = g.add(std::make_shared<Conv2D>(1,8,3,1,1), x);
    auto b0 = g.add(std::make_shared<BatchNorm2D>(8), c0);
    auto r0 = g.add(std::make_shared<ReLU>(), b0);          // 残差块输入 [B,8,8,8]
    auto c1 = g.add(std::make_shared<Conv2D>(8,8,3,1,1), r0);
    auto bb1= g.add(std::make_shared<BatchNorm2D>(8), c1);
    auto rr = g.add(std::make_shared<ReLU>(), bb1);
    auto c2 = g.add(std::make_shared<Conv2D>(8,8,3,1,1), rr);
    auto bb2= g.add(std::make_shared<BatchNorm2D>(8), c2);
    auto ad = g.add(std::make_shared<Add>(), bb2, r0);      // r0 fan-out: → c1 与 → Add
    auto r2 = g.add(std::make_shared<ReLU>(), ad);
    auto pl = g.add(std::make_shared<MaxPool2D>(2,2,0), r2); // [B,8,4,4]
    auto fl = g.add(std::make_shared<Flatten>(), pl);
    auto lo = g.add(std::make_shared<Linear>(8*4*4,10,true,false), fl);
    g.add(std::make_shared<SoftmaxCrossEntropy>(), lo, labels);
    g.build(); g.train();
    auto loss_fn = std::static_pointer_cast<SoftmaxCrossEntropy>(g.ops().back());

    Adam opt(1e-3f, 0.9f, 0.999f, 1e-8f, 0.0f);
    float first = 0, last = 0;
    for (int step = 0; step < 50; step++) {
        g.forward(); dev.finish();
        float loss = loss_fn->loss();
        if (step == 0) first = loss;
        last = loss;
        g.backward();
        opt.step(g.ops()); dev.finish();
        opt.zero_grad(g.ops());
    }
    std::cout << "(loss " << first << "→" << last << ") ";
    CHECK(first > 1.5f);          // 初始约 ln(10)≈2.3
    CHECK(last < first * 0.6f);   // 残差块能正常训练则大幅下降
}

int main() {
    std::cout << "=== test_autograd ===\n";
    RUN_TEST(t_linear_chain,          "linear_chain_routing");
    RUN_TEST(t_fanout_same,           "fanout_same_tensor");
    RUN_TEST(t_residual_fanout,       "residual_fanout_accum");
    RUN_TEST(t_aliasing,              "aliasing_clone");
    RUN_TEST(t_diamond,               "diamond_fanout");
    RUN_TEST(t_mul_merge,             "mul_merge_fanout");
    RUN_TEST(t_concat_merge,          "concat_merge_fanout");
    RUN_TEST(t_resnet_block_converges,"resnet_block_converges_gpu");
    std::cout << "\nResults: " << _tests_passed << " passed, "
              << _tests_failed << " failed, " << _tests_skipped << " skipped\n";
    return _tests_failed > 0 ? 1 : 0;
}
