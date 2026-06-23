#include "test_common.hpp"
#include "nn/graph.hpp"
#include "nn/ops/relu.hpp"
#include "nn/ops/flatten.hpp"
#include "nn/device.hpp"
#include "nn/nn.hpp"
using namespace nn;

// ──── 基础测试（原有）──────────────────────────────────────

static void t_build() {
    Device::instance().init();
    Graph g; auto in=Tensor::create({2,4},DType::Float32);
    for(int i=0;i<8;i++)in->f32()[i]=(float)i-2.0f;
    auto relu=std::make_shared<ReLU>();g.add_op(relu,{in});
    auto flat=std::make_shared<Flatten>();g.add_op(flat,{in});
    g.build();
    CHECK(g.ops().size()==2);CHECK(g.topo_order().size()==2);
}
static void t_forward() {
    Device::instance().init();
    Graph g; auto in=Tensor::create({6},DType::Float32);
    in->f32()[0]=1.0f;in->f32()[1]=-1.0f;in->f32()[2]=2.0f;
    in->f32()[3]=-3.0f;in->f32()[4]=0.0f;in->f32()[5]=4.0f;
    g.add_op(std::make_shared<ReLU>(),{in});
    g.build();g.forward();
    Device::instance().finish();
    CHECK(g.output()->numel()==6);
}
static void t_reset() {
    Graph g; auto in=Tensor::create({2},DType::Float32);
    g.add_op(std::make_shared<ReLU>(),{in});CHECK(g.ops().size()==1);
    g.reset();CHECK(g.ops().size()==0);
}

// ──── 多输入节点连接测试 ──────────────────────────────────

static void t_multi_input_connection() {
    // 验证 SoftmaxCrossEntropy 的 labels 输入正确传播
    Device::instance().init();
    int B=3, C=4;
    auto logits = Tensor::create({B, C}, DType::Float16);
    auto labels = Tensor::create({B}, DType::Int32);

    // 设置 logits（偏置分布，便于预测）
    for (int b=0;b<B;b++) {
        labels->i32()[b] = b % C;
        for (int c=0;c<C;c++)
            logits->f16()[b*C+c] = (float16)(c == labels->i32()[b] ? 5.0f : 0.1f);
    }

    Graph g;
    // ReLU 保持原值（输入均为正）
    auto relu_out = g.add_op(std::make_shared<ReLU>(), {logits})[0];
    auto loss_t   = g.add_op(std::make_shared<SoftmaxCrossEntropy>(), {relu_out, labels})[0];

    g.build(); g.forward();
    Device::instance().finish();

    float loss = loss_t->f32()[0];
    // 高置信度正确预测 → loss 应很小
    CHECK(loss < 0.5f);
    CHECK(!std::isnan(loss));
}

// ──── 数据覆写测试（验证 forward 后用户引用正确）───────────

static void t_forward_overwrites_user_refs() {
    // 验证: forward() 后，用户持有的 add_op 返回值被正确更新
    Device::instance().init();
    auto in = Tensor::create({4}, DType::Float32);
    in->f32()[0]=-1.0f; in->f32()[1]=2.0f;
    in->f32()[2]=-3.0f; in->f32()[3]=4.0f;

    Graph g;
    auto r1 = g.add_op(std::make_shared<ReLU>(), {in})[0];    // 用户持有 r1
    auto r2 = g.add_op(std::make_shared<ReLU>(), {r1})[0];    // 用户持有 r2

    g.build(); g.forward();
    Device::instance().finish();

    // r2 应该是 ReLU(ReLU(in)) = ReLU(in)（因为 ReLU 幂等）
    auto* o = r2->f32();
    CHECK_CLOSE(o[0], 0.0f, 1e-4f);   // max(0,-1) → 0
    CHECK_CLOSE(o[1], 2.0f, 1e-4f);   // max(0,2)  → 2
    CHECK_CLOSE(o[2], 0.0f, 1e-4f);   // max(0,-3) → 0
    CHECK_CLOSE(o[3], 4.0f, 1e-4f);   // max(0,4)  → 4
}

// ──── 训练权重变化测试 ────────────────────────────────────

static void t_training_weight_change() {
    // 验证: forward+backward+SGD 后权重确实发生变化
    Device::instance().init();
    int B=2, H=4, W=4;
    auto img = Tensor::create({B, 1, H, W}, DType::Float16);
    auto labels = Tensor::create({B}, DType::Int32);

    // 填充随机输入
    for (int i=0;i<B*H*W;i++)
        img->f16()[i] = (float16)((float)(i % 100) / 100.0f);
    labels->i32()[0]=0; labels->i32()[1]=1;

    Graph g;
    auto c1  = g.add_op(std::make_shared<Conv2D>(1, 2, 3, 1, 1), {img})[0];
    auto r1  = g.add_op(std::make_shared<ReLU>(), {c1})[0];
    auto p1  = g.add_op(std::make_shared<MaxPool2D>(2, 2, 0), {r1})[0];
    auto f   = g.add_op(std::make_shared<Flatten>(), {p1})[0];
    int fd   = f->dim(1);
    auto fc  = g.add_op(std::make_shared<Linear>(fd, 3, true, false), {f})[0];
    auto lt  = g.add_op(std::make_shared<SoftmaxCrossEntropy>(), {fc, labels})[0];

    g.build();

    // 记录初始权重（Linear 的偏置）
    auto linear_bias_before = g.ops()[4]->params_[1]->f16()[0];

    // 执行一次训练迭代
    g.forward();
    Device::instance().finish();
    float loss_before = lt->f32()[0];

    g.backward();
    SGD sgd(0.1f, 0.0f, 0.0f);  // lr=0.1, 无动量, 无衰减

    // 记录梯度是否非零
    auto& lin_dW = g.ops()[4]->grad_params_[0];
    float max_grad = 0.0f;
    auto* dw = lin_dW->f32();
    for (int i=0;i<lin_dW->numel();i++)
        if (std::fabs(dw[i]) > max_grad) max_grad = std::fabs(dw[i]);
    CHECK(max_grad > 0.0f);  // 梯度应非零

    sgd.step(g.ops());
    Device::instance().finish();

    // 权重应变化
    auto linear_bias_after = g.ops()[4]->params_[1]->f16()[0];
    CHECK(linear_bias_before != linear_bias_after);  // SGD 确实更新了权重

    sgd.zero_grad(g.ops());

    // 再跑一次前向，loss 应变化（因为权重变了）
    g.forward();
    Device::instance().finish();
    float loss_after = lt->f32()[0];
    CHECK(loss_before != loss_after);  // loss 随权重更新而变化

    std::cout << "      loss_before=" << loss_before << " loss_after=" << loss_after
              << " max_grad=" << max_grad << "\n";
}

// ──── 链式数据流完整性测试 ────────────────────────────────

static void t_chain_dataflow_integrity() {
    // 验证: 长链中每个节点的输入来自正确的上游节点
    Device::instance().init();
    auto in = Tensor::create({8}, DType::Float32);
    for (int i=0;i<8;i++) in->f32()[i] = (float)(i - 4);  // [-4, -3, -2, -1, 0, 1, 2, 3]

    Graph g;
    auto r1 = g.add_op(std::make_shared<ReLU>(), {in})[0];
    auto r2 = g.add_op(std::make_shared<ReLU>(), {r1})[0];
    auto r3 = g.add_op(std::make_shared<ReLU>(), {r2})[0];

    g.build(); g.forward();
    Device::instance().finish();

    // 经过 3 次 ReLU，正值保留，负值→0
    auto* o = r3->f32();
    CHECK_CLOSE(o[0], 0.0f, 1e-4f);  // -4
    CHECK_CLOSE(o[1], 0.0f, 1e-4f);  // -3
    CHECK_CLOSE(o[2], 0.0f, 1e-4f);  // -2
    CHECK_CLOSE(o[3], 0.0f, 1e-4f);  // -1
    CHECK_CLOSE(o[4], 0.0f, 1e-4f);  // 0
    CHECK_CLOSE(o[5], 1.0f, 1e-4f);  // 1
    CHECK_CLOSE(o[6], 2.0f, 1e-4f);  // 2
    CHECK_CLOSE(o[7], 3.0f, 1e-4f);  // 3
}

// ──── 反向梯度流测试 ──────────────────────────────────────

static void t_backward_gradient_flow() {
    // 验证: backward() 能将梯度传播到第一个可训练算子
    Device::instance().init();
    int B=2, C=3;
    auto x = Tensor::create({B, C}, DType::Float16);
    for (int i=0;i<B*C;i++) x->f16()[i] = (float16)((float)(i+1) * 0.5f);
    auto labels = Tensor::create({B}, DType::Int32);
    labels->i32()[0]=0; labels->i32()[1]=1;

    Graph g;
    auto fc  = g.add_op(std::make_shared<Linear>(C, 4, true, false), {x})[0];
    auto lt  = g.add_op(std::make_shared<SoftmaxCrossEntropy>(), {fc, labels})[0];

    g.build();
    g.forward();
    Device::instance().finish();
    float loss = lt->f32()[0];
    CHECK(!std::isnan(loss));

    // 记录初始 dW
    auto& dW = g.ops()[0]->grad_params_[0];
    int dw_numel = dW->numel();
    std::vector<float> dw_before(dw_numel);
    for (int i=0;i<dw_numel;i++) dw_before[i] = dW->f32()[i];

    g.backward();

    // backward 后 dW 应发生变化（累积了梯度）
    bool changed = false;
    for (int i=0;i<dw_numel;i++)
        if (std::fabs(dW->f32()[i] - dw_before[i]) > 1e-8f) { changed = true; break; }
    CHECK(changed);

    std::cout << "      loss=" << loss << "\n";
}

// ──── 两个算子使用同一外部输入（非完全线性图）─────────────

static void t_shared_external_input() {
    // 验证: 两个算子可以接受同一个外部输入（而非前者输出给后者）
    Device::instance().init();
    auto in = Tensor::create({6}, DType::Float32);
    in->f32()[0]=1.0f; in->f32()[1]=-1.0f; in->f32()[2]=2.0f;
    in->f32()[3]=-3.0f; in->f32()[4]=0.0f; in->f32()[5]=4.0f;

    Graph g;
    auto r1 = g.add_op(std::make_shared<ReLU>(), {in})[0];
    auto r2 = g.add_op(std::make_shared<ReLU>(), {in})[0];  // 使用同一输入！

    g.build(); g.forward();
    Device::instance().finish();

    // r1 和 r2 都应是 ReLU(in)，互不影响
    auto* o1 = r1->f32();
    auto* o2 = r2->f32();
    CHECK_CLOSE(o1[0], 1.0f, 1e-4f); CHECK_CLOSE(o1[1], 0.0f, 1e-4f);
    CHECK_CLOSE(o2[0], 1.0f, 1e-4f); CHECK_CLOSE(o2[1], 0.0f, 1e-4f);
}

// ──── 新 API: chain() 链式构图 ────────────────────────────

static void t_chain_api() {
    // 验证: g.chain(in).then<>()... 与逐个 add_op 行为一致
    Device::instance().init();
    auto in = Tensor::create({8}, DType::Float32);
    for (int i=0;i<8;i++) in->f32()[i] = (float)(i - 4);

    Graph g;
    auto out = g.chain(in)
                 .then<ReLU>()
                 .then<ReLU>()
                 .then<ReLU>()
                 .out();
    g.build();
    CHECK(g.ops().size() == 3);
    g.forward();
    Device::instance().finish();

    auto* o = out->f32();
    CHECK_CLOSE(o[0], 0.0f, 1e-4f);  // -4
    CHECK_CLOSE(o[4], 0.0f, 1e-4f);  // 0
    CHECK_CLOSE(o[5], 1.0f, 1e-4f);  // 1
    CHECK_CLOSE(o[7], 3.0f, 1e-4f);  // 3
    // out() 与 g.output() 应指向同一张量
    CHECK(out == g.output());
}

// ──── 新 API: add() 变参（单输出 + 多输入），省去 {} 和 [0] ──

static void t_add_variadic() {
    Device::instance().init();
    int B=3, C=4;
    auto logits = Tensor::create({B, C}, DType::Float16);
    auto labels = Tensor::create({B}, DType::Int32);
    for (int b=0;b<B;b++) {
        labels->i32()[b] = b % C;
        for (int c=0;c<C;c++)
            logits->f16()[b*C+c] = (float16)(c == labels->i32()[b] ? 5.0f : 0.1f);
    }

    Graph g;
    auto relu_out = g.add(std::make_shared<ReLU>(), logits);                       // 单输入
    auto loss_t   = g.add(std::make_shared<SoftmaxCrossEntropy>(), relu_out, labels); // 双输入
    g.build(); g.forward();
    Device::instance().finish();

    float loss = loss_t->f32()[0];
    CHECK(loss < 0.5f);
    CHECK(!std::isnan(loss));
}

// ──── 新 API: train()/eval() 全图模式传播 ─────────────────

static void t_train_eval_mode() {
    Device::instance().init();
    auto in = Tensor::create({16}, DType::Float32);
    for (int i=0;i<16;i++) in->f32()[i] = (float)(i + 1);

    Graph g;
    auto d = g.add(std::make_shared<Dropout>(0.5f), in);
    g.add(std::make_shared<ReLU>(), d);
    g.build();

    // eval(): 所有算子 training_ 应为 false
    g.eval();
    for (auto& op : g.ops()) CHECK(op->training_ == false);
    // 推理模式下 Dropout 直通，前向不应崩溃
    g.forward();
    Device::instance().finish();

    // train(): 所有算子 training_ 应为 true
    g.train();
    for (auto& op : g.ops()) CHECK(op->training_ == true);
}

int main() {
    std::cout << "=== test_graph ===\n";
    RUN_TEST(t_build,                    "build_simple_chain");
    RUN_TEST(t_forward,                  "forward_chain");
    RUN_TEST(t_reset,                    "reset");
    RUN_TEST(t_multi_input_connection,   "multi_input_connection");
    RUN_TEST(t_forward_overwrites_user_refs, "forward_overwrites_user_refs");
    RUN_TEST(t_training_weight_change,   "training_weight_change");
    RUN_TEST(t_chain_dataflow_integrity, "chain_dataflow_integrity");
    RUN_TEST(t_backward_gradient_flow,   "backward_gradient_flow");
    RUN_TEST(t_shared_external_input,    "shared_external_input");
    RUN_TEST(t_chain_api,                "chain_api");
    RUN_TEST(t_add_variadic,             "add_variadic");
    RUN_TEST(t_train_eval_mode,          "train_eval_mode");
    std::cout << "\nResults: " << _tests_passed << " passed, "
              << _tests_failed << " failed, " << _tests_skipped << " skipped\n";
    return _tests_failed > 0 ? 1 : 0;
}
