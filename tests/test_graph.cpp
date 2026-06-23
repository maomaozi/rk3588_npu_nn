#include "test_common.hpp"
#include "nn/graph.hpp"
#include "nn/ops/relu.hpp"
#include "nn/ops/flatten.hpp"
#include "nn/device.hpp"
using namespace nn;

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

int main() {
    std::cout << "=== test_graph ===\n";
    RUN_TEST(t_build,   "build_simple_chain");
    RUN_TEST(t_forward, "forward_chain");
    RUN_TEST(t_reset,   "reset");
    std::cout << "\nResults: " << _tests_passed << " passed, "
              << _tests_failed << " failed, " << _tests_skipped << " skipped\n";
    return _tests_failed > 0 ? 1 : 0;
}
