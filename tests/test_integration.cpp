#include "test_common.hpp"
#include "nn/nn.hpp"
using namespace nn;

static void t_relu_flat_chain() {
    Device::instance().init();
    auto in=Tensor::create({2,2,2},DType::Float32);
    in->f32()[0]=1.0f;in->f32()[1]=-1.0f;in->f32()[2]=2.0f;in->f32()[3]=-2.0f;
    in->f32()[4]=3.0f;in->f32()[5]=-3.0f;in->f32()[6]=4.0f;in->f32()[7]=-4.0f;
    Graph g;
    auto r_out=g.add_op(std::make_shared<ReLU>(),{in})[0];
    auto f_out=g.add_op(std::make_shared<Flatten>(),{r_out})[0];
    g.build();g.forward();
    Device::instance().finish();
    auto*o=f_out->f32();
    CHECK_CLOSE(o[0],1.0f,1e-4f);CHECK_CLOSE(o[1],0.0f,1e-4f);
    CHECK_CLOSE(o[2],2.0f,1e-4f);CHECK_CLOSE(o[3],0.0f,1e-4f);
    CHECK_CLOSE(o[4],3.0f,1e-4f);CHECK_CLOSE(o[5],0.0f,1e-4f);
    CHECK_CLOSE(o[6],4.0f,1e-4f);CHECK_CLOSE(o[7],0.0f,1e-4f);
}
static void t_cnn_no_crash() {
    Device::instance().init();
    int B=2,H=8,W=8;
    auto img=Tensor::create({B,1,H,W},DType::Float16);
    for(int i=0;i<B*H*W;i++)img->f16()[i]=(float16)((float)(i%256)/255.0f);
    auto labels=Tensor::create({B},DType::Int32);
    labels->i32()[0]=0;labels->i32()[1]=1;
    Graph g;
    auto c1=g.add_op(std::make_shared<Conv2D>(1,2,3,1,1),{img})[0];
    auto r1=g.add_op(std::make_shared<ReLU>(),{c1})[0];
    auto p1=g.add_op(std::make_shared<MaxPool2D>(2,2,0),{r1})[0];
    auto f=g.add_op(std::make_shared<Flatten>(),{p1})[0];
    int fd=f->dim(1);
    auto fc=g.add_op(std::make_shared<Linear>(fd,3,true,false),{f})[0];
    auto lt=g.add_op(std::make_shared<SoftmaxCrossEntropy>(),{fc,labels})[0];
    g.build();g.forward();
    Device::instance().finish();
    float loss=lt->f32()[0];
    CHECK(loss>0.0f);CHECK(!std::isnan(loss));
    g.backward();
    SGD sgd(0.01f);sgd.step(g.ops());sgd.zero_grad(g.ops());
    std::cout << "      loss=" << loss << "\n";
}

int main() {
    std::cout << "=== test_integration ===\n";
    RUN_TEST(t_relu_flat_chain, "relu_flatten_chain");
    RUN_TEST(t_cnn_no_crash,    "cnn_forward_backward");
    std::cout << "\nResults: " << _tests_passed << " passed, "
              << _tests_failed << " failed, " << _tests_skipped << " skipped\n";
    return _tests_failed > 0 ? 1 : 0;
}
