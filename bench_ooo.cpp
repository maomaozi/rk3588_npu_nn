// 乱序队列验证 —— 两个独立 kernel: 有序(串行) vs 乱序(可能重叠)
// 若乱序 < 有序 → 驱动支持重叠/流水线; 若相等 → Mali 串行执行(P0-a 无 GPU||GPU 收益)
#include "nn/device.hpp"
#include "nn/dma_buf.hpp"
#include <CL/cl.h>
#include <cstdio>
#include <chrono>
using namespace nn;
using clk = std::chrono::high_resolution_clock;
static double us(clk::time_point a, clk::time_point b){
    return std::chrono::duration<double,std::micro>(b-a).count();
}
int main(){
    auto& dev = Device::instance();
    if(!dev.init() || !dev.gpu_ok()){ printf("no gpu\n"); return 1; }
    cl_int err;
    cl_command_queue qin = clCreateCommandQueueWithProperties(dev.context(),dev.device(),nullptr,&err);
    cl_queue_properties oo[]={CL_QUEUE_PROPERTIES,CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE,0};
    cl_command_queue qoo = clCreateCommandQueueWithProperties(dev.context(),dev.device(),oo,&err);
    if(err!=CL_SUCCESS){ printf("OOO queue create fail err=%d (驱动可能不支持乱序)\n",err); return 1; }
    printf("OOO 队列创建成功\n");

    const int IT=1000;
    size_t sizes[]={ (size_t)256*1024, (size_t)4*1024*1024 };
    for(size_t sz: sizes){
        DmaBuf bA,bB; bA.alloc(sz); bB.alloc(sz);
        cl_mem mA=bA.gpu(), mB=bB.gpu();
        int n=(int)(sz/2);
        cl_kernel k=dev.get_kernel("relu_fwd");
        size_t gs=(size_t)n;
        auto enq=[&](cl_command_queue q, cl_mem m){
            int i=0; clSetKernelArg(k,i++,sizeof(cl_mem),&m);
            clSetKernelArg(k,i++,sizeof(cl_mem),&m); clSetKernelArg(k,i++,sizeof(int),&n);
            clEnqueueNDRangeKernel(q,k,1,0,&gs,0,0,0,0); };
        // warmup
        for(int w=0;w<5;w++){ enq(qin,mA); enq(qin,mB);} clFinish(qin);

        // 单 kernel 基准 (有序)
        auto s0=clk::now(); for(int i=0;i<IT;i++){ enq(qin,mA);} clFinish(qin); auto s1=clk::now();
        double one=us(s0,s1)/IT;

        // 两独立 kernel — 有序队列
        auto t0=clk::now(); for(int i=0;i<IT;i++){ enq(qin,mA); enq(qin,mB);} clFinish(qin); auto t1=clk::now();
        double in2=us(t0,t1)/IT;

        // 两独立 kernel — 乱序队列
        auto t2=clk::now(); for(int i=0;i<IT;i++){ enq(qoo,mA); enq(qoo,mB);} clFinish(qoo); auto t3=clk::now();
        double oo2=us(t2,t3)/IT;

        printf("size=%5.2fMB | 1核=%.1fus  2核有序=%.1fus  2核乱序=%.1fus | 乱序/有序=%.2f%s\n",
               sz/1048576.0, one, in2, oo2, oo2/in2,
               oo2 < in2*0.85 ? "  <- 有重叠!" : "  (无重叠,串行)");
    }
    clReleaseCommandQueue(qin); clReleaseCommandQueue(qoo);
    return 0;
}
