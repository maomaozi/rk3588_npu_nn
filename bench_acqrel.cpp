// acquire/release 开销微基准 —— 隔离 clEnqueueAcquire/ReleaseExternalMemObjectsKHR 单次成本
// 三组对比: (A) 仅 kernel  (B) acq+kernel+rel  (C) 仅 acq+rel
// (B)-(A) = 一对 acquire+release 的净开销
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
    cl_command_queue q = dev.queue();
    const int IT = 2000;

    // 两个尺寸: 小(64KB) 与 conv1 dB 量级(~6.4MB)
    size_t sizes[] = { 64*1024, (size_t)32*100352*2 };
    for(size_t sz : sizes){
        DmaBuf buf; if(!buf.alloc(sz)){ printf("alloc fail\n"); return 1; }
        cl_mem m = buf.gpu(); if(!m){ printf("import fail\n"); return 1; }
        int n = (int)(sz/2);
        cl_kernel k = dev.get_kernel("relu_fwd");
        size_t gs = (size_t)n;
        auto args=[&](){ int i=0;
            clSetKernelArg(k,i++,sizeof(cl_mem),&m);
            clSetKernelArg(k,i++,sizeof(cl_mem),&m);
            clSetKernelArg(k,i++,sizeof(int),&n); };
        // warmup
        for(int w=0;w<5;w++){ dev.acquire(m); args();
            clEnqueueNDRangeKernel(q,k,1,0,&gs,0,0,0,0); dev.release(m); }
        dev.finish();

        auto t0=clk::now();
        for(int i=0;i<IT;i++){ args(); clEnqueueNDRangeKernel(q,k,1,0,&gs,0,0,0,0); }
        dev.finish(); auto t1=clk::now();

        auto t2=clk::now();
        for(int i=0;i<IT;i++){ dev.acquire(m); args();
            clEnqueueNDRangeKernel(q,k,1,0,&gs,0,0,0,0); dev.release(m); }
        dev.finish(); auto t3=clk::now();

        auto t4=clk::now();
        for(int i=0;i<IT;i++){ dev.acquire(m); dev.release(m); }
        dev.finish(); auto t5=clk::now();

        double a=us(t0,t1)/IT, b=us(t2,t3)/IT, c=us(t4,t5)/IT;
        printf("size=%6.2fMB | A:kernel=%.2fus  B:acq+k+rel=%.2fus  C:acq+rel=%.2fus | (B-A)=%.2fus/对\n",
               sz/1048576.0, a, b, c, b-a);
    }
    return 0;
}
