// 向量化验证 —— relu 标量(1 half/线程) vs half8(8 half/线程)
#include "nn/device.hpp"
#include "nn/dma_buf.hpp"
#include <CL/cl.h>
#include <cstdio>
#include <vector>
#include <algorithm>
using namespace nn;
static const char* SRC = R"CLC(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
__kernel void relu_scalar(__global const half* in, __global half* out, int N){
    int i=get_global_id(0); if(i>=N) return;
    float v=(float)in[i]; out[i]=(half)(v<0.0f?0.0f:v);
}
__kernel void relu_vec8(__global const half* in, __global half* out, int N8){
    int i=get_global_id(0); if(i>=N8) return;
    half8 v = vload8(i, in);
    v = fmax(v, (half8)(0.0h));
    vstore8(v, i, out);
}
)CLC";
static Device* DEV; static cl_command_queue PQ;
static double run(cl_kernel k,size_t gs,size_t ls,cl_mem a,cl_mem b,int N,int it=80){
    auto seta=[&](){int i=0;clSetKernelArg(k,i++,sizeof(cl_mem),&a);clSetKernelArg(k,i++,sizeof(cl_mem),&b);clSetKernelArg(k,i++,4,&N);};
    for(int w=0;w<3;w++){seta();clEnqueueNDRangeKernel(PQ,k,1,0,&gs,&ls,0,0,0);}clFinish(PQ);
    std::vector<double> ts;
    for(int j=0;j<it;j++){cl_event e;seta();clEnqueueNDRangeKernel(PQ,k,1,0,&gs,&ls,0,0,&e);clWaitForEvents(1,&e);
        cl_ulong t0,t1;clGetEventProfilingInfo(e,CL_PROFILING_COMMAND_START,8,&t0,0);clGetEventProfilingInfo(e,CL_PROFILING_COMMAND_END,8,&t1,0);
        ts.push_back((t1-t0)/1e6);clReleaseEvent(e);}
    std::sort(ts.begin(),ts.end());return ts[ts.size()/2];
}
int main(){
    DEV=&Device::instance(); if(!DEV->init()||!DEV->gpu_ok()){printf("no gpu\n");return 1;}
    cl_int err; cl_queue_properties p[]={CL_QUEUE_PROPERTIES,CL_QUEUE_PROFILING_ENABLE,0};
    PQ=clCreateCommandQueueWithProperties(DEV->context(),DEV->device(),p,&err);
    cl_device_id dv=DEV->device();
    cl_program prog=clCreateProgramWithSource(DEV->context(),1,&SRC,0,&err);
    if(clBuildProgram(prog,1,&dv,"",0,0)!=CL_SUCCESS){
        size_t L;clGetProgramBuildInfo(prog,dv,CL_PROGRAM_BUILD_LOG,0,0,&L);
        std::vector<char> log(L+1);clGetProgramBuildInfo(prog,dv,CL_PROGRAM_BUILD_LOG,L,log.data(),0);
        printf("build fail:\n%s\n",log.data());return 1;}
    cl_kernel ks=clCreateKernel(prog,"relu_scalar",&err), kv=clCreateKernel(prog,"relu_vec8",&err);
    DmaBuf A,B; size_t big=(size_t)128*100352*4; A.alloc(big);B.alloc(big);
    cl_mem ma=A.gpu(),mb=B.gpu();
    int Ns[]={802816,401408,16384}; const char* tg[]={"conv1out","conv2out","fc1out"};
    size_t L=256;
    printf("%-10s %10s %10s %8s\n","shape","scalar.ms","vec8.ms","speedup");
    for(int i=0;i<3;i++){int N=Ns[i];
        size_t gss=((N+L-1)/L)*L;
        int N8=N/8; size_t gsv=((N8+L-1)/L)*L;
        double s=run(ks,gss,L,ma,mb,N);
        double v=run(kv,gsv,L,ma,mb,N8);
        printf("%-10s %10.4f %10.4f %7.2fx\n",tg[i],s,v,s/v);}
    return 0;
}
