// 既有算子 GPU 内核多尺寸微基准 —— 评估显式 local size 调优收益
#include "nn/device.hpp"
#include "nn/dma_buf.hpp"
#include <CL/cl.h>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <functional>
#include <string>

using namespace nn;
static Device* DEV; static cl_command_queue PQ;
struct Buf { DmaBuf db; cl_mem m=nullptr; void make(size_t b){ db.alloc(b); m=db.gpu(); } };

static double run_k(const char* name,int dims,size_t* gs,size_t* ls,
                    std::function<void(cl_kernel,int&)> sa,int iters=100){
    cl_kernel k=clCreateKernel(DEV->program(),name,nullptr);
    if(!k){printf("  [%s] not found\n",name);return -1;}
    for(int w=0;w<5;w++){int i=0;sa(k,i);clEnqueueNDRangeKernel(PQ,k,dims,nullptr,gs,ls,0,nullptr,nullptr);}
    clFinish(PQ);
    std::vector<double> ts;
    for(int it=0;it<iters;it++){cl_event e;int i=0;sa(k,i);
        clEnqueueNDRangeKernel(PQ,k,dims,nullptr,gs,ls,0,nullptr,&e);clWaitForEvents(1,&e);
        cl_ulong t0,t1;clGetEventProfilingInfo(e,CL_PROFILING_COMMAND_START,sizeof(t0),&t0,nullptr);
        clGetEventProfilingInfo(e,CL_PROFILING_COMMAND_END,sizeof(t1),&t1,nullptr);
        ts.push_back((t1-t0)/1e6);clReleaseEvent(e);}
    std::sort(ts.begin(),ts.end());clReleaseKernel(k);return ts[ts.size()/2];
}
static void sM(cl_kernel k,int&i,cl_mem m){clSetKernelArg(k,i++,sizeof(cl_mem),&m);}
static void sI(cl_kernel k,int&i,int v){clSetKernelArg(k,i++,sizeof(int),&v);}
static void sF(cl_kernel k,int&i,float v){clSetKernelArg(k,i++,sizeof(float),&v);}

int main(){
    DEV=&Device::instance();
    if(!DEV->init()||!DEV->gpu_ok()){printf("no gpu\n");return 1;}
    cl_int err;cl_queue_properties p[]={CL_QUEUE_PROPERTIES,CL_QUEUE_PROFILING_ENABLE,0};
    PQ=clCreateCommandQueueWithProperties(DEV->context(),DEV->device(),p,&err);
    Buf A,B,C,D,E,F; size_t big=(size_t)8*1024*1024*4;
    A.make(big);B.make(big);C.make(big);D.make(big);E.make(big);F.make(big);

    printf("=== relu_fwd (in,out,N) :  auto vs ls=256 ===\n");
    for(int N:{8192,65536,262144,1048576,4194304}){
        auto sa=[&](cl_kernel k,int&i){sM(k,i,A.m);sM(k,i,B.m);sI(k,i,N);};
        size_t g=N; double a=run_k("relu_fwd",1,&g,nullptr,sa);
        size_t ls=256,g2=((N+ls-1)/ls)*ls; double b=run_k("relu_fwd",1,&g2,&ls,sa);
        printf("  N=%-9d auto=%.4f  ls256=%.4f  speedup=%.2fx\n",N,a,b,a/b);
    }
    printf("=== add_fwd (a,b,out,N) ===\n");
    for(int N:{65536,262144,1048576,4194304}){
        auto sa=[&](cl_kernel k,int&i){sM(k,i,A.m);sM(k,i,B.m);sM(k,i,C.m);sI(k,i,N);};
        size_t g=N; double a=run_k("add_fwd",1,&g,nullptr,sa);
        size_t ls=256,g2=((N+ls-1)/ls)*ls; double b=run_k("add_fwd",1,&g2,&ls,sa);
        printf("  N=%-9d auto=%.4f  ls256=%.4f  speedup=%.2fx\n",N,a,b,a/b);
    }
    printf("=== bn_fwd (elementwise C*NHW) ===\n");
    struct S{int C,NHW;}; for(S q:std::vector<S>{{8,784},{32,784},{64,196},{256,3136}}){
        int N=q.C*q.NHW;
        auto sa=[&](cl_kernel k,int&i){sM(k,i,A.m);sM(k,i,B.m);sM(k,i,C.m);sM(k,i,D.m);sM(k,i,E.m);sM(k,i,F.m);
            sI(k,i,q.C);sI(k,i,q.NHW);sF(k,i,1e-5f);};
        size_t g=N; double a=run_k("bn_fwd",1,&g,nullptr,sa);
        size_t ls=256,g2=((N+ls-1)/ls)*ls; double b=run_k("bn_fwd",1,&g2,&ls,sa);
        printf("  C=%-4d NHW=%-5d N=%-8d auto=%.4f  ls256=%.4f  speedup=%.2fx\n",q.C,q.NHW,N,a,b,a/b);
    }
    printf("=== pool (maxpool 2x2, 3D) :  auto vs ls={?,?,1} ===\n");
    struct P{int C,H,W;}; for(P q:std::vector<P>{{8,28,28},{32,28,28},{64,56,56},{256,56,56}}){
        int OH=q.H/2,OW=q.W/2;
        auto sa=[&](cl_kernel k,int&i){sM(k,i,A.m);sM(k,i,B.m);sM(k,i,C.m);
            sI(k,i,q.C);sI(k,i,q.H);sI(k,i,q.W);sI(k,i,OH);sI(k,i,OW);};
        size_t g[3]={(size_t)OW,(size_t)OH,(size_t)q.C};
        double a=run_k("pool",3,g,nullptr,sa);
        printf("  C=%-4d %dx%d  auto=%.4f\n",q.C,q.H,q.W,a);
    }
    return 0;
}
