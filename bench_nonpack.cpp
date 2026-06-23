// 非 pack GPU 内核微基准 —— MNIST 路径 relu/pool/softmax/adam 等
#include "nn/device.hpp"
#include "nn/dma_buf.hpp"
#include <CL/cl.h>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <functional>
using namespace nn;
static int up(int x,int a){return (x+a-1)&~(a-1);}
static cl_command_queue PQ; static Device* DEV;
static double run_k(const char* nm,int dims,size_t* gs,size_t* ls,
                    std::function<void(cl_kernel,int&)> sa,int iters=50){
    cl_kernel k=clCreateKernel(DEV->program(),nm,nullptr);
    if(!k){printf("  [%s] not found\n",nm);return -1;}
    for(int w=0;w<3;w++){int i=0;sa(k,i);clEnqueueNDRangeKernel(PQ,k,dims,nullptr,gs,ls,0,nullptr,nullptr);}
    clFinish(PQ);
    std::vector<double> ts;
    for(int it=0;it<iters;it++){cl_event e;int i=0;sa(k,i);
        clEnqueueNDRangeKernel(PQ,k,dims,nullptr,gs,ls,0,nullptr,&e);clWaitForEvents(1,&e);
        cl_ulong a,b;clGetEventProfilingInfo(e,CL_PROFILING_COMMAND_START,8,&a,0);
        clGetEventProfilingInfo(e,CL_PROFILING_COMMAND_END,8,&b,0);ts.push_back((b-a)/1e6);clReleaseEvent(e);}
    std::sort(ts.begin(),ts.end());clReleaseKernel(k);return ts[ts.size()/2];
}
static void sI(cl_kernel k,int&i,const int*a,int n){for(int j=0;j<n;j++)clSetKernelArg(k,i++,sizeof(int),&a[j]);}
static void sM(cl_kernel k,int&i,cl_mem m){clSetKernelArg(k,i++,sizeof(cl_mem),&m);}
static void sF(cl_kernel k,int&i,float v){clSetKernelArg(k,i++,sizeof(float),&v);}
int main(){
    DEV=&Device::instance(); if(!DEV->init()||!DEV->gpu_ok()){printf("no gpu\n");return 1;}
    cl_int err; cl_queue_properties p[]={CL_QUEUE_PROPERTIES,CL_QUEUE_PROFILING_ENABLE,0};
    PQ=clCreateCommandQueueWithProperties(DEV->context(),DEV->device(),p,&err);
    struct B{DmaBuf d;cl_mem m;void mk(size_t b){d.alloc(b);m=d.gpu();}};
    B H1,H2,H3,F1,F2,F3,F4,I1,I2;
    size_t big=(size_t)128*100352*4;
    H1.mk(big);H2.mk(big);H3.mk(big);F1.mk(big);F2.mk(big);F3.mk(big);F4.mk(big);I1.mk(big);I2.mk(big);
    printf("%-16s %-22s %12s %9s\n","kernel","shape","threads","ms");
    printf("--------------------------------------------------------------\n");
    auto rep=[&](const char*n,const char*t,long thr,double ms){printf("%-16s %-22s %12ld %9.4f\n",n,t,thr,ms);};
    size_t L1=256;
    // relu fwd/bwd 三个尺寸
    int Ns[]={802816,401408,16384}; const char* tag[]={"conv1out","conv2out","fc1out"};
    for(int i=0;i<3;i++){int N=Ns[i];size_t gs=((N+L1-1)/L1)*L1;
        rep("relu_fwd",tag[i],N,run_k("relu_fwd",1,&gs,&L1,[&](cl_kernel k,int&x){sM(k,x,H1.m);sM(k,x,H2.m);clSetKernelArg(k,x++,4,&N);}));
        rep("relu_bwd",tag[i],N,run_k("relu_bwd",1,&gs,&L1,[&](cl_kernel k,int&x){sM(k,x,H1.m);sM(k,x,H2.m);clSetKernelArg(k,x++,4,&N);}));}
    printf("--------------------------------------------------------------\n");
    // pool/pool_bwd 两层
    struct P{int tC,H,W,OH,OW;const char*t;} ps[]={{1024,28,28,14,14,"pool1"},{2048,14,14,7,7,"pool2"}};
    for(auto&q:ps){
        {size_t gs[3]={(size_t)q.OW,(size_t)q.OH,(size_t)q.tC};
         rep("pool",q.t,(long)q.OW*q.OH*q.tC,run_k("pool",3,gs,nullptr,[&](cl_kernel k,int&x){sM(k,x,H1.m);sM(k,x,H2.m);sM(k,x,I1.m);int a[]={q.tC,q.H,q.W,q.OH,q.OW};sI(k,x,a,5);}));}
        {size_t gs[3]={(size_t)q.W,(size_t)q.H,(size_t)q.tC};
         rep("pool_bwd",q.t,(long)q.W*q.H*q.tC,run_k("pool_bwd",3,gs,nullptr,[&](cl_kernel k,int&x){sM(k,x,H1.m);sM(k,x,I1.m);sM(k,x,H2.m);int a[]={q.tC,q.H,q.W,q.OH,q.OW};sI(k,x,a,5);}));}}
    printf("--------------------------------------------------------------\n");
    // softmax_ce_fwd B=128 C=10
    {int Bb=128,C=10;size_t ls=128,gs=(size_t)Bb*ls;
     rep("softmax_ce_fwd","B128 C10",(long)gs,run_k("softmax_ce_fwd",1,&gs,&ls,[&](cl_kernel k,int&x){sM(k,x,H1.m);sM(k,x,F1.m);sM(k,x,I1.m);sM(k,x,I2.m);int a[]={Bb,C};sI(k,x,a,2);}));}
    printf("--------------------------------------------------------------\n");
    // adam_w / adam_wt_fuse / adam_bias  (fc1: rows=128 cols=784)
    {int rows=128,cols=784,Ws=cols,WTs=up(rows,16);
     {size_t gs=(size_t)rows*cols;
      rep("adam_w","fc1 W 128x784",(long)gs,run_k("adam_w",1,&gs,nullptr,[&](cl_kernel k,int&x){sM(k,x,H1.m);sM(k,x,F1.m);sM(k,x,F2.m);sM(k,x,F3.m);sM(k,x,F4.m);int a[]={rows,cols,Ws};sI(k,x,a,3);float f[]={1e-3f,.9f,.999f,1e-8f,0,.1f,.1f};for(float v:f)sF(k,x,v);}));}
     {size_t gs[2]={(size_t)cols,(size_t)rows};
      rep("adam_wt_fuse","fc1 W 128x784",(long)rows*cols,run_k("adam_wt_fuse",2,gs,nullptr,[&](cl_kernel k,int&x){sM(k,x,H1.m);sM(k,x,F1.m);sM(k,x,F2.m);sM(k,x,F3.m);sM(k,x,F4.m);sM(k,x,H2.m);int a[]={rows,cols,Ws,WTs};sI(k,x,a,4);float f[]={1e-3f,.9f,.999f,1e-8f,0,.1f,.1f};for(float v:f)sF(k,x,v);}));}
     {int n=128;size_t gs=n;
      rep("adam_bias","fc1 b 128",n,run_k("adam_bias",1,&gs,nullptr,[&](cl_kernel k,int&x){sM(k,x,H1.m);sM(k,x,F1.m);sM(k,x,F2.m);sM(k,x,F3.m);sM(k,x,F4.m);clSetKernelArg(k,x++,4,&n);float f[]={1e-3f,.9f,.999f,1e-8f,.1f,.1f};for(float v:f)sF(k,x,v);}));}}
    printf("\nDone.\n");return 0;
}
