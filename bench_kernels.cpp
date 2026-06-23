// GPU 内核微基准 —— profiling 队列测量 MNIST 路径各数据搬运内核耗时
#include "nn/device.hpp"
#include "nn/dma_buf.hpp"
#include <CL/cl.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>
#include <string>
#include <functional>

using namespace nn;
static int up(int x,int a){return (x+a-1)&~(a-1);}

static cl_command_queue PQ;     // profiling queue
static Device* DEV;

// 大缓冲池：足够大，按需绑定
struct Buf { DmaBuf db; cl_mem m=nullptr; void make(size_t bytes){ db.alloc(bytes); m=db.gpu(); } };

static double run_kernel(const char* name, int dims, size_t* gs,
                         std::function<void(cl_kernel,int&)> setargs, int iters=50){
    cl_kernel k = clCreateKernel(DEV->program(), name, nullptr);
    if(!k){ printf("  [%s] kernel not found\n", name); return -1; }
    // warmup
    for(int w=0; w<3; w++){ int idx=0; setargs(k,idx);
        clEnqueueNDRangeKernel(PQ,k,dims,nullptr,gs,nullptr,0,nullptr,nullptr); }
    clFinish(PQ);
    std::vector<double> ts;
    for(int it=0; it<iters; it++){
        cl_event e; int idx=0; setargs(k,idx);
        clEnqueueNDRangeKernel(PQ,k,dims,nullptr,gs,nullptr,0,nullptr,&e);
        clWaitForEvents(1,&e);
        cl_ulong t0,t1;
        clGetEventProfilingInfo(e,CL_PROFILING_COMMAND_START,sizeof(t0),&t0,nullptr);
        clGetEventProfilingInfo(e,CL_PROFILING_COMMAND_END,sizeof(t1),&t1,nullptr);
        ts.push_back((t1-t0)/1e6); // ms
        clReleaseEvent(e);
    }
    std::sort(ts.begin(),ts.end());
    double med = ts[ts.size()/2];
    clReleaseKernel(k);
    return med;
}

static void setI(cl_kernel k,int& idx,const int* a,int n){ for(int j=0;j<n;j++) clSetKernelArg(k,idx++,sizeof(int),&a[j]); }
static void setM(cl_kernel k,int& idx,cl_mem m){ clSetKernelArg(k,idx++,sizeof(cl_mem),&m); }

int main(){
    DEV=&Device::instance();
    if(!DEV->init()){ printf("device init fail\n"); return 1; }
    if(!DEV->gpu_ok()){ printf("GPU not available\n"); return 1; }
    cl_int err;
    cl_queue_properties props[]={CL_QUEUE_PROPERTIES,CL_QUEUE_PROFILING_ENABLE,0};
    PQ=clCreateCommandQueueWithProperties(DEV->context(),DEV->device(),props,&err);

    // 通用大缓冲（>= 最大需求）。最大: im2col_nat conv1 dB = Kp*Np*2 = 32*100352*2 ~ 6.4MB; fp32 C 同量级
    Buf A,Bb,C,IMG,OUT,AM;
    size_t big = (size_t)128*100352*4; // ~51MB 充裕
    A.make(big); Bb.make(big); C.make(big); IMG.make(big); OUT.make(big); AM.make(big);
    { int* nd=AM.db.i32(); for(int n=0;n<128;n++){ nd[n*3]=n/9; nd[n*3+1]=(n/3)%3; nd[n*3+2]=n%3; } } // ndec (k=3)

    printf("%-18s %-28s %12s %10s\n","kernel","size(MNIST layer)","threads","ms");
    printf("------------------------------------------------------------------------\n");
    auto report=[&](const char* nm,const char* tag,long thr,double ms){
        printf("%-18s %-28s %12ld %10.4f\n",nm,tag,thr,ms);
    };

    // ===== Conv1: Ci=1,H=W=28,k=3,s=1,p=1, B=128 =====
    { int B=128,Ci=1,H=28,W=28,k=3,s=1,p=1,OH=28,OW=28,Co=8;
      int Kdim=Ci*k*k, Nt=B*OH*OW, Kp=up(Kdim,32), Np=up(Nt,16), NtA=up(Nt,32), Klw=up(Kdim,16), OCp=up(Co,32);
      // im2col_nat
      { size_t gs[2]={(size_t)Kdim,(size_t)Np};   // 生产 grid: 仅有效 K
        double ms=run_kernel("im2col_nat",2,gs,[&](cl_kernel kk,int&idx){
          setM(kk,idx,IMG.m); setM(kk,idx,Bb.m);
          int ar[]={B,Ci,H,W,k,k,s,p,OH,OW,Kdim,Nt,Kp,Np,Kp/32}; setI(kk,idx,ar,15);});
        report("im2col_nat","conv1 fwd",(long)Kdim*Np,ms); }
      // scatter_nat
      { size_t gs[2]={(size_t)(OH*OW),(size_t)(B*Co)};
        double ms=run_kernel("scatter_nat",2,gs,[&](cl_kernel kk,int&idx){
          setM(kk,idx,C.m); setM(kk,idx,OUT.m); int ar[]={B,Co,OH,OW}; setI(kk,idx,ar,4);});
        report("scatter_nat","conv1 fwd",(long)(OH*OW)*(B*Co),ms); }
      // gather_nat (dW)
      { size_t gs[2]={(size_t)NtA,(size_t)Co};
        double ms=run_kernel("gather_nat",2,gs,[&](cl_kernel kk,int&idx){
          setM(kk,idx,OUT.m); setM(kk,idx,A.m); int ar[]={B,Co,OH,OW,NtA}; setI(kk,idx,ar,5);});
        report("gather_nat","conv1 dW",(long)NtA*Co,ms); }
      // im2col_t_nat (dW)
      { size_t gs[2]={(size_t)Nt,(size_t)Kdim};
        double ms=run_kernel("im2col_t_nat",2,gs,[&](cl_kernel kk,int&idx){
          setM(kk,idx,IMG.m); setM(kk,idx,Bb.m); setM(kk,idx,AM.m);
          int ar[]={B,Ci,H,W,s,p,OH,OW,Nt,NtA,Klw}; setI(kk,idx,ar,11);});
        report("im2col_t_nat","conv1 dW",(long)NtA*Klw,ms); }
      // gatherB_nat (dX)
      { size_t gs[2]={(size_t)OCp,(size_t)Np};
        double ms=run_kernel("gatherB_nat",2,gs,[&](cl_kernel kk,int&idx){
          setM(kk,idx,OUT.m); setM(kk,idx,Bb.m); int ar[]={B,Co,OH,OW,OCp,Np}; setI(kk,idx,ar,6);});
        report("gatherB_nat","conv1 dX",(long)OCp*Np,ms); }
      // col2im_nat (dX)
      { size_t gs[3]={(size_t)W,(size_t)H,(size_t)(B*Ci)};
        double ms=run_kernel("col2im_nat",3,gs,[&](cl_kernel kk,int&idx){
          setM(kk,idx,C.m); setM(kk,idx,OUT.m);
          int ar[]={B,Ci,H,W,k,k,s,p,OH,OW,Kdim}; setI(kk,idx,ar,11);});
        report("col2im_nat","conv1 dX",(long)W*H*B*Ci,ms); }
    }
    printf("------------------------------------------------------------------------\n");
    // ===== Conv2: Ci=8,H=W=14,k=3,s=1,p=1, B=128 =====
    { int B=128,Ci=8,H=14,W=14,k=3,s=1,p=1,OH=14,OW=14,Co=16;
      int Kdim=Ci*k*k, Nt=B*OH*OW, Kp=up(Kdim,32), Np=up(Nt,16), NtA=up(Nt,32), Klw=up(Kdim,16), OCp=up(Co,32);
      { size_t gs[2]={(size_t)Kdim,(size_t)Np};   // 生产 grid: 仅有效 K
        double ms=run_kernel("im2col_nat",2,gs,[&](cl_kernel kk,int&idx){
          setM(kk,idx,IMG.m); setM(kk,idx,Bb.m);
          int ar[]={B,Ci,H,W,k,k,s,p,OH,OW,Kdim,Nt,Kp,Np,Kp/32}; setI(kk,idx,ar,15);});
        report("im2col_nat","conv2 fwd",(long)Kdim*Np,ms); }
      { size_t gs[2]={(size_t)(OH*OW),(size_t)(B*Co)};
        double ms=run_kernel("scatter_nat",2,gs,[&](cl_kernel kk,int&idx){
          setM(kk,idx,C.m); setM(kk,idx,OUT.m); int ar[]={B,Co,OH,OW}; setI(kk,idx,ar,4);});
        report("scatter_nat","conv2 fwd",(long)(OH*OW)*(B*Co),ms); }
      { size_t gs[2]={(size_t)Nt,(size_t)Kdim};
        double ms=run_kernel("im2col_t_nat",2,gs,[&](cl_kernel kk,int&idx){
          setM(kk,idx,IMG.m); setM(kk,idx,Bb.m); setM(kk,idx,AM.m);
          int ar[]={B,Ci,H,W,s,p,OH,OW,Nt,NtA,Klw}; setI(kk,idx,ar,11);});
        report("im2col_t_nat","conv2 dW",(long)NtA*Klw,ms); }
      { size_t gs[2]={(size_t)OCp,(size_t)Np};
        double ms=run_kernel("gatherB_nat",2,gs,[&](cl_kernel kk,int&idx){
          setM(kk,idx,OUT.m); setM(kk,idx,Bb.m); int ar[]={B,Co,OH,OW,OCp,Np}; setI(kk,idx,ar,6);});
        report("gatherB_nat","conv2 dX",(long)OCp*Np,ms); }
      { size_t gs[3]={(size_t)W,(size_t)H,(size_t)(B*Ci)};
        double ms=run_kernel("col2im_nat",3,gs,[&](cl_kernel kk,int&idx){
          setM(kk,idx,C.m); setM(kk,idx,OUT.m);
          int ar[]={B,Ci,H,W,k,k,s,p,OH,OW,Kdim}; setI(kk,idx,ar,11);});
        report("col2im_nat","conv2 dX",(long)W*H*B*Ci,ms); }
    }
    printf("------------------------------------------------------------------------\n");
    // ===== FC1: inf=784, outf=128, B=128 =====
    { int B=128,inf=784,outf=128,Kp=up(inf,32),Np=up(outf,16);
      { size_t gs[2]={(size_t)Kp,(size_t)B};
        double ms=run_kernel("packA_nat",2,gs,[&](cl_kernel kk,int&idx){
          setM(kk,idx,IMG.m); setM(kk,idx,A.m); int ar[]={B,Kp,inf,inf}; setI(kk,idx,ar,4);});
        report("packA_nat","fc1 fwd in",(long)Kp*B,ms); }
      { size_t gs[2]={(size_t)up(outf,32),(size_t)B};
        double ms=run_kernel("packA_nat",2,gs,[&](cl_kernel kk,int&idx){
          setM(kk,idx,OUT.m); setM(kk,idx,A.m); int ar[]={B,up(outf,32),outf,outf}; setI(kk,idx,ar,4);});
        report("packA_nat","fc1 dX go",(long)up(outf,32)*B,ms); }
    }
    clFinish(PQ);
    printf("\nDone.\n");
    return 0;
}
