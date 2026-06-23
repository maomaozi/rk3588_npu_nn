// 新算子 GPU 内核多尺寸微基准 —— 用于性能调优 (activations/avgpool/mse/concat/ce)
#include "nn/device.hpp"
#include "nn/dma_buf.hpp"
#include <CL/cl.h>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <functional>

using namespace nn;
static Device* DEV;
static cl_command_queue PQ;

struct Buf { DmaBuf db; cl_mem m=nullptr; void make(size_t b){ db.alloc(b); m=db.gpu(); } };

// 可选 local size: lx==0 表示交给驱动 (NULL)
static double run_k(const char* name, int dims, size_t* gs, size_t* ls,
                    std::function<void(cl_kernel,int&)> setargs, int iters=100){
    cl_kernel k = clCreateKernel(DEV->program(), name, nullptr);
    if(!k){ printf("  [%s] not found\n",name); return -1; }
    for(int w=0;w<5;w++){ int idx=0; setargs(k,idx);
        clEnqueueNDRangeKernel(PQ,k,dims,nullptr,gs,ls,0,nullptr,nullptr); }
    clFinish(PQ);
    std::vector<double> ts;
    for(int it=0;it<iters;it++){
        cl_event e; int idx=0; setargs(k,idx);
        clEnqueueNDRangeKernel(PQ,k,dims,nullptr,gs,ls,0,nullptr,&e);
        clWaitForEvents(1,&e);
        cl_ulong t0,t1;
        clGetEventProfilingInfo(e,CL_PROFILING_COMMAND_START,sizeof(t0),&t0,nullptr);
        clGetEventProfilingInfo(e,CL_PROFILING_COMMAND_END,sizeof(t1),&t1,nullptr);
        ts.push_back((t1-t0)/1e6); clReleaseEvent(e);
    }
    std::sort(ts.begin(),ts.end());
    clReleaseKernel(k);
    return ts[ts.size()/2];
}
static void sM(cl_kernel k,int& i,cl_mem m){ clSetKernelArg(k,i++,sizeof(cl_mem),&m); }
static void sV(cl_kernel k,int& i,int v){ clSetKernelArg(k,i++,sizeof(int),&v); }

int main(){
    DEV=&Device::instance();
    if(!DEV->init() || !DEV->gpu_ok()){ printf("no gpu\n"); return 1; }
    cl_int err; cl_queue_properties p[]={CL_QUEUE_PROPERTIES,CL_QUEUE_PROFILING_ENABLE,0};
    PQ=clCreateCommandQueueWithProperties(DEV->context(),DEV->device(),p,&err);

    Buf IN,OUT,T,PART; size_t big=(size_t)8*1024*1024*4;
    IN.make(big); OUT.make(big); T.make(big); PART.make(4096*4);

    // ── 逐元素激活: sigmoid_fwd, 扫尺寸 × 多 local size ──
    printf("=== sigmoid_fwd (elementwise) ===\n");
    printf("%-12s %10s %10s %10s %10s %10s\n","N","auto","ls=64","ls=128","ls=256","GB/s@best");
    for(int N : {8192, 65536, 262144, 1048576, 4194304}){
        auto setb=[&](cl_kernel k,int& i){ sM(k,i,IN.m); sM(k,i,OUT.m); sV(k,i,N); };
        size_t gs=N;
        double a=run_k("sigmoid_fwd",1,&gs,nullptr,setb);
        double b[3]; size_t lss[3]={64,128,256};
        for(int j=0;j<3;j++){ size_t ls=lss[j]; size_t g=((N+ls-1)/ls)*ls; b[j]=run_k("sigmoid_fwd",1,&g,&ls,setb); }
        double best=std::min({a,b[0],b[1],b[2]});
        double gbs = (2.0*N*2)/ (best*1e-3) /1e9; // 读+写 half
        printf("%-12d %10.4f %10.4f %10.4f %10.4f %10.1f\n",N,a,b[0],b[1],b[2],gbs);
    }

    // ── avgpool: 典型特征图 ──
    printf("\n=== avgpool (k2s2) ===\n");
    printf("%-22s %10s\n","C,H,W","ms");
    struct P{int C,H,W;}; for(P q : std::vector<P>{{8,28,28},{32,28,28},{64,14,14},{128,7,7},{256,56,56}}){
        int OH=q.H/2,OW=q.W/2;
        auto setb=[&](cl_kernel k,int& i){ sM(k,i,IN.m); sM(k,i,OUT.m);
            int ar[]={q.C,q.H,q.W,OH,OW,2,2,2,2,0,0}; for(int z=0;z<11;z++) sV(k,i,ar[z]); };
        size_t gs[3]={(size_t)OW,(size_t)OH,(size_t)q.C};
        double ms=run_k("avgpool",3,gs,nullptr,setb);
        printf("%-22s %10.4f\n",(std::to_string(q.C)+","+std::to_string(q.H)+","+std::to_string(q.W)).c_str(),ms);
    }

    // ── mse_fwd: 扫 N × groups ──
    printf("\n=== mse_fwd (reduction, WG=256) ===\n");
    printf("%-12s %10s %10s %10s %10s\n","N","g=64","g=128","g=256","g=512");
    for(int N : {65536, 262144, 1048576, 4194304}){
        auto setb=[&](cl_kernel k,int& i){ sM(k,i,IN.m); sM(k,i,T.m); sM(k,i,OUT.m); sM(k,i,PART.m); sV(k,i,N); };
        double r[4]; int gs_[4]={64,128,256,512};
        for(int j=0;j<4;j++){ size_t ls=256; size_t g=(size_t)gs_[j]*256; r[j]=run_k("mse_fwd",1,&g,&ls,setb); }
        printf("%-12d %10.4f %10.4f %10.4f %10.4f\n",N,r[0],r[1],r[2],r[3]);
    }

    // ── ce_prob_fwd: (B,C) ──
    printf("\n=== ce_prob_fwd (workgroup per row, WG=128) ===\n");
    printf("%-14s %10s\n","B,C","ms");
    struct BC{int B,C;}; for(BC q : std::vector<BC>{{128,10},{256,100},{512,1000},{1024,1000}}){
        auto setb=[&](cl_kernel k,int& i){ sM(k,i,IN.m); sM(k,i,PART.m); sM(k,i,(cl_mem)T.m); sM(k,i,(cl_mem)OUT.m); sM(k,i,(cl_mem)IN.m);
            sV(k,i,q.B); sV(k,i,q.C); };
        size_t ls=128; size_t g=(size_t)q.B*128;
        double ms=run_k("ce_prob_fwd",1,&g,&ls,setb);
        printf("%-14s %10.4f\n",(std::to_string(q.B)+","+std::to_string(q.C)).c_str(),ms);
    }
    return 0;
}
