// im2col_t_nat 优化对比 —— v1(原版) / v2(闭式segStart) / v3(闭式+解码表+移位)
// 通用尺寸 + 正确性校验 + 计时
#include "nn/device.hpp"
#include "nn/dma_buf.hpp"
#include <CL/cl.h>
#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cmath>
using namespace nn;
static int up(int x,int a){return (x+a-1)&~(a-1);}

static const char* SRC = R"CLC(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__kernel void v1(__global const half* img, __global half* dB,
    int B,int Ci,int Hi,int Wi,int kh,int kw,int s,int p,
    int OH,int OW,int Kdim,int Nt,int Kl,int Nl){
    int k=get_global_id(0), n=get_global_id(1);
    if(k>=Kl||n>=Nl) return;
    half v=0;
    if(k<Nt&&n<Kdim){
        int ow=k%OW,t=k/OW,oh=t%OH,b=t/OH;
        int c=n/(kh*kw),r=(n/kw)%kh,kc=n%kw;
        int hi=oh*s-p+r,wi=ow*s-p+kc;
        if(hi>=0&&hi<Hi&&wi>=0&&wi<Wi) v=img[((b*Ci+c)*Hi+hi)*Wi+wi];
    }
    int SEG=8192,seg=k/SEG,kl=k-seg*SEG;
    int segKlen=min(SEG,Kl-seg*SEG),segKt=segKlen/32;
    long segStart=0;
    for(int g=0;g<seg;g++) segStart+=(long)Nl*min(SEG,Kl-g*SEG);
    int ki=kl/32,k32=kl%32,ni=n/16,n16=n%16;
    dB[segStart+((long)(ni*segKt+ki)*16+n16)*32+k32]=v;
}

// v2: 闭式 segStart (去掉 per-thread 循环)，其余同 v1
__kernel void v2(__global const half* img, __global half* dB,
    int B,int Ci,int Hi,int Wi,int kh,int kw,int s,int p,
    int OH,int OW,int Kdim,int Nt,int Kl,int Nl){
    int k=get_global_id(0), n=get_global_id(1);
    if(k>=Kl||n>=Nl) return;
    half v=0;
    if(k<Nt&&n<Kdim){
        int ow=k%OW,t=k/OW,oh=t%OH,b=t/OH;
        int c=n/(kh*kw),r=(n/kw)%kh,kc=n%kw;
        int hi=oh*s-p+r,wi=ow*s-p+kc;
        if(hi>=0&&hi<Hi&&wi>=0&&wi<Wi) v=img[((b*Ci+c)*Hi+hi)*Wi+wi];
    }
    int SEG=8192,seg=k/SEG,kl=k-seg*SEG;
    int segKlen=min(SEG,Kl-seg*SEG),segKt=segKlen/32;
    long segStart=(long)seg*Nl*SEG;
    int ki=kl/32,k32=kl%32,ni=n/16,n16=n%16;
    dB[segStart+((long)(ni*segKt+ki)*16+n16)*32+k32]=v;
}

// v3: 闭式 + 解码表 ndec[n]={c,r,kc} + 2^k 移位。launch=(Nt, Kdim) 故 k<Nt,n<Kdim 恒成立
__kernel void v3(__global const half* img, __global half* dB,
    __global const int* ndec,
    int B,int Ci,int Hi,int Wi,int s,int p,
    int OH,int OW,int Nt,int Kl,int Nl){
    int k=get_global_id(0), n=get_global_id(1);
    if(k>=Nt||n>=Nl) return;
    int ow=k%OW,t=k/OW,oh=t%OH,b=t/OH;
    int c=ndec[n*3],r=ndec[n*3+1],kc=ndec[n*3+2];
    int hi=oh*s-p+r,wi=ow*s-p+kc;
    half v=0;
    if(hi>=0&&hi<Hi&&wi>=0&&wi<Wi) v=img[((b*Ci+c)*Hi+hi)*Wi+wi];
    int seg=k>>13, kl=k&8191;
    int segKt=min(8192,Kl-(seg<<13))>>5;
    long segStart=(long)seg*Nl*8192;
    int ki=kl>>5,k32=kl&31,ni=n>>4,n16=n&15;
    dB[segStart+((long)(ni*segKt+ki)*16+n16)*32+k32]=v;
}
// v4: 仅常量移位 (SEG/32/16 用位运算)，不用解码表，保留 c/r/kc 除法。args 同 v1/v2
__kernel void v4(__global const half* img, __global half* dB,
    int B,int Ci,int Hi,int Wi,int kh,int kw,int s,int p,
    int OH,int OW,int Kdim,int Nt,int Kl,int Nl){
    int k=get_global_id(0), n=get_global_id(1);
    if(k>=Nt||n>=Nl) return;
    int ow=k%OW,t=k/OW,oh=t%OH,b=t/OH;
    int c=n/(kh*kw),r=(n/kw)%kh,kc=n%kw;
    int hi=oh*s-p+r,wi=ow*s-p+kc;
    half v=0;
    if(hi>=0&&hi<Hi&&wi>=0&&wi<Wi) v=img[((b*Ci+c)*Hi+hi)*Wi+wi];
    int seg=k>>13, kl=k&8191;
    int segKt=min(8192,Kl-(seg<<13))>>5;
    long segStart=(long)seg*Nl*8192;
    int ki=kl>>5,k32=kl&31,ni=n>>4,n16=n&15;
    dB[segStart+((long)(ni*segKt+ki)*16+n16)*32+k32]=v;
}
)CLC";

static Device* DEV; static cl_command_queue PQ; static cl_program PR;
static void sI(cl_kernel k,int&i,const int*a,int n){for(int j=0;j<n;j++)clSetKernelArg(k,i++,sizeof(int),&a[j]);}
static void sM(cl_kernel k,int&i,cl_mem m){clSetKernelArg(k,i++,sizeof(cl_mem),&m);}

static double timeit(cl_kernel k,size_t*gs,int it=60){
  for(int w=0;w<3;w++) clEnqueueNDRangeKernel(PQ,k,2,nullptr,gs,nullptr,0,nullptr,nullptr);
  clFinish(PQ);
  std::vector<double> t;
  for(int s=0;s<it;s++){cl_event e;clEnqueueNDRangeKernel(PQ,k,2,nullptr,gs,nullptr,0,nullptr,&e);clWaitForEvents(1,&e);
    cl_ulong a,b;clGetEventProfilingInfo(e,CL_PROFILING_COMMAND_START,8,&a,0);clGetEventProfilingInfo(e,CL_PROFILING_COMMAND_END,8,&b,0);
    t.push_back((b-a)/1e6);clReleaseEvent(e);}
  std::sort(t.begin(),t.end());return t[t.size()/2];
}

struct Cfg{const char*tag;int B,Ci,H,W,k,s,p;};
int main(){
  DEV=&Device::instance(); if(!DEV->init()||!DEV->gpu_ok()){printf("no gpu\n");return 1;}
  cl_int err; cl_queue_properties pp[]={CL_QUEUE_PROPERTIES,CL_QUEUE_PROFILING_ENABLE,0};
  PQ=clCreateCommandQueueWithProperties(DEV->context(),DEV->device(),pp,&err);
  PR=clCreateProgramWithSource(DEV->context(),1,&SRC,nullptr,&err);
  if(clBuildProgram(PR,1,(cl_device_id[]){DEV->device()},"",nullptr,nullptr)!=CL_SUCCESS){
    size_t L;clGetProgramBuildInfo(PR,DEV->device(),CL_PROGRAM_BUILD_LOG,0,0,&L);
    std::vector<char> log(L+1);clGetProgramBuildInfo(PR,DEV->device(),CL_PROGRAM_BUILD_LOG,L,log.data(),0);
    printf("build err:\n%s\n",log.data());return 1;}
  cl_kernel K1=clCreateKernel(PR,"v1",&err),K2=clCreateKernel(PR,"v2",&err),K3=clCreateKernel(PR,"v3",&err),K4=clCreateKernel(PR,"v4",&err);

  Cfg cfgs[]={
    {"conv1(MNIST)",128,1,28,28,3,1,1},
    {"conv2(MNIST)",128,8,14,14,3,1,1},
    {"64ch16x16k3",16,64,16,16,3,1,1},
    {"32ch32x32k5s2",8,32,32,32,5,2,2},
    {"3ch224k7s2",2,3,224,224,7,2,3},
  };
  DmaBuf IMG,DB1,DB3,NDEC;
  size_t big=(size_t)256*100352*4; IMG.alloc(big); DB1.alloc(big); DB3.alloc(big); NDEC.alloc(1<<20);
  cl_mem img=IMG.gpu(),db1=DB1.gpu(),db3=DB3.gpu(),ndec=NDEC.gpu();
  // 填充 img 随机数据 (CPU)
  { float16* p=IMG.f16(); for(size_t i=0;i<big/2;i++) p[i]=(float16)((float)((i*1103515245u+12345u)%997)/997.0f); }

  printf("%-16s %8s %8s %8s %8s %7s %7s %7s  %s\n","config","v1","v2","v3tbl","v4shift","v3/v1","v4/v1","correct","(OH,Nt,Kdim)");
  printf("-------------------------------------------------------------------------------------------\n");
  for(auto&c:cfgs){
    int OH=(c.H+2*c.p-c.k)/c.s+1, OW=(c.W+2*c.p-c.k)/c.s+1;
    int Kdim=c.Ci*c.k*c.k, Nt=c.B*OH*OW, Kl=up(Nt,32), Nl=up(Kdim,16), Klw=Nl;
    // 解码表
    { int* nd=NDEC.i32(); for(int n=0;n<Kdim;n++){nd[n*3]=n/(c.k*c.k);nd[n*3+1]=(n/c.k)%c.k;nd[n*3+2]=n%c.k;} }
    // v1
    auto a1=[&](cl_kernel k){int i=0;sM(k,i,img);sM(k,i,db1);int ar[]={c.B,c.Ci,c.H,c.W,c.k,c.k,c.s,c.p,OH,OW,Kdim,Nt,Kl,Nl};sI(k,i,ar,14);};
    a1(K1); size_t g1[2]={(size_t)Kl,(size_t)Klw};
    double t1=timeit(K1,g1);
    // v2 (same args, into db1 again - just timing)
    a1(K2); double t2=timeit(K2,g1);
    // v3 into db3
    { int i=0;sM(K3,i,img);sM(K3,i,db3);sM(K3,i,ndec);int ar[]={c.B,c.Ci,c.H,c.W,c.s,c.p,OH,OW,Nt,Kl,Nl};sI(K3,i,ar,11);}
    size_t g3[2]={(size_t)Nt,(size_t)Kdim};
    double t3=timeit(K3,g3);
    // v4 (no table), launch (Nt,Kdim)
    a1(K4); double t4=timeit(K4,g3);
    // 正确性: 清零两缓冲(模拟 NpuGemmZc::init 预置零) → 各跑一次 → 全缓冲对比
    size_t cmp_elems=(size_t)Kl*Nl; // 段总量 = Kl*Nl
    memset(DB1.f16(),0,cmp_elems*2); memset(DB3.f16(),0,cmp_elems*2);
    a1(K1); clEnqueueNDRangeKernel(PQ,K1,2,nullptr,g1,nullptr,0,nullptr,nullptr);
    { int i=0;sM(K3,i,img);sM(K3,i,db3);sM(K3,i,ndec);int ar[]={c.B,c.Ci,c.H,c.W,c.s,c.p,OH,OW,Nt,Kl,Nl};sI(K3,i,ar,11); }
    clEnqueueNDRangeKernel(PQ,K3,2,nullptr,g3,nullptr,0,nullptr,nullptr);
    clFinish(PQ);
    float16* p1=DB1.f16(); float16* p3=DB3.f16();
    long diff=0; for(size_t i=0;i<cmp_elems;i++){ if((float)p1[i]!=(float)p3[i]) diff++; }
    printf("%-16s %8.3f %8.3f %8.3f %8.3f %6.2fx %6.2fx %7s  (%d,%d,%d)\n",
      c.tag,t1,t2,t3,t4,t1/t3,t1/t4,diff==0?"OK":"FAIL",OH,Nt,Kdim);
    if(diff) printf("    !! %ld / %zu elems differ\n",diff,cmp_elems);
  }
  clFinish(PQ);
  return 0;
}
