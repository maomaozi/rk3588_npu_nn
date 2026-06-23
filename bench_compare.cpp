// 优化前(全填充 launch) vs 优化后(仅有效线程 launch) 逐内核多尺寸对比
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
struct Buf{ DmaBuf db; cl_mem m=nullptr; void make(size_t b){db.alloc(b);m=db.gpu();} };
static void setI(cl_kernel k,int&i,const int*a,int n){for(int j=0;j<n;j++)clSetKernelArg(k,i++,sizeof(int),&a[j]);}
static void setM(cl_kernel k,int&i,cl_mem m){clSetKernelArg(k,i++,sizeof(cl_mem),&m);}
static double tk(const char* nm,int d,size_t*gs,std::function<void(cl_kernel,int&)> sa,int it=60){
  cl_kernel k=clCreateKernel(DEV->program(),nm,nullptr); if(!k)return -1;
  for(int w=0;w<3;w++){int i=0;sa(k,i);clEnqueueNDRangeKernel(PQ,k,d,nullptr,gs,nullptr,0,nullptr,nullptr);} clFinish(PQ);
  std::vector<double> t;
  for(int s=0;s<it;s++){cl_event e;int i=0;sa(k,i);clEnqueueNDRangeKernel(PQ,k,d,nullptr,gs,nullptr,0,nullptr,&e);clWaitForEvents(1,&e);
    cl_ulong a,b;clGetEventProfilingInfo(e,CL_PROFILING_COMMAND_START,8,&a,0);clGetEventProfilingInfo(e,CL_PROFILING_COMMAND_END,8,&b,0);t.push_back((b-a)/1e6);clReleaseEvent(e);}
  std::sort(t.begin(),t.end());clReleaseKernel(k);return t[t.size()/2];
}
int main(){
  DEV=&Device::instance(); if(!DEV->init()||!DEV->gpu_ok()){printf("no gpu\n");return 1;}
  cl_int err; cl_queue_properties p[]={CL_QUEUE_PROPERTIES,CL_QUEUE_PROFILING_ENABLE,0};
  PQ=clCreateCommandQueueWithProperties(DEV->context(),DEV->device(),p,&err);
  Buf A,Bb,C,IMG,OUT; size_t big=(size_t)128*100352*4;
  A.make(big);Bb.make(big);C.make(big);IMG.make(big);OUT.make(big);
  printf("%-14s %-12s %14s %10s %10s %8s\n","kernel","layer","old(ms)","new(ms)","speedup","saved");
  printf("--------------------------------------------------------------------------\n");
  struct Cfg{const char* tag;int B,Ci,H,W,k,s,p,OH,OW,Co;};
  Cfg cfgs[]={{"conv1",128,1,28,28,3,1,1,28,28,8},{"conv2",128,8,14,14,3,1,1,14,14,16}};
  double tot_old=0,tot_new=0;
  for(auto&c:cfgs){
    int Kdim=c.Ci*c.k*c.k,Nt=c.B*c.OH*c.OW,Kp=up(Kdim,32),Np=up(Nt,16),NtA=up(Nt,32),Klw=up(Kdim,16),OCp=up(c.Co,32);
    // im2col_nat: dim0 Kp -> Kdim
    auto im2=[&](cl_kernel kk,int&i){setM(kk,i,IMG.m);setM(kk,i,Bb.m);int ar[]={c.B,c.Ci,c.H,c.W,c.k,c.k,c.s,c.p,c.OH,c.OW,Kdim,Nt,Kp,Np,Kp/32};setI(kk,i,ar,15);};
    {size_t go[2]={(size_t)Kp,(size_t)Np},gn[2]={(size_t)Kdim,(size_t)Np};
     double o=tk("im2col_nat",2,go,im2),n=tk("im2col_nat",2,gn,im2);
     printf("%-14s %-12s %14.3f %10.3f %9.2fx %7.3f\n","im2col_nat",c.tag,o,n,o/n,o-n);tot_old+=o;tot_new+=n;}
    // im2col_t_nat: (NtA,Klw) -> (Nt,Kdim)
    auto im2t=[&](cl_kernel kk,int&i){setM(kk,i,IMG.m);setM(kk,i,Bb.m);int ar[]={c.B,c.Ci,c.H,c.W,c.k,c.k,c.s,c.p,c.OH,c.OW,Kdim,Nt,NtA,Klw};setI(kk,i,ar,14);};
    {size_t go[2]={(size_t)NtA,(size_t)Klw},gn[2]={(size_t)Nt,(size_t)Kdim};
     double o=tk("im2col_t_nat",2,go,im2t),n=tk("im2col_t_nat",2,gn,im2t);
     printf("%-14s %-12s %14.3f %10.3f %9.2fx %7.3f\n","im2col_t_nat",c.tag,o,n,o/n,o-n);tot_old+=o;tot_new+=n;}
    // gatherB_nat: dim0 OCp -> Co
    auto gb=[&](cl_kernel kk,int&i){setM(kk,i,OUT.m);setM(kk,i,Bb.m);int ar[]={c.B,c.Co,c.OH,c.OW,OCp,Np};setI(kk,i,ar,6);};
    {size_t go[2]={(size_t)OCp,(size_t)Np},gn[2]={(size_t)c.Co,(size_t)Np};
     double o=tk("gatherB_nat",2,go,gb),n=tk("gatherB_nat",2,gn,gb);
     printf("%-14s %-12s %14.3f %10.3f %9.2fx %7.3f\n","gatherB_nat",c.tag,o,n,o/n,o-n);tot_old+=o;tot_new+=n;}
  }
  printf("--------------------------------------------------------------------------\n");
  printf("%-27s %14.3f %10.3f %9.2fx %7.3f\n","TOTAL (per iteration)",tot_old,tot_new,tot_old/tot_new,tot_old-tot_new);
  clFinish(PQ); return 0;
}
