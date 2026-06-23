/**
 * RK3588 CNN Training - NPU + CLBlast + CPU/OpenMP
 * Build: g++ -std=c++20 -O3 -march=armv8.2-a+fp16 -o cnn_train cnn_train.cpp -lrknnrt -lOpenCL -lclblast -fopenmp -lz
 */
#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <chrono>
#include <cstring>
#include <random>
#include <string>
#include <algorithm>
#include <numeric>
#include <fstream>
#include <sys/ioctl.h>
#include <unistd.h>
#include <omp.h>
#include <zlib.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <linux/dma-heap.h>
#include <CL/cl.h>
#include <CL/cl_ext.h>
#include <clblast.h>
extern "C" {
#include "rknn_matmul_api.h"
}
#if defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC)
using float16 = _Float16;
#endif
// GPU/DMA-BUF 零拷贝基础设施 (定义见 cl_init 之后)
static cl_platform_id cl_plat;static cl_device_id cl_dev;static cl_context cl_ctx;static cl_command_queue cl_q;static bool cl_ok=false;
cl_mem gpu_import_dmabuf(int fd,size_t sz);
void gpu_acq(cl_mem m); void gpu_rel(cl_mem m);

constexpr int H=28,W=28,C=1,NC=10,DEF_B=128,DEF_EP=30;
constexpr float DEF_LR=0.01f,MOM=0.9f,WD=1e-4f;
constexpr int ES_PAT=5;
static int up(int x,int a){return (x+a-1)&~(a-1);}
static int tw(){struct winsize w;if(ioctl(1,TIOCGWINSZ,&w)==0&&w.ws_col>0)return w.ws_col;return 80;}

struct DmaBuf{int fd=-1;void*v=nullptr;size_t sz=0;cl_mem g=nullptr;
    bool alloc(size_t s,const char*heap="/dev/dma_heap/system-uncached"){
        sz=s;int h=open(heap,O_RDWR|O_CLOEXEC);if(h<0)return false;
        dma_heap_allocation_data d{};d.len=s;d.fd_flags=O_RDWR|O_CLOEXEC;
        if(ioctl(h,DMA_HEAP_IOCTL_ALLOC,&d)<0){close(h);return false;}
        fd=d.fd;v=mmap(nullptr,s,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);close(h);
        if(v==MAP_FAILED){close(fd);fd=-1;return false;}return true;}
    cl_mem gpu(){if(!g)g=gpu_import_dmabuf(fd,sz);return g;}  // 懒导入到 GPU (同一物理内存)
    ~DmaBuf(){if(g)clReleaseMemObject(g);if(v&&v!=MAP_FAILED)munmap(v,sz);if(fd>=0)close(fd);}
    DmaBuf()=default;DmaBuf(const DmaBuf&)=delete;DmaBuf&operator=(const DmaBuf&)=delete;
    DmaBuf(DmaBuf&&o)noexcept:fd(o.fd),v(o.v),sz(o.sz),g(o.g){o.fd=-1;o.v=nullptr;o.g=nullptr;}
    DmaBuf&operator=(DmaBuf&&o)noexcept{if(this!=&o){this->~DmaBuf();fd=o.fd;v=o.v;sz=o.sz;g=o.g;o.fd=-1;o.v=nullptr;o.g=nullptr;}return*this;}
    float16*f16(){return(float16*)v;}float*f32(){return(float*)v;}int*i32(){return(int*)v;}
};

struct Timer{std::chrono::high_resolution_clock::time_point t0=std::chrono::high_resolution_clock::now();double ms(){return std::chrono::duration<double,std::milli>(std::chrono::high_resolution_clock::now()-t0).count();}void reset(){t0=std::chrono::high_resolution_clock::now();}};

class NpuGemmZc{
    rknn_matmul_ctx c_=0;rknn_matmul_info i_{};rknn_matmul_io_attr a_{};
    rknn_tensor_mem*mA_=nullptr,*mB_=nullptr,*mC_=nullptr;
public:bool ok=false,nat=false;int Ml=0,Kl=0,Nl=0;
    DmaBuf dA,dB,dC;
    const rknn_matmul_io_attr& attr()const{return a_;}   // 暴露 native dims 供 GPU 打包 kernel 用
    bool init(int M,int K,int N,bool native=false){destroy();nat=native;Ml=M;Kl=up(K,32);Nl=up(N,16);
        memset(&i_,0,sizeof(i_));i_.M=Ml;i_.K=Kl;i_.N=Nl;
        i_.type=RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT32;
        auto L=native?RKNN_MM_LAYOUT_NATIVE:RKNN_MM_LAYOUT_NORM;
        i_.B_layout=L;i_.AC_layout=L;
        if(rknn_matmul_create(&c_,&i_,&a_)!=0){ok=false;return false;}
        if(!dA.alloc(a_.A.size)||!dB.alloc(a_.B.size)||!dC.alloc(a_.C.size)){destroy();ok=false;return false;}
        mA_=rknn_create_mem_from_fd(c_,dA.fd,dA.v,a_.A.size,0);
        mB_=rknn_create_mem_from_fd(c_,dB.fd,dB.v,a_.B.size,0);
        mC_=rknn_create_mem_from_fd(c_,dC.fd,dC.v,a_.C.size,0);
        if(!mA_||!mB_||!mC_){destroy();ok=false;return false;}
        // native: 数据已是原生布局, set_io_mem 只需 init 调一次(不再每 run 重打包);
        // NORM: 仅 C 在此绑定, A/B 须在写数据后每 run set_io_mem (见 run())
        if(nat){rknn_matmul_set_io_mem(c_,mA_,&a_.A);rknn_matmul_set_io_mem(c_,mB_,&a_.B);rknn_matmul_set_io_mem(c_,mC_,&a_.C);}
        else rknn_matmul_set_io_mem(c_,mC_,&a_.C);
        ok=true;return true;}
    void wA(const float16*s,int M,int K_,int ld){auto*d=dA.f16();memset(d,0,a_.A.size);for(int i=0;i<M;i++)for(int k=0;k<K_;k++)d[i*Kl+k]=s[i*ld+k];}
    void wB(const float16*s,int K_,int N,int ld){auto*d=dB.f16();memset(d,0,a_.B.size);for(int k=0;k<K_;k++)for(int n=0;n<N;n++)d[k*Nl+n]=s[k*ld+n];}
    float*Cp(){return dC.f32();}
    // 关键: set_io_mem(A/B) 会把矩阵打包成 NPU 原生布局, 必须在 wA/wB 写完数据之后调用,
    // 否则 NPU 固定在空缓冲快照上计算, 输出恒为 0 (零拷贝下数据每次变化, 故每次 run 都要重绑)
    int run(){
        static bool prof=getenv("PROF");
        using clk=std::chrono::high_resolution_clock; auto MS=[](clk::time_point a,clk::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();};
        auto t0=clk::now(); clFinish(cl_q); auto t1=clk::now();
        rknn_mem_sync(c_,mA_,RKNN_MEMORY_SYNC_TO_DEVICE);rknn_mem_sync(c_,mB_,RKNN_MEMORY_SYNC_TO_DEVICE); auto t2=clk::now();
        if(!nat){rknn_matmul_set_io_mem(c_,mA_,&a_.A);rknn_matmul_set_io_mem(c_,mB_,&a_.B);}  // native 无需每 run 重打包
        auto t3=clk::now();
        int r=rknn_matmul_run(c_); auto t4=clk::now();
        rknn_mem_sync(c_,mC_,RKNN_MEMORY_SYNC_FROM_DEVICE); auto t5=clk::now();
        if(prof){static double Tcf=0,Tsy=0,Tsi=0,Tr=0;static long Nc=0;Tcf+=MS(t0,t1);Tsy+=MS(t1,t2)+MS(t4,t5);Tsi+=MS(t2,t3);Tr+=MS(t3,t4);
            if(++Nc%220==0)std::cerr<<"[PROF/"<<Nc<<"] clFinish(GPU)="<<(long)Tcf<<"ms memsync="<<(long)Tsy<<"ms set_io_mem="<<(long)Tsi<<"ms run(NPU)="<<(long)Tr<<"ms\n";}
        return r;}
    void destroy(){if(mC_){rknn_destroy_mem(c_,mC_);mC_=nullptr;}if(mB_){rknn_destroy_mem(c_,mB_);mB_=nullptr;}if(mA_){rknn_destroy_mem(c_,mA_);mA_=nullptr;}if(c_){rknn_matmul_destroy(c_);c_=0;}ok=false;}
    ~NpuGemmZc(){destroy();}NpuGemmZc()=default;NpuGemmZc(const NpuGemmZc&)=delete;NpuGemmZc&operator=(const NpuGemmZc&)=delete;
    NpuGemmZc(NpuGemmZc&&o)noexcept:c_(o.c_),i_(o.i_),a_(o.a_),mA_(o.mA_),mB_(o.mB_),mC_(o.mC_),dA(std::move(o.dA)),dB(std::move(o.dB)),dC(std::move(o.dC)),Ml(o.Ml),Kl(o.Kl),Nl(o.Nl),ok(o.ok){o.c_=0;o.mA_=o.mB_=o.mC_=nullptr;o.ok=false;}
    NpuGemmZc&operator=(NpuGemmZc&&o)noexcept{if(this!=&o){destroy();c_=o.c_;i_=o.i_;a_=o.a_;mA_=o.mA_;mB_=o.mB_;mC_=o.mC_;dA=std::move(o.dA);dB=std::move(o.dB);dC=std::move(o.dC);Ml=o.Ml;Kl=o.Kl;Nl=o.Nl;ok=o.ok;o.c_=0;o.mA_=o.mB_=o.mC_=nullptr;o.ok=false;}return*this;}
};

static bool cl_init(){if(cl_ok)return true;cl_int e;if(clGetPlatformIDs(1,&cl_plat,nullptr)!=CL_SUCCESS)return false;if(clGetDeviceIDs(cl_plat,CL_DEVICE_TYPE_GPU,1,&cl_dev,nullptr)!=CL_SUCCESS){if(clGetDeviceIDs(cl_plat,CL_DEVICE_TYPE_CPU,1,&cl_dev,nullptr)!=CL_SUCCESS)return false;}cl_ctx=clCreateContext(nullptr,1,&cl_dev,nullptr,nullptr,&e);cl_q=clCreateCommandQueueWithProperties(cl_ctx,cl_dev,nullptr,&e);cl_ok=true;return true;}

static bool cl_gemm(const float16*A,int ldA,const float16*B,int ldB,float*C,int ldC,int M,int K,int N){
    if(!cl_ok&&!cl_init())return false;
    std::vector<float> fA(M*K),fB(K*N),fC(M*N);
    #pragma omp parallel for
    for(int i=0;i<M;i++)for(int k=0;k<K;k++)fA[i*K+k]=(float)A[i*ldA+k];
    #pragma omp parallel for
    for(int k=0;k<K;k++)for(int n=0;n<N;n++)fB[k*N+n]=(float)B[k*ldB+n];
    cl_int e;cl_mem bA=clCreateBuffer(cl_ctx,CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR,M*K*4,fA.data(),&e);
    cl_mem bB=clCreateBuffer(cl_ctx,CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR,K*N*4,fB.data(),&e);
    cl_mem bC=clCreateBuffer(cl_ctx,CL_MEM_READ_WRITE,M*N*4,nullptr,&e);
    if(!bA||!bB||!bC)return false;
    auto st=clblast::Gemm<float>(clblast::Layout::kRowMajor,clblast::Transpose::kNo,clblast::Transpose::kNo,M,N,K,1.0f,bA,0,K,bB,0,N,0.0f,bC,0,N,&cl_q);
    if(st!=clblast::StatusCode::kSuccess){clReleaseMemObject(bA);clReleaseMemObject(bB);clReleaseMemObject(bC);return false;}
    clFinish(cl_q);clEnqueueReadBuffer(cl_q,bC,CL_TRUE,0,M*N*4,fC.data(),0,nullptr,nullptr);
    #pragma omp parallel for
    for(int i=0;i<M;i++)for(int n=0;n<N;n++)C[i*ldC+n]=fC[i*N+n];
    clReleaseMemObject(bA);clReleaseMemObject(bB);clReleaseMemObject(bC);return true;
}

// ===== GPU 计算引擎 (OpenCL kernels, 全部在共享 DMA-BUF 上运算) =====
typedef cl_mem(*pfnImp)(cl_context,cl_mem_flags,const cl_import_properties_arm*,void*,size_t,cl_int*);
typedef cl_int(*pfnAR)(cl_command_queue,cl_uint,const cl_mem*,cl_uint,const cl_event*,cl_event*);
static pfnImp g_imp=nullptr;static pfnAR g_acq=nullptr,g_rel=nullptr;
static cl_program g_prog=nullptr;
static cl_kernel K_pool,K_relub,K_poolb,K_sgdw,K_sgdb,K_wtbuild,K_pack,K_reducedb;
static cl_kernel K_packAnat,K_im2colnat,K_scatternat;
static cl_kernel K_gathernat,K_im2coltnat,K_dwpacknat;
static cl_kernel K_packBnat,K_gatherBnat,K_transAnat,K_biasactnat,K_unpacknat,K_col2imnat;
cl_mem gpu_import_dmabuf(int fd,size_t sz){cl_int e;cl_import_properties_arm pr[]={CL_IMPORT_TYPE_ARM,CL_IMPORT_TYPE_DMA_BUF_ARM,0};cl_mem m=g_imp(cl_ctx,CL_MEM_READ_WRITE,pr,&fd,sz,&e);return e==CL_SUCCESS?m:nullptr;}
void gpu_acq(cl_mem m){g_acq(cl_q,1,&m,0,0,0);}
void gpu_rel(cl_mem m){g_rel(cl_q,1,&m,0,0,0);}

static const char* GPU_SRC=R"CLC(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
// 2x2 maxpool: in[C][H][W]->out[C][OH][OW], 记录 argmax
__kernel void pool(__global const half*in,__global half*out,__global int*am,int C,int H,int W,int OH,int OW){
  int ow=get_global_id(0),oh=get_global_id(1),c=get_global_id(2); if(c>=C||oh>=OH||ow>=OW)return;
  float mx=-1e30f;int mi=0;
  for(int r=0;r<2;r++)for(int kc=0;kc<2;kc++){float v=(float)in[(c*H+oh*2+r)*W+ow*2+kc];if(v>mx){mx=v;mi=r*2+kc;}}
  out[(c*OH+oh)*OW+ow]=(half)mx; am[(c*OH+oh)*OW+ow]=mi;
}
// ---- 反向 kernels ----
__kernel void relu_bwd(__global const half*act,__global half*g,int N){int i=get_global_id(0); if(i<N&&act[i]<=(half)0)g[i]=(half)0;}
__kernel void pool_bwd(__global const half*go,__global const int*am,__global half*gi,int C,int H,int W,int OH,int OW){
  int w=get_global_id(0),h=get_global_id(1),c=get_global_id(2); if(c>=C||h>=H||w>=W)return;
  int oh=h/2,ow=w/2,pos=(h%2)*2+(w%2); half v=0;
  if(oh<OH&&ow<OW&&am[(c*OH+oh)*OW+ow]==pos)v=go[(c*OH+oh)*OW+ow];
  gi[(c*H+h)*W+w]=v;
}
// ---- SGD / 权重维护 kernels (权重常驻 DMA-BUF, 全部 GPU 更新) ----
// SGD: W 含 wd, momentum; W 物理布局 [rows][Wstride], 有效 [rows][cols]; dW/vW 紧凑 [rows][cols]
__kernel void sgd_w(__global half*W,__global float*dW,__global float*vW,int rows,int cols,int Wstride,float lr,float mom,float wd){
  int i=get_global_id(0); if(i>=rows*cols)return; int r=i/cols,c=i%cols,wi=r*Wstride+c;
  float g=dW[i]+wd*(float)W[wi]; float v=mom*vW[i]+g; vW[i]=v; W[wi]=(half)((float)W[wi]-lr*v); dW[i]=0;
}
__kernel void sgd_bias(__global half*b,__global float*db,__global float*vb,int n,float lr,float mom){
  int o=get_global_id(0); if(o>=n)return; float v=mom*vb[o]+db[o]; vb[o]=v; b[o]=(half)((float)b[o]-lr*v); db[o]=0;
}
// 由 W 重建转置 WT: W[r][c](stride Wstride) -> WT[c][r](stride WTstride)
__kernel void wt_build(__global const half*W,__global half*WT,int rows,int cols,int Wstride,int WTstride){
  int c=get_global_id(0),r=get_global_id(1); if(r>=rows||c>=cols)return; WT[c*WTstride+r]=W[r*Wstride+c];
}
// ---- 通用元素算子 (全在共享 DMA-BUF 上) ----
// 跨步拷贝(零填充): dst[totRows][ds], dst[r*ds+c]=(r<vr&&c<vc)?src[r*ss+c]:0 (FC 输入打包用)
__kernel void pack(__global const half*src,__global half*dst,int totRows,int ds,int vr,int vc,int ss){
  int c=get_global_id(0),r=get_global_id(1); if(r>=totRows||c>=ds)return; dst[r*ds+c]=(r<vr&&c<vc)?src[r*ss+c]:(half)0;
}
// db[o]+=sum_b go[b*outf+o]
__kernel void reduce_db(__global const half*go,__global float*db,int B,int outf){
  int o=get_global_id(0); if(o>=outf)return; float s=0; for(int b=0;b<B;b++)s+=(float)go[b*outf+o]; db[o]+=s;
}
// ===== NATIVE 布局 kernels (避免 NPU 每次 set_io_mem 重打包) =====
// 权重 W[M][Kl] -> native A (Kl/8, M, 8): dA[(kk*M+i)*8+k8]=W[i*Kl+k]
__kernel void packA_nat(__global const half*src,__global half*dA,int M,int Kl,int Kv,int ss){
  int k=get_global_id(0),i=get_global_id(1); if(i>=M||k>=Kl)return;
  half v=(k<Kv)?src[i*ss+k]:(half)0; int kk=k/8,k8=k%8; dA[(kk*M+i)*8+k8]=v;
}
// im2col 直接产出 native B (Nl/16, Kl/32, 16, 32)
__kernel void im2col_nat(__global const half*img,__global half*dB,
  int B,int Ci,int Hi,int Wi,int kh,int kw,int s,int p,int OH,int OW,int Kdim,int Nt,int Kl,int Nl,int K32){
  int k=get_global_id(0),n=get_global_id(1); if(k>=Kl||n>=Nl)return;
  half v=0;
  if(k<Kdim&&n<Nt){int ow=n%OW,t=n/OW,oh=t%OH,b=t/OH;int c=k/(kh*kw),r=(k/kw)%kh,kc=k%kw;
    int hi=oh*s-p+r,wi=ow*s-p+kc; if(hi>=0&&hi<Hi&&wi>=0&&wi<Wi)v=img[((b*Ci+c)*Hi+hi)*Wi+wi];}
  int ni=n/16,n16=n%16,ki=k/32,k32=k%32; dB[((ni*K32+ki)*16+n16)*32+k32]=v;
}
// native C (Nl/4, Co, 4) float -> scatter+relu 到 act[B*Co][OH][OW]
__kernel void scatter_nat(__global const float*C,__global half*act,int B,int Co,int OH,int OW){
  int sp=get_global_id(0),boc=get_global_id(1); if(boc>=B*Co||sp>=OH*OW)return;
  int oc=boc%Co,b=boc/Co,oh=sp/OW,ow=sp%OW; int n=(b*OH+oh)*OW+ow;
  int nj=n/4,n4=n%4; float v=C[(nj*Co+oc)*4+n4]; act[boc*OH*OW+sp]=(half)(v<0?0:v);
}
// dWg 反向用 native kernels (A=goM, B=colT 含 T 段拆分, C=dW)
// go[B*Co][OH][OW] -> native A (Kl/8, Co, 8), Kl=up(Nt,32); A[k][oc]=go(oc, n=k)
__kernel void gather_nat(__global const half*go,__global half*dA,int B,int Co,int OH,int OW,int Kl){
  int k=get_global_id(0),oc=get_global_id(1); if(oc>=Co||k>=Kl)return;
  int Nt=B*OH*OW; half v=0;
  if(k<Nt){int ow=k%OW,t=k/OW,oh=t%OH,b=t/OH; v=go[((b*Co+oc)*OH+oh)*OW+ow];}
  int kk=k/8,k8=k%8; dA[(kk*Co+oc)*8+k8]=v;
}
// colT 直接产出 native B (Nl/16, Kl/32, 16, 32) 含 T 段拆分; K维=Nt(=Kl), N维=Kdim(=Nl)
__kernel void im2col_t_nat(__global const half*img,__global half*dB,
  int B,int Ci,int Hi,int Wi,int kh,int kw,int s,int p,int OH,int OW,int Kdim,int Nt,int Kl,int Nl){
  int k=get_global_id(0),n=get_global_id(1); if(k>=Kl||n>=Nl)return;   // k: Nt位置, n: Kdim(=kk)
  half v=0;
  if(k<Nt&&n<Kdim){int ow=k%OW,t=k/OW,oh=t%OH,b=t/OH; int c=n/(kh*kw),r=(n/kw)%kh,kc=n%kw;
    int hi=oh*s-p+r,wi=ow*s-p+kc; if(hi>=0&&hi<Hi&&wi>=0&&wi<Wi)v=img[((b*Ci+c)*Hi+hi)*Wi+wi];}
  int SEG=8192,seg=k/SEG,kl=k-seg*SEG,segKlen=min(SEG,Kl-seg*SEG),segKt=segKlen/32;
  long segStart=0; for(int g=0;g<seg;g++)segStart+=(long)Nl*min(SEG,Kl-g*SEG);
  int ki=kl/32,k32=kl%32,ni=n/16,n16=n%16;
  dB[segStart+((long)(ni*segKt+ki)*16+n16)*32+k32]=v;
}
// native C (Nl/4, Co, 4), Nl=up(Kdim,16) -> dW[oc*Kdim+kk] += C  (FC 复用: Co=outf, Kdim=inf)
__kernel void dw_pack_nat(__global const float*C,__global float*dW,int Co,int Kdim){
  int kk=get_global_id(0),oc=get_global_id(1); if(oc>=Co||kk>=Kdim)return;
  int nj=kk/4,n4=kk%4; dW[oc*Kdim+kk]+=C[(nj*Co+oc)*4+n4];
}
// ===== 收尾: FC + conv dX 的 native kernels (K<=8192, 无 T 段拆分) =====
// 通用 NORM[K][ss] -> native B (Nl/16, Kl/32, 16, 32)
__kernel void packB_nat(__global const half*src,__global half*dB,int K,int N,int Kl,int Nl,int ss){
  int k=get_global_id(0),n=get_global_id(1); if(k>=Kl||n>=Nl)return;
  half v=(k<K&&n<N)?src[k*ss+n]:(half)0;
  int K32=Kl/32,ni=n/16,n16=n%16,ki=k/32,k32=k%32; dB[((ni*K32+ki)*16+n16)*32+k32]=v;
}
// go[B*Co][OH][OW] -> native B (Nl/16, Kl/32, 16, 32), K维=Co, N维=Nt (conv dX 的 goP)
__kernel void gatherB_nat(__global const half*go,__global half*dB,int B,int Co,int OH,int OW,int Kl,int Nl){
  int k=get_global_id(0),n=get_global_id(1); if(k>=Kl||n>=Nl)return;  // k=oc, n=Nt位置
  int Nt=B*OH*OW; half v=0;
  if(k<Co&&n<Nt){int ow=n%OW,t=n/OW,oh=t%OH,b=t/OH; v=go[((b*Co+k)*OH+oh)*OW+ow];}
  int K32=Kl/32,ni=n/16,n16=n%16,ki=k/32,k32=k%32; dB[((ni*K32+ki)*16+n16)*32+k32]=v;
}
// go[B][outf] -> native A (Kl/8, M=outf, 8) 转置 (FC dWg 的 goᵀ): A[m][k]=go[k][m]
__kernel void transposeA_nat(__global const half*go,__global half*dA,int M,int K,int Kl){
  int k=get_global_id(0),m=get_global_id(1); if(m>=M||k>=Kl)return;
  half v=(k<K)?go[k*M+m]:(half)0;  // go[b=k][o=m], stride=outf=M
  int kk=k/8,k8=k%8; dA[(kk*M+m)*8+k8]=v;
}
// native C (Nl/4, M=B, 4) -> out[b*outf+o]=f(C+bias)  (FC 前向)
__kernel void bias_act_nat(__global const float*C,__global const half*bias,__global half*out,int B,int outf,int act){
  int o=get_global_id(0),b=get_global_id(1); if(b>=B||o>=outf)return;
  int nj=o/4,n4=o%4; float v=C[(nj*B+b)*4+n4]+(float)bias[o]; out[b*outf+o]=(half)(act&&v<0?0:v);
}
// native C (Nl/4, M=B, 4) -> gi[b*inf+i]  (FC dX)
__kernel void unpack_nat(__global const float*C,__global half*gi,int B,int inf){
  int i=get_global_id(0),b=get_global_id(1); if(b>=B||i>=inf)return;
  int nj=i/4,n4=i%4; gi[b*inf+i]=(half)C[(nj*B+b)*4+n4];
}
// native C (Nl/4, M=Kdim, 4) -> col2im -> gi[B*Ci][Hi][Wi]  (conv dX)
__kernel void col2im_nat(__global const float*C,__global half*gi,int B,int Ci,int Hi,int Wi,int kh,int kw,int s,int p,int OH,int OW,int Kdim){
  int wi=get_global_id(0),hi=get_global_id(1),bc=get_global_id(2); if(bc>=B*Ci||hi>=Hi||wi>=Wi)return;
  int c=bc%Ci,b=bc/Ci; float acc=0;
  for(int r=0;r<kh;r++){int on=hi+p-r; if(on%s)continue; int oh=on/s; if(oh<0||oh>=OH)continue;
    for(int kc=0;kc<kw;kc++){int om=wi+p-kc; if(om%s)continue; int ow=om/s; if(ow<0||ow>=OW)continue;
      int kk=(c*kh+r)*kw+kc,n=(b*OH+oh)*OW+ow; int nj=n/4,n4=n%4; acc+=C[(nj*Kdim+kk)*4+n4];}}
  gi[((b*Ci+c)*Hi+hi)*Wi+wi]=(half)acc;
}
)CLC";

static bool gpu_init(){
    if(!cl_init())return false;
    g_imp=(pfnImp)clGetExtensionFunctionAddressForPlatform(cl_plat,"clImportMemoryARM");
    g_acq=(pfnAR)clGetExtensionFunctionAddressForPlatform(cl_plat,"clEnqueueAcquireExternalMemObjectsKHR");
    g_rel=(pfnAR)clGetExtensionFunctionAddressForPlatform(cl_plat,"clEnqueueReleaseExternalMemObjectsKHR");
    if(!g_imp||!g_acq||!g_rel)return false;
    cl_int e=clBuildProgram(g_prog=clCreateProgramWithSource(cl_ctx,1,&GPU_SRC,nullptr,&e),1,&cl_dev,"",nullptr,nullptr);
    if(e!=CL_SUCCESS){size_t l;clGetProgramBuildInfo(g_prog,cl_dev,CL_PROGRAM_BUILD_LOG,0,0,&l);std::vector<char> lg(l);clGetProgramBuildInfo(g_prog,cl_dev,CL_PROGRAM_BUILD_LOG,l,lg.data(),0);std::cerr<<"GPU build err:\n"<<lg.data()<<"\n";return false;}
    K_pool=clCreateKernel(g_prog,"pool",&e);
    K_relub=clCreateKernel(g_prog,"relu_bwd",&e);K_poolb=clCreateKernel(g_prog,"pool_bwd",&e);
    K_sgdw=clCreateKernel(g_prog,"sgd_w",&e);K_sgdb=clCreateKernel(g_prog,"sgd_bias",&e);K_wtbuild=clCreateKernel(g_prog,"wt_build",&e);
    K_pack=clCreateKernel(g_prog,"pack",&e);K_reducedb=clCreateKernel(g_prog,"reduce_db",&e);
    K_packAnat=clCreateKernel(g_prog,"packA_nat",&e);K_im2colnat=clCreateKernel(g_prog,"im2col_nat",&e);
    K_scatternat=clCreateKernel(g_prog,"scatter_nat",&e);
    K_gathernat=clCreateKernel(g_prog,"gather_nat",&e);K_im2coltnat=clCreateKernel(g_prog,"im2col_t_nat",&e);
    K_dwpacknat=clCreateKernel(g_prog,"dw_pack_nat",&e);
    K_packBnat=clCreateKernel(g_prog,"packB_nat",&e);K_gatherBnat=clCreateKernel(g_prog,"gatherB_nat",&e);
    K_transAnat=clCreateKernel(g_prog,"transposeA_nat",&e);K_biasactnat=clCreateKernel(g_prog,"bias_act_nat",&e);
    K_unpacknat=clCreateKernel(g_prog,"unpack_nat",&e);K_col2imnat=clCreateKernel(g_prog,"col2im_nat",&e);
    return true;
}
static void sArg(cl_kernel k,int&i,cl_mem m){clSetKernelArg(k,i++,sizeof(cl_mem),&m);}
static void sInt(cl_kernel k,int&i,int*a,int n){for(int j=0;j<n;j++)clSetKernelArg(k,i++,sizeof(int),&a[j]);}

static void gpu_pool(DmaBuf&in,DmaBuf&out,DmaBuf&am,int C,int H,int W,int OH,int OW){
    cl_mem mi=in.gpu(),mo=out.gpu(),mm=am.gpu();gpu_acq(mi);gpu_acq(mo);gpu_acq(mm);
    int i=0;sArg(K_pool,i,mi);sArg(K_pool,i,mo);sArg(K_pool,i,mm);int ar[]={C,H,W,OH,OW};sInt(K_pool,i,ar,5);
    size_t g[3]={(size_t)OW,(size_t)OH,(size_t)C};clEnqueueNDRangeKernel(cl_q,K_pool,3,0,g,0,0,0,0);
    gpu_rel(mi);gpu_rel(mo);gpu_rel(mm);}
static void gpu_relu_bwd(DmaBuf&act,DmaBuf&g,int N){
    cl_mem ma=act.gpu(),mg=g.gpu();gpu_acq(ma);gpu_acq(mg);
    int i=0;sArg(K_relub,i,ma);sArg(K_relub,i,mg);clSetKernelArg(K_relub,i++,sizeof(int),&N);
    size_t gw=(size_t)N;clEnqueueNDRangeKernel(cl_q,K_relub,1,0,&gw,0,0,0,0);gpu_rel(ma);gpu_rel(mg);}
static void gpu_pool_bwd(DmaBuf&go,DmaBuf&am,DmaBuf&gi,int C,int H,int W,int OH,int OW){
    cl_mem mo=go.gpu(),mm=am.gpu(),mi=gi.gpu();gpu_acq(mo);gpu_acq(mm);gpu_acq(mi);
    int i=0;sArg(K_poolb,i,mo);sArg(K_poolb,i,mm);sArg(K_poolb,i,mi);int ar[]={C,H,W,OH,OW};sInt(K_poolb,i,ar,5);
    size_t g[3]={(size_t)W,(size_t)H,(size_t)C};clEnqueueNDRangeKernel(cl_q,K_poolb,3,0,g,0,0,0,0);
    gpu_rel(mo);gpu_rel(mm);gpu_rel(mi);}
static void gpu_sgd_w(DmaBuf&W,DmaBuf&dW,DmaBuf&vW,int rows,int cols,int Wstride,float lr,float mom,float wd){
    cl_mem mw=W.gpu(),md=dW.gpu(),mv=vW.gpu();gpu_acq(mw);gpu_acq(md);gpu_acq(mv);
    int i=0;sArg(K_sgdw,i,mw);sArg(K_sgdw,i,md);sArg(K_sgdw,i,mv);int ar[]={rows,cols,Wstride};sInt(K_sgdw,i,ar,3);
    clSetKernelArg(K_sgdw,i++,sizeof(float),&lr);clSetKernelArg(K_sgdw,i++,sizeof(float),&mom);clSetKernelArg(K_sgdw,i++,sizeof(float),&wd);
    size_t g=(size_t)(rows*cols);clEnqueueNDRangeKernel(cl_q,K_sgdw,1,0,&g,0,0,0,0);gpu_rel(mw);gpu_rel(md);gpu_rel(mv);}
static void gpu_sgd_bias(DmaBuf&b,DmaBuf&db,DmaBuf&vb,int n,float lr,float mom){
    cl_mem mb=b.gpu(),md=db.gpu(),mv=vb.gpu();gpu_acq(mb);gpu_acq(md);gpu_acq(mv);
    int i=0;sArg(K_sgdb,i,mb);sArg(K_sgdb,i,md);sArg(K_sgdb,i,mv);clSetKernelArg(K_sgdb,i++,sizeof(int),&n);
    clSetKernelArg(K_sgdb,i++,sizeof(float),&lr);clSetKernelArg(K_sgdb,i++,sizeof(float),&mom);
    size_t g=(size_t)n;clEnqueueNDRangeKernel(cl_q,K_sgdb,1,0,&g,0,0,0,0);gpu_rel(mb);gpu_rel(md);gpu_rel(mv);}
static void gpu_wt_build(DmaBuf&W,DmaBuf&WT,int rows,int cols,int Wstride,int WTstride){
    cl_mem mw=W.gpu(),mt=WT.gpu();gpu_acq(mw);gpu_acq(mt);
    int i=0;sArg(K_wtbuild,i,mw);sArg(K_wtbuild,i,mt);int ar[]={rows,cols,Wstride,WTstride};sInt(K_wtbuild,i,ar,4);
    size_t g[2]={(size_t)cols,(size_t)rows};clEnqueueNDRangeKernel(cl_q,K_wtbuild,2,0,g,0,0,0,0);gpu_rel(mw);gpu_rel(mt);}
static void gpu_pack(DmaBuf&src,DmaBuf&dst,int totRows,int ds,int vr,int vc,int ss){
    cl_mem ms=src.gpu(),md=dst.gpu();gpu_acq(ms);gpu_acq(md);
    int i=0;sArg(K_pack,i,ms);sArg(K_pack,i,md);int ar[]={totRows,ds,vr,vc,ss};sInt(K_pack,i,ar,5);
    size_t g[2]={(size_t)ds,(size_t)totRows};clEnqueueNDRangeKernel(cl_q,K_pack,2,0,g,0,0,0,0);gpu_rel(ms);gpu_rel(md);}
static void gpu_reduce_db(DmaBuf&go,DmaBuf&db,int B,int outf){
    cl_mem mg=go.gpu(),md=db.gpu();gpu_acq(mg);gpu_acq(md);
    int i=0;sArg(K_reducedb,i,mg);sArg(K_reducedb,i,md);int ar[]={B,outf};sInt(K_reducedb,i,ar,2);
    size_t g=(size_t)outf;clEnqueueNDRangeKernel(cl_q,K_reducedb,1,0,&g,0,0,0,0);gpu_rel(mg);gpu_rel(md);}
// --- native 布局封装 ---
static void gpu_packA_nat(DmaBuf&src,DmaBuf&dA,int M,int Kl,int Kv,int ss){
    cl_mem mw=src.gpu(),md=dA.gpu();gpu_acq(mw);gpu_acq(md);
    int i=0;sArg(K_packAnat,i,mw);sArg(K_packAnat,i,md);int ar[]={M,Kl,Kv,ss};sInt(K_packAnat,i,ar,4);
    size_t g[2]={(size_t)Kl,(size_t)M};clEnqueueNDRangeKernel(cl_q,K_packAnat,2,0,g,0,0,0,0);gpu_rel(mw);gpu_rel(md);}
static void gpu_im2col_nat(DmaBuf&in,DmaBuf&dB,int B,int Ci,int Hi,int Wi,int kh,int kw,int s,int p,int OH,int OW,int Kdim,int Nt,int Kl,int Nl){
    cl_mem mi=in.gpu(),md=dB.gpu();gpu_acq(mi);gpu_acq(md);
    int i=0;sArg(K_im2colnat,i,mi);sArg(K_im2colnat,i,md);int ar[]={B,Ci,Hi,Wi,kh,kw,s,p,OH,OW,Kdim,Nt,Kl,Nl,Kl/32};sInt(K_im2colnat,i,ar,15);
    size_t g[2]={(size_t)Kl,(size_t)Nl};clEnqueueNDRangeKernel(cl_q,K_im2colnat,2,0,g,0,0,0,0);gpu_rel(mi);gpu_rel(md);}
static void gpu_scatter_nat(DmaBuf&C,DmaBuf&act,int B,int Co,int OH,int OW){
    cl_mem mc=C.gpu(),ma=act.gpu();gpu_acq(mc);gpu_acq(ma);
    int i=0;sArg(K_scatternat,i,mc);sArg(K_scatternat,i,ma);int ar[]={B,Co,OH,OW};sInt(K_scatternat,i,ar,4);
    size_t g[2]={(size_t)(OH*OW),(size_t)(B*Co)};clEnqueueNDRangeKernel(cl_q,K_scatternat,2,0,g,0,0,0,0);gpu_rel(mc);gpu_rel(ma);}
static void gpu_gather_nat(DmaBuf&go,DmaBuf&dA,int B,int Co,int OH,int OW,int Kl){
    cl_mem mg=go.gpu(),md=dA.gpu();gpu_acq(mg);gpu_acq(md);
    int i=0;sArg(K_gathernat,i,mg);sArg(K_gathernat,i,md);int ar[]={B,Co,OH,OW,Kl};sInt(K_gathernat,i,ar,5);
    size_t g[2]={(size_t)Kl,(size_t)Co};clEnqueueNDRangeKernel(cl_q,K_gathernat,2,0,g,0,0,0,0);gpu_rel(mg);gpu_rel(md);}
static void gpu_im2col_t_nat(DmaBuf&in,DmaBuf&dB,int B,int Ci,int Hi,int Wi,int kh,int kw,int s,int p,int OH,int OW,int Kdim,int Nt,int Kl,int Nl){
    cl_mem mi=in.gpu(),md=dB.gpu();gpu_acq(mi);gpu_acq(md);
    int i=0;sArg(K_im2coltnat,i,mi);sArg(K_im2coltnat,i,md);int ar[]={B,Ci,Hi,Wi,kh,kw,s,p,OH,OW,Kdim,Nt,Kl,Nl};sInt(K_im2coltnat,i,ar,14);
    size_t g[2]={(size_t)Kl,(size_t)Nl};clEnqueueNDRangeKernel(cl_q,K_im2coltnat,2,0,g,0,0,0,0);gpu_rel(mi);gpu_rel(md);}
static void gpu_dw_pack_nat(DmaBuf&C,DmaBuf&dW,int Co,int Kdim){
    cl_mem mc=C.gpu(),md=dW.gpu();gpu_acq(mc);gpu_acq(md);
    int i=0;sArg(K_dwpacknat,i,mc);sArg(K_dwpacknat,i,md);int ar[]={Co,Kdim};sInt(K_dwpacknat,i,ar,2);
    size_t g[2]={(size_t)Kdim,(size_t)Co};clEnqueueNDRangeKernel(cl_q,K_dwpacknat,2,0,g,0,0,0,0);gpu_rel(mc);gpu_rel(md);}
static void gpu_packB_nat(DmaBuf&src,DmaBuf&dB,int K,int N,int Kl,int Nl,int ss){
    cl_mem ms=src.gpu(),md=dB.gpu();gpu_acq(ms);gpu_acq(md);
    int i=0;sArg(K_packBnat,i,ms);sArg(K_packBnat,i,md);int ar[]={K,N,Kl,Nl,ss};sInt(K_packBnat,i,ar,5);
    size_t g[2]={(size_t)Kl,(size_t)Nl};clEnqueueNDRangeKernel(cl_q,K_packBnat,2,0,g,0,0,0,0);gpu_rel(ms);gpu_rel(md);}
static void gpu_gatherB_nat(DmaBuf&go,DmaBuf&dB,int B,int Co,int OH,int OW,int Kl,int Nl){
    cl_mem mg=go.gpu(),md=dB.gpu();gpu_acq(mg);gpu_acq(md);
    int i=0;sArg(K_gatherBnat,i,mg);sArg(K_gatherBnat,i,md);int ar[]={B,Co,OH,OW,Kl,Nl};sInt(K_gatherBnat,i,ar,6);
    size_t g[2]={(size_t)Kl,(size_t)Nl};clEnqueueNDRangeKernel(cl_q,K_gatherBnat,2,0,g,0,0,0,0);gpu_rel(mg);gpu_rel(md);}
static void gpu_transposeA_nat(DmaBuf&go,DmaBuf&dA,int M,int K,int Kl){
    cl_mem mg=go.gpu(),md=dA.gpu();gpu_acq(mg);gpu_acq(md);
    int i=0;sArg(K_transAnat,i,mg);sArg(K_transAnat,i,md);int ar[]={M,K,Kl};sInt(K_transAnat,i,ar,3);
    size_t g[2]={(size_t)Kl,(size_t)M};clEnqueueNDRangeKernel(cl_q,K_transAnat,2,0,g,0,0,0,0);gpu_rel(mg);gpu_rel(md);}
static void gpu_bias_act_nat(DmaBuf&C,DmaBuf&bias,DmaBuf&out,int B,int outf,int act){
    cl_mem mc=C.gpu(),mb=bias.gpu(),mo=out.gpu();gpu_acq(mc);gpu_acq(mb);gpu_acq(mo);
    int i=0;sArg(K_biasactnat,i,mc);sArg(K_biasactnat,i,mb);sArg(K_biasactnat,i,mo);int ar[]={B,outf,act};sInt(K_biasactnat,i,ar,3);
    size_t g[2]={(size_t)outf,(size_t)B};clEnqueueNDRangeKernel(cl_q,K_biasactnat,2,0,g,0,0,0,0);gpu_rel(mc);gpu_rel(mb);gpu_rel(mo);}
static void gpu_unpack_nat(DmaBuf&C,DmaBuf&gi,int B,int inf){
    cl_mem mc=C.gpu(),mi=gi.gpu();gpu_acq(mc);gpu_acq(mi);
    int i=0;sArg(K_unpacknat,i,mc);sArg(K_unpacknat,i,mi);int ar[]={B,inf};sInt(K_unpacknat,i,ar,2);
    size_t g[2]={(size_t)inf,(size_t)B};clEnqueueNDRangeKernel(cl_q,K_unpacknat,2,0,g,0,0,0,0);gpu_rel(mc);gpu_rel(mi);}
static void gpu_col2im_nat(DmaBuf&C,DmaBuf&gi,int B,int Ci,int Hi,int Wi,int kh,int kw,int s,int p,int OH,int OW,int Kdim){
    cl_mem mc=C.gpu(),mi=gi.gpu();gpu_acq(mc);gpu_acq(mi);
    int i=0;sArg(K_col2imnat,i,mc);sArg(K_col2imnat,i,mi);int ar[]={B,Ci,Hi,Wi,kh,kw,s,p,OH,OW,Kdim};sInt(K_col2imnat,i,ar,11);
    size_t g[3]={(size_t)Wi,(size_t)Hi,(size_t)(B*Ci)};clEnqueueNDRangeKernel(cl_q,K_col2imnat,3,0,g,0,0,0,0);gpu_rel(mc);gpu_rel(mi);}

static void im2col(const float16*img,int B,int Ci,int Hi,int Wi,int kh,int kw,int s,int p,float16*col,int OH,int OW,int cS){
    #pragma omp parallel for collapse(3)
    for(int b=0;b<B;b++)for(int oh=0;oh<OH;oh++)for(int ow=0;ow<OW;ow++){
        int n=(b*OH+oh)*OW+ow;
        for(int c=0;c<Ci;c++)for(int r=0;r<kh;r++){
            int hi=oh*s-p+r;
            for(int kc=0;kc<kw;kc++){
                int wi=ow*s-p+kc;float16 v=0;
                if(hi>=0&&hi<Hi&&wi>=0&&wi<Wi)v=img[((b*Ci+c)*Hi+hi)*Wi+wi];
                col[((c*kh+r)*kw+kc)*cS+n]=v;
            }
        }
    }
}


struct Conv2D{int Ci,Co,kh,kw,s,p,Kdim;DmaBuf W,WT,dW,vW;   // 权重/状态常驻共享 DMA-BUF
    struct{NpuGemmZc f,dWg,dX;int fh=0,wh=0,xh=0;}n;
    Conv2D(int ci,int co,int k_,int s_,int p_):Ci(ci),Co(co),kh(k_),kw(k_),s(s_),p(p_),Kdim(ci*k_*k_){
        int Kp=up(Kdim,32),OCp=up(Co,32);
        W.alloc((size_t)Co*Kp*2);WT.alloc((size_t)Kdim*OCp*2);
        dW.alloc((size_t)Co*Kdim*4);vW.alloc((size_t)Co*Kdim*4);}  // dma_heap 页天然清零
    void init_w(std::mt19937&rng){
        float st=sqrtf(2.0f/(Ci*kh*kw));std::normal_distribution<float>d(0,st);
        int Kp=up(Kdim,32),OCp=up(Co,32);auto*Wp=W.f16();auto*WTp=WT.f16();
        for(int oc=0;oc<Co;oc++)for(int k=0;k<Kdim;k++)Wp[oc*Kp+k]=(float16)d(rng);
        for(int k=0;k<Kdim;k++)for(int oc=0;oc<Co;oc++)WTp[k*OCp+oc]=Wp[oc*Kp+k];}
    // 前向: GPU im2col 直接写进 NPU 的 B 缓冲(零拷贝) -> NPU GEMM -> GPU 散射到激活
    // inT: 输入激活 [B*Ci][H][W]; outT: 卷积结果 [B*Co][OH][OW]
    void fwd(DmaBuf&inT,int B,int H_,int W_,int OH,int OW,DmaBuf&outT){
        int Kp=up(Kdim,32),Nt=OH*OW*B,Np=up(Nt,16);
        int h=(Co*31+Kdim)*31+Nt;if(h!=n.fh){n.f=NpuGemmZc();n.f.init(Co,Kdim,Nt,true);n.fh=h;}  // native: 免每次重打包
        if(n.f.ok){
            gpu_packA_nat(W,n.f.dA,Co,Kp,Kp,Kp);                                      // 权重->native A
            gpu_im2col_nat(inT,n.f.dB,B,Ci,H_,W_,kh,kw,s,p,OH,OW,Kdim,Nt,Kp,Np);      // GPU im2col->native B
            n.f.run();                                                                // NPU GEMM (无 set_io_mem)
            gpu_scatter_nat(n.f.dC,outT,B,Co,OH,OW);                                   // native C->散射+relu
        }else{
            std::vector<float16> col((size_t)up(Kdim,32)*Np);
            im2col(inT.f16(),B,Ci,H_,W_,kh,kw,s,p,col.data(),OH,OW,Np);
            std::vector<float> Ct((size_t)Co*Np);
            cl_gemm(W.f16(),Kp,col.data(),Np,Ct.data(),Np,Co,Kdim,Nt);
            float16*actout=outT.f16();
            for(int b=0;b<B;b++)for(int oc=0;oc<Co;oc++)for(int oh=0;oh<OH;oh++)for(int ow=0;ow<OW;ow++){
                int nn=(b*OH+oh)*OW+ow;actout[((b*Co+oc)*OH+oh)*OW+ow]=(float16)Ct[oc*Np+nn];}
        }
    }
    // 反向(GPU): goT 上游梯度[B*Co][OH][OW]; giT 输入梯度[B*Ci][H][W]; needGi=false 跳过 dX(输入层)
    void bwd(DmaBuf&inT,DmaBuf&goT,DmaBuf&giT,int B,int H_,int W_,int OH,int OW,bool needGi){
        int OCp=up(Co,32),Nt=OH*OW*B,Np=up(Nt,16),NtA=up(Nt,32),Klw=up(Kdim,16);
        // ---- dW = goM[Co×Nt] · colT[Nt×Kdim] ----
        int hw=(Co*31+Nt)*31+Kdim;if(hw!=n.wh){n.dWg=NpuGemmZc();n.dWg.init(Co,Nt,Kdim,true);n.wh=hw;}  // native
        if(n.dWg.ok){
            gpu_gather_nat(goT,n.dWg.dA,B,Co,OH,OW,NtA);                            // native A = goM
            gpu_im2col_t_nat(inT,n.dWg.dB,B,Ci,H_,W_,kh,kw,s,p,OH,OW,Kdim,Nt,NtA,Klw); // native B = colT (T段拆分)
            n.dWg.run();
            gpu_dw_pack_nat(n.dWg.dC,dW,Co,Kdim);                                   // native C -> dW
        }
        // ---- gi = WT[Kdim×Co] · goP[Co×Nt], 再 col2im ----
        if(needGi){
            int hx=(Kdim*31+Co)*31+Nt;if(hx!=n.xh){n.dX=NpuGemmZc();n.dX.init(Kdim,Co,Nt,true);n.xh=hx;}  // native
            if(n.dX.ok){
                gpu_packA_nat(WT,n.dX.dA,Kdim,OCp,OCp,OCp);                  // WT -> native A (M=Kdim,Kl=OCp)
                gpu_gatherB_nat(goT,n.dX.dB,B,Co,OH,OW,OCp,Np);              // goP -> native B (K=Co,N=Nt)
                n.dX.run();
                gpu_col2im_nat(n.dX.dC,giT,B,Ci,H_,W_,kh,kw,s,p,OH,OW,Kdim); // native C -> col2im -> gi
            }
        }
    }
};

struct Linear{int inf,outf;bool act=true;DmaBuf W,WT,bias,dW,vW,db,vb;   // 权重/状态常驻共享 DMA-BUF
    struct{NpuGemmZc f,dWg,dX;int fh=0,wh=0,xh=0;}n;
    Linear(int i_,int o_):inf(i_),outf(o_){
        int Kp=up(inf,32),Np=up(outf,16);
        W.alloc((size_t)outf*Kp*2);WT.alloc((size_t)inf*Np*2);bias.alloc((size_t)outf*2);
        dW.alloc((size_t)outf*inf*4);vW.alloc((size_t)outf*inf*4);
        db.alloc((size_t)outf*4);vb.alloc((size_t)outf*4);}
    void init_w(std::mt19937&rng){
        float st=sqrtf(2.0f/inf);std::normal_distribution<float>d(0,st);
        int Kp=up(inf,32),Np=up(outf,16);auto*Wp=W.f16();auto*WTp=WT.f16();
        for(int oc=0;oc<outf;oc++)for(int i=0;i<inf;i++)Wp[oc*Kp+i]=(float16)d(rng);
        for(int i=0;i<inf;i++)for(int oc=0;oc<outf;oc++)WTp[i*Np+oc]=Wp[oc*Kp+i];}
    // 前向(GPU): inT[B][Kp] -> outT[B][outf]. NPU GEMM A=in, B=WT, 偏置+激活在 GPU
    void fwd(DmaBuf&inT,int B,DmaBuf&outT){
        int Kp=up(inf,32),Np=up(outf,16);
        int h=(B*31+inf)*31+outf;if(h!=n.fh){n.f=NpuGemmZc();n.f.init(B,inf,outf,true);n.fh=h;}  // native
        if(n.f.ok){
            gpu_packA_nat(inT,n.f.dA,B,Kp,Kp,Kp);                 // in -> native A (M=B,Kl=Kp)
            gpu_packB_nat(WT,n.f.dB,inf,outf,Kp,Np,Np);           // WT[inf][Np] -> native B (K=inf,N=outf)
            n.f.run();
            gpu_bias_act_nat(n.f.dC,bias,outT,B,outf,act?1:0);
        }
    }
    // 反向(GPU,native): goT[B][outf] 上游梯度; giT[B][inf] 输入梯度; inT 前向输入(作 in_save)
    void bwd(DmaBuf&goT,int B,DmaBuf&giT,DmaBuf&inT){
        int Kp=up(inf,32);
        int hw=(outf*31+B)*31+inf;if(hw!=n.wh){n.dWg=NpuGemmZc();n.dWg.init(outf,B,inf,true);n.wh=hw;}  // native
        if(n.dWg.ok){
            gpu_transposeA_nat(goT,n.dWg.dA,outf,B,up(B,32));     // native A = goᵀ (M=outf,K=B)
            gpu_packB_nat(inT,n.dWg.dB,B,inf,up(B,32),up(inf,16),Kp);  // native B = in (K=B,N=inf,ss=Kp)
            n.dWg.run(); gpu_dw_pack_nat(n.dWg.dC,dW,outf,inf);
        }
        gpu_reduce_db(goT,db,B,outf);
        int hx=(B*31+outf)*31+inf;if(hx!=n.xh){n.dX=NpuGemmZc();n.dX.init(B,outf,inf,true);n.xh=hx;}  // native
        if(n.dX.ok){
            gpu_packA_nat(goT,n.dX.dA,B,up(outf,32),outf,outf);  // native A = go (M=B,Kl=up(outf,32),Kv=ss=outf)
            gpu_packB_nat(W,n.dX.dB,outf,inf,up(outf,32),up(inf,16),Kp);  // native B = W (K=outf,N=inf,ss=Kp)
            n.dX.run(); gpu_unpack_nat(n.dX.dC,giT,B,inf);
        }
    }
};

struct CNN{
    Conv2D c1{1,8,3,1,1},c2{8,16,3,1,1};
    Linear fc1{16*7*7,128},fc2{128,10};
    // 激活 + 梯度全部用共享 DMA-BUF (GPU 与 NPU 直接读写, 零拷贝)
    DmaBuf act1,p1,act2,p2,a1,a2;     // 前向激活/pool argmax
    DmaBuf gp2,gc2,gp1,gc1;           // 反向梯度
    DmaBuf fc1in,fc2in,fc1o,fc2o,gfc1;// FC 输入/输出/梯度 (全部共享 DMA-BUF)
    float loss=0,acc=0;
    void init(std::mt19937&rng,int B){fc2.act=false;c1.init_w(rng);c2.init_w(rng);fc1.init_w(rng);fc2.init_w(rng);alloc(B);}
    void alloc(int B){
        act1.alloc((size_t)B*8*28*28*2);p1.alloc((size_t)B*8*14*14*2);a1.alloc((size_t)B*8*14*14*4);
        act2.alloc((size_t)B*16*14*14*2);p2.alloc((size_t)B*16*7*7*2);a2.alloc((size_t)B*16*7*7*4);
        gp2.alloc((size_t)B*16*7*7*2);gc2.alloc((size_t)B*16*14*14*2);
        gp1.alloc((size_t)B*8*14*14*2);gc1.alloc((size_t)B*8*28*28*2);
        fc1in.alloc((size_t)B*up(784,32)*2);fc2in.alloc((size_t)B*up(128,32)*2);
        fc1o.alloc((size_t)B*128*2);fc2o.alloc((size_t)B*10*2);gfc1.alloc((size_t)B*128*2);
    }
    float forward(DmaBuf&img,int*lbl,int B){
        c1.fwd(img,B,H,W,28,28,act1);                 // conv1: img -> act1 (GPU im2col+NPU+scatter融relu)
        gpu_pool(act1,p1,a1,B*8,28,28,14,14);
        c2.fwd(p1,B,14,14,14,14,act2);                // conv2: p1 -> act2
        gpu_pool(act2,p2,a2,B*16,14,14,7,7);
        gpu_pack(p2,fc1in,B,up(784,32),B,784,784);    // p2[B][784] -> fc1in[B][Kp] (GPU 打包, 零 CPU)
        fc1.fwd(fc1in,B,fc1o);                         // FC1 (GPU, 含 relu)
        gpu_pack(fc1o,fc2in,B,up(128,32),B,128,128);
        fc2.fwd(fc2in,B,fc2o);                         // FC2 (GPU, 无激活)
        // softmax/loss/acc/grad: 必要的标量边界, 读回 [B×10] 在 CPU 计算
        clFinish(cl_q);   // 等 GPU 写完 fc2o 再读 (uncached, 无需 CPU 缓存同步)
        auto*f2=fc2o.f16();std::vector<float> fl(B*NC);
        for(int b=0;b<B;b++)for(int c=0;c<NC;c++)fl[b*NC+c]=(float)f2[b*NC+c];
        loss=0;int cor=0;
        for(int b=0;b<B;b++){
            float mx=-1e9;for(int c=0;c<NC;c++)mx=std::max(mx,fl[b*NC+c]);
            float sum=0;for(int c=0;c<NC;c++){float v=expf(fl[b*NC+c]-mx);fl[b*NC+c]=v;sum+=v;}
            for(int c=0;c<NC;c++)fl[b*NC+c]/=sum;
            loss+=-logf(std::max(fl[b*NC+lbl[b]],1e-7f));
            int pred=0;float mp=-1;for(int c=0;c<NC;c++)if(fl[b*NC+c]>mp){mp=fl[b*NC+c];pred=c;}
            if(pred==lbl[b])cor++;}
        loss/=B;acc=100.0f*cor/B;
        for(int b=0;b<B;b++)for(int c=0;c<NC;c++)f2[b*NC+c]=(float16)((fl[b*NC+c]-(c==lbl[b]?1.0f:0.0f))/B);
        return loss;
    }
    void backward(DmaBuf&img,int*lbl,int B){
        fc2.bwd(fc2o,B,gfc1,fc2in);          // FC2 反向 (GPU): grad 在 fc2o, 输入 fc2in
        gpu_relu_bwd(fc1o,gfc1,B*128);       // mask by fc1o
        fc1.bwd(gfc1,B,gp2,fc1in);           // FC1 反向 (GPU) -> gp2
        // ---- 卷积反向: 全程 GPU 算子 + NPU GEMM, 共享 DMA-BUF 零拷贝 ----
        gpu_pool_bwd(gp2,a2,gc2,B*16,14,14,7,7);
        gpu_relu_bwd(act2,gc2,B*16*14*14);
        c2.bwd(p1,gc2,gp1,B,14,14,14,14,true);
        gpu_pool_bwd(gp1,a1,gc1,B*8,28,28,14,14);
        gpu_relu_bwd(act1,gc1,B*8*28*28);
        c1.bwd(img,gc1,gc1,B,28,28,28,28,false);   // 输入层无需输入梯度 (needGi=false)
    }
};

// SGD 全部在 GPU 上更新常驻 DMA-BUF 权重 + GPU 重建转置 WT
struct SGD{float lr,mom,wd;SGD(float l,float m,float w_):lr(l),mom(m),wd(w_){}
    void upd_c(Conv2D&c){int Kp=up(c.Kdim,32),OCp=up(c.Co,32);
        gpu_sgd_w(c.W,c.dW,c.vW,c.Co,c.Kdim,Kp,lr,mom,wd);
        gpu_wt_build(c.W,c.WT,c.Co,c.Kdim,Kp,OCp);}                  // WT[k][oc]=W[oc][k]
    void upd_l(Linear&l){int Kp=up(l.inf,32),Np=up(l.outf,16);
        gpu_sgd_w(l.W,l.dW,l.vW,l.outf,l.inf,Kp,lr,mom,wd);
        gpu_sgd_bias(l.bias,l.db,l.vb,l.outf,lr,mom);
        gpu_wt_build(l.W,l.WT,l.outf,l.inf,Kp,Np);}                  // WT[i][o]=W[o][i]
    void step(CNN&m){upd_c(m.c1);upd_c(m.c2);upd_l(m.fc1);upd_l(m.fc2);}
};

struct MNIST{std::vector<std::vector<float16>> imgs;std::vector<int> lbls;int n=0;
    static std::vector<unsigned char> gzrd(const std::string&p){gzFile g=gzopen(p.c_str(),"rb");if(!g)return{};std::vector<unsigned char> d;unsigned char b[1<<20];int n_;while((n_=gzread(g,b,sizeof(b)))>0)d.insert(d.end(),b,b+n_);gzclose(g);return d;}
    static int r32(const unsigned char*d,int o){return(d[o]<<24)|(d[o+1]<<16)|(d[o+2]<<8)|d[o+3];}
    bool load(const std::string&ip,const std::string&lp){auto id=gzrd(ip),ld=gzrd(lp);if(id.empty()||ld.empty())return false;if(r32(id.data(),0)!=0x803||r32(ld.data(),0)!=0x801)return false;n=r32(id.data(),4);int rows=r32(id.data(),8),cols=r32(id.data(),12);imgs.resize(n);lbls.resize(n);for(int i=0;i<n;i++){imgs[i].resize(rows*cols);for(int p=0;p<rows*cols;p++)imgs[i][p]=(float16)(id[16+i*rows*cols+p]/255.0f);lbls[i]=ld[8+i];}return true;}
    void batch(const std::vector<int>&idx,int start,int bs,float16*img,int*lb){int end=std::min(start+bs,(int)idx.size());for(int i=0;i<end-start;i++){int ii=idx[start+i];memcpy(img+i*C*H*W,imgs[ii].data(),C*H*W*2);lb[i]=lbls[ii];}}
};
struct PBar{int T,c=0,w;Timer t;double lu=0;PBar(int tt):T(tt),w(std::max(10,tw()-50)){}
    void upd(int cur,double loss,double acc){c=cur;double n=t.ms();if(n-lu<100&&c<T)return;lu=n;float p=(float)c/T;int f=(int)(p*w);std::string b;for(int i=0;i<f;i++)b+="\xe2\x96\x88";for(int i=f;i<w;i++)b+="\xe2\x96\x91";double el=n/1000.,eta=c>0?el/c*(T-c):0;std::cout<<"\r  ["<<b<<"] "<<std::fixed<<std::setprecision(1)<<p*100<<"% | loss:"<<std::setprecision(4)<<loss<<" acc:"<<std::setprecision(1)<<acc<<"% | "<<std::setprecision(0)<<c/el<<"it/s ETA:"<<eta<<"s  "<<std::flush;}
    void done(){std::cout<<"\n";}
};

constexpr uint32_t MM=0x434E4E46,VV=1;enum LT:uint32_t{LCONV=0,LLIN=1};
static bool sm(const std::string&p,CNN&m){clFinish(cl_q);std::ofstream o(p,std::ios::binary);if(!o)return false;auto w32=[&](uint32_t v){o.write((char*)&v,4);};auto wf=[&](float16 v){o.write((char*)&v,2);};auto sw=[&](DmaBuf&W){uint32_t n=W.sz/2;w32(n);auto*pp=W.f16();for(uint32_t j=0;j<n;j++)wf(pp[j]);};w32(MM);w32(VV);w32(4);w32(LCONV);w32(1);w32(8);w32(3);w32(3);w32(1);w32(1);sw(m.c1.W);w32(LCONV);w32(8);w32(16);w32(3);w32(3);w32(1);w32(1);sw(m.c2.W);w32(LLIN);w32(784);w32(128);sw(m.fc1.W);sw(m.fc1.bias);w32(LLIN);w32(128);w32(10);sw(m.fc2.W);sw(m.fc2.bias);return true;}
static bool lm(const std::string&p,CNN&m){std::ifstream i(p,std::ios::binary);if(!i)return false;auto r32=[&]{uint32_t v;i.read((char*)&v,4);return v;};auto rf=[&]{float16 v;i.read((char*)&v,2);return v;};if(r32()!=MM||r32()!=VV)return false;int nl=r32();for(int l=0;l<nl;l++){uint32_t t=r32();if(t==LCONV){r32();r32();r32();r32();r32();r32();uint32_t nw=r32();auto*W=((l==0)?m.c1.W:m.c2.W).f16();for(uint32_t j=0;j<nw;j++)W[j]=rf();}else{r32();r32();uint32_t nw=r32();auto*W=((l==2)?m.fc1.W:m.fc2.W).f16();auto*bias=((l==2)?m.fc1.bias:m.fc2.bias).f16();for(uint32_t j=0;j<nw;j++)W[j]=rf();uint32_t nb=r32();for(uint32_t j=0;j<nb;j++)bias[j]=rf();}}return true;}

int main(int argc,char**argv){
    if(argc<2){std::cout<<"Usage: cnn_train train [--epochs N] [--batch N] [--lr F] [--save PATH]\n";return 1;}
    std::string mode=argv[1];
    if(mode=="train"){
        int ep=DEF_EP,B=DEF_B;float lr=DEF_LR;std::string sp="model.cnnf";
        for(int i=2;i<argc;i++){std::string a=argv[i];if(a=="--epochs"&&i+1<argc)ep=std::stoi(argv[++i]);else if(a=="--batch"&&i+1<argc)B=std::stoi(argv[++i]);else if(a=="--lr"&&i+1<argc)lr=std::stof(argv[++i]);else if(a=="--save"&&i+1<argc)sp=argv[++i];}
        std::cout<<"=== CNN Training (NPU+CLBlast+CPU) ===\n\n";
        std::cout<<"Config: epochs="<<ep<<" batch="<<B<<" lr="<<lr<<"\n";
        if(!cl_init())std::cout<<"CLBlast: no\n";else std::cout<<"CLBlast: yes\n";
        if(!gpu_init()){std::cerr<<"GPU engine init failed (need cl_arm_import_memory)\n";return 1;}
        std::cout<<"GPU engine: yes (im2col/scatter/relu/pool on GPU, GEMM on NPU, zero-copy DMA-BUF)\n";
        MNIST tr,te;tr.load("mnist_data/train-images-idx3-ubyte.gz","mnist_data/train-labels-idx1-ubyte.gz");te.load("mnist_data/t10k-images-idx3-ubyte.gz","mnist_data/t10k-labels-idx1-ubyte.gz");
        if(tr.n==0||te.n==0){std::cerr<<"Data load failed\n";return 1;}
        std::cout<<"Train:"<<tr.n<<" Test:"<<te.n<<"\n";
        std::mt19937 rng(42);CNN m;m.init(rng,B);SGD opt(lr,MOM,WD);
        DmaBuf bimg;bimg.alloc((size_t)B*C*H*W*2);std::vector<int> blbl(B);
        std::vector<int> tidx(tr.n);std::iota(tidx.begin(),tidx.end(),0);
        std::vector<int> teidx(te.n);std::iota(teidx.begin(),teidx.end(),0);
        float best_acc=0;int pat=0;Timer total_t;
        for(int ep_=0;ep_<ep;ep_++){std::shuffle(tidx.begin(),tidx.end(),rng);float ep_loss=0,ep_acc=0;int nb=(tr.n+B-1)/B;
            std::cout<<"\nEpoch "<<(ep_+1)<<"/"<<ep<<"\n";PBar bar(tr.n);
            for(int bi=0;bi<nb;bi++){int st=bi*B,ac=std::min(B,tr.n-st);tr.batch(tidx,st,ac,bimg.f16(),blbl.data());
                float loss=m.forward(bimg,blbl.data(),ac);m.backward(bimg,blbl.data(),ac);opt.step(m);
                ep_loss+=loss*ac;ep_acc+=m.acc*ac;bar.upd(st+ac,loss,m.acc);}
            bar.done();ep_loss/=tr.n;ep_acc/=tr.n;
            float vloss=0,vacc=0;int nvb=(te.n+B-1)/B;for(int bi=0;bi<nvb;bi++){int st=bi*B,ac=std::min(B,te.n-st);te.batch(teidx,st,ac,bimg.f16(),blbl.data());m.forward(bimg,blbl.data(),ac);vloss+=m.loss*ac;vacc+=m.acc*ac;}vloss/=te.n;vacc/=te.n;
            std::cout<<" Train loss:"<<std::fixed<<std::setprecision(4)<<ep_loss<<" acc:"<<std::setprecision(2)<<ep_acc<<"% | Val loss:"<<std::setprecision(4)<<vloss<<" acc:"<<std::setprecision(2)<<vacc<<"% | "<<std::setprecision(1)<<total_t.ms()/1000.<<"s\n";
            if(vacc>best_acc){best_acc=vacc;pat=0;sm(sp,m);std::cout<<" Best model saved\n";}else{pat++;if(pat>=ES_PAT){std::cout<<"Early stop!\n";break;}}
        }
        std::cout<<"\nDone. Best acc:"<<best_acc<<"%\n";
    }else if(mode=="infer"){std::cerr<<"Inference mode WIP\n";}
    return 0;
}
