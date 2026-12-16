"""Run from a CUDA compiler shell. Compile the actual kernel bodies in isolation."""
from pathlib import Path
import subprocess
import tempfile

source = (Path(__file__).resolve().parents[1]/'engine/src/poly/kernels.cu').read_text('utf8')

def section(start, stop):
    begin = source.index(start)
    return source[begin:source.index(stop, begin)]

code = """
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <algorithm>
constexpr int WARP = 32;
"""
code += section('__device__ __forceinline__ float warp_sum(', '// A value summed')
code += section('__device__ __forceinline__ float ldw(', '// Up to kGemvSet')
code += section('template<int NCOLS, int W_PER_BLK>', '// Shale v0.5 D1-B')
code += section('template<int W_PER_BLK>\nstatic void launch_gemv_rows_bf16_sm75_w', '\n}\n') + '\n}\n'
code += section('__global__ void gemv_bf16_ordered_2048', 'static bool try_gemv_m1')
code += r"""
void check(cudaError_t e) {
    if (e != cudaSuccess) { puts(cudaGetErrorString(e)); exit(2); }
}
int main() {
    constexpr int K=2048, N=1024;
    uint16_t* w;
    float *x, *ref, *out;
    check(cudaMallocManaged(&w, K*N*sizeof(*w)));
    check(cudaMallocManaged(&x, K*8*sizeof(float)));
    check(cudaMallocManaged(&ref, N*8*sizeof(float)));
    check(cudaMallocManaged(&out, N*8*sizeof(float)));
    std::mt19937 rng(27);
    cudaEvent_t a,b;
    check(cudaEventCreate(&a)); check(cudaEventCreate(&b));
    int count=0;
    for (int seed=0;seed<3;seed++) {
        for (int i=0;i<K*N;i++) w[i]=(rng() & 0x8000) | (0x3800 + rng()%4096);
        for (int i=0;i<K*8;i++) x[i]=float(int(rng()%100001)-50000)/1234.f;
        for (int n: {32,64,96,128,257,320,1024}) for (int m=1;m<=8;m++) {
            if (m>1 && n>320) continue;
            int left=seed==0?n:n/2, right=n-left;
            auto launch=[&](bool fast) {
                float* y=fast?out:ref;
                if (m==1) {
                    if (fast) gemv_bf16_ordered_2048<<<n,512>>>(w,w+left*K,x,y,y+left,left);
                    else if (!right) gemv_kernel<<<n,512>>>(w,x,y,K,n,n);
                    else gemv_pair_kernel<<<n,512>>>(w,w+left*K,x,y,y+left,K,left,right);
                } else if (fast) launch_gemv_rows_bf16_sm75_w<1>(w,w+left*K,x,y,y+m*left,K,left,right,m,0);
                else launch_gemv_rows_bf16_sm75_w<2>(w,w+left*K,x,y,y+m*left,K,left,right,m,0);
            };
            check(cudaMemset(ref,0xff,n*m*4)); check(cudaMemset(out,0,n*m*4));
            launch(false); launch(true); check(cudaDeviceSynchronize());
            if (memcmp(ref,out,n*m*4)) { printf("mismatch %d %d %d\n",seed,n,m); return 1; }
            count+=n*m;
            if (seed!=1) continue;
            float times[2][5];
            for (int r=0;r<5;r++) for (int j=0;j<2;j++) {
                int f=(r+j)%2;
                launch(f); check(cudaEventRecord(a));
                for (int i=0;i<256;i++) launch(f);
                check(cudaEventRecord(b)); check(cudaEventSynchronize(b));
                check(cudaEventElapsedTime(&times[f][r],a,b));
            }
            for (auto& t: times) std::sort(t,t+5);
            printf("%d %d %.3f %.3f\n",n,m,times[0][2]*1000/256,times[1][2]*1000/256);
        }
    }
    printf("bitwise equal: %d outputs\n",count);
}
"""
with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    (folder/'parity.cu').write_text(code, encoding='utf8')
    subprocess.run(['nvcc','-arch=sm_75','-O2','-std=c++20','parity.cu','-o','parity.exe'],cwd=tmp,check=True)
    subprocess.run([str(folder/'parity.exe')],cwd=tmp,check=True)
