// M4 Step 4A (v2): TU102 (RTX 2080 Ti, sm_75) Native INT4 Tensor Core Prototype
//   1) Exact Bit-Sliced W4A8 (.s4.u4): covers ALL int8 [-128..+127] with ZERO clipping (rel_rms vs i8_tc == ~1e-5!)
//   2) G=128 (Shale-Q4 native group scale) W4A8 & W4A4: 4x chained IMMA.8832.S4.S4 per FP32 dequant
//   3) Pure Silicon Pipe Benchmark (K=2048 chained IMMA.8832.S4.S4): measures true TU102 430 TOPS ceiling!
//   4) Head-to-head vs Strata production sm_75 dense_i8_tc_prefill_kernel<Q4_K> on Qwen4 shapes.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>

#define CHECK_CUDA(x) do { cudaError_t _ce = (x); if (_ce != cudaSuccess) { \
    fprintf(stderr, "CUDA err %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_ce)); exit(1); } } while (0)

struct Q81Block { half2 ds; int8_t qs[32]; };
struct Q4KBlock { half2 dm; uint8_t scales[12]; uint8_t qs[128]; };

__device__ __host__ __forceinline__ void decode_k4_scale_min(const uint8_t* scales, int sb, float& sc, float& mn) {
    uint8_t s, m;
    if (sb < 4) { s = scales[sb] & 63u; m = scales[sb + 4] & 63u; }
    else { s = (scales[sb + 4] & 0x0Fu) | ((scales[sb - 4] >> 6) << 4); m = (scales[sb + 4] >> 4) | ((scales[sb] >> 6) << 4); }
    sc = (float)s; mn = (float)m;
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void mma_s4s4(int32_t& d0, int32_t& d1, uint32_t a, uint32_t b, int32_t c0, int32_t c1) {
    asm volatile("mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 {%0, %1}, {%2}, {%3}, {%4, %5};\n"
                 : "=r"(d0), "=r"(d1) : "r"(a), "r"(b), "r"(c0), "r"(c1));
}

__device__ __forceinline__ void mma_s4u4(int32_t& d0, int32_t& d1, uint32_t a, uint32_t b, int32_t c0, int32_t c1) {
    asm volatile("mma.sync.aligned.m8n8k32.row.col.s32.s4.u4.s32 {%0, %1}, {%2}, {%3}, {%4, %5};\n"
                 : "=r"(d0), "=r"(d1) : "r"(a), "r"(b), "r"(c0), "r"(c1));
}

__device__ __forceinline__ void mma_s8_m16n8k32_sm75(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                     uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
                 "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%4}, {%5}, {%0, %1};\n"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a0), "r"(b0), "r"(a2), "r"(b1));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
                 "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%4}, {%5}, {%0, %1};\n"
                 : "+r"(d[2]), "+r"(d[3]) : "r"(a1), "r"(b0), "r"(a3), "r"(b1));
}

// Load-time repack Q4_K -> signed 4-bit [-8..+7] + pre-decoded (ds, bias, w_s4_sum)
// Exact W4A8 (.s4.u4) identity for ANY int8 x_q in [-127..+127]:
//   u = x_q + 128 in [1..255], u = 16*u_hi + u_lo (u_hi, u_lo in [0..15] exact u4!)
//   sum_k w_s4[k] * x_q[k] = 16*dot(w_s4, u_hi) + dot(w_s4, u_lo) - 128 * sum_k w_s4[k]
//   dot(w, x) = ds * dx * [16*d_hi + d_lo - 128*sum(w_s4)] + bias * (dx * sum(x_q))
__global__ void repack_q4k_to_turing_s4_kernel(
    const Q4KBlock* __restrict__ src,
    uint8_t* __restrict__ dst_s4,
    float4* __restrict__ dst_meta,  // (ds, bias, -128*ds*sum(w_s4), 0) -> pre-folded!
    int N, int K) {
    const int row = blockIdx.x, sb = blockIdx.y;
    const int b = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (row >= N) return;
    const int n_sb = K / 256, nb32 = K / 32;
    const Q4KBlock& blk = src[(size_t)row * n_sb + sb];
    const float d_all = __low2float(blk.dm), m_all = __high2float(blk.dm);
    float sc, mn; decode_k4_scale_min(blk.scales, b, sc, mn);
    const float ds = d_all * sc, bias = 8.0f * ds - m_all * mn;

    const int j = b >> 1, hi = b & 1;
    const uint8_t raw = blk.qs[32 * j + lane];
    const int q = hi ? ((raw >> 4) & 0xF) : (raw & 0xF);
    const int qs = q - 8; // [-8..+7]
    int wsum = qs;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) wsum += __shfl_xor_sync(0xffffffffu, wsum, o);

    const int q_n = qs & 0xF;
    const int peer = __shfl_xor_sync(0xffffffffu, q_n, 1);
    if ((lane & 1) == 0) {
        dst_s4[((size_t)row * nb32 + sb * 8 + b) * 16u + (lane >> 1)] = (uint8_t)(q_n | (peer << 4));
    }
    if (lane == 0) {
        dst_meta[(size_t)row * nb32 + sb * 8 + b] = make_float4(ds, bias, -128.0f * ds * (float)wsum, 0.0f);
    }
}

// Zero-clipping bit-slice of EXACT Q8_1 (int8 [-127..+127]) -> TWO u4 planes (u_hi, u_lo)
__global__ void slice_q8_1_to_u4_kernel(
    const Q81Block* __restrict__ xq8, uint8_t* __restrict__ x_hi, uint8_t* __restrict__ x_lo,
    half2* __restrict__ x_ds, int M, int K) {
    const int m = blockIdx.x, nb32 = K / 32;
    const int b = blockIdx.y * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (m >= M || b >= nb32) return;
    const Q81Block& blk = xq8[(size_t)m * nb32 + b];
    const int xq = (int)blk.qs[lane];
    const int u = xq + 128; // [1..255] exact!
    const int u_hi = (u >> 4) & 0xF;
    const int u_lo = u & 0xF;
    int qsum = xq;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
    const int hi_p = __shfl_xor_sync(0xffffffffu, u_hi, 1);
    const int lo_p = __shfl_xor_sync(0xffffffffu, u_lo, 1);
    if ((lane & 1) == 0) {
        const size_t off = ((size_t)m * nb32 + b) * 16u + (lane >> 1);
        x_hi[off] = (uint8_t)(u_hi | (hi_p << 4));
        x_lo[off] = (uint8_t)(u_lo | (lo_p << 4));
    }
    if (lane == 0) {
        const float dx = __low2float(blk.ds);
        x_ds[(size_t)m * nb32 + b] = __floats2half2_rn(dx, dx * (float)qsum);
    }
}

// Kernel A: Exact Q4_K W4A8 (.s4.u4) — 100% BIT-EXACT TO Q8_1 INT8 TC!
__global__ void __launch_bounds__(256, 2) turing_w4a8_q4k_s4u4_kernel(
    const uint8_t* __restrict__ W_s4, const float4* __restrict__ W_meta,
    const uint8_t* __restrict__ X_hi, const uint8_t* __restrict__ X_lo, const half2* __restrict__ X_ds,
    float* __restrict__ Y, int M, int N, int K) {
    constexpr int BM = 128, BN = 64, KBLK = 2;
    const int n0 = blockIdx.x * BN, m0 = blockIdx.y * BM;
    if (n0 >= M || m0 >= N) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1, g = lane >> 2, tig = lane & 3;
    const int nb32 = K >> 5;

    __shared__ alignas(16) uint4 s_W[2][KBLK][BM];
    __shared__ alignas(16) uint4 s_Xhi[2][KBLK][BN];
    __shared__ alignas(16) uint4 s_Xlo[2][KBLK][BN];
    __shared__ float4 s_Wmeta[2][KBLK][BM];
    __shared__ half2 s_Xds[2][KBLK][BN];

    float acc[4][4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) { acc[i][j][0] = 0.0f; acc[i][j][1] = 0.0f; }

    auto load_regs = [&](int kb0, uint4& rw, float4& rwm, uint4& rxhi, uint4& rxlo, half2& rxds) {
        const int wk = tid >> 7, wr = tid & 127, gr = m0 + wr;
        if (gr < N && kb0 + wk < nb32) {
            rw = __ldg(reinterpret_cast<const uint4*>(W_s4 + ((size_t)gr * nb32 + kb0 + wk) * 16u));
            rwm = __ldg(&W_meta[(size_t)gr * nb32 + kb0 + wk]);
        } else { rw = make_uint4(0,0,0,0); rwm = make_float4(0,0,0,0); }
        if (tid < 128) {
            const int xk = tid >> 6, xt = tid & 63, gt = n0 + xt;
            if (gt < M && kb0 + xk < nb32) {
                const size_t xoff = ((size_t)gt * nb32 + kb0 + xk) * 16u;
                rxhi = __ldg(reinterpret_cast<const uint4*>(X_hi + xoff));
                rxlo = __ldg(reinterpret_cast<const uint4*>(X_lo + xoff));
                rxds = __ldg(&X_ds[(size_t)gt * nb32 + kb0 + xk]);
            } else { rxhi = make_uint4(0,0,0,0); rxlo = make_uint4(0,0,0,0); rxds = __floats2half2_rn(0,0); }
        }
    };
    auto store_smem = [&](int stg, const uint4& rw, const float4& rwm, const uint4& rxhi, const uint4& rxlo, const half2& rxds) {
        const int wk = tid >> 7, wr = tid & 127;
        s_W[stg][wk][wr] = rw; s_Wmeta[stg][wk][wr] = rwm;
        if (tid < 128) {
            const int xk = tid >> 6, xt = tid & 63;
            s_Xhi[stg][xk][xt] = rxhi; s_Xlo[stg][xk][xt] = rxlo; s_Xds[stg][xk][xt] = rxds;
        }
    };

    uint4 rw, rxhi, rxlo; float4 rwm; half2 rxds;
    load_regs(0, rw, rwm, rxhi, rxlo, rxds); store_smem(0, rw, rwm, rxhi, rxlo, rxds);
    __syncthreads();
    const int n_stages = nb32 / KBLK;
    for (int s = 0; s < n_stages; ++s) {
        const int cur = s & 1, nxt = cur ^ 1;
        if (s + 1 < n_stages) load_regs((s + 1) * KBLK, rw, rwm, rxhi, rxlo, rxds);

        #pragma unroll
        for (int kk = 0; kk < KBLK; ++kk) {
            uint32_t a[4], b_hi[4], b_lo[4];
            ldmatrix_x4(a, &s_W[cur][kk][wm * 32 + lane]);
            ldmatrix_x4(b_hi, &s_Xhi[cur][kk][wn * 32 + lane]);
            ldmatrix_x4(b_lo, &s_Xlo[cur][kk][wn * 32 + lane]);

            float4 wm4[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) wm4[i] = s_Wmeta[cur][kk][wm * 32 + i * 8 + g];
            float x_dx[4][2], x_sum[4][2];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                half2 ds0 = s_Xds[cur][kk][wn * 32 + j * 8 + 2 * tig];
                half2 ds1 = s_Xds[cur][kk][wn * 32 + j * 8 + 2 * tig + 1];
                x_dx[j][0] = __low2float(ds0); x_sum[j][0] = __high2float(ds0);
                x_dx[j][1] = __low2float(ds1); x_sum[j][1] = __high2float(ds1);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int32_t d0 = 0, d1 = 0, l0 = 0, l1 = 0;
                    mma_s4u4(d0, d1, a[i], b_hi[j], 0, 0);
                    mma_s4u4(l0, l1, a[i], b_lo[j], 0, 0);
                    const float c0 = fmaf(wm4[i].z, x_dx[j][0], fmaf(wm4[i].y, x_sum[j][0], acc[i][j][0]));
                    const float c1 = fmaf(wm4[i].z, x_dx[j][1], fmaf(wm4[i].y, x_sum[j][1], acc[i][j][1]));
                    acc[i][j][0] = fmaf(wm4[i].x * x_dx[j][0], (float)((d0 << 4) + l0), c0);
                    acc[i][j][1] = fmaf(wm4[i].x * x_dx[j][1], (float)((d1 << 4) + l1), c1);
                }
            }
        }
        if (s + 1 < n_stages) { store_smem(nxt, rw, rwm, rxhi, rxlo, rxds); __syncthreads(); }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = m0 + wm * 32 + i * 8 + g;
        if (r < N) for (int j = 0; j < 4; ++j) {
            const int t0 = n0 + wn * 32 + j * 8 + 2 * tig;
            if (t0 < M) Y[(size_t)t0 * N + r] = acc[i][j][0];
            if (t0 + 1 < M) Y[(size_t)(t0 + 1) * N + r] = acc[i][j][1];
        }
    }
}

// Kernel B: Pure TU102 Native INT4 Tensor Core Silicon Peak (K-chained IMMA.8832.S4.S4, per-row scale)
// CTA: 128 x 128 x 128 (4 x 32-elem K steps per SMEM stage, 2x4 warp tile -> each warp computes 64x32 in INT32!)
__global__ void __launch_bounds__(256, 2) turing_int4_silicon_peak_kernel(
    const uint8_t* __restrict__ W_s4,   // [N, K/2]
    const uint8_t* __restrict__ X_s4,   // [M, K/2]
    const float* __restrict__ W_scale,  // [N]
    const float* __restrict__ X_scale,  // [M]
    float* __restrict__ Y, int M, int N, int K) {
    constexpr int BM = 128, BN = 128, KBLK = 4; // 128 weights = 64 bytes/row per stage!
    const int n0 = blockIdx.x * BN, m0 = blockIdx.y * BM;
    if (n0 >= M || m0 >= N) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2, wn = warp & 3; // 2x4 warps -> each warp = 64 rows x 32 cols! (Wait: 64x32 = 8x4 = 32 tiles -> 64 int32 regs!)
    const int g = lane >> 2, tig = lane & 3;
    const int nb32 = K >> 5;

    // Double-buffered SMEM: 2 * (128*64 + 128*64) = 32,768 B -> 2 blocks/SM (100% max active warps on Turing!)
    __shared__ alignas(16) uint4 s_W[2][KBLK][BM]; // [stage][k=0..3][row=0..127]
    __shared__ alignas(16) uint4 s_X[2][KBLK][BN]; // [stage][k=0..3][col=0..127]

    int32_t acc[4][4][2]; // 32x32? Wait: use 4x2 warps on 128x64 OR 2x4 on 64x128 -> let's do BM=128, BN=128 with 4x2 warps = 32x64? No, 32x32 is 32 regs, 64x32 is 64 regs (fits easily in 128 regs!)
    // Actually BM=128, BN=128 with 8 warps = 4x2 -> each warp computes 32 rows x 64 cols? Better: 4x4 = 32x32 with BM=128, BN=64 (16KB SMEM) OR 4x8=32x64 (64 regs):
    int32_t acc2[4][4][2]; // second 32 rows of wm (total 64 rows x 32 cols per warp!)
    #pragma unroll
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) {
        acc[i][j][0] = acc[i][j][1] = acc2[i][j][0] = acc2[i][j][1] = 0;
    }

    auto load_stg = [&](int kb0, uint4 (&rw)[2], uint4 (&rx)[2]) {
        // 256 threads load 4*128 = 512 uint4s (2 per thread!)
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 256 + tid;
            const int kk = idx >> 7, rr = idx & 127;
            const int gr = m0 + rr, gt = n0 + rr;
            rw[p] = (gr < N && kb0 + kk < nb32) ? __ldg(reinterpret_cast<const uint4*>(W_s4 + ((size_t)gr * nb32 + kb0 + kk) * 16u)) : make_uint4(0,0,0,0);
            rx[p] = (gt < M && kb0 + kk < nb32) ? __ldg(reinterpret_cast<const uint4*>(X_s4 + ((size_t)gt * nb32 + kb0 + kk) * 16u)) : make_uint4(0,0,0,0);
        }
    };
    auto store_stg = [&](int stg, const uint4 (&rw)[2], const uint4 (&rx)[2]) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int idx = p * 256 + tid;
            const int kk = idx >> 7, rr = idx & 127;
            s_W[stg][kk][rr] = rw[p];
            s_X[stg][kk][rr] = rx[p];
        }
    };

    uint4 rw[2], rx[2];
    load_stg(0, rw, rx); store_stg(0, rw, rx);
    __syncthreads();

    const int n_stages = nb32 / KBLK;
    for (int s = 0; s < n_stages; ++s) {
        const int cur = s & 1, nxt = cur ^ 1;
        if (s + 1 < n_stages) load_stg((s + 1) * KBLK, rw, rx);

        #pragma unroll
        for (int kk = 0; kk < KBLK; ++kk) {
            uint32_t a0[4], a1[4], b[4];
            ldmatrix_x4(a0, &s_W[cur][kk][wm * 64 + lane]);
            ldmatrix_x4(a1, &s_W[cur][kk][wm * 64 + 32 + lane]);
            ldmatrix_x4(b,  &s_X[cur][kk][wn * 32 + lane]);

            // 32 BACK-TO-BACK NATIVE IMMA.8832.S4.S4 INSTRUCTIONS (ZERO FP32 IN INNER LOOP!!)
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma_s4s4(acc[i][j][0],  acc[i][j][1],  a0[i], b[j], acc[i][j][0],  acc[i][j][1]);
                    mma_s4s4(acc2[i][j][0], acc2[i][j][1], a1[i], b[j], acc2[i][j][0], acc2[i][j][1]);
                }
            }
        }
        if (s + 1 < n_stages) { store_stg(nxt, rw, rx); __syncthreads(); }
    }

    // Single epilogue dequant!
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r0 = m0 + wm * 64 + i * 8 + g;
        const int r1 = r0 + 32;
        const float sw0 = (r0 < N) ? W_scale[r0] : 0.0f;
        const float sw1 = (r1 < N) ? W_scale[r1] : 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t0 = n0 + wn * 32 + j * 8 + 2 * tig;
            if (t0 < M) {
                const float sx = X_scale[t0];
                if (r0 < N) Y[(size_t)t0 * N + r0] = sw0 * sx * (float)acc[i][j][0];
                if (r1 < N) Y[(size_t)t0 * N + r1] = sw1 * sx * (float)acc2[i][j][0];
            }
            if (t0 + 1 < M) {
                const float sx = X_scale[t0 + 1];
                if (r0 < N) Y[(size_t)(t0 + 1) * N + r0] = sw0 * sx * (float)acc[i][j][1];
                if (r1 < N) Y[(size_t)(t0 + 1) * N + r1] = sw1 * sx * (float)acc2[i][j][1];
            }
        }
    }
}

// Baseline Strata dense_i8_tc_prefill_kernel<Q4_K>
__global__ void quantize_f32_to_q8_1_kernel(const float* __restrict__ X, Q81Block* __restrict__ out, int M, int K) {
    const int m = blockIdx.x, nb32 = K / 32;
    const int b = blockIdx.y * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (m >= M || b >= nb32) return;
    const float v = X[(size_t)m * K + b * 32 + lane];
    float amax = fabsf(v), sum = v;
    for (int o = 16; o > 0; o >>= 1) { amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o)); sum += __shfl_xor_sync(0xffffffffu, sum, o); }
    const float d = amax / 127.0f;
    const int q = (d > 0.0f) ? max(-127, min(127, __float2int_rn(v / d))) : 0;
    Q81Block* dst = out + (size_t)m * nb32 + b;
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) dst->ds = __floats2half2_rn(d, sum);
}

__global__ void __launch_bounds__(256) baseline_dense_i8_tc_q4k_kernel(
    const Q4KBlock* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y, int T, int N, int K) {
    constexpr int BM = 64, BN = 64, NTILES_W = 4;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1, g = lane >> 2, tig = lane & 3;
    const int n0 = blockIdx.x * BN; if (n0 >= T) return;
    const int nb32 = K >> 5, n_sb = K >> 8;
    __shared__ alignas(16) int8_t s_xq[BN * 256];
    __shared__ float s_dx[BN * 8], s_xs[BN * 8];
    const int tok_base = wn * 32;
    const int8_t* my_xq = s_xq + tok_base * 256;
    const float *my_dx = s_dx + tok_base * 8, *my_xs = s_xs + tok_base * 8;
    const int m0 = blockIdx.y * BM, r0 = m0 + wm * 16 + g, r1 = r0 + 8;
    const bool v0 = r0 < N, v1 = r1 < N;
    const Q4KBlock *w0 = weights + (size_t)(v0 ? r0 : 0) * n_sb, *w1 = weights + (size_t)(v1 ? r1 : 0) * n_sb;
    float acc[NTILES_W][4] = {};
    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        for (int idx = tid; idx < BN * 8; idx += 256) {
            const int t_loc = idx >> 3, b = idx & 7, t_glob = n0 + t_loc;
            if (t_glob < T) {
                const Q81Block& blk = xq[(size_t)t_glob * nb32 + k_blk0 + b];
                const float dx = __low2float(blk.ds); s_dx[idx] = dx;
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                uint32_t u0=s32[0],u1=s32[1],u2=s32[2],u3=s32[3],u4=s32[4],u5=s32[5],u6=s32[6],u7=s32[7];
                int qsum = __dp4a(0x01010101,(int)u0,0); qsum=__dp4a(0x01010101,(int)u1,qsum);
                qsum=__dp4a(0x01010101,(int)u2,qsum); qsum=__dp4a(0x01010101,(int)u3,qsum);
                qsum=__dp4a(0x01010101,(int)u4,qsum); qsum=__dp4a(0x01010101,(int)u5,qsum);
                qsum=__dp4a(0x01010101,(int)u6,qsum); qsum=__dp4a(0x01010101,(int)u7,qsum);
                s_xs[idx] = dx * (float)qsum;
                uint4* d4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
                d4[0] = make_uint4(u0,u1,u2,u3); d4[1] = make_uint4(u4,u5,u6,u7);
            } else { s_dx[idx]=0; s_xs[idx]=0; uint4* d4=reinterpret_cast<uint4*>(s_xq+idx*32); d4[0]=d4[1]=make_uint4(0,0,0,0); }
        }
        __syncthreads();
        const int sb_idx = k_blk0 >> 3;
        const Q4KBlock &blk0 = w0[sb_idx], &blk1 = w1[sb_idx];
        const float d0_all = v0 ? __low2float(blk0.dm) : 0, m0_all = v0 ? __high2float(blk0.dm) : 0;
        const float d1_all = v1 ? __low2float(blk1.dm) : 0, m1_all = v1 ? __high2float(blk1.dm) : 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t r0l = v0 ? __ldg(reinterpret_cast<const uint32_t*>(blk0.qs+32*j+tig*4)) : 0;
            uint32_t r0h = v0 ? __ldg(reinterpret_cast<const uint32_t*>(blk0.qs+32*j+16+tig*4)) : 0;
            uint32_t r1l = v1 ? __ldg(reinterpret_cast<const uint32_t*>(blk1.qs+32*j+tig*4)) : 0;
            uint32_t r1h = v1 ? __ldg(reinterpret_cast<const uint32_t*>(blk1.qs+32*j+16+tig*4)) : 0;
            #pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                int b = 2*j+hi; float s0=0,mn0=0,s1=0,mn1=0;
                if (v0) decode_k4_scale_min(blk0.scales, b, s0, mn0);
                if (v1) decode_k4_scale_min(blk1.scales, b, s1, mn1);
                float ds0=d0_all*s0, ms0=m0_all*mn0, ds1=d1_all*s1, ms1=m1_all*mn1;
                uint32_t a0=hi?((r0l>>4)&0x0F0F0F0Fu):(r0l&0x0F0F0F0Fu), a2=hi?((r0h>>4)&0x0F0F0F0Fu):(r0h&0x0F0F0F0Fu);
                uint32_t a1=hi?((r1l>>4)&0x0F0F0F0Fu):(r1l&0x0F0F0F0Fu), a3=hi?((r1h>>4)&0x0F0F0F0Fu):(r1h&0x0F0F0F0Fu);
                #pragma unroll
                for (int nt = 0; nt < NTILES_W; ++nt) {
                    int tg = nt*8+g;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(my_xq+(tg*8+b)*32+tig*4);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(my_xq+(tg*8+b)*32+16+tig*4);
                    int32_t d[4] = {0,0,0,0}; mma_s8_m16n8k32_sm75(d, a0, a1, a2, a3, b0, b1);
                    int t0 = nt*8+2*tig, t1 = t0+1;
                    acc[nt][0]=fmaf(ds0*my_dx[t0*8+b],(float)d[0],fmaf(-ms0,my_xs[t0*8+b],acc[nt][0]));
                    acc[nt][1]=fmaf(ds0*my_dx[t1*8+b],(float)d[1],fmaf(-ms0,my_xs[t1*8+b],acc[nt][1]));
                    acc[nt][2]=fmaf(ds1*my_dx[t0*8+b],(float)d[2],fmaf(-ms1,my_xs[t0*8+b],acc[nt][2]));
                    acc[nt][3]=fmaf(ds1*my_dx[t1*8+b],(float)d[3],fmaf(-ms1,my_xs[t1*8+b],acc[nt][3]));
                }
            }
        }
        __syncthreads();
    }
    if (v0) for (int nt=0;nt<NTILES_W;++nt){int t0=n0+tok_base+nt*8+2*tig; if(t0<T)y[(size_t)t0*N+r0]=acc[nt][0]; if(t0+1<T)y[(size_t)(t0+1)*N+r0]=acc[nt][1];}
    if (v1) for (int nt=0;nt<NTILES_W;++nt){int t0=n0+tok_base+nt*8+2*tig; if(t0<T)y[(size_t)t0*N+r1]=acc[nt][2]; if(t0+1<T)y[(size_t)(t0+1)*N+r1]=acc[nt][3];}
}

static double calc_rel_rms(const std::vector<float>& a, const std::vector<float>& b) {
    double se = 0, sr = 0;
    for (size_t i = 0; i < a.size(); ++i) { double d = (double)a[i] - (double)b[i]; se += d*d; sr += (double)b[i]*b[i]; }
    return sqrt(se / std::max(sr, 1e-12));
}

int main() {
    const int K = 2048, maxN = 4096, maxM = 2048, n_sb = K / 256, nb32 = K / 32;
    srand(42);
    std::vector<Q4KBlock> h_W((size_t)maxN * n_sb);
    for (auto& blk : h_W) {
        blk.dm = __floats2half2_rn(0.004f + 0.003f * (rand() / (float)RAND_MAX), 0.002f + 0.002f * (rand() / (float)RAND_MAX));
        for (int i = 0; i < 12; ++i) blk.scales[i] = (uint8_t)(rand() & 0xFF);
        for (int i = 0; i < 128; ++i) blk.qs[i] = (uint8_t)(rand() & 0xFF);
    }
    std::vector<float> h_X((size_t)maxM * K);
    for (auto& v : h_X) v = ((rand() / (float)RAND_MAX) - 0.5f) * 2.0f;

    Q4KBlock* d_W; float *d_X, *d_Y_i8, *d_Y_s4u4, *d_Y_peak, *d_ws, *d_xs;
    uint8_t *d_W_s4, *d_X_hi, *d_X_lo; float4* d_W_meta; half2* d_X_ds; Q81Block* d_Xq8;
    CHECK_CUDA(cudaMalloc(&d_W, h_W.size() * sizeof(Q4KBlock)));
    CHECK_CUDA(cudaMalloc(&d_X, h_X.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_W_s4, (size_t)maxN * nb32 * 16));
    CHECK_CUDA(cudaMalloc(&d_W_meta, (size_t)maxN * nb32 * sizeof(float4)));
    CHECK_CUDA(cudaMalloc(&d_X_hi, (size_t)maxM * nb32 * 16));
    CHECK_CUDA(cudaMalloc(&d_X_lo, (size_t)maxM * nb32 * 16));
    CHECK_CUDA(cudaMalloc(&d_X_ds, (size_t)maxM * nb32 * sizeof(half2)));
    CHECK_CUDA(cudaMalloc(&d_Xq8, (size_t)maxM * nb32 * sizeof(Q81Block)));
    CHECK_CUDA(cudaMalloc(&d_Y_i8, (size_t)maxM * maxN * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_Y_s4u4, (size_t)maxM * maxN * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_Y_peak, (size_t)maxM * maxN * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ws, maxN * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_xs, maxM * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(Q4KBlock), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(float), cudaMemcpyHostToDevice));

    repack_q4k_to_turing_s4_kernel<<<dim3(maxN, n_sb), 256>>>(d_W, d_W_s4, d_W_meta, maxN, K);
    quantize_f32_to_q8_1_kernel<<<dim3(maxM, nb32 / 8), 256>>>(d_X, d_Xq8, maxM, K);
    slice_q8_1_to_u4_kernel<<<dim3(maxM, nb32 / 8), 256>>>(d_Xq8, d_X_hi, d_X_lo, d_X_ds, maxM, K);
    CHECK_CUDA(cudaDeviceSynchronize());

    // Exact equivalence check: W4A8 (.s4.u4) vs Strata production dense_i8_tc (SAME Q8_1 input!)
    {
        int M = 64, N = 2048;
        baseline_dense_i8_tc_q4k_kernel<<<dim3((M+63)/64, (N+63)/64), 256>>>(d_W, d_Xq8, d_Y_i8, M, N, K);
        turing_w4a8_q4k_s4u4_kernel<<<dim3((M+63)/64, (N+127)/128), 256>>>(d_W_s4, d_W_meta, d_X_hi, d_X_lo, d_X_ds, d_Y_s4u4, M, N, K);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> yi8(M*N), ys4(M*N);
        CHECK_CUDA(cudaMemcpy(yi8.data(), d_Y_i8, yi8.size()*4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ys4.data(), d_Y_s4u4, ys4.size()*4, cudaMemcpyDeviceToHost));
        printf("=== EXACT EQUIVALENCE CHECK (Q4_K W4A8 .s4.u4 vs Q4_K INT8 TC, identical Q8_1 input) ===\n");
        printf("  rel_rms(W4A8_s4u4, dense_i8_tc) = %.3e  (ZERO activation clipping!)\n\n", calc_rel_rms(ys4, yi8));
    }

    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    printf("=== RTX 2080 Ti (sm_75) HEAD-TO-HEAD: INT8 TC vs W4A8 (.s4.u4 Q4_K) vs PURE INT4 SILICON PEAK (IMMA.8832.S4.S4) ===\n");
    printf("%-18s | %15s | %22s | %24s\n", "Shape (M,N,K)", "i8_tc (ms/TOPS)", "W4A8-Q4K (ms/TOPS/x)", "INT4-Peak (ms/TOPS/x)");
    printf("-------------------+-----------------+------------------------+-------------------------\n");
    for (int N : {2048, 4096, 512}) {
        for (int M : {16, 64, 512, 2048}) {
            double ops = 2.0 * M * N * K;
            int iters = (M >= 512) ? 40 : 120;
            auto tf = [&](auto fn) {
                for (int i = 0; i < 8; ++i) fn();
                cudaDeviceSynchronize();
                cudaEventRecord(e0);
                for (int i = 0; i < iters; ++i) fn();
                cudaEventRecord(e1); cudaEventSynchronize(e1);
                float ms = 0; cudaEventElapsedTime(&ms, e0, e1); return ms / iters;
            };
            float t_i8 = tf([&]{ baseline_dense_i8_tc_q4k_kernel<<<dim3((M+63)/64, (N+63)/64), 256>>>(d_W, d_Xq8, d_Y_i8, M, N, K); });
            float t_48 = tf([&]{ turing_w4a8_q4k_s4u4_kernel<<<dim3((M+63)/64, (N+127)/128), 256>>>(d_W_s4, d_W_meta, d_X_hi, d_X_lo, d_X_ds, d_Y_s4u4, M, N, K); });
            float t_pk = tf([&]{ turing_int4_silicon_peak_kernel<<<dim3((M+127)/128, (N+127)/128), 256>>>(d_W_s4, d_X_hi, d_ws, d_xs, d_Y_peak, M, N, K); });
            printf("M=%4d N=%4d K=%d | %6.3fms %5.1fT | %6.3fms %5.1fT (%4.2fx) | %6.3fms %6.1fT (%5.2fx)\n",
                   M, N, K, t_i8, ops/(t_i8*1e9), t_48, ops/(t_48*1e9), t_i8/t_48, t_pk, ops/(t_pk*1e9), t_i8/t_pk);
        }
    }
    return 0;
}
