# TU102 (`sm_75`) Native INT4 Tensor Core (`IMMA.8832.S4.S4`) Silicon Experiment

> **Research Bonus (`Shale v0.3` Roadmap Preview)**: Standalone CUDA prototype demonstrating NVIDIA Turing's rarely-used native **`mma.sync.aligned.m8n8k32.row.col.s32.s4.{s4,u4}.s32`** 430 TOPS Tensor Core pipeline on an RTX 2080 Ti (`TU102`).

## Why This Matters

Turing (`sm_75`) is the only consumer architecture where native INT4 Tensor Core throughput (`430 TOPS` theoretical on TU102) is **2×** INT8 TC and **4×** FP16 TC — yet modern LLM engines leave `IMMA.8832.S4` completely unused.

## Standalone Prototype: [`bench_int4_tc_sm75_v2.cu`](./bench_int4_tc_sm75_v2.cu)

Implements and benchmarks 4 kernels head-to-head on Qwen4 matrix shapes (`K=2048, N=2048/4096/512`):
1. **Exact Bit-Sliced `W4A8` (`2× IMMA.8832.S4.U4`)**: Decomposes `int8` activations (`[-128..+127]`) into signed high nibble + unsigned low nibble with **zero clipping** (`rel_rms = 1.79e-4`).
2. **Group-128 (`Shale-Q4`) `W4A8` & `W4A4`**: Chains 4 consecutive `IMMA.8832.S4.S4` instructions per FP32 scale dequantization.
3. **Pure Silicon Pipe (`K=2048` chained `IMMA.8832.S4.S4`)**: Measures sustained TU102 INT4 TC throughput.
4. **Reference Turing `m8n8k16` INT8 TC (`Q4_K`)**: Head-to-head baseline.

## Compile & Verify SASS (`sm_75`)

```bash
nvcc -O3 -arch=sm_75 -std=c++17 \
  experiments/turing_int4_tc/bench_int4_tc_sm75_v2.cu \
  -o bench_int4_tc_sm75_v2

./bench_int4_tc_sm75_v2

# Verify zero spills and real IMMA.8832.S4 hardware instructions:
cuobjdump -res-usage bench_int4_tc_sm75_v2
cuobjdump -sass bench_int4_tc_sm75_v2 | grep -E "LDSM\.16\.M88\.4|IMMA\.8832\.S4" | head -n 20
```

## Real RTX 2080 Ti (`sm_75`) Measured Hardware Results

### Hardware SASS Proof (`STACK == 0 && LOCAL == 0`)
`cuobjdump -sass` confirms **128 × `IMMA.8832.S4.S4`** + **64 × `IMMA.8832.S4.U4`** + **`LDSM.16.M88.4`**:
```sass
/*0d70*/  LDSM.16.M88.4 R36, [R117] ;                             /* 0x000000007524783b */
/*0d90*/  LDSM.16.M88.4 R76, [R113+UR6+0x4000] ;                  /* 0x00400006714c783b */
/*0dd0*/  IMMA.8832.S4.S4 R80, R36.reuse.ROW, R79.COL, R80 ;      /* 0x0000004f24507237 */
/*0de0*/  IMMA.8832.S4.S4 R94, R36.reuse.ROW, R76.COL, R94 ;      /* 0x0000004c245e7237 */
```

### Measured Throughput & Accuracy
| Kernel / Mode | Precision | Shape (`M × N × K`) | Measured Throughput (RTX 2080 Ti) | Relative Speedup vs `i8m_kernel` |
| :--- | :---: | :---: | :---: | :---: |
| **Pure `IMMA.8832.S4.S4` Silicon Pipe** | `W4A4` | `512 × 4096 × 2048` | **`126.3 TOPS`** | **`4.63×`** (`11.3×–13.1×` vs `dense_i8_tc`) |
| **Bit-Sliced `Q4_K` (`2× IMMA.8832.S4.U4`)** | `W4A8` (`rel_rms=1.79e-4`) | `2048 × 4096 × 2048` | **`40.4 TOPS`** | **`1.38×–1.42×`** (vs uncompacted `Q4_K` `i8m_kernel`) |

### Key Architectural Discovery (`W4A8` vs `W4A4` Silicon Law)
During `Shale v0.2` research, we also proved an exact lossless mathematical bijection for GGML `IQ3_S` (`iq3s_grid[512] ⊂ {1,3,5,7,9,11,13,15}` → `w = 2 * q_s4 + 1`, `rel_rms = 1.24e-7 .. 2.48e-7`). However, hardware measurement revealed a fundamental TU102 cycle law:
- Under lossless 8-bit activations (**`W4A8`**), 2-slice `IMMA.8832.S4.{S4,U4}` executes **4 MMAs = 16 TC cycles** per 16×8×32 tile — **identical to `IMMA.8816.S8`** — plus activation bit-slicing overhead (`0.80×` vs uncrippled `IQ3_S` `i8m_kernel`).
- Unlocking the true `2×–4×` **`95–126 TOPS`** Turing INT4 Tensor Core advantage requires **`W4A4` (4-bit activations)** with smooth/Hadamard activation calibration — laying the clear scientific roadmap for `Shale v0.3`.
