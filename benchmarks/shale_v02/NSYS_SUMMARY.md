# `nsys` Kernel-Level Profiling Summary — RTX 2080 Ti (`sm_75`) Commit 9 → Commit 15

Measured on a single modded NVIDIA RTX 2080 Ti 22GB (`TU102`, 68 SM, 616 GB/s GDDR6, 320W SW power cap) + Xeon E5-2698B v3, `Qwen4-35B-A3B` (`IQ3_S`, 10,496/10,496 VRAM-resident experts) @ 524K context (`--kv q8_0 --kv-resident 32768 --max-context 524288 --lookup 3 --window 8`).

---

## 1. Decode `M=8` Steady-State Round Evolution (`nsys --cuda-graph-trace=node`)

| Milestone | Per-Round Wall | Per-Round GPU Busy | GPU Idle Gap | Launches / Round | Key Bottleneck Eliminated |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Commit 9** (Pre-Graph Baseline) | `31.67 ms` | `~25.5 ms` | **`19.6%`** | `~1,214` | Host launch storm + `28 ms` mid-decode `cudaMemGetInfo` + sync barriers |
| **Commit 10** (Whole-Trunk Graph + Lazy KV) | `27.01 ms` | `26.08 ms` | **`3.4%`** | Graph replay | Eliminated host launch & `cudaMemGetInfo` stalls (`-4.66 ms/round`) |
| **Commit 11** (2B P1+P2: INT8 TC Dense & GR) | `22.54 ms` | `21.74 ms` | `3.5%` | Graph replay | Bank-free 128-th `m8n8k16` INT8 TC + vectorized BF16 GEMV (`-4.47 ms/round`) |
| **Commit 12** (2B P3: `IQ3_S` MoE INT8 TC) | `19.78 ms` | `19.12 ms` | `3.3%` | Graph replay | `IQ3_S/XXS` grouped MoE INT8 TC + `n_out=2048` K-Split=4 (`-2.76 ms/round`) |
| **Commit 13** (M3: Exact Split-3/3 LM Head) | `~17.78 ms` *(+1207)* | `16.91 ms` *(+1207)* | `4.9%` | `26,931` *(21 rnds)* | 99.98% LM Head row rejection (`1.051 → 0.546 ms/round`, 0-ULP Stage 2) |
| **Commit 15** (`Shale v0.2` Glue + `float4`) | **`360.65 ms`** *(20 rnds)* | **`344.52 ms`** *(20 rnds)* | **`4.5%`** | **`25,889`** (`-1,042`) | `q4_gr_norm_v4` (`1.90×`), fused `route_and_group` (`-40`/rnd), `gr_down >= 3` (`-12.7 ms` total 128-tok span) |

### Commit 15 (`Shale v0.2`) Targeted Kernel Deltas (`code_fix128` + 1207 MTP, 128 tokens)
| Kernel Family | Commit 13 (`21` rnds) | Commit 15 (`20` rnds) | Improvement |
| :--- | ---: | ---: | :--- |
| `q4_gr_norm` (`q4_gr_norm_v4_sm75`, 0-ULP) | `13.46 ms` (`0.641 ms/r`) | **`6.73 ms` (`0.337 ms/r`)** | **`1.90×` faster (`-6.73 ms`)** |
| `q4_gr_down_q8` (`tc_splitk >= 3`) | `16.81 ms` (`0.801 ms/r`) | **`14.50 ms` (`0.725 ms/r`)** | **`-9.5%` (`-2.31 ms`)** |
| `route + ids_group` (`route_and_group_sm75`, 0-ULP) | `7.50 ms` (`1,742` calls) | **`6.33 ms` (`864` calls)** | **`-878` launches (`-1.17 ms`)** |
| `q4_moe_combine_gr_write` (`v4`, 0-ULP) | `4.08 ms` (`0.194 ms/r`) | **`3.84 ms` (`0.192 ms/r`)** | `-0.24 ms` (128-bit `float4` LDG/STG) |

---

## 2. Prefill 4K / 16K Evolution (`nsys` + Power Telemetry)

| Milestone | 4K Prefill (`code4k`) | 16K Prefill (`code16k`) | Active Power (`clocks.sm >= 1500`) | Core Breakthrough |
| :--- | :---: | :---: | :---: | :--- |
| **Commit 8** | `~1,567 tok/s` | — | — | Pre-GDN TC baseline |
| **Commit 9** (`GDN_TURING=1`) | `2,375.5 tok/s` | `2,369.1 tok/s` | `~270–310 W` | `sm_75` FP16 dual-`m16n8k8` GDN (`2.95×` GDN kernel speedup) |
| **Commit 14** (`STRATA_PF_SM75_COMPACT=1`) | **`2,472.5` med / `2,523.3` pk** (`+6.04%`) | **`2,543.9` med / `2,552.9` pk** (`+5.82%`) | **`320 W` SW cap** (`1890–1935 MHz`) | Fixed `+640 B` SMEM overflow (`66,176 → 64,640 B`), `Q5_K` **`1.45×–1.49×`**, `Q4_K` **`1.25×–1.33×`**, 0-ULP |
