# Shale v0.2 Reproducible Quality Audit & Profiling Suite (`benchmarks/shale_v02/`)

This directory contains the standalone, hardware-reproducible verification scripts used to audit **Shale v0.1 / v0.2** on a single modded NVIDIA RTX 2080 Ti 22GB (`sm_75`) against the pre-Commit-9 golden baseline.

## Contents

| File | Purpose |
| :--- | :--- |
| [`audit1_ppl_kld.py`](./audit1_ppl_kld.py) | Exact teacher-forced Perplexity (PPL), token-level KLD, and Top-1 agreement on a 2,048-tok mixed EN/CUDA/ZH prefill (`GDN_TURING=1`) + 512-tok continuation (`--top-probs 512 --follow`). |
| [`audit3_exam_20.py`](./audit3_exam_20.py) | 20-item objective capability exam (10 Python unit-tested algorithmic coding tasks + 10 exact-answer math/logic problems) at `temp=0`, plus 5-item sampling verification (`temp=0.7, top_p=0.9`). |
| [`audit4_niah_38k.py`](./audit4_niah_38k.py) | 39K-token cross-32K boundary Needle-in-a-Haystack (NIAH) under `--kv q8_0 --kv-resident 32768 --max-context 524288`, forcing Commit 10 Lazy KV Mirror flush + Host-RAM cold KV streaming (needles at 2K, 20K, 35K). |
| [`NSYS_SUMMARY.md`](./NSYS_SUMMARY.md) | Concise `nsys` kernel-level timing breakdown from Commit 9 → Commit 15 (`M=8` decode & 4K/16K prefill). |

## How to Run

Export paths via environment variables (no hardcoded local paths):

```bash
export SHALE_BIN=./build-shale-sm75/strata-poly
export MODEL_PATH=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf
export TOKENIZER_DIR=/path/to/qwen4/tokenizer
export DRAFT_VOCAB=/path/to/qwen4-draft-98304.bin       # optional
export MTP_SIDECAR=/path/to/qwen4-mtp-1207.gguf          # optional
export SHALE_AUDIT_OUT=./shale_audit_out                 # optional (default: ./shale_audit_out)

# Optional: compare against an older pre-C9 binary instead of same-binary switch-off fallback
# export BASELINE_BIN=/path/to/baseline/strata-poly

python3 benchmarks/shale_v02/audit1_ppl_kld.py
python3 benchmarks/shale_v02/audit3_exam_20.py
python3 benchmarks/shale_v02/audit4_niah_38k.py
```

All JSON outputs are written to `${SHALE_AUDIT_OUT}` (gitignored by default).
