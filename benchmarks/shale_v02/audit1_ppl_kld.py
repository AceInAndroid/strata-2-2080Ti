#!/usr/bin/env python3
"""Audit 1: Exact Teacher-Forced PPL, Token-Level KLD, and Top-1 Agreement
using strata-poly's native --top-probs + --follow flags (zero binary changes).
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "terminal"))
from serve.server import load_tokenizer

OUT_DIR = Path(os.environ.get("SHALE_AUDIT_OUT", "./shale_audit_out"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
SCRATCH = OUT_DIR

TOK_DIR = Path(os.environ.get("TOKENIZER_DIR", "./tokenizer"))
MODEL = os.environ.get("MODEL_PATH", "/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf")
DRAFT_VOCAB = os.environ.get("DRAFT_VOCAB", "")
MTP_SIDECAR = os.environ.get("MTP_SIDECAR", "")
SHALE_BIN = os.environ.get("SHALE_BIN", str(REPO_ROOT / "build-shale-sm75" / "strata-poly"))
BASELINE_BIN = os.environ.get("BASELINE_BIN", SHALE_BIN)

BASE_ARGS = [
    "--model", MODEL,
    "--kv", "q8_0",
    "--kv-resident", "32768",
    "--max-context", "524288",
    "--prompt-batch", "2048",
    "--lookup", "3",
    "--window", "8",
    "--vram-pool",
    "--expert-swaps", "0",
    "--cpu-share", "0",
    "--temperature", "0",
    "--seed", "0",
] + (["--draft-vocab-file", DRAFT_VOCAB] if DRAFT_VOCAB else [])

def build_mixed_corpus():
    """Construct a ~2,600-token mixed corpus:
    - First 2,048 tokens (prefill): triggers full GDN_TURING=1 2048-token chunked TC prefill
    - Next 512 tokens (follow): mixed English tech prose + CUDA/C++ code + Chinese technical text
    """
    en_doc = (REPO_ROOT / "README.md").read_text(errors="ignore")[:3000]
    cuda_code = (REPO_ROOT / "engine/src/kernels/cuda/lmhead_prune_sm75.cu").read_text(errors="ignore")
    zh_doc = (REPO_ROOT / "README_ZH.md").read_text(errors="ignore")

    # Prefill chunk (~2048+ tokens): mix of all 3 domains
    prefill_text = (
        "=== Technical Overview (English) ===\n"
        + en_doc[:2400]
        + "\n\n=== CUDA Kernel Source ===\n"
        + cuda_code[:3600]
        + "\n\n=== 中文架构分析 ===\n"
        + zh_doc[:2600]
    )
    # Continuation chunk (~600+ tokens): balanced 3-way mix (English + CUDA/Python + Chinese)
    follow_text = (
        "\n\n### Memory Bandwidth Analysis\n"
        "On Turing sm_75 GPUs with 616 GB/s peak GDDR6 bandwidth and 68 SMs, small-batch autoregressive "
        "decoding is strictly memory-bandwidth bound. Every speculative verification step of width M=8 "
        "reads the shared dense projections, the active routed MoE experts, and the full output vocabulary "
        "projection. By tiling activations in registers and keeping register pressure below 64 registers per "
        "thread with zero local stack spills, sustained DRAM bandwidth increases from 29% to over 60% of peak.\n\n"
        "```cpp\n"
        "template <int M>\n"
        "__device__ __forceinline__ void accumulate_q6k_tile(\n"
        "    const uint8_t* __restrict__ ql, const uint8_t* __restrict__ qh,\n"
        "    const int8_t* __restrict__ scales, float d, const float* __restrict__ x,\n"
        "    float (&acc)[M], int lane) {\n"
        "    #pragma unroll\n"
        "    for (int col = 0; col < M; ++col) {\n"
        "        float v = x[col * 256 + lane];\n"
        "        acc[col] = fmaf(d * float(scales[lane >> 4]), v, acc[col]);\n"
        "    }\n"
        "}\n"
        "```\n\n"
        "### 中文总结与工程验证\n"
        "在单张 22GB 显存的魔改 RTX 2080 Ti 上，经过全链路 CUDA Graph 重构、热区 KV 延迟镜像、"
        "寄存器级多列权重共享以及图兼容双阶精确剪枝之后，Qwen4-35B-A3B 模型在 524K 上下文配置下"
        "不仅实现了 10496 个路由专家 100% 常驻显存、零 CPU 回退，还将稳态解码速度推高至每秒 300 "
        "个 token 以上。为确保所有底层算子与图调度优化均不损伤推理精度，必须对困惑度、KL 散度、"
        "长上下文召回以及客观编程和数学推理能力进行端到端系统审计。\n"
    )

    tok = load_tokenizer(TOK_DIR)
    pre_ids = tok.encode(prefill_text)
    fol_ids = tok.encode(follow_text)
    # Ensure exact 2048 prefill tokens and 512 follow tokens
    if len(pre_ids) < 2048:
        raise RuntimeError(f"prefill too short: {len(pre_ids)}")
    pre_ids = pre_ids[:2048]
    # If follow_ids < 512, append more mixed text
    if len(fol_ids) < 512:
        extra = cuda_code[3600:5000] + "\n" + zh_doc[2600:4000]
        fol_ids = (fol_ids + tok.encode(extra))[:512]
    else:
        fol_ids = fol_ids[:512]
    # Verify no EOS token (248046 / 248044) in fol_ids
    eos_set = {248044, 248045, 248046}
    fol_ids = [t if t not in eos_set else 198 for t in fol_ids]
    return pre_ids, fol_ids, tok

def run_config(name, binary, extra_args, env_overrides, pre_file, fol_file, top_probs=512):
    env = os.environ.copy()
    # Clear any stray STRATA_ vars first
    for k in list(env.keys()):
        if k.startswith("STRATA_"):
            del env[k]
    env.update(env_overrides)
    cmd = [
        binary, *BASE_ARGS, *extra_args,
        "--tokens", f"@{pre_file}",
        "--follow", f"@{fol_file}",
        "--max-new", "512",
        "--top-probs", str(top_probs),
        "--eos-ids", "248044",
    ]
    print(f"\n>>> Running {name} ...", flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
    dt = time.time() - t0
    if p.returncode != 0:
        print(f"FAILED {name}: rc={p.returncode}\nSTDERR tail:\n{p.stderr[-2000:]}")
        raise RuntimeError(f"{name} failed")
    top_lines = []
    summary_line = ""
    loaded_line = ""
    for line in p.stderr.splitlines():
        if line.startswith("top "):
            pairs = {}
            top1_id = None
            for idx, item in enumerate(line.split()[1:]):
                tid_s, prob_s = item.split(":")
                tid = int(tid_s)
                prob = float(prob_s)
                if idx == 0:
                    top1_id = tid
                pairs[tid] = prob
            top_lines.append((top1_id, pairs))
        elif "loaded in" in line:
            loaded_line = line
        elif line.startswith("prompt "):
            summary_line = line
    print(f"    Done in {dt:.1f}s | steps={len(top_lines)} | {loaded_line}")
    print(f"    {summary_line}", flush=True)
    return {"top_lines": top_lines, "loaded": loaded_line, "summary": summary_line, "elapsed": dt}

def compute_metrics(ref_res, cand_res, fol_ids, n_vocab=248320):
    ref_lines = ref_res["top_lines"]
    cand_lines = cand_res["top_lines"]
    assert len(ref_lines) == len(cand_lines) == len(fol_ids), (len(ref_lines), len(cand_lines), len(fol_ids))
    N = len(fol_ids)
    top1_agree = 0
    ref_gt_hit = 0
    cand_gt_hit = 0
    ref_nll_covered = []
    cand_nll_covered = []
    ref_nll_all = []
    cand_nll_all = []
    covered_both = 0
    ref_uncovered = 0
    cand_uncovered = 0
    klds = []
    max_prob_diffs = []
    divergences = []

    for i in range(N):
        gt = fol_ids[i]
        r_top1, r_map = ref_lines[i]
        c_top1, c_map = cand_lines[i]
        if r_top1 == c_top1:
            top1_agree += 1
        else:
            divergences.append((i, r_top1, r_map.get(r_top1, 0.0), r_map.get(c_top1, 0.0),
                                c_top1, c_map.get(c_top1, 0.0), c_map.get(r_top1, 0.0)))
        if r_top1 == gt:
            ref_gt_hit += 1
        if c_top1 == gt:
            cand_gt_hit += 1

        # Tail mass outside top-K
        r_sum = sum(r_map.values())
        c_sum = sum(c_map.values())
        r_tail = max(1e-12, 1.0 - r_sum)
        c_tail = max(1e-12, 1.0 - c_sum)
        # Upper-bound / conservative fallback prob if token outside top-K: min(smallest_in_topk, tail)
        r_min = min(r_map.values())
        c_min = min(c_map.values())

        r_in = gt in r_map
        c_in = gt in c_map
        if not r_in:
            ref_uncovered += 1
        if not c_in:
            cand_uncovered += 1
        pr_gt = r_map[gt] if r_in else max(1e-12, min(r_min, r_tail))
        pc_gt = c_map[gt] if c_in else max(1e-12, min(c_min, c_tail))
        ref_nll_all.append(-math.log(max(pr_gt, 1e-12)))
        cand_nll_all.append(-math.log(max(pc_gt, 1e-12)))
        if r_in and c_in:
            covered_both += 1
            ref_nll_covered.append(-math.log(max(pr_gt, 1e-12)))
            cand_nll_covered.append(-math.log(max(pc_gt, 1e-12)))

        # Token-level KL(P_ref || P_cand) over union of top-K + lump tail bucket
        # For keys in ref top-K but not in cand top-K, approximate q(x) = min(c_min, c_tail / missing_count)
        all_keys = set(r_map.keys()) | set(c_map.keys())
        r_miss = [k for k in all_keys if k not in r_map]
        c_miss = [k for k in all_keys if k not in c_map]
        c_miss_p = max(1e-12, min(c_min, c_tail / max(1, len(c_miss)))) if c_miss else 0.0
        r_miss_p = max(1e-12, min(r_min, r_tail / max(1, len(r_miss)))) if r_miss else 0.0
        kl = 0.0
        max_dp = 0.0
        for k in r_map:
            p = r_map[k]
            q = c_map[k] if k in c_map else c_miss_p
            if p > 0:
                kl += p * math.log(p / max(q, 1e-12))
            max_dp = max(max_dp, abs(p - q))
        # Remaining tail mass term
        r_rem_tail = max(1e-12, r_tail - len(r_miss) * r_miss_p)
        c_rem_tail = max(1e-12, c_tail - len(c_miss) * c_miss_p)
        if r_rem_tail > 1e-9:
            kl += r_rem_tail * math.log(r_rem_tail / max(c_rem_tail, 1e-12))
        klds.append(max(0.0, kl))
        max_prob_diffs.append(max_dp)

    klds_sorted = sorted(klds)
    p50_kld = klds_sorted[int(0.50 * N)]
    p95_kld = klds_sorted[int(0.95 * N)]
    p99_kld = klds_sorted[min(N - 1, int(0.99 * N))]
    max_kld = klds_sorted[-1]
    mean_kld = sum(klds) / N

    ppl_ref_cov = math.exp(sum(ref_nll_covered) / len(ref_nll_covered))
    ppl_cand_cov = math.exp(sum(cand_nll_covered) / len(cand_nll_covered))
    ppl_ref_all = math.exp(sum(ref_nll_all) / N)
    ppl_cand_all = math.exp(sum(cand_nll_all) / N)

    return {
        "N": N,
        "covered_both": covered_both,
        "ref_uncovered": ref_uncovered,
        "cand_uncovered": cand_uncovered,
        "ppl_ref_covered": ppl_ref_cov,
        "ppl_cand_covered": ppl_cand_cov,
        "delta_ppl_covered": ppl_cand_cov - ppl_ref_cov,
        "rel_delta_ppl_covered_pct": 100.0 * (ppl_cand_cov - ppl_ref_cov) / ppl_ref_cov,
        "ppl_ref_all_bounded": ppl_ref_all,
        "ppl_cand_all_bounded": ppl_cand_all,
        "delta_ppl_all_bounded": ppl_cand_all - ppl_ref_all,
        "mean_kld": mean_kld,
        "p50_kld": p50_kld,
        "p95_kld": p95_kld,
        "p99_kld": p99_kld,
        "max_kld": max_kld,
        "mean_max_prob_diff": sum(max_prob_diffs) / N,
        "top1_agree": top1_agree,
        "top1_agree_pct": 100.0 * top1_agree / N,
        "ref_gt_top1_acc_pct": 100.0 * ref_gt_hit / N,
        "cand_gt_top1_acc_pct": 100.0 * cand_gt_hit / N,
        "divergences_count": len(divergences),
        "divergences_sample": divergences[:10],
    }

def main():
    pre_ids, fol_ids, tok = build_mixed_corpus()
    pre_file = SCRATCH / "audit1_pre2048.txt"
    fol_file = SCRATCH / "audit1_fol512.txt"
    pre_file.write_text(",".join(map(str, pre_ids)))
    fol_file.write_text(",".join(map(str, fol_ids)))
    print(f"Prepared corpus: prefill={len(pre_ids)} tokens, follow={len(fol_ids)} tokens", flush=True)

    mtp_args = ["--draft-model", MTP_SIDECAR] if MTP_SIDECAR else []
    res_prod8 = run_config(
        "Baseline Fallback (all Shale switches OFF, T0)",
        BASELINE_BIN,
        [],
        {
            "STRATA_PF_I8MMA_TURING": "1", "STRATA_Q8_V70": "1", "STRATA_GDN_MMA_TURING": "0",
            "STRATA_DECODE_GRAPH_SM75": "0", "STRATA_DECODE_KERNELS_SM75": "0",
            "STRATA_DECODE_P3_SM75": "0", "STRATA_LMHEAD_PRUNE_SM75": "0",
            "STRATA_PF_SM75_COMPACT": "0", "STRATA_DECODE_V02_SM75": "0",
        },
        pre_file, fol_file, top_probs=512
    )
    res_prod13_t0 = run_config(
        "Shale v0.2 (T0 + Decode/Prefill ON)",
        SHALE_BIN,
        mtp_args,
        {
            "STRATA_PF_I8MMA_TURING": "1", "STRATA_Q8_V70": "1", "STRATA_GDN_MMA_TURING": "0",
            "STRATA_DECODE_GRAPH_SM75": "1", "STRATA_DECODE_KERNELS_SM75": "1",
            "STRATA_DECODE_P3_SM75": "1", "STRATA_LMHEAD_PRUNE_SM75": "1",
            "STRATA_PF_SM75_COMPACT": "1", "STRATA_DECODE_V02_SM75": "1",
        },
        pre_file, fol_file, top_probs=512
    )
    res_shale = run_config(
        "Full Shale v0.2 (T1 + All Optimizations ON)",
        SHALE_BIN,
        mtp_args,
        {
            "STRATA_PF_I8MMA_TURING": "1", "STRATA_Q8_V70": "1", "STRATA_GDN_MMA_TURING": "1",
            "STRATA_DECODE_GRAPH_SM75": "1", "STRATA_DECODE_KERNELS_SM75": "1",
            "STRATA_DECODE_P3_SM75": "1", "STRATA_LMHEAD_PRUNE_SM75": "1",
            "STRATA_PF_SM75_COMPACT": "1", "STRATA_DECODE_V02_SM75": "1",
        },
        pre_file, fol_file, top_probs=512
    )

    m_p8_vs_p13t0 = compute_metrics(res_prod8, res_prod13_t0, fol_ids)
    m_p8_vs_shale = compute_metrics(res_prod8, res_shale, fol_ids)
    m_p13t0_vs_shale = compute_metrics(res_prod13_t0, res_shale, fol_ids)

    # Decode divergence tokens for inspection
    for label, m in [("prod8_vs_prod13_T0", m_p8_vs_p13t0), ("prod8_vs_full_Shale", m_p8_vs_shale)]:
        dec = []
        for (pos, rt, rpt, rpc, ct, cpt, cpr) in m["divergences_sample"]:
            dec.append({
                "pos": pos,
                "gt_token": tok.decode([fol_ids[pos]]),
                "ref_top1": tok.decode([rt]), "ref_p_ref": round(rpt, 6), "ref_p_cand": round(rpc, 6),
                "cand_top1": tok.decode([ct]), "cand_p_cand": round(cpt, 6), "cand_p_ref": round(cpr, 6),
            })
        m["divergences_decoded"] = dec

    out = {
        "prefill_tokens": len(pre_ids),
        "follow_tokens": len(fol_ids),
        "top_probs_k": 512,
        "runs": {
            "prod8": {"loaded": res_prod8["loaded"], "summary": res_prod8["summary"], "elapsed": res_prod8["elapsed"]},
            "prod13_t0": {"loaded": res_prod13_t0["loaded"], "summary": res_prod13_t0["summary"], "elapsed": res_prod13_t0["elapsed"]},
            "full_shale": {"loaded": res_shale["loaded"], "summary": res_shale["summary"], "elapsed": res_shale["elapsed"]},
        },
        "prod8_vs_prod13_T0": m_p8_vs_p13t0,
        "prod8_vs_full_Shale": m_p8_vs_shale,
        "prod13_T0_vs_full_Shale": m_p13t0_vs_shale,
    }
    out_path = SCRATCH / "audit1_results.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("\n=== AUDIT 1 SUMMARY ===", flush=True)
    for k in ["prod8_vs_prod13_T0", "prod8_vs_full_Shale", "prod13_T0_vs_full_Shale"]:
        m = out[k]
        print(f"\n[{k}]")
        print(f"  Covered in top-512 (both): {m['covered_both']}/{m['N']} (ref_uncov={m['ref_uncovered']}, cand_uncov={m['cand_uncovered']})")
        print(f"  PPL (covered exact):  ref={m['ppl_ref_covered']:.6f} vs cand={m['ppl_cand_covered']:.6f} | ΔPPL={m['delta_ppl_covered']:+.6f} ({m['rel_delta_ppl_covered_pct']:+.4f}%)")
        print(f"  PPL (all bounded):    ref={m['ppl_ref_all_bounded']:.6f} vs cand={m['ppl_cand_all_bounded']:.6f} | ΔPPL={m['delta_ppl_all_bounded']:+.6f}")
        print(f"  Token KLD:            mean={m['mean_kld']:.3e} | P50={m['p50_kld']:.3e} | P95={m['p95_kld']:.3e} | P99={m['p99_kld']:.3e} | max={m['max_kld']:.3e}")
        print(f"  Top-1 Agreement:      {m['top1_agree']}/{m['N']} ({m['top1_agree_pct']:.2f}%)")
        print(f"  GT Top-1 Accuracy:    ref={m['ref_gt_top1_acc_pct']:.2f}% vs cand={m['cand_gt_top1_acc_pct']:.2f}%")
        if m.get("divergences_decoded"):
            print("  Divergence samples:", json.dumps(m["divergences_decoded"][:5], ensure_ascii=False))

if __name__ == "__main__":
    main()
