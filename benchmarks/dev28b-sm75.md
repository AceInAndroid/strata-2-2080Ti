# dev28b–e · 双槽 MTP 与闲置 KV / Dual-slot MTP and idle KV

2026-12-16 · RTX 2080 Ti 22 GB · Windows · CUDA 13.2 · MSVC 19.44 · SM75 · Qwen4-35B-A3B GSQ-RCO IQ3_XXS · 131K draft vocabulary · two slots · 262144 context.

实验功能默认关闭。保留常开 MTP 作为对照，单用户策略不变。双用户切换只暂停草稿生成，目标模型仍验证并更新各自的状态。两个开关可独立测试。

Both changes are opt-in. Keep the usual batch MTP setup, including `SHALE_Q4_BATCH_MTP=1`. The controls are independent. Single-user decoding is unchanged. Skipped drafts still participate in target stepping and state maintenance.

| Setting | 行为 / Behavior |
|---|---|
| `SHALE_DUAL_MTP=on` or unset | 原策略 / usual drafting |
| `SHALE_DUAL_MTP=off` | 仅两路同时活跃时暂停双路草稿 / skip both drafts during overlap |
| `SHALE_DUAL_MTP=auto` | 探测低接受率槽位 / probe the less successful slot |
| `SHALE_IDLE_KV=1` | 前缀匹配后回收已完成长请求的映射 / reclaim completed long slots after prefix selection |

自动模式预热 8 步、观察 32 步。较低接受率不足 50% 时暂停对应槽位 12 步，双路合计每 token 耗时降低超过 5% 才延长 32 步。新请求准入或双路重叠结束时重置。阈值仍需校准。

After 8 warm-up steps, measure 32 dual steps. If either slot accepted fewer than 16 additional tokens, skip the weaker slot for 12 steps. Extend by 32 steps only if combined milliseconds per token improve by more than 5%. Admission or loss of overlap resets the window. Short windows can reflect workload changes or graph capture. These are experimental thresholds.

## 实测 / Measurements

Three paired bilingual runs per mode, 384 output tokens per client. Rates use the full pair completion time. Only the auto arm enabled idle KV in dev28b. No auto probe fired in this workload.

| dev28b | 双路合计 / aggregate tok/s | 中位数 / median |
|---|---|---:|
| on | 182.21, 188.43, 183.17 | 183.17 |
| off | 156.64, 151.12, 161.85 | 156.64 |
| auto | 179.79, 189.42, 182.15 | 182.15 |

100 轮双用户交错含 20 次取消，精确 190/200，与 dev27c-ref 的原始回答相同 200/200，未发现对方标记。精确回答首字 P50/P95 为 232.54/507.96 ms。常规任务未显示自动模式提速。

The dev28b stress run matched all 200 raw dev27c-ref answers across 100 pairs with 20 cancellations. 190 were exact, with no cross-client markers. Exact-answer TTFT P50/P95 was 232.54/507.96 ms. The bilingual run showed no speed benefit for auto.

| Workload | 检索 / Retrieval | TTFT (s) | 后续请求解除映射 / Unmapped on next request |
|---|---|---|---|
| dev28b 2 × 16384, twice | 4/4 strict JSON | — | 416 MiB per pair |
| dev28b 2 × 131072 | 1 fenced, 1 strict, both values correct | 106.50, 52.78 | 3344 MiB |
| dev28c 261632 + 127 | strict JSON, exact short answer | 120.08, 0.435 | 3308 MiB |

256K 档预留了 512 token。长短请求同时提交，未覆盖长文已开始预填充后短请求才到达的情况。回收量按 CUDA 映射统计，内部池可复用物理页，驱动显示的显存占用可能不变。回收会牺牲其他闲置槽位的后续前缀命中率。

The 256K test reserved 512 tokens. Simultaneous submission does not measure a short request arriving mid-prefill. Reclamation runs after prefix selection for completed slots with at least 8192 held tokens. It trades future prefix hits for reusable pages. Driver memory usage may remain unchanged when pages return to the internal pool.

## 策略测试 / Policy checks

Run from the repository root with assertions enabled.

```sh
c++ -std=c++17 benchmarks/draft_budget_test.cpp -o draft_budget_test
./draft_budget_test
```

The test covers both slots, the exact acceptance and cost boundaries, timeout recovery and expiry. dev28d restricts reclamation to dual-slot Qwen4 residual models with four streams and CUDA VMM. It excludes split cards, twin buffers and resident KV. Long-context results above predate these guards.

## 固定种子与随机采样 / Seeded sampling

Two clients each requested 640 tokens three times with temperature 1.1, top-p 0.98, seeds 45 and 46, thinking disabled. Use the following prompt with i = 0 or 1 and start both HTTP calls at a barrier. Divide 1280 by the interval from the earliest POST to the last response. Compare the first 12 hex digits of each UTF-8 response content SHA-256.

```text
Batch {i}. Generate 100 unrelated surreal haiku. Use a fresh subject each time. Number every poem.
```

| Build | Aggregate tok/s | Median | Probes / extended | Digests matching always-on |
|---|---|---:|---:|---:|
| dev28d on | 181.82, 185.38, 184.27 | 184.27 | 0 / 0 | 6/6 |
| dev28d auto | 176.79, 186.01, 184.69 | 184.69 | 12 / 2 | 0/6 |

早期版本 dev28c 在随机任务中探测 9 次，延长 5 次。dev28d 的两组中位数差异只有 0.42 tok/s。dev28e 即使没有触发探测，第一次同时提交的两份摘要仍与 dev28d 常开模式不同，原因尚未确定。最终只对双路无惩罚贪心解码开放动态探测。随机采样保持原策略。

The earlier dev28c experiment logged 9 probes with 5 extensions. In dev28e, simultaneous submission differed from dev28d on both outputs despite zero probes. The source of the cross-run difference is unresolved. The final policy only probes two greedy, penalty-free clients. No speedup is established for this restricted policy.

The dev28f harness reused the same dev28e binary for both modes and delayed the second client by 75 ms. Both arms enabled idle reclamation. These measurements check the sampling fallback only.

| Mode | Aggregate tok/s | Median | Probes | Digest matches |
|---|---|---:|---:|---:|
| on | 183.00, 185.85, 186.17 | 185.85 | 0 | 6/6 |
| auto | 184.04, 187.59, 187.39 | 187.39 | 0 | 6/6 |

同一构建两种模式摘要 6/6 一致，双路 16K 均为严格 JSON，合计回收 416 MiB。两组均通过 127、128、129、256、512、1024 输入边界、同用户排队、双用户准入和三次取消释放。

Both modes passed the six prompt boundaries, same-client queuing, dual-client admission and three cancellation checks. The auto run also returned two strict JSON answers at 16K and unmapped 416 MiB.
