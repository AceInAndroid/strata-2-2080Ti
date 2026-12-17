# RC2 · 双槽生成 / Dual decode

2026-12-17 · Windows · RTX 2080 Ti 22 GB · Qwen4 GSQ-RCO IQ3_XXS · CUDA 13.2 · sm_75

沿用 [dev31i](dev31i-sm75.md) 的让行与检查点修复。设置 `--conversation-cache-mib 6144`、`SHALE_DUAL_RECYCLE=1`、`SHALE_IDLE_KV=1`、`SHALE_IDLE_REFILL=1`、`SHALE_KV_REFILL=1`、`SHALE_REFILL_POLICY=defer`、`STRATA_COALESCE_PREFILL=0`。仅当另一槽活跃、当前输入至少 131072 token、允许输出至少 256 token 且需要补回专家时，普通双槽准入才尝试回收。每次释放 2.81 GiB 的预填充副本，专家从 8299 回升至 10354、10355、10355。第一版在第三组恢复时显存申请失败，改为每 8192 行重新检查预算后完整复测通过。

Use the settings above with the dev31i configuration. Once the destination slot owns a synchronized copy, the engine parks the staging conversation under the host cache policy and returns redundant KV pages to the expert pool. This opt-in path targets long prompts admitted beside an active peer with at least 256 output tokens allowed. If parking cannot fit, future turns may need to reread. The first build failed the third restore. The tested build budgets sequence zero in 8192-row increments.

| Median of three pairs / 三组中位数 | dev31i | RC2 |
|---|---:|---:|
| Long / 长输入 decode tok/s | 65.5 | 85.6 |
| Short / 短输入 decode tok/s | 58.8 | 73.8 |
| Long / 长首字 s | 1.561 | 1.700 |
| Short / 短首字 s | 0.305 | 0.377 |
| Both finished / 全部完成 s | 8.847 | 7.445 |
| Aggregate including TTFT / 含首字总吞吐 tok/s | 108.7 | 129.2 |

[Fixture](dev31i_agent.py) uses two clients released together. Decode = (completion tokens − 1) / (elapsed − TTFT). Aggregate = sum of completion tokens / max elapsed. Long and short elapsed seconds by pair were (8.652, 8.275), (9.187, 8.820), (8.847, 8.470) on dev31i and (6.792, 6.433), (7.569, 7.209), (7.445, 6.948) on RC2. All six RC2 arrays matched. TTFT increased on this workload. These synthetic copies do not predict every agent task.

225280 token 冷首字 100.36 秒，两次让行在 9216、20480 原位续接。长会话检索 20/20，首字 P50/P95 为 677/887 ms。短请求 22/22，为 960/1715 ms。三组分支均从 227051 恢复。六个输入边界通过。100 轮含 20 次断开，精确 190/200，9 条多余说明，1 条分析文字，未见同轮串号。文本 16/20，视觉 11/11，普通及截图编程任务各 2/2。未进行 72 小时或双 256K 验收。

All 20 follow-ups, 22 short markers and six token boundaries passed. In 100 rounds with 20 disconnects, 190/200 IDs matched exactly. Nine included extra wording and one returned analysis. No peer ID appeared. Text scored 16/20, vision 11/11 and coding tasks 2/2 each with and without screenshots. No 72-hour or dual 256K validation in this run.

Binary SHA256 `76184ed96b1140730d9d73821543e7b86ff92aa122ee8e3e118b87790a936a26`.
