# dev31i · 双用户长会话回归 / Two-client long conversation test

2026-12-17 · Windows · RTX 2080 Ti 22 GB · Qwen4 GSQ-RCO IQ3_XXS · 2 slots · 1024 rows · dev31h RC1 gateway

在 RC1 配置基础上将 `--conversation-cache-mib` 从 4096 改为 6144，保留 `SHALE_FAST_YIELD=1`、`SHALE_IDLE_KV=1` 和 `STRATA_COALESCE_PREFILL=0`。该参数是主机内存预算。首轮观察到 4,362,159,984 字节的会话占用，原上限为 4,294,967,296 字节。编译新引擎时需要同时应用配置。

Use `--conversation-cache-mib 6144` with the RC1 settings above. The observed first parked conversation exceeded the old host budget. The engine keeps the reserved sequence on a suspended batch admission, avoids evicting peers for an oversized row allocation and protects four recent marks on long prompts when at least six checkpoints are configured.

Run `dev31i_agent.run` with two separate clients, a fresh engine log with `SHALE_POLL_TRACE=1`, a 225280-token synthetic prompt with alpha/beta/gamma lookups at 5%, 50%, 95%, and four exact marker probes of 256, 129, 127 and 128 tokens. Use greedy streaming, no thinking. The local runner is `scripts/shale_dev31i.py agent`. The simulated gaps are 1, 3, 5 and 10 seconds. The test accepts fenced JSON for retrieval and checks the parsed values.

| 检查 / Check | 最终结果 / Final run |
|---|---|
| Cold TTFT including two interruptions | 100.44 s |
| Yield and resume offsets | 8192 → 8192, 19456 → 19456 |
| Short interruptions TTFT | 332 / 462 ms |
| Follow-up retrieval | 20/20, TTFT P50 671 ms, P95 951 ms |
| Short markers including interruptions | 22/22, P50 950 ms, P95 1776 ms |
| Paired array copies | 6/6, three long branches resumed at 227052 |
| Branch TTFT, seconds | 1.56 / 1.86 / 1.49 |
| Median output rate after first token, long / short | 65.5 / 58.8 tok/s |

首次 6 GiB 试验中，改写末轮时后两次回退到 167936，首字约 37 秒。修正检查点淘汰后，三次都只需重读 549 token。仍需进一步调查双路生成速度。未在生产部署。

Before protecting recent checkpoints, two branch requests resumed at 167936 and took about 37 seconds to first token. All three now reread 549 tokens. Output rates are client estimates using completion tokens minus one divided by elapsed time after the first streamed token. This synthetic workload does not establish real agent throughput or long-term stability.

SHA256 `e035a3dab5228d5749a4f890161976e8f2fdf5f4a6fecea7b92758a0cac2a2f8`.
