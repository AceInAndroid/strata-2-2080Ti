# dev29 双槽长文调度 / Dual-slot prefill scheduling

2026-12-16 · RTX 2080 Ti 22 GB · Windows SM75 · Qwen4 GSQ-RCO IQ3_XXS · batch MTP on · idle KV reclamation on

`SHALE_PREFILL_POLL=1` 让引擎在双槽纯文本预填充时，每个分块都检查是否有短请求等待。可选 1 至 8，默认 8。已有请求正在生成时仍按每块检查。图片路径保持原有策略。设置 `SHALE_POLL_TRACE=1` 可记录请求长度、检查间隔、让出位置和驻留专家数。关闭日志请移除该变量。

`SHALE_PREFILL_POLL` selects how many model calls can run between scheduler checks for dual-slot text prompts. The default is 8. Values outside the single digits 1 through 8 fall back to the default. Active decode still polls every call. Image handling and CUDA row limits are unchanged. Set `SHALE_POLL_TRACE=1` for admission and yield diagnostics and unset it for normal use.

## 实测 / Measurements

用两个不同用户，在引擎记录 16384 token 请求开始后等待 800 ms，依次用 127、128、129 token 短请求分别搭配三篇长文。两组均从同一二进制重新启动。六次长文都返回了正确的严格 JSON，六次短请求全部精确命中。检查点的驻留专家数均为 10496。

Start a fresh process per arm. Submit a different 16384-token retrieval prompt in each round. Wait 800 ms after the engine logs `shale-poll n=16384`, then submit a short request from another client. All six resumed prompts returned correct strict JSON and all six short answers matched exactly. Every logged admission and yield showed 10496 cached experts.

| Poll calls | Short input | Yield token | Short TTFT (s) | Long TTFT (s) |
|---:|---:|---:|---:|---:|
| 8 | 127 | 8192 | 2.3621 | 6.1901 |
| 8 | 128 | 8192 | 2.4522 | 6.2754 |
| 8 | 129 | 8192 | 2.2184 | 6.0755 |
| 1 | 127 | 4096 | 1.0045 | 6.2781 |
| 1 | 128 | 4096 | 1.0307 | 6.3395 |
| 1 | 129 | 4096 | 0.7899 | 6.1113 |

短请求首字中位数下降 57.5%，长文首字中位数增加 88 ms。仅覆盖同一到达时机的三组 16K 样本，尚未在 128K 或 256K 复验该改动。

Median short TTFT fell 57.5% while median long TTFT rose 88 ms. This covers three pairs at one arrival offset per arm. It does not establish tail latency or performance at 128K or 256K.

## dev29b / dev29c · 快速让行 / Faster yielding

设置 `SHALE_PREFILL_POLL=1` 和 `SHALE_FAST_YIELD=1`。网关在首字前每 25 ms 检查等待请求，收到首个 token 后恢复 500 ms。dev29c 在长文前缀已成功复制到预留槽位且长度一致后，跳过重复的主机缓存保存。该功能默认关闭。

Set both flags above in the gateway and engine environment. The opt-in gateway polls for waiting clients every 25 ms before decode (dev29b). With two slots, dev29c also drops the duplicate conversation metadata after copying the complete yielded prefix to the reserved slot. This trades a redundant host cache entry for shorter handoff time. A discarded slot may require a fresh read.

| Input | Arrival delay | dev29b short TTFT | dev29c short TTFT | dev29c prefix reused | dev29c long TTFT |
|---|---:|---:|---:|---:|---:|
| 16384 (3 pairs, median) | 0.8 s | 598 ms | 589 ms | 3072 | 6.236 s |
| 131072 (1 pair) | 9 s | 612 ms | 610 ms | 25600 | 53.609 s |
| 261632 (1 pair) | 28 s | 1091 ms | 544 ms | 73728 | 122.438 s |

两个版本各 5 组长文均返回正确的严格 JSON，短请求全部精确命中。256K 两次让行位置相差 1024 token，单次结果无法独立量化缓存改动的贡献。500 ms 目标尚未稳定达到。dev29c 的 256K 回收解除 3308 MiB 映射，后续两条短请求准入时仅有 8144 个专家，之后补回 2352 个。

All ten pairs passed strict retrieval and exact short answers. At 256K the two runs yielded at 74752 and 73728 tokens respectively, so the timing difference cannot be attributed solely to skipping the host copy. The 500 ms target remains unmet. After dev29c unmapped 3308 MiB, the next two requests started with 8144 cached experts (705 and 646 ms TTFT). The refill then restored all 10496. Gateway yield and admission tests passed (26 tests).
