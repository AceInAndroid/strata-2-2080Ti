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
