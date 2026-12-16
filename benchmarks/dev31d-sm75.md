# dev31d4 · 双用户短请求与 KV 分段回收 / Short requests and incremental KV release

2026-12-17 · RTX 2080 Ti 22 GB · Windows · GSQ-RCO IQ3_XXS · [Timings](dev31d-timings.json)

本轮只在测试进程中启用。每轮读取同一份 261632 token 文档，约 28 秒后插入 129 token 请求。长文结束后，两位用户同时发出短请求，每对完成后立即发下一对，连续九对。空闲七秒后再发一对。表内为每对较慢用户的首字时间。

Each trial reread the same 261632-token prompt and admitted a 129-token request after about 28 seconds. Each of nine pairs started together after the preceding pair completed. A tenth pair followed seven idle seconds. Times below use the slower client of each pair. The gateway can finish a short reply before admitting the other client. Simultaneous submission does not imply parallel GPU execution.

| Run | Long TTFT s | First pair ms | Seventh pair ms | Worst of nine ms | After idle ms |
|---|---:|---:|---:|---:|---:|
| 1 | 120.67 | 482.83 | 471.31 | 528.35 | 548.15 |
| 2 | 132.69 | 484.77 | 441.44 | 521.90 | 637.20 |
| 3 | 133.70 | 470.73 | 470.08 | 506.53 | 735.81 |

三轮长文均返回严格 JSON，60 个后续短请求全部精确命中。27 对连续请求有 20 对低于 500 ms，三对空闲后请求均超过 500 ms。每轮空闲时均恢复 10496 个专家。24 次非零槽位释放的中位数为 11.49 ms，最大值为 13.39 ms。相同种子的 100 轮交错含 20 次取消，精确 190/200，包含自身标识 199/200，未发现对方标识。精确回答首字 P50/P95 为 229.55/485.13 ms。

All three retrievals returned strict JSON and all 60 follow-ups matched exactly. 20 of 27 consecutive pairs met 500 ms. None of the three after-idle pairs met it. The cache returned to 10496 experts each time. The 24 nonzero completed-slot releases took 11.49 ms median and 13.39 ms maximum. Randomized regression with 20 cancellations matched 190/200 exactly, 199/200 contained their own marker and zero contained a peer marker. Exact TTFT P50/P95 was 229.55/485.13 ms. The six input boundaries and admission checks passed.

## 失败对照与取舍 / Controls and limitations

强制联合读取时，12 条短回复仅 6 条精确。四行分组实验在两条全新 38 token 输入上复现重复符号。最终版本隔离短输入，联合数值路径根因尚未确定。串行对照首对最大值为 736 ms，只测了一次。dev31d3 延后集中释放，在第七对出现 645 ms 峰值。dev31d4 从第三个合格短请求开始，每次每条序列最多回收 32768 行。延后上限为 12 次，空闲时收尾。

Forced co-reading scored 6/12. A four-row experiment reproduced repeated punctuation on paired fresh 38-token inputs. The retained workaround isolates short prompts. The underlying co-read defect remains open. A single serial control measured 736 ms on the first pair. The prior deferral-only experiment moved the spike to pair seven at 645 ms. The new policy starts incremental release on the third eligible request, dropping at most 32768 logical rows per sequence per step within a 12-request window. Idle cleanup handles the remainder. These changes were tested together and their independent effects remain unmeasured.

## Experimental settings / 实验参数

Apply over the frozen dev30b settings in an isolated test instance. All new switches are opt-in. The 256-token coalescing ceiling together with short isolation effectively excludes co-reading in this trial.

```ini
SHALE_ISOLATE_SHORT=1
SHALE_SHORT_TURN=1
SHALE_KV_BURST=1
SHALE_REFILL_POLICY=defer
SHALE_POLL_TRACE=1
SHALE_GATE_TRACE=1
STRATA_COALESCE_MIN_REQS=2
STRATA_COALESCE_TOKENS=256
```

Engine SHA256 `3031d9097f046a1e080922827b216c48b4b8dde5a4ba5828e656415fc5d2b72d`.
