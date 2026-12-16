# dev30b · 空闲时回填专家 / Idle expert refill

RTX 2080 Ti 22 GB, SM75, Windows, Qwen4 GSQ-RCO IQ3_XXS, two slots, 262144 context. Experimental, disabled by default.

```ini
SHALE_IDLE_KV=1
SHALE_KV_REFILL=1
SHALE_IDLE_REFILL=1
```

在没有生成任务且引擎等待指令超时 250 ms 后，尝试回收已完成长请求的槽位，使用归还的物理页回填缺失专家。保留主序列，已让行的长文和预读槽位仍受保护。回填在引擎线程同步执行。期间到达的请求可能等待，回收也会减少已完成槽位的后续前缀命中。

The worker checks after a 250 ms idle timeout. When the expert cache is incomplete and no co-read is pending, it can reuse pages from completed long slots. Sequence zero remains intact. This trades future slot prefix hits for expert residency. A request arriving during the synchronous refill may wait for completion. `SHALE_POLL_TRACE=1` logs `shale-ready-kv` after trimming, before prompt computation.

## 256K 对照 / Paired trial

One run per mode using the same dev30b executable. Submit 261632 input tokens, insert a second client's 127-token request 28 seconds into prefill, wait 1.2 seconds after the long reply and submit three short requests in sequence. Batch MTP stayed on, fast yielding and one-call polling were enabled. Both arms returned strict retrieval JSON, exact short answers and passed six input boundaries, queue and cancellation checks.

| Metric | Off | On |
|---|---:|---:|
| Long TTFT (s) | 121.031 | 122.117 |
| Interrupted short TTFT (ms) | 876 | 780 |
| Experts at first follow-up computation | 8204 | 10496 |
| 128-token follow-up TTFT (ms) | 718 | 461 |
| 129-token follow-up TTFT (ms) | 650 | 277 |
| 127-token follow-up TTFT (ms) | 437 | 431 |

空闲回填在首条后续请求前完成，耗时 360.62 ms，补回 2214 个专家。原策略在第二条请求计算前补回 2292 个专家，耗时 375.27 ms。此前 `shale-poll` 在回填前记录，不能据此推断第二条请求计算时仍缺专家。每组仅一次，尚未验证连续负载和长期稳定性。

The idle pass unmapped 3308 MiB and restored 2214 experts in 360.62 ms. The baseline restored 2292 during the second request in 375.27 ms. The older `shale-poll` log precedes trimming. In a separate trial, forcing synchronous recovery on the first short request increased its TTFT from 696 to 919 ms, so that variant was discarded. These individual observations do not establish sustained-load performance or tail latency.
