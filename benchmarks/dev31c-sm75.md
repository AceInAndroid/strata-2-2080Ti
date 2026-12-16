# dev31c · 专家回填策略 / Expert refill timing

2026-12-16 · Windows SM75 · RTX 2080 Ti 22 GB · dev30b settings · SHALE_POLL_TRACE=1

每个策略单独启动一次，读取同一份 261632 token 文档，约 28 秒时插入 129 token 请求。完成后立即发五对短请求，再空闲七秒复查。每个策略仅一次，保留原默认策略。各组长文均通过严格 JSON，插入请求及 36 条后续请求均精确返回。

One run per policy. Interrupt the same 261632-token read with a 129-token request after about 28 seconds. Send five pairs immediately after completion and one pair after seven idle seconds. All long answers matched strict JSON. All three interrupts and all 36 follow-ups were exact. Compare the slower client in each pair.

| SHALE_REFILL_POLICY | Long TTFT s | First pair max ms | Median max pairs 2–5 ms | Experts after idle |
|---|---:|---:|---:|---:|
| direct (default) | 119.67 | 1003 | 416 | 10496 |
| slice | 120.60 | 748 | 480 | 10083 |
| defer | 121.07 | 723 | 522 | 10496 |

`slice` limits each growth budget to 256 MiB. `defer` leaves pool refill for the idle worker. Both experiments require idle KV release, idle refill and pool refill enabled. Direct growth took 278 ms within 377 ms of trimming. Deferred growth took 289 ms at idle. Releasing the completed slot took about 89 ms in all runs. Queue logs cover only engine command wait, excluding gateway admission. The sliced run stopped making progress with 413 missing experts. Neither experiment reached 500 ms for the first pair. Keep both off in production.

直接回填的 278 ms 已包含在收缩的 377 ms 内。延后回填在空闲时耗时 289 ms。引擎队列计时不包括网关排队。分批版停止增长时仍缺 413 个专家。新策略均未达到首对 500 ms 目标，正式服务保持 dev30b。

Only the deferred run repeated 100 interleaved rounds with 20 cancellations. It matched 190/200 exactly, included the expected marker in 199/200, and had no peer markers. 199 raw answers matched dev27c. Exact TTFT P50/P95 was 230/502 ms. All policies passed six input boundaries and admission checks.
