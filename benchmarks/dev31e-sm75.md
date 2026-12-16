# dev31e · Qwen4 SM75 · 2026-12-17

联合读取按层运行多个请求。CUDA 版 GR 原先把 FFN 写回推迟到下一层，但不同请求共享临时缓冲，只有残差行会保留。现在逐层执行时立即写回。旧版强制联合读取六对合成标记，六对均失败，观察到另一请求的标记。修复后六对均正确，其中五对确认联合读取。四行实验六对均确认联合读取且正确。随机回归仍有退化，正式启动器设置 `STRATA_COALESCE_PREFILL=0`，保留双槽。

Layer-major reads interleave calls. The CUDA GR path previously deferred the FFN write until the next head, but only residual rows survive across calls. Materialize them before scratch reuse. In the forced pairing test all six old pairs failed, including a response referring to the other synthetic marker. All six patched pairs passed, five with confirmed co-reads. The four-row probe passed all six confirmed pairs. Keep coalescing off in production pending numerical parity.

| Profile / 方案 | Exact / 200 | Own marker | Peer marker | Identical to dev27c | Lost exact | TTFT P50 / P95 ms |
|---|---:|---:|---:|---:|---:|---:|
| dev27c reference |190|199|0|200|0|229.51 / 507.56|
| dev31e joint |183|198|0|183|12|249.63 / 371.81|
| dev31e four-row heads, shared MoE |185|198|0|185|10|337.94 / 421.84|
| dev31e isolated short reads |190|199|0|199|0|223.99 / 436.41|

每组仅一次 100 轮，含 20 轮取消。首字只统计精确答案。四行实验已撤回。没有重跑长文、视觉或 Agent，本次结果不能用于发布验收。

One run per profile, 100 rounds including 20 cancellations. TTFT uses exact answers only. The four-row probe was removed. No new long-context, vision or agent acceptance results. Both joint runs used an experimental 20 ms pairing window, two arrivals and a 256-token budget. The isolation arm used the dev31d4 short-turn policy. Timing differences include gateway policy. Compare via `compare_dev27b.py` with seed 121314. Boundary prompts of 127, 128, 129, 256, 512 and 1024 tokens passed in all arms.

短请求空闲 7 秒后，三次采样均为 P8、300 MHz，较早收到首字的一方分别等待 496、507、410 ms。紧接下一对为 156、156、172 ms。未锁频，无法量化降频的独立贡献。

After seven idle seconds with short prompts only, the GPU was at P8 and 300 MHz in all three samples. The earlier TTFT of each pair was 496, 507 and 410 ms. Immediate follow-ups took 156, 156 and 172 ms. Clocks were not controlled, so this is observational.

Tested executable SHA256 `c917a93726fe9234d87b8a0c55ce2d9968d7410948a4b845d914295fe886f1d0`.

## 隔离版补测 / Follow-up with coalescing disabled

三份不同长文均从零读取，预留 512 token。两次间隔为 344 和 360 ms。长文结束后两客户端各连续发送 50 条请求，全部精确命中，未检测到串答或思考泄漏。正式版数据取自[上轮记录](dev31-sm75.md)，调度和让行条件有差异。每份只跑一次。

All three distinct documents started with zero reused tokens and 512 tokens of headroom. The next request followed after 344 and 360 ms. Both clients then immediately resubmitted 50 requests each. All 100 matched exactly with no peer markers or reasoning leakage. Each document ran once. Historical dev30b scheduling and yields differed.

| Input | TTFT s | Engine prefill tok/s | Strict JSON |
|---|---:|---:|---|
| 261632 r1 |119.583|2191.9|pass|
| 261632 r2 |120.749|2170.5|pass|
| 261632 r3 |121.308|2160.4|pass|

| Metric / 指标 | dev30b historical | dev31e |
|---|---:|---:|
| Median long TTFT (s) |143.810|120.749|
| First pair slower TTFT (ms) |1012|379.5|
| Continuous short TTFT P50 / P95 (ms) |331.8 / 343.9|355.1 / 375.9|

视觉 11/11，文本 16/20。首次整合测试中四个 SQL 修复任务通过全部数据库测试，三个任务满足完整输出要求。测试脚本覆盖了进程变量，独立监控脚本在同一候选进程上收集后半程结果并清理服务。原脚本最终报错，已修正变量名。尚未完成 24 或 72 小时验收。

Vision scored 11/11 and text 16/20. All four initial SQL tasks passed their database tests and three met the full output contract. The local runner overwrote its process handle. A separate supervisor collected the remaining results on the same candidate and stopped it. The original runner reported an error. The handle variable has since been corrected. No 24 or 72 hour soak has run.

截图任务另起进程做三轮对照。仅用提示词时，totals 三次均在正确 JSON 前附加说明，latest 三次均通过。dev30b 另跑 totals 也有两次格式失败。只对测试通过后的最终轮显式请求 JSON，两版各通过 6/6。此选项属于测试客户端，保留默认测试原始输出。

A separate candidate process ran three rounds of both screenshot tasks in both modes. Prompt only scored 3/6. All totals responses prefixed the correct JSON with prose. All latest responses passed. A separate dev30b totals control also failed formatting twice in three attempts. With `--visual --final-json` both builds scored 6/6. This optional [client mode](dev31_agent.py) requests JSON only after a passing test. Default scoring still checks the complete unmodified response.
