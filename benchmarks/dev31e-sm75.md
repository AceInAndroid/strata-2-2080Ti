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
