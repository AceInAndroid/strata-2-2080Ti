# dev31f2 · 短文本前缀复用 / Short text prefix reuse

2026-12-17 · RTX 2080 Ti 22 GB · Windows · Qwen4 GSQ-RCO IQ3_XXS · 2 slots · coalescing off

`SHALE_SHORT_PREFIX=1` 在四行分块的第 12 个 token 后保存检查点，默认关闭。只有现有缓存匹配输入 token 时才恢复。长于 128 token、图片、联合读取或强制逐 token 请求跳过该位置的检查点。由于存档缺少来源标记，此限制也覆盖同位置的普通检查点。原有缓存仍可命中其他位置。

With `SHALE_SHORT_ROWS=4`, opt in with `SHALE_SHORT_PREFIX=1`. The existing conversation cache can save an extra checkpoint after row 12. It requires a matching token prefix. Longer prompts, images, co-reads and scalar reads skip that checkpoint position, including ordinary marks there because saved marks lack provenance. The option is off by default and uses the existing checkpoint budget.

| 两客户端连续提交 / Two clients, immediate resubmission | Control | Prefix |
|---|---:|---:|
| Exact |300/300|300/300|
| TTFT P50 ms, three runs |348.0, 351.2, 351.5|291.2, 294.3, 292.3|
| TTFT P95 ms, three runs |360.0, 360.9, 360.6|305.4, 306.7, 303.7|
| Median aggregate output tok/s including prompt time |40.41|47.86|
| 12-token hits |0/300|299/300|

每轮两客户端各提交 50 个 38-token 同模板请求，标记不同。短请求 P95 中位数降低 15.3%。低命中率业务需要另外测试。对照采用已关闭短输入图的开发构建，前缀组使用独立构建。两组均未先读取 256K 长文。

Each run used 50 requests per client with distinct markers in a shared 38-token template. Median P95 fell 15.3%. This high hit rate limits generalization. The control used the graph experiment build with short graphs disabled. The prefix run used a separate binary. Neither followed a 256K read.

| 随机交错 / Seed 121314, 100 rounds, 20 cancellations | Control | Prefix |
|---|---:|---:|
| Exact |190/200|190/200|
| TTFT P50 / P95 ms, exact only |226.00 / 443.89|236.57 / 388.54|
| Peer markers |0|0|

200 条原文逐字相同。六个边界均通过。128 token 复用 12 行，129、256、512、1024 均从零读取。视觉 11/11，文本 16/20，普通和截图 SQL 任务各 2/2，截图使用 `--final-json`。长文和长期稳定性尚未复测。

All 200 outputs matched byte for byte. All six boundary cases passed. The 128-token prompt reused 12 rows. The 129, 256, 512 and 1024 token cases reused zero. Vision scored 11/11 and text 16/20. Both plain and screenshot SQL tasks scored 2/2 each, using `--final-json` for screenshots. Long-context and soak tests remain outstanding.

撤回的四行 CUDA Graph 实验随机交错仅 179/200，丢失原先正确的 18 条。The discarded four-row CUDA Graph trial scored 179/200 and lost 18 previously exact answers.

Candidate SHA256 `b9e0219c9ff7bd300474176108724ac51d0546069580cf4f99f85de2c8d48b43`.
