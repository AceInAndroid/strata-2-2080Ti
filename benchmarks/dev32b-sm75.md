# dev32b · 双槽实测 / Dual decode

2026-12-17 · RTX 2080 Ti 22 GB · Windows CUDA 13.2 · Qwen4 GSQ-RCO IQ3_XXS · RC2 gateway

在 [RC2](dev31i2-rc2.md) 参数上增加 `SHALE_DUAL_TRANSFER=1` 和 `SHALE_DUAL_WINDOW=8`，测试时打开 `SHALE_DUAL_STATS=1`。两项功能默认关闭。长提示在另一槽活跃时可以移交整套 KV、递归状态与关联图。共享图的键包含逻辑槽和物理状态的地址排序。移交仅限满足条件的普通长提示，先到的长请求可能走原路径。

Use the RC2 settings and flags above. A transferred prompt of at least 131072 tokens with a live peer can use alternating greedy verification windows when both requests allow at least 256 output tokens. A matching suffix can supply seven guesses. Otherwise the draft model proposes up to three, stopping below 0.65 confidence. The target checks every accepted token. This alternates two sequence windows. Ordinary dual decode still batches one draft per user and reuses shared CUDA graphs.

| Three-pair medians / 三组中位数 | Decode A / B tok/s | TTFT A / B s | Elapsed A / B s | Aggregate tok/s |
|---|---|---|---|---|
| RC2 array | 85.6 / 73.8 | 1.700 / 0.377 | 7.445 / 6.948 | 129.2 |
| Transfer only array | 100.8 / 84.8 | 1.626 / 0.368 | 6.389 / 6.031 | 150.6 |
| dev32b array | 168.9 / 118.0 | 1.633 / 0.378 | 4.812 / 4.436 | 199.9 |
| Short code, shared graph | 132.2 / 148.2 | 0.571 / 0.827 | 4.255 / 4.615 | 223.2 |
| Short code, forced windows | 123.0 / 144.1 | 0.682 / 0.815 | 4.675 / 4.590 | 218.9 |
| dev32b short code | 140.5 / 125.2 | 0.825 / 0.281 | 4.255 / 4.637 | 222.1 |

Use [the two-client fixture](dev31i_agent.py) and RC2 timing formulas. For coding each client generates 30 distinct Python functions returning x plus the literal numeric suffix of the function name. Check the entire parsed AST. Each pair starts at a barrier. Elapsed includes admission. Decode counts completion tokens minus one over elapsed after TTFT. The overlap rate counts visible stream chunks only. Code chunks can group tokens. The array test emitted 480 chunks for 481 completion tokens per client. Overlap medians were 169.8 and 168.1 chunks/s. Copy speed depends heavily on prompt reuse. The earlier unrestricted window run included a 2.717 s short-client TTFT and only two transfers in three pairs.

| dev32b pair | Elapsed A / B s | Decode A / B tok/s | Aggregate tok/s |
|---|---|---|---|
| Array 1 | 4.397 / 4.023 | 168.9 / 131.7 | 218.8 |
| Array 2 | 4.897 / 5.255 | 169.9 / 99.8 | 183.1 |
| Array 3 | 4.812 / 4.436 | 151.0 / 118.0 | 199.9 |
| Code 1 | 4.104 / 4.637 | 130.9 / 147.5 | 222.1 |
| Code 2 | 4.272 / 4.639 | 140.5 / 124.8 | 222.0 |
| Code 3 | 4.255 / 4.627 | 141.1 / 125.2 | 222.6 |

三次移交耗时 2.94、3.79、2.96 ms，均驻留 10496 个专家。238 轮双窗口中，230 个单槽窗口使用历史匹配，MTP 提议 738 个 token。随后双短请求恢复共享图，连续十组 64 步均命中。复制和代码任务各 6/6。225280 token 冷首字 100.28 秒，两次让行在 9216、20480 继续。长续接 20/20、短请求 22/22、输入边界 6/6。100 轮交错含 20 次断开，精确 190/200，200 条原始回答均与 RC2 一致，未见同轮串号。文本 16/20、视觉 11/11、普通和截图编程任务共 4/4。

All six arrays and six code outputs passed. The 200 raw marker responses matched RC2 including ten deviations from exact answers. Short cancellation tests do not exercise cancellation inside a transferred window. No dual 256K, prolonged soak or representative long-context open-ended coding benchmark was run. The measured medians do not guarantee a per-request floor.

SHA256 `8e0f49d2e2aa93449804c2b6f897ffd2137a745f772ca160fc952ac108c81026`.
