# dev27c · SM75 · 2026-12-16

在 RTX 2080 Ti 22 GB 上使用同一个 Windows 构建，保持双槽、INT8、131K 草稿词表。`STRATA_MOE_CTA_V06=1`，下表两个开关依次为 `STRATA_DECODE_BUBBLE_V06` 和 `STRATA_BF16_GEMV_V06`。保持默认值不变。三个配置分别冷启动，生成速度单位为 tok/s，每类三个 2048 token 样本，首字仅统计精确回答。

| Configuration | Masks | Chinese | English | Code | TTFT P50/P95 ms |
|---|---|---|---|---|---|
| Reference | 15/0 | 170.1, 172.7, 180.7 | 209.7, 190.6, 185.3 | 254.9, 254.5, 257.1 | 229.51 / 507.56 |
| Ordered BF16 | 15/4 | 173.8, 174.9, 171.9 | 209.7, 208.4, 194.2 | 279.8, 254.3, 279.5 | 232.71 / 509.04 |
| Ordered BF16 + pass keys | 31/4 | 172.9, 177.2, 170.7 | 209.4, 204.5, 224.7 | 266.7, 275.5, 272.8 | 235.68 / 505.52 |

两项实验对照的原始回答均与本轮参考组逐条一致，精确 190/200，未出现串答。各组 80 轮重叠、20 次取消，文本 16/20，视觉 11/11，工具、排队、释放、六个边界均通过。组合版串行检索各一组，16,384、131,072、261,632 token 严格 JSON 通过，冷预填充分别为 2752.7、2432.0、2140.1 tok/s。未验证双路长文、长期稳定性及生成代码可执行性。

BF16 bit 2 specializes M=1, K=2048. It preserves the original 512 lanes, FMA order, XOR tree and sequential warp sum. Only the final writer consumes partial sums. Run `python benchmarks/bf16_ordered.py` from an MSVC shell with CUDA 13.2. All 99,948 FP32 outputs matched bitwise across synthetic single and paired matrices, including the discarded multi-row experiment. For M=1 and 257 outputs, median CUDA event time dropped from 8.175 to 6.460 microseconds. Multi-row timing was inconsistent, so the original dispatch remains.

Bubble bit 4 uses the fast pass cache (requires mask 4 as well) and computes one key per layer type for each Qwen4 pass. The full key comparison and cache invalidation remain active. `python benchmarks/pass_keys.py` checks synthetic window, bank and context transitions and benchmarks 40 synthetic layers with MSVC. Key construction took 108.42 vs 40.24 ns per pass. This excludes graph launch and GPU work. Both variants reproduced all 200 reference responses including 10 non-exact answers. The three samples per workload show substantial variation. Neither optimization demonstrated a TTFT improvement.

Windows binary SHA256 `f5e3110c846c26efd90fd86c34a76fd902d963b63827a8528782dde93ce7c6bb`
