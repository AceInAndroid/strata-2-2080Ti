# dev27 SM75 · 2026-12-16

Experimental branch from 8e0ac5d. Selected changes from 2954-ly/shale b97946c (MoE), a528468 + 829a1ec (decode and state synchronization), 97a0e1d (BF16), and only the vocabulary builder from 88f48b3. Retain the dev26i expert map publication check. No new sampling, 512K or upstream presets. Three runtime switches default to 0. Enable individually with STRATA_MOE_CTA_V06=1, STRATA_DECODE_BUBBLE_V06=15 or STRATA_BF16_GEMV_V06=3. The test named combined used all three with the existing 131072 draft vocabulary. The small test replaced only that vocabulary using `tools/build_draft_vocab.py --k 80512 --wave-align 2176 --mode bilingual-balanced --tokenizer TOKENIZER --out vocab.bin`. The off test used the new binary with all three switches zero. Base used the deployed dev26i binary.

## 实测与结论

Windows、CUDA 13.2、RTX 2080 Ti 22 GB、原版 GSQ-RCO IQ3_XXS，双槽、INT8 Prefill、1024 分块。中英文文件服务设计及 Python 下载管理器，每类三条 384 token 输出，取服务端生成速率中位数，接受率为三条合计。短测有波动，未对生成代码做执行验收，不能直接对比 README 的 2048 token 数据。

| 运行 | 中文 tok/s | 英文 | 代码 | 中文接受率 | 英文 | 代码 |
|---|---:|---:|---:|---:|---:|---:|
| dev27-base-20261216141246 | 163.8 | 189.9 | 245.1 | 53.3% | 59.8% | 76.4% |
| dev27-cta-20261216141345 | 163.2 | 181.4 | 250.9 | 52.0% | 55.7% | 74.3% |
| dev27-bubble-20261216141444 | 179.2 | 191.7 | 245.3 | 60.6% | 58.7% | 75.5% |
| dev27-bf-20261216141543 | 166.7 | 183.3 | 246.6 | 54.1% | 58.0% | 75.3% |
| dev27-combined-20261216141641 | 179.5 | 199.4 | 257.9 | 53.3% | 59.4% | 73.8% |
| dev27-small-20261216141739 | 167.3 | 193.9 | 245.4 | 52.5% | 59.2% | 68.8% |
| dev27-off-20261216142209 | 173.4 | 186.4 | 256.1 | 55.9% | 61.9% | 78.5% |
| dev27-small-20261216142308 | 175.0 | 192.5 | 250.1 | 51.1% | 55.6% | 71.9% |
| dev27-combined-20261216142408 | 172.3 | 192.6 | 253.8 | 53.7% | 58.0% | 72.9% |

所有组通过 127、128、129、256、512、1024 输入边界。关闭开关的构建与旧版九条长输出哈希均不同，无法从哈希断定原因或质量。第一轮 80K 的流取消测试没有观察到在途请求，客户端保留迭代器后第二轮两种词表均通过限流及取消。

131K 全开组合第二轮 100 轮双用户（含 20 次取消），精确 176/200，22 条多了文字，另 2 条 32 token 内未给出编号，未检出对方编号。精确回答首字 P50/P95 223.59/506.95 ms。原服务复测同一脚本 190/200，P50 221.60 ms。两次预热历史不同，未定位到单个开关。组合的文本 16/20，视觉 11/11，三轮工具通过，16K 检索单组严格 JSON 通过，2828.8 tok/s。未跑新构建的 128K、256K 和长期压力验收。保留 dev26i 正式版，dev27 仅供实验。

SHA256 (Windows test binary) `4cce381eb1c575158e3ca6ea4d55ffa3c06bf6a2d7ac77908031977711161a78`

## dev27b · 2026-12-16

Use the existing 131072-token draft vocabulary with the following overrides for further experiments. Keep dev26i live. Both new BF16 dispatch modes independently lost exact answers. Disabling them restores the baseline hit set without editing answers. The first divergent floating-point operation has not been established.

```ini
STRATA_MOE_CTA_V06=1
STRATA_DECODE_BUBBLE_V06=15
STRATA_BF16_GEMV_V06=0
STRATA_GPU_SAMPLE=0
STRATA_SPEC_REJECT=0
```

Each fresh process ran six prompt boundaries, then the same 100 rounds with 80 overlapping pairs and 20 cancellations. All six runs passed all boundaries and had zero peer IDs in responses. TTFT includes exact responses only. Run `python benchmarks/compare_dev27b.py BASE-stress.json RUN-stress.json` against local logs. Masks are CTA / Bubble / BF16. All dev27b tests used the dev27 binary listed above.

| Run | Masks | Exact /200 | Own ID | Same raw answer as base | Lost exact vs base | TTFT P50/P95 ms |
|---|---|---:|---:|---:|---:|---:|
| dev26i | — | 190 | 199 | 200 | 0 | 233.50 / 500.99 |
| off | 0/0/0 | 190 | 199 | 200 | 0 | 230.49 / 508.05 |
| combined | 1/15/3 | 176 | 197 | 171 | 21 | 223.61 / 505.53 |
| BF16 rows 2–8 | 0/0/1 | 179 | 195 | 171 | 20 | 220.88 / 505.27 |
| BF16 row 1 | 0/0/2 | 186 | 200 | 179 | 12 | 218.63 / 506.12 |
| CTA + Bubble | 1/15/0 | 190 | 199 | 199 | 0 | 220.39 / 499.05 |

仅保留 CTA 和 Bubble 后，唯一不同的是 098-579415 的解释措辞，双方均未在 32 token 内给出编号。全开时 080-571401 在 64 token 限制下泄漏思考结束标签，128 token 下明确拒答。082-419970 延长后先解释再返回编号。正式版和 1/15/0 在这两条的 32、64、128 token 测试中全部精确。未逐层证实归约顺序是原因。

1/15/0 通过文本基线 16/20、视觉 11/11、三轮工具、准入、排队和取消释放。2048 token 三次中位数为中文 174.1、英文 197.2、代码 269.8 tok/s。生成代码未执行。16,384、131,072、261,632 token 各一组串行检索均通过严格 JSON 校验，冷预填充分别为 2775.4、2443.5、2148.5 tok/s。未覆盖双路长文和连续压力验收。
