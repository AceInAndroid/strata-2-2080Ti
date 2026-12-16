# dev31b · 同文档复测与视觉工具调用 / Repeat reads and visual tools

2026-12-16 · [dev30b](dev30b-production.json) · RTX 2080 Ti 22 GB · Windows · batch 2

同一份 256K 第三组样本重复三次，每次都从零开始读取 261632 tokens。每次读完立即提交五对并发短请求。三次返回均符合严格 JSON，短请求 30/30 精确通过。首字时间最大值比最小值高 3.73%。该测试在同一进程内运行，轮间插入了短请求，不能排除连续纯长文负载下出现性能退化。

Each pass reread all 261632 input tokens of the same document, followed by five concurrent pairs. Each document returned the correct strict JSON. All 30 short answers matched. The largest long TTFT exceeded the smallest by 3.73%. Short requests between passes changed the cache state. This does not exclude a slowdown with uninterrupted long traffic.

| Pass | TTFT (s) | Yield position | First pair TTFT (ms) | Logged expert refill |
|---|---:|---:|---|---:|
| 1 | 132.812 | 49152 | 352 / 1056 | 2514 |
| 2 | 133.455 | none | 173 / 407 | none logged |
| 3 | 137.763 | 107520 | 311 / 1014 | 2547 |

第 1、3 轮回填后均恢复 10496 个专家。首对请求期间，复用 39 个 token、读取 1 个 token 的处理耗时分别为 466 和 459 ms，后续同类操作约 17–18 ms。`trim_card_kv` 按本次与上次请求的最大值保留 KV，在第二条短请求时可同步触发 `refill_from_pool`。现有日志没有单独记录回填时长，让行和回填也同时出现，无法直接确定因果关系。

Passes 1 and 3 restored all 10496 experts. The first one-token read after 39 reused tokens took 466 and 459 ms, compared with 17–18 ms later. `trim_card_kv` keeps the larger of current and previous reach, so the second short prompt can trigger synchronous `refill_from_pool`. The log does not isolate refill duration. Yield and refill occurred together.

```sh
python benchmarks/dev31_repeat.py benchmarks/dev31b-repeat.json
```

## 结构化输出与视觉任务 / Structured output and visual tasks

同一文档另外调用一次 `response_format=json_object`，实际输入 261703 tokens，API 返回严格 JSON，检索答案正确。网关能从围栏中提取 JSON，因此这个结果仅评价 API 输出。普通模式上次出现过围栏，本次没有复现。

The additional JSON mode call passed at 261703 tokens. The gateway can extract fenced JSON, so this measures the API contract. The earlier plain-mode fence did not recur in these three trials.

Both SQL tasks passed in text and PNG modes. PNG mode renders actual SQLite test results as images. It checks the final rows as strict JSON, the failed-test/edit/retest sequence and two hidden datasets per task. The images are generated test panels. The separate UI screenshot trials used a fixed screenshot.

| Task | Text (s) | PNG (s) | PNG final rows |
|---|---:|---:|---|
| Paid totals | 2.515 | 3.000 | correct |
| Latest paid | 2.047 | 2.375 | correct |

SQL 两项任务的文本版和图片版均通过。图片来自实际测试输出渲染，两个任务的最终 JSON、公开测试和隐藏测试均正确。另用固定 UI 截图测试了两轮代码续写，OCR 均正确。每段代码生成 1024 tokens，截图前后分别为 273.4 → 402.5 和 295.7 → 245.7 tok/s。两次走势不同，无法据此判断持续性能变化。代码片段只测速度，没有验收功能。

Both fixed screenshot OCR checks passed. The two 1024-token code generation trials measured 273.4 → 402.5 and 295.7 → 245.7 tok/s before and after OCR. Continuation prompts differed from initial prompts. These runs do not establish a sustained speed change or functional code quality.

For visual mode install Pillow alongside requests and run from the repository root.

```sh
python benchmarks/dev31_agent.py qwen4-35b-a3b-gsq-rco-iq3_xxs-sm75 ./visual-results --visual
```
