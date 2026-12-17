# dev31g · 前缀成本和长文让行 / Prefix costs and long prompt scheduling

2026-12-17 · dev31f2 f170df5 · Windows · RTX 2080 Ti 22 GB · Qwen4 GSQ-RCO IQ3_XXS · 2 slots · coalescing off

同一二进制开关 `SHALE_SHORT_PREFIX`，每组 3 轮，每轮两个客户端各连续提交 50 条中英编号复制题。系统消息以不同编号开头，普通模式仍共享 12 token。强制重读使用 `SHALE_REREAD_PROMPT=1`，日志确认零复用。它只模拟保存成本，不能代表所有自然未命中请求。

Same binary, three runs per arm, two clients each submitting 50 bilingual marker requests per run. Unique system IDs still shared a 12-token template prefix. Forced rereads used `SHALE_REREAD_PROMPT=1` with zero reuse confirmed in logs. This isolates checkpoint cost under forced rereads. Natural misses may behave differently.

| Mode / 模式 | Prefix | Exact | TTFT P50 / P95 ms | Valid aggregate tok/s |
|---|---|---:|---:|---:|
| Normal / 普通 | off |285/300|399.3 / 417.0|33.49|
| Normal / 普通 | on |285/300|340.0 / 358.4|39.20|
| Reread / 重读 | off |285/300|398.3 / 411.4|33.84|
| Reread / 重读 | on |285/300|422.3 / 434.6|32.07|

报告三轮中位数，首字仅计精确回答，有效吞吐以全部耗时为分母。每组九条仅空白不同，四条拒答达到长度上限，一条附加解释，一条答非所问。普通模式 298/300 完全一致，两条拒答措辞不同。强制重读 300/300 一致。未发现其他请求的标记。维持默认关闭。

Medians across runs. TTFT includes exact answers only. Valid throughput uses total wall time. Each arm had nine whitespace differences, four refusals reaching the token limit one added explanation and one unrelated answer. Normal mode matched 298/300 with two differently worded refusals. Forced rereads matched 300/300. No foreign markers. Keep prefix reuse opt-in.

`python benchmarks/compare_dev31g.py BASE_PREFIX CANDIDATE_PREFIX` compares local synthetic logs named `PREFIX-burst{0,1,2}.json`. Exit status 1 flags any change to content, reasoning or finish reason.

## 长文 / Long inputs

双客户端同时提交 r6、r7。普通流式请求各 131072 token，三位置检索 2/2，严格 JSON 1/2，另一条带围栏。显式 `response_format` 选 `json_object`，非流式各 131143 token，两次各 2/2 严格通过。初次脚本误用普通长度，修正后复跑。最终两条冷读取分别为 2487.1 和 2432.1 tok/s。并发提交不代表同时执行两个 Prefill。

Two concurrent submissions (r6, r7) retrieved all three values each. Plain streaming requests had 131072 tokens each, with one strict JSON and one fenced answer. Explicit nonstreaming `json_object` requests had 131143 tokens each. Both pairs returned strict JSON. The initial length assertion used the plain prompt size and was corrected before repeating the run. Final cold reads measured 2487.1 and 2432.1 tok/s. Concurrent admission does not establish simultaneous GPU prefill.

随后 r4 冷读 261632 token，第 28 秒插入 129 token 请求。引擎在 67584 让行并从原位恢复，短请求首字 323.8 ms，长请求首字 129.20 s，严格 JSON 正确。仅一次，尚未完成长期验收。

A 129-token request arrived 28 seconds into a cold 261632-token r4 read. The engine yielded and resumed at 67584. Short TTFT was 323.8 ms and long TTFT was 129.20 s with correct strict JSON. Single observation. Soak qualification remains open.

正式 dev30b 串行复测六条非空白错误，同四条拒答，另外两条逐字相同。该对照不能排除调度差异。

Sequential dev30b replay reproduced the same four refusals and both other substantive errors. The latter two matched verbatim. Scheduling differed from the paired run.
