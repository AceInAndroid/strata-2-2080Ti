# dev31 · 候选版整合验证 / Candidate integration run

2026-12-16 · RTX 2080 Ti 22 GB · Qwen4 GSQ-RCO IQ3_XXS · Windows · 2 slots · 262144 context

本轮冻结 [dev30b 正式配置](dev30b-production.json)，复用同一个正式引擎进程。引擎、网关和守护进程身份未变，前后核验 1001 个文件、5 组有效凭据和 2 组拒绝检查。未修改推理行为。严格 JSON 未达 100%，暂不提升版本。

The run reused the live [dev30b build](dev30b-production.json). The guard, gateway and engine retained their process identities. All 1,001 files, five valid credentials and two rejection cases passed before and after. Strict JSON remains below the release requirement. No 24/72-hour soak was attempted.

## 连续长文 / Back-to-back documents

| Input tokens | TTFT s | Input tokens / TTFT s | Retrieval | Raw JSON |
|---:|---:|---:|---|---|
| 261632 | 123.054 | 2126.2 | correct | strict |
| 261632 | 148.425 | 1762.7 | correct | strict |
| 261632 | 143.810 | 1819.3 | correct | Markdown fence |

三份不同文档均预留 512 token，生成上限 128，正常停止。第一和第三份分别在 239616 和 251904 token 处让行，第二份一次读完。表内速率含排队及让行，不能单独反映内核性能。

Three distinct inputs left 512 tokens of headroom with generation capped at 128. All stopped normally. Requests 1 and 3 yielded at 239616 and 251904 tokens. The second ran uninterrupted. Effective input rates include queue and yield time. Each document ran once.

## 双用户 / Two clients

| Workload | Exact | TTFT P50 / P95 on exact replies | Cross-client markers |
|---|---:|---:|---:|
| Immediate resubmission, 50 each | 100/100 | 331.8 / 343.9 ms | 0 |
| Seed 121314, 100 rounds, 20 cancellations | 190/200 | 231.12 / 509.64 ms | 0 |

长文后首对短请求首字分别为 1012 和 324 ms。两个客户端独立连续发请求，100 条都与对方在客户端计时上有重叠。日志显示回填 2435 个专家，恢复至 10496。随机测试的六组边界全部通过，199 条包含自身标识。与 dev27c 基线相比，199 条原文相同，唯一变化的样本在两版中均输出解释且缺少标识。

First post-document TTFT was 1012 and 324 ms. All 100 request intervals overlapped another client's interval. The log showed a refill of 2435 experts to 10496. Six token boundaries passed. All 80 ordinary pairs overlapped. Of 200 scored answers, 199 contained the expected marker and 199 matched dev27c verbatim. The only changed reply explained the task and omitted the marker in both runs. See [comparison script](compare_dev27b.py).

## 视觉与编程 / Vision and coding

视觉 11/11，文本 16/20，均与上线基线持平。两个独立 SQLite 项目均完成读文件、复现失败、修改 SQL、复测和最终回答。每项通过一组公开数据和两组隐藏数据。任务范围仅覆盖小型 SQL 修复。

Vision 11/11 and text 16/20 matched deployment scores. The [coding runner](dev31_agent.py) recorded eight successful tool calls across two independent repairs. Each read the project, reproduced a failing test, wrote SQL, reran the test and produced a final answer. Paid totals took 1.703 s and latest paid rows took 1.718 s. Both passed one public and two hidden datasets each. These small tasks do not establish large repository performance.

Run with Python 3.11+ and `requests` on a trusted local endpoint. The command prompts for the API key. Use a new output directory.

```sh
python benchmarks/dev31_agent.py qwen4-35b-a3b-gsq-rco-iq3_xxs-sm75 ./agent-results
```
