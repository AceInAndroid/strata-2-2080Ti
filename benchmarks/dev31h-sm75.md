# dev31h · 自适应短前缀缓存 / Adaptive short prefix caching

2026-12-17 · Windows · RTX 2080 Ti 22 GB · GSQ-RCO IQ3_XXS · two slots · isolated prefill

`SHALE_SHORT_PREFIX=2` 仅在缓存中的会话与当前输入共享至少 12 个 token 时才尝试额外保存。复用仍需匹配可恢复的检查点。默认关闭，1 保留原有主动保存策略。模式 2 复用已有的 token 比较，不保存额外的请求副本。

Mode 2 uses the longest common prefix already observed while scanning conversation slots. It admits the extra checkpoint at row 12 only after a match of at least 12 tokens. Restoring still requires a reachable checkpoint. Mode 1 retains eager admission. Default off.

| 三轮中位数 / Median of three runs | P50 ms | P95 ms | Valid output tok/s | Exact |
|---|---:|---:|---:|---:|
| Shared, off (dev31g) |399.3|417.0|33.49|285/300|
| Shared, eager (dev31g) |340.0|358.4|39.20|285/300|
| Shared, adaptive |347.0|364.6|38.30|285/300|
| Forced reread, off (dev31g) |398.3|411.4|33.84|285/300|
| Forced reread, eager (dev31g) |422.3|434.6|32.07|285/300|
| Forced reread, adaptive |404.5|423.7|33.20|285/300|

沿用 [dev31g](dev31g-sm75.md) 的双用户样本和历史对照。两组都保留全部原本正确的回答。共享组两条、重读组一条拒答措辞变化，未出现其他用户的编号。强制读取会跳过历史匹配，不能代表真实低命中业务的分布。

Same paired prompts and historical controls as dev31g. All previously exact answers stayed exact. Refusal wording changed on two shared requests and one reread. No foreign markers. Forced reread bypasses history matching. Natural low-hit traffic remains unmeasured.

独立混合测试通过 100 轮双客户端 JSON 编号回传和 300 条中英算术，总计 500/500。另通过六轮截图和三组多轮工具调用。长文测试单独启动引擎，连续十份 261703 token 输入均为冷读，显式 JSON 模式三位置检索 10/10，单次引擎启动。预填充中位数 2146.4 tok/s，耗时中位数 121.93 秒。

The mixed run passed 200 concurrent ticket responses in 100 pairs plus 300 bilingual arithmetic requests. Six screenshot sequences and three tool chains passed separately. A fresh engine read ten consecutive 261703-token prompts with zero reuse and one engine start. All ten returned exact three-position results under explicit JSON mode. Median engine prefill was 2146.4 tok/s in 121.93 seconds. These runs do not qualify a 24 or 72 hour soak.

Build SHA256 `534c24aa968f5f92034296c178f637fac9e3fffbe95e52a3069ddb3c39fdc9fd`.
