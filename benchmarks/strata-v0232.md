# Qwen4 SM75 · Strata v0.2.32 · 2026-12-16

[Strata source](https://github.com/Niko1221/Strata/tree/5b5df5c206da229f3b68069034b8f85d7eff482b) · [Shale experiments](dev27-sm75.md) · [Ordered BF16](dev27c-sm75.md)

Windows RTX 2080 Ti 22 GB, native GSQ-RCO IQ3_XXS trunk40, IQ4_NL MTP, INT8 KV, 262144 configured tokens, two slots, spec 2, batch MTP, prefill 2048. Only the engine and vision executables were replaced in a temporary copy of the legacy configuration. The gateway remained Control 0.1.78. The Qwen4 executable is `strata.exe` in `strata-q4-lite-0.1.81-windows-x86_64-cuda-cuda13.tar.gz` (SHA256 `d2735355a69d77e145a6a6109ccf5323097e9350bc5b2a1cfee4fe9ca4056e0b`). The generic package failed expert geometry validation and is excluded.

| Metric | 16K resident KV + VRAM elastic | Slot VMM, neither legacy flag |
|---|---:|---:|
| Static batch slot allocation, both slots | 1.22 GiB | 0.43 GiB |
| Private MTP allocation per slot | 44 MiB | 307 MiB |
| Free before automatic expert cache sizing | 15.80 GiB | 13.41 GiB |
| Initial resident experts | 10240 | 10240 |
| Solo Chinese decode tok/s | 129.7 | 129.1 |
| Concurrent Chinese + English client aggregate tok/s | 119.23 | 121.61 |
| New solo requests after pairs, decode tok/s | 128.5 | 129.5 |
| Cold 16384-token retrieval tok/s | 1798.6 | 1814.2 |

Each phase uses three 384-token trials with temperature 0 and seed 42. Solo rates use server decode time. Pair throughput divides combined completion tokens by the longer client duration after synchronized start. These are different denominators. Both runs passed prompt boundaries 127/128/129/256/512/1024 and one strict 16K retrieval. Each recorded 989 accepted of 1306 offered drafts across three pairs. No 256K retrieval, forced eviction, long soak, vision quality or mid-response switch was tested here. The upstream CPU slot_kv_vmm_test passed. This is an engine comparison on one host, not a full upstream gateway evaluation.

## 取舍与移植顺序

1. 统一执行路径。保留本地 Poly 推理内核。对照 `terminal/strata_control/qwen4_family.py` 的模型来源和后端选择规则。CUDA 统一入口仍需匹配 Qwen4 的编译尺寸。当前实测覆盖 GSQ，未测试 Compact 或 Balanced。
2. 动态 MTP。现有网关已支持单人 GEN、并发 BGEN 和回切。先补每个槽位 BDONE 的已验证和已接受计数。再比较继续草拟与停止草拟的每个有效 token 耗时，单独处理取消、重入和图捕获。不要仅凭并发人数关闭批量 MTP。参见上游 `terminal/serve/server.py` 和 `engine/src/program/generate.cpp`。
3. KV 管理。GSQ 实验显式设置 `STRATA_SLOT_KV_ELASTIC=1`，移除 `--kv-resident` 和 `--vram-elastic`。初始映射为零，双槽固定分配下降，但自动分配专家之前的空闲显存反而减少。优先拆分草稿和主模型的 KV 预算。参考 `engine/include/strata/core/slot_kv_vmm.hpp` 先用空闲显存，再有界借用专家缓存。每次重映射都需验证专家表、图失效、失败回滚和归还。
4. 调度。继续验证长提示分块让出、短请求等待上限、跨槽取消和空闲槽归还。用双路 128K 和 256K 加短请求检验峰值及等待时间。正式服务保持 dev26i，实验结果不作为自动切换依据。

## dev28a · Per-slot MTP counters

The Poly engine now reports checked and accepted proposals in the existing optional BDONE field. The gateway already parses this field. A retained extra row counts as an acceptance. New admissions start with fresh counters. Draft policy is unchanged.

使用 dev27c 保序 BF16 配置并开启批量诊断，六项输入边界通过。相同的三组并发提示下，客户端总吞吐为 178.19、182.99、181.86 tok/s。按请求记录的接受数与验证数分别为 143/238 和 162/221、153/230 和 164/217、151/232 和 160/221。两套引擎使用不同的草稿配置，速度差异不能归因于计数功能。未对生成内容做任务级评分。
