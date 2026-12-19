# T29a Core ML · W8A16 证据（t29a-coreml-w8a16）

- 采集时间（UTC）：2026-12-18T23:32:48Z
- 引擎二进制：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t29a-coreml-w8a16/build/ghost-ane-embed`；SHA-256 `7e9c0a44e135ad19e36a70368e651e6cc13bb8cade7c10484353bd7077ecf503`
- 只读权重源：`/Volumes/外挂/cache/gemma-official/google-embeddinggemma-2`；官方参考：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t29a-coreml-w8a16/tools/gemma_embedding_reference/references/google-embeddinggemma-2`
- 机器/系统：arm64 / macOS 27.2.1；ANE 硬件快照 `t29a-coreml-w8a16.ane-ioreg-H11ANEIn.txt`
- 运行时：`ghost-ane-embed` 原生进程零 Python 依赖；Python/numpy 仅用于外部采集、独立权重审计与参考向量对照。

## 口径与实现

- 输入：EmbeddingGemma 2 官方只读高精度 safetensors 目录（`config.json` + `model.safetensors` + `tokenizer.json`）；采集前后逐文件校验源未改变。
- 档位：`requested_quant=w8a16`，`effective_profile`/`profile`=`w8a16`；218 个线性/投影源权重压缩为每输出通道（axis 0）对称 int8（fp16 scale=max_abs/127、zero_point=0、round-to-nearest-even、范围 [-127,127]），由原生 MIL `constexpr_affine_dequantize` 反量化；激活保持 fp16（图输入/中间/输出 fp16，最终 cast fp32 做 L2 归一化）。
- 范围：官方高精度 safetensors 文本主干、64-token 短桶、768 维与 MRL 128/256/512/768。WeMM、预打包 .mlpackage、GGUF/MLX/已量化源、媒体塔与 `--mmproj` 的 w8a16 明确拒绝，不静默以 fp16 代替。

## CLI 输入 / 预期 / 实际

| 输入 | 预期 | 实际退出码 | 实际诊断 | 判定 |
| --- | --- | ---: | --- | --- |
| `--help` | exit 0；说明 w8a16 适用源、拒绝组合、weight_precision/activation_precision | 0 | exit 0；--help 文档包含 w8a16、精度/量化字段、拒绝组合与退出码说明 | PASS |
| `--ane-quant auto` | exit 1；保留但未实现，不以拒绝代替 w8a16 支持 | 1 | ghost-ane-embed: option '--ane-quant' value 'auto' is not implemented in this build; implemented modes are 'original', 'fp16' and 'w8a16' (w8a16 is Core ML EmbeddingGemma 2 only; auto, w8a8 and w4a16 are reserved but unsupported) | PASS |
| `--ane-quant w8a8` | exit 1；保留但未实现，不以拒绝代替 w8a16 支持 | 1 | ghost-ane-embed: option '--ane-quant' value 'w8a8' is not implemented in this build; implemented modes are 'original', 'fp16' and 'w8a16' (w8a16 is Core ML EmbeddingGemma 2 only; auto, w8a8 and w4a16 are reserved but unsupported) | PASS |
| `--ane-quant w4a16` | exit 1；保留但未实现，不以拒绝代替 w8a16 支持 | 1 | ghost-ane-embed: option '--ane-quant' value 'w4a16' is not implemented in this build; implemented modes are 'original', 'fp16' and 'w8a16' (w8a16 is Core ML EmbeddingGemma 2 only; auto, w8a8 and w4a16 are reserved but unsupported) | PASS |
| `--ane-quant bogus` | exit 2；未知值用法错误 | 2 | ghost-ane-embed: invalid value for '--ane-quant': 'bogus' (expected 'original', 'fp16' or 'w8a16'; implemented modes are 'original', 'fp16' and 'w8a16'; auto, w8a8 and w4a16 are not implemented in this build) | PASS |
| `w8a16 + --mmproj` | exit 1；媒体塔/--mmproj 明确拒绝，W8A16 仅文本主干 | 1 | ghost-ane-embed: failed to load embedding model from '/Volumes/外挂/cache/gemma-official/google-embeddinggemma-2': option '--mmproj' is not supported with '--ane-quant w8a16': W8A16 currently serves the text trunk only | PASS |
| `w8a16 + prebuilt package` | exit 1；预构建/已量化包明确拒绝，不静默复用 | 1 | ghost-ane-embed: failed to load embedding model from '/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane': option '--ane-quant w8a16' is not supported for prebuilt Core ML package source; W8A16 requires the read-only official high-precision EmbeddingG | PASS |
| `w8a16 + WeMM` | exit 1；WeMM ANE 后端只支持 original/fp16，w8a16 明确拒绝 | 1 | ghost-ane-embed: failed to load embedding model from '/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official': option '--ane-quant w8a16' is not supported by the WeMM ANE backend; implemented modes for WeMM are 'original, fp16' (w8a16 is Core ML EmbeddingGemma 2  | PASS |
| `w8a16 + already-quantized GGUF` | exit 1；非官方高精度 safetensors/已量化源明确拒绝 | 1 | ghost-ane-embed: failed to load embedding model from '/Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q8_0.gguf': option '--ane-quant w8a16' is not supported for GGUF source; W8A16 requires the read-only official high-precision EmbeddingGemma 2 safetensors direc | PASS |

## 压缩权重与激活精度分别核对

- 独立 numpy 审计（只读 model.safetensors）：218 个线性/投影张量、136,708,096 元素，dtype {'BF16': 218}；逐输出通道重做 int8 对称量化与 fp16-scale 反量化。零行 0、截断值 0。
- 独立审计字节：int8 payload 136,708,096、fp16 scale 427,520、逻辑 zero_point 213,760；最大绝对反量化误差 0.0425415039062，RMS 0.000553471259329。
- 引擎转换报告：218 源张量 / 136708096 元素 → 241 个 `constexpr_affine_dequantize` 算子；int8 payload 136708096、scale 427520；最大误差 0.0425415039062，RMS 0.000553471259329。
- 对账：张量/元素/字节计数一致 = True；误差统计一致 = True；无溢出/非有限值 = True。
- 激活精度独立于权重：报告 `activation_precision=float16`；`/props` `weight_precision=int8-per-output-channel-affine`、`activation_precision=fp16`。

## 模型包体积与准备时间（同源同机）

| 指标 | W8A16 | fp16 基线 | W8A16/fp16 |
| --- | ---: | ---: | ---: |
| 生成 .mlpackage weight.bin | 137,755,648 B | 273,791,616 B | 0.5031× (50.3%) |
| 生成 .mlpackage model.mlmodel | 632,133 B | 585,647 B | 1.0794× (107.9%) |
| 生成 .mlpackage 总量 | 138,388,398 B | 274,377,880 B | 0.5044× (50.4%) |
| 编译后 weight.bin | 137,755,648 B | 273,791,616 B | 0.5031× (50.3%) |
| 编译后 model.mil | 642,066 B | 573,307 B | 1.1199× (112.0%) |
| 编译产物总量 | 138,398,218 B | 274,365,427 B | 0.5044× (50.4%) |
| 缓存生成资源总量 (manifest generated) | 439,003,867 B | 574,992,526 B | 0.7635× (76.3%) |

| `--pack-only` 冷准备分项 (ms) | W8A16 | fp16 |
| --- | ---: | ---: |
| conversion | 1467.580 | 1811.149 |
| compile | 348.057 | 489.077 |
| load | 12685.082 | 23169.724 |
| total | 36901.010 | 54258.007 |
| process | 37201.921 | 54701.320 |

- 注意：`embeddings.bf16` 外部嵌入表 268,435,456 B 与 `tokenizer.json` 32,170,510 B 在两档位相同，未参与 weight.bin 压缩比。
- 冷准备 compute plan：W8A16 `compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000`；fp16 `compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000`。

## 真实服务输出精度（官方 PyTorch FP32 参考；门限 cosine ≥ 0.995）

| 运行 | 用例 | 输入摘要 | HTTP | 维 | 有限 | L2范数 | 官方余弦 | max_abs_diff | 判定 |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| w8a16 | `text-en-short` | hello world | 200 | 768 | True | 1.000000005 | 0.999917811916 | 0.00160661988 | PASS |
| w8a16 | `text-en-sentence` | The quick brown fox jumps over the lazy … | 200 | 768 | True | 0.999999998 | 0.999654203116 | 0.0039527155 | PASS |
| w8a16 | `text-zh-basic` | 北京今天的天气怎么样？ | 200 | 768 | True | 1.000000006 | 0.999917696004 | 0.00164619083 | PASS |
| w8a16 | `text-code` | def add(a, b):     return a + b  | 200 | 768 | True | 0.999999999 | 0.999655415878 | 0.00343390555 | PASS |
| w8a16 | `text-multilingual` | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English … | 200 | 768 | True | 1.000000001 | 0.999848068882 | 0.00338248927 | PASS |
| w8a16 | `text-raw-literal` | task: search result \| query: What is th… | 200 | 768 | True | 0.999999997 | 0.999919170754 | 0.00172661859 | PASS |
| w8a16 | `text-punctuation-whitespace` |   Leading and trailing spaces, commas, s… | 200 | 768 | True | 1.000000007 | 0.999830296626 | 0.00240375101 | PASS |
| w8a16 | `text-near-bucket` | A local embedding service should be pred… | 200 | 768 | True | 0.999999994 | 0.999838803295 | 0.00214945897 | PASS |
| w8a16 | `text-at-bucket-64` | EmbeddingGemma 2 maps text into a shared… | 200 | 768 | True | 1.000000005 | 0.999820842185 | 0.00230480714 | PASS |
| fp16 | `text-en-short` | hello world | 200 | 768 | True | 0.999999995 | 0.999995605115 | 0.000343754957 | PASS |
| fp16 | `text-en-sentence` | The quick brown fox jumps over the lazy … | 200 | 768 | True | 1.000000000 | 0.999984093537 | 0.000655552333 | PASS |
| fp16 | `text-zh-basic` | 北京今天的天气怎么样？ | 200 | 768 | True | 0.999999997 | 0.999997235884 | 0.000286234497 | PASS |
| fp16 | `text-code` | def add(a, b):     return a + b  | 200 | 768 | True | 1.000000001 | 0.999991984831 | 0.000538364025 | PASS |
| fp16 | `text-multilingual` | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English … | 200 | 768 | True | 1.000000005 | 0.999993889630 | 0.000449381785 | PASS |
| fp16 | `text-raw-literal` | task: search result \| query: What is th… | 200 | 768 | True | 0.999999998 | 0.999997156520 | 0.000266000778 | PASS |
| fp16 | `text-punctuation-whitespace` |   Leading and trailing spaces, commas, s… | 200 | 768 | True | 1.000000000 | 0.999994433434 | 0.000356175015 | PASS |
| fp16 | `text-near-bucket` | A local embedding service should be pred… | 200 | 768 | True | 1.000000003 | 0.999995499240 | 0.000393126129 | PASS |
| fp16 | `text-at-bucket-64` | EmbeddingGemma 2 maps text into a shared… | 200 | 768 | True | 1.000000000 | 0.999995401067 | 0.000364790667 | PASS |

### MRL 逐维（128/256/512/768）

| 运行 | 维 | 用例数 | 最小余弦 | 最大 max_abs_diff | L2 范数最大偏差 | 有限 | 逐维签名匹配 | 判定 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| w8a16 | 128 | 9 | 0.999797228626 | 0.00607751319 | 2.282e-08 | True | True | PASS |
| w8a16 | 256 | 9 | 0.999711368037 | 0.00551267713 | 1.639e-08 | True | True | PASS |
| w8a16 | 512 | 9 | 0.999657255113 | 0.00445638593 | 8.128e-09 | True | True | PASS |
| w8a16 | 768 | 9 | 0.999654203116 | 0.0039527155 | 6.604e-09 | True | True | PASS |
| fp16 | 128 | 9 | 0.999989869675 | 0.00107146053 | 2.015e-08 | True | n/a | PASS |
| fp16 | 256 | 9 | 0.999986831188 | 0.000930961249 | 1.855e-08 | True | n/a | PASS |
| fp16 | 512 | 9 | 0.999985529454 | 0.000743888276 | 7.073e-09 | True | n/a | PASS |
| fp16 | 768 | 9 | 0.999984093537 | 0.000655552333 | 5.220e-09 | True | n/a | PASS |

### W8A16 与同源 fp16 输出对照

| 范围 | 项数 | 最小 cosine(W8, fp16) | 最大 max_abs_diff |
| --- | ---: | ---: | ---: |
| native_768 | 9 | 0.999632161198 | 0.0040173605 |
| mrl_all | 36 | 0.999632161198 | 0.006173268 |

## 实际档位、签名与能力

| 字段 | W8A16 `/props` 实际值 |
| --- | --- |
| `requested_quant` | `w8a16` |
| `source_dtype` | `bf16-safetensors` |
| `profile` | `w8a16` |
| `effective_profile` | `w8a16` |
| `weight_precision` | `int8-per-output-channel-affine` |
| `activation_precision` | `fp16` |
| `weight_quantization` | `constexpr_affine_dequantize-int8-symmetric-per-output-channel` |
| `weight_conversion` | `read-only-official-safetensors-to-coreml-w8a16-int8-per-output-channel-constexpr_affine_dequantize-fp16-activation` |
| `compute_units` | `cpuAndNeuralEngine` |
| `function` | `embed_64` |
| `modalities` | `['text']` |
| `index_signature` | `9446b3a55c7f41c8df55c221de06e4d9b47b28fb43d8be75e16a5936693d1ac9` |

- W8A16 signature preimage：`GhostAneEmbed|index-signature-v1|model=embeddinggemma-2|dimensions=768|normalization=l2|weight_source_sha256=778e421540e3ac164618a1b5b6a829c4323ea68b4f6cb298545241ed1beac4e7|profile=w8a16|compute_units=cpuAndNeuralEngine|requested_quant=w8a16`
- 交叉签名：W8A16 `9446b3a55c7f41c8df55c221de06e4d9b47b28fb43d8be75e16a5936693d1ac9` ≠ fp16 `4bcff2cc86a378c366768691a72d6d0ce171cf523e1db2400240403b8de80f6b`；每维不同：True。
- 缓存键：W8A16 `ecb63b132e07d0950202a59ba93718b219668404d3e2c6445d95374ddd912a4c` ≠ fp16 `2cb5dfdb00b35dd0025c49e62e45c1fac1501b8b6d28596d47393b9334b1ba2c`；manifest configs：`{'model_name': 'embeddinggemma-2', 'function_name': 'embed_64', 'bucket_tokens': 64, 'compute_units': 'cpuAndNeuralEngine', 'profile': 'w8a16', 'requested_quant': 'w8a16', 'os_version': 'Version 27.2.1 (Build 26B131)'}` vs `{'model_name': 'embeddinggemma-2', 'function_name': 'embed_64', 'bucket_tokens': 64, 'compute_units': 'cpuAndNeuralEngine', 'profile': 'fp16', 'requested_quant': 'fp16', 'os_version': 'Version 27.2.1 (Build 26B131)'}`。
- `/props`/`/v1/models` 字段核对：{"props_200": true, "models_200": true, "requested_quant": true, "actual_profile": true, "models_same_core": true, "weight_activation_separate": true, "mrl_dimensions": true, "modalities_text_only_w8": true}；总体 True。
- 超长边界与恢复：77-token 输入期望 HTTP 400，实际 400，诊断 `input is too long: 77 tokens exceeds the configured 64-token context limit; start the service with --allow-truncate to explicitly truncate the input`；随后合法请求 200/向量数 1（PASS）。

## 延迟、批量吞吐、内存与 ANE 归属

| 指标 | W8A16 | fp16 基线 |
| --- | ---: | ---: |
| 缓存热启动到 ready（ms，含加载） | 2282.248 | 2148.192 |
| 单条短请求回环 HTTP 延迟 p50 / p95（ms，n=90） | 4.046 / 4.829 | 4.094 / 5.329 |
| 批量（8 条/请求）有效吞吐 items/s（中位） | 267.627 | 268.143 |
| 批量有效 prompt tokens/s（中位） | 4984.6 | 4994.2 |
| 采样峰值 RSS（KiB） | 320,816 | 321,584 |
| 采样峰值 phys_footprint（KiB） | 309,648 | 310,416 |

- 内存采样：libproc proc_pid_rusage，每约 40 ms 采样（61 次，覆盖加载与推理），为观测峰值而非硬件计数器。
- 真实加载 compute plan：W8A16 `neural_engine_weight=1`、`neural_engine_ops=4322` / 总 ops 4784。
- 运行期外部 IOKit `H1xANELoadBalancer`：匹配服务 PID 66864 的 `IOUserClientCreator` 行数 W8A16 = 1，fp16 = 1；原始快照在 `t29a-coreml-w8a16.ane-ioreg-during.*.txt` 与 `t29a-coreml-w8a16.ane-ioreg-H11ANEIn.txt`。
- 说明：计划与 IOKit 归属用于佐证真实进程 ANE 使用；未预设提速结论。延迟为同机同输入的端到端实测，批量吞吐包含 HTTP 编解码与 JSON 序列化。

## 只读源与复现

- 源目录 9 个常规文件的大小/mtime/SHA-256 前后完全一致：`True`。
- 复现见 `tools/t29a_reference/README.md`；原始 HTTP 响应全文见 `t29a-coreml-w8a16.responses.json`；机器可读主证据见 `t29a-coreml-w8a16.json`。

## 汇总

- CLI：9/9 PASS；独立权重审计对账 True。
- W8A16：9/9 原生 + 36/36 MRL PASS；官方余弦最小 0.999654203116（原生）/ 0.999654203116（MRL）。fp16：最小 0.999984093537 / 0.999984093537。
- 总体 `all_passed=True`；未决范围：W8A16 当前只覆盖官方 safetensors 文本短桶 64，未声明更长桶 128–8192 或媒体塔；后续接入按共同口径复验。
