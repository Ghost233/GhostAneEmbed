# T30a Core ML · W8A8 证据（2026-12-19T02:35:07Z）

- 引擎二进制：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t30a-coreml-w8a8/build/ghost-ane-embed`；SHA-256 `b843c06e695e96db53e4baceb48c07d667a5e94547d2475f56e6a6ab0b87b4ce`
- 只读权重源：`/Volumes/外挂/cache/gemma-official/google-embeddinggemma-2`（采集前后逐文件字节/mtime/SHA-256 不变：True）
- 机器/系统：arm64 / macOS-27.2.1-arm64-arm-64bit
- 运行时：ghost-ane-embed 原生进程零 Python 依赖；Python/numpy 仅用于外部采集、独立校准审计与官方 PyTorch 参考对照。

## 实现口径与校准
- 档位：requested_quant=w8a8，effective_profile/profile=w8a8；权重：218 个线性/投影源张量按输出通道对称 int8 量化（fp16 scale=max_abs/127，zero_point=0，constexpr_affine_dequantize，同源复用权重解码）；报告 weight_precision=`int8-per-output-channel-affine`, weight_quantization=`constexpr_affine_dequantize-int8-symmetric-per-output-channel`。
- 激活：报告 activation_precision=`int8-per-input-channel-affine`, activation_quantization=`quantize-dequantize-int8-symmetric-per-input-channel`；在每个 int8 权重 linear 输入插入 MIL quantize(output_dtype=int8, zero_point=0) -> dequantize(fp16)，每输入通道(axis=-1) fp16 symmetric scale；规模 {'activation_quantize_ops': 146, 'activation_dequantize_ops': 146, 'activation_quantized_linear_ops': 241, 'activation_total_weight_linear_ops': 241, 'activation_scale_channels': 128000, 'activation_scale_bytes': 256000, 'activation_logical_zero_point_bytes': 128000, 'activation_pre_scale_ops': 146, 'activation_post_scale_ops': 146, 'activation_inline_pre_scale_bytes': 256000, 'activation_inline_post_scale_bytes': 256000, 'activation_mil_scalar_scale_bytes': 292}。
- 激活范围：all 241 weight-int8 linear inputs: q,k,v,o and gate,up,down projections, per-layer PLE gate/projection and PLE model projection, and final embedding projection; per-input-channel scales are applied via fp16 pre/post multiplies around native scalar quantize/dequantize (zero_point 0); attention QK^T and softmax*V matmuls, norms, activation functions, residuals, elementwise ops and final L2 normalization stay fp16/fp32
- 校准来源：/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t30a-coreml-w8a8/tools/t30a_reference/reference_calibration.json；官方 PyTorch FP32 forward，固定 corpus SHA-256 `34a866e9a24fd6b197d5f4e437600b1ea9a09901b67a8b6875a92d833ba7aaf4`，fp16 scale bits SHA-256 `d5c3981565d8bf103780db22f5779e1a1cef8d4e97977fb83b6a5100d91fe486`；样本/边界见校准审计 `{'corpus_sha256_matches': True, 'scale_bits_sha256_matches': True, 'samples_match': True, 'activation_ops_146_146_241': True, 'activation_scale_channels_128000': True, 'weights_int8_218_tensors': True, 'scalar_decomposed_scaling': True}`。
- 校准审计：reference={'activation': 'signed int8 symmetric linear quantize/dequantize, zero_point 0', 'granularity': 'per-input-channel (last activation axis)', 'scale': 'fp16 round-nearest then round upward to next fp16 of max_abs*margin/127', 'default_margin': 1.0, 'pooled_margin': 1.25, 'zero_channel_scale': 'fp16_up(1e-6/127)', 'quantized_tensors': 146, 'covered_weight_linear_ops': 241, 'quantize_dequantize_pairs': 146, 'calibrated_channels': 128000, 'zero_channels': 0, 'scale_bytes': 256000}；report calibration={'id': 't30a-w8a8-calibration-v1', 'source': 'official-pytorch-fp32-cpu-forward', 'corpus_sha256': '34a866e9a24fd6b197d5f4e437600b1ea9a09901b67a8b6875a92d833ba7aaf4', 'samples': 57, 'default_margin': 1, 'pooled_margin': 1.25, 'scale_bits_sha256': 'd5c3981565d8bf103780db22f5779e1a1cef8d4e97977fb83b6a5100d91fe486'}；权重方案={'scheme': 'w8a8', 'weight_precision': 'int8', 'activation_precision': 'int8', 'op': 'constexpr_affine_dequantize', 'granularity': 'per-output-channel', 'axis': 0, 'quantization_mode': 'linear_symmetric', 'source_tensors': 218, 'source_elements': 136708096, 'affine_dequantize_ops': 241, 'int8_payload_bytes': 136708096, 'scale_bytes': 427520, 'max_abs_dequantization_error': 0.0425415039062, 'rms_dequantization_error': 0.000553471259329}；manifest config={'model_name': 'embeddinggemma-2', 'function_name': 'embed_64', 'bucket_tokens': 64, 'compute_units': 'cpuAndNeuralEngine', 'profile': 'w8a8', 'requested_quant': 'w8a8', 'os_version': 'Version 27.2.1 (Build 26B131)'}。

## 真实 CLI / HTTP 输入、预期与实际

| 输入 | 预期 | 实际退出码/状态 | 实际摘要 | 判定 |
| --- | --- | ---: | --- | --- |
| `--help` | exit 0 且列出 w8a8/activation_quantization/per-input-channel/quantize(int8) | 0 | {'has_w8a8': True, 'has_activation_quantization': True, 'has_per_input_channel': True, 'has_quantize_dequantize': True, 'has_reserved_w4a16': True} | PASS |
| `--ane-quant w4a16 --version` | exit 1 明确诊断 | 1 | ghost-ane-embed: option '--ane-quant' value 'w4a16' is not implemented in this build; implemented modes are 'original', 'fp16', 'auto', 'w8a16' and 'w8a8' (w8a16 and w8a8 are Core  | PASS |
| `--ane-quant bogus --version` | exit 2 明确诊断 | 2 | ghost-ane-embed: invalid value for '--ane-quant': 'bogus' (expected 'original', 'fp16', 'auto', 'w8a16' or 'w8a8'; implemented modes are 'original', 'fp16', 'auto', 'w8a16' and 'w8 | PASS |
| `-m /Volumes/外挂/cache/gemma-official/google-embeddinggemma-2 --ane-quant w8a8 --mmproj /tmp/nonexistent-mmproj` | exit 1 明确诊断 | 1 | ghost-ane-embed: pooling constraint: model=embeddinggemma-2 native=mean normalization=l2 requested=omitted action=accepted-native
ghost-ane-embed: Core ML cache root: /tmp/ghostane | PASS |
| `-m /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane --ane-quant w8a8` | exit 1 明确诊断 | 1 | ghost-ane-embed: pooling constraint: model=embeddinggemma-2 native=mean normalization=l2 requested=omitted action=accepted-native
ghost-ane-embed: Core ML cache root: /tmp/ghostane | PASS |
| `-m /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official --ane-quant w8a8` | exit 1 明确诊断 | 1 | ghost-ane-embed: pooling constraint: model=wemm-embedding-omni-0.9b native=last normalization=bf16_prefix requested=omitted action=accepted-native marker=<embedding> marker_token_i | PASS |
| `-m /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q8_0.gguf --ane-quant w8a8` | exit 1 明确诊断 | 1 | ghost-ane-embed: tokenizer loaded from '/Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q8_0.gguf' (gemma4, vocab=262144, merges=514906, added=24)
ghost-ane-embed: Core ML cache root | PASS |
| 服务 `w8a8` 加载期 | /health 503 loading；/v1/embeddings 503；就绪 200 | first=503 loading_embed=503 ready=ready | ready_wall_ms=37826.986 | PASS |
| 服务 `fp16` 加载期 | /health 503 loading；/v1/embeddings 503；就绪 200 | first=503 loading_embed=503 ready=ready | ready_wall_ms=6402.962 | PASS |
| 服务 `w8a16` 加载期 | /health 503 loading；/v1/embeddings 503；就绪 200 | first=503 loading_embed=503 ready=ready | ready_wall_ms=2587.218 | PASS |
| w8a8 原生 `text-en-short` | 200/768/L2=1/官方 cosine≥0.995 | 200 | dim=768 norm=0.999999992 cosine=0.999709307 maxabs=0.002936437 | PASS |
| w8a8 原生 `text-en-sentence` | 200/768/L2=1/官方 cosine≥0.995 | 200 | dim=768 norm=1.000000002 cosine=0.998240173 maxabs=0.008059472 | PASS |
| w8a8 原生 `text-zh-basic` | 200/768/L2=1/官方 cosine≥0.995 | 200 | dim=768 norm=0.999999998 cosine=0.999733778 maxabs=0.002979014 | PASS |
| w8a8 原生 `text-code` | 200/768/L2=1/官方 cosine≥0.995 | 200 | dim=768 norm=1.000000001 cosine=0.998931456 maxabs=0.005706330 | PASS |
| w8a8 原生 `text-multilingual` | 200/768/L2=1/官方 cosine≥0.995 | 200 | dim=768 norm=0.999999996 cosine=0.999558764 maxabs=0.004158675 | PASS |
| w8a8 原生 `text-raw-literal` | 200/768/L2=1/官方 cosine≥0.995 | 200 | dim=768 norm=1.000000004 cosine=0.999771674 maxabs=0.002526507 | PASS |
| w8a8 原生 `text-punctuation-whitespace` | 200/768/L2=1/官方 cosine≥0.995 | 200 | dim=768 norm=1.000000002 cosine=0.999421142 maxabs=0.005032592 | PASS |
| w8a8 原生 `text-near-bucket` | 200/768/L2=1/官方 cosine≥0.995 | 200 | dim=768 norm=1.000000006 cosine=0.997878477 maxabs=0.007819882 | PASS |
| w8a8 原生 `text-at-bucket-64` | 200/768/L2=1/官方 cosine≥0.995 | 200 | dim=768 norm=0.999999998 cosine=0.996606041 maxabs=0.009811629 | PASS |
| w8a8 超长 600 字符 | HTTP 400；随后合法请求 200 | 400 / 200 | recovery=True | PASS |

## MRL 逐维 128/256/512/768

| 维 | 用例 | 最小官方余弦 | 最大 L2 偏差 | 有限 | 签名等值 | 判定 |
| ---: | ---: | ---: | ---: | --- | --- | --- |
| 128 | 9 | 0.998044789 | 0.000000018 | True | True | PASS |
| 256 | 9 | 0.996807615 | 0.000000014 | True | True | PASS |
| 512 | 9 | 0.996722138 | 0.000000014 | True | True | PASS |
| 768 | 9 | 0.996606041 | 0.000000008 | True | True | PASS |

## 实际档位、签名、体积、速度与 ANE 归属

| 模式 | ready_ms | 单条 p50/p95 ms | 批量 items/s 中位 | 峰值 RSS KiB | 峰值 phys_footprint KiB | ioreg ANE 匹配行 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| w8a8 | 37826.986 | 4.490 / 4.672 | 247.871 | 1307456 | 793825 | 1 |
| fp16 | 6402.962 | 4.962 / 5.234 | 237.625 | 305120 | 310112 | 1 |
| w8a16 | 2587.218 | 4.206 / 7.048 | 267.818 | 312896 | 308240 | 1 |

- `w8a8` /props: requested_quant=`w8a8`, effective_profile=`w8a8`, profile=`w8a8`, weight_precision=`int8-per-output-channel-affine`, activation_precision=`int8-per-input-channel-affine`, weight_quantization=`constexpr_affine_dequantize-int8-symmetric-per-output-channel`, activation_quantization=`quantize-dequantize-int8-symmetric-per-input-channel`, weight_conversion=`read-only-official-safetensors-to-coreml-w8a8-int8-per-output-channel-constexpr_affine_dequantize-int8-per-input-channel-quantize-dequantize-fp16-io`, index_signature=`82f3f730da3049869966e8964f23372768710d79f4b4664fc6e8fa2b3ed9c186`。
- `fp16` /props: requested_quant=`fp16`, effective_profile=`fp16`, profile=`fp16`, weight_precision=`fp16`, activation_precision=`fp16`, weight_quantization=`none`, activation_quantization=`None`, weight_conversion=`bf16-safetensors-to-coreml-fp16-no-lower-bit-requant`, index_signature=`4bcff2cc86a378c366768691a72d6d0ce171cf523e1db2400240403b8de80f6b`。
- `w8a16` /props: requested_quant=`w8a16`, effective_profile=`w8a16`, profile=`w8a16`, weight_precision=`int8-per-output-channel-affine`, activation_precision=`fp16`, weight_quantization=`constexpr_affine_dequantize-int8-symmetric-per-output-channel`, activation_quantization=`None`, weight_conversion=`read-only-official-safetensors-to-coreml-w8a16-int8-per-output-channel-constexpr_affine_dequantize-fp16-activation`, index_signature=`9446b3a55c7f41c8df55c221de06e4d9b47b28fb43d8be75e16a5936693d1ac9`。
- 对照 `w8a8_vs_fp16`: {"cache_key_w8a8": "fddb3d77c0825acf855911d95d74fc40810a4d6a7396ca9aaa35d2cd98cc47a5", "cache_key_fp16": "2cb5dfdb00b35dd0025c49e62e45c1fac1501b8b6d28596d47393b9334b1ba2c", "index_signature_w8a8_768": "82f3f730da3049869966e8964f23372768710d79f4b4664fc6e8fa2b3ed9c186", "index_signature_fp16_768": "4bcff2cc86a378c366768691a72d6d0ce171cf523e1db2400240403b8de80f6b", "weight_precision_w8a8": "int8-per-output-channel-affine", "activation_precision_w8a8": "int8-per-input-channel-affine", "weight_quantization_w8a8": "constexpr_affine_dequantize-int8-symmetric-per-output-channel", "activation_quantization_w8a8": "quantize-dequantize-int8-symmetric-per-input-channel", "activation_scale_decomposition_w8a8": "effective_per_input_channel_scale = fp16_pre_scale_mul(s0/sc_j) * scalar_mil_quantize_dequantize(scale=s0) * fp16_post_scale_mul(sc_j/s0)", "profile_w8a8": "w8a8", "effective_profile_w8a8": "w8a8", "weight_precision_fp16": "fp16", "activation_precision_fp16": "fp16", "weight_conversion_fp16": "bf16-safetensors-to-coreml-fp16-no-lower-bit-requant", "generated_w8a8": {"files": 11, "bytes": 581249892, "by_suffix": {"coremldata.bin": 479, "model.mil": 3855708, "weight.bin": 275511296, "model.mlmodel": 1260142, "Manifest.json": 617, "conversion_report.json": 11780, "embeddings.bf16": 268435456, "manifest.json": 3904, "tokenizer.json": 32170510}, "weight_bin_bytes": 275511296, "model_mil_bytes": 3855708, "model_mlmodel_bytes": 1260142, "manifest_bytes": 3904}, "generated_fp16": {"files": 11, "bytes": 849362037, "by_suffix": {"coremldata.bin": 504, "model.mil": 573307, "weight.bin": 547583232, "model.mlmodel": 585647, "Manifest.json": 617, "conversion_report.json": 8863, "embeddings.bf16": 268435456, "manifest.json": 3901, "tokenizer.json": 32170510}, "weight_bin_bytes": 547583232, "model_mil_bytes": 573307, "model_mlmodel_bytes": 585647, "manifest_bytes": 3901}}
- 对照 `w8a8_vs_w8a16`: {"cache_key_w8a8": "fddb3d77c0825acf855911d95d74fc40810a4d6a7396ca9aaa35d2cd98cc47a5", "cache_key_w8a16": "ecb63b132e07d0950202a59ba93718b219668404d3e2c6445d95374ddd912a4c", "index_signature_w8a8_768": "82f3f730da3049869966e8964f23372768710d79f4b4664fc6e8fa2b3ed9c186", "index_signature_w8a16_768": "9446b3a55c7f41c8df55c221de06e4d9b47b28fb43d8be75e16a5936693d1ac9", "activation_precision_w8a16": "fp16", "activation_quantization_w8a16": null, "effective_profile_w8a16": "w8a16", "generated_w8a8": {"files": 11, "bytes": 581249892, "by_suffix": {"coremldata.bin": 479, "model.mil": 3855708, "weight.bin": 275511296, "model.mlmodel": 1260142, "Manifest.json": 617, "conversion_report.json": 11780, "embeddings.bf16": 268435456, "manifest.json": 3904, "tokenizer.json": 32170510}, "weight_bin_bytes": 275511296, "model_mil_bytes": 3855708, "model_mlmodel_bytes": 1260142, "manifest_bytes": 3904}, "generated_w8a16": {"files": 11, "bytes": 577406172, "by_suffix": {"coremldata.bin": 504, "model.mil": 642066, "weight.bin": 275511296, "model.mlmodel": 632133, "Manifest.json": 617, "conversion_report.json": 9687, "embeddings.bf16": 268435456, "manifest.json": 3903, "tokenizer.json": 32170510}, "weight_bin_bytes": 275511296, "model_mil_bytes": 642066, "model_mlmodel_bytes": 632133, "manifest_bytes": 3903}}

## 汇总检查

- cli_help: True
- cli_checks: True
- source_unchanged: True
- w8a8_ready: True
- w8a8_native_9: True
- w8a8_mrl_36: True
- w8a8_overflow_recovery: True
- w8a8_calibration_audit: True
- w8a8_ane_ioreg: True
- all_passed=True

注意：延迟、批量吞吐、内存和 IOKit 归属为当前主机本次实测，不是跨机性能承诺；Core ML 编译计划/实际设备归属另见 /props 与 ioreg 快照。

## 本轮校准与实机调参记录

- 最终校准：官方 PyTorch FP32 forward 固定 57 条 raw-text corpus，per-input-channel symmetric int8；default margin=1.0、pooled margin=1.25（首次 margin=1.25/pooled=2.0 实机最小余弦 0.993678 未过；收紧 scale 后 9 条最小 0.996606，MRL 36/36 PASS）。
- 实机分解：每输入通道有效 scale sc_j 分解为 fp16 pre-mul p_j=s0/sc_j、原生 scalar quantize/dequantize(scale=s0)、fp16 post-mul r_j=sc_j/s0；s0=sqrt(min(sc_j)*max(sc_j))（fp16），实测 s0∈[0.001887,0.7832]、pre-mul≤34.82、post-mul∈[0.02872,34.80]，所有非零量化级/乘积均为 fp16 normal（无 subnormal/overflow）。
- 权重仍为 218 个官方 BF16 源张量→241 个 int8 per-output-channel constexpr_affine_dequantize；activation 精确到逐输入通道 int8 格点，仅使用 ANE 接受的 scalar q/dq + fp16 mul。
- 冷准备（最终 margin 实机服务日志实测）：conversion≈1473.980ms、compile≈395.216ms、load≈11424.442ms、validate≈0.014ms、total≈37044.515ms；就绪到 /health 200≈37826.986ms（含监听/加载后检查）；冷启动进程约40ms采样峰值 RSS 1,307,456 KiB / phys_footprint 793,825 KiB（含转换/编译/加载全过程，属观测峰值非硬件计数器）。
- 热复用：同内容寻址缓存 pack-only 命中 decision=hit/compile_calls=0/conversion_calls=0，validate=282.181ms/load=166.925ms/total=1327.202ms（日志见 .w8a8.pack-only.json）。
- fp16/w8a16 对照基线来自前一轮完整采集（旧二进制仅未含最终 W8A8 margin 常量；源模型、W8A16/fp16 缓存键与编译产物未变）；最终 w8a8 证据二进制 SHA-256 见上。
