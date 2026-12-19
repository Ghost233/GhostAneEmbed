# T31b 私有 ANE · W4A16 实测证据（WeMM-Embedding-Omni-0.9B）

工单：Ghost233/GhostAneEmbed#43（关联 Home Repo 总 issue #13，用户故事 14、20）。

- 采集时间（UTC）：2026-12-19T02:18:47Z
- 机器/系统：arm64 / macOS-27.2.1-arm64-arm-64bit
- 引擎二进制：/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t31b-private-ane-w4a16/build/ghost-ane-embed（sha256 bb08484dfaeb4bbfaa71b29aac826509f10214d59e6aaf291463ebac8f567adb）
- 基准 HEAD：763d89c058b44c88210d65da18ed3e5d283b112cef683c639983a19ecd4df881
- 只读模型源：/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official；只读源前后大小/mtime/小文件 SHA-256 完全一致：True
- 同源 CPU FP32 反量化参考：/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t31b-private-ane-w4a16/tools/t31b_reference/references/WeMM-W4A16-cpu-fp32-dequant（外部 PyTorch 官方模型前向，权重由独立解码 .w4a16 包反量化为 CPU FP32，非引擎计算）；维度 [64, 128, 256, 512, 1024]
- 官方 PyTorch 参考（辅助信息，仅用于 fp16/w8a16 门限与 W4 对照展示）：/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t31b-private-ane-w4a16/tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B
- 运行时：ghost-ane-embed 原生进程零 Python 依赖；Python 仅用于外部验收参考采集/HTTP 驱动。

## 语义与实现结论

- 实际档位：`--ane-quant w4a16` 仅在 WeMM 私有 ANE 后端启用；requested_quant=w4a16、effective_profile=profile=ane-w4a16+cpu-fp32、source_dtype=bf16-safetensors。
- 压缩存储 vs 实际算术：权重以 signed int4（每字节 2 个 nibble，偶数输入低 nibble、奇数输入高 nibble）打包存储，每个输出通道一个 fp16 scale = fp16(max_abs(row)/7)，q=round_half_to_even(w/scale) clamp [-7,7]；每个 ANE weight.bin 只存 int4 packed qweight（type=8）与 fp16 per-output-channel scale（type=1），MIL 用原生 iOS18 `constexpr_blockwise_shift_scale` 解压成 FP16 conv 权重。实际卷积/激活算术是 FP16（A16），不是 W8A16/FP16 存储冒充。
- 激活：输入 FP32 IOSurface 在 MIL 中 cast 到 FP16 后进行 1x1 FP16 卷积；24 层 96 内核实际由私有 ANE 评估。
- 分组/通道事实：私有 `_ANEInMemoryModel` 探针证实 blockwise int4 的 per-output-channel scale `[out,1,1,1]` 可编译加载求值；更细的多块 scale `[out,in/group,1,1]`（如 [out,2,1,1]，已与 coremltools 9.0 生成 MIL 逐字符核对）被私有编译器以 InvalidMILProgram 拒绝，故实际档位如实报告 int4-per-output-channel，不虚称 group32。
- 错误组合：Gemma Core ML + w4a16 明确拒绝（exit 1，仅 WeMM 私有 ANE 实现）；w8a8 保留未实现仍明确拒绝；未知/缺失/重复/self-check 组合按退出码 2 拒绝。
- 缓存与签名：w4a16 使用独立 wemm-ane-w4a16 目录、格式版本 wemm-ane-w4a16-repack-v1、缓存键、index 身份、manifest effective_profile 与 .w4a16 权重 blob；original/fp16 保留 wemm-ane-fp16，w8a16 保留 wemm-ane-w8a16/.w8a16；IndexSignature 绑定实际 profile 与 requested_quant=w4a16。

## CLI 逐项输入 / 预期 / 实际

| 输入 | 预期 | 实际退出码 | 结果 |
| --- | --- | --- | --- |
| --help | exit 0; documents original/fp16/auto/w8a16/w4a16, private ANE int4 per-output-channel weights/fp16 activations, isolated wemm-ane-w4a16 cache, reserved w8a8 rejection | 0 | PASS |
| --ane-quant w8a8 --version | exit 1; explicit reserved/unsupported diagnostic naming original/fp16/auto/w8a16/w4a16 | 1 | PASS |
| --ane-quant 'bogus' | exit 2; unknown value usage error | 2 | PASS |
| --ane-quant 'FP16' | exit 2; unknown value usage error | 2 | PASS |
| --ane-quant 'w4a16 ' | exit 2; unknown value usage error | 2 | PASS |
| --ane-quant (missing value) | exit 2; diagnostic/behavior matches | 2 | PASS |
| --ane-quant fp16 --ane-quant original (duplicate) | exit 2; diagnostic/behavior matches | 2 | PASS |
| --ane-quant w4a16 --self-check -m /nonexistent | exit 2; diagnostic/behavior matches | 2 | PASS |
| --ane-quant w4a16 --version | exit 0; diagnostic/behavior matches | 0 | PASS |
| --ane-quant w8a16 --version | exit 0; diagnostic/behavior matches | 0 | PASS |
| --pack-only -m <EmbeddingGemma 2 Core ML package> --ane-quant w4a16 | exit 1; explicit diagnostic: w4a16 not supported by Gemma Core ML backend, only WeMM private ANE; no Core ML cache prepared | 1 | PASS |

## 参考准备阶段（引擎 pack-only 生成真实 .w4a16 包 → 外部 PyTorch 同源反量化参考）

- pack-only exit=0；dequant_reference exit=0。

## 档位、签名、字段与缓存隔离

| 运行 | requested_quant | 实际 profile / effective_profile | source_dtype | weight_precision | activation_precision | weight_quantization | ready_ms | cache 决策 | cache_key | /props 签名 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| w4a16_cold | w4a16 | ane-w4a16+cpu-fp32 / ane-w4a16+cpu-fp32 | bf16-safetensors | int4-per-output-channel-symmetric | fp16 | constexpr_blockwise_shift_scale-int4-symmetric-per-output-channel | 7592.2 | false/miss_prepared | 93ee65e3426d03f1... | e3ddeb14598c2f618527fa77... |
| w4a16_warm | w4a16 | ane-w4a16+cpu-fp32 / ane-w4a16+cpu-fp32 | bf16-safetensors | int4-per-output-channel-symmetric | fp16 | constexpr_blockwise_shift_scale-int4-symmetric-per-output-channel | 5954.4 | true/hit | 93ee65e3426d03f1... | e3ddeb14598c2f618527fa77... |
| fp16_cold | fp16 | ane-fp16+cpu-fp32 / ane-fp16+cpu-fp32 | bf16-safetensors | fp16 | fp16 | none | 11536.4 | false/miss_prepared | 3d36c707e89ac9f1... | 5f752279841453cf37f43f6e... |
| fp16_warm | fp16 | ane-fp16+cpu-fp32 / ane-fp16+cpu-fp32 | bf16-safetensors | fp16 | fp16 | none | 9053.4 | true/hit | 3d36c707e89ac9f1... | 5f752279841453cf37f43f6e... |
| w8a16_cold | w8a16 | ane-w8a16+cpu-fp32 / ane-w8a16+cpu-fp32 | bf16-safetensors | int8-per-output-channel-symmetric | fp16 | constexpr_affine_dequantize-int8-symmetric-per-output-channel | 9457.3 | false/miss_prepared | 89f455feea8e2bdf... | c6260ca9301d212df08e81c8... |
| w8a16_warm | w8a16 | ane-w8a16+cpu-fp32 / ane-w8a16+cpu-fp32 | bf16-safetensors | int8-per-output-channel-symmetric | fp16 | constexpr_affine_dequantize-int8-symmetric-per-output-channel | 7050.1 | true/hit | 89f455feea8e2bdf... | c6260ca9301d212df08e81c8... |
| w4a16_tamper_recovered | w4a16 | ane-w4a16+cpu-fp32 / ane-w4a16+cpu-fp32 | bf16-safetensors | int4-per-output-channel-symmetric | fp16 | constexpr_blockwise_shift_scale-int4-symmetric-per-output-channel | 10290.3 | false/miss_prepared | 93ee65e3426d03f1... | e3ddeb14598c2f618527fa77... |

### 五维 MRL IndexSignature（/props）

| 运行 | 64 | 128 | 256 | 512 | 1024 |
| --- | --- | --- | --- | --- | --- |
| w4a16_cold | 24819a1c498440279b893e30... | 8c7a707466f350a627eebf5c... | 4a8be9fa0406be7429a47017... | a8530a78181d330fa2db2ab2... | e3ddeb14598c2f618527fa77... |
| w4a16_warm | 24819a1c498440279b893e30... | 8c7a707466f350a627eebf5c... | 4a8be9fa0406be7429a47017... | a8530a78181d330fa2db2ab2... | e3ddeb14598c2f618527fa77... |
| fp16_cold | 32d121d5b4a3d8fef2f80760... | caf2d9d2a184b3e015d42589... | 9bffc1661bcfc435783ed9be... | 8f181bce6e21d2234bd0ee2d... | 5f752279841453cf37f43f6e... |
| fp16_warm | 32d121d5b4a3d8fef2f80760... | caf2d9d2a184b3e015d42589... | 9bffc1661bcfc435783ed9be... | 8f181bce6e21d2234bd0ee2d... | 5f752279841453cf37f43f6e... |
| w8a16_cold | c43b2be4bb4d7b1dc448feea... | 00b3b51449bfd3b94bdfee07... | 36b614fb216b58939e0bfdca... | 0c983ca0a0a84993d6ca95dc... | c6260ca9301d212df08e81c8... |
| w8a16_warm | c43b2be4bb4d7b1dc448feea... | 00b3b51449bfd3b94bdfee07... | 36b614fb216b58939e0bfdca... | 0c983ca0a0a84993d6ca95dc... | c6260ca9301d212df08e81c8... |
| w4a16_tamper_recovered | 24819a1c498440279b893e30... | 8c7a707466f350a627eebf5c... | 4a8be9fa0406be7429a47017... | a8530a78181d330fa2db2ab2... | e3ddeb14598c2f618527fa77... |

### W4A16 manifest 字段与权重体积

- manifest：format_version=wemm-ane-w4a16-repack-v1，profile=ane-w4a16+cpu-fp32，effective_profile=ane-w4a16+cpu-fp32，requested_quant=w4a16，weight_precision=int4-per-output-channel-symmetric，activation_precision=fp16，weight_quantization=constexpr_blockwise_shift_scale-int4-symmetric-per-output-channel，weight_storage=int4-packed-qweight+fp16-per-output-channel-scale
- manifest 体积：cached_weight_bytes=249609600，fp16_equivalent_weight_bytes=995229696，weight_blob_reduction_ratio=0.749193979035；磁盘 96 个 .w4a16 blob 总字节=249609600，逐 kernel 头部+payload 校验=True
- 同机对照体积：w4a16 249,609,600 B（约 0.502 B/weight，较 fp16 降低 74.92%，约为 w8a16 498,416,256 B 的 50.1%）；fp16 995,229,696 B。
- w4a16 prepared: ghost-ane-embed: wemm ANE trunk prepared: layers=24 (gdn=18 full_attention=6) kernels=96 profile=ane-w4a16+cpu-fp32 bucket=64 output_dim=1024 tokenizer_load_ms=233.7 weight_prepare_ms=1508.8 ane_compile_ms=3888.4 ane_load_ms=635.8 total_prepare_ms=7550.4 peak_rss_mb=2312.3 cache_hit=false cache_enabled=1 cache_status=miss_prepared cache_key=93ee65e3426d03f10600a9bd859c6d5acecc6eb5bec62a3bb22ad1c7f61f2390 cache_lookup_ms=0.3 weights_hash_ms=977.5 cache_read_ms=0.0 cache_write_ms=176.6 source_weights_sha256=31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34 weight_precision=int4-per-output-channel-symmetric activation_precision=fp16 weight_quantization=constexpr_blockwise_shift_scale-int4-symmetric-per-output-channel weight_storage=int4-packed-qweight+fp16-per-output-channel-scale-ane-weight-file-blockwise-shift-scale cached_weight_bytes=249609600 fp16_equivalent_weight_bytes=995229696 weight_blob_reduction_ratio=0.749194
- w4a16 warm prepared: ghost-ane-embed: wemm ANE trunk prepared: layers=24 (gdn=18 full_attention=6) kernels=96 profile=ane-w4a16+cpu-fp32 bucket=64 output_dim=1024 tokenizer_load_ms=240.0 weight_prepare_ms=700.5 ane_compile_ms=4044.3 ane_load_ms=637.7 total_prepare_ms=5903.5 peak_rss_mb=1309.1 cache_hit=true cache_enabled=1 cache_status=hit cache_key=93ee65e3426d03f10600a9bd859c6d5acecc6eb5bec62a3bb22ad1c7f61f2390 cache_lookup_ms=1.1 weights_hash_ms=0.0 cache_read_ms=56.8 cache_write_ms=0.0 source_weights_sha256=31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34 weight_precision=int4-per-output-channel-symmetric activation_precision=fp16 weight_quantization=constexpr_blockwise_shift_scale-int4-symmetric-per-output-channel weight_storage=int4-packed-qweight+fp16-per-output-channel-scale-ane-weight-file-blockwise-shift-scale cached_weight_bytes=249609600 fp16_equivalent_weight_bytes=995229696 weight_blob_reduction_ratio=0.749194
- w4a16 quant: ghost-ane-embed: wemm ane quant: requested_quant=w4a16 source_dtype=bf16-safetensors effective_profile=ane-w4a16+cpu-fp32 profile=ane-w4a16+cpu-fp32 weight_conversion=bf16-source-to-ane-w4a16-per-output-channel-int4-packed-weights-fp16-activations weight_precision=int4-per-output-channel-symmetric activation_precision=fp16 weight_storage=int4-packed-qweight+fp16-per-output-channel-scale-ane-weight-file-blockwise-shift-scale
- w4a16 kernels: ghost-ane-embed: wemm ANE kernels: device=ane+cpu profile=ane-w4a16+cpu-fp32 trunk_ane=24_layers_all_linear_mlp gdn_state_dtype=fp32 cpu_aux=gdn_recurrence_attention_softmax_rope_rmsnorm_gate_residual_embedding_lookup_pooling formal_ane_success=true weight_precision=int4-per-output-channel-symmetric activation_precision=fp16
- w4a16 96 个内核逐条日志中带 weight_precision=int4-per-output-channel-symmetric 的记录数：96。

## 参考向量逐项输入 / 预期 / 实际（冷启动 + 热启动，MRL 全维）

### w4a16_cold

| 用例 | 维度 | 状态 | 有限 | L2 范数 | 范数误差 | 同源反量化参考余弦 | 门限 | 官方参考余弦（辅助） | 字段匹配 | 实际 profile | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-basic | 64 | 200 | True | 1.000382838 | 3.828e-04 | 0.999986213774 | 0.995 | 0.935661262370 | True | ane-w4a16+cpu-fp32 | PASS |
| text-en-basic | 128 | 200 | True | 1.000110895 | 1.109e-04 | 0.999988021728 | 0.995 | 0.920774975169 | True | ane-w4a16+cpu-fp32 | PASS |
| text-en-basic | 256 | 200 | True | 0.999970123 | 2.988e-05 | 0.999984206021 | 0.995 | 0.908243173618 | True | ane-w4a16+cpu-fp32 | PASS |
| text-en-basic | 512 | 200 | True | 0.999910806 | 8.919e-05 | 0.999983117525 | 0.995 | 0.898182440323 | True | ane-w4a16+cpu-fp32 | PASS |
| text-en-basic | 1024 | 200 | True | 0.999755578 | 2.444e-04 | 0.999981451755 | 0.995 | 0.889509056522 | True | ane-w4a16+cpu-fp32 | PASS |
| text-zh-basic | 64 | 200 | True | 1.000474826 | 4.748e-04 | 0.999993291344 | 0.995 | 0.951017270434 | True | ane-w4a16+cpu-fp32 | PASS |
| text-zh-basic | 128 | 200 | True | 0.999787571 | 2.124e-04 | 0.999990260315 | 0.995 | 0.943536639325 | True | ane-w4a16+cpu-fp32 | PASS |
| text-zh-basic | 256 | 200 | True | 1.000230727 | 2.307e-04 | 0.999988667684 | 0.995 | 0.933160719638 | True | ane-w4a16+cpu-fp32 | PASS |
| text-zh-basic | 512 | 200 | True | 1.000068800 | 6.880e-05 | 0.999989057842 | 0.995 | 0.919212626116 | True | ane-w4a16+cpu-fp32 | PASS |
| text-zh-basic | 1024 | 200 | True | 0.999928368 | 7.163e-05 | 0.999989604790 | 0.995 | 0.908816044029 | True | ane-w4a16+cpu-fp32 | PASS |
| text-mixed-short | 64 | 200 | True | 1.000332141 | 3.321e-04 | 0.999990436452 | 0.995 | 0.896940639109 | True | ane-w4a16+cpu-fp32 | PASS |
| text-mixed-short | 128 | 200 | True | 0.999652951 | 3.470e-04 | 0.999987463901 | 0.995 | 0.881573035466 | True | ane-w4a16+cpu-fp32 | PASS |
| text-mixed-short | 256 | 200 | True | 0.999571841 | 4.282e-04 | 0.999985484459 | 0.995 | 0.883852341440 | True | ane-w4a16+cpu-fp32 | PASS |
| text-mixed-short | 512 | 200 | True | 0.999894322 | 1.057e-04 | 0.999982249614 | 0.995 | 0.865643418046 | True | ane-w4a16+cpu-fp32 | PASS |
| text-mixed-short | 1024 | 200 | True | 1.000212642 | 2.126e-04 | 0.999982591500 | 0.995 | 0.856710691392 | True | ane-w4a16+cpu-fp32 | PASS |

- 最小主参考余弦：0.999981451755；全部有限：True；全部通过：True。
- 官方参考余弦（仅辅助展示，不作为 W4A16 验收门限）：min=0.856710691392, max=0.951017270434。

### w4a16_warm

| 用例 | 维度 | 状态 | 有限 | L2 范数 | 范数误差 | 同源反量化参考余弦 | 门限 | 官方参考余弦（辅助） | 字段匹配 | 实际 profile | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-basic | 64 | 200 | True | 1.000382838 | 3.828e-04 | 0.999986213774 | 0.995 | 0.935661262370 | True | ane-w4a16+cpu-fp32 | PASS |
| text-en-basic | 128 | 200 | True | 1.000110895 | 1.109e-04 | 0.999988021728 | 0.995 | 0.920774975169 | True | ane-w4a16+cpu-fp32 | PASS |
| text-en-basic | 256 | 200 | True | 0.999970123 | 2.988e-05 | 0.999984206021 | 0.995 | 0.908243173618 | True | ane-w4a16+cpu-fp32 | PASS |
| text-en-basic | 512 | 200 | True | 0.999910806 | 8.919e-05 | 0.999983117525 | 0.995 | 0.898182440323 | True | ane-w4a16+cpu-fp32 | PASS |
| text-en-basic | 1024 | 200 | True | 0.999755578 | 2.444e-04 | 0.999981451755 | 0.995 | 0.889509056522 | True | ane-w4a16+cpu-fp32 | PASS |
| text-zh-basic | 64 | 200 | True | 1.000474826 | 4.748e-04 | 0.999993291344 | 0.995 | 0.951017270434 | True | ane-w4a16+cpu-fp32 | PASS |
| text-zh-basic | 128 | 200 | True | 0.999787571 | 2.124e-04 | 0.999990260315 | 0.995 | 0.943536639325 | True | ane-w4a16+cpu-fp32 | PASS |
| text-zh-basic | 256 | 200 | True | 1.000230727 | 2.307e-04 | 0.999988667684 | 0.995 | 0.933160719638 | True | ane-w4a16+cpu-fp32 | PASS |
| text-zh-basic | 512 | 200 | True | 1.000068800 | 6.880e-05 | 0.999989057842 | 0.995 | 0.919212626116 | True | ane-w4a16+cpu-fp32 | PASS |
| text-zh-basic | 1024 | 200 | True | 0.999928368 | 7.163e-05 | 0.999989604790 | 0.995 | 0.908816044029 | True | ane-w4a16+cpu-fp32 | PASS |
| text-mixed-short | 64 | 200 | True | 1.000332141 | 3.321e-04 | 0.999990436452 | 0.995 | 0.896940639109 | True | ane-w4a16+cpu-fp32 | PASS |
| text-mixed-short | 128 | 200 | True | 0.999652951 | 3.470e-04 | 0.999987463901 | 0.995 | 0.881573035466 | True | ane-w4a16+cpu-fp32 | PASS |
| text-mixed-short | 256 | 200 | True | 0.999571841 | 4.282e-04 | 0.999985484459 | 0.995 | 0.883852341440 | True | ane-w4a16+cpu-fp32 | PASS |
| text-mixed-short | 512 | 200 | True | 0.999894322 | 1.057e-04 | 0.999982249614 | 0.995 | 0.865643418046 | True | ane-w4a16+cpu-fp32 | PASS |
| text-mixed-short | 1024 | 200 | True | 1.000212642 | 2.126e-04 | 0.999982591500 | 0.995 | 0.856710691392 | True | ane-w4a16+cpu-fp32 | PASS |

- 最小主参考余弦：0.999981451755；全部有限：True；全部通过：True。
- 官方参考余弦（仅辅助展示，不作为 W4A16 验收门限）：min=0.856710691392, max=0.951017270434。

### fp16_cold

| 用例 | 维度 | 状态 | 有限 | L2 范数 | 范数误差 | 参考余弦 | 门限 | 字段匹配 | 实际 profile | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-basic | 64 | 200 | True | 0.999804639 | 1.954e-04 | 0.999948536740 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |
| text-en-basic | 128 | 200 | True | 0.999802439 | 1.976e-04 | 0.999925957589 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |
| text-en-basic | 256 | 200 | True | 0.999534536 | 4.655e-04 | 0.999905721692 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |
| text-en-basic | 512 | 200 | True | 0.999194616 | 8.054e-04 | 0.999884404461 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |
| text-en-basic | 1024 | 200 | True | 0.999968836 | 3.116e-05 | 0.999880200351 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 64 | 200 | True | 0.999580269 | 4.197e-04 | 0.999957185820 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 128 | 200 | True | 1.000366201 | 3.662e-04 | 0.999936724125 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 256 | 200 | True | 1.000168233 | 1.682e-04 | 0.999920943474 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 512 | 200 | True | 1.000056241 | 5.624e-05 | 0.999913044503 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 1024 | 200 | True | 1.000102553 | 1.026e-04 | 0.999906088653 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 64 | 200 | True | 1.000127305 | 1.273e-04 | 0.999927040063 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 128 | 200 | True | 0.999981736 | 1.826e-05 | 0.999903183957 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 256 | 200 | True | 1.000120378 | 1.204e-04 | 0.999906221747 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 512 | 200 | True | 1.000024808 | 2.481e-05 | 0.999896569957 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 1024 | 200 | True | 1.000040831 | 4.083e-05 | 0.999889235511 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |

- 最小主参考余弦：0.999880200351；全部有限：True；全部通过：True。

### fp16_warm

| 用例 | 维度 | 状态 | 有限 | L2 范数 | 范数误差 | 参考余弦 | 门限 | 字段匹配 | 实际 profile | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-basic | 64 | 200 | True | 0.999804639 | 1.954e-04 | 0.999948536740 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |
| text-en-basic | 128 | 200 | True | 0.999802439 | 1.976e-04 | 0.999925957589 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |
| text-en-basic | 256 | 200 | True | 0.999534536 | 4.655e-04 | 0.999905721692 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |
| text-en-basic | 512 | 200 | True | 0.999194616 | 8.054e-04 | 0.999884404461 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |
| text-en-basic | 1024 | 200 | True | 0.999968836 | 3.116e-05 | 0.999880200351 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 64 | 200 | True | 0.999580269 | 4.197e-04 | 0.999957185820 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 128 | 200 | True | 1.000366201 | 3.662e-04 | 0.999936724125 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 256 | 200 | True | 1.000168233 | 1.682e-04 | 0.999920943474 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 512 | 200 | True | 1.000056241 | 5.624e-05 | 0.999913044503 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 1024 | 200 | True | 1.000102553 | 1.026e-04 | 0.999906088653 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 64 | 200 | True | 1.000127305 | 1.273e-04 | 0.999927040063 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 128 | 200 | True | 0.999981736 | 1.826e-05 | 0.999903183957 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 256 | 200 | True | 1.000120378 | 1.204e-04 | 0.999906221747 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 512 | 200 | True | 1.000024808 | 2.481e-05 | 0.999896569957 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 1024 | 200 | True | 1.000040831 | 4.083e-05 | 0.999889235511 | 0.999 | True | ane-fp16+cpu-fp32 | PASS |

- 最小主参考余弦：0.999880200351；全部有限：True；全部通过：True。

### w8a16_cold

| 用例 | 维度 | 状态 | 有限 | L2 范数 | 范数误差 | 参考余弦 | 门限 | 字段匹配 | 实际 profile | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-basic | 64 | 200 | True | 0.999458530 | 5.415e-04 | 0.999792438616 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |
| text-en-basic | 128 | 200 | True | 1.000424095 | 4.241e-04 | 0.999701131414 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |
| text-en-basic | 256 | 200 | True | 0.999515665 | 4.843e-04 | 0.999640830814 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |
| text-en-basic | 512 | 200 | True | 1.000447427 | 4.474e-04 | 0.999594354243 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |
| text-en-basic | 1024 | 200 | True | 1.000037407 | 3.741e-05 | 0.999516818916 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |
| text-zh-basic | 64 | 200 | True | 0.999915920 | 8.408e-05 | 0.999883240204 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |
| text-zh-basic | 128 | 200 | True | 1.000099577 | 9.958e-05 | 0.999830028441 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |
| text-zh-basic | 256 | 200 | True | 0.999768765 | 2.312e-04 | 0.999737906391 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |
| text-zh-basic | 512 | 200 | True | 1.000022001 | 2.200e-05 | 0.999684763563 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |
| text-zh-basic | 1024 | 200 | True | 1.000240726 | 2.407e-04 | 0.999645904790 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |
| text-mixed-short | 64 | 200 | True | 1.001056146 | 1.056e-03 | 0.999770323911 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |
| text-mixed-short | 128 | 200 | True | 1.000450964 | 4.510e-04 | 0.999659691401 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |
| text-mixed-short | 256 | 200 | True | 1.000224932 | 2.249e-04 | 0.999560763848 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |
| text-mixed-short | 512 | 200 | True | 1.000024694 | 2.469e-05 | 0.999497334979 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |
| text-mixed-short | 1024 | 200 | True | 1.000143604 | 1.436e-04 | 0.999451447401 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |

- 最小主参考余弦：0.999451447401；全部有限：True；全部通过：True。

### w8a16_warm

| 用例 | 维度 | 状态 | 有限 | L2 范数 | 范数误差 | 参考余弦 | 门限 | 字段匹配 | 实际 profile | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-basic | 64 | 200 | True | 0.999458530 | 5.415e-04 | 0.999792438616 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |
| text-en-basic | 128 | 200 | True | 1.000424095 | 4.241e-04 | 0.999701131414 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |
| text-en-basic | 256 | 200 | True | 0.999515665 | 4.843e-04 | 0.999640830814 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |
| text-en-basic | 512 | 200 | True | 1.000447427 | 4.474e-04 | 0.999594354243 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |
| text-en-basic | 1024 | 200 | True | 1.000037407 | 3.741e-05 | 0.999516818916 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |
| text-zh-basic | 64 | 200 | True | 0.999915920 | 8.408e-05 | 0.999883240204 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |
| text-zh-basic | 128 | 200 | True | 1.000099577 | 9.958e-05 | 0.999830028441 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |
| text-zh-basic | 256 | 200 | True | 0.999768765 | 2.312e-04 | 0.999737906391 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |
| text-zh-basic | 512 | 200 | True | 1.000022001 | 2.200e-05 | 0.999684763563 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |
| text-zh-basic | 1024 | 200 | True | 1.000240726 | 2.407e-04 | 0.999645904790 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |
| text-mixed-short | 64 | 200 | True | 1.001056146 | 1.056e-03 | 0.999770323911 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |
| text-mixed-short | 128 | 200 | True | 1.000450964 | 4.510e-04 | 0.999659691401 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |
| text-mixed-short | 256 | 200 | True | 1.000224932 | 2.249e-04 | 0.999560763848 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |
| text-mixed-short | 512 | 200 | True | 1.000024694 | 2.469e-05 | 0.999497334979 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |
| text-mixed-short | 1024 | 200 | True | 1.000143604 | 1.436e-04 | 0.999451447401 | 0.995 | True | ane-w8a16+cpu-fp32 | PASS |

- 最小主参考余弦：0.999451447401；全部有限：True；全部通过：True。

### w4a16_tamper_recovered

| 用例 | 维度 | 状态 | 有限 | L2 范数 | 范数误差 | 同源反量化参考余弦 | 门限 | 官方参考余弦（辅助） | 字段匹配 | 实际 profile | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-basic | 64 | 200 | True | 1.000382838 | 3.828e-04 | 0.999986213774 | 0.995 | 0.935661262370 | True | ane-w4a16+cpu-fp32 | PASS |
| text-en-basic | 128 | 200 | True | 1.000110895 | 1.109e-04 | 0.999988021728 | 0.995 | 0.920774975169 | True | ane-w4a16+cpu-fp32 | PASS |
| text-en-basic | 256 | 200 | True | 0.999970123 | 2.988e-05 | 0.999984206021 | 0.995 | 0.908243173618 | True | ane-w4a16+cpu-fp32 | PASS |
| text-en-basic | 512 | 200 | True | 0.999910806 | 8.919e-05 | 0.999983117525 | 0.995 | 0.898182440323 | True | ane-w4a16+cpu-fp32 | PASS |
| text-en-basic | 1024 | 200 | True | 0.999755578 | 2.444e-04 | 0.999981451755 | 0.995 | 0.889509056522 | True | ane-w4a16+cpu-fp32 | PASS |
| text-zh-basic | 64 | 200 | True | 1.000474826 | 4.748e-04 | 0.999993291344 | 0.995 | 0.951017270434 | True | ane-w4a16+cpu-fp32 | PASS |
| text-zh-basic | 128 | 200 | True | 0.999787571 | 2.124e-04 | 0.999990260315 | 0.995 | 0.943536639325 | True | ane-w4a16+cpu-fp32 | PASS |
| text-zh-basic | 256 | 200 | True | 1.000230727 | 2.307e-04 | 0.999988667684 | 0.995 | 0.933160719638 | True | ane-w4a16+cpu-fp32 | PASS |
| text-zh-basic | 512 | 200 | True | 1.000068800 | 6.880e-05 | 0.999989057842 | 0.995 | 0.919212626116 | True | ane-w4a16+cpu-fp32 | PASS |
| text-zh-basic | 1024 | 200 | True | 0.999928368 | 7.163e-05 | 0.999989604790 | 0.995 | 0.908816044029 | True | ane-w4a16+cpu-fp32 | PASS |
| text-mixed-short | 64 | 200 | True | 1.000332141 | 3.321e-04 | 0.999990436452 | 0.995 | 0.896940639109 | True | ane-w4a16+cpu-fp32 | PASS |
| text-mixed-short | 128 | 200 | True | 0.999652951 | 3.470e-04 | 0.999987463901 | 0.995 | 0.881573035466 | True | ane-w4a16+cpu-fp32 | PASS |
| text-mixed-short | 256 | 200 | True | 0.999571841 | 4.282e-04 | 0.999985484459 | 0.995 | 0.883852341440 | True | ane-w4a16+cpu-fp32 | PASS |
| text-mixed-short | 512 | 200 | True | 0.999894322 | 1.057e-04 | 0.999982249614 | 0.995 | 0.865643418046 | True | ane-w4a16+cpu-fp32 | PASS |
| text-mixed-short | 1024 | 200 | True | 1.000212642 | 2.126e-04 | 0.999982591500 | 0.995 | 0.856710691392 | True | ane-w4a16+cpu-fp32 | PASS |

- 最小主参考余弦：0.999981451755；全部有限：True；全部通过：True。
- 官方参考余弦（仅辅助展示，不作为 W4A16 验收门限）：min=0.856710691392, max=0.951017270434。

## W4A16 与 fp16 / w8a16 实测输出对照

| 用例 | 维度 | w4a16 vs fp16 余弦 | w4a16 vs w8a16 余弦 |
| --- | --- | --- | --- |
| text-en-basic | 64 | 0.936306656529 | 0.933205238424 |
| text-en-basic | 128 | 0.921317169657 | 0.918126747328 |
| text-en-basic | 256 | 0.908552951559 | 0.905954689310 |
| text-en-basic | 512 | 0.898495874309 | 0.896349287269 |
| text-en-basic | 1024 | 0.889730666091 | 0.887919422194 |
| text-zh-basic | 64 | 0.950805276213 | 0.951033774937 |
| text-zh-basic | 128 | 0.943490221639 | 0.943271985450 |
| text-zh-basic | 256 | 0.932971896818 | 0.932806528775 |
| text-zh-basic | 512 | 0.918755976644 | 0.918691208949 |
| text-zh-basic | 1024 | 0.908640007923 | 0.908423552469 |
| text-mixed-short | 64 | 0.895825545550 | 0.893971988516 |
| text-mixed-short | 128 | 0.880607822963 | 0.879978204522 |
| text-mixed-short | 256 | 0.883046735868 | 0.882631771129 |
| text-mixed-short | 512 | 0.865213327761 | 0.864728061811 |
| text-mixed-short | 1024 | 0.856145946166 | 0.856201956396 |

- w4a16 冷/热向量最大绝对差：0.000000000；热启动 cache_hit=true cache_status=hit。
- pack-only 暖复用：exit=0，解析报告=True，cache_hit=True，cache_key 与 w4a16 服务一致=True，requested_quant=w4a16，effective_profile=ane-w4a16+cpu-fp32，weight_precision=int4-per-output-channel-symmetric。
- 跨档位误标：把 w4a16 manifest requested_quant 改为 fp16 后重启 w4a16：ready=True，cache_hit=false，重建后 manifest 恢复 requested_quant=w4a16=True，向量匹配冷启动=True。

## 性能、内存与延迟分项（同机、同缓存热启动、同输入）

| 指标 | w4a16 warm | w8a16 warm | fp16 warm |
| --- | --- | --- | --- |
| 准备：total_prepare_ms | 5903.500000 | 7015.300000 | 9012.400000 |
| 准备：weight_prepare_ms | 700.500000 | 989.100000 | 1753.900000 |
| 准备：ane_compile_ms | 4044.300000 | 4858.300000 | 5988.900000 |
| 准备：ane_load_ms | 637.700000 | 695.000000 | 783.000000 |
| 准备：cache_read_ms | 56.800000 | 83.900000 | 130.500000 |
| 准备：peak_rss_mb | 1309.100000 | 1327.400000 | 1303.300000 |
| 准备日志 cached_weight_bytes | 249609600.000000 | 498416256.000000 | 995229696.000000 |
| 准备日志 fp16_equivalent_weight_bytes | 995229696.000000 | 995229696.000000 | 995229696.000000 |
| 准备日志 weight_blob_reduction_ratio | 0.749194 | 0.499195 | 0.000000 |
| 就绪墙钟 ready_wall_ms | 5958.108666 | 7053.339541 | 9056.567958 |
| cold prepared peak_rss_mb（冷启动准备） | 2312.300000 | 2316.600000 | 2322.700000 |
| cold total_prepare_ms | 7550.400000 | 9415.400000 | 11498.700000 |
| cold ane_compile_ms | 3888.400000 | 5199.100000 | 7129.800000 |

### 单条短文本 hello world

| 指标 | w4a16 warm | w8a16 warm | fp16 warm |
| --- | --- | --- | --- |
| HTTP 往返 p50 ms | 57.096291 | 39.716313 | 47.160105 |
| HTTP 往返 p95 ms | 123.320798 | 58.516629 | 59.976370 |
| HTTP 往返 p99 ms | 138.574645 | 71.527414 | 63.596492 |
| server total_ms p50 | 55.640000 | 38.901500 | 46.172000 |
| server total_ms p95 | 122.495650 | 55.581550 | 58.780300 |
| ane_eval_ms p50 | 22.080500 | 15.901000 | 20.310500 |
| ane_pack_ms p50 | 4.540500 | 3.871500 | 4.133500 |
| ane_unpack_ms p50 | 10.858500 | 7.258000 | 8.376000 |
| cpu_aux_ms p50 | 15.691500 | 11.669500 | 13.027500 |
| forward_ms p50 | 55.597000 | 38.863500 | 46.133500 |
| peak_rss_mb max | 1309.100000 | 1327.400000 | 1303.300000 |
| effective_vectors_per_s |  |  |  |
| effective_tokens_per_s |  |  |  |
| server line_count | 60 | 60 | 60 |

### 批量 3 条独立文本（有效吞吐）

| 指标 | w4a16 warm | w8a16 warm | fp16 warm |
| --- | --- | --- | --- |
| HTTP 往返 p50 ms | 226.108209 | 188.411084 | 193.637354 |
| HTTP 往返 p95 ms | 284.264327 | 209.864215 | 218.103590 |
| HTTP 往返 p99 ms | 284.367465 | 261.750143 | 226.449751 |
| server total_ms p50 | 63.631000 | 54.021500 | 54.169000 |
| server total_ms p95 | 122.240300 | 96.692050 | 96.912700 |
| ane_eval_ms p50 | 18.773500 | 18.079000 | 20.924500 |
| ane_pack_ms p50 | 6.194500 | 5.261500 | 5.162000 |
| ane_unpack_ms p50 | 12.090500 | 9.488500 | 9.145500 |
| cpu_aux_ms p50 | 24.337000 | 19.984000 | 19.375500 |
| forward_ms p50 | 63.593000 | 53.944000 | 54.080500 |
| peak_rss_mb max | 1309.100000 | 1327.400000 | 1303.300000 |
| effective_vectors_per_s | 13.269751 | 15.597016 | 15.283001 |
| effective_tokens_per_s | 185.776517 | 218.358227 | 213.962019 |
| server line_count | 60 | 60 | 60 |

### 长文本代表（37 tokens 桶 64）

| 指标 | w4a16 warm | w8a16 warm | fp16 warm |
| --- | --- | --- | --- |
| HTTP 往返 p50 ms | 140.014708 | 133.499292 | 135.737792 |
| HTTP 往返 p95 ms | 212.462087 | 146.014513 | 145.146225 |
| HTTP 往返 p99 ms | 234.563584 | 146.739736 | 149.866045 |
| server total_ms p50 | 139.204000 | 132.449000 | 134.914000 |
| server total_ms p95 | 193.658100 | 144.682600 | 144.079600 |
| ane_eval_ms p50 | 19.498000 | 20.470000 | 24.306000 |
| ane_pack_ms p50 | 14.231000 | 12.430000 | 12.908000 |
| ane_unpack_ms p50 | 22.090000 | 21.831000 | 22.317000 |
| cpu_aux_ms p50 | 77.101000 | 76.247000 | 74.285000 |
| forward_ms p50 | 139.098000 | 132.272000 | 134.799000 |
| peak_rss_mb max | 1309.100000 | 1327.400000 | 1303.300000 |
| effective_vectors_per_s |  |  |  |
| effective_tokens_per_s |  |  |  |
| server line_count | 15 | 15 | 15 |

- w4a16 单条 n=60，批量 20 批×3 向量 = 60 向量/840 tokens，长文本 n=15（usage {'prompt_tokens': 37, 'total_tokens': 37}）。
- fp16 单条 n=60，批量 20 批×3 向量 = 60 向量/840 tokens，长文本 n=15（usage {'prompt_tokens': 37, 'total_tokens': 37}）。
- w8a16 单条 n=60，批量 20 批×3 向量 = 60 向量/840 tokens，长文本 n=15（usage {'prompt_tokens': 37, 'total_tokens': 37}）。
- 进程 RSS 采样（ps rss KB）：w4a16 warm {'before_single': None, 'after_phases': None}；w8a16 warm {'before_single': None, 'after_phases': None}；fp16 warm {'before_single': None, 'after_phases': None}。
- 超长拒绝恢复：w4a16 overlong status=400，后续合法请求恢复=True；fp16 overlong status=400，恢复=True；w8a16 overlong status=400，恢复=True。
- 以上性能为本机同条件实测描述性数据，不是绝对上限；未以未实测的加速假设替代记录。

## 媒体模态 smoke（真实 W4A16 服务 HTTP，可选）

- `/props` modalities=['text', 'image', 'audio']；profile=ane-w4a16+cpu-fp32；weight_precision=int4-per-output-channel-symmetric；activation_precision=fp16；weight_quantization=constexpr_blockwise_shift_scale-int4-symmetric-per-output-channel；weight_storage=int4-packed-qweight+fp16-per-output-channel-scale-ane-weight-file-blockwise-shift-scale。
- image+text：HTTP 200，dim=1024，finite=True，L2=0.9998601582910164，usage={'prompt_tokens': 74, 'total_tokens': 74}，requested_quant=w4a16，effective_profile=ane-w4a16+cpu-fp32，weight_precision=int4-per-output-channel-symmetric，activation_precision=fp16。
- audio+text：HTTP 200，dim=1024，finite=True，L2=1.0000212246547895，usage={'prompt_tokens': 167, 'total_tokens': 167}，requested_quant=w4a16，effective_profile=ane-w4a16+cpu-fp32，weight_precision=int4-per-output-channel-symmetric，activation_precision=fp16。
- 文本恢复：HTTP 200，ok=True；服务 exit_code=0；smoke PASS=True。媒体塔保持 CPU FP32（日志 vision_device/audio_device=cpu），仅文本主干为 ane-w4a16+cpu-fp32；逐行原始日志见 docs/evidence/t31b-wemm-w4a16.media-smoke.log。

## ANE 实际使用外部硬件证据

- 运行期 ioreg H1xANELoadBalancer 记录真实 w4a16 引擎 PID=8920 为 H1xANELoadBalancerDirectPathClient：True；命中片段：['|     "IOUserClientCreator" = "pid 8920, ghost-ane-embed"', '|     "IOUserClientCreator" = "pid 8920, ghost-ane-embed"', '|     "IOUserClientCreator" = "pid 8920, ghost-ane-embed"']
- 原始快照：docs/evidence/t31b-wemm-w4a16.ioreg-H1xANELoadBalancer.txt、docs/evidence/t31b-wemm-w4a16.ioreg-H11ANEIn.txt。
- 独立 IOReport 跟踪（build/ane_trace，interval=50ms，外部进程，真实 w4a16 服务 workload）：child_exit_code=0；workload duration_ms=9320.63 sample_count=88；ANE L0 RD=40713, ANE L0 RD+WR=40712, ANE L0 WR=40712, ANE L1 RD=40712, ANE L1 RD+WR=40713, ANE L1 WR=40713。
- IOReport 高频驻留摘要：ANE-DCS-BW states={'F1': 0, 'F2': 192807419, 'F3': 29496659, 'F5': 0, 'F6': 0, 'F7': 0, 'F8': 0}; ANE-LNK0-AF-BW states={'VMAX': 222308720, 'VMIN': 0, 'VNOM': 0, 'VOVD': 0}; ANE-LNK1-AF-BW states={'VMAX': 221221916, 'VMIN': 0, 'VNOM': 0, 'VOVD': 1086804}。
- 独立 IOReport 跟踪（ane_trace）：docs/evidence/t31b-wemm-w4a16.ane-trace.json；workload 输出：docs/evidence/t31b-wemm-w4a16.trace-workload.log。
- 服务启动日志确认 96 个私有 ANE 内核全部以 weight_precision=int4-per-output-channel-symmetric、activation_precision=fp16 加载，24 层主干全部走私有 ANE 并实际评估（见 prepared/kernels/quant 原始日志与 96 行 kernel 记录）。

## 拒绝/恢复、只读源与进程回收

- 只读模型目录运行前后文件清单/大小/mtime/小文件 SHA-256 完全一致：True。
- Gemma Core ML + w4a16 拒绝：{'input': '--pack-only -m <EmbeddingGemma 2 Core ML package> --ane-quant w4a16', 'expected': 'exit 1; explicit diagnostic: w4a16 not supported by Gemma Core ML backend, only WeMM private ANE; no Core ML cache prepared', 'exit_code': 1, 'output': '{\n  "mode": "pack-only",\n  "status": "error",\n  "valid": false,\n  "pack_complete": false,\n  "listened": false,\n  "backend": "coreml-gemma",\n  "model_source": "/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane",\n  "cache_root": "/Volumes/外挂/cache/t31b-wemm-w4a16-gemma-reject-cache",\n  "cache_root_source": "cli:--cache-dir",\n  "error": "option \'--ane-quant w4a16\' is not supported by the EmbeddingGemma 2 Core ML backend; w4a16 is implemented only on the WeMM private ANE backend (Gemma Core ML supports original, fp16, auto and w8a16)",\n  "timings_ms": {\n    "process": 2.25475\n  }\n}\n\nghost-ane-embed: pack-only cache root: /Volumes/外挂/cache/t31b-wemm-w4a16-gemma-reject-cache (source=cli:--cache-dir)\nghost-ane-embed: pack-only failed: option \'--ane-quant w4a16\' is not supported by the EmbeddingGemma 2 Core ML backend; w4a16 is implemented only on the WeMM private ANE backend (Gemma Core ML supports original, fp16, auto and w8a16)\n', 'cache_created': False, 'pass': True}
- 所有真实子进程由精确 PID SIGTERM 停止并已回收；退出码：w4a16_cold=0, w4a16_warm=0, fp16_cold=0, fp16_warm=0, w8a16_cold=0, w8a16_warm=0, w4a16_tamper_recovered=0。
- 未覆盖范围（如实记录）：当前文本服务仅提供 64-token 短桶与 MRL [64,128,256,512,1024]；512/2048/8192/32768 长桶属 T24 等后续能力，不在本单范围。

原始证据文件：

- help: docs/evidence/t31b-wemm-w4a16.help.txt
- cli_json: docs/evidence/t31b-wemm-w4a16.cli.json
- ane_trace: docs/evidence/t31b-wemm-w4a16.ane-trace.json
- trace_workload: docs/evidence/t31b-wemm-w4a16.trace-workload.log
- pack_only: docs/evidence/t31b-wemm-w4a16.pack-only-warm.json
- tamper_json: docs/evidence/t31b-wemm-w4a16.tamper.json
- responses_json: docs/evidence/t31b-wemm-w4a16.responses.json
- log_w4a16-cold: docs/evidence/t31b-wemm-w4a16.w4a16-cold.log
- log_w4a16-warm: docs/evidence/t31b-wemm-w4a16.w4a16-warm.log
- log_fp16-cold: docs/evidence/t31b-wemm-w4a16.fp16-cold.log
- log_fp16-warm: docs/evidence/t31b-wemm-w4a16.fp16-warm.log
- log_w8a16-cold: docs/evidence/t31b-wemm-w4a16.w8a16-cold.log
- log_w8a16-warm: docs/evidence/t31b-wemm-w4a16.w8a16-warm.log
- log_w4a16-tamper-recovered: docs/evidence/t31b-wemm-w4a16.w4a16-tamper-recovered.log
- ioreg_loadbalancer: docs/evidence/t31b-wemm-w4a16.ioreg-H1xANELoadBalancer.txt
- ioreg_h11anein: docs/evidence/t31b-wemm-w4a16.ioreg-H11ANEIn.txt
- json: docs/evidence/t31b-wemm-w4a16.json
- md: docs/evidence/t31b-wemm-w4a16.md
- media_smoke: docs/evidence/t31b-wemm-w4a16.media-smoke.json
- media_smoke_log: docs/evidence/t31b-wemm-w4a16.media-smoke.log
- probe_notes: docs/evidence/t31b-wemm-w4a16.probe-notes.md
- unit_tests: docs/evidence/t31b-wemm-w4a16.unit-tests.txt

## 采集器最终检查

- PASS help_documents_w4a16_and_isolation
- PASS cli_rejections_and_acceptance
- PASS gemma_coreml_rejects_w4a16
- PASS dequant_reference_manifest_present
- PASS w4a16_cold_ready
- PASS w4a16_cold_reference_vectors
- PASS w4a16_warm_ready
- PASS w4a16_warm_reference_vectors
- PASS fp16_cold_ready
- PASS fp16_cold_reference_vectors
- PASS fp16_warm_ready
- PASS fp16_warm_reference_vectors
- PASS w8a16_cold_ready
- PASS w8a16_cold_reference_vectors
- PASS w8a16_warm_ready
- PASS w8a16_warm_reference_vectors
- PASS w4_fields_props_models_embeddings
- PASS w4_samesource_dequant_min_cosine_ge_0_995
- PASS w4_official_cosine_recorded_15
- PASS w4_all_finite_l2_normalized_per_dim
- PASS keys_distinct_and_three_cache_namespaces
- PASS w4_manifest_precision_profile_and_sizes
- PASS w4_96_blob_files_match_manifest
- PASS w4_all_96_kernel_log_records
- PASS w4_warm_cache_hit_and_vectors_match
- PASS w4_vs_fp16_w8_recorded_15
- PASS volume_w4_below_w8_below_fp16
- PASS pack_only_warm_reuse_w4a16
- PASS cross_mode_tamper_rejected_and_rebuilt
- PASS w4_perf_and_overlong_recovery_present
- PASS w4_perf_comparison_modes_present
- PASS ioreg_H1xANELoadBalancer_creator_matches_real_w4_pid
- PASS ane_trace_child_exit_zero
- PASS ane_trace_L0_L1_RD_WR_nonzero
- PASS ane_trace_high_band_residency_vs_idle
- PASS peak_rss_recorded_for_all_modes
- PASS readonly_source_unchanged
- PASS all_service_processes_clean_exit

共 38 项检查，失败 0 项。
