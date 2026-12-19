# T29b 私有 ANE · W8A16 实测证据（WeMM-Embedding-Omni-0.9B）

工单：Ghost233/GhostAneEmbed#39（关联 Home Repo 总 issue #13，用户故事 14、20）。

- 采集时间（UTC）：2026-12-19T00:24:13Z
- 机器/系统：arm64 / macOS-27.2.1-arm64-arm-64bit
- 引擎二进制：/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t29b-private-ane-w8a16/build/ghost-ane-embed（sha256 0e94d64b96c0da411c3ef1e90c60f02de7c1feaea47cdf341fc9befd3cd501e8）
- 基准 HEAD：ccbb660a6139ab2b2ba10e3eb04fb8ef7dd31c5e97ac343f22a87eadedb854ab
- 只读模型源：/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official；只读源前后大小/mtime/小文件 SHA-256 完全一致：True
- 参考向量：/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t29b-private-ane-w8a16/tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B（独立官方 PyTorch 参考，非引擎计算）；维度 [64, 128, 256, 512, 1024]
- 运行时：ghost-ane-embed 原生进程零 Python 依赖；本采集器仅用于外部验收，不进入运行时。

## 语义与实现结论

- 实际档位：--ane-quant w8a16 仅在 WeMM 私有 ANE 后端启用；requested_quant=w8a16、effective_profile=profile=ane-w8a16+cpu-fp32、source_dtype=bf16-safetensors。
- 权重：按输出通道对称 int8 量化（scale = fp16(max_abs/127)，q=round_even(w/scale) clamp [-127,127]），ANE weight.bin 中存储 int8 qweight + fp16 per-channel scale + int8 zero point；MIL 使用原生 constexpr_affine_dequantize（axis=0）解压为 FP16 conv 权重。
- 激活：A16，输入 FP32 IOSurface 在 MIL 中 cast 到 FP16 后进行 1x1 FP16 卷积；24 层 96 内核实际由私有 ANE 评估，绝不以 CPU 冒充。
- 错误组合：Gemma Core ML + w8a16 明确拒绝；auto/w8a8/w4a16 保留未实现仍明确拒绝；未知/缺失/重复/self-check 组合按退出码 2 拒绝。
- 缓存与签名：w8a16 使用独立 wemm-ane-w8a16 目录、格式版本、缓存键、index 身份、manifest profile 与 .w8a16 权重 blob；original/fp16 保留 wemm-ane-fp16；IndexSignature 绑定实际 profile 与 requested_quant=w8a16。

## CLI 逐项输入 / 预期 / 实际

| 输入 | 预期 | 实际退出码 | 结果 |
| --- | --- | --- | --- |
| --help | exit 0; documents original/fp16/w8a16, private ANE int8 weights/fp16 activations, isolated wemm-ane-w8a16 cache, reserved rejections | 0 | PASS |
| --ane-quant auto | exit 1; explicit unsupported reserved-mode diagnostic names implemented original/fp16/w8a16 | 1 | PASS |
| --ane-quant w8a8 | exit 1; explicit unsupported reserved-mode diagnostic names implemented original/fp16/w8a16 | 1 | PASS |
| --ane-quant w4a16 | exit 1; explicit unsupported reserved-mode diagnostic names implemented original/fp16/w8a16 | 1 | PASS |
| --ane-quant 'bogus' | exit 2; unknown value usage error | 2 | PASS |
| --ane-quant 'FP16' | exit 2; unknown value usage error | 2 | PASS |
| --ane-quant 'w8a16 ' | exit 2; unknown value usage error | 2 | PASS |
| --ane-quant (missing value) | exit 2; diagnostic/behavior matches | 2 | PASS |
| --ane-quant fp16 --ane-quant original (duplicate) | exit 2; diagnostic/behavior matches | 2 | PASS |
| --ane-quant w8a16 --self-check -m /nonexistent | exit 2; diagnostic/behavior matches | 2 | PASS |
| --ane-quant w8a16 --version | exit 0; diagnostic/behavior matches | 0 | PASS |
| --pack-only -m <EmbeddingGemma 2 Core ML package> --ane-quant w8a16 | exit 1; explicit diagnostic: w8a16 not supported by Gemma Core ML backend, only WeMM private ANE; no Core ML cache prepared | 1 | PASS |

## 档位、签名与缓存隔离

| 运行 | requested_quant | 实际 profile / effective_profile | source_dtype | weight_precision | activation_precision | ready_ms | cache 决策 | cache_key | /props 签名 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| w8a16_cold | w8a16 | ane-w8a16+cpu-fp32 / ane-w8a16+cpu-fp32 | bf16-safetensors | int8-per-output-channel-symmetric | fp16 | 11194.6 | false/miss_prepared | 7ecdf2271badeb75... | c6260ca9301d212df08e81c8... |
| w8a16_warm | w8a16 | ane-w8a16+cpu-fp32 / ane-w8a16+cpu-fp32 | bf16-safetensors | int8-per-output-channel-symmetric | fp16 | 5067.2 | true/hit | 7ecdf2271badeb75... | c6260ca9301d212df08e81c8... |
| fp16_cold | fp16 | ane-fp16+cpu-fp32 / ane-fp16+cpu-fp32 | bf16-safetensors | (仅 w8a16 报告) | (仅 w8a16 报告) | 6670.6 | false/miss_prepared | 51ddf56dacee1c7b... | 5f752279841453cf37f43f6e... |
| fp16_warm | fp16 | ane-fp16+cpu-fp32 / ane-fp16+cpu-fp32 | bf16-safetensors | (仅 w8a16 报告) | (仅 w8a16 报告) | 5388.0 | true/hit | 51ddf56dacee1c7b... | 5f752279841453cf37f43f6e... |
| original_cold | original | ane-fp16+cpu-fp32 / ane-fp16+cpu-fp32 | bf16-safetensors | (仅 w8a16 报告) | (仅 w8a16 报告) | 7548.0 | false/miss_prepared | 99ab552ea6a0f3ba... | efe0c60bcebf5293c8da80e1... |
| w8a16_tamper_recovered | w8a16 | ane-w8a16+cpu-fp32 / ane-w8a16+cpu-fp32 | bf16-safetensors | int8-per-output-channel-symmetric | fp16 | 6699.2 | false/miss_prepared | 7ecdf2271badeb75... | c6260ca9301d212df08e81c8... |

### 五维 MRL IndexSignature（/props）

| 运行 | 64 | 128 | 256 | 512 | 1024 |
| --- | --- | --- | --- | --- | --- |
| w8a16_cold | c43b2be4bb4d7b1dc448feea... | 00b3b51449bfd3b94bdfee07... | 36b614fb216b58939e0bfdca... | 0c983ca0a0a84993d6ca95dc... | c6260ca9301d212df08e81c8... |
| w8a16_warm | c43b2be4bb4d7b1dc448feea... | 00b3b51449bfd3b94bdfee07... | 36b614fb216b58939e0bfdca... | 0c983ca0a0a84993d6ca95dc... | c6260ca9301d212df08e81c8... |
| fp16_cold | 32d121d5b4a3d8fef2f80760... | caf2d9d2a184b3e015d42589... | 9bffc1661bcfc435783ed9be... | 8f181bce6e21d2234bd0ee2d... | 5f752279841453cf37f43f6e... |
| fp16_warm | 32d121d5b4a3d8fef2f80760... | caf2d9d2a184b3e015d42589... | 9bffc1661bcfc435783ed9be... | 8f181bce6e21d2234bd0ee2d... | 5f752279841453cf37f43f6e... |
| original_cold | 6576c169c254d5dcc082ee09... | 65074b7eb93ee21ba96b9030... | c178b36ded29938a3f7c5cda... | c677ad8e15bf5c692421e800... | efe0c60bcebf5293c8da80e1... |
| w8a16_tamper_recovered | c43b2be4bb4d7b1dc448feea... | 00b3b51449bfd3b94bdfee07... | 36b614fb216b58939e0bfdca... | 0c983ca0a0a84993d6ca95dc... | c6260ca9301d212df08e81c8... |

### 权重 blob 体积与关键准备日志

- w8a16 cold prepared: ghost-ane-embed: wemm ANE trunk prepared: layers=24 (gdn=18 full_attention=6) kernels=96 profile=ane-w8a16+cpu-fp32 bucket=64 output_dim=1024 tokenizer_load_ms=1017.7 weight_prepare_ms=2093.3 ane_compile_ms=4105.6 ane_load_ms=726.6 total_prepare_ms=11175.2 peak_rss_mb=2271.9 cache_hit=false cache_enabled=1 cache_status=miss_prepared cache_key=7ecdf2271badeb754e0abff5e3cd3d148071c8c453408004f4d98ef88fb2baf1 cache_lookup_ms=0.2 weights_hash_ms=2818.2 cache_read_ms=0.0 cache_write_ms=289.7 source_weights_sha256=31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34 weight_precision=int8-per-output-channel-symmetric activation_precision=fp16 weight_storage=int8-qweight+fp16-per-output-channel-scale+int8-zero-point-ane-weight-file-constexpr-affine-dequantize cached_weight_bytes=498416256 fp16_equivalent_weight_bytes=995229696 weight_blob_reduction_ratio=0.499195
- w8a16 warm prepared: ghost-ane-embed: wemm ANE trunk prepared: layers=24 (gdn=18 full_attention=6) kernels=96 profile=ane-w8a16+cpu-fp32 bucket=64 output_dim=1024 tokenizer_load_ms=213.3 weight_prepare_ms=854.8 ane_compile_ms=3155.4 ane_load_ms=616.8 total_prepare_ms=5029.2 peak_rss_mb=1285.6 cache_hit=true cache_enabled=1 cache_status=hit cache_key=7ecdf2271badeb754e0abff5e3cd3d148071c8c453408004f4d98ef88fb2baf1 cache_lookup_ms=0.8 weights_hash_ms=0.0 cache_read_ms=71.1 cache_write_ms=0.0 source_weights_sha256=31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34 weight_precision=int8-per-output-channel-symmetric activation_precision=fp16 weight_storage=int8-qweight+fp16-per-output-channel-scale+int8-zero-point-ane-weight-file-constexpr-affine-dequantize cached_weight_bytes=498416256 fp16_equivalent_weight_bytes=995229696 weight_blob_reduction_ratio=0.499195
- fp16 cold prepared: ghost-ane-embed: wemm ANE trunk prepared: layers=24 (gdn=18 full_attention=6) kernels=96 profile=ane-fp16+cpu-fp32 bucket=64 output_dim=1024 tokenizer_load_ms=149.6 weight_prepare_ms=1291.0 ane_compile_ms=3352.9 ane_load_ms=467.2 total_prepare_ms=6613.0 peak_rss_mb=2295.8 cache_hit=false cache_enabled=1 cache_status=miss_prepared cache_key=51ddf56dacee1c7ba046f45d921d576e80588e03e34619f1a69ea5e43e9e3f36 cache_lookup_ms=0.2 weights_hash_ms=908.4 cache_read_ms=0.0 cache_write_ms=331.6 source_weights_sha256=31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34 weight_precision=fp16 activation_precision=fp16 weight_storage=fp16-row-major-ane-weight-file cached_weight_bytes=995229696 fp16_equivalent_weight_bytes=995229696 weight_blob_reduction_ratio=0.000000
- w8a16 quant: ghost-ane-embed: wemm ane quant: requested_quant=w8a16 source_dtype=bf16-safetensors effective_profile=ane-w8a16+cpu-fp32 profile=ane-w8a16+cpu-fp32 weight_conversion=bf16-source-to-ane-w8a16-per-output-channel-int8-weights-fp16-activations weight_precision=int8-per-output-channel-symmetric activation_precision=fp16 weight_storage=int8-qweight+fp16-per-output-channel-scale+int8-zero-point-ane-weight-file-constexpr-affine-dequantize
- w8a16 kernels: ghost-ane-embed: wemm ANE kernels: device=ane+cpu profile=ane-w8a16+cpu-fp32 trunk_ane=24_layers_all_linear_mlp gdn_state_dtype=fp32 cpu_aux=gdn_recurrence_attention_softmax_rope_rmsnorm_gate_residual_embedding_lookup_pooling formal_ane_success=true weight_precision=int8-per-output-channel-symmetric activation_precision=fp16
- w8a16 96 个内核逐条日志中带 weight_precision=int8-per-output-channel-symmetric 的记录数：96。

| 指标 | 实测 |
| --- | --- |
| 缓存目录 | wemm-ane-w8a16 与 wemm-ane-fp16 同根共存；w8a16 key 7ecdf2271badeb754e0abff5e3cd3d148071c8c453408004f4d98ef88fb2baf1，fp16 key 51ddf56dacee1c7ba046f45d921d576e80588e03e34619f1a69ea5e43e9e3f36，original key 99ab552ea6a0f3ba45c39ff398c2f542e534c666be3913364b647da2a6461c03 |
| 缓存权重 blob 实际磁盘字节 | w8a16 .w8a16 文件总字节 498416256；原 fp16/original .fp16 文件总字节 1990459392（两模式各自条目） |
| w8a16 manifest cached_weight_bytes / fp16_equivalent_weight_bytes | 498416256 / 995229696；weight_blob_reduction_ratio=0.499194750716 |
| w8a16 独立 manifest | format_version=wemm-ane-w8a16-repack-v1 profile=ane-w8a16 requested_quant=w8a16 weight_precision=int8-per-output-channel-symmetric activation_precision=fp16 |

## 官方参考向量逐项输入 / 预期 / 实际（冷启动，MRL 全维）

### w8a16_cold

| 用例 | 维度 | 状态 | 有限 | L2 范数 | 范数误差 | 官方余弦 | 门限 | max_abs_diff | 实际 profile | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-basic | 64 | 200 | True | 0.999458530 | 5.415e-04 | 0.999792438616 | 0.995 | 0.005859375 | ane-w8a16+cpu-fp32 | PASS |
| text-en-basic | 128 | 200 | True | 1.000424095 | 4.241e-04 | 0.999701131414 | 0.995 | 0.006591797 | ane-w8a16+cpu-fp32 | PASS |
| text-en-basic | 256 | 200 | True | 0.999515665 | 4.843e-04 | 0.999640830814 | 0.995 | 0.005737305 | ane-w8a16+cpu-fp32 | PASS |
| text-en-basic | 512 | 200 | True | 1.000447427 | 4.474e-04 | 0.999594354243 | 0.995 | 0.004768372 | ane-w8a16+cpu-fp32 | PASS |
| text-en-basic | 1024 | 200 | True | 1.000037407 | 3.741e-05 | 0.999516818916 | 0.995 | 0.003730774 | ane-w8a16+cpu-fp32 | PASS |
| text-zh-basic | 64 | 200 | True | 0.999915920 | 8.408e-05 | 0.999883240204 | 0.995 | 0.006103516 | ane-w8a16+cpu-fp32 | PASS |
| text-zh-basic | 128 | 200 | True | 1.000099577 | 9.958e-05 | 0.999830028441 | 0.995 | 0.004882812 | ane-w8a16+cpu-fp32 | PASS |
| text-zh-basic | 256 | 200 | True | 0.999768765 | 2.312e-04 | 0.999737906391 | 0.995 | 0.004272461 | ane-w8a16+cpu-fp32 | PASS |
| text-zh-basic | 512 | 200 | True | 1.000022001 | 2.200e-05 | 0.999684763563 | 0.995 | 0.003906250 | ane-w8a16+cpu-fp32 | PASS |
| text-zh-basic | 1024 | 200 | True | 1.000240726 | 2.407e-04 | 0.999645904790 | 0.995 | 0.002929687 | ane-w8a16+cpu-fp32 | PASS |
| text-mixed-short | 64 | 200 | True | 1.001056146 | 1.056e-03 | 0.999770323911 | 0.995 | 0.007812500 | ane-w8a16+cpu-fp32 | PASS |
| text-mixed-short | 128 | 200 | True | 1.000450964 | 4.510e-04 | 0.999659691401 | 0.995 | 0.006347657 | ane-w8a16+cpu-fp32 | PASS |
| text-mixed-short | 256 | 200 | True | 1.000224932 | 2.249e-04 | 0.999560763848 | 0.995 | 0.005371094 | ane-w8a16+cpu-fp32 | PASS |
| text-mixed-short | 512 | 200 | True | 1.000024694 | 2.469e-05 | 0.999497334979 | 0.995 | 0.004394531 | ane-w8a16+cpu-fp32 | PASS |
| text-mixed-short | 1024 | 200 | True | 1.000143604 | 1.436e-04 | 0.999451447401 | 0.995 | 0.003784180 | ane-w8a16+cpu-fp32 | PASS |

- 最小官方余弦：0.999451447401；全部有限：True；全部通过：True。

### fp16_cold

| 用例 | 维度 | 状态 | 有限 | L2 范数 | 范数误差 | 官方余弦 | 门限 | max_abs_diff | 实际 profile | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-basic | 64 | 200 | True | 0.999804639 | 1.954e-04 | 0.999948536740 | 0.999 | 0.003173828 | ane-fp16+cpu-fp32 | PASS |
| text-en-basic | 128 | 200 | True | 0.999802439 | 1.976e-04 | 0.999925957589 | 0.999 | 0.003906250 | ane-fp16+cpu-fp32 | PASS |
| text-en-basic | 256 | 200 | True | 0.999534536 | 4.655e-04 | 0.999905721692 | 0.999 | 0.002929688 | ane-fp16+cpu-fp32 | PASS |
| text-en-basic | 512 | 200 | True | 0.999194616 | 8.054e-04 | 0.999884404461 | 0.999 | 0.002929688 | ane-fp16+cpu-fp32 | PASS |
| text-en-basic | 1024 | 200 | True | 0.999968836 | 3.116e-05 | 0.999880200351 | 0.999 | 0.001953125 | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 64 | 200 | True | 0.999580269 | 4.197e-04 | 0.999957185820 | 0.999 | 0.003417969 | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 128 | 200 | True | 1.000366201 | 3.662e-04 | 0.999936724125 | 0.999 | 0.002929688 | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 256 | 200 | True | 1.000168233 | 1.682e-04 | 0.999920943474 | 0.999 | 0.002441407 | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 512 | 200 | True | 1.000056241 | 5.624e-05 | 0.999913044503 | 0.999 | 0.001953125 | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 1024 | 200 | True | 1.000102553 | 1.026e-04 | 0.999906088653 | 0.999 | 0.001586914 | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 64 | 200 | True | 1.000127305 | 1.273e-04 | 0.999927040063 | 0.999 | 0.003417969 | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 128 | 200 | True | 0.999981736 | 1.826e-05 | 0.999903183957 | 0.999 | 0.003173828 | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 256 | 200 | True | 1.000120378 | 1.204e-04 | 0.999906221747 | 0.999 | 0.002929688 | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 512 | 200 | True | 1.000024808 | 2.481e-05 | 0.999896569957 | 0.999 | 0.002197266 | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 1024 | 200 | True | 1.000040831 | 4.083e-05 | 0.999889235511 | 0.999 | 0.001708984 | ane-fp16+cpu-fp32 | PASS |

- 最小官方余弦：0.999880200351；全部有限：True；全部通过：True。

### original_cold

| 用例 | 维度 | 状态 | 有限 | L2 范数 | 范数误差 | 官方余弦 | 门限 | max_abs_diff | 实际 profile | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-basic | 64 | 200 | True | 0.999804639 | 1.954e-04 | 0.999948536740 | 0.999 | 0.003173828 | ane-fp16+cpu-fp32 | PASS |
| text-en-basic | 128 | 200 | True | 0.999802439 | 1.976e-04 | 0.999925957589 | 0.999 | 0.003906250 | ane-fp16+cpu-fp32 | PASS |
| text-en-basic | 256 | 200 | True | 0.999534536 | 4.655e-04 | 0.999905721692 | 0.999 | 0.002929688 | ane-fp16+cpu-fp32 | PASS |
| text-en-basic | 512 | 200 | True | 0.999194616 | 8.054e-04 | 0.999884404461 | 0.999 | 0.002929688 | ane-fp16+cpu-fp32 | PASS |
| text-en-basic | 1024 | 200 | True | 0.999968836 | 3.116e-05 | 0.999880200351 | 0.999 | 0.001953125 | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 64 | 200 | True | 0.999580269 | 4.197e-04 | 0.999957185820 | 0.999 | 0.003417969 | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 128 | 200 | True | 1.000366201 | 3.662e-04 | 0.999936724125 | 0.999 | 0.002929688 | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 256 | 200 | True | 1.000168233 | 1.682e-04 | 0.999920943474 | 0.999 | 0.002441407 | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 512 | 200 | True | 1.000056241 | 5.624e-05 | 0.999913044503 | 0.999 | 0.001953125 | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 1024 | 200 | True | 1.000102553 | 1.026e-04 | 0.999906088653 | 0.999 | 0.001586914 | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 64 | 200 | True | 1.000127305 | 1.273e-04 | 0.999927040063 | 0.999 | 0.003417969 | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 128 | 200 | True | 0.999981736 | 1.826e-05 | 0.999903183957 | 0.999 | 0.003173828 | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 256 | 200 | True | 1.000120378 | 1.204e-04 | 0.999906221747 | 0.999 | 0.002929688 | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 512 | 200 | True | 1.000024808 | 2.481e-05 | 0.999896569957 | 0.999 | 0.002197266 | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 1024 | 200 | True | 1.000040831 | 4.083e-05 | 0.999889235511 | 0.999 | 0.001708984 | ane-fp16+cpu-fp32 | PASS |

- 最小官方余弦：0.999880200351；全部有限：True；全部通过：True。

## W8A16 对 fp16 / original 实测输出对照与热缓存

| 用例 | 维度 | w8a16 vs fp16 余弦 | w8a16 vs fp16 max_abs_diff | w8a16 vs original 余弦 |
| --- | --- | --- | --- | --- |
| text-en-basic | 64 | 0.999753168179 | 0.005859375 | 0.999753168179 |
| text-en-basic | 128 | 0.999644382042 | 0.006591797 | 0.999644382042 |
| text-en-basic | 256 | 0.999526313635 | 0.005798340 | 0.999526313635 |
| text-en-basic | 512 | 0.999482014851 | 0.004798889 | 0.999482014851 |
| text-en-basic | 1024 | 0.999410558260 | 0.003761292 | 0.999410558260 |
| text-zh-basic | 64 | 0.999836330310 | 0.006347656 | 0.999836330310 |
| text-zh-basic | 128 | 0.999773365927 | 0.005126953 | 0.999773365927 |
| text-zh-basic | 256 | 0.999664733899 | 0.004648209 | 0.999664733899 |
| text-zh-basic | 512 | 0.999594851853 | 0.003906250 | 0.999594851853 |
| text-zh-basic | 1024 | 0.999539697222 | 0.002929687 | 0.999539697222 |
| text-mixed-short | 64 | 0.999738740642 | 0.007965088 | 0.999738740642 |
| text-mixed-short | 128 | 0.999586385152 | 0.007995605 | 0.999586385152 |
| text-mixed-short | 256 | 0.999490632316 | 0.006561279 | 0.999490632316 |
| text-mixed-short | 512 | 0.999410768249 | 0.005401611 | 0.999410768249 |
| text-mixed-short | 1024 | 0.999335184831 | 0.004135132 | 0.999335184831 |

- w8a16 冷/热向量最大绝对差：0.000000000；热启动 cache_hit=true cache_status=hit。
- 跨档位误标：把 w8a16 manifest requested_quant 改为 fp16 后重启 w8a16：ready=True，cache_hit=false，重建后 manifest 恢复 requested_quant=w8a16=True，向量匹配冷启动=True。
- pack-only 暖复用：exit=0，解析报告=True，cache_hit=True，cache_key 与 w8a16 服务一致=True。

## 性能、内存与延迟分项（同缓存热启动、同硬件同输入）

| 指标 | w8a16 warm | fp16 warm |
| --- | --- | --- |
| 准备：total_prepare_ms | 5029.200000 | 5344.600000 |
| 准备：weight_prepare_ms | 854.800000 | 1129.400000 |
| 准备：ane_compile_ms | 3155.400000 | 3381.300000 |
| 准备：ane_load_ms | 616.800000 | 492.000000 |
| 准备：cache_read_ms | 71.100000 | 82.200000 |
| 准备：peak_rss_mb | 1285.600000 | 1302.700000 |
| 准备日志 cached_weight_bytes | 498416256.000000 | 995229696.000000 |
| 准备日志 fp16_equivalent_weight_bytes | 995229696.000000 | 995229696.000000 |
| 准备日志 weight_blob_reduction_ratio | 0.499195 | 0.000000 |
| 就绪墙钟 ready_wall_ms | 5069.720584 | 5390.220250 |
| cold prepared peak_rss_mb（冷启动准备） | 2271.900000 | 2295.800000 |
| cold total_prepare_ms | 11175.200000 | 6613.000000 |
| cold ane_compile_ms | 4105.600000 | 3352.900000 |

### 单条短文本 hello world

| 指标 | w8a16 warm | fp16 warm |
| --- | --- | --- |
| HTTP 往返 p50 ms | 36.617209 | 38.184479 |
| HTTP 往返 p95 ms | 38.297452 | 38.874783 |
| HTTP 往返 p99 ms | 39.184768 | 41.255614 |
| server total_ms p50 | 35.847000 | 37.461000 |
| server total_ms p95 | 37.471000 | 38.133800 |
| ane_eval_ms p50 | 14.813500 | 17.252000 |
| ane_pack_ms p50 | 3.656500 | 3.517000 |
| ane_unpack_ms p50 | 6.686500 | 6.379000 |
| cpu_aux_ms p50 | 10.409500 | 10.179500 |
| forward_ms p50 | 35.819500 | 37.427000 |
| peak_rss_mb max | 1285.600000 | 1302.700000 |
| effective_vectors_per_s |  |  |
| effective_tokens_per_s |  |  |
| server line_count | 60 | 60 |

### 批量 3 条独立文本（有效吞吐）

| 指标 | w8a16 warm | fp16 warm |
| --- | --- | --- |
| HTTP 往返 p50 ms | 157.646563 | 174.608145 |
| HTTP 往返 p95 ms | 165.365915 | 190.239461 |
| HTTP 往返 p99 ms | 165.651517 | 194.154126 |
| server total_ms p50 | 44.243500 | 49.669000 |
| server total_ms p95 | 79.532400 | 85.607500 |
| ane_eval_ms p50 | 15.422000 | 18.822500 |
| ane_pack_ms p50 | 4.745500 | 4.916500 |
| ane_unpack_ms p50 | 8.086500 | 8.513000 |
| cpu_aux_ms p50 | 16.464000 | 16.903000 |
| forward_ms p50 | 44.190000 | 49.607500 |
| peak_rss_mb max | 1285.600000 | 1302.700000 |
| effective_vectors_per_s | 18.858229 | 17.071067 |
| effective_tokens_per_s | 264.015210 | 238.994944 |
| server line_count | 60 | 60 |

### 长文本代表

| 指标 | w8a16 warm | fp16 warm |
| --- | --- | --- |
| HTTP 往返 p50 ms | 111.239083 | 121.822416 |
| HTTP 往返 p95 ms | 112.209133 | 123.499208 |
| HTTP 往返 p99 ms | 112.318427 | 124.198508 |
| server total_ms p50 | 110.484000 | 121.136000 |
| server total_ms p95 | 111.440700 | 122.775800 |
| ane_eval_ms p50 | 16.773000 | 21.551000 |
| ane_pack_ms p50 | 12.964000 | 13.203000 |
| ane_unpack_ms p50 | 20.153000 | 21.141000 |
| cpu_aux_ms p50 | 60.082000 | 64.266000 |
| forward_ms p50 | 110.380000 | 121.037000 |
| peak_rss_mb max | 1285.600000 | 1302.700000 |
| effective_vectors_per_s |  |  |
| effective_tokens_per_s |  |  |
| server line_count | 15 | 15 |

- w8a16 单条 n=60，批量 20 批×3 向量 = 60 向量/840 tokens，长文本 n=15（usage {'prompt_tokens': 37, 'total_tokens': 37}）。
- fp16 单条 n=60，批量 20 批×3 向量 = 60 向量/840 tokens，长文本 n=15（usage {'prompt_tokens': 37, 'total_tokens': 37}）。
- 峰值内存（引擎日志 getrusage peak_rss_mb，MiB）：冷启动准备 w8a16 2271.9 vs fp16 2295.8 vs original 2324.0；热启动准备 w8a16 1285.6 vs fp16 1302.7；请求阶段单条/批量/长文本期间 w8a16 1285.6、fp16 1302.7。外部 ps 采样在 sandbox 中不可用（None），以引擎 getrusage 记录为准。
- 超长拒绝恢复：w8a16 overlong status=400，后续合法请求恢复=True；fp16 overlong status=400，恢复=True。
- 以上性能为本机同条件实测描述性数据，不是绝对上限；未以未实测的加速假设替代记录。

## 媒体模态与 W8A16 文本主干（可选 smoke，真实服务 HTTP）

- /props modalities=["text","image","audio"]；W8A16 只替换同一 24 层文本主干权重，视觉/音频塔保持 CPU FP32（不虚报 ANE）。
- image+text（square_gradient_96x96.png + "a gradient square"）：HTTP 200、1024 维、finite=true、L2 范数 1.000035537、usage prompt_tokens=74；日志 wemm multimodal request ok: tokens=74 chunks=2 image_tokens=64 dim=1024 text_trunk_device=privateANE+CPU text_profile=ane-w8a16+cpu-fp32 vision_device=cpu vision_profile=cpu-fp32 ... ane_layers=24 ane_kernels=192 ... peak_rss_mb=1324.9（2 个 64-token chunk ×96 W8A16 内核）。
- audio+text（speech.wav + "a short spoken passage"）：HTTP 200、1024 维、finite=true、L2 范数 1.000123958、usage prompt_tokens=167；日志 wemm audio request ok: tokens=167 chunks=3 audio_tokens=150 audio_groups=1 dim=1024 text_trunk_device=privateANE+CPU text_profile=ane-w8a16+cpu-fp32 audio_device=cpu audio_profile=cpu-fp32 ... ane_layers=24 ane_kernels=288 ... peak_rss_mb=1404.0（3 个 chunk ×96 W8A16 内核）。
- 随后的合法文本请求 HTTP 200 恢复，服务 SIGTERM exit_code=0。原始 JSON/日志：docs/evidence/t29b-wemm-w8a16.media-smoke.json、docs/evidence/t29b-wemm-w8a16.media-smoke.log。媒体塔输出与官方参考的逐项精度沿用 T40/T41 证据，本 smoke 只验证 W8A16 主干接入后的 HTTP 200/有限值/归一化与真实私有 ANE 日志档位。

## ANE 实际使用外部硬件证据

- 运行期 ioreg H1xANELoadBalancer 记录真实引擎 PID 为 H1xANELoadBalancerDirectPathClient：True；命中片段：['|     "IOUserClientCreator" = "pid 9294, ghost-ane-embed"', '|     "IOUserClientCreator" = "pid 9294, ghost-ane-embed"', '|     "IOUserClientCreator" = "pid 9294, ghost-ane-embed"']
- 原始快照：docs/evidence/t29b-wemm-w8a16.ioreg-H1xANELoadBalancer.txt、docs/evidence/t29b-wemm-w8a16.ioreg-H11ANEIn.txt。
- 独立 IOReport 跟踪（ane_trace）：docs/evidence/t29b-wemm-w8a16.ane-trace.json；workload 输出：docs/evidence/t29b-wemm-w8a16.trace-workload.log。
- 独立 IOReport 跟踪（ane_trace，interval=50ms，外部进程，真实服务 workload）：child_exit_code=0；workload_window duration_ms=7999.81，sample_count=80；ANE L0 RD delta=33493、ANE L0 RD+WR=33493、ANE L0 WR=33493、ANE L1 RD=33493、ANE L1 RD+WR=33495、ANE L1 WR=33495、SOC-NI8 ANE UP=3143、SOC-NI9 ANEXL U=3069。
- IOReport 频段/驻留：idle 窗口仅低位基线（ANE-DCS-BW F1=8121855，ANE-LNK0/1 VMIN=8121871；无 ANE L0/L1 活动通道）；workload 窗口 ANE-DCS-BW states={'F1': 146150902, 'F2': 13007500, 'F3': 30758223, 'F5': 1064965}；ANE-LNK0-AF-BW states={'VMAX': 24252095, 'VMIN': 146151178, 'VNOM': 125610, 'VOVD': 20452700}；ANE-LNK1-AF-BW states={'VMAX': 16873866, 'VMIN': 146151156, 'VNOM': 76458, 'VOVD': 27880103}。
- ioreg H1xANELoadBalancer 原始快照中含 96 处 "IOUserClientCreator" = "pid 9294, ghost-ane-embed"（实际引擎 PID 对应 96 个私有 ANE 内核客户端）；H11ANEIn 快照显示 ANEDevicePropertyNumANECores=16、TypeANEArchitectureTypeStr=h17、FirmwareLoaded=Yes。独立 trace 原始计数与频段驻留见 docs/evidence/t29b-wemm-w8a16.ane-trace.json。
- 服务启动日志确认 96 个私有 ANE 内核全部以 weight_precision=int8-per-output-channel-symmetric、activation_precision=fp16 加载，24 层主干全部走私有 ANE 并实际评估（见 prepared/kernels/quant 原始日志与 96 行 kernel 记录）。

## 拒绝/恢复与只读源

- 只读模型目录运行前后文件清单/大小/mtime/小文件 SHA-256 完全一致：True。
- Gemma Core ML + w8a16 拒绝：{'input': '--pack-only -m <EmbeddingGemma 2 Core ML package> --ane-quant w8a16', 'expected': 'exit 1; explicit diagnostic: w8a16 not supported by Gemma Core ML backend, only WeMM private ANE; no Core ML cache prepared', 'exit_code': 1, 'output': '{\n  "mode": "pack-only",\n  "status": "error",\n  "valid": false,\n  "pack_complete": false,\n  "listened": false,\n  "backend": "coreml-gemma",\n  "model_source": "/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane",\n  "cache_root": "/Volumes/外挂/cache/t29b-wemm-w8a16-gemma-reject-cache",\n  "cache_root_source": "cli:--cache-dir",\n  "error": "option \'--ane-quant w8a16\' is not supported by the EmbeddingGemma 2 Core ML backend; w8a16 is implemented only on the WeMM private ANE backend (Gemma supports original and fp16)",\n  "timings_ms": {\n    "process": 3.19675\n  }\n}\n\nghost-ane-embed: pack-only cache root: /Volumes/外挂/cache/t29b-wemm-w8a16-gemma-reject-cache (source=cli:--cache-dir)\nghost-ane-embed: pack-only failed: option \'--ane-quant w8a16\' is not supported by the EmbeddingGemma 2 Core ML backend; w8a16 is implemented only on the WeMM private ANE backend (Gemma supports original and fp16)\n', 'cache_created': False, 'pass': True}
- 所有真实子进程由精确 PID SIGTERM 停止并已回收；退出码：w8a16_cold=0, w8a16_warm=0, fp16_cold=0, fp16_warm=0, original_cold=0, w8a16_tamper_recovered=0。

原始证据文件：

- help: docs/evidence/t29b-wemm-w8a16.help.txt
- cli_json: docs/evidence/t29b-wemm-w8a16.cli.json
- pack_only: docs/evidence/t29b-wemm-w8a16.pack-only-warm.json
- tamper_json: docs/evidence/t29b-wemm-w8a16.tamper.json
- responses_json: docs/evidence/t29b-wemm-w8a16.responses.json
- log_w8a16-cold: docs/evidence/t29b-wemm-w8a16.w8a16-cold.log
- log_w8a16-warm: docs/evidence/t29b-wemm-w8a16.w8a16-warm.log
- log_fp16-cold: docs/evidence/t29b-wemm-w8a16.fp16-cold.log
- log_fp16-warm: docs/evidence/t29b-wemm-w8a16.fp16-warm.log
- log_original-cold: docs/evidence/t29b-wemm-w8a16.original-cold.log
- log_w8a16-tamper-recovered: docs/evidence/t29b-wemm-w8a16.w8a16-tamper-recovered.log
- ane_trace: docs/evidence/t29b-wemm-w8a16.ane-trace.json
- trace_workload: docs/evidence/t29b-wemm-w8a16.trace-workload.log
- ioreg_loadbalancer: docs/evidence/t29b-wemm-w8a16.ioreg-H1xANELoadBalancer.txt
- ioreg_h11anein: docs/evidence/t29b-wemm-w8a16.ioreg-H11ANEIn.txt
- json: docs/evidence/t29b-wemm-w8a16.json
- md: docs/evidence/t29b-wemm-w8a16.md

## 采集器最终检查

- PASS help_documents_w8a16_and_isolation
- PASS cli_rejections_and_acceptance
- PASS gemma_coreml_rejects_w8a16
- PASS w8a16_cold_ready
- PASS w8a16_cold_official_vectors
- PASS fp16_cold_ready
- PASS fp16_cold_official_vectors
- PASS original_cold_ready
- PASS original_cold_official_vectors
- PASS w8a16_official_min_cosine_ge_0_995
- PASS w8a16_fields
- PASS keys_distinct_and_isolation
- PASS w8_manifest_precision_and_sizes
- PASS w8_96_blob_files_match_manifest
- PASS w8_all_96_kernel_log_records
- PASS w8_warm_cache_hit_and_vectors_match
- PASS w8_vs_fp16_original_close
- PASS pack_only_warm_reuse_w8a16
- PASS cross_mode_tamper_rejected_and_rebuilt
- PASS w8a16_perf_and_ioreg_present
- PASS readonly_source_unchanged
- PASS all_service_processes_clean_exit
- PASS ane_trace_child_exit_zero
- PASS ane_trace_workload_ANE_L0_L1_and_SOC_channels_nonzero
- PASS ane_trace_workload_high_band_residency_vs_idle_only_low
- PASS ioreg_H1xANELoadBalancer_creator_matches_real_engine_pid
- PASS ioreg_H11ANEIn_16cores_h17_firmware_loaded
- PASS peak_rss_recorded_for_both_warm_modes
- PASS media_smoke_props_modalities_text_image_audio
- PASS media_smoke_image_text_200_w8a16_trunk_24layers_192kernels
- PASS media_smoke_audio_text_200_w8a16_trunk_24layers_288kernels
- PASS media_smoke_text_recovery_and_clean_exit

共 32 项检查，失败 0 项。
