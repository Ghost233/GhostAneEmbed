# T53c Core ML 自动选档联验（`--ane-quant auto` 跨 fp16/w8a16/w8a8/w4a16）

工单：Ghost233/GhostAneEmbed#75（[T53c] Core ML 自动选档联验；父项 Ghost233/Ghost233HomeRepo#13，用户故事 14）。

- 分支 / 基准 HEAD：`issue/75-t53c-coreml-auto-quant` / `4e0cd76`
- 机器 / 系统：arm64 Apple M5 Pro（Mac17,8）/ macOS 27.2.1 (26B131)，Darwin arm64
- 引擎二进制：`build/ghost-ane-embed` SHA-256 `0031a17f7f0d89d033e63cc0bfe651b1cbcbbe94e596fc69d5390e99da46dd3c`
- 黑盒二进制：`build/ane_quant_coreml_auto_blackbox_tests` SHA-256 `59726062a960b772b7b380a3abe5a7ad657499dc16fd84d8d10da2028c5eb682`
- 只读源：官方 `/Volumes/外挂/cache/gemma-official/google-embeddinggemma-2`；预构建 `/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane`
- 外部独立参考：官方 PyTorch FP32 `tools/gemma_embedding_reference/references/google-embeddinggemma-2`（cases.json SHA-256 `90775a09…3b1`，含 `mrl_cases.json`）；W4A16 同源 CPU FP32 反量化参考 `tools/t31a_reference/references/w4a16-cpu-fp32-dequantized`（cases.json SHA-256 `575a068d…9d9`，外部 PyTorch/numpy 生成，含 768 与 MRL 128/256/512/768）
- 环境：`HOME=CFFIXED_USER_HOME=/tmp/ghostane-t53c-home`、`TMPDIR=/tmp/ghostane-t53c-tmp`、独立缓存 `/Volumes/外挂/cache/ghostane-t53c-cache/evidence`（从 T29a/T30a/T31a 克隆既有同源编译条目；新 auto 低精度键在本次窗口首次冷准备并验证热复用）
- 结论：纯单测 57/0（更新后的 `ane_quant_auto_tests` 104/0、`ane_quant_tests` 196/0，16 项纯单测 CTest 全绿）；真实进程黑盒 **186 checks / 0 failures / exit 0**；live auto-w4a16 服务 `/props`、`/v1/models`、`/v1/embeddings` 与 IOReg 归属验证通过，全部子进程按精确 PID SIGTERM 回收退出 0；官方只读源目录前后文件清单/大小/mtime 不变。

## 实现与选择口径

- **实现档位集合**：`ane_quant_implemented_profiles(gemma-coreml)` 升级为 `fp16, w8a16, w8a8, w4a16`；WeMM 仍仅 `ane-fp16+cpu-fp32`（既有 auto 契约不变，留 T53d）。`ane_quant_source_profiles` 按只读源类型限定：`kOfficialSafetensors` → 四档；`kPrebuiltCoreMlPackage` / `kGguf` / `kMlx` → 仅 `fp16`；WeMM 任意源 → 仅 baseline。
- **真实实际档位**：auto 选中的档位映射到与显式模式完全相同的真实 policy 与执行路径——W8A16 int8 per-output-channel 权重/fp16 激活；W8A8 int8 权重 + 校准 int8 per-input-channel 激活（含 activation_scale_decomposition/calibration）；W4A16 per-output-channel int4 权重/fp16 激活（classic main）；`requested_quant` 始终为 `auto`，`effective_profile/profile` 报实际档位。低精度实际档位沿用显式 T29a/T30a/T31a 的 text-only 媒体契约（`modalities=[text]`）；auto 选中低精度且传 `--mmproj` 时明确拒绝；回落 fp16 时媒体能力照常。
- **记录匹配**：记录必须匹配 backend=`gemma-coreml`、model=`embeddinggemma-2`、64-hex `input_version`（官方源指纹 `6a18f9073dc9aa5d1cb4ed57a55d292bb14c252617761bd688b79fd89b680a80`）与当前设备（`machdep.cpu.brand_string` = `Apple M5 Pro`，记录 `device` 必须包含当前芯片名）。设备不匹配记录在按实际档位分组**之前**剔除，不能获胜或污染本机分组；`quant_selection` 新增并上报 `device`（启动日志 `ane quant selection: ... device=Apple M5 Pro`）。
- **精度门限**：共用 T32 规则——FP16/high-precision 对官方 PyTorch ≥0.999；W8A16/W8A8 对官方 ≥0.995；W4A16 对同源 CPU FP32 反量化参考 ≥0.995；并要求 `finite`、`l2_normalized`、`per_bucket_dimension_checked` 均为 true；错误 reference（如 W4A16 用 official-pytorch-fp32）以 `invalid-accuracy-reference` 剔除。
- **剔除与回落**：组内任一记录精度/门限/性能不通过即剔除整个实际档位；重复同名档位性能取保守最差；合格且源允许的档位按最高实测吞吐选择（平局更低 p50，再按档位名）。无 records 源 / 空记录 / 无匹配（含设备、源版本不匹配） / 全部不合格 / 合格但源不允许分别回落保真 fp16 基线，原因 `no-records-source` / `no-records` / `no-matching-records` / `no-qualified-profiles` / `no-implemented-profiles`。合法 JSON 中损坏记录（缺 accuracy、缺 performance、零 p50/吞吐）分别以 `missing-accuracy` / `missing-performance` / `invalid-performance` 剔除并回落；指定了 records 文件但不可读、非法 JSON、错格式、缺身份字段仍按 T32 契约在监听前退出码 1。
- **显式优先**：显式 `original` / `fp16` / `w8a16` / `w8a8` / `w4a16` 忽略 records 并保持自身 `requested_quant` 与 policy，不输出 `quant_selection`；缓存键与 IndexSignature 与 auto 隔离。
- **缓存/签名隔离**：Core ML cache key/manifest 绑定 `requested_quant=auto` 与实际 `profile`；IndexSignature preimage 含 `|profile=<actual>|compute_units=cpuAndNeuralEngine|requested_quant=auto`。auto 选中 w8a16/w8a8/w4a16 与对应显式档位、auto fp16、original 的缓存条目及全部 MRL 维度签名两两不同。`/props`、`/v1/models`、`/v1/embeddings` 与启动日志一致上报 `requested_quant=auto`、实际档位、独立 weight/activation 精度字段与 `quant_selection`（含 decision/reason/detail/input_version/device/records_source/records_provided/records_total/matching_records/unique_profiles/selected_profile/qualified_candidates/rejected）。

## 可重放记录 fixture（回放输入，不冒充新硬件测量）

目录 [`docs/evidence/t53c-records/`](t53c-records/)，逐档实测回放值/合成拒绝探针来源见 [`t53c-records/README.md`](t53c-records/README.md)。实测回放值取自既有证据：fp16（T31a 最差原生/MRL 余弦 0.999984093537、p50 4.206ms、265.615 vectors/s）；w8a16（T31a 0.999654203116、3.986ms、274.077 vectors/s）；w8a8（T30a 0.996606041、4.490ms、247.871 vectors/s）；w4a16 对同源 CPU FP32 反量化（T31a 0.999984291969、3.912ms、293.390 vectors/s）。fixture `all-four-qualified.json` SHA-256 `dcd0229f4f23598ba10fbc8579a1e667ab00b3ef2f03e5159e15467fbc35694f`。

| fixture | 输入内容 | 预期 | 实际（单测 / 真实黑盒） |
| --- | --- | --- | --- |
| `all-four-qualified.json` | 四档实测回放 | 按吞吐选 w4a16；qualified 顺序 [w4a16,w8a16,fp16,w8a8] | 单测 selected w4a16；真实服务 selected/fastest-qualified-profile，4/4/4 qualified=4 rejected=0，真实执行 W4A16 |
| `select-w8a16.json` | fp16/w8a16/w8a8 实测回放 + w4a16 官方诊断余弦 0.909289（错 reference 探针） | w4a16 `invalid-accuracy-reference` 剔除；选 w8a16 | 单测与真实服务均 selected w8a16，qualified=[w8a16,fp16,w8a8]，rejected=[w4a16:invalid-accuracy-reference] |
| `select-w8a8.json` | 仅 w8a8 实测回放 | 选中真实 w8a8 | 真实服务 selected w8a8，qualified=1 rejected=0，实际权重+激活校准策略 |
| `reject-accuracy-and-gates.json` | 合成探针：fp16 0.9989；w8a16 0.9949；w8a8 门限 false；w4a16 反量化 0.9949 | 四项剔除，回落 fp16 | 单测与真实服务均 fallback-original/no-qualified-profiles，4 项 rejected 原因逐项正确；缓存 hit；向量差 0 |
| `damaged-records.json` | 合成损坏：缺 accuracy / 缺 performance / p50=0 | 分别 missing-accuracy/missing-performance/invalid-performance，回落 fp16 | 单测与真实服务一致，total=3 matching=3 unique=3 rejected=3；缓存 hit；向量差 0 |
| `wrong-device.json` | w4a16 实测值但 device=`Apple M4 Max (Mac15,12; ...)` | 设备不匹配 → no-matching-records，回落 fp16 | 单测与真实服务一致，total=1 matching=0 rejected=0；quant_selection.device=Apple M5 Pro；缓存 hit；向量差 0 |
| `wrong-source.json` | w4a16 实测值但 input_version=64 个 `b` | 源版本不匹配 → no-matching-records，回落 fp16 | 单测与真实服务一致，matching=0 rejected=0；缓存 hit；向量差 0 |

## 真实进程黑盒：逐项输入 / 预期 / 实际

命令（独占 ANE 窗口，执行完成退出码 0；完整 300 行原始输出见 [`t53c-coreml-auto-quant.blackbox-tests.txt`](t53c-coreml-auto-quant.blackbox-tests.txt)）：

```bash
HOME=/tmp/ghostane-t53c-home CFFIXED_USER_HOME=/tmp/ghostane-t53c-home TMPDIR=/tmp/ghostane-t53c-tmp \
  ./build/ane_quant_coreml_auto_blackbox_tests ./build/ghost-ane-embed \
  /Volumes/外挂/cache/gemma-official/google-embeddinggemma-2 \
  tools/gemma_embedding_reference/references/google-embeddinggemma-2 \
  tools/t31a_reference/references/w4a16-cpu-fp32-dequantized \
  /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane \
  /Volumes/外挂/cache/ghostane-t53c-cache/evidence
```

| # | 场景（真实 CLI/HTTP） | 预期 | 实际 | 判定 |
| ---: | --- | --- | --- | --- |
| 1 | `--ane-quant auto`（官方 safetensors，无 records） | 回落保真 fp16，reason no-records-source；requested_quant=auto；官方向量 768+MRL ≥0.999；auto 独占缓存/签名 | 就绪 69131.25ms；`/props`、`/v1/models`、`/v1/embeddings` 一致 requested_quant=auto/effective_profile=profile=fp16、source_dtype=bf16-safetensors、weight_conversion=bf16-safetensors-to-coreml-fp16-no-lower-bit-requant、weight_precision=fp16、weight_quantization=none；quant_selection fallback-original/no-records-source、selected_profile=null、records_source=null、input_version=6a18f907…、device=Apple M5 Pro；768 最小官方余弦 **0.999984093537**；MRL 128/256/512/768 最小余弦 0.999989869674/0.999986831188/0.999985529454/0.999984093537 且逐维签名匹配；cache key `a415ca860792…` profile=fp16、manifest requested_quant=auto/profile=fp16/source.sha256=input_version | PASS |
| 2 | `--ane-quant original`（官方源基线） | requested_quant=original、实际 fp16、无 quant_selection；缓存/签名与 auto 隔离；向量与 auto 回落一致 | 就绪 90728.31ms；cache key `78f3bbca893b…` ≠ auto `a415ca86…`；manifest requested_quant=original/profile=fp16；auto fp16 preimage 恰等于 original preimage + `|requested_quant=auto`；4 个 MRL 维签名全部不同；9 条 768 向量与 auto 回落 max_abs_diff **0.0**；官方最小余弦 0.999984093537；SIGTERM exit 0 | PASS |
| 3 | `--ane-quant auto --ane-quant-records reject-accuracy-and-gates.json` | 剔除精度/门限失败，回落 fp16，复用 auto fp16 缓存 | 就绪 7687.63ms；fallback-original/no-qualified-profiles；records_total=4 matching=4 unique=4 qualified=0 rejected=4（fp16/w8a16/w4a16 accuracy-below-threshold，w8a8 accuracy-gates-failed 列 finite,l2_normalized,per_bucket_dimension_checked）；日志含 rejected 档位；cache hit/load/compile_calls=0 key=`a415ca86…`；向量 max_abs_diff 0.0 | PASS |
| 4 | `--ane-quant auto --ane-quant-records damaged-records.json` | 损坏记录剔除，回落保真 | 就绪 6816.82ms；fallback-original/no-qualified-profiles；total=3 matching=3 unique=3 rejected=3（missing-accuracy/missing-performance/invalid-performance）；cache hit key=`a415ca86…`；向量 max_abs_diff 0.0 | PASS |
| 5 | `--ane-quant auto --ane-quant-records wrong-device.json` | Apple M4 Max 记录按设备过滤，回落 fp16 | 就绪 5761.33ms；fallback-original/no-matching-records；total=1 matching=0 unique=0 rejected=0；quant_selection.device=Apple M5 Pro、detail 点名当前设备；cache hit；向量 max_abs_diff 0.0 | PASS |
| 6 | `--ane-quant auto --ane-quant-records wrong-source.json` | 其他 input_version 记录按只读源指纹过滤，回落 fp16 | 就绪 7270.57ms；fallback-original/no-matching-records；total=1 matching=0 unique=0 rejected=0；cache hit；向量 max_abs_diff 0.0 | PASS |
| 7 | 真实可执行：4 类非法/缺失 records 文件 | 监听前 exit 1 并点名错误 | 4/4 exit 1 且无 `listening on`：missing→cannot read quant records file；malformed→invalid quant records JSON；bad format→format；缺 effective_profile→effective_profile | PASS |
| 8 | `--ane-quant auto --ane-quant-records all-four-qualified.json`（冷） | 实测回放四档按吞吐选 w4a16；真实执行 W4A16 且对同源 CPU FP32 反量化参考 768+MRL ≥0.995；独立 auto 缓存/签名 | 就绪 73812.09ms；selected/fastest-qualified-profile/selected_profile=w4a16；qualified=[w4a16,w8a16,fp16,w8a8]（293.39/274.077/265.615/247.871 vectors/s）；rejected=[]；/props、/v1/models、/v1/embeddings 一致 requested_quant=auto、effective_profile=profile=w4a16、weight_precision=int4-per-output-channel-symmetric、activation_precision=fp16、weight_quantization=constexpr_blockwise_shift_scale-int4-symmetric-per-output-channel、weight_conversion=read-only-official-safetensors-to-coreml-w4a16-int4-per-output-channel-constexpr_blockwise_shift_scale-fp16-activation、modalities=[text]；日志 `gemma w4a16 quantization profile=w4a16` 与 selection；768 最小余弦 **0.999984660246**；MRL 最小 0.999989751875/0.999985538743/0.999984291969/0.999984660246（逐维签名匹配）；cache key `594901c67ba6…` profile=w4a16 decision=miss compile_calls=1；manifest requested_quant=auto/profile=w4a16/source.sha256=input_version | PASS |
| 9 | auto w4a16 同命令热复跑 | 热缓存命中、输出与决策不变 | 就绪 7885.12ms；cache decision=hit action=load compile_calls=0 key=`594901c6…`；同 profile/IndexSignature/quant_selection；向量与冷启动 max_abs_diff **0.0**；SIGTERM exit 0 | PASS |
| 10 | `--ane-quant auto --ane-quant-records select-w8a16.json` | 错参考 w4a16 剔除，实测 w8a16 最快合格并真实执行 W8A16；官方 768+MRL ≥0.995 | 就绪 73938.91ms；selected w8a16；qualified=[w8a16,fp16,w8a8]；rejected=[w4a16:invalid-accuracy-reference]；/props 等一致 requested_quant=auto、effective_profile=profile=w8a16、weight_precision=int8-per-output-channel-affine、activation_precision=fp16、weight_quantization=constexpr_affine_dequantize-int8-symmetric-per-output-channel、modalities=[text]；768 最小官方余弦 **0.999654203116**；MRL 最小 0.999797228626/0.999711368037/0.999657255113/0.999654203116；cache key `0cd0df756246…` profile=w8a16 miss compile_calls=1；manifest auto/w8a16/source.sha256=input_version | PASS |
| 11 | `--ane-quant auto --ane-quant-records select-w8a8.json` | 选中真实 w8a8，校准激活策略正确，官方 768+MRL ≥0.995 | 就绪 85023.74ms；selected w8a8；total/matching/unique/qualified=1 rejected=0；/props 等一致 requested_quant=auto、effective_profile=profile=w8a8、weight_precision=int8-per-output-channel-affine、activation_precision=int8-per-input-channel-affine、weight_quantization=constexpr_affine_dequantize-int8-symmetric-per-output-channel、activation_quantization=quantize-dequantize-int8-symmetric-per-input-channel、activation_scale_decomposition 非空、modalities=[text]；768 最小官方余弦 **0.996606041009**；MRL 最小 0.998044789193/0.996807614750/0.996722138117/0.996606041009；cache key `527239ae8d40…` profile=w8a8 miss compile_calls=1；manifest auto/w8a8/source.sha256=input_version | PASS |
| 12 | `--ane-quant w8a16 --ane-quant-records all-four-qualified.json` | 显式优先：即使 records 选中更快 w4a16 仍保持 w8a16，无 quant_selection，缓存/签名隔离，输出等于 auto w8a16 | 就绪 39170.46ms；requested_quant=w8a16、effective_profile=profile=w8a16、无 quant_selection；/v1/embeddings 同样；cache key `ecb63b132e07…` ≠ auto w8a16 `0cd0df75…`；manifest requested_quant=w8a16/profile=w8a16/source.sha256；IndexSignature 与 auto w8a16/fp16 不同且 preimage 含 `requested_quant=w8a16`；官方最小余弦 0.999654203116；与 auto w8a16 向量 max_abs_diff **0.000000**；SIGTERM exit 0 | PASS |
| 13 | 预构建 Core ML 包 `--ane-quant auto`（无 records） | 预构建源诚实范围仅 fp16，回落 no-records-source，独立 prebuilt 缓存/签名，官方 ≥0.999 | 就绪 66111.33ms；fallback-original/no-records-source；requested_quant=auto、effective_profile=profile=fp16、source_dtype=fp16-mlprogram+bf16-embedding-table；cache key `b776694da6e8…` profile=fp16 ≠ 官方 auto key `a415ca86…`；manifest auto/fp16/source.sha256=prebuilt 源指纹 `010b8709…`；768 最小官方余弦 0.999984093537，MRL 最小 0.999989869674/0.999986831188/0.999985529454/0.999984093537 | PASS |
| 14 | 预构建包 `--ane-quant auto --ane-quant-records <快速 w8a16/w8a8/w4a16 记录>` | 低精度档位对预构建源不可选，按 profile-not-implemented 剔除并回落复用 prebuilt auto fp16 缓存 | 就绪 8123.95ms；fallback-original/no-implemented-profiles；total=3 matching=3 unique=3 qualified=0 rejected=3（w8a16/w8a8/w4a16 均 profile-not-implemented）；cache hit/load/compile_calls=0 key=`b776694d…`；768 最小官方余弦 0.999984093537 | PASS |
| 15 | 只读源核对 | 官方 safetensors 源目录所有常规文件清单/大小/mtime 不变 | 快照前后相等：`official-safetensors: read-only source files (inventory, size, mtime) are unchanged after all runs` | PASS |

说明：表中 ready 时间为本次独占窗口共享主机单次观测（冷准备含转换/编译/加载），不作为性能承诺；选档使用的 p50/吞吐是 fixture 回放值，来自既有同条件实测证据。本次自动选中低精度档位的向量精度与既有显式 T29a/T30a/T31a 实测最小值逐位一致。

## 实际档位、策略、缓存键与 IndexSignature

键来自黑盒缓存日志/manifest；签名由缓存产物按文档 preimage 计算（auto w4a16 与 live `/props` 完全一致，explicit w8a16 与 T29a/T31a 既有值 `9446b3a5…` 一致，auto fp16 与 T32/T31a 既有 auto 回落 `a8d5516b…` 一致，prebuilt auto 与 T32 `9f381d53…` 一致）。

| 运行 | requested_quant | effective_profile | 主要精度/量化字段 | Core ML cache key | 768d IndexSignature |
| --- | --- | --- | --- | --- | --- |
| auto 无记录/回落 | auto | fp16 | weight_precision=fp16, activation_precision=fp16, weight_quantization=none | `a415ca860792de47863fe9182e971ea067c50324c112a8905589de14cd4e034e` | `a8d5516bf71f1fd390e50b4c41ed1945b72b76c2cb63d86ed6a97c666bd40abf` |
| auto 选 w8a16 | auto | w8a16 | weight_precision=int8-per-output-channel-affine, activation_precision=fp16, weight_quantization=constexpr_affine_dequantize-int8-symmetric-per-output-channel | `0cd0df756246365456b56e153f39c7b25abd53b83d77fa06bd66b55542d51316` | `858572d6c575971ff38bd9d90c2b319258f0bdeb595e7c2b9b724ead60f8ba4e` |
| auto 选 w8a8 | auto | w8a8 | weight_precision=int8-per-output-channel-affine, activation_precision=int8-per-input-channel-affine, weight_quantization=constexpr_affine_dequantize-int8-symmetric-per-output-channel, activation_quantization=quantize-dequantize-int8-symmetric-per-input-channel | `527239ae8d40917d8e24ca9f5959bef70fe6090f1b8a8dab28fd7072de4f0c78` | `5b08ff201928ff622ad3069d8d464a93dbac05afae7c442d99262b26499d0aad` |
| auto 选 w4a16 | auto | w4a16 | weight_precision=int4-per-output-channel-symmetric, activation_precision=fp16, weight_quantization=constexpr_blockwise_shift_scale-int4-symmetric-per-output-channel | `594901c67ba6df7d7fd0ded6655db7ae962de4077fb16e671076609147077704` | `846e390defb7baf4338d82a7cb310f1dda5f2234d4763c62595356a7ff5bd82d` |
| explicit original | original | fp16 | weight_precision=fp16, activation_precision=fp16, weight_quantization=none | `78f3bbca893b3d901aff2937a45ce24db4682ccc62e4454a79c2c14c9bdf3e3f` | `37f775a4e983c437af2bc823b5d4d5c69398f76ae2670669aaf8f0da6075d5c9` |
| explicit w8a16 | w8a16 | w8a16 | weight_precision=int8-per-output-channel-affine, activation_precision=fp16, weight_quantization=constexpr_affine_dequantize-int8-symmetric-per-output-channel | `ecb63b132e07d0950202a59ba93718b219668404d3e2c6445d95374ddd912a4c` | `9446b3a55c7f41c8df55c221de06e4d9b47b28fb43d8be75e16a5936693d1ac9` |
| prebuilt auto fp16 | auto | fp16 | weight_precision=fp16, activation_precision=fp16, weight_quantization=none | `b776694da6e865c6a4e043af4b548faac6d1021eabbf177b359584900d6ee0a2` | `9f381d534c2183f90ae50e48efbcd204585731871e1a1b7a60af6b65d6aa4bfa` |

auto 选中 w4a16 的 768d preimage（live `/props`）：`GhostAneEmbed|index-signature-v1|model=embeddinggemma-2|dimensions=768|normalization=l2|weight_source_sha256=dc3b397f5fc4a6041c784435668e5d03fcfedb682ba6e031dac71ff67b349360|profile=w4a16|compute_units=cpuAndNeuralEngine|requested_quant=auto`；auto w8a16 preimage 含 `profile=w8a16|...|requested_quant=auto`；auto w8a8 preimage 含 `profile=w8a8|...|requested_quant=auto`。所有 auto 实际档位在 128/256/512/768 每维与 auto fp16/original 及对应显式档位签名不同（黑盒与纯单测共同覆盖）。

## live auto-w4a16 服务公开入口与 IOReg（附加）

独立运行真实服务（PID 25518，端口 62416，官方源，`--ane-quant auto --ane-quant-records docs/evidence/t53c-records/all-four-qualified.json`，同一独立缓存），按精确 PID SIGTERM 回收 exit 0，随后确认无 ghost-ane-embed 进程残留：

- 日志 [`t53c-live-w4a16.service.log`](t53c-live-w4a16.service.log)：`coreml cache decision=hit action=load ... key=594901c6… profile=w4a16 ... compile_calls=0`（validate_ms=371.725、load_ms=15235.495）；`compute plan: function=main ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000`；`embedding engine ready: ... profile=w4a16`；`ane quant: requested_quant=auto source_dtype=bf16-safetensors effective_profile=w4a16 profile=w4a16 weight_conversion=read-only-official-safetensors-to-coreml-w4a16-int4-per-output-channel-constexpr_blockwise_shift_scale-fp16-activation weight_precision=int4-per-output-channel-symmetric activation_precision=fp16 weight_quantization=constexpr_blockwise_shift_scale-int4-symmetric-per-output-channel`；`ane quant selection: requested_quant=auto effective_profile=w4a16 decision=selected reason=fastest-qualified-profile input_version=6a18f907… device=Apple M5 Pro ... selected_profile=w4a16 ...`。
- `GET /props`（[`t53c-live-w4a16.props.json`](t53c-live-w4a16.props.json)）与 `GET /v1/models`（[`t53c-live-w4a16.models.json`](t53c-live-w4a16.models.json)）：requested_quant=auto、effective_profile=profile=w4a16、source_dtype=bf16-safetensors、modalities=[text]、weight_precision=int4-per-output-channel-symmetric、activation_precision=fp16、weight_quantization=constexpr_blockwise_shift_scale-int4-symmetric-per-output-channel、index_signature=`846e390d…`、quant_selection.device=Apple M5 Pro、records_total=4/matching=4/unique=4/qualified=4/rejected=0、qualified_candidates=[w4a16(293.39/3.912),w8a16(274.077/3.986),fp16(265.615/4.206),w8a8(247.871/4.49)]。
- `POST /v1/embeddings {"input":"hello world"}`（[`t53c-live-w4a16.embedding.json`](t53c-live-w4a16.embedding.json)）：HTTP 200、dimensions=768、finite=true、L2 norm=1.000000004051、requested_quant=auto、effective_profile=w4a16、index_signature 与 /props 相同并携带 quant_selection。
- IOReg：`ioreg -l -w0 -r -c H1xANELoadBalancer`（[`t53c-live-w4a16.ioreg-H1xANELoadBalancer.txt`](t53c-live-w4a16.ioreg-H1xANELoadBalancer.txt)）中匹配 `pid 25518,` 的 IOUserClientCreator 行数 = **1**；`H11ANEIn` 硬件节点快照见 [`t53c-live-w4a16.ioreg-H11ANEIn.txt`](t53c-live-w4a16.ioreg-H11ANEIn.txt)。ANE 归属仅作本次 live w4a16 运行佐证，不替代各档位既有 T29a/T30a/T31a 硬件跟踪证据。

## 纯单元与回归

命令（均退出码 0；无 ghost-ane-embed 启动）：

```bash
HOME=/tmp/ghostane-t53c-home CFFIXED_USER_HOME=/tmp/ghostane-t53c-home TMPDIR=/tmp/ghostane-t53c-tmp ./build/ane_quant_coreml_auto_tests
HOME=/tmp/ghostane-t53c-home CFFIXED_USER_HOME=/tmp/ghostane-t53c-home TMPDIR=/tmp/ghostane-t53c-tmp ./build/ane_quant_auto_tests
HOME=/tmp/ghostane-t53c-home CFFIXED_USER_HOME=/tmp/ghostane-t53c-home TMPDIR=/tmp/ghostane-t53c-tmp ./build/ane_quant_tests
HOME=/tmp/ghostane-t53c-home CFFIXED_USER_HOME=/tmp/ghostane-t53c-home TMPDIR=/tmp/ghostane-t53c-tmp \
  ctest --test-dir build -R '^(ane_quant_coreml_auto|ane_quant_auto|ane_quant|model_metadata|embedding_http|cli_long_text|pooling|selfcheck_cli|metrics|instance_alias|coreml_w8a16|coreml_w8a8|coreml_w4a16|ane_w8a16|ane_w8a8|ane_w4a16)$' --output-on-failure
```

| 测试 | checks | failures | 退出码 | 覆盖 |
| --- | ---: | ---: | ---: | --- |
| `ane_quant_coreml_auto_tests`（新增 T53c） | 57 | 0 | 0 | 实现档位/源范围、四档自动选择真实 policy、设备匹配/异设备过滤、精度门槛/门限/损坏记录回落、显式优先、auto 低精度签名/缓存/元数据/HTTP 隔离、7 个可重放 fixture 回放 |
| `ane_quant_auto_tests`（按 T53c 新契约更新 auto w8a16 期望） | 104 | 0 | 0 | T32 记录解析/错误拒绝/零候选回落/一多候选/精度门槛/去重/显式优先/CLI/报告/签名缓存隔离/fixture 回放 |
| `ane_quant_tests` | 196 | 0 | 0 | 既有模式解析、策略、元数据、HTTP、缓存与 IndexSignature 全量回归 |
| 16 项纯单测 CTest | 16/16 passed | 0 | 0 | 上述 + `model_metadata`/`embedding_http`/`cli_long_text`/`pooling`/`selfcheck_cli`/`metrics`/`instance_alias`/`coreml_w8a16`/`coreml_w8a8`/`coreml_w4a16`/`ane_w8a16`/`ane_w8a8`/`ane_w4a16` |

原始输出：[单位输出](t53c-coreml-auto-quant.unit-tests.txt)、[16 项纯 CTest](t53c-coreml-auto-quant.pure-ctest.txt)。复现说明见 [`tools/t53c_reference/README.md`](../../tools/t53c_reference/README.md)。

## TDD 与 simplify-design 自审

- **TDD**：先写 `ane_quant_coreml_auto_tests` 与更新后的 T32 契约测试，构建/运行确认红（缺少 device/context/source API 与新实现的编译失败）；随后实现纯核心（源范围、设备匹配、policy 映射、元数据字段）转绿；再集成 Gemma 实际档位执行路径并实现黑盒套件，最终纯单测 57/0、真实黑盒 186/0。
- **simplify-design**：复用既有显式 `ane_quant_policy`、`select_quant_profile` 分组/门槛/排序、Core ML cache config 与 IndexSignature preimage 路径，没有复制量化或选择算法；新字段仅 `QuantSelectionContext`（device + 源允许档位）、`QuantSelectionReport.device` 与 `AneQuantSourceKind` 源范围函数，均有明确事实用途；设备过滤在分组前，避免外部设备记录污染本机组；删除早先为 WeMM 预埋的不可达低精度 policy 映射，WeMM 仅保留 baseline 映射（T53d 再扩展）；不改 T32 malformed records 文件退出码 1、不改 WeMM auto 行为、不改显式档位语义。

## 范围、未决与风险

- 自动选中的低精度实际档位沿用显式 T29a/T30a/T31a 能力：官方高精度 safetensors、文本主干 64-token 短桶、768 维与 MRL 128/256/512/768；更长文本桶/媒体塔的低精度组合不在 T53c 范围（由对应实施项后续补齐）。
- GGUF/MLX 及其他已量化源仅由纯单测验证 `ane_quant_source_profiles` 返回仅 fp16 与回落；真实进程联验覆盖官方 safetensors 四档与预构建 Core ML 包诚实范围。
- fixture 的 p50/吞吐/精度为既有实测回放与明确标注的合成拒绝探针，不冒充本次新硬件测量；本次 ready 时间为独占窗口单次观测。
- 未执行 git add / commit / push；主 checkout 与其他 worktree 未写入；所有测试/服务子进程均由精确 PID SIGTERM/wait 回收，无残留。
