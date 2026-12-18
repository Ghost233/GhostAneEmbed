# T15 EmbeddingGemma 2 GGUF 高精度导入证据（真实 Core ML / ANE 服务）



- 工单：GhostAneEmbed #18 [T15] GGUF 高精度导入（父项 Home Repo #13；用户故事 10、13）

- 分支 / 派单基准：`issue/18-t15-gguf-high-precision` / `1e2b11ea9c07352e4fd7e5ef369613ecd14ba34370fcf5427edbd04bff190be8`

- 采集时间：2026-12-18T20:26:27Z（`docs/evidence/t15-gguf-high-precision.json` 记录）

- 主机：arm64 / macOS 27.2.1 (Build 26B131) / h17 ANE（16 cores，`ane-ioreg-H11ANEIn.txt`）

- 引擎 binary sha256：`e72bc3574f543a8500fc9e50a06e9a8553bbf6538f1e4d72522575c2e0c8da13`；`otool -L build/ghost-ane-embed` 仅列出 Accelerate、CoreFoundation、CoreGraphics、CoreML、Foundation、ImageIO、IOSurface、libicucore、libz、libc++、libSystem、libobjc（`t15-gguf-high-precision.otool-L.txt`，`contains_python=false`）。

- 运行时零 Python：引擎 C++20/Objective-C++ 不链接 Python、不起 Python 子进程；Python 仅用于本目录外部证据采集器 `tools/t15_reference/collect_evidence.py` 与独立比对，不在 CMake 构建/运行路径。



## 输入版本、来源与只读性



| 源 | 来源 | 字节 | inode | mtime_ns | SHA-256 |

| --- | --- | ---: | ---: | ---: | --- |

| F16 GGUF | 本机只读 `/Volumes/外挂/lmstudio/models/unsloth/embeddinggemma-2-GGUF/embeddinggemma-2-F16.gguf` | 557,950,240 | 298 | 1791395781441982150 | `0d4350867eddbb94af485501a3d07e9374c47779d88f8a39cd1abd6a8e2d0901` |

| BF16 GGUF | 上游 `unsloth/embeddinggemma-2-GGUF` 的 `embeddinggemma-2-BF16.gguf`（Hugging Face `resolve/main` 下载到外部只读源缓存 `/Volumes/外挂/cache/gemma-gguf/`，不入库） | 557,950,240 | 29694808 | 1797623159623467527 | `f315cbbb30dd487e44d501c8902abe88808755e43753a96beed1964f0a48aa4f` |

| 官方参考 | `google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e`；`tools/gemma_embedding_reference/references/google-embeddinggemma-2/`（FP32 PyTorch compute over official BF16 checkpoint） | — | — | — | `cases.json` `90775a092247503c9934110903d00e376bd512ac3347bbe23fcff9443c71a3b1`；`mrl_cases.json` `2a40805926f2d40b052bc58cbca00f7eed7ff523295b491046f51c212b36b5a9` |



- 源文件快照前后一致（`inputs_unchanged=true`；逐项 inode、mtime_ns、size、SHA-256 完全相同，见 `*.source-sha256-{before,after}.txt`、`*.source-stat-{before,after}.txt` 与 JSON 的 `inputs_before`/`inputs_after`）：采集器在冷/热服务、60 次推理负载、18 次派生拒绝运行后再次逐文件哈希/stat，两个源均未变化。所有派生拒绝文件仅写到 `/tmp/ghostane-t15-rejects-*` 稀疏副本，结束前删除。

- F16 元数据：GGUF v3、413 张量、48 KV、`general.architecture=gemma-embedding2`、`general.file_type=1`、`general.alignment` 未声明（默认 32）、`block_count=24`、`embedding_length=512`、`embedding_length_out=768`、`attention.head_count=4`、`feed_forward_length=2048`、`attention.sliding_window=1024`、`sliding_window_pattern` 在层 5/11/17/23 为 full、rope base 1,000,000 / swa 10,000、RMS eps 1e-6；token 数 262144。BF16 元数据同构，`general.file_type=32`。

- 实际档位：源 `source_dtype=f16-gguf` / `bf16-gguf`；目标 fp16 ML Program（`profile=fp16`、`effective_profile=fp16`）、`compute_units=cpuAndNeuralEngine`、`function=embed_64`、64-token 短桶、默认 768 维、MRL `[128,256,512,768]`、L2 归一化、输出 FP32；`requested_quant=original`（T28 隔离字段保留，默认 original；`--ane-quant fp16` 仍由同一 T28 隔离逻辑区分缓存键）。

- 源档位与类型检查：F16 GGUF 图权重 218 个 F16 + 194 个 F32 张量（总计 412 个图权重、136,784,920 元素），转换后 F16 218 / F32 194 / BF16 0；BF16 GGUF 218 个 BF16 + 194 个 F32，转换后 BF16 218 / F32 194 / F16 0。嵌入表 `token_embd.weight` 类型必须与源一致；图权重只接受源 16-bit 类型或 F32。两种源最大有限幅值均 87.5，FP16 溢出 0、非有限值 0。



## GGUF 命名空间映射与形状口径



`src/gemma_gguf_converter.{h,cpp}` 逐张量映射并校验；GGUF `ne` 维序（ne0 最快）是规范 HF 形状的反序，行主序字节不变（与官方 safetensors 校验：层范数/scale、GQA q/k/v/o、MLP、PLE 映射值与官方逐字节一致）：



| GGUF gemma-embedding2 | 规范 HF 张量 |

| --- | --- |

| `token_embd.weight` | `language_model.embed_tokens.weight` |

| `output.weight` | `language_model.embedding_projection.weight` |

| `output_norm.weight` | `language_model.norm.weight` |

| `per_layer_model_proj.weight` / `per_layer_proj_norm.weight` | `language_model.ple.per_layer_model_projection.weight` / `per_layer_projection_norm.weight` |

| `blk.N.attn_norm.weight` | `layers.N.input_layernorm.weight` |

| `blk.N.post_attention_norm.weight` | `layers.N.post_attention_layernorm.weight` |

| `blk.N.ffn_norm.weight` | `layers.N.pre_feedforward_layernorm.weight` |

| `blk.N.post_ffw_norm.weight` | `layers.N.post_feedforward_layernorm.weight` |

| `blk.N.post_norm.weight` | `layers.N.ple_block.post_per_layer_input_norm.weight` |

| `blk.N.layer_output_scale.weight` | `layers.N.layer_scalar` |

| `blk.N.inp_gate.weight` / `blk.N.proj.weight` | `layers.N.ple_block.per_layer_input_gate.weight` / `per_layer_projection.weight` |

| `blk.N.attn_q/k/v.weight`、`attn_output.weight` | `layers.N.self_attn.q/k/v/o_proj.weight` |

| `blk.N.attn_q_norm.weight` / `attn_k_norm.weight` | `layers.N.self_attn.q_norm.weight` / `k_norm.weight` |

| `blk.N.ffn_gate/up/down.weight` | `layers.N.mlp.gate_proj/up_proj/down_proj.weight` |



- llama.cpp GGUF 声明 `attention.sliding_window=1024`，官方 `config.json` 为 512；导入器严格接受 512 或 1024 并在 `source_details.sliding_window_metadata` 记录原值，`embed_64` 64-token 桶的有效掩码使用 512（`sliding_window_effective_for_embed64=512`，64<512/1024 时 local/global 掩码一致，不影响本工单最短桶）。其余架构关键字段（层数/宽度/头数/head_count_kv 序列/full 层位置/key-value 长度/rope base/RMS eps/词表数）逐项校验，不匹配即拒绝。

- 解析器 `gguf::MappedModel` 使用 `open(O_RDONLY)` + `mmap(PROT_READ, MAP_PRIVATE)`，核验 GGUF v2/v3 magic/version、张量名唯一、维非零且无乘溢出、数据段对齐（默认 32，支持合法 2 的幂 `general.alignment`）、偏移对齐、`absolute_offset+byte_size <= file_size`；仅支持 F32/F16/BF16，Q4_K 等类型在解析阶段以「tensor 名 + ggml type 名称/编号」拒绝。



## 原生生成产物与内容寻址缓存



`src/gemma_safetensors_converter.{h,cpp}` 共享构图/权重写出逻辑扩展为 `GemmaWeightSource` 抽象：T14 safetensors 源与 T15 GGUF 源都经 `generate_gemma_package_from_source` 生成同一 `embed_64` 图，权重编码由 `convert_raw_tensor_to_fp16`（F32/F16/BF16→FP16 IEEE RNE，溢出/非有限检测）完成；`src/mlprogram_writer.{h,cpp}` 保持原生 protobuf/MIL blob v2 写出。GGUF 模式生成 4 个输出资产 + 收尾报告，不合成 `tokenizer.json`（分词器直接从只读 GGUF 元数据加载）：



| 缓存内容（相对 entry） | F16 GGUF | BF16 GGUF |

| --- | ---: | ---: |

| `EmbeddingGemma2Text.mlpackage/Manifest.json` | 617 B，sha `d1e7de8b…` | 617 B，sha `d1e7de8b…` |

| `.../Data/com.apple.CoreML/model.mlmodel` | 585,647 B，sha `a546ba1724b0…`，4,784 ops | 585,647 B，同左 |

| `.../weights/weight.bin` | 273,791,616 B，sha `149527b68910…`，401 blobs | 273,791,616 B，同左 |

| `embeddings.bf16` | 268,435,456 B，source_dtype F16，sha `de18392ed53c…` | 268,435,456 B，source_dtype BF16，sha `56ebbdbfd706…`（与官方原始表一致） |

| `conversion_report.json` | 4.7 KB，`source_kind=gguf-file`、`source_dtype=f16-gguf`、namespace/类型计数 | 4.7 KB，`source_dtype=bf16-gguf` |

| `EmbeddingGemma2Text.mlmodelc/` | Core ML 编译产物（4 文件，由缓存 manifest 逐文件哈希） | 同左 |

| `tokenizer.json` | 不生成（tokenizer 直接读只读 GGUF 元数据） | 不生成 |



- 缓存条目（`/Volumes/外挂/cache/t15-evidence-cache/coreml/<key>/`）：

  - F16：key `bb8aa023606d6a9f008fc1765d0e810294ba61cf9d63805c14425d60691f351b`，源指纹 `82ef8bee3410620c871d8e25c7e6e477cf4b6d5eef10a0c8f43fe51ddd9e3cd6`；manifest 副本 `t15-gguf-high-precision.F16.manifest.json`，报告副本 `.F16.conversion-report.json`。

  - BF16：key `ba7f17ae14c4018d23cb05a36b5047f3a1ca139ac98e1364c0bcf18cb510bd3a`，源指纹 `9ee990259af3010d4e7f1254cc91c398fde4b04b2077450403ec41b5710830fe`；manifest 副本 `.BF16.manifest.json`，报告副本 `.BF16.conversion-report.json`。

- `manifest.config` 记录 `model_name=embeddinggemma-2`、`function_name=embed_64`、`bucket_tokens=64`、`compute_units=cpuAndNeuralEngine`、`profile=fp16`、`requested_quant=original`、`source_dtype=f16-gguf`/`bf16-gguf`、OS 版本；生成资产清单 5 项（package 三文件、`conversion_report.json`、`embeddings.bf16`），编译产物清单 4 项；`manifest.source.files` 单项记录只读 GGUF basename、557,950,240 字节和 SHA-256。`validate_coreml_cache_entry` 以实时 `compute_gemma_gguf_source_fingerprint` 重算并校验通过（`kHit`），`/props` 的 `weight_source_files` 为 4 个生成权重文件哈希。

- F16 外部表 `de18392e…` 与官方原表 `56ebbdbf…` 不同，原因是 F16 源先由官方 BF16 转 FP16，再按 ML Program 外部表契约 F16→BF16 RNE 回写；BF16 GGUF 的表字节与官方原表哈希一致。两者向量精度均满足门槛（见下）。



## 冷转换+编译 vs 热缓存命中（真实进程）



| 源 | 阶段 | 就绪耗时 | /health loading 采样 | 缓存决策 | 转换 | 编译 / 加载 / 缓存总计 |

| --- | --- | ---: | ---: | --- | --- | --- |

| F16 | 冷启动（转换+编译+加载） | 32,447.2 ms | 1,193 次 503 loading 后 200 ok | `decision=miss action=compile compile_calls=1` | `generated calls=1 conversion_ms=1562.823` | `compile_ms=478.291 load_ms=12255.713 total_ms=28646.284` |

| F16 | 热缓存命中 | 2,803.0 ms | 503 loading → 200 ok | `decision=hit action=load compile_calls=0` | `cache-hit calls=0 conversion_ms=0.000` | `compile_ms=0 load_ms=101.318 total_ms=1927.265`，manifest 字节不变 |

| BF16 | 冷启动（转换+编译+加载） | 30,641.3 ms | 1,248 次 503 loading 后 200 ok | `decision=miss action=compile compile_calls=1` | `generated calls=1 conversion_ms=2014.437` | `compile_ms=722.284 load_ms=12043.924 total_ms=29721.392` |

| BF16 | 热缓存命中 | 2,474.2 ms | 503 loading → 200 ok | `decision=hit action=load compile_calls=0` | `cache-hit calls=0 conversion_ms=0.000` | `compile_ms=0 load_ms=98.769 total_ms=1635.085`，manifest 字节不变 |



- 日志原文：`t15-gguf-high-precision.cold-F16.log`、`.warm-F16.log`、`.cold-BF16.log`、`.warm-BF16.log`；冷启动日志记录 `source_dtype=f16-gguf/bf16-gguf`、`source_gguf_sha256=0d435086…/f315cbbb…`、`weight_tensors=412 weight_elements=136784920 overflow=0 nonfinite=0 max_abs=87.5`，热启动 `gemma gguf conversion decision=cache-hit calls=0` 且 `compile_calls=0`。

- 最终黑盒复测（`t15-gguf-high-precision.blackbox-tests.txt`，同一 binary sha）记录 F16 冷 38,315.3 ms / 热 2,916.8 ms、BF16 冷 39,901.5 ms / 热 2,182.6 ms（157 条检查全通过）；冷/热绝对值随共享主机 Core ML/ANE 编译加载争用波动，均同时保留原始分项计时，不宣称无争用加速比。

- 热启动保留 503 loading 过渡（黑盒逐项断言），就绪后 `/health=200 {"status":"ok"}`；`/props`、`/v1/models`、`/v1/embeddings` 回显 `requested_quant=original`、`source_dtype`、`effective_profile=fp16`、`weight_conversion=f16-gguf-to-coreml-fp16+bf16-embedding-table`（或 bf16 对应字符串）、`modalities=["text"]`、`function=embed_64`、`bucket_tokens=64`、`output_dimensions=768`、MRL 维表与权重源哈希；完整 `/props`/`/v1/models` 在 JSON 的 `cold.props`/`cold.models`。



## 精度与向量误差（逐 case / 每源 / 冷热各一轮）



F16 与 BF16 两种源的实测结果在 15 位小数一致（输出向量与 T14 原生 safetensors 转换一致；热输出相对冷最大绝对差 0.000000）。验收门限：有限值、L2 归一化、官方参考余弦 ≥ 0.999；MRL 128/256/512/768 逐维重新 L2 归一化后同门限。逐项 9+36 行（HTTP 状态、token 数、范数、余弦、最大绝对差、输入文本）在两源的 `cold.vectors`/`warm.vectors` 中完整保留。



### 原生 768 维（每源 9/9 PASS，冷/热同值；最小余弦 0.999984093537）



| case | token 预期/实际 | L2 范数 | 对官方 FP32 参考 cosine | 最大绝对差 | 有限值 | 结果 |

| --- | --- | ---: | ---: | ---: | --- | --- |

| text-en-short | 4/4 | 0.999999995 | 0.999995605115 | 0.000344 | True | PASS |

| text-en-sentence | 12/12 | 1.000000000 | 0.999984093537 | 0.000656 | True | PASS |

| text-zh-basic | 8/8 | 0.999999997 | 0.999997235884 | 0.000286 | True | PASS |

| text-code | 16/16 | 1.000000001 | 0.999991984831 | 0.000538 | True | PASS |

| text-multilingual | 22/22 | 1.000000005 | 0.999993889630 | 0.000449 | True | PASS |

| text-raw-literal | 16/16 | 0.999999998 | 0.999997156520 | 0.000266 | True | PASS |

| text-punctuation-whitespace | 18/18 | 1.000000000 | 0.999994433434 | 0.000356 | True | PASS |

| text-near-bucket | 53/53 | 1.000000003 | 0.999995499240 | 0.000393 | True | PASS |

| text-at-bucket-64 | 64/64 | 1.000000000 | 0.999995401067 | 0.000365 | True | PASS |



### MRL 128 / 256 / 512 / 768（每源 9×4=36 项 PASS，冷/热同值）



| dimensions | 每源项数 | 最小余弦（F16 与 BF16 相同） | 最大 L2 偏差 | 有限值 |

| ---: | ---: | ---: | ---: | --- |

| 128 | 9 | 0.999989869674 | ≤ 2.02e-8 | True |

| 256 | 9 | 0.999986831188 | ≤ 2.02e-8 | True |

| 512 | 9 | 0.999985529454 | ≤ 2.02e-8 | True |

| 768 | 9 | 0.999984093537 | ≤ 2.02e-8 | True |



- 超长输入（官方 77-token overflow case）：两源冷均返回 HTTP 400，响应含 `77 tokens`、`exceeds`、`64-token`，不静默截断（`overflow.result=PASS`）。

- `/tokenize` 官方 43/43 逐 token ID 一致、`/detokenize` 官方 101/101 文本一致（每源冷均验证；`tokenizer.cases` 在 JSON 中）。T02 更新后 `gemma_tokenizer_blackbox` 95 checks/0 failures，同时验证完整 GGUF 就绪 200 与元数据-only GGUF 旧契约（503 not_loaded、`/tokenize` 字节回退 `[2,101,1]`、`/detokenize="a"`、`/v1/embeddings` 503）。



## ANE 执行证据（compute plan + IOKit + 真实负载）



- 两源启动日志 compute plan 均为：`compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000`（Neural Engine 权重 1.000000；未分配 op 为常量/非计算类）。

- 每个源冷启动就绪后以真实 `/v1/embeddings` 连续 60 次（128/256/512/768 维轮转）负载期间并发采集 `ioreg -l -w0 -r -c H1xANELoadBalancer`：

  - F16：60/60 HTTP 200，总耗时 244.4 ms，均值 4.074 ms，p50 4.089 ms，p95 4.492 ms，max 4.581 ms；服务进程 pid `79687`，原始快照 `t15-gguf-high-precision.F16.ane-ioreg-during.txt` 命中 `"IOUserClientCreator" = "pid 79687, ghost-ane-embed"`。

  - BF16：60/60 HTTP 200，总耗时 262.9 ms，均值 4.381 ms，p50 4.306 ms，p95 4.953 ms，max 6.836 ms；服务进程 pid `80584`，原始快照 `t15-gguf-high-precision.BF16.ane-ioreg-during.txt` 命中 `"IOUserClientCreator" = "pid 80584, ghost-ane-embed"`。

- 硬件节点 `ioreg -l -w0 -r -c H11ANEIn` 原始输出 `t15-gguf-high-precision.ane-ioreg-H11ANEIn.txt`：ANEArchitectureTypeStr=h17、ANE cores 16；JSON 记录 `ioreg_pid_match` 与 `ioreg_pid_attributed=true`，只把本次服务 pid 的客户端归属本工单，不把共享主机其他 ghost-ane-embed 进程算入。



## 拒绝诊断（真实 CLI；每源 9 个派生副本场景，共 18 项全部 PASS、exit 1）



| 场景 | 预期定位 | 实测（F16 源实际诊断；BF16 源同格式，类型场景为 `has type F16; bf16-gguf ... expects BF16 or F32`） | 日志 |

| --- | --- | --- | --- |

| 缺失张量（派生副本把 `blk.0.proj.weight` 改名为同长 `blk.0.pr0j.weight`） | 诊断点名 GGUF 张量和规范槽 | `GGUF file is missing tensor 'blk.0.proj.weight' (required for canonical 'language_model.layers.0.ple_block.per_layer_projection.weight')` | `.reject-F16-missing-tensor.log` / `.reject-BF16-missing-tensor.log` |

| 形状错误（`blk.0.ffn_down.weight` 首维 2048→1024） | 点名张量、实际与预期形状 | `GGUF tensor 'blk.0.ffn_down.weight' (canonical 'language_model.layers.0.mlp.down_proj.weight') has shape [1024, 512] (canonical [512, 1024]), expected [2048, 512] (canonical [512, 2048]) in GGUF ne order` | `.reject-{F16,BF16}-wrong-shape.log` |

| 高精度类型不兼容（F16 源把 `blk.0.attn_v.weight` 改 BF16；BF16 源改 F16） | 点名张量、实际类型与源允许类型 | `GGUF tensor 'blk.0.attn_v.weight' (canonical 'language_model.layers.0.self_attn.v_proj.weight') has type BF16; f16-gguf high-precision source expects F16 or F32 graph weights` | `.reject-{F16,BF16}-incompatible-type.log` |

| 量化类型 Q4_K（`blk.0.attn_q.weight` type=12） | 点名张量与非高精度类型 | `GGUF tensor 'blk.0.attn_q.weight' has unsupported ggml type Q4_K (code 12); high-precision GGUF import supports F32, F16 and BF16` | `.reject-{F16,BF16}-unsupported-q4k.log` |

| 偏移未对齐（`blk.0.attn_k.weight` offset+1） | 点名张量和对齐要求 | `GGUF tensor 'blk.0.attn_k.weight' data offset 276573217 is not aligned to 32 bytes` | `.reject-{F16,BF16}-misaligned-offset.log` |

| 偏移越界（同张量 offset 超出文件） | 点名张量与文件大小 | `GGUF tensor 'blk.0.attn_k.weight' data offset 557950752 is out of bounds for file size 557950240` | `.reject-{F16,BF16}-out-of-bounds-offset.log` |

| 架构不符（`general.architecture=gemma-embeddingX`） | 点名实际/预期架构 | `unsupported GGUF architecture: general.architecture='gemma-embeddingX' (expected 'gemma-embedding2')` | `.reject-{F16,BF16}-architecture-mismatch.log` |

| 截断头（仅取源前 32 字节） | 明确 EOF | `unexpected end of file while reading GGUF metadata`（exit 1） | `.reject-{F16,BF16}-truncated-header.log` |

| 非 GGUF 文件 | 明确 bad magic | `is not a GGUF file (bad magic)`（exit 1） | `.reject-{F16,BF16}-non-gguf.log` |



- 派生副本在 `/tmp/ghostane-t15-rejects-*` 以源头部字节修改 + 稀疏扩展到原文件大小构造；只用于校验解析/形状/类型诊断，不会写入源。18 次拒绝运行后再次快照两个源，inode/mtime/size/SHA-256 仍完全相同。

- 单元测试 `tests/gemma_gguf_converter_tests.cpp`（22 checks）另以合成 GGUF 验证：23 条命名映射、F32/F16/BF16 张量维序/偏移/字节大小解析、bad magic/截断/未对齐/越界/超文件大小/Q4_K/重复名/零维拒绝诊断、`general.alignment=16` 生效、单文件指纹与 `source_dtype`/`requested_quant` cache key 隔离；输出见 `.unit-tests.txt`。



## 自动化验证与证据文件



| 验证命令（workdir = 本 worktree） | 退出码 | 结果摘要 | 证据文件 |

| --- | ---: | --- | --- |

| `./build/gemma_gguf_converter_tests` | 0 | 22 checks, 0 failures | `t15-gguf-high-precision.unit-tests.txt` |

| `./build/gemma_gguf_blackbox_tests ./build/ghost-ane-embed <F16.gguf> <BF16.gguf> tools/gemma_embedding_reference/references/google-embeddinggemma-2 tools/gemma_tokenizer_reference/references/google-embeddinggemma-2/cases.json` | 0 | 157 checks, 0 failures（F16 与 BF16 冷/热、tokenizer、9+36 向量、缓存隔离、拒绝与只读） | `t15-gguf-high-precision.blackbox-tests.txt` |

| `HOME=/tmp/ghostane-t15-home CFFIXED_USER_HOME=/tmp/ghostane-t15-home TMPDIR=/tmp GHOST_ANE_EMBED_CACHE_DIR=/Volumes/外挂/cache/t15-dev-cache ./build/tokenizer_blackbox_tests ./build/ghost-ane-embed tools/gemma_tokenizer_reference/references/google-embeddinggemma-2/cases.json <F16.gguf>` | 0 | 95 checks, 0 failures（完整 GGUF 就绪 + 元数据-only T02 旧契约 + 43/101 分词） | `t15-gguf-high-precision.tokenizer-blackbox-tests.txt` |

| `./build/gemma_safetensors_blackbox_tests ./build/ghost-ane-embed /Volumes/外挂/cache/gemma-official/google-embeddinggemma-2 tools/gemma_embedding_reference/references/google-embeddinggemma-2` | 0 | 65 checks, 0 failures（T14 共用构图重构回归） | `t15-gguf-high-precision.t14-regression.txt` |

| `ctest --test-dir build -R '^(gemma_converter|gemma_gguf_converter|gemma_cache|gemma_tokenizer_json|embedding_http|model_metadata|ane_quant|blackbox)$' --output-on-failure` | 0 | 8/8 passed | `t15-gguf-high-precision.ctest-quick.txt` |

| `cmake --build build -j 8` | 0 | 全目标构建成功，engine sha `e72bc357…` | — |



重放采集：`python3 -B tools/t15_reference/collect_evidence.py --exe build/ghost-ane-embed --f16 <F16.gguf> --bf16 <BF16.gguf> --cache-dir /Volumes/外挂/cache/t15-evidence-cache --out-dir docs/evidence`（先清空专用证据缓存以重测冷启动；外部 Python 只读参考与收集，不参与引擎运行）。



证据文件清单：`t15-gguf-high-precision.json`（完整结构化逐项输入/预期/实际：源快照、每源冷/热、9 原生+36 MRL 共冷热逐行、tokenizer 用例计数、props/models、负载分时与 IOKit 归属、18 拒绝诊断、manifest/报告副本引用）；每源 `.manifest.json`、`.conversion-report.json`、冷/热日志、`.ane-ioreg-during.txt`；共享 `.ane-ioreg-H11ANEIn.txt`、`.otool-L.txt`、`.source-sha256-{before,after}.txt`、`.source-stat-{before,after}.txt`、18 个 `.reject-*.log`；自动化输出 `.blackbox-tests.txt`、`.unit-tests.txt`、`.tokenizer-blackbox-tests.txt`、`.t14-regression.txt`、`.ctest-quick.txt`。



## 范围与未决说明



- 本工单只交付 F16/BF16 高精度 GGUF 直接导入文本主干（`embed_64` 最短 64 桶）；不实现 Q8_0/Q4_K 等量化 GGUF（T16a/T16b）、MLX（T17–T18b）、长桶 T07/T24、批量/生成/动态 MoE、远程媒体下载或宿主集成。遇到非 F16/BF16/F32/非法结构的 GGUF 以明确诊断拒绝，不影响现有兼容包、safetensors、WeMM 或视觉路径。

- GGUF 高精度模式为文本-only；含 `mmproj` 的视觉/音频扩展不在本工单范围，传入 `--mmproj` 被明确拒绝。`/tokenize`、`/detokenize` 与 `/v1/embeddings` 均按单进程单模型运行。

- 冷启动实测绝对值受共享主机其他工单 Core ML/ANE 争用影响，故同时记录原始分项编译/加载/转换毫秒数、黑盒最终复测与 IOKit pid 归属；不将本次单向测速外推为无争用性能承诺。

- T02 契约更新：完整 GGUF（`tensor_count>0`）从旧的 tokenizer-only 模式升级为完整 T15 服务，`/health` 最终 200；`tensor_count=0` 元数据-only GGUF 继续 T02 旧契约并已有回归测试。
