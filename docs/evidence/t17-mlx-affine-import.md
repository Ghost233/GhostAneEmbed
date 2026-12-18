# T17 EmbeddingGemma 2 MLX affine 导入证据（真实 Core ML / ANE 服务，零 Python 原生反量化）

- 工单：GhostAneEmbed #22 [T17] MLX affine 导入（父项 Home Repo #13；用户故事 10、13）
- 分支：`issue/22-t17-mlx-affine-import`（基准 `f7feff9`，未在实现中提交，由 lead 统一核验）
- 采集时间：2026-12-18T21:41:27Z（`docs/evidence/t17-mlx-affine-import.json`；外部采集器 `tools/t17_reference/collect_evidence.py`）
- 主机：arm64 / macOS-27.2.1-arm64-arm-64bit / 68719476736 字节内存 / macOS 27.2.1；ANE 硬件节点见 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.ane-ioreg-H11ANEIn.txt`（h17，16 ANE cores，FirmwareLoaded=Yes）
- 引擎 binary SHA-256：`68d5669b95ceaa6dbfb15c5553a147b9b4f3c661e671d72ff706517c4b7474b1`；`otool -L` 仅列出 /System/Library/Frameworks/Accelerate.framework/Versions/A/Accelerate、/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation、/System/Library/Frameworks/CoreGraphics.framework/Versions/A/CoreGraphics、/System/Library/Frameworks/CoreML.framework/Versions/A/CoreML、/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation、/System/Library/Frameworks/ImageIO.framework/Versions/A/ImageIO、/System/Library/Frameworks/IOSurface.framework/Versions/A/IOSurface、/usr/lib/libicucore.A.dylib、/usr/lib/libz.1.dylib、/usr/lib/libc++.1.dylib、/usr/lib/libSystem.B.dylib、/usr/lib/libobjc.A.dylib，`contains_python=false`（`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.otool-L.txt`）。运行时零 Python/MLX 依赖；Python 仅用于外部参考/证据采集，不在构建或运行路径。

## 输入版本、配置与只读性

- 官方源：`google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e`，只读 `/Volumes/外挂/cache/gemma-official/google-embeddinggemma-2`（config.json `b8f1e993…`、model.safetensors `197a3296…` 1,488,915,288 B、tokenizer.json `4d777ef5…`）；7 个只读 MLX affine 转换目录由外部 MLX 0.33.0 环境 `mx.quantize` 落盘至 `/Volumes/外挂/cache/gemma-mlx-affine/`（不入库），生成清单 `/Volumes/外挂/cache/gemma-mlx-affine/manifest.json`，SHA-256 `793ca84390036497…`。
- 每个目录只含 `config.json`、`model.safetensors`、`tokenizer.json`（文件 0444 / 目录 0555），源快照前后逐项一致见下表与 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.source-stat-before.txt` / `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.source-stat-after.txt`；拒绝场景仅在 `/tmp` 派生副本（symlink 或稀疏头副本）上进行。

| 源 | source_dtype | 默认量化 | 覆盖（逐模块） | model.safetensors 字节 | model.safetensors SHA-256 |
| --- | --- | --- | --- | ---: | --- |
| uniform-2bit-g64 | `mlx-affine-2bit-g64` | 2bit g64 affine | 无 | 84,920,813 | `97d00db688940f17991f64718778b4b597da1aee15032e781b1fd0ccc047aedc` |
| uniform-3bit-g64 | `mlx-affine-3bit-g64` | 3bit g64 affine | 无 | 118,787,030 | `bbaf40f7e9fa2bc15b0233187d73d3755b10b3b848908c21b8bff4f9fc48d797` |
| uniform-4bit-g64 | `mlx-affine-4bit-g64` | 4bit g64 affine | 无 | 152,653,414 | `582f404f8c59911b2f1c3d4c88f5cd1a1d37811f6a1f677584011edfb184dc3b` |
| uniform-5bit-g64 | `mlx-affine-5bit-g64` | 5bit g64 affine | 无 | 186,519,562 | `3ca4ee3478f41b2845425a55f03224f90e8b6d19deb233057b45a09af915a477` |
| uniform-6bit-g64 | `mlx-affine-6bit-g64` | 6bit g64 affine | 无 | 220,385,446 | `f030a7a1a66d74a14f38d47017ffb83eb031cea69809ee0211b8245713bb8678` |
| uniform-8bit-g64 | `mlx-affine-8bit-g64` | 8bit g64 affine | 无 | 288,117,073 | `40f4edaf6b968d9cbbef219558308f74f9bbfc40adc9d720ff617cc7ca898fc7` |
| mixed-overrides | `mlx-affine-mixed` | 4bit g64 affine | embed_tokens=false；embedding_projection=8bit-g128；ple.per_layer_model_projection=6bit-g32；layers.0.self_attn.q_proj=6bit-g32；layers.0.self_attn.k_proj=2bit-g128；layers.0.self_attn.v_proj=false；layers.0.self_attn.o_proj=5bit-g32；layers.0.mlp.down_proj=8bit-g128；layers.1.mlp.gate_proj=3bit-g32；layers.2.mlp.up_proj=2bit-g32；layers.5.self_attn.q_proj=4bit-g128；layers.5.self_attn.k_proj=4bit-g64；layers.7.self_attn.q_proj=true；layers.23.self_attn.o_proj=false；layers.23.mlp.down_proj=6bit-g128 | 350,240,245 | `6d0dca252d9a69054297691af59d447738320579e88ab54059467390ab277017` |

- `config.json` 保留官方架构并带 `quantization` 与等值 `quantization_config`；`model.safetensors` 头 `__metadata__={"format":"mlx"}`，仅包含 413 个 `language_model.*` 文本主干张量。`U32` 打包 `weight` 行内为小端连续位流（第 i 个元素位于 bit `i*bits`，LSB-first，3/5/6-bit 跨字节），`scales`/`biases` 为 BF16，每个分组 `group_size` 个连续输入维度共享一个 scale/bias；反量化 `w = q * scale + bias`。
- 真实源校验：`tools/t17_reference/generate_reference.py` 独立用 numpy 读取 safetensors 头并逐模块核对 U32 weight 形状 `[rows, cols*bits/32]`、BF16 scales/biases 形状 `[rows, cols/group_size]` 与 config 位宽/分组一致；`tests/gemma_mlx_blackbox_tests.cpp` 另行核对 7 个源的 header 与生成清单逐模块一致，以及 `conversion_report.json` 的逐模块 `bits`/`group_size`/`mode`/形状/dtype/schemes。

## 独立参考与验收口径

- 同源 CPU FP32 反量化参考（门槛）：`same-source-cpu-fp32-dequantized-pytorch`；设备 `cpu`；参考生成器 `tools/t17_reference/generate_reference.py` 用独立 numpy CPU FP32 反量化同一 MLX 源（BF16 scales/biases 精确扩展为 FP32），替换官方 PyTorch FP32 模型文本权重后运行官方前向（9 条 raw 文本，bos=2/eos=1，真实 token 均值池化，L2 归一化）。参考文件 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/tools/t17_reference/references/google-embeddinggemma-2/mlx_affine_cases.json` SHA-256 `d06dfd60bc5be6a1de96ff3fcd2a639ac8a33ab5503c51858b482f28f51bfa51`。
- 验收门限：每条同源参考余弦 ≥ `0.995`；同时核对有限值、L2 范数（|norm-1| ≤ 0.005）、精确 token 数、768 原生与 MRL 128/256/512/768（逐维取同源参考前 d 维重归一化）。对官方高精度参考的余弦按共同口径**对照记录、不作门槛**（已量化源的门槛是同源 CPU FP32 反量化参考）。官方参考环境自身对已存 T03 参考的最小余弦 `0.9999999999999998`。
- 单元参考夹具：`tests/fixtures/gemma_mlx_affine_reference.json`（21 例 = 2/3/4/5/6/8-bit × group 32/64/128 的 F32 scales/biases 18 例 + BF16×2/F16×1），由 `mx.quantize`/`mx.dequantize` 生成原始字节与期望 FP32 值；C++ 解码器逐例对比容差 1e-5。

## 真实进程冷转换 / 热缓存与输出结果（逐源）

| 源 | 冷就绪 ms | 503 loading 采样 | 冷 cache | 转换 calls/ms | compile ms / load ms | 热就绪 ms | 热 cache / 转换 calls | 冷同源余弦 min | 热同源余弦 min | 官方余弦 min（实际，仅对照） | 冷/热 9 原生 | 冷 MRL 36 | 冷热差 max | manifest 不变 | 源只读不变 |
| --- | ---: | ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- | ---: | --- | --- |
| uniform-2bit-g64 | 211808.9 | 7977 | miss/compile / fbaeaa74e0cb… | generated/1/2916.684 | 549.019 / 132033.307 | 1388.6 | hit/0 | 0.999392 | 0.999392 | 0.589283 | PASS | PASS | 0.000000 | True | True |
| uniform-3bit-g64 | 115177.9 | 4348 | miss/compile / 6cfa19f40bee… | generated/1/2355.816 | 447.562 / 65827.509 | 44315.8 | hit/0 | 0.999980 | 0.999980 | 0.880430 | PASS | PASS | 0.000000 | True | True |
| uniform-4bit-g64 | 79201.0 | 2982 | miss/compile / c21c303fc67b… | generated/1/2037.065 | 505.296 / 31962.328 | 36724.7 | hit/0 | 0.999988 | 0.999988 | 0.946775 | PASS | PASS | 0.000000 | True | True |
| uniform-5bit-g64 | 114274.8 | 4301 | miss/compile / b6d8a1ae5377… | generated/1/2113.271 | 493.790 / 45646.536 | 143334.9 | hit/0 | 0.999979 | 0.999979 | 0.986573 | PASS | PASS | 0.000000 | True | True |
| uniform-6bit-g64 | 138490.4 | 5214 | miss/compile / 83d15b01b404… | generated/1/2046.572 | 492.748 / 74533.208 | 1716.3 | hit/0 | 0.999980 | 0.999980 | 0.995310 | PASS | PASS | 0.000000 | True | True |
| uniform-8bit-g64 | 154640.8 | 5775 | miss/compile / 13e1e5a8be8d… | generated/1/2454.507 | 499.889 / 60763.815 | 238948.9 | hit/0 | 0.999981 | 0.999981 | 0.999542 | PASS | PASS | 0.000000 | True | True |
| mixed-overrides | 217946.6 | 8081 | miss/compile / e005b122e5eb… | generated/1/2193.070 | 473.660 / 73676.806 | 2178.1 | hit/0 | 0.999986 | 0.999986 | 0.957624 | PASS | PASS | 0.000000 | True | True |

- 冷启动每个源均记录 `coreml cache decision=miss action=compile compile_calls=1`、`gemma mlx conversion decision=generated calls=1 conversion_ms>0`、`weight_tensors=412 weight_elements=136784920 overflow=0 nonfinite=0 max_abs=87.5`、`quantized_modules` 与源 SHA-256；热启动均 `decision=hit action=load compile_calls=0 compile_ms=0`、`gemma mlx conversion decision=cache-hit calls=0 conversion_ms=0`，manifest 字节不变。完整日志与逐项字段见 `.json` 和 `docs/evidence/t17-mlx-affine-import.<源>.cold.log` / `.warm.log`。
- 所有源 compute plan 相同：`compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000`（Neural Engine 权重 1.000000；未分配为常量/非计算 op）。缓存产物：`EmbeddingGemma2Text.mlpackage`（585,647 B model.mlmodel，4,784 ops，401 weight blobs，273,791,616 B weight.bin）、`embeddings.bf16`（268,435,456 B）、`tokenizer.json`、`conversion_report.json`、编译 `.mlmodelc`；6 项生成资产 + 4 项编译产物。
- `requested_quant` 隔离：同源 `--ane-quant fp16` 真实启动选中新的独立 cache entry，manifest 记录 `requested_quant=fp16`、`source_dtype` 不变、`profile=fp16`；原 `original` 条目及 manifest 字节保持不变。缓存 key 同时隔离 `mlx-affine-2/3/4/5/6/8bit-g64` 与 `mlx-affine-mixed`。

## 逐项参考对照（9 原生 × 每源，冷/热一致）

### uniform-2bit-g64（`mlx-affine-2bit-g64`）

| case | 输入（raw，无任务前缀） | token 预期/实际 | L2 范数 | 同源 CPU FP32 余弦 | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | 结果 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| text-en-short | `hello world` | 4/4 | 0.999999998 | 0.999937104 | 0.800611777 | 0.001476 | PASS |
| text-en-sentence | `The quick brown fox jumps over the lazy dog.` | 12/12 | 0.999999996 | 0.999785139 | 0.736730851 | 0.002432 | PASS |
| text-zh-basic | `北京今天的天气怎么样？` | 8/8 | 1.000000001 | 0.999717157 | 0.656531658 | 0.003344 | PASS |
| text-code | `def add(a, b):\n    return a + b\n` | 16/16 | 0.999999996 | 0.999392344 | 0.651698703 | 0.004132 | PASS |
| text-multilingual | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 22/22 | 1.000000003 | 0.999922413 | 0.743447913 | 0.001502 | PASS |
| text-raw-literal | `task: search result \| query: What is the capital of France?` | 16/16 | 0.999999995 | 0.999530773 | 0.589283432 | 0.003324 | PASS |
| text-punctuation-whitespace | `  Leading and trailing spaces, commas, semicolons; tabs	ok!  ` | 18/18 | 0.999999990 | 0.999806016 | 0.699876581 | 0.002485 | PASS |
| text-near-bucket | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 53/53 | 1.000000005 | 0.999811078 | 0.653406511 | 0.002303 | PASS |
| text-at-bucket-64 | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 64/64 | 0.999999996 | 0.999792679 | 0.642824859 | 0.002974 | PASS |

- MRL：128 维 9 项最小余弦 0.999685（PASS）；256 维 9 项最小余弦 0.999547（PASS）；512 维 9 项最小余弦 0.999436（PASS）；768 维 9 项最小余弦 0.999392（PASS）。
- 超长输入（官方 77-token `a`×600）：HTTP 400，诊断含 `77 tokens`/`exceeds`/`64-token`，不静默截断（PASS）。热输出相对冷最大绝对差 0.000000；热输出对同源参考全部通过。

### uniform-3bit-g64（`mlx-affine-3bit-g64`）

| case | 输入（raw，无任务前缀） | token 预期/实际 | L2 范数 | 同源 CPU FP32 余弦 | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | 结果 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| text-en-short | `hello world` | 4/4 | 0.999999991 | 0.999995863 | 0.941518624 | 0.000387 | PASS |
| text-en-sentence | `The quick brown fox jumps over the lazy dog.` | 12/12 | 1.000000000 | 0.999992040 | 0.883595604 | 0.000489 | PASS |
| text-zh-basic | `北京今天的天气怎么样？` | 8/8 | 1.000000008 | 0.999981041 | 0.922333847 | 0.000975 | PASS |
| text-code | `def add(a, b):\n    return a + b\n` | 16/16 | 0.999999995 | 0.999980304 | 0.880430473 | 0.000802 | PASS |
| text-multilingual | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 22/22 | 1.000000000 | 0.999993678 | 0.937085707 | 0.000498 | PASS |
| text-raw-literal | `task: search result \| query: What is the capital of France?` | 16/16 | 0.999999996 | 0.999996584 | 0.952930735 | 0.000425 | PASS |
| text-punctuation-whitespace | `  Leading and trailing spaces, commas, semicolons; tabs	ok!  ` | 18/18 | 1.000000003 | 0.999986694 | 0.927011092 | 0.000602 | PASS |
| text-near-bucket | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 53/53 | 1.000000000 | 0.999994530 | 0.925113709 | 0.000440 | PASS |
| text-at-bucket-64 | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 64/64 | 0.999999997 | 0.999996000 | 0.928002242 | 0.000391 | PASS |

- MRL：128 维 9 项最小余弦 0.999987（PASS）；256 维 9 项最小余弦 0.999982（PASS）；512 维 9 项最小余弦 0.999982（PASS）；768 维 9 项最小余弦 0.999980（PASS）。
- 超长输入（官方 77-token `a`×600）：HTTP 400，诊断含 `77 tokens`/`exceeds`/`64-token`，不静默截断（PASS）。热输出相对冷最大绝对差 0.000000；热输出对同源参考全部通过。

### uniform-4bit-g64（`mlx-affine-4bit-g64`）

| case | 输入（raw，无任务前缀） | token 预期/实际 | L2 范数 | 同源 CPU FP32 余弦 | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | 结果 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| text-en-short | `hello world` | 4/4 | 1.000000004 | 0.999994925 | 0.984263324 | 0.000352 | PASS |
| text-en-sentence | `The quick brown fox jumps over the lazy dog.` | 12/12 | 1.000000002 | 0.999994786 | 0.946774627 | 0.000413 | PASS |
| text-zh-basic | `北京今天的天气怎么样？` | 8/8 | 1.000000000 | 0.999996574 | 0.989344374 | 0.000351 | PASS |
| text-code | `def add(a, b):\n    return a + b\n` | 16/16 | 0.999999998 | 0.999987807 | 0.966006722 | 0.000719 | PASS |
| text-multilingual | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 22/22 | 1.000000004 | 0.999994421 | 0.984235295 | 0.000435 | PASS |
| text-raw-literal | `task: search result \| query: What is the capital of France?` | 16/16 | 0.999999998 | 0.999997532 | 0.989463441 | 0.000264 | PASS |
| text-punctuation-whitespace | `  Leading and trailing spaces, commas, semicolons; tabs	ok!  ` | 18/18 | 1.000000002 | 0.999994585 | 0.983538096 | 0.000373 | PASS |
| text-near-bucket | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 53/53 | 1.000000006 | 0.999996375 | 0.979830820 | 0.000338 | PASS |
| text-at-bucket-64 | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 64/64 | 1.000000003 | 0.999992532 | 0.981465602 | 0.000421 | PASS |

- MRL：128 维 9 项最小余弦 0.999993（PASS）；256 维 9 项最小余弦 0.999990（PASS）；512 维 9 项最小余弦 0.999988（PASS）；768 维 9 项最小余弦 0.999988（PASS）。
- 超长输入（官方 77-token `a`×600）：HTTP 400，诊断含 `77 tokens`/`exceeds`/`64-token`，不静默截断（PASS）。热输出相对冷最大绝对差 0.000000；热输出对同源参考全部通过。

### uniform-5bit-g64（`mlx-affine-5bit-g64`）

| case | 输入（raw，无任务前缀） | token 预期/实际 | L2 范数 | 同源 CPU FP32 余弦 | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | 结果 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| text-en-short | `hello world` | 4/4 | 1.000000002 | 0.999995873 | 0.997305114 | 0.000386 | PASS |
| text-en-sentence | `The quick brown fox jumps over the lazy dog.` | 12/12 | 0.999999994 | 0.999979179 | 0.986572789 | 0.000986 | PASS |
| text-zh-basic | `北京今天的天气怎么样？` | 8/8 | 1.000000003 | 0.999996333 | 0.996975413 | 0.000291 | PASS |
| text-code | `def add(a, b):\n    return a + b\n` | 16/16 | 0.999999999 | 0.999990377 | 0.989938695 | 0.000581 | PASS |
| text-multilingual | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 22/22 | 0.999999994 | 0.999994653 | 0.995393948 | 0.000412 | PASS |
| text-raw-literal | `task: search result \| query: What is the capital of France?` | 16/16 | 1.000000001 | 0.999996962 | 0.997009700 | 0.000363 | PASS |
| text-punctuation-whitespace | `  Leading and trailing spaces, commas, semicolons; tabs	ok!  ` | 18/18 | 1.000000003 | 0.999993617 | 0.994570298 | 0.000532 | PASS |
| text-near-bucket | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 53/53 | 0.999999995 | 0.999994848 | 0.994564276 | 0.000477 | PASS |
| text-at-bucket-64 | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 64/64 | 0.999999998 | 0.999995337 | 0.993379947 | 0.000381 | PASS |

- MRL：128 维 9 项最小余弦 0.999989（PASS）；256 维 9 项最小余弦 0.999982（PASS）；512 维 9 项最小余弦 0.999980（PASS）；768 维 9 项最小余弦 0.999979（PASS）。
- 超长输入（官方 77-token `a`×600）：HTTP 400，诊断含 `77 tokens`/`exceeds`/`64-token`，不静默截断（PASS）。热输出相对冷最大绝对差 0.000000；热输出对同源参考全部通过。

### uniform-6bit-g64（`mlx-affine-6bit-g64`）

| case | 输入（raw，无任务前缀） | token 预期/实际 | L2 范数 | 同源 CPU FP32 余弦 | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | 结果 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| text-en-short | `hello world` | 4/4 | 0.999999997 | 0.999994514 | 0.999036796 | 0.000443 | PASS |
| text-en-sentence | `The quick brown fox jumps over the lazy dog.` | 12/12 | 0.999999999 | 0.999980403 | 0.995310162 | 0.000709 | PASS |
| text-zh-basic | `北京今天的天气怎么样？` | 8/8 | 1.000000000 | 0.999995762 | 0.999470799 | 0.000385 | PASS |
| text-code | `def add(a, b):\n    return a + b\n` | 16/16 | 0.999999999 | 0.999990932 | 0.997795854 | 0.000538 | PASS |
| text-multilingual | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 22/22 | 1.000000001 | 0.999994869 | 0.999016390 | 0.000413 | PASS |
| text-raw-literal | `task: search result \| query: What is the capital of France?` | 16/16 | 1.000000001 | 0.999997374 | 0.999405456 | 0.000271 | PASS |
| text-punctuation-whitespace | `  Leading and trailing spaces, commas, semicolons; tabs	ok!  ` | 18/18 | 0.999999999 | 0.999994772 | 0.999053968 | 0.000382 | PASS |
| text-near-bucket | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 53/53 | 1.000000000 | 0.999995408 | 0.998769697 | 0.000430 | PASS |
| text-at-bucket-64 | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 64/64 | 1.000000006 | 0.999994364 | 0.998528306 | 0.000492 | PASS |

- MRL：128 维 9 项最小余弦 0.999988（PASS）；256 维 9 项最小余弦 0.999984（PASS）；512 维 9 项最小余弦 0.999981（PASS）；768 维 9 项最小余弦 0.999980（PASS）。
- 超长输入（官方 77-token `a`×600）：HTTP 400，诊断含 `77 tokens`/`exceeds`/`64-token`，不静默截断（PASS）。热输出相对冷最大绝对差 0.000000；热输出对同源参考全部通过。

### uniform-8bit-g64（`mlx-affine-8bit-g64`）

| case | 输入（raw，无任务前缀） | token 预期/实际 | L2 范数 | 同源 CPU FP32 余弦 | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | 结果 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| text-en-short | `hello world` | 4/4 | 0.999999994 | 0.999995370 | 0.999948070 | 0.000405 | PASS |
| text-en-sentence | `The quick brown fox jumps over the lazy dog.` | 12/12 | 0.999999997 | 0.999980514 | 0.999542230 | 0.000780 | PASS |
| text-zh-basic | `北京今天的天气怎么样？` | 8/8 | 1.000000008 | 0.999996471 | 0.999927657 | 0.000323 | PASS |
| text-code | `def add(a, b):\n    return a + b\n` | 16/16 | 1.000000001 | 0.999990413 | 0.999777992 | 0.000568 | PASS |
| text-multilingual | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 22/22 | 1.000000000 | 0.999993772 | 0.999904531 | 0.000484 | PASS |
| text-raw-literal | `task: search result \| query: What is the capital of France?` | 16/16 | 1.000000000 | 0.999997124 | 0.999948326 | 0.000290 | PASS |
| text-punctuation-whitespace | `  Leading and trailing spaces, commas, semicolons; tabs	ok!  ` | 18/18 | 1.000000001 | 0.999992436 | 0.999898393 | 0.000504 | PASS |
| text-near-bucket | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 53/53 | 0.999999996 | 0.999994639 | 0.999882220 | 0.000484 | PASS |
| text-at-bucket-64 | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 64/64 | 1.000000001 | 0.999994185 | 0.999738348 | 0.000392 | PASS |

- MRL：128 维 9 项最小余弦 0.999988（PASS）；256 维 9 项最小余弦 0.999984（PASS）；512 维 9 项最小余弦 0.999982（PASS）；768 维 9 项最小余弦 0.999981（PASS）。
- 超长输入（官方 77-token `a`×600）：HTTP 400，诊断含 `77 tokens`/`exceeds`/`64-token`，不静默截断（PASS）。热输出相对冷最大绝对差 0.000000；热输出对同源参考全部通过。

### mixed-overrides（`mlx-affine-mixed`）

| case | 输入（raw，无任务前缀） | token 预期/实际 | L2 范数 | 同源 CPU FP32 余弦 | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | 结果 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| text-en-short | `hello world` | 4/4 | 0.999999999 | 0.999995232 | 0.988796762 | 0.000469 | PASS |
| text-en-sentence | `The quick brown fox jumps over the lazy dog.` | 12/12 | 1.000000006 | 0.999985547 | 0.957623989 | 0.000667 | PASS |
| text-zh-basic | `北京今天的天气怎么样？` | 8/8 | 1.000000003 | 0.999997089 | 0.991553696 | 0.000276 | PASS |
| text-code | `def add(a, b):\n    return a + b\n` | 16/16 | 1.000000003 | 0.999987683 | 0.966962750 | 0.000630 | PASS |
| text-multilingual | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 22/22 | 1.000000002 | 0.999994000 | 0.988024040 | 0.000468 | PASS |
| text-raw-literal | `task: search result \| query: What is the capital of France?` | 16/16 | 1.000000001 | 0.999997054 | 0.994237915 | 0.000277 | PASS |
| text-punctuation-whitespace | `  Leading and trailing spaces, commas, semicolons; tabs	ok!  ` | 18/18 | 0.999999994 | 0.999994500 | 0.987753509 | 0.000455 | PASS |
| text-near-bucket | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 53/53 | 0.999999999 | 0.999995984 | 0.987908932 | 0.000392 | PASS |
| text-at-bucket-64 | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 64/64 | 1.000000002 | 0.999996356 | 0.985685258 | 0.000412 | PASS |

- MRL：128 维 9 项最小余弦 0.999992（PASS）；256 维 9 项最小余弦 0.999987（PASS）；512 维 9 项最小余弦 0.999986（PASS）；768 维 9 项最小余弦 0.999986（PASS）。
- 超长输入（官方 77-token `a`×600）：HTTP 400，诊断含 `77 tokens`/`exceeds`/`64-token`，不静默截断（PASS）。热输出相对冷最大绝对差 0.000000；热输出对同源参考全部通过。

## ANE 执行证据（compute plan + IOKit + 真实负载）

| 源 | 服务 pid（冷） | 60 次真实 /v1/embeddings 全 200 | IOKit pid 归属 | 平均 / p50 / p95 / max ms | 快照 |
| --- | ---: | --- | --- | --- | --- |
| uniform-2bit-g64 | 27774 | PASS | PASS | 5.170 / 4.245 / 7.588 / 42.073 | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.uniform-2bit-g64.ane-ioreg-during.txt` |
| uniform-3bit-g64 | 34512 | PASS | PASS | 4.654 / 4.188 / 6.429 / 18.005 | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.uniform-3bit-g64.ane-ioreg-during.txt` |
| uniform-4bit-g64 | 36254 | PASS | PASS | 4.367 / 4.114 / 4.692 / 14.017 | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.uniform-4bit-g64.ane-ioreg-during.txt` |
| uniform-5bit-g64 | 37621 | PASS | PASS | 4.576 / 4.153 / 6.266 / 13.732 | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.uniform-5bit-g64.ane-ioreg-during.txt` |
| uniform-6bit-g64 | 40518 | PASS | PASS | 5.585 / 4.603 / 7.917 / 42.199 | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.uniform-6bit-g64.ane-ioreg-during.txt` |
| uniform-8bit-g64 | 43637 | PASS | PASS | 4.950 / 4.453 / 6.554 / 19.987 | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.uniform-8bit-g64.ane-ioreg-during.txt` |
| mixed-overrides | 53497 | PASS | PASS | 5.624 / 4.528 / 7.441 / 48.312 | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.mixed-overrides.ane-ioreg-during.txt` |

- 每源冷启动就绪后依次完成 9 原生 + 36 MRL 请求并连续 60 次 128/256/512/768 维轮转负载；采集线程每 ~30 ms 执行 `ioreg -l -w0 -r -c H1xANELoadBalancer`，原始快照中命中 `"IOUserClientCreator" = "pid <server_pid>, ghost-ane-embed"` 才计为归属本工单服务。硬件节点 `H11ANEIn` 原始输出保存于 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.ane-ioreg-H11ANEIn.txt`；不把共享主机其他进程计入。

## 拒绝与恢复（真实 CLI 派生副本，全部非零退出 + 明确诊断）

| 场景 | 输入 | 预期诊断（子串） | 实际 exit | 命中 | 结果 | 日志 |
| --- | --- | --- | ---: | --- | --- | --- |
| bits-1 | derived config.json with quantization bits=1 group_size=64 mode=affine | bits=1 ; supported bits: 2, 3, 4, 5, 6, 8 | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.reject-bits-1.log` |
| bits-7 | derived config.json with quantization bits=7 group_size=64 mode=affine | bits=7 ; supported bits: 2, 3, 4, 5, 6, 8 | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.reject-bits-7.log` |
| group-16 | derived config.json with quantization bits=4 group_size=16 mode=affine | group_size=16 ; supported group_size: 32, 64, 128 | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.reject-group-16.log` |
| group-256 | derived config.json with quantization bits=4 group_size=256 mode=affine | group_size=256 ; supported group_size: 32, 64, 128 | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.reject-group-256.log` |
| mode-mxfp4 | derived config.json with quantization bits=4 group_size=32 mode=mxfp4 | mode 'mxfp4' ; only 'affine' is supported | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.reject-mode-mxfp4.log` |
| mode-nvfp4 | derived config.json with quantization bits=4 group_size=16 mode=nvfp4 | mode 'nvfp4' ; only 'affine' is supported | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.reject-mode-nvfp4.log` |
| unknown-module-override | derived config.json with quantization bits=4 group_size=64 mode=affine override={"language_model.layers.0.self_attn.typo_proj": false} | typo_proj ; not an EmbeddingGemma 2 text-trunk quantizable module | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.reject-unknown-module-override.log` |
| override-bits-9 | derived config.json with quantization bits=4 group_size=64 mode=affine override={"language_model.layers.0.self_attn.q_proj": {"group_size": 32, "bits": 9, "mode": "affine"}} | layers.0.self_attn.q_proj ; bits=9 | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.reject-override-bits-9.log` |
| missing-scales | derived model.safetensors header without language_model.layers.0.self_attn.q_proj.scales | language_model.layers.0.self_attn.q_proj.scales ; missing tensor ; language_model.layers.0.self_attn.q_proj | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.reject-missing-scales.log` |
| missing-biases | derived model.safetensors header without language_model.layers.0.self_attn.q_proj.biases | language_model.layers.0.self_attn.q_proj.biases ; missing tensor ; language_model.layers.0.self_attn.q_proj | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.reject-missing-biases.log` |
| missing-weight | derived model.safetensors header without language_model.layers.0.self_attn.q_proj.weight | language_model.layers.0.self_attn.q_proj.weight ; missing tensor ; language_model.layers.0.self_attn.q_proj | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.reject-missing-weight.log` |
| wrong-scales-shape | derived language_model.layers.0.mlp.down_proj.scales shape [512,32] -> [512,16] | language_model.layers.0.mlp.down_proj.scales ; has shape ; expected [512, 32] | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.reject-wrong-scales-shape.log` |
| wrong-weight-dtype | derived language_model.layers.0.self_attn.q_proj.weight dtype U32 -> U16 | language_model.layers.0.self_attn.q_proj.weight ; U16 ; expected U32 packed uint32 | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.reject-wrong-weight-dtype.log` |
| missing-tokenizer | MLX directory without tokenizer.json | missing 'tokenizer.json' ; MLX affine source | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.reject-missing-tokenizer.log` |
| missing-model | MLX directory without model.safetensors | missing 'model.safetensors' ; MLX affine source | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.reject-missing-model.log` |
| missing-quantization-config | derived MLX model.safetensors with config.quantization/quantization_config removed (raw safetensors path explicitly rejects U32 packed weights) | unsupported dtype ; U32 ; expected BF16 or F32 | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.reject-missing-quantization-config.log` |

- 上述拒绝均在派生只读副本（`/tmp` 下 symlink 或稀疏头副本）上执行，不修改真实只读源；真实进程正常正例随后均可启动（见冷/热表）；拒绝后再次快照 7 个源目录，inode/mtime/size/SHA-256 全部不变。`--mmproj` 在 MLX 模式明确拒绝（代码路径 `option '--mmproj' is not supported for MLX affine text import`，见 `src/gemma_embedding.mm`）。

## 自动化验证与复现

| 命令（workdir=本 worktree） | 退出码 | 结果摘要 | 证据文件 |
| --- | ---: | --- | --- |
| `./build/gemma_mlx_converter_tests` | 0 | 45 checks, 0 failures | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t17-mlx-affine-import/docs/evidence/t17-mlx-affine-import.unit-tests.txt` |
| `ctest --test-dir build -R '^(gemma_mlx_converter|gemma_converter|gemma_gguf_converter|gemma_cache|gemma_tokenizer_json|embedding_http|model_metadata|ane_quant)$' --output-on-failure` | 0 | 8/8 passed（含 T14/T15/T28 既有单测回归） | `docs/evidence/t17-mlx-affine-import.ctest-quick.txt` |
| `TMPDIR=/tmp/ghostane-t17-bb ./build/gemma_mlx_blackbox_tests ./build/ghost-ane-embed /Volumes/外挂/cache/gemma-mlx-affine/manifest.json tools/t17_reference/references/google-embeddinggemma-2/mlx_affine_cases.json` | 0 | 470 checks, 0 failures | `docs/evidence/t17-mlx-affine-import.blackbox-tests.txt` |
| `python3 -B tools/t17_reference/collect_evidence.py --exe build/ghost-ane-embed --sources-manifest /Volumes/外挂/cache/gemma-mlx-affine/manifest.json --reference tools/t17_reference/references/google-embeddinggemma-2/mlx_affine_cases.json --cache-dir /Volumes/外挂/cache/t17-evidence-cache --home-dir /tmp/ghostane-t17-home --tmp-dir /tmp/ghostane-t17-tmp --out-dir docs/evidence --prefix t17-mlx-affine-import` | 0 | 7 源冷/热、样本与拒绝采集完成；summary 见 JSON | `docs/evidence/t17-mlx-affine-import.json` |

- 复现：`tools/t17_reference/README.md` 列出构建 7 个只读 MLX 源目录、生成参考向量/单元夹具、采集真实证据的完整外部命令；大权重与 MLX/PyTorch 环境只在 `/Volumes/外挂/cache/` 外部存放，不入库。
- 证据文件：`t17-mlx-affine-import.json`（结构化逐项输入/预期/实际、每源 props/models、逐 case 向量、逐模块模块表、负载分时/IOKit、拒绝诊断、manifest/report 副本引用）；7×`.cold.log`/`.warm.log`/`.manifest.json`/`.conversion-report.json`/`.ane-ioreg-during.txt`，16×`.reject-*.log`；`.otool-L.txt`、`.ane-ioreg-H11ANEIn.txt`、`.source-sha256-{before,after}.txt`、`.source-stat-{before,after}.txt`、`.unit-tests.txt`、`.blackbox-tests.txt`、`.ctest-quick.txt`。

## 范围与未决说明

- 本工单只交付 MLX **affine** 分组量化文本主干导入（bits 2/3/4/5/6/8，group_size 32/64/128，逐模块覆盖与 false/true 规则），复用现有 `GemmaWeightSource`、T14/T15 共享 Core ML `embed_64` 构图与内容寻址缓存；`source_dtype` 记录实际 MLX 方案、`requested_quant` 保持 T28 隔离。不实现 MXFP4/MXFP8/NVFP4（T18），不支持 1-bit 或非 affine 模式，不实现长桶/批量/MRL 以外的未来能力、动态 MoE、生成、远程媒体下载或宿主集成；遇到相关配置或损坏结构明确拒绝。
- 测试源为从官方 EmbeddingGemma 2 文本主干真实 MLX `mx.quantize` 得到的只读转换目录（含官方全部文本主干 413 张量，7 个目录共约 1.5 GiB 外部缓存，不入库）；不声称完整多模态 MLX 目录（含视觉/听觉塔）在 T17 服务，MLX 模式声明 `modalities=["text"]` 并拒绝 `--mmproj`。生产验证用真实缓存/服务进程；冷/热绝对耗时均受采集期间共享主机其他工单 Core ML/ANE 争用影响（采集期间主机 load average 约 9–18，其他工单同时编译/加载/采集；因此个别源热启动 wall time 甚至高于冷启动，例如 8-bit 热就绪约 239 s，但分项 compile_calls=0、compile_ms=0、conversion_ms=0 与 manifest 不变证明无重转换/编译，热 Core ML load_ms 与总耗时仍保留原值），不外推无争用性能承诺。
- 低位宽（2/3/4/5-bit）对官方高精度参考的余弦显著低于 0.999 是 MLX 源量化本身的偏差（例如 2-bit 约 0.587、4-bit 约 0.947）；按共同口径已量化源门槛只看同源 CPU FP32 反量化参考（全部源 ≥ 0.9993）。若后续要求对官方精度门槛，应由质量策略选择更高位宽或量化感知训练，不属于 T17 导入器。
- 所有文件写入仅在当前 worktree；未执行 git add/commit/push/切分支，由 lead 统一核验、生成审查图并合入。

