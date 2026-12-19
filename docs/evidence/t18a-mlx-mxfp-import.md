# T18a EmbeddingGemma 2 MLX MXFP 导入证据（MXFP4/MXFP8，真实 Core ML / ANE 服务，零 Python 原生反量化）

- 工单：GhostAneEmbed #23 [T18a] MLX MXFP 导入（父项 Home Repo #13；用户故事 10、13）
- 分支：`issue/23-t18a-mlx-mxfp-import`（基准 `755b1ba`，未在实现中提交，由 lead 统一核验）
- 采集时间：2026-12-18T23:54:22Z（`docs/evidence/t18a-mlx-mxfp-import.json`；外部采集器 `tools/t18a_reference/collect_evidence.py`）
- 主机：arm64 / macOS-27.2.1-arm64-arm-64bit / 68719476736 字节内存 / macOS 27.2.1；ANE 硬件节点见 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.ane-ioreg-H11ANEIn.txt`（h17，16 ANE cores，FirmwareLoaded=Yes）
- 引擎 binary SHA-256：`f3df947e663ce8226931b282806eb60182aef102b3419fe50310589636422422`；`otool -L` 仅列出 /System/Library/Frameworks/Accelerate.framework/Versions/A/Accelerate、/System/Library/Frameworks/AudioToolbox.framework/Versions/A/AudioToolbox、/System/Library/Frameworks/AVFoundation.framework/Versions/A/AVFoundation、/System/Library/Frameworks/CoreMedia.framework/Versions/A/CoreMedia、/System/Library/Frameworks/CoreVideo.framework/Versions/A/CoreVideo、/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation、/System/Library/Frameworks/CoreGraphics.framework/Versions/A/CoreGraphics、/System/Library/Frameworks/CoreML.framework/Versions/A/CoreML、/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation、/System/Library/Frameworks/ImageIO.framework/Versions/A/ImageIO、/System/Library/Frameworks/IOSurface.framework/Versions/A/IOSurface、/usr/lib/libicucore.A.dylib、/usr/lib/libz.1.dylib、/usr/lib/libc++.1.dylib、/usr/lib/libSystem.B.dylib、/usr/lib/libobjc.A.dylib，`contains_python=false`（`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.otool-L.txt`）。运行时零 Python/MLX 依赖；Python 仅用于外部参考/证据采集，不在构建或运行路径。

## 输入版本、配置与只读性

- 官方源：`google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e`，只读 `/Volumes/外挂/cache/gemma-official/google-embeddinggemma-2`（config.json `b8f1e993…`、model.safetensors `197a3296…` 1,488,915,288 B、tokenizer.json `4d777ef5…`）；3 个只读 MLX MXFP 转换目录由外部 MLX 0.33.0 环境 `mx.quantize` 落盘至 `/Volumes/外挂/cache/gemma-mlx-mxfp/`（不入库），生成清单 `/Volumes/外挂/cache/gemma-mlx-mxfp/manifest.json`，SHA-256 `47561c1ef4161856…`。
- 每个目录只含 `config.json`、`model.safetensors`、`tokenizer.json`（文件 0444 / 目录 0555），源快照前后逐项一致见下表与 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.source-stat-before.txt` / `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.source-stat-after.txt`；拒绝场景仅在 `/tmp` 派生副本上进行，真实源全程只读。

| 源 | source_dtype | 默认量化 | 覆盖（逐模块） | model.safetensors 字节 | model.safetensors SHA-256 |
| --- | --- | --- | --- | ---: | --- |
| uniform-mxfp4-g32 | `mlx-mxfp4-g32` | mode=mxfp4 bits=4 group_size=32 | 无 | 144,159,845 | `5f45d3b7ef551d7f72afdd3975c7d4c5a982d385e0b5e8ecd9da964d8f236f16` |
| uniform-mxfp8-g32 | `mlx-mxfp8-g32` | mode=mxfp8 bits=8 group_size=32 | 无 | 279,623,448 | `8ccd5ea7a6eb5975135ea3f933a157b45f45d16b97ce2e6c629eb9009de5122b` |
| mixed-overrides | `mlx-mxfp-mixed` | mode=mxfp4 bits=4 group_size=32 | embed_tokens=false(保留高精度)；embedding_projection=mxfp8 bits=8 g32；ple.per_layer_model_projection=affine bits=6 g64；layers.0.self_attn.q_proj=mxfp4 bits=4 g32；layers.0.self_attn.k_proj=mxfp8 bits=8 g32；layers.0.self_attn.v_proj=false(保留高精度)；layers.0.self_attn.o_proj=affine bits=4 g32；layers.0.mlp.down_proj=affine bits=8 g128；layers.1.mlp.gate_proj=mxfp8 bits=8 g32；layers.2.mlp.up_proj=true(默认)；layers.5.self_attn.q_proj=affine bits=4 g64；layers.5.self_attn.k_proj=mxfp4 bits=4 g32；layers.7.self_attn.q_proj=mxfp8 bits=8 g32；layers.23.self_attn.o_proj=false(保留高精度)；layers.23.mlp.down_proj=affine bits=4 g128 | 346,707,841 | `bbd44952f3aa45a469909a1472644cf9ba26d65786d549751545dff55c3ce689` |

- `config.json` 保留官方架构并带 `quantization` 与等值 `quantization_config`；`model.safetensors` 头 `__metadata__={"format":"mlx"}`，仅包含 `language_model.*` 文本主干张量。MXFP 模块：`U32` 打包 `weight`（mxfp4：每个 U32 小端 8 个 4-bit OCP E2M1 码；mxfp8：每个 U32 小端 4 个 8-bit OCP E4M3 码）、`U8` `scales`（形状 `[rows, cols/32]`，UE8M0 有偏指数，每 32 个连续输入列共享一个 scale），无 `biases`。逐模块 affine 覆盖仍为 U32 weight + F32/F16/BF16 scales/biases（`q*scale+bias`）；`false` 覆盖保留 BF16 高精度权重。
- 真实源校验：`tools/t18a_reference/generate_reference.py` 独立用 numpy 读取 safetensors 头并逐模块核对 U32 weight 形状 `[rows, cols*bits/32]`、U8 scales 形状 `[rows, cols/32]` 且无 biases（mxfp4/mxfp8）、affine 覆盖的 scales/biases 形状/dtype、packed 列数与分组一致；`tests/gemma_mlx_mxfp_blackbox_tests.cpp` 另行核对 3 个源 header 与生成清单逐模块一致、每模块共享尺度/分组数推导一致，以及 `conversion_report.json` 的逐模块 `mode`/`bits`/`group_size`/形状/dtype/schemes。

## 独立参考与验收口径

- 同源 CPU FP32 反量化参考（门槛）：`same-source-cpu-fp32-dequantized-pytorch`；设备 `cpu`；参考生成器 `tools/t18a_reference/generate_reference.py` 用独立 numpy CPU FP32 反量化同一 MLX 源（MXFP：OCP E2M1/E4M3 × 2^(UE8M0-127)，每 32 列共享 U8 scale；affine 覆盖：q*scale+bias，BF16/F32 扩展为 FP32），替换官方 PyTorch FP32 模型文本权重后运行官方前向（9 条 raw 文本，bos=2/eos=1，真实 token 均值池化，L2 归一化）。参考文件 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/tools/t18a_reference/references/google-embeddinggemma-2/mlx_mxfp_cases.json` SHA-256 `61f89ed7e9e1b8c8fe48b79cec137f677e4aececdfc75edacff610919fcb1f67`。
- 验收门限：每条同源参考余弦 ≥ `0.995`；同时核对有限值、L2 范数（|norm-1| ≤ 0.005）、精确 token 数、768 原生与 MRL 128/256/512/768（逐维取同源参考前 d 维重归一化）。对官方高精度参考的余弦按共同口径**对照记录、不作门槛**（已量化源的门槛是同源 CPU FP32 反量化参考）。官方参考环境自身对已存 T03 参考的最小余弦 `0.9999999999999998`。
- 单元参考夹具：`tests/fixtures/gemma_mlx_mxfp_reference.json`（10 例：mxfp4/mxfp8 各 3 个 `mx.quantize` 后 `mx.dequantize` 的 F32/BF16 源与零/常规组案例，另含 raw E2M1 全 16 码、E4M3 全 254 个有限码、以及 mxfp4/mxfp8 在 E8M0 字节 0/1/2/126/127/253/254 下的 scale 表），由 MLX CPU stream 生成原始字节与期望 FP32 值；C++ 解码器逐例对比容差 1e-6。E8M0 0xFF（NaN）与 E4M3 0x7F/0xFF（NaN）不进入正例夹具，由单元拒绝用例与真实 CLI 派生副本验证。

## 真实进程冷转换 / 热缓存与输出结果（逐源）

| 源 | 冷就绪 ms | 503 loading 采样 | 冷 cache | 转换 calls/ms | compile ms / load ms | 热就绪 ms | 热 cache / 转换 calls | 冷同源余弦 min | 热同源余弦 min | 官方余弦 min（实际，仅对照） | 冷/热 9 原生 | 冷 MRL 36 | 冷热差 max | manifest 不变 | 源只读不变 |
| --- | ---: | ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- | ---: | --- | --- |
| uniform-mxfp4-g32 | 79908.9 | 2990 | miss/compile / caf39e5d1484… | generated/1/2428.268 | 598.256 / 31571.850 | 1389.8 | hit/0 | 0.999991 | 0.999991 | 0.944525 | PASS | PASS | 0.000000 | True | True |
| uniform-mxfp8-g32 | 120088.0 | 4490 | miss/compile / bbff55e64891… | generated/1/2030.765 | 539.325 / 49044.588 | 1484.7 | hit/0 | 0.999985 | 0.999985 | 0.994745 | PASS | PASS | 0.000000 | True | True |
| mixed-overrides | 92378.0 | 3462 | miss/compile / f9ec1f02b6e5… | generated/1/1848.130 | 461.767 / 61256.165 | 113500.0 | hit/0 | 0.999984 | 0.999984 | 0.966501 | PASS | PASS | 0.000000 | True | True |

- 冷启动每个源均记录 `coreml cache decision=miss action=compile compile_calls=1`、`gemma mlx conversion decision=generated calls=1 conversion_ms>0`、`weight_tensors=412 weight_elements=136784920 overflow=0 nonfinite=0`、`quantized_modules`、`source_dtype` 与源 SHA-256；热启动均 `decision=hit action=load compile_calls=0 compile_ms=0`、`gemma mlx conversion decision=cache-hit calls=0 conversion_ms=0`，manifest 字节不变。完整日志与逐项字段见 `.json` 和 `docs/evidence/t18a-mlx-mxfp-import.<源>.cold.log` / `.warm.log`。
- 所有源 compute plan 相同：`compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000`（Neural Engine 权重 1.000000；未分配为常量/非计算 op）。缓存产物：`EmbeddingGemma2Text.mlpackage`（585,647 B model.mlmodel，4,784 ops，401 weight blobs，273,791,616 B weight.bin）、`embeddings.bf16`（268,435,456 B）、`tokenizer.json`、`conversion_report.json`、编译 `.mlmodelc`；6 项生成资产 + 编译产物。
- `source_dtype` 与实际方案：`uniform-mxfp4-g32`→`mlx-mxfp4-g32`；`uniform-mxfp8-g32`→`mlx-mxfp8-g32`；`mixed-overrides`（默认 mxfp4，含 mxfp8/affine/false 覆盖）→`mlx-mxfp-mixed`。`conversion_report.json` 的 `source_details.format=mlx-mxfp`，逐模块记录 `mode`、`scale_encoding=ue8m0`、`has_biases=false`（MXFP）或 affine `biases_dtype/biases_shape`，并记录 `affine_quantized_modules`/`mxfp_quantized_modules` 与 `model_tensors=413+2*affine+mxfp`。
- `requested_quant` 隔离：同源 `--ane-quant fp16` 真实启动选中新的独立 cache entry，manifest 记录 `requested_quant=fp16`、`source_dtype` 不变、`profile=fp16`；原 `original` 条目及 manifest 字节保持不变。缓存 key 同时隔离 `mlx-mxfp4-g32`、`mlx-mxfp8-g32`、`mlx-mxfp-mixed`、affine source_dtype 与 `requested_quant`（`gemma_mlx_converter_tests` 单测逐项断言）。

## 逐项参考对照（9 原生 × 每源，冷/热一致）

### uniform-mxfp4-g32（`mlx-mxfp4-g32`）

| case | 输入（raw，无任务前缀） | token 预期/实际 | L2 范数 | 同源 CPU FP32 余弦 | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | 结果 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| text-en-short | `hello world` | 4/4 | 0.999999997 | 0.999995948 | 0.984965913 | 0.000377 | PASS |
| text-en-sentence | `The quick brown fox jumps over the lazy dog.` | 12/12 | 1.000000003 | 0.999993824 | 0.944525078 | 0.000516 | PASS |
| text-zh-basic | `北京今天的天气怎么样？` | 8/8 | 1.000000003 | 0.999996767 | 0.984929682 | 0.000307 | PASS |
| text-code | `def add(a, b):\n    return a + b\n` | 16/16 | 1.000000005 | 0.999990961 | 0.958066581 | 0.000611 | PASS |
| text-multilingual | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 22/22 | 1.000000002 | 0.999995707 | 0.979696287 | 0.000342 | PASS |
| text-raw-literal | `task: search result \| query: What is the capital of France?` | 16/16 | 1.000000005 | 0.999997790 | 0.984246178 | 0.000288 | PASS |
| text-punctuation-whitespace | `  Leading and trailing spaces, commas, semicolons; tabs	ok!  ` | 18/18 | 0.999999997 | 0.999994209 | 0.969815769 | 0.000481 | PASS |
| text-near-bucket | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 53/53 | 1.000000002 | 0.999996267 | 0.977909196 | 0.000381 | PASS |
| text-at-bucket-64 | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 64/64 | 0.999999997 | 0.999995901 | 0.971964010 | 0.000484 | PASS |

- MRL：128 维 9 项最小余弦 0.999995（PASS）；256 维 9 项最小余弦 0.999993（PASS）；512 维 9 项最小余弦 0.999991（PASS）；768 维 9 项最小余弦 0.999991（PASS）。
- 超长输入（官方 77-token `a`×600）：HTTP 400，诊断含 `77 tokens`/`exceeds`/`64-token`，不静默截断（PASS）。热输出相对冷最大绝对差 0.000000；热输出对同源参考全部通过。

### uniform-mxfp8-g32（`mlx-mxfp8-g32`）

| case | 输入（raw，无任务前缀） | token 预期/实际 | L2 范数 | 同源 CPU FP32 余弦 | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | 结果 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| text-en-short | `hello world` | 4/4 | 0.999999998 | 0.999995824 | 0.999378481 | 0.000395 | PASS |
| text-en-sentence | `The quick brown fox jumps over the lazy dog.` | 12/12 | 0.999999993 | 0.999984851 | 0.995314605 | 0.000702 | PASS |
| text-zh-basic | `北京今天的天气怎么样？` | 8/8 | 0.999999999 | 0.999996759 | 0.999384633 | 0.000276 | PASS |
| text-code | `def add(a, b):\n    return a + b\n` | 16/16 | 1.000000001 | 0.999990384 | 0.994745301 | 0.000555 | PASS |
| text-multilingual | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 22/22 | 1.000000000 | 0.999994278 | 0.999166552 | 0.000609 | PASS |
| text-raw-literal | `task: search result \| query: What is the capital of France?` | 16/16 | 0.999999995 | 0.999997675 | 0.999250936 | 0.000286 | PASS |
| text-punctuation-whitespace | `  Leading and trailing spaces, commas, semicolons; tabs	ok!  ` | 18/18 | 1.000000006 | 0.999993190 | 0.999131073 | 0.000475 | PASS |
| text-near-bucket | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 53/53 | 0.999999997 | 0.999996153 | 0.999134858 | 0.000374 | PASS |
| text-at-bucket-64 | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 64/64 | 0.999999998 | 0.999993268 | 0.998618948 | 0.000445 | PASS |

- MRL：128 维 9 项最小余弦 0.999992（PASS）；256 维 9 项最小余弦 0.999988（PASS）；512 维 9 项最小余弦 0.999986（PASS）；768 维 9 项最小余弦 0.999985（PASS）。
- 超长输入（官方 77-token `a`×600）：HTTP 400，诊断含 `77 tokens`/`exceeds`/`64-token`，不静默截断（PASS）。热输出相对冷最大绝对差 0.000000；热输出对同源参考全部通过。

### mixed-overrides（`mlx-mxfp-mixed`）

| case | 输入（raw，无任务前缀） | token 预期/实际 | L2 范数 | 同源 CPU FP32 余弦 | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | 结果 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| text-en-short | `hello world` | 4/4 | 0.999999998 | 0.999995592 | 0.990478864 | 0.000336 | PASS |
| text-en-sentence | `The quick brown fox jumps over the lazy dog.` | 12/12 | 0.999999998 | 0.999984466 | 0.966500885 | 0.000686 | PASS |
| text-zh-basic | `北京今天的天气怎么样？` | 8/8 | 0.999999998 | 0.999996820 | 0.991354027 | 0.000328 | PASS |
| text-code | `def add(a, b):\n    return a + b\n` | 16/16 | 1.000000004 | 0.999991814 | 0.969267468 | 0.000464 | PASS |
| text-multilingual | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 22/22 | 0.999999999 | 0.999994399 | 0.986595283 | 0.000410 | PASS |
| text-raw-literal | `task: search result \| query: What is the capital of France?` | 16/16 | 0.999999995 | 0.999997728 | 0.990664782 | 0.000246 | PASS |
| text-punctuation-whitespace | `  Leading and trailing spaces, commas, semicolons; tabs	ok!  ` | 18/18 | 1.000000004 | 0.999994602 | 0.982621337 | 0.000400 | PASS |
| text-near-bucket | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 53/53 | 1.000000002 | 0.999997036 | 0.986346415 | 0.000277 | PASS |
| text-at-bucket-64 | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 64/64 | 1.000000006 | 0.999996940 | 0.985264186 | 0.000348 | PASS |

- MRL：128 维 9 项最小余弦 0.999990（PASS）；256 维 9 项最小余弦 0.999985（PASS）；512 维 9 项最小余弦 0.999985（PASS）；768 维 9 项最小余弦 0.999984（PASS）。
- 超长输入（官方 77-token `a`×600）：HTTP 400，诊断含 `77 tokens`/`exceeds`/`64-token`，不静默截断（PASS）。热输出相对冷最大绝对差 0.000000；热输出对同源参考全部通过。

## ANE 执行证据（compute plan + IOKit + 真实负载）

| 源 | 服务 pid（冷） | 60 次真实 /v1/embeddings 全 200 | IOKit pid 归属 | 平均 / p50 / p95 / max ms | 快照 |
| --- | ---: | --- | --- | --- | --- |
| uniform-mxfp4-g32 | 85181 | PASS | PASS | 4.335 / 4.132 / 4.572 / 13.737 | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.uniform-mxfp4-g32.ane-ioreg-during.txt` |
| uniform-mxfp8-g32 | 85887 | PASS | PASS | 4.425 / 4.201 / 4.841 / 13.948 | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.uniform-mxfp8-g32.ane-ioreg-during.txt` |
| mixed-overrides | 88775 | PASS | PASS | 4.302 / 4.138 / 4.642 / 12.156 | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.mixed-overrides.ane-ioreg-during.txt` |

- 每源冷启动就绪后依次完成 9 原生 + 36 MRL 请求并连续 60 次 128/256/512/768 维轮转负载；采集线程每 ~30 ms 执行 `ioreg -l -w0 -r -c H1xANELoadBalancer`，原始快照中命中 pid 归属本工单服务才计为归属。硬件节点 `H11ANEIn` 原始输出保存于 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.ane-ioreg-H11ANEIn.txt`；不把共享主机其他进程计入。

## 拒绝与恢复（真实 CLI 派生副本，全部非零退出 + 明确诊断）

| 场景 | 输入 | 预期诊断（子串） | 实际 exit | 命中 | 结果 | 日志 |
| --- | --- | --- | ---: | --- | --- | --- |
| mxfp4-bits-8 | derived config.json with quantization bits=8 group_size=32 mode=mxfp4 | mxfp4 ; bits=8 ; mxfp4 requires bits=4 ; got bits=8 | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.reject-mxfp4-bits-8.log` |
| mxfp4-group-64 | derived config.json with quantization bits=4 group_size=64 mode=mxfp4 | mxfp4 ; group_size=64 ; mxfp4 requires group_size=32 ; got group_size=64 | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.reject-mxfp4-group-64.log` |
| mxfp4-group-16 | derived config.json with quantization bits=4 group_size=16 mode=mxfp4 | mxfp4 ; group_size=16 ; mxfp4 requires group_size=32 | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.reject-mxfp4-group-16.log` |
| mxfp8-bits-4 | derived config.json with quantization bits=4 group_size=32 mode=mxfp8 | mxfp8 ; bits=4 ; mxfp8 requires bits=8 ; got bits=4 | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.reject-mxfp8-bits-4.log` |
| mxfp8-group-64 | derived config.json with quantization bits=8 group_size=64 mode=mxfp8 | mxfp8 ; group_size=64 ; mxfp8 requires group_size=32 ; got group_size=64 | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.reject-mxfp8-group-64.log` |
| mode-nvfp4 | derived config.json with quantization bits=4 group_size=16 mode=nvfp4 | mode 'nvfp4' ; supported modes: affine, mxfp4, mxfp8 ; reserved for T18b | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.reject-mode-nvfp4.log` |
| mode-mxfp3 | derived config.json with quantization bits=4 group_size=32 mode=mxfp3 | mode 'mxfp3' ; supported modes: affine, mxfp4, mxfp8 | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.reject-mode-mxfp3.log` |
| unknown-module-override | derived config.json with quantization bits=4 group_size=32 mode=mxfp4 override={"language_model.layers.0.self_attn.typo_proj": false} | typo_proj ; not an EmbeddingGemma 2 text-trunk quantizable module | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.reject-unknown-module-override.log` |
| override-mxfp8-bits-4 | derived config.json with quantization bits=4 group_size=32 mode=mxfp4 override={"language_model.layers.0.self_attn.q_proj": {"group_size": 32, "bits": 4, "mode": "mxfp8"}} | layers.0.self_attn.q_proj ; mxfp8 ; bits=4 ; mxfp8 requires bits=8 ; got bits=4 | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.reject-override-mxfp8-bits-4.log` |
| override-mxfp4-group-64 | derived config.json with quantization bits=4 group_size=32 mode=mxfp4 override={"language_model.layers.0.self_attn.q_proj": {"group_size": 64, "bits": 4, "mode": "mxfp4"}} | layers.0.self_attn.q_proj ; mxfp4 ; group_size=64 ; mxfp4 requires group_size=32 ; got group_size=64 | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.reject-override-mxfp4-group-64.log` |
| override-nvfp4 | derived config.json with quantization bits=4 group_size=32 mode=mxfp4 override={"language_model.layers.0.self_attn.q_proj": {"group_size": 16, "bits": 4, "mode": "nvfp4"}} | layers.0.self_attn.q_proj ; mode 'nvfp4' ; reserved for T18b | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.reject-override-nvfp4.log` |
| missing-tokenizer | MLX MXFP directory without tokenizer.json | missing 'tokenizer.json' ; MLX MXFP source | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.reject-missing-tokenizer.log` |
| missing-model | MLX MXFP directory without model.safetensors | missing 'model.safetensors' ; MLX MXFP source | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.reject-missing-model.log` |
| missing-quantization-config | derived MLX MXFP model.safetensors with config.quantization/quantization_config removed (raw safetensors path explicitly rejects U32 packed weights) | unsupported dtype ; U32 ; expected BF16 or F32 | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.reject-missing-quantization-config.log` |
| missing-scales | derived model.safetensors header without language_model.layers.0.mlp.down_proj.scales | language_model.layers.0.mlp.down_proj.scales ; missing tensor ; language_model.layers.0.mlp.down_proj ; group_size=32 ; UE8M0 | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.reject-missing-scales.log` |
| missing-weight | derived model.safetensors header without language_model.layers.0.mlp.down_proj.weight | language_model.layers.0.mlp.down_proj.weight ; missing tensor ; language_model.layers.0.mlp.down_proj | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.reject-missing-weight.log` |
| wrong-scales-shape-grouping | derived language_model.layers.0.mlp.down_proj.scales shape [512,64] -> [512,32] (group_size 64 grouping for an mxfp4 group_size=32 module) | language_model.layers.0.mlp.down_proj.scales ; has shape ; [512, 32] ; expected [512, 64] ; group_size=32 | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.reject-wrong-scales-shape-grouping.log` |
| wrong-scales-dtype | derived language_model.layers.0.mlp.down_proj.scales dtype U8 -> F32 (UE8M0 shared exponent scale required) | language_model.layers.0.mlp.down_proj.scales ; dtype 'F32' ; expected U8 UE8M0 ; language_model.layers.0.mlp.down_proj | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.reject-wrong-scales-dtype.log` |
| wrong-weight-dtype | derived language_model.layers.0.mlp.down_proj.weight dtype U32 -> U16 | language_model.layers.0.mlp.down_proj.weight ; U16 ; expected U32 packed uint32 ; language_model.layers.0.mlp.down_proj | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.reject-wrong-weight-dtype.log` |
| unexpected-biases | derived language_model.layers.0.mlp.down_proj.biases U8 [512,64] added to an mxfp4 module (MXFP modes carry no biases) | language_model.layers.0.mlp.down_proj.biases ; unexpected tensor ; MXFP modes carry no biases ; language_model.layers.0.mlp.down_proj | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.reject-unexpected-biases.log` |
| invalid-scale-e8m0-ff | derived sparse mxfp4 source: first language_model.embed_tokens.scales byte set to 0xFF (UE8M0 NaN) | language_model.embed_tokens.scales ; E8M0 NaN scale code 0xFF ; row 0 group 0 ; language_model.embed_tokens | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.reject-invalid-scale-e8m0-ff.log` |
| overflow-scale-fe | derived sparse mxfp4 source: language_model.embed_tokens.scales[0]=0xFE (2^127) and first weight word 0x77777777 (E2M1 code 7 = 6.0), product overflows float32 | language_model.embed_tokens.weight ; non-finite float32 ; row 0 col 0 ; E8M0 scale 0xFE ; language_model.embed_tokens | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.reject-overflow-scale-fe.log` |
| invalid-e4m3-nan-7f | derived sparse mxfp8 source: first language_model.embed_tokens.weight E4M3 code byte set to 0x7F (E4M3FN NaN) | language_model.embed_tokens.weight ; invalid E4M3 NaN code 0x7F ; row 0 col 0 ; language_model.embed_tokens | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.reject-invalid-e4m3-nan-7f.log` |

- 上述拒绝均在 `/tmp` 派生副本（symlink、materialized config/tokenizer 副本或稀疏 model.safetensors 副本及少量 payload 字节补丁）上执行，不修改真实只读源；真实进程正常正例随后均可启动（见冷/热表）；拒绝后再次快照 3 个源目录，inode/mtime/size/SHA-256 全部不变。`--mmproj` 在 MLX 模式明确拒绝（代码路径 `option '--mmproj' is not supported for MLX MXFP text import`）。`nvfp4` 明确以“reserved for T18b”拒绝，不静默当作 MXFP。

## 自动化验证与复现

| 命令（workdir=本 worktree） | 退出码 | 结果摘要 | 证据文件 |
| --- | ---: | --- | --- |
| `./build/gemma_mlx_converter_tests` | 0 | 81 checks, 0 failures | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18a-mlx-mxfp-import/docs/evidence/t18a-mlx-mxfp-import.unit-tests.txt` |
| `TMPDIR=/tmp/ghostane-t18a-tmp ./build/gemma_mlx_mxfp_blackbox_tests ./build/ghost-ane-embed /Volumes/外挂/cache/gemma-mlx-mxfp/manifest.json tools/t18a_reference/references/google-embeddinggemma-2/mlx_mxfp_cases.json` | 0 | 262 checks, 0 failures | `docs/evidence/t18a-mlx-mxfp-import.blackbox-tests.txt` |
| `python3 -B tools/t18a_reference/collect_evidence.py --exe build/ghost-ane-embed --sources-manifest /Volumes/外挂/cache/gemma-mlx-mxfp/manifest.json --reference tools/t18a_reference/references/google-embeddinggemma-2/mlx_mxfp_cases.json --cache-dir /Volumes/外挂/cache/t18a-evidence-cache --home-dir /tmp/ghostane-t18a-home --tmp-dir /tmp/ghostane-t18a-tmp --out-dir docs/evidence --prefix t18a-mlx-mxfp-import` | 0 | 3 源冷/热、逐项参考、ANE/IOKit 与拒绝采集完成；summary 见 JSON | `docs/evidence/t18a-mlx-mxfp-import.json` |
| `ctest --test-dir build -R '^(gemma_mlx_converter\|gemma_converter\|gemma_gguf_converter\|gemma_cache\|gemma_tokenizer_json\|embedding_http\|model_metadata\|ane_quant)$' --output-on-failure` | 0 | 100% tests passed out of 8；Total Test time (real) =   2.82 sec | `docs/evidence/t18a-mlx-mxfp-import.ctest-quick.txt` |
| `./build/gemma_mlx_blackbox_tests ./build/ghost-ane-embed /Volumes/外挂/cache/gemma-mlx-affine/manifest.json tools/t17_reference/references/google-embeddinggemma-2/mlx_affine_cases.json --rejections-only` | 0 | 29 checks, 0 failures | `docs/evidence/t18a-mlx-mxfp-import.t17-regression.txt` |

- 复现：`tools/t18a_reference/README.md` 列出构建 3 个只读 MLX MXFP 源目录、生成参考向量/单元夹具、采集真实证据的完整外部命令；大权重与 MLX/PyTorch 环境只在 `/Volumes/外挂/cache/` 外部存放，不入库。
- 证据文件：`t18a-mlx-mxfp-import.json`（结构化逐项输入/预期/实际、每源 props/models、逐 case 向量、逐模块模块表、负载分时/IOKit、拒绝诊断、manifest/report 副本引用）；3×`.cold.log`/`.warm.log`/`.manifest.json`/`.conversion-report.json`/`.ane-ioreg-during.txt`，`.reject-*.log`；`.otool-L.txt`、`.ane-ioreg-H11ANEIn.txt`、`.source-sha256-{before,after}.txt`、`.source-stat-{before,after}.txt`、`.unit-tests.txt`、`.blackbox-tests.txt`、`.ctest-quick.txt`。

## 范围与未决说明

- 本工单交付 MLX **MXFP4 / MXFP8** 文本主干导入：`mode=mxfp4`（bits=4，OCP E2M1）与 `mode=mxfp8`（bits=8，OCP E4M3FN），`group_size=32`，UE8M0 `U8` 共享尺度（每 32 列一个），无 biases；逐模块覆盖支持 `false`（保留高精度 BF16 权重）、`true`（默认）与对象（mxfp4/mxfp8/affine，混合时 source_dtype=`mlx-mxfp-mixed`）。复用共享 `GemmaWeightSource`、T14/T15 `embed_64` 构图与 T17 内容寻址缓存。`nvfp4` 留给 T18b，显式拒绝；不支持 1-bit/非 MXFP 任意码、生成、动态 MoE、远程媒体下载或宿主集成。
- 测试源为从官方 EmbeddingGemma 2 文本主干真实 MLX `mx.quantize` 得到的只读转换目录（含文本主干 413 张量；3 个目录约 637 MiB 外部缓存，不入库）；MLX 模式仅服务文本主干，声明 `modalities=["text"]` 并拒绝 `--mmproj`。生产验证用真实缓存/服务进程；冷/热绝对耗时受采集期间共享主机 Core ML/ANE 争用影响，同时保留转换/编译/加载分项、compile_calls=0、conversion_ms=0 证据，不作无争用性能承诺。
- 对官方高精度对照的余弦（e.g. mxfp4 0.944525、mxfp8 0.994745、mixed 0.966501）是 MLX MXFP 源量化固有偏差，仅记录、不作门槛；共同口径的已量化源门槛只看同源 CPU FP32 反量化参考（全部源实测最小 ≥ 0.99998）。
- 所有文件写入仅在当前 worktree；未执行 git add/commit/push/切分支，由 lead 统一核验、生成审查图并合入。

