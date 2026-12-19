# T18b EmbeddingGemma 2 MLX NVFP4 导入证据（FP4 E2M1 / group_size=16 / FP8 E4M3FN 分组尺度 / 可选 F32 全局尺度，真实 Core ML / ANE 服务，零 Python 原生反量化）

- 工单：GhostAneEmbed #24 [T18b] MLX NVFP4 导入（父项 Home Repo #13；用户故事 10、13）
- 分支：`issue/24-t18b-mlx-nvfp4-import`（基准 `57a7d79`，未在实现中提交，由 lead 统一核验）
- 采集时间：2026-12-19T01:41:47Z（`docs/evidence/t18b-mlx-nvfp4-import.json`；外部采集器 `tools/t18b_reference/collect_evidence.py`）
- 主机：arm64 / macOS-27.2.1-arm64-arm-64bit / 68719476736 字节内存 / macOS 27.2.1；ANE 硬件节点见 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.ane-ioreg-H11ANEIn.txt`。
- 引擎 binary SHA-256：`0c387204978a5b7c24437c4cc34812a7f866b73658d7b14e8e754802c2e71dfa`；`otool -L` 仅列出 /System/Library/Frameworks/Accelerate.framework/Versions/A/Accelerate、/System/Library/Frameworks/AudioToolbox.framework/Versions/A/AudioToolbox、/System/Library/Frameworks/AVFoundation.framework/Versions/A/AVFoundation、/System/Library/Frameworks/CoreMedia.framework/Versions/A/CoreMedia、/System/Library/Frameworks/CoreVideo.framework/Versions/A/CoreVideo、/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation、/System/Library/Frameworks/CoreGraphics.framework/Versions/A/CoreGraphics、/System/Library/Frameworks/CoreML.framework/Versions/A/CoreML、/System/Library/Frameworks/Foundation.framework/Versions/C/Foundation、/System/Library/Frameworks/ImageIO.framework/Versions/A/ImageIO、/System/Library/Frameworks/IOSurface.framework/Versions/A/IOSurface、/usr/lib/libicucore.A.dylib、/usr/lib/libz.1.dylib、/usr/lib/libc++.1.dylib、/usr/lib/libSystem.B.dylib、/usr/lib/libobjc.A.dylib，`contains_python=false`（`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.otool-L.txt`）。运行时零 Python/MLX 依赖；Python 仅用于外部参考/证据采集，不在构建或运行路径。

## 输入版本、配置与只读性

- 官方源：`google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e`，只读 `/Volumes/外挂/cache/gemma-official/google-embeddinggemma-2`（config.json `b8f1e993…`、model.safetensors `197a3296…` 1,488,915,288 B、tokenizer.json `4d777ef5…`）；3 个只读 MLX NVFP4/NVFP4 混合转换目录由外部 MLX 0.33.0 环境 `mx.quantize` 落盘至 `/Volumes/外挂/cache/gemma-mlx-nvfp4/`（不入库），生成清单 `/Volumes/外挂/cache/gemma-mlx-nvfp4/manifest.json`，SHA-256 `61d9466268bec99f…`。
- 每个目录只含 `config.json`、`model.safetensors`、`tokenizer.json`（文件 0444 / 目录 0555），源快照前后逐项一致见下表与 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.source-stat-before.txt` / `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.source-stat-after.txt`；拒绝场景仅在 `/tmp` 派生副本上进行，真实源全程只读。

| 源 | source_dtype | 默认量化 | 覆盖（逐模块） | 量化模块数 | global_scale 模块数 | model.safetensors 字节 | model.safetensors SHA-256 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| uniform-nvfp4-g16 | `mlx-nvfp4-g16` | mode=nvfp4 bits=4 group_size=16 | 无 | 219 | 0 | 152,626,397 | `055559150650fde6631dc2249053fb684d93fdfb197f4048cea564a2d6b569ed` |
| uniform-nvfp4-g16-global-scale | `mlx-nvfp4-g16` | mode=nvfp4 bits=4 group_size=16 global_scale=true | 无 | 219 | 219 | 152,653,926 | `f53263cc3c890217cb2787e1862ce1bea9be22e66a2ceff75f29fece56148ffc` |
| mixed-overrides | `mlx-nvfp4-mixed` | mode=nvfp4 bits=4 group_size=16 | embed_tokens=false(保留高精度)；embedding_projection=mxfp8 bits=8 g32；ple.per_layer_model_projection=affine bits=6 g64；layers.0.self_attn.q_proj=nvfp4 bits=4 g16 global_scale=true；layers.0.self_attn.k_proj=mxfp4 bits=4 g32；layers.0.self_attn.v_proj=false(保留高精度)；layers.0.self_attn.o_proj=affine bits=4 g32；layers.0.mlp.down_proj=affine bits=8 g128；layers.1.mlp.gate_proj=mxfp8 bits=8 g32；layers.2.mlp.up_proj=true(默认)；layers.5.self_attn.q_proj=affine bits=4 g64；layers.5.self_attn.k_proj=mxfp4 bits=4 g32；layers.7.self_attn.q_proj=mxfp8 bits=8 g32；layers.23.self_attn.o_proj=false(保留高精度)；layers.23.mlp.down_proj=affine bits=4 g128 | 216 | 1 | 350,418,965 | `2f7939fce7167ef91c7c38748635a629f9023c1bbf90a9c4af27601b9db89757` |

- `config.json` 保留官方架构并带 `quantization` 与等值 `quantization_config`；`model.safetensors` 头 `__metadata__={"format":"mlx"}`，仅包含 `language_model.*` 文本主干张量。NVFP4 模块：`U32` 打包 `weight`（形状 `[rows, cols/8]`，每 U32 小端 8 个 4-bit OCP E2M1 码，等价于 MLX mxfp4 的 nibble 打包）、`U8` `scales`（形状 `[rows, cols/16]`，每 16 个连续输入列共享一个 FP8 E4M3FN 尺度，0x7F/0xFF 为 NaN、拒绝）、无 `biases`。配置 `global_scale=true` 的 NVFP4 模块另有标量 `F32` 张量 `<module>.global_scale`（shape `[]`，值 `max|w|`）；解码 `value = element * e4m3(scale) * global_scale/(448*6)`。未启用 global_scale 的 NVFP4 模块为 `element * e4m3(scale)`（标准 MLX dense nvfp4 输出）。逐模块 mxfp4/mxfp8 覆盖为 U32 packed weight + U8 UE8M0 scales（无 biases）；affine 覆盖为 U32 weight + BF16/F16/F32 scales/biases（`q*scale+bias`）；`false` 覆盖保留 BF16 高精度权重。
- 真实源校验：`tools/t18b_reference/generate_reference.py` 独立用 numpy 读取 safetensors 头并逐模块核对 NVFP4 U32 weight 形状 `[rows, cols/8]`、U8 scales 形状 `[rows, cols/16]`、无 biases、可选 scalar F32 global_scale 的存在/缺失与配置一致；mxfp4/mxfp8 覆盖核对 U8 scales 形状 `[rows, cols/32]`、UE8M0，affine 覆盖核对 scales/biases 形状/dtype、packed 列数与分组一致；`tests/gemma_mlx_nvfp4_blackbox_tests.cpp` 另行核对 3 个源 header 与生成清单逐模块一致、每模块共享尺度/分组数推导一致、global_scale 张量逐模块存在性，以及 `conversion_report.json` 的逐模块 `mode`/`bits`/`group_size`/形状/dtype/schemes。

## 独立参考与验收口径

- 同源 CPU FP32 反量化参考（门槛）：`same-source-cpu-fp32-dequantized-pytorch`；设备 `cpu`；参考生成器 `tools/t18b_reference/generate_reference.py` 用独立 numpy CPU 反量化同一 MLX 源（NVFP4：FP4 E2M1 × FP8 E4M3FN 分组尺度，每 16 列共享一个 U8 scale；带 global_scale 时再乘 `global_scale/(448*6)`；mxfp4/mxfp8 覆盖：E2M1/E4M3FN × 2^(UE8M0-127)，每 32 列；affine 覆盖：q*scale+bias，BF16/F32 扩展为 FP32），替换官方 PyTorch FP32 模型文本权重后运行官方前向（9 条 raw 文本，bos=2/eos=1，真实 token 均值池化，L2 归一化）。参考文件 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/tools/t18b_reference/references/google-embeddinggemma-2/mlx_nvfp4_cases.json` SHA-256 `166ef09e71ea8ac5da3ffb791db9942b3198dc409892a4ced4d2726c58a0f31a`。
- 验收门限：每条同源参考余弦 ≥ `0.995`；同时核对有限值、L2 范数（|norm-1| ≤ 0.005）、精确 token 数、768 原生与 MRL 128/256/512/768（逐维取同源参考前 d 维重归一化）。对官方高精度参考的余弦按共同口径**对照记录、不作门槛**（已量化源的门槛是同源 CPU FP32 反量化参考）。官方参考环境自身对已存 T03 参考的最小余弦 `0.9999999999999998`。
- 单元参考夹具：`tests/fixtures/gemma_mlx_nvfp4_reference.json`（9 例：NVFP4 plain/global_scale 的 F32/BF16 量化输出与零/常规组案例，raw E2M1 全 16 码（正/负尺度）、E4M3FN 全 254 个有限 scale 码、以及带 global_scale 的 raw 全码案例），由 MLX CPU stream 生成原始字节与期望 FP32 值；C++ 解码器逐例对比容差 1e-6。E4M3FN 0x7F/0xFF（NaN）与非有限/非正 global_scale 不进入正例夹具，由单元拒绝用例与真实 CLI 派生副本验证。

## 真实进程冷转换 / 热缓存与输出结果（逐源）

| 源 | 冷就绪 ms | 503 loading 采样 | 冷 cache | 转换 calls/ms | compile ms / load ms | 热就绪 ms | 热 cache / 转换 calls | 冷同源余弦 min | 热同源余弦 min | 官方余弦 min（实际，仅对照） | 冷/热 9 原生 | 冷 MRL 36 | 冷热差 max | manifest 不变 | 源只读不变 |
| --- | ---: | ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- | ---: | --- | --- |
| uniform-nvfp4-g16 | 26355.8 | 991 | miss/compile / dfec63d381fd… | generated/1/2015.954 | 503.293 / 10028.445 | 23383.1 | hit/0 | 0.999991 | 0.999991 | 0.957638 | PASS | PASS | 0.000000 | True | True |
| uniform-nvfp4-g16-global-scale | 25742.0 | 964 | miss/compile / 8caf6c33acd7… | generated/1/1981.147 | 472.551 / 9785.754 | 1314.1 | hit/0 | 0.999977 | 0.999977 | 0.946067 | PASS | PASS | 0.000000 | True | True |
| mixed-overrides | 25887.4 | 971 | miss/compile / 0bc5e160cc88… | generated/1/1852.055 | 452.966 / 9931.104 | 10984.8 | hit/0 | 0.999991 | 0.999991 | 0.958936 | PASS | PASS | 0.000000 | True | True |

- 冷启动每个源均记录 `coreml cache decision=miss action=compile compile_calls=1`、`gemma mlx conversion decision=generated calls=1 conversion_ms>0`、`weight_tensors=412 weight_elements=136784920 overflow=0 nonfinite=0`、`quantized_modules`、`source_dtype` 与源 SHA-256；热启动均 `decision=hit action=load compile_calls=0 compile_ms=0`、`gemma mlx conversion decision=cache-hit calls=0 conversion_ms=0`，manifest 字节不变。完整日志与逐项字段见 `.json` 和 `docs/evidence/t18b-mlx-nvfp4-import.<源>.cold.log` / `.warm.log`。
- 所有源 compute plan 相同：`compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000`（Neural Engine 权重 1.000000；未分配为常量/非计算 op）。缓存产物：`EmbeddingGemma2Text.mlpackage`（585,647 B model.mlmodel，4,784 ops，401 weight blobs，273,791,616 B weight.bin）、`embeddings.bf16`（268,435,456 B）、`tokenizer.json`、`conversion_report.json`、编译 `.mlmodelc`；6 项生成资产 + 编译产物。
- `source_dtype` 与实际方案：`uniform-nvfp4-g16`→`mlx-nvfp4-g16`；`uniform-nvfp4-g16-global-scale`→`mlx-nvfp4-g16`（全部 219 模块带 F32 global_scale，输入指纹不同因此独立 cache key）；`mixed-overrides`（默认 plain nvfp4，含 nvfp4+global_scale、mxfp4、mxfp8、affine、false 覆盖）→`mlx-nvfp4-mixed`。`conversion_report.json` 的 `source_details.format=mlx-nvfp4`，逐模块记录 `mode`、`scale_encoding=e4m3fn`、`has_biases=false`、`has_global_scale` 与（启用时）`global_scale_dtype=F32`/`global_scale_shape=[]`，mxfp 覆盖 `scale_encoding=ue8m0`，affine 覆盖 `biases_dtype/biases_shape`；并记录 `affine_quantized_modules`/`mxfp_quantized_modules`/`nvfp4_quantized_modules`/`nvfp4_global_scale_modules` 与 `model_tensors=413+2*affine+mxfp+nvfp4+nvfp4_global_scale`。
- `requested_quant` 隔离：同源 `--ane-quant fp16` 真实启动选中新的独立 cache entry，manifest 记录 `requested_quant=fp16`、`source_dtype` 不变、`profile=fp16`；原 `original` 条目及 manifest 字节保持不变。缓存 key 同时隔离 `mlx-nvfp4-g16`、`mlx-nvfp4-mixed`、其他 MXFP/affine source_dtype 与 `requested_quant`（`gemma_mlx_converter_tests` 单测逐项断言）。

## 逐项参考对照（9 原生 × 每源，冷/热一致）

### uniform-nvfp4-g16（`mlx-nvfp4-g16`）

| case | 输入（raw，无任务前缀） | token 预期/实际 | L2 范数 | 同源 CPU FP32 余弦 | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | 结果 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| text-en-short | `hello world` | 4/4 | 0.999999992 | 0.999995732 | 0.986294402 | 0.000357 | PASS |
| text-en-sentence | `The quick brown fox jumps over the lazy dog.` | 12/12 | 1.000000005 | 0.999990924 | 0.957637681 | 0.000434 | PASS |
| text-zh-basic | `北京今天的天气怎么样？` | 8/8 | 0.999999997 | 0.999997549 | 0.990632807 | 0.000258 | PASS |
| text-code | `def add(a, b):\n    return a + b\n` | 16/16 | 0.999999997 | 0.999993066 | 0.973817062 | 0.000410 | PASS |
| text-multilingual | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 22/22 | 1.000000000 | 0.999995685 | 0.987554745 | 0.000335 | PASS |
| text-raw-literal | `task: search result \| query: What is the capital of France?` | 16/16 | 1.000000007 | 0.999996770 | 0.990106037 | 0.000296 | PASS |
| text-punctuation-whitespace | `  Leading and trailing spaces, commas, semicolons; tabs	ok!  ` | 18/18 | 0.999999998 | 0.999994084 | 0.982997712 | 0.000468 | PASS |
| text-near-bucket | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 53/53 | 1.000000005 | 0.999994697 | 0.984144238 | 0.000493 | PASS |
| text-at-bucket-64 | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 64/64 | 1.000000007 | 0.999997133 | 0.985417003 | 0.000289 | PASS |

- MRL：128 维 9 项最小余弦 0.999995（PASS）；256 维 9 项最小余弦 0.999992（PASS）；512 维 9 项最小余弦 0.999991（PASS）；768 维 9 项最小余弦 0.999991（PASS）。
- 超长输入（官方 77-token `a`×600）：HTTP 400，诊断含 `77 tokens`/`exceeds`/`64-token`，不静默截断（PASS）。热输出相对冷最大绝对差 0.000000；热输出对同源参考全部通过。

### uniform-nvfp4-g16-global-scale（`mlx-nvfp4-g16`）

| case | 输入（raw，无任务前缀） | token 预期/实际 | L2 范数 | 同源 CPU FP32 余弦 | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | 结果 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| text-en-short | `hello world` | 4/4 | 1.000000003 | 0.999994497 | 0.989588387 | 0.000406 | PASS |
| text-en-sentence | `The quick brown fox jumps over the lazy dog.` | 12/12 | 1.000000005 | 0.999977382 | 0.946067390 | 0.001003 | PASS |
| text-zh-basic | `北京今天的天气怎么样？` | 8/8 | 0.999999999 | 0.999995876 | 0.992502442 | 0.000367 | PASS |
| text-code | `def add(a, b):\n    return a + b\n` | 16/16 | 1.000000004 | 0.999990220 | 0.971724983 | 0.000512 | PASS |
| text-multilingual | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 22/22 | 1.000000001 | 0.999994551 | 0.987731607 | 0.000503 | PASS |
| text-raw-literal | `task: search result \| query: What is the capital of France?` | 16/16 | 0.999999998 | 0.999997893 | 0.990517206 | 0.000275 | PASS |
| text-punctuation-whitespace | `  Leading and trailing spaces, commas, semicolons; tabs	ok!  ` | 18/18 | 1.000000000 | 0.999993709 | 0.986685113 | 0.000495 | PASS |
| text-near-bucket | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 53/53 | 0.999999992 | 0.999995230 | 0.987525180 | 0.000328 | PASS |
| text-at-bucket-64 | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 64/64 | 1.000000002 | 0.999994916 | 0.984202492 | 0.000472 | PASS |

- MRL：128 维 9 项最小余弦 0.999987（PASS）；256 维 9 项最小余弦 0.999980（PASS）；512 维 9 项最小余弦 0.999978（PASS）；768 维 9 项最小余弦 0.999977（PASS）。
- 超长输入（官方 77-token `a`×600）：HTTP 400，诊断含 `77 tokens`/`exceeds`/`64-token`，不静默截断（PASS）。热输出相对冷最大绝对差 0.000000；热输出对同源参考全部通过。

### mixed-overrides（`mlx-nvfp4-mixed`）

| case | 输入（raw，无任务前缀） | token 预期/实际 | L2 范数 | 同源 CPU FP32 余弦 | 官方高精度余弦（对照） | 最大绝对差 vs 同源 | 结果 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| text-en-short | `hello world` | 4/4 | 0.999999995 | 0.999996655 | 0.992746010 | 0.000303 | PASS |
| text-en-sentence | `The quick brown fox jumps over the lazy dog.` | 12/12 | 0.999999997 | 0.999991058 | 0.958935648 | 0.000527 | PASS |
| text-zh-basic | `北京今天的天气怎么样？` | 8/8 | 1.000000004 | 0.999997231 | 0.994246712 | 0.000289 | PASS |
| text-code | `def add(a, b):\n    return a + b\n` | 16/16 | 0.999999997 | 0.999993735 | 0.975612216 | 0.000455 | PASS |
| text-multilingual | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 22/22 | 0.999999994 | 0.999995407 | 0.992124352 | 0.000387 | PASS |
| text-raw-literal | `task: search result \| query: What is the capital of France?` | 16/16 | 1.000000005 | 0.999997463 | 0.993795027 | 0.000300 | PASS |
| text-punctuation-whitespace | `  Leading and trailing spaces, commas, semicolons; tabs	ok!  ` | 18/18 | 0.999999999 | 0.999994537 | 0.987571171 | 0.000437 | PASS |
| text-near-bucket | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 53/53 | 1.000000002 | 0.999996214 | 0.988713192 | 0.000442 | PASS |
| text-at-bucket-64 | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 64/64 | 0.999999999 | 0.999996401 | 0.988765052 | 0.000278 | PASS |

- MRL：128 维 9 项最小余弦 0.999994（PASS）；256 维 9 项最小余弦 0.999992（PASS）；512 维 9 项最小余弦 0.999991（PASS）；768 维 9 项最小余弦 0.999991（PASS）。
- 超长输入（官方 77-token `a`×600）：HTTP 400，诊断含 `77 tokens`/`exceeds`/`64-token`，不静默截断（PASS）。热输出相对冷最大绝对差 0.000000；热输出对同源参考全部通过。

## ANE 执行证据（compute plan + IOKit + 真实负载）

| 源 | 服务 pid（冷） | 60 次真实 /v1/embeddings 全 200 | IOKit pid 归属 | 平均 / p50 / p95 / max ms | 快照 |
| --- | ---: | --- | --- | --- | --- |
| uniform-nvfp4-g16 | 69243 | PASS | PASS | 4.230 / 4.097 / 4.328 / 11.262 | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.uniform-nvfp4-g16.ane-ioreg-during.txt` |
| uniform-nvfp4-g16-global-scale | 69463 | PASS | PASS | 4.215 / 4.027 / 4.548 / 11.294 | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.uniform-nvfp4-g16-global-scale.ane-ioreg-during.txt` |
| mixed-overrides | 69598 | PASS | PASS | 4.253 / 4.081 / 4.837 / 11.287 | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.mixed-overrides.ane-ioreg-during.txt` |

- 每源冷启动就绪后依次完成 9 原生 + 36 MRL 请求并连续 60 次 128/256/512/768 维轮转负载；采集线程每 ~30 ms 执行 `ioreg -l -w0 -r -c H1xANELoadBalancer`，原始快照中命中 pid 归属本工单服务才计为归属。硬件节点 `H11ANEIn` 原始输出保存于 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.ane-ioreg-H11ANEIn.txt`；不把共享主机其他进程计入。

## 拒绝与恢复（真实 CLI 派生副本，全部非零退出 + 明确诊断）

| 场景 | 输入 | 预期诊断（子串） | 实际 exit | 命中 | 结果 | 日志 |
| --- | --- | --- | ---: | --- | --- | --- |
| nvfp4-bits-8 | derived config.json with quantization bits=8 group_size=16 mode=nvfp4 | nvfp4 ; bits=8 ; nvfp4 requires bits=4 ; got bits=8 | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.reject-nvfp4-bits-8.log` |
| nvfp4-group-32 | derived config.json with quantization bits=4 group_size=32 mode=nvfp4 | nvfp4 ; group_size=32 ; nvfp4 requires group_size=16 ; got group_size=32 | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.reject-nvfp4-group-32.log` |
| mode-mxfp3 | derived config.json with quantization bits=4 group_size=16 mode=mxfp3 | mode 'mxfp3' ; supported modes: affine, mxfp4, mxfp8, nvfp4 | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.reject-mode-mxfp3.log` |
| unknown-module-override | derived config.json with quantization bits=4 group_size=16 mode=nvfp4 override={"language_model.layers.0.self_attn.typo_proj": false} | typo_proj ; not an EmbeddingGemma 2 text-trunk quantizable module | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.reject-unknown-module-override.log` |
| override-nvfp4-bits-8 | derived config.json with quantization bits=4 group_size=16 mode=nvfp4 override={"language_model.layers.0.self_attn.q_proj": {"group_size": 16, "bits": 8, "mode": "nvfp4"}} | layers.0.self_attn.q_proj ; nvfp4 ; bits=4 ; got bits=8 | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.reject-override-nvfp4-bits-8.log` |
| override-nvfp4-group-32 | derived config.json with quantization bits=4 group_size=16 mode=nvfp4 override={"language_model.layers.0.self_attn.q_proj": {"group_size": 32, "bits": 4, "mode": "nvfp4"}} | layers.0.self_attn.q_proj ; nvfp4 ; group_size=16 ; got group_size=32 | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.reject-override-nvfp4-group-32.log` |
| override-affine-global-scale | derived config.json with quantization bits=4 group_size=16 mode=nvfp4 override={"language_model.layers.0.self_attn.q_proj": {"group_size": 32, "bits": 4, "mode": "affine", "global_scale": true}} | layers.0.self_attn.q_proj.global_scale ; global_scale=true is only supported for MLX nvfp4 | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.reject-override-affine-global-scale.log` |
| missing-tokenizer | MLX NVFP4 directory without tokenizer.json | missing 'tokenizer.json' ; MLX NVFP4 source | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.reject-missing-tokenizer.log` |
| missing-model | MLX NVFP4 directory without model.safetensors | missing 'model.safetensors' ; MLX NVFP4 source | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.reject-missing-model.log` |
| missing-quantization-config | derived MLX NVFP4 model.safetensors with config.quantization/quantization_config removed (raw safetensors path explicitly rejects U32 packed weights) | unsupported dtype ; U32 ; expected BF16 or F32 | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.reject-missing-quantization-config.log` |
| missing-global-scale | derived config.json with global_scale=true over the plain NVFP4 source (missing per-module F32 scalar global_scale tensor) | language_model.embed_tokens.global_scale ; missing tensor ; F32 scalar global_scale ; global_scale=true ; language_model.embed_tokens | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.reject-missing-global-scale.log` |
| missing-scales | derived model.safetensors header without language_model.layers.0.mlp.down_proj.scales (NVFP4 U8 FP8 E4M3FN group scales required) | language_model.layers.0.mlp.down_proj.scales ; missing tensor ; language_model.layers.0.mlp.down_proj ; group_size=16 ; U8 FP8 E4M3FN | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.reject-missing-scales.log` |
| missing-weight | derived model.safetensors header without language_model.layers.0.mlp.down_proj.weight | language_model.layers.0.mlp.down_proj.weight ; missing tensor ; language_model.layers.0.mlp.down_proj | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.reject-missing-weight.log` |
| wrong-scales-shape-group-32 | derived language_model.layers.0.mlp.down_proj.scales shape [512, 128] -> [512, 256] (group_size 32 grouping for an nvfp4 group_size=16 module) | language_model.layers.0.mlp.down_proj.scales ; has shape ; expected [512, 128] ; group_size=16 | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.reject-wrong-scales-shape-group-32.log` |
| wrong-weight-shape | derived language_model.layers.0.mlp.down_proj.weight packed shape [512, 256] -> [512, 512] | language_model.layers.0.mlp.down_proj.weight ; has shape ; expected [512, 256] ; group_size=16 | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.reject-wrong-weight-shape.log` |
| wrong-scales-dtype | derived language_model.layers.0.mlp.down_proj.scales dtype U8 -> F32 (FP8 E4M3FN group scale bytes required) | language_model.layers.0.mlp.down_proj.scales ; dtype 'F32' ; expected U8 FP8 E4M3FN ; group_size=16 ; language_model.layers.0.mlp.down_proj | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.reject-wrong-scales-dtype.log` |
| wrong-weight-dtype | derived language_model.layers.0.mlp.down_proj.weight dtype U32 -> U16 | language_model.layers.0.mlp.down_proj.weight ; U16 ; expected U32 packed uint32 ; language_model.layers.0.mlp.down_proj | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.reject-wrong-weight-dtype.log` |
| unexpected-biases | derived language_model.layers.0.mlp.down_proj.biases U8 [512, 128] added to an nvfp4 module (nvfp4 mode carries no biases) | language_model.layers.0.mlp.down_proj.biases ; unexpected tensor ; nvfp4 mode carries no biases ; language_model.layers.0.mlp.down_proj | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.reject-unexpected-biases.log` |
| unexpected-global-scale | derived language_model.layers.0.mlp.down_proj.global_scale F32 [] added to a plain NVFP4 module whose config does not enable global_scale | language_model.layers.0.mlp.down_proj.global_scale ; unexpected tensor ; does not enable global_scale ; language_model.layers.0.mlp.down_proj | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.reject-unexpected-global-scale.log` |
| wrong-global-scale-dtype | derived language_model.layers.0.mlp.down_proj.global_scale F16 [] added under per-module nvfp4 global_scale=true | language_model.layers.0.mlp.down_proj.global_scale ; dtype 'F16' ; expected F32 scalar global_scale ; language_model.layers.0.mlp.down_proj | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.reject-wrong-global-scale-dtype.log` |
| wrong-global-scale-shape | derived language_model.layers.0.mlp.down_proj.global_scale F32 [1] added under per-module nvfp4 global_scale=true | language_model.layers.0.mlp.down_proj.global_scale ; has shape [1] ; expected [] scalar F32 ; language_model.layers.0.mlp.down_proj | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.reject-wrong-global-scale-shape.log` |
| invalid-global-scale-nan | derived sparse NVFP4 source: language_model.layers.0.mlp.down_proj.global_scale bytes patched to float32 NaN | language_model.layers.0.mlp.down_proj.global_scale ; finite positive float32 scalar ; nan | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.reject-invalid-global-scale-nan.log` |
| invalid-global-scale-zero | derived sparse NVFP4 source: language_model.layers.0.mlp.down_proj.global_scale bytes patched to zero | language_model.layers.0.mlp.down_proj.global_scale ; finite positive float32 scalar ; (got 0) | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.reject-invalid-global-scale-zero.log` |
| invalid-e4m3fn-nan-7f | derived sparse nvfp4 source: first language_model.embed_tokens.scales byte set to 0x7F (E4M3FN NaN) | language_model.embed_tokens.scales ; E4M3FN NaN scale code 0x7F ; row 0 group 0 ; language_model.embed_tokens | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.reject-invalid-e4m3fn-nan-7f.log` |
| invalid-e4m3fn-nan-ff | derived sparse nvfp4 source: first language_model.embed_tokens.scales byte set to 0xFF (E4M3FN NaN) | language_model.embed_tokens.scales ; E4M3FN NaN scale code 0xFF ; row 0 group 0 ; language_model.embed_tokens | 1 | all | PASS | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.reject-invalid-e4m3fn-nan-ff.log` |

- 上述拒绝均在 `/tmp` 派生副本（symlink、materialized config/tokenizer 副本或稀疏 model.safetensors 副本及少量 payload 字节补丁）上执行，不修改真实只读源；拒绝后再次快照 3 个源目录，inode/mtime/size/SHA-256 全部不变。覆盖 NVFP4 bits/group/mode 错配、未知/错误逐模块覆盖、affine 上 global_scale=true、缺 tokenizer/model/quantization、缺 weight/scales、缺 global_scale、错 scales 形状（cols/32 分组）/dtype、错 weight 形状/dtype、意外 biases/global_scale、global_scale 非 F32/非标量/NaN/零值，以及 E4M3FN NaN scale 码 0x7F/0xFF。`--mmproj` 在 MLX 模式明确拒绝（代码路径 `option --mmproj is not supported for MLX NVFP4 text import`）。

## 自动化验证与复现

| 命令（workdir=本 worktree） | 退出码 | 结果摘要 | 证据文件 |
| --- | ---: | --- | --- |
| `./build/gemma_mlx_converter_tests` | 0 | 108 checks, 0 failures | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t18b-mlx-nvfp4-import/docs/evidence/t18b-mlx-nvfp4-import.unit-tests.txt` |
| `TMPDIR=/tmp/ghostane-t18b-tmp ./build/gemma_mlx_nvfp4_blackbox_tests ./build/ghost-ane-embed /Volumes/外挂/cache/gemma-mlx-nvfp4/manifest.json tools/t18b_reference/references/google-embeddinggemma-2/mlx_nvfp4_cases.json` | 0 | 273 checks, 0 failures | `docs/evidence/t18b-mlx-nvfp4-import.blackbox-tests.txt` |
| `python3 -B tools/t18b_reference/collect_evidence.py --exe build/ghost-ane-embed --sources-manifest /Volumes/外挂/cache/gemma-mlx-nvfp4/manifest.json --reference tools/t18b_reference/references/google-embeddinggemma-2/mlx_nvfp4_cases.json --cache-dir /Volumes/外挂/cache/ghostane-t18b-evidence-cache --home-dir /tmp/ghostane-t18b-home --tmp-dir /tmp/ghostane-t18b-tmp --out-dir docs/evidence --prefix t18b-mlx-nvfp4-import` | 0 | 3 源冷/热、逐项参考、ANE/IOKit 与拒绝采集完成；summary 见 JSON | `docs/evidence/t18b-mlx-nvfp4-import.json` |
| `ctest --test-dir build -R '^(gemma_mlx_converter\|gemma_converter\|gemma_gguf_converter\|gemma_cache\|gemma_tokenizer_json\|embedding_http\|model_metadata\|ane_quant)$' --output-on-failure` | 0 | 100% tests passed out of 8；Total Test time (real) =   2.73 sec | `docs/evidence/t18b-mlx-nvfp4-import.ctest-quick.txt` |
| `./build/gemma_mlx_blackbox_tests ./build/ghost-ane-embed /Volumes/外挂/cache/gemma-mlx-affine/manifest.json tools/t17_reference/references/google-embeddinggemma-2/mlx_affine_cases.json --rejections-only` | 0 | 29 checks, 0 failures | `docs/evidence/t18b-mlx-nvfp4-import.t17-regression.txt` |
| `./build/gemma_mlx_mxfp_blackbox_tests ./build/ghost-ane-embed /Volumes/外挂/cache/gemma-mlx-mxfp/manifest.json tools/t18a_reference/references/google-embeddinggemma-2/mlx_mxfp_cases.json --rejections-only` | 0 | 58 checks, 0 failures | `docs/evidence/t18b-mlx-nvfp4-import.t18a-regression.txt` |

- 复现：`tools/t18b_reference/README.md` 列出构建 3 个只读 MLX NVFP4 源目录、生成参考向量/单元夹具、采集真实证据的完整外部命令；大权重与 MLX/PyTorch 环境只在 `/Volumes/外挂/cache/` 外部存放，不入库。
- 证据文件：`t18b-mlx-nvfp4-import.json`（结构化逐项输入/预期/实际、每源 props/models、逐 case 向量、逐模块模块表、负载分时/IOKit、拒绝诊断、manifest/report 副本引用）；3×`.cold.log`/`.warm.log`/`.manifest.json`/`.conversion-report.json`/`.ane-ioreg-during.txt`，`.reject-*.log`；`.otool-L.txt`、`.ane-ioreg-H11ANEIn.txt`、`.source-sha256-{before,after}.txt`、`.source-stat-{before,after}.txt`、`.unit-tests.txt`、`.blackbox-tests.txt`、`.ctest-quick.txt`。

## 范围与未决说明

- 本工单交付 MLX **NVFP4** 文本主干导入：`mode=nvfp4`（`bits=4`、`group_size=16`、OCP FP4 E2M1、每 U32 小端 8 码）、`U8` FP8 E4M3FN 分组尺度（每 16 列一个）、无 biases；支持标准 MLX dense nvfp4 plain 源与 `global_scale=true` 每模块 `F32` 标量 `<module>.global_scale` 源（`global_scale/(448*6)`），并支持逐模块 `false`（保留高精度 BF16 权重）、`true`（默认）与对象覆盖混合 affine/mxfp4/mxfp8/nvfp4。`source_dtype` 为 `mlx-nvfp4-g16` 或 `mlx-nvfp4-mixed`；`source_kind=mlx-nvfp4-directory`。复用共享 `GemmaWeightSource`、T14/T15 `embed_64` 构图与内容寻址缓存。不支持任意/其他位宽、动态 MoE、生成、远程媒体下载或宿主集成。
- 测试源为从官方 EmbeddingGemma 2 文本主干真实 MLX `mx.quantize` 得到的只读转换目录（含文本主干 413 张量；3 个目录约 637 MiB 外部缓存，不入库）；MLX 模式仅服务文本主干，声明 `modalities=["text"]` 并拒绝 `--mmproj`。冷/热绝对耗时受采集期间主机状态影响，同时保留转换/编译/加载分项、compile_calls=0、conversion_ms=0 证据，不作无争用性能承诺。
- 对官方高精度对照的余弦（uniform-nvfp4-g16 0.957638、uniform-nvfp4-g16-global-scale 0.946067、mixed-overrides 0.958936）是 MLX NVFP4 源量化固有偏差，仅记录、不作门槛；共同口径的已量化源门槛只看同源 CPU FP32 反量化参考。
- 所有文件写入仅在当前 worktree；未执行 git add/commit/push/切分支，由 lead 统一核验、生成审查图并合入。

