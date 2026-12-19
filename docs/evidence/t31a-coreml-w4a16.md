# T31a Core ML · W4A16 证据（t31a-coreml-w4a16）

- 采集时间（UTC）：2026-12-19T02:09:04Z
- 引擎二进制：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t31a-coreml-w4a16/build/ghost-ane-embed`；SHA-256 `39b0fc8e91732ce6d45c30c4f5e12bc2dc9759819af87f21fb04c754163ab0a1`
- 只读权重源：`/Volumes/外挂/cache/gemma-official/google-embeddinggemma-2`；官方参考：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t31a-coreml-w4a16/tools/gemma_embedding_reference/references/google-embeddinggemma-2`；同源 CPU FP32 反量化参考：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t31a-coreml-w4a16/tools/t31a_reference/references/w4a16-cpu-fp32-dequantized`
- 主机：arm64 / macOS-27.2.1-arm64-arm-64bit；环境 HOME=`/tmp/ghostane-t31a-home` TMPDIR=`/tmp/ghostane-t31a-tmp` 缓存根=`/Volumes/外挂/cache/ghostane-t31a-cache/evidence`
- 运行时：原生 `ghost-ane-embed` 零 Python 依赖；Python/PyTorch/numpy 仅用于外部独立参考、权重审计、HTTP/IOKit/内存采集。

## 口径与输入版本

- 实际档位：`requested_quant=w4a16`、`effective_profile=profile=w4a16`；权重精度 `int4-per-output-channel-symmetric`（218 个线性/投影源张量按每个输出通道整行输入特征一个 block，scale shape `[out, 1]`，对称 signed int4 范围 [-7,7]，fp16 scale=max_abs/7、round-to-nearest-even，2 个二补码 nibble/字节低位在前，offset 省略即隐式零；241 个 MIL `constexpr_blockwise_shift_scale` 算子含 24 个 PLE slab）；激活保持 fp16；外部 `embeddings.bf16` 保持原 BF16 表。
- ANE 调度与调优事实：分组 block32（scale shape `[out, in/32]`）在本机 Core ML 上使整图落 CPU（compute plan cpu ops=4322 weight=1.0，输出 norm≈sqrt(768)），不作为交付档位；改为每输出通道 blockwise（block_size=in_features，scale shape `[out, 1]`）+ classic 单函数 ML Program description/main 后 `MLComputePlan` 为 `neural_engine ops=4322 weight=1.0`。包体积 69,172,416 B，仅为 W8A16 137,755,648 B 的 50.2%、fp16 273,791,616 B 的 25.3%。
- 存储与算术分开：压缩存储为 int4 权重 + fp16 scales；数学运算由 Core ML 反量化回 fp16 权重后进行 fp16 激活线性计算。
- 精度门限（共同口径/Issue #42）：W4A16 对**同源 CPU FP32 反量化参考** cosine ≥ 0.995（有限值、L2 归一化、逐桶逐维 128/256/512/768）；官方未量化 PyTorch FP32 参考仅作 4-bit 精度诊断如实记录，不作为 W4 门限。fp16 对官方 ≥0.999、W8A16 对官方 ≥0.995。
- 参考生成：`tools/t31a_reference/generate_w4_reference.py`（仅外部验收环境）；生成的参考 SHA-256：
  - official: `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t31a-coreml-w4a16/tools/gemma_embedding_reference/references/google-embeddinggemma-2/cases.json` sha256 `90775a092247503c9934110903d00e376bd512ac3347bbe23fcff9443c71a3b1`
  - w4: `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t31a-coreml-w4a16/tools/t31a_reference/references/w4a16-cpu-fp32-dequantized/cases.json` sha256 `575a068d657c944b4fb6881825443b2b6b970a20926ddebd0e0a4f03b0b749d9`

## CLI 输入 / 预期 / 实际

| 分组 | 输入/检查 | 预期 | 实际 | 判定 |
| --- | --- | --- | --- | --- |
| help | ['--help'] | exit 0 and supported W4A16 docs | {'exit_code': 0} | PASS |
| help | ['--help'] | --ane-quant | {'present': True} | PASS |
| help | ['--help'] | w4a16 | {'present': True} | PASS |
| help | ['--help'] | 'original', 'fp16', 'auto', 'w8a16' and 'w4a16' | {'present': True} | PASS |
| help | ['--help'] | constexpr_blockwise_shift_scale | {'present': True} | PASS |
| help | ['--help'] | per-output-channel | {'present': True} | PASS |
| help | ['--help'] | int4 | {'present': True} | PASS |
| help | ['--help'] | weight_precision | {'present': True} | PASS |
| help | ['--help'] | activation_precision | {'present': True} | PASS |
| help | ['--help'] | weight_quantization | {'present': True} | PASS |
| help | ['--help'] | requested_quant | {'present': True} | PASS |
| help | ['--help'] | effective_profile | {'present': True} | PASS |
| help | ['--help'] | --ane-quant-records | {'present': True} | PASS |
| help | ['--help'] | w8a8 | {'present': True} | PASS |
| help | ['--help'] | exit code 2 | {'present': True} | PASS |
| cli | ['--ane-quant', 'w4a16', '--version'] | exit 0 | {'exit_code': 0, 'output': 'ghost-ane-embed 0.1.0'} | PASS |
| reject | ['--ane-quant', 'w8a8', '--version'] | exit 1; diagnostic contains ["value 'w8a8' is not implemented in this build", "'original', 'fp16', 'auto', 'w8a16' and 'w4a16'", 'w8a8 is reserved but unsupported'] | {'exit_code': 1, 'timed_out': False, 'diagnostic': "ghost-ane-embed: option '--ane-quant' value 'w8a8' is not implemented in this build; implemented modes are 'original', 'fp16', 'auto', 'w8a16' and 'w4a16' (w8a16 and w4a16 are Core ML EmbeddingGemma 2 only; w8a8 is reserved but unsupported)\nTry 'ghost-ane-embed --help' for more information."} | PASS |
| reject | ['--ane-quant', 'w4a8', '--version'] | exit 2; diagnostic contains ["invalid value for '--ane-quant'", "'original', 'fp16', 'auto', 'w8a16' or 'w4a16'", 'w8a8 is not implemented'] | {'exit_code': 2, 'timed_out': False, 'diagnostic': "ghost-ane-embed: invalid value for '--ane-quant': 'w4a8' (expected 'original', 'fp16', 'auto', 'w8a16' or 'w4a16'; implemented modes are 'original', 'fp16', 'auto', 'w8a16' and 'w4a16'; w8a8 is not implemented in this build)\nTry 'ghost-ane-embed --help' for more information."} | PASS |
| reject | ['--ane-quant', 'w4a16', '--self-check', '-m', '/Volumes/外挂/cache/gemma-official/google-embeddinggemma-2'] | exit 2; diagnostic contains ['only valid in serving mode'] | {'exit_code': 2, 'timed_out': False, 'diagnostic': "ghost-ane-embed: option '--ane-quant' is only valid in serving mode\nTry 'ghost-ane-embed --help' for more information."} | PASS |
| reject | ['--pack-only', '-m', '/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official', '--cache-dir', '/tmp/ghostane-t31a-tmp/ghostane-t31a-reject-7yosq7jy/wemm', '--ane-quant', 'w4a16'] | exit 1; diagnostic contains ["option '--ane-quant w4a16' is not supported by the WeMM ANE backend", 'w4a16'] | {'exit_code': 1, 'timed_out': False, 'diagnostic': 'ghost-ane-embed: pack-only cache root: /tmp/ghostane-t31a-tmp/ghostane-t31a-reject-7yosq7jy/wemm (source=cli:--cache-dir)\n{\n  "mode": "pack-only",\n  "status": "error",\n  "valid": false,\n  "pack_complete": false,\n  "listened": false,\n  "backend": "wemm-ane",\n  "model_source": "/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official",\n  "cache_root": "/tmp/ghosta | PASS |
| reject | ['--pack-only', '-m', '/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane', '--cache-dir', '/tmp/ghostane-t31a-tmp/ghostane-t31a-reject-7yosq7jy/prebuilt', '--ane-quant', 'w4a16'] | exit 1; diagnostic contains ["option '--ane-quant w4a16' is not supported for prebuilt Core ML package source", 'W4A16 requires'] | {'exit_code': 1, 'timed_out': False, 'diagnostic': 'ghost-ane-embed: pack-only cache root: /tmp/ghostane-t31a-tmp/ghostane-t31a-reject-7yosq7jy/prebuilt (source=cli:--cache-dir)\n{\n  "mode": "pack-only",\n  "status": "error",\n  "valid": false,\n  "pack_complete": false,\n  "listened": false,\n  "backend": "coreml-gemma",\n  "model_source": "/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane",\n  "cache_roo | PASS |
| reject | ['--pack-only', '-m', '/Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q8_0.gguf', '--cache-dir', '/tmp/ghostane-t31a-tmp/ghostane-t31a-reject-7yosq7jy/gguf', '--ane-quant', 'w4a16'] | exit 1; diagnostic contains ["option '--ane-quant w4a16' is not supported for GGUF source", 'W4A16 requires'] | {'exit_code': 1, 'timed_out': False, 'diagnostic': 'ghost-ane-embed: pack-only cache root: /tmp/ghostane-t31a-tmp/ghostane-t31a-reject-7yosq7jy/gguf (source=cli:--cache-dir)\n{\n  "mode": "pack-only",\n  "status": "error",\n  "valid": false,\n  "pack_complete": false,\n  "listened": false,\n  "backend": "coreml-gemma",\n  "model_source": "/Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q8_0.gguf",\n  "cache_root": "/tm | PASS |
| reject | ['--pack-only', '-m', '/Volumes/外挂/cache/gemma-mlx-affine/uniform-4bit-g64', '--cache-dir', '/tmp/ghostane-t31a-tmp/ghostane-t31a-reject-7yosq7jy/mlx', '--ane-quant', 'w4a16'] | exit 1; diagnostic contains ["option '--ane-quant w4a16' is not supported for MLX affine source", 'W4A16 requires'] | {'exit_code': 1, 'timed_out': False, 'diagnostic': 'ghost-ane-embed: pack-only cache root: /tmp/ghostane-t31a-tmp/ghostane-t31a-reject-7yosq7jy/mlx (source=cli:--cache-dir)\n{\n  "mode": "pack-only",\n  "status": "error",\n  "valid": false,\n  "pack_complete": false,\n  "listened": false,\n  "backend": "coreml-gemma",\n  "model_source": "/Volumes/外挂/cache/gemma-mlx-affine/uniform-4bit-g64",\n  "cache_root": "/tmp/gho | PASS |
| reject | ['--pack-only', '-m', '/Volumes/外挂/cache/gemma-official/google-embeddinggemma-2', '--mmproj', '/Volumes/外挂/cache/t36-raw-cache/audio_generated/197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79/EmbeddingGemma2Audio.mlpackage', '--cache-dir', '/tmp/ghostane-t31a-tmp/ghostane-t31a-reject-7yosq7jy/mmproj', '--ane-quant', 'w4a16'] | exit 1; diagnostic contains ["option '--mmproj' is not supported with '--ane-quant w4a16'", 'W4A16 currently serves the text trunk only'] | {'exit_code': 1, 'timed_out': False, 'diagnostic': 'ghost-ane-embed: pack-only cache root: /tmp/ghostane-t31a-tmp/ghostane-t31a-reject-7yosq7jy/mmproj (source=cli:--cache-dir)\n{\n  "mode": "pack-only",\n  "status": "error",\n  "valid": false,\n  "pack_complete": false,\n  "listened": false,\n  "backend": "coreml-gemma",\n  "model_source": "/Volumes/外挂/cache/gemma-official/google-embeddinggemma-2",\n  "cache_root": " | PASS |

## 独立 W4A16 权重审计（官方只读 safetensors 218 张量）

| 字段 | numpy 独立重算 | 引擎 conversion_report / weight.bin | 判定 |
| --- | ---: | ---: | --- |
| `source_tensors` | 218 | 218 | PASS |
| `source_elements` | 136708096 | 136708096 | PASS |
| `blocks` | 213760 | 213760 | PASS |
| `blockwise_shift_scale_ops` | 241 | 241 | PASS |
| `packed_int4_payload_bytes` | 68354048 | 68354048 | PASS |
| `scale_bytes` | 427520 | 427520 | PASS |
| `zero_blocks` | 0 | 0 | PASS |
| `clipped_values` | 0 | 0 | PASS |
| `max_abs_dequantization_error` | 0.767578125 | 0.767578125 | PASS |
| `rms_dequantization_error` | 0.010034458563719902 | 0.0100344585637 | PASS |

- weight.bin blob 审计：count=642 version=2 version8(INT4)={'count': 241, 'bytes': 68354048} version1(FP16 dense+scales)={'count': 401, 'bytes': 777216}。
- 独立 numpy：source_tensors=218 source_elements=136708096 blocks=213760 zero_blocks=0 clipped=0 packed_int4_bytes=68354048 scale_bytes=427520 max_abs_error=0.767578125 rms=0.0100344585637。
- 4-bit 对官方未量化 PyTorch 参考的诊断最小余弦：0.909289029189347（仅诊断，4-bit 权重量化误差导致低于 W8A16；按共同口径 W4A16 门限为同源 CPU FP32 反量化参考 ≥0.995，见下）。

## 体积、准备时间与缓存（同源同机）

| 指标 | w4a16 | fp16 | w8a16 | auto | original |
| --- | ---: | ---: | ---: | ---: | ---: |
| .mlpackage weight.bin bytes | 69172416 | 273791616 | 137755648 | 273791616 | 273791616 |
| .mlpackage model.mlmodel bytes | 611138 | 585647 | 632133 | 585647 | 585647 |
| .mlpackage total bytes | 69784171 | 274377880 | 138388398 | 274377880 | 274377880 |
| compiled artifact total bytes | 69780387 | 274365427 | 138398218 | 274365427 | 274365427 |
| manifest generated resources bytes | 370399932 | 574992641 | 439003982 | 574992641 | 574992641 |
| --pack-only conversion ms | 1627.539 | 1859.239 | 1441.104 | 1915.185 | 1721.492 |
| --pack-only compile ms | 380.133 | 480.108 | 327.550 | 469.070 | 455.629 |
| --pack-only load ms | 13713.036 | 9641.100 | 9535.003 | 9988.610 | 9613.051 |
| --pack-only total ms | 36489.910 | 25288.743 | 24605.407 | 25716.283 | 25069.172 |
| --pack-only process ms | 37942.765 | 26443.212 | 25623.802 | 26887.777 | 26213.539 |
| cold pack peak RSS KiB | n/a (warm reuse) | n/a (warm reuse) | n/a (warm reuse) | n/a (warm reuse) | n/a (warm reuse) |
| cold pack peak phys_footprint KiB | n/a (warm reuse) | n/a (warm reuse) | n/a (warm reuse) | n/a (warm reuse) | n/a (warm reuse) |
| warm service ready ms | 2044.084 | 30398.651 | 27456.683 | 27887.511 | 29402.259 |

- 说明：本报告为最终 per-output-channel 代码下的 warm-cache 采集（复用未改动的 fp16/w8a16/auto/original 冷准备缓存；w4a16 在本轮内清除 isolated evidence/w4a16 并按最终代码重新冷 pack）。冷 pack 分项耗时来自本轮/冷准备 JSON；服务峰值内存由本轮 libproc 40ms 采样实得；冷 pack 阶段自身峰值内存未在 warm 复用轮重采，以 n/a 标注。

- W4A16 相对 W8A16：weight.bin 69172416 vs 137755648 B（0.5021×），总包 0.5043×；相对 fp16 weight.bin 0.2526×。
- 编译产物与缓存布局：compiled bytes W4 69780387 vs fp16 274365427 vs W8 138398218；generated resources（含未变 embeddings.bf16 与 tokenizer）W4 370399932 vs fp16 574992641 vs W8 439003982。

## 真实服务精度（逐用例、逐桶逐维、同源 CPU FP32 反量化参考门限 ≥0.995）

| 运行 | 参考 | 用例 | 输入摘要 | HTTP | 维 | 有限 | L2范数 | 余弦 | max_abs_diff | 官方原模型诊断余弦 | 判定 |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| w4a16 | same-source-cpu-fp32-dequantized | `text-en-short` | hello world | 200 | 768 | True | 1.000000004 | 0.999996286497 | 0.000470068286 | 0.966282748 | PASS |
| w4a16 | same-source-cpu-fp32-dequantized | `text-en-sentence` | The quick brown fox jumps over the lazy dog. | 200 | 768 | True | 0.999999999 | 0.999984660246 | 0.000652883216 | 0.909199987 | PASS |
| w4a16 | same-source-cpu-fp32-dequantized | `text-zh-basic` | 北京今天的天气怎么样？ | 200 | 768 | True | 1.000000002 | 0.999997571702 | 0.000281682249 | 0.971202639 | PASS |
| w4a16 | same-source-cpu-fp32-dequantized | `text-code` | def add(a, b):     return a + b  | 200 | 768 | True | 1.000000005 | 0.999986702977 | 0.000613428681 | 0.927264832 | PASS |
| w4a16 | same-source-cpu-fp32-dequantized | `text-multilingual` | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 200 | 768 | True | 1.000000000 | 0.999997000232 | 0.000313032394 | 0.958610164 | PASS |
| w4a16 | same-source-cpu-fp32-dequantized | `text-raw-literal` | task: search result \| query: What is the capita | 200 | 768 | True | 0.999999999 | 0.999997435855 | 0.000265801344 | 0.969856419 | PASS |
| w4a16 | same-source-cpu-fp32-dequantized | `text-punctuation-whitespace` |   Leading and trailing spaces, commas, semicolon | 200 | 768 | True | 1.000000002 | 0.999995872439 | 0.000393295671 | 0.950691017 | PASS |
| w4a16 | same-source-cpu-fp32-dequantized | `text-near-bucket` | A local embedding service should be predictable. | 200 | 768 | True | 1.000000002 | 0.999996287278 | 0.000301383483 | 0.945676507 | PASS |
| w4a16 | same-source-cpu-fp32-dequantized | `text-at-bucket-64` | EmbeddingGemma 2 maps text into a shared vector  | 200 | 768 | True | 1.000000000 | 0.999997460310 | 0.000310153206 | 0.944186016 | PASS |
| fp16 | official-pytorch-fp32 | `text-en-short` | hello world | 200 | 768 | True | 0.999999995 | 0.999995605115 | 0.000343754957 |  | PASS |
| fp16 | official-pytorch-fp32 | `text-en-sentence` | The quick brown fox jumps over the lazy dog. | 200 | 768 | True | 1.000000000 | 0.999984093537 | 0.000655552333 |  | PASS |
| fp16 | official-pytorch-fp32 | `text-zh-basic` | 北京今天的天气怎么样？ | 200 | 768 | True | 0.999999997 | 0.999997235884 | 0.000286234497 |  | PASS |
| fp16 | official-pytorch-fp32 | `text-code` | def add(a, b):     return a + b  | 200 | 768 | True | 1.000000001 | 0.999991984831 | 0.000538364025 |  | PASS |
| fp16 | official-pytorch-fp32 | `text-multilingual` | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 200 | 768 | True | 1.000000005 | 0.999993889630 | 0.000449381785 |  | PASS |
| fp16 | official-pytorch-fp32 | `text-raw-literal` | task: search result \| query: What is the capita | 200 | 768 | True | 0.999999998 | 0.999997156520 | 0.000266000778 |  | PASS |
| fp16 | official-pytorch-fp32 | `text-punctuation-whitespace` |   Leading and trailing spaces, commas, semicolon | 200 | 768 | True | 1.000000000 | 0.999994433434 | 0.000356175015 |  | PASS |
| fp16 | official-pytorch-fp32 | `text-near-bucket` | A local embedding service should be predictable. | 200 | 768 | True | 1.000000003 | 0.999995499240 | 0.000393126129 |  | PASS |
| fp16 | official-pytorch-fp32 | `text-at-bucket-64` | EmbeddingGemma 2 maps text into a shared vector  | 200 | 768 | True | 1.000000000 | 0.999995401067 | 0.000364790667 |  | PASS |
| w8a16 | official-pytorch-fp32 | `text-en-short` | hello world | 200 | 768 | True | 1.000000005 | 0.999917811916 | 0.00160661988 |  | PASS |
| w8a16 | official-pytorch-fp32 | `text-en-sentence` | The quick brown fox jumps over the lazy dog. | 200 | 768 | True | 0.999999998 | 0.999654203116 | 0.0039527155 |  | PASS |
| w8a16 | official-pytorch-fp32 | `text-zh-basic` | 北京今天的天气怎么样？ | 200 | 768 | True | 1.000000006 | 0.999917696004 | 0.00164619083 |  | PASS |
| w8a16 | official-pytorch-fp32 | `text-code` | def add(a, b):     return a + b  | 200 | 768 | True | 0.999999999 | 0.999655415878 | 0.00343390555 |  | PASS |
| w8a16 | official-pytorch-fp32 | `text-multilingual` | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 200 | 768 | True | 1.000000001 | 0.999848068882 | 0.00338248927 |  | PASS |
| w8a16 | official-pytorch-fp32 | `text-raw-literal` | task: search result \| query: What is the capita | 200 | 768 | True | 0.999999997 | 0.999919170754 | 0.00172661859 |  | PASS |
| w8a16 | official-pytorch-fp32 | `text-punctuation-whitespace` |   Leading and trailing spaces, commas, semicolon | 200 | 768 | True | 1.000000007 | 0.999830296626 | 0.00240375101 |  | PASS |
| w8a16 | official-pytorch-fp32 | `text-near-bucket` | A local embedding service should be predictable. | 200 | 768 | True | 0.999999994 | 0.999838803295 | 0.00214945897 |  | PASS |
| w8a16 | official-pytorch-fp32 | `text-at-bucket-64` | EmbeddingGemma 2 maps text into a shared vector  | 200 | 768 | True | 1.000000005 | 0.999820842185 | 0.00230480714 |  | PASS |

### MRL 逐桶逐维（128/256/512/768）

| 运行 | 维 | 用例数 | 最小余弦（门限参考） | 最大 max_abs_diff | L2范数最大偏差 | 有限 | 逐维签名匹配 | 官方原模型诊断最小余弦 | 判定 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | --- |
| w4a16 | 128 | 9 | 0.999989751875 | 0.00110800934 | 1.68e-08 | True | True | 0.944568875 | PASS |
| w4a16 | 256 | 9 | 0.999985538743 | 0.00093119591 | 5.86e-09 | True | True | 0.918356673 | PASS |
| w4a16 | 512 | 9 | 0.999984291969 | 0.00074291135 | 8.5e-09 | True | True | 0.912101530 | PASS |
| w4a16 | 768 | 9 | 0.999984660246 | 0.000652883216 | 5.33e-09 | True | True | 0.909199987 | PASS |
| fp16 | 128 | 9 | 0.999989869672 | 0.00107145677 | 2.02e-08 | True | True |  | PASS |
| fp16 | 256 | 9 | 0.999986831204 | 0.000930958648 | 1.85e-08 | True | True |  | PASS |
| fp16 | 512 | 9 | 0.999985529458 | 0.000743886463 | 7.07e-09 | True | True |  | PASS |
| fp16 | 768 | 9 | 0.999984093537 | 0.000655553555 | 5.22e-09 | True | True |  | PASS |
| w8a16 | 128 | 9 | 0.999797228655 | 0.0060775065 | 2.28e-08 | True | True |  | PASS |
| w8a16 | 256 | 9 | 0.999711368155 | 0.00551267254 | 1.64e-08 | True | True |  | PASS |
| w8a16 | 512 | 9 | 0.999657255079 | 0.00445638231 | 8.13e-09 | True | True |  | PASS |
| w8a16 | 768 | 9 | 0.999654203116 | 0.00395271316 | 6.6e-09 | True | True |  | PASS |

### 拒绝与恢复（真实服务 HTTP）

| 运行 | 超长输入 token 数 | 拒绝 HTTP | 拒绝诊断 | 后续合法请求 HTTP | 恢复余弦对基线 | 判定 |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| w4a16 | 77 | 400 | input is too long: 77 tokens exceeds the configured 64-token context limit; start the service with --allow-truncate to explicitly truncate the input | 200 | 1.0 | PASS |
| fp16 | 77 | 400 | input is too long: 77 tokens exceeds the configured 64-token context limit; start the service with --allow-truncate to explicitly truncate the input | 200 | 1.0 | PASS |
| w8a16 | 77 | 400 | input is too long: 77 tokens exceeds the configured 64-token context limit; start the service with --allow-truncate to explicitly truncate the input | 200 | 1.0 | PASS |

## 档位、签名与缓存键隔离

| 运行 | requested_quant | effective_profile | weight_precision | activation_precision | weight_quantization | cache_key | 768 IndexSignature |
| --- | --- | --- | --- | --- | --- | --- | --- |
| w4a16 | w4a16 | w4a16 | int4-per-output-channel-symmetric | fp16 | constexpr_blockwise_shift_scale-int4-symmetric-per-output-channel | `71a35c73ac59c5d715d79322ac6fb45f46ad5ed42eb1b787235fb826a721b6d6` | `704e861ef9b705afa3973afe6ac13a0228cda6781f840b16ec8d3ba106328a7e` |
| fp16 | fp16 | fp16 | fp16 | fp16 | none | `2cb5dfdb00b35dd0025c49e62e45c1fac1501b8b6d28596d47393b9334b1ba2c` | `4bcff2cc86a378c366768691a72d6d0ce171cf523e1db2400240403b8de80f6b` |
| w8a16 | w8a16 | w8a16 | int8-per-output-channel-affine | fp16 | constexpr_affine_dequantize-int8-symmetric-per-output-channel | `ecb63b132e07d0950202a59ba93718b219668404d3e2c6445d95374ddd912a4c` | `9446b3a55c7f41c8df55c221de06e4d9b47b28fb43d8be75e16a5936693d1ac9` |
| auto | auto | fp16 | fp16 | fp16 | none | `a415ca860792de47863fe9182e971ea067c50324c112a8905589de14cd4e034e` | `a8d5516bf71f1fd390e50b4c41ed1945b72b76c2cb63d86ed6a97c666bd40abf` |
| original | original | fp16 | fp16 | fp16 | none | `78f3bbca893b3d901aff2937a45ce24db4682ccc62e4454a79c2c14c9bdf3e3f` | `37f775a4e983c437af2bc823b5d4d5c69398f76ae2670669aaf8f0da6075d5c9` |

- 五种模式缓存键两两不同：True；128/256/512/768 每维五种 IndexSignature 两两不同：True。
- `auto` 无 records 回落：fallback-original/no-records-source；`auto`/`original` 服务未参与 W4 门限或性能对比，仅验证隔离。

## 延迟、批量有效吞吐、峰值内存与 ANE 归属（w4a16 vs fp16/W8A16）

| 指标 | w4a16 | fp16 | w8a16 |
| --- | ---: | ---: | ---: |
| warm service ready ms | 2044.084 | 30398.651 | 27456.683 |
| single loopback p50 ms (n=90) | 3.912 | 4.206 | 3.986 |
| single loopback p95 ms | 4.285 | 4.517 | 4.247 |
| single loopback p99 ms | 4.486 | 4.753 | 4.460 |
| batch median vectors/s | 293.390 | 265.615 | 274.077 |
| batch median prompt tokens/s | 5464.38 | 4947.08 | 5104.68 |
| batch min/max vectors/s | 283.440/299.584 | 261.035/268.355 | 272.076/279.213 |
| service peak RSS KiB | 323184 | 615920 | 487120 |
| service peak phys_footprint KiB | 311840 | 294512 | 298736 |
| ioreg IOUserClientCreator matches | 3 | 3 | 3 |
| MLComputePlan | compute plan: function=main ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000 | compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000 | compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000 |

### w4a16 关键日志摘录

```
ghost-ane-embed listening on http://127.0.0.1:64117 (loading EmbeddingGemma 2 Core ML model; /health returns 503; read/write timeout=600s; parallelism=1)
ghost-ane-embed: coreml cache decision=hit action=load key=71a35c73ac59c5d715d79322ac6fb45f46ad5ed42eb1b787235fb826a721b6d6 source_fingerprint=6a18f9073dc9aa5d1cb4ed57a55d292bb14c252617761bd688b79fd89b680a80 profile=w4a16 compute_units=cpuAndNeuralEngine bucket_tokens=64 manifest=/Volumes/外挂/cache/ghostane-t31a-cache/evidence/w4a16/coreml/71a35c73ac59c5d715d79322ac6fb45f46ad5ed42eb1b787235fb826a721b6d6/manifest.json artifact=/Volumes/外挂/cache/ghostane-t31a-cache/evidence/w4a16/coreml/71a35c73ac59c5d715d79322ac6fb45f46ad5ed42eb1b787235fb826a721b6d6/EmbeddingGemma2Text.mlmodelc validate_ms=237.573 compile_ms=0.000 load_ms=122.040 total_ms=1183.647 compile_calls=0 reason="manifest and artifact checksums verified (4 compiled files, 6 generated assets)"
ghost-ane-embed: compute plan: function=main ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000
ghost-ane-embed: gemma vision tower: state=unavailable available=no source=unavailable reason="no EmbeddingGemma2Vision.mlpackage or position_embeddings.f16 in model directory" modalities=[text] (text-only serving remains available; image requests are rejected with an explicit 501 diagnostic)
ghost-ane-embed: gemma audio tower: state=unavailable available=no source=unavailable reason="--ane-quant w4a16 currently serves the text trunk only; media towers are not prepared" (audio requests return HTTP 501; other modalities remain available where supported)
ghost-ane-embed: gemma raw conversion decision=cache-hit calls=0 conversion_ms=0.000 report=/Volumes/外挂/cache/ghostane-t31a-cache/evidence/w4a16/coreml/71a35c73ac59c5d715d79322ac6fb45f46ad5ed42eb1b787235fb826a721b6d6/conversion_report.json source_model_sha256=197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79 source_config_sha256=b8f1e9931b57fbc054acdb445c41765d55b0074c58d145fa82839941ad1b5bb3 source_tokenizer_sha256=4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4 weight_tensors=412 weight_elements=136784920 overflow=0 nonfinite=0 max_abs=87.5 ops=4784 blobs=642 model_bytes=611138 weight_bytes=69172416
ghost-ane-embed: gemma w4a16 quantization profile=w4a16 weight_precision=int4-per-output-channel-symmetric activation_precision=float16 op=constexpr_blockwise_shift_scale granularity=per-output-channel block_size=input_features axis=0 packing=two-signed-int4-per-byte-low-nibble-first scale_dtype=fp16 offset=omitted-implicit-zero source_tensors=218 source_elements=136708096 blocks=213760 blockwise_ops=241 packed_int4_payload_bytes=68354048 scale_bytes=427520 zero_blocks=0 clipped_values=0 max_abs_dequantization_error=0.767578125 rms_dequantization_error=0.0100344586
ghost-ane-embed: embedding engine ready: model=embeddinggemma-2 compute_units=cpuAndNeuralEngine profile=w4a16 bucket=64 tokens (/health 200 ok)
ghost-ane-embed: ane quant: requested_quant=w4a16 source_dtype=bf16-safetensors effective_profile=w4a16 profile=w4a16 weight_conversion=read-only-official-safetensors-to-coreml-w4a16-int4-per-output-channel-constexpr_blockwise_shift_scale-fp16-activation weight_precision=int4-per-output-channel-symmetric activation_precision=fp16 weight_quantization=constexpr_blockwise_shift_scale-int4-symmetric-per-output-channel
```

## 只读源一致性

- 采集前后官方模型目录逐文件（bytes/mtime_ns/sha256）一致：True；文件数：9；快照文件：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t31a-coreml-w4a16/docs/evidence/t31a-coreml-w4a16.source-before.json` / `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t31a-coreml-w4a16/docs/evidence/t31a-coreml-w4a16.source-after.json`。

## 汇总

- 检查项：1118；失败：0；all_passed=True。
- 未决/范围：当前工单仅官方高精度 safetensors 文本主干 64-token 桶、768/MRL 128/256/512/768；更长长度桶、媒体塔、WeMM、预构建包、GGUF/MLX/已量化源与 `--mmproj` 按设计显式拒绝（见 CLI 表）。
