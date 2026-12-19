# T54c2 Gemma MLX 多塔导入证据（真实服务，零 Python 原生转换与运行）

> **结论**：`COLLECTOR_EXIT:0` / `ALL_PASSED=True`。3 个正式只读 MLX 多塔源（`all-affine-4bit-g64`、`per-tower-mixed`、`media-high-precision`）冷/热启动、配置变体同缓存失效、显式配套 Core ML 媒体包（`--mmproj`）、2 个缺整塔诚实降级（HTTP 501 + 文本/可用模态恢复）以及 5 类异常拒绝全部通过；7/7 定向纯单元测试通过（`1.78 s`）。采集结束核实 `ZERO_ANE_PROCS`，无残留 `ghost-ane-embed` 进程。

## 1. 输入、版本、环境与只读性

- **Issue / 分支**：`GhostAneEmbed#81`（父项 `Ghost233/Ghost233HomeRepo#13`），分支 `issue/81-t54c2-gemma-mlx-multitower`（基线 `33ad276`）。
- **被测二进制**：`build/ghost-ane-embed`（`RelWithDebInfo`）
  - SHA-256：`747f2535ef8ce6f52c590a7c44ba7b94054118c48b2158dfcf52faf224df2237`
- **主机与系统**：macOS `27.2.1`（`26B131`），`arm64`，`Apple M5 Pro`，`64 GiB` 内存；ANE 节点 `H11ANEIn`（`AppleH16ANEInterface`，`ane,t8132exclave`，`h17`，`16` cores，`FirmwareLoaded=Yes`，见 `docs/evidence/t54c2-gemma-mlx-multitower.ane-ioreg-H11ANEIn.txt`）。
- **官方基线**：`google/embeddinggemma-2`（revision `f9972ac22e696a105c482202646979e33e4b5a1e`，Apache-2.0）：
  - `config.json`: `b8f1e9931b57fbc054acdb445c41765d55b0074c58d145fa82839941ad1b5bb3`
  - `model.safetensors`: `197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79`
  - `tokenizer.json`: `4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4`
- **多塔模块清单**（由规范 tensor 列表推导，共 468 个可量化 2-D 权重模块）：文本 `219` + 视觉 `114` + 音频 `135`。
- **仓库外只读 MLX 源清单**（`/Volumes/外挂/cache/gemma-mlx-media/manifest.json`，SHA-256 `284a14ee13f971af61c76480c789f3979bbcee58519a753ef044bb47888f34d9`，全部目录 `chmod 555` / 文件 `444`）：

| 源名称 | `config.json` (bytes / SHA-256 前 16) | `model.safetensors` (bytes / SHA-256 前 16) | 文本塔 | 视觉塔 | 音频塔 |
| --- | --- | --- | --- | --- | --- |
| `all-affine-4bit-g64` | `4628` / `eec3b5c26786a22d` | `442098135` / `c9c23d63c7368338` | `mlx-affine-4bit-g64` (219q) | `mlx-affine-4bit-g64` (114q / 0hp) | `mlx-affine-4bit-g64` (135q / 0hp) |
| `per-tower-mixed` | `69870` / `7794930c305c6937` | `518041905` / `3f9328248e034585` | `mlx-affine-4bit-g64` (219q) | `mlx-affine-8bit-g32` (114q / 0hp) | `mlx-affine-4bit-g128` (135q / 0hp) |
| `media-high-precision` | `4628` / `eec3b5c26786a22d` | `1099512062` / `a0f17bb9a51e4770` | `mlx-affine-4bit-g64` (219q) | `mlx-bf16` (0q / 114hp) | `mlx-bf16` (0q / 135hp) |

- **共用 `tokenizer.json`**：`32170510` bytes，`4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4`。
- **外部配套与纯文本源**：
  - 显式配套媒体包：`--mmproj /Volumes/外挂/cache/gemma-gguf-media/both`（含 `EmbeddingGemma2Vision.mlpackage` + `position_embeddings.f16` + `EmbeddingGemma2Audio.mlpackage`）。
  - 纯文本 MLX 源：`/Volumes/外挂/cache/gemma-mlx-affine/uniform-4bit-g64`。
- **独立同源参考**（外部 PyTorch/transformers FP32 CPU 加载官方模型并替换每个 MLX affine 量化权重为 `q * scale + bias`，高精度 BF16 权重保持不变；脚本 `tools/t54c2_reference/generate_reference.py`，每源重新加载官方模型防止状态串扰）：
  - `all-affine-4bit-g64`: `468` 模块反量化（`text 219 + vision 114 + audio 135`），SHA-256 `8c722dbb70c05d17060f51486168e7d63311ecc1c1873d6800b7e8250bd55f5b`（副本 `docs/evidence/t54c2-gemma-mlx-multitower.reference.all-affine-4bit-g64.json`）。
  - `per-tower-mixed`: `468` 模块反量化（`text|4|64: 219, vision|8|32: 114, audio|4|128: 135`），SHA-256 `e3aec1413921d1df6dea536271d7a0c993feffd217eb731b989be5a52c30ae05`（副本 `docs/evidence/t54c2-gemma-mlx-multitower.reference.per-tower-mixed.json`）。
  - `media-high-precision`: `219` 模块反量化（`text|4|64: 219`，视觉/音频 BF16），SHA-256 `d5a7594a4615066bcae0a1bad62f1873a80098eed48c6218adbf90460250a7be`（副本 `docs/evidence/t54c2-gemma-mlx-multitower.reference.media-high-precision.json`）。
- **验收口径**（沿用 T17）：门禁为同源 CPU FP32 反量化参考余弦 `>= 0.995`、长度 `768`、有限值、`L2` 归一化误差 `<= 1e-5`（含 MRL `256`）；与官方高精 BF16 参考的对比（`official_comparison`）仅作记录，不作为量化文本塔的阻断门禁。
- **隔离运行环境**：`HOME=/tmp/ghostane-t54c2-home`、`CFFIXED_USER_HOME=/tmp/ghostane-t54c2-home`、`TMPDIR=/tmp/ghostane-t54c2-tmp`、`--cache-dir /Volumes/外挂/cache/ghostane-t54c2-cache/*`。运行期零 Python、无子进程依赖；机器可读完整结果见 `docs/evidence/t54c2-gemma-mlx-multitower.json`（`generated_at: 2026-12-19T14:22:07+0800`）。

## 2. 适用边界、元数据与缓存指纹

| 场景 | `modalities` | `effective_profile` / `compute_units` | `mrl_dimensions` | `length_buckets` | `weight_source_files` | `weight_source_sha256` (前 16) | `index_signature` (前 16) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `all-affine-4bit-g64` | `text,image,video,audio` | `fp16` / `cpuAndNeuralEngine` | `128,256,512,768` | `embed_64` (按需懒加载 `embed_512`) | `9` | `122589403f9f0d9e` | `7f25c7918c4d7e49` |
| `per-tower-mixed` | `text,image,video,audio` | `fp16` / `cpuAndNeuralEngine` | `128,256,512,768` | `embed_64` (按需懒加载 `embed_512`) | `9` | `1ad85cf79e33356f` | `711663ad48f4e099` |
| `media-high-precision` | `text,image,video,audio` | `fp16` / `cpuAndNeuralEngine` | `128,256,512,768` | `embed_64` (按需懒加载 `embed_512`) | `9` | `0d5ac5cb348e8a03` | `dda747cdc1c1795f` |
| `companion-explicit` | `text,image,video,audio` | `fp16` / `cpuAndNeuralEngine` | `128,256,512,768` | `embed_64` (按需懒加载 `embed_512`) | `12` | `db4579a240d1112f` | `662fda23208d159c` |
| `vision-only-mlx` | `text,image,video` | `fp16` / `cpuAndNeuralEngine` | `128,256,512,768` | `embed_64` (按需懒加载 `embed_512`) | 含 vision，无 audio | — | — |
| `audio-only-mlx` | `text,audio` | `fp16` / `cpuAndNeuralEngine` | `128,256,512,768` | `embed_64` (按需懒加载 `embed_512`) | 含 audio，无 vision | — | — |

- 请求格式：`POST /v1/embeddings`（图文/音文结构化 `input` 含 `image`/`audio` 路径与可选 `text`/占位符、可选 `dimensions: 256`）。
- 三个正式源的 `/props.media_sources` 均准确报告 `source="mlx-native"`、`source_dtype`、`quantized_modules`、`high_precision_modules`、`function`（`vision_280` / `audio_512`）。
- 显式配套包的 `/props.media_sources` 报告 `source="explicit"`，且 `weight_source_files` 绑定 `media/vision/*`、`media/audio/*` 及 `media/vision/position_embeddings.f16`（共 12 项摘要）。
- 原生转换均 `overflow=0 nonfinite=0`；视觉 `ops=5028 blobs=200 model_bytes=629135 weight_bytes=304078272 max_abs=85.5 position_table_bytes=3145728`；音频 `ops=3069 blobs=277 model_bytes=372673 weight_bytes=586417088`；文本 `embed_64` `weight_tensors=412 ops=4784 blobs=401 model_bytes=585647 weight_bytes=273791616 max_abs=87.5`。

## 3. 正式源逐项对照（冷/热一致，同源 CPU FP32 反量化参考）

### 3.1 `all-affine-4bit-g64`（冷启动 `health_ms=31766.5`；热重启 `health_ms=26909.23`；`max_abs_cold_warm_diff=0.0`；只读源未变）

| Case ID | tokens | L2 norm | 余弦（同源参考，门禁 `>=0.995`） | `max_abs_diff` | 官方 BF16 参考余弦（仅记录） | MRL 256（余弦 / norm / ms） | 冷启动耗时 ms | 热重启耗时 ms | 判定 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `vision:image-png-gradient-only` | 260 | 0.999999996 | `0.999988160` | 0.000602998 | `0.987004106` | — | 64183.787（含懒加载） | 67448.687（含懒加载） | PASS |
| `vision:image-text-jpeg-landscape` | 280 | 0.999999999 | `0.999897244` | 0.001970754 | `0.983752215` | `0.999918541` / `1.000000004` / `414.652` | 434.058 | 446.843 | PASS |
| `vision:image-text-jpeg-explicit-placeholder` | 280 | 0.999999999 | `0.999850923` | 0.001986839 | `0.976801074` | — | 414.193 | 421.620 | PASS |
| `audio:audio-tone440-only` | 24 | 0.999999998 | `0.999982330` | 0.000688951 | `0.974474500` | — | 44191.745（含懒加载） | 29801.156（含懒加载） | PASS |
| `audio:audio-tone1k-text` | 54 | 1.000000002 | `0.999919753` | 0.001509808 | `0.985701521` | `0.999936911` / `1.000000012` / `60.586` | 62.123 | 62.481 | PASS |
| `audio:audio-speech-text` | 80 | 0.999999999 | `0.999997320` | 0.000289930 | `0.989552504` | — | 100.894 | 103.847 | PASS |

### 3.2 `per-tower-mixed`（冷启动 `health_ms=37897.99`；热重启 `health_ms=28353.77`；`max_abs_cold_warm_diff=0.0`；只读源未变）

| Case ID | tokens | L2 norm | 余弦（同源参考，门禁 `>=0.995`） | `max_abs_diff` | 官方 BF16 参考余弦（仅记录） | MRL 256（余弦 / norm / ms） | 冷启动耗时 ms | 热重启耗时 ms | 判定 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `vision:image-png-gradient-only` | 260 | 1.000000005 | `0.999983173` | 0.000702702 | `0.990673204` | — | 78547.950（含懒加载） | 97491.326（含懒加载） | PASS |
| `vision:image-text-jpeg-landscape` | 280 | 1.000000009 | `0.999862373` | 0.001906126 | `0.985093272` | `0.999878955` / `1.000000001` / `419.939` | 457.316 | 551.764 | PASS |
| `vision:image-text-jpeg-explicit-placeholder` | 280 | 1.000000003 | `0.999859367` | 0.002359271 | `0.980437693` | — | 415.620 | 424.917 | PASS |
| `audio:audio-tone440-only` | 24 | 0.999999995 | `0.999961040` | 0.001163045 | `0.970193022` | — | 35033.362（含懒加载） | 50437.199（含懒加载） | PASS |
| `audio:audio-tone1k-text` | 54 | 1.000000005 | `0.999849810` | 0.002313390 | `0.983865332` | `0.999870046` / `1.000000000` / `62.278` | 68.630 | 81.191 | PASS |
| `audio:audio-speech-text` | 80 | 0.999999995 | `0.999997555` | 0.000299443 | `0.989578752` | — | 105.211 | 150.166 | PASS |

### 3.3 `media-high-precision`（冷启动 `health_ms=38284.38`；热重启 `health_ms=30627.86`；`max_abs_cold_warm_diff=0.0`；只读源未变）

| Case ID | tokens | L2 norm | 余弦（同源参考，门禁 `>=0.995`） | `max_abs_diff` | 官方 BF16 参考余弦（仅记录） | MRL 256（余弦 / norm / ms） | 冷启动耗时 ms | 热重启耗时 ms | 判定 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `vision:image-png-gradient-only` | 260 | 1.000000008 | `0.999989626` | 0.000574394 | `0.990632602` | — | 70842.681（含懒加载） | 68874.852（含懒加载） | PASS |
| `vision:image-text-jpeg-landscape` | 280 | 1.000000004 | `0.999846658` | 0.001914956 | `0.985067442` | `0.999863918` / `0.999999998` / `420.358` | 505.265 | 452.855 | PASS |
| `vision:image-text-jpeg-explicit-placeholder` | 280 | 1.000000002 | `0.999844598` | 0.002958976 | `0.980433323` | — | 416.098 | 418.337 | PASS |
| `audio:audio-tone440-only` | 24 | 0.999999997 | `0.999980299` | 0.000771411 | `0.974200594` | — | 34041.872（含懒加载） | 29253.616（含懒加载） | PASS |
| `audio:audio-tone1k-text` | 54 | 1.000000001 | `0.999914995` | 0.001773417 | `0.986417193` | `0.999925876` / `0.999999997` / `60.415` | 62.641 | 61.057 | PASS |
| `audio:audio-speech-text` | 80 | 1.000000003 | `0.999997714` | 0.000223123 | `0.989823560` | — | 103.376 | 96.619 | PASS |

> **跨源验证（避免串扰）**：3 份同源参考两两不同，例如 `audio:audio-tone440-only` 参考向量 `cos(per-tower-mixed, media-high-precision)=0.993259`、`cos(all-affine, media-high-precision)=0.996168`；而引擎输出与各自同源参考均 `>=0.999844`。

## 4. 转换 / 编译耗时、稳态延迟、计算计划与 ANE 实证

### 4.1 准备与缓存阶段（冷启动 vs 热重启）

| 源 | 塔 | 冷 `conversion_ms` | 冷 `compile_ms` | 冷 `load_ms` | 热 `decision` / `compile_calls` | 热 `validate_ms` / `load_ms` |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `all-affine-4bit-g64` | `embed_64` | 2406.951 | 659.962 | 11048.345 | `hit` / `0` (`cache-hit`, `calls=0`) | `436.117` / `11398.042` |
| `all-affine-4bit-g64` | `vision_280` | 2163.807 | 537.995 | 22323.312 | `hit` / `0` (`cache-hit`, `calls=0`) | `159.072` / `21203.777` |
| `all-affine-4bit-g64` | `audio_512` | 3008.917 | 609.235 | 23330.261 | `hit` / `0` (`cache-hit`, `calls=0`) | `449.570` / `13418.150` |
| `all-affine-4bit-g64` | `embed_512` (懒加载) | — | `compile_calls=1` | 18956.220 | `compile_calls=0` | `20490.745` |
| `per-tower-mixed` | `embed_64` | 3038.483 | 578.036 | 16900.766 | `hit` / `0` | `489.150` / `12160.996` |
| `per-tower-mixed` | `vision_280` | 2396.667 | 561.647 | 22286.810 | `hit` / `0` | `229.118` / `24696.523` |
| `per-tower-mixed` | `audio_512` | 4036.470 | 616.363 | 12620.973 | `hit` / `0` | `403.655` / `31655.862` |
| `media-high-precision` | `embed_64` | 3820.528 | 553.625 | 13430.276 | `hit` / `0` | `787.971` / `12578.189` |
| `media-high-precision` | `vision_280` | 2764.811 | 761.833 | 21473.824 | `hit` / `0` | `295.862` / `23161.491` |
| `media-high-precision` | `audio_512` | 4233.617 | 647.921 | 12944.672 | `hit` / `0` | `397.223` / `13693.015` |

### 4.2 稳态请求延迟（每项 8 样本）与 RSS

| 源 | 模态 | min ms | p50 ms | p95 ms | max ms | mean ms | 有效吞吐 req/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `all-affine-4bit-g64` | vision | 412.504 | 414.172 | 446.979 | 446.979 | 418.118 | 2.392 |
| `all-affine-4bit-g64` | audio | 60.944 | 61.541 | 67.645 | 67.645 | 62.369 | 16.034 |
| `per-tower-mixed` | vision | 417.513 | 421.082 | 535.483 | 535.483 | 437.903 | 2.284 |
| `per-tower-mixed` | audio | 61.821 | 64.970 | 76.459 | 76.459 | 66.224 | 15.100 |
| `media-high-precision` | vision | 412.778 | 416.640 | 583.058 | 583.058 | 436.744 | 2.290 |
| `media-high-precision` | audio | 60.630 | 61.956 | 66.386 | 66.386 | 62.957 | 15.884 |

- `peak_rss_mib_observed` 在本次采集 JSON 中记录为 `null`（`ps -o rss=` 未返回有效值，不填估算值）。

### 4.3 计算计划与运行期 `ioreg` ANE 实证（所有正例源一致）

- `embed_64`: `ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000`
- `vision_280`: `ops=2514; neural_engine ops=2283 weight=1.000000; unassigned ops=231 weight=0.000000`
- `audio_512`: `ops=3069; cpu ops=26 weight=0.027487; neural_engine ops=2414 weight=0.972448; unassigned ops=629 weight=0.000000`
- 运行期 `H1xANELoadBalancer` 采样：`all-affine-4bit-g64`、`per-tower-mixed`、`media-high-precision` 各自 **12/12 样本命中** `IOUserClientCreator = "pid <N>, ghost-ane-embed"`（`H1xANELoadBalancerDirectPathClient`，原始采样见 `docs/evidence/t54c2-gemma-mlx-multitower.ane-ioreg-during.txt`，例如 `pid 99983, ghost-ane-embed`）。

## 5. 配置变体失效与显式配套媒体包

- **配置变体同缓存失效（`config_variant`，`PASS`）**：
  - 输入：克隆 `all-affine-4bit-g64`（共用同一 `--cache-dir`），仅在 `config.json` 与 `quantization_config` 增加一条等价于默认规则的显式覆盖 `vision_tower.patch_embedder.input_proj = {group_size:64, bits:4, mode:"affine"}`（`source_config_sha256`: `eec3b5c2...` -> `f0d4e9bd0ea837a067af23f0ba51a74010c9874b5774316ef43c60a143db8dec`）。
  - 实际：视觉/音频**均重新生成**且无 `cache-hit`（视觉 `raw_source_fingerprint`: `765423f1...` -> `8c1da4b3...`, `conversion_ms=1699.206`；音频生成键 `83424ff3...` -> `590c9d20...`, `conversion_ms=2918.961`）；`health_ms=29589.71`，6 例与冷启动向量 `max_abs_vs_cold=0.0`，只读源未变。
- **显式配套媒体包（`companion_explicit`，`PASS`）**：
  - 输入：纯文本 MLX 源 `uniform-4bit-g64` + `--mmproj /Volumes/外挂/cache/gemma-gguf-media/both`。
  - 实际：`health_ms=30292.46`；`/props.modalities=["text","image","video","audio"]`，`media_sources.{vision,audio}.source="explicit"`，`weight_source_files` 增至 12 项；视觉编译缓存键为 `f0e38578f14a42c32cb90c3508925bc5d5ece5faac03d90426d1a1cf80549eda`——与 `media-high-precision` 原生生成的 BF16 视觉包**完全一致**；6 例余弦与 `media-high-precision` 一致（`0.999844598`–`0.999997714`），两侧只读目录未变。

## 6. 缺整塔诚实降级（HTTP 501 + 恢复）

| 源 | `modalities` | 缺失塔 `media_sources` | 缺失模态请求 HTTP | 文本恢复 HTTP | 可用模态首请/拒绝后恢复余弦 | 只读源未变 | 判定 |
| --- | --- | --- | ---: | ---: | --- | --- | --- |
| `vision-only-mlx` | `text,image,video` | `audio.available=false, source=unavailable` | `501`（明确音频缺失提示） | `200` | `0.999897244` / `0.999897244`（426.648 ms） | `true` | PASS |
| `audio-only-mlx` | `text,audio` | `vision.available=false, source=unavailable` | `501`（明确视觉缺失提示） | `200` | `0.999919753` / `0.999919753`（61.487 ms） | `true` | PASS |

## 7. 异常输入拒绝（全部在 `/health` 就绪前非零退出）

| 拒绝场景 | 退出码 | 就绪前退出 | 关键诊断（日志原文摘录） | 判定 |
| --- | ---: | --- | --- | --- |
| `partial-vision-mlx` | `1` | `true` | `invalid EmbeddingGemma 2 MLX vision source: MLX affine module 'vision_tower.patch_embedder.input_proj' is missing tensor 'vision_tower.patch_embedder.input_proj.biases' (biases required for bits=4, group_size=64)` | PASS |
| `partial-audio-mlx` | `1` | `true` | `invalid EmbeddingGemma 2 MLX audio source: MLX affine module 'audio_tower.layers.0.self_attn.q_proj.linear' is missing tensor 'audio_tower.layers.0.self_attn.q_proj.linear.biases' (biases required for bits=4, group_size=64)` | PASS |
| `mismatch-override-mlx` | `1` | `true` | `invalid EmbeddingGemma 2 MLX vision source: MLX affine module 'vision_tower.encoder.layers.0.self_attn.q_proj.linear'' is not quantized by config.quantization but model.safetensors contains tensor 'vision_tower.encoder.layers.0.self_attn.q_proj.linear.scales'` | PASS |
| `corrupt-vision-scales-mlx` | `1` | `true` | `invalid EmbeddingGemma 2 MLX vision source: MLX affine tensor 'vision_tower.encoder.layers.0.self_attn.q_proj.linear.scales' contains non-finite value(s)` | PASS |
| `mismatched-companion-audio` | `1` | `true` | `--mmproj audio package is invalid: audio package '.../EmbeddingGemma2Audio.mlpackage' model.mlmodel does not declare the audio_512 function (wrong or corrupted companion media package; expected EmbeddingGemma2Audio.mlpackage)` | PASS |

## 8. 定向纯单元测试与可重放命令

```bash
ctest --test-dir build --output-on-failure -R '^(gemma_mlx_media|gemma_mlx_converter|gemma_vision_converter|gemma_converter|model_metadata|gemma_cache|gemma_audio)$'
```

结果：**7/7 Passed（`1.78 sec`）**：`model_metadata` (`0.02s`)、`gemma_converter` (`0.07s`)、`gemma_mlx_converter` (`0.03s`)、`gemma_mlx_media` (`0.03s`)、`gemma_vision_converter` (`1.32s`)、`gemma_audio` (`0.23s`)、`gemma_cache` (`0.07s`)。

完整真实引擎证据重放命令（外部目录与参考生成详见 `tools/t54c2_reference/README.md`）：

```bash
HOME=/tmp/ghostane-t54c2-home CFFIXED_USER_HOME=/tmp/ghostane-t54c2-home TMPDIR=/tmp/ghostane-t54c2-tmp \
  /Volumes/外挂/cache/gemma-ref-venv/bin/python tools/t54c2_reference/collect_evidence.py \
  --exe build/ghost-ane-embed \
  --sources-dir /Volumes/外挂/cache/gemma-mlx-media \
  --references-dir /Volumes/外挂/cache/gemma-mlx-media-references \
  --official-companion-media-dir /Volumes/外挂/cache/gemma-gguf-media/both \
  --text-only-mlx-source /Volumes/外挂/cache/gemma-mlx-affine/uniform-4bit-g64 \
  --work-root /Volumes/外挂/cache/ghostane-t54c2-cache \
  --evidence-dir docs/evidence \
  --home /tmp/ghostane-t54c2-home \
  --tmpdir /tmp/ghostane-t54c2-tmp
```

## 9. 已知细节与未决边界

- `collect_evidence.py` 中 `models_has_source_dtype` 为 `false`，系采集脚本对 `json.dumps(models)` 使用了无空格子串 `'"source_dtype":"...'` 匹配所致；`/props` 与 JSON 记录中的 `source_dtype` / `media_sources` 均准确。
- `peak_rss_mib_observed` 本次采集记录为 `null`（未采集到有效 RSS 数值）；后续如需 RSS 指标需单独采样。
- `mismatch-override-mlx` 报错字符串末尾含既有双引号排版（`linear''`），来自 `gemma_mlx_converter.cpp` 原有诊断模板，不影响拒绝语义。
- 本分支上 GGUF 路径仍为纯文本（`T54c1` 在独立未合并工作树中）；MXFP/NVFP4 媒体塔已由 `gemma_mlx_media` 纯单测覆盖共享解码器路径，本轮真实引擎端到端实测聚焦于 affine 均匀/分塔混合/高精度三类源及显式配套包。
- 采集后核实 `pgrep -fl 'ghost-ane-embed|collect_evidence'` 返回空（`ZERO_ANE_PROCS`），独占 ANE 窗口已释放。
