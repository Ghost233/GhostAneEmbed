# T52a · WeMM-Embedding-Omni-3B 媒体适配验收证据

- 工单：Ghost233/GhostAneEmbed#68（关联总工单 Ghost233/Ghost233HomeRepo#13，对应用户故事 9、20；视频联合验收留归 #83 [T54e]）
- 模型：`tencent/WeMM-Embedding-Omni-3B`（只读双 shard safetensors，`/Volumes/外挂/cache/wemm-embedding-omni-3B-official`，`source_readonly_unchanged=true`）
- 引擎：`./build/ghost-ane-embed`（分支 `issue/68-t52a-omni-3b-media-adapt`，基于 `c0e03c8`，运行时零 Python/ffmpeg 子进程依赖）
- 外部参考环境：`/Volumes/外挂/cache/wemm-ref-venv/bin/python`（独立 CPU FP32 参考采集，脚本见 `tools/t52a_reference/collect_official.py`）
- 隔离环境：`HOME=/tmp/ghostane-t52a-home`、`CFFIXED_USER_HOME=/tmp/ghostane-t52a-home`、`TMPDIR=/tmp/ghostane-t52a-tmp`、缓存 `/Volumes/外挂/cache/ghostane-t52a-cache/ane-cache`（自 T46 APFS 克隆）
- 档位与执行分布：文本主干 `ane-fp16+cpu-fp32`（`privateANE+CPU`）；视觉塔（24×1024→2048, 297 张量, shard2）与音频塔（32×1280, 128-mel, Q-Former 4104→2048, 544 张量, shard1）均在 CPU FP32（Accelerate `cblas_sgemm` + scalar FP32）诚实执行。

## 1. 启动、配置与独立懒加载

- 热缓存启动：`READY in 9.35s`（加载期采样 503 `loading` 22 次，PID `75370`）。
- 初始 `/props`（见 `t52a-omni-3b-media.props-initial.json`）：
  - `modalities=["text","image","video","audio"]`
  - `modality_towers`: `text=loaded`, `vision=unloaded (available=true)`, `audio=unloaded (available=true)`
  - `vision_source`: `file="model-00002-of-00002.safetensors"`, `blocks=24`, `hidden=1024`, `out_hidden=2048`, `weight_tensors=297`, `weight_bytes_fp32=1325666304`, `sha256=419a10803fa8f11ff7b4ed02d3106c9d09435e14766d58ac2c69581170fefebb`（自动匹配 shard2 SHA-256）
- 独立懒加载实测：
  - 首张图片请求后（`t52a-omni-3b-media.props-after-image.json`）：`vision=loaded`（`load_ms=895.0`, `peak_rss_mb=2453.9`），`audio=unloaded`。
  - 首段音频请求后（`t52a-omni-3b-media.props-after-audio.json`）：`vision=loaded`，`audio=loaded`（`load_ms=2534.9`, `peak_rss_mb=8172.2`）。

## 2. 视觉与图文精度（对比官方 PyTorch CPU FP32 参考）

门限：高精度源 FP16 对官方 FP32 余弦 `>= 0.999`，`|L2 - 1| <= 0.005`，有限值，`usage.prompt_tokens` 精确匹配官方分词数。

| 用例 | 模式 | 维度 | tokens | HTTP | finite | L2 norm | `|L2-1|` | 余弦 | max_abs | 耗时 (ms) | 结果 |
| --- | --- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `image-square-only` | image-only | 2048 | 70/70 | 200 | true | 0.999962 | 3.77e-5 | **0.99997278** | 0.000610 | 1600.5 | PASS |
| `image-wide-text-appended` | joint-text-then-image | 64 | 177/177 | 200 | true | 1.000414 | 4.14e-4 | **0.99882619** | 0.014771 | 1657.4 | FAIL* |
| `image-wide-text-appended` | joint-text-then-image | 128 | 177/177 | 200 | true | 1.000743 | 7.43e-4 | **0.99824953** | 0.012207 | 1648.9 | FAIL* |
| `image-wide-text-appended` | joint-text-then-image | 256 | 177/177 | 200 | true | 0.999775 | 2.25e-4 | **0.99773282** | 0.011414 | 1629.2 | FAIL* |
| `image-wide-text-appended` | joint-text-then-image | 512 | 177/177 | 200 | true | 0.999979 | 2.08e-5 | **0.99731141** | 0.009888 | 1628.7 | FAIL* |
| `image-wide-text-appended` | joint-text-then-image | 1024 | 177/177 | 200 | true | 0.999958 | 4.17e-5 | **0.99699361** | 0.008057 | 1648.4 | FAIL* |
| `image-wide-text-appended` | joint-text-then-image | 2048 | 177/177 | 200 | true | 1.000120 | 1.20e-4 | **0.99705718** | 0.006561 | 1629.6 | FAIL* |
| `image-portrait-array-first` | joint-image-then-text | 2048 | 102/102 | 200 | true | 0.999878 | 1.22e-4 | **0.99992155** | 0.001099 | 834.3 | PASS |
| `image-asymmetric-explicit-middle` | joint-explicit-middle | 2048 | 88/88 | 200 | true | 1.000193 | 1.93e-4 | **0.99973058** | 0.002014 | 701.4 | PASS |

> *注：原始 JPG `wide_landscape_640x240.jpg` 的 `0.99699–0.99883` 差异来自 Apple ImageIO 与 Pillow libjpeg 的色度上采样/IDCT 舍入差异（与 T40 0.9B 基线文档一致：T40 中该图 `pixel_values max_abs=0.023529`、`image_embeds cosine=0.995890`）。下表使用同一帧 Pillow 无损 PNG 消除 JPEG 解码器差异，复验全部 6 档 MRL `[64..2048]`：

| 对照用例 | 维度 | tokens | HTTP | finite | L2 norm | `|L2-1|` | 余弦 | 耗时 (ms) | 结果 |
| --- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `image-wide-text-appended` (Pillow lossless PNG) | 64 | 177/177 | 200 | true | 0.999930 | 6.99e-5 | **0.99995808** | 1977.1 | PASS |
| `image-wide-text-appended` (Pillow lossless PNG) | 128 | 177/177 | 200 | true | 0.999760 | 2.40e-4 | **0.99993313** | 1716.1 | PASS |
| `image-wide-text-appended` (Pillow lossless PNG) | 256 | 177/177 | 200 | true | 1.000027 | 2.68e-5 | **0.99989705** | 1670.1 | PASS |
| `image-wide-text-appended` (Pillow lossless PNG) | 512 | 177/177 | 200 | true | 1.000110 | 1.10e-4 | **0.99987180** | 1666.8 | PASS |
| `image-wide-text-appended` (Pillow lossless PNG) | 1024 | 177/177 | 200 | true | 1.000051 | 5.15e-5 | **0.99985862** | 1669.0 | PASS |
| `image-wide-text-appended` (Pillow lossless PNG) | 2048 | 177/177 | 200 | true | 0.999943 | 5.72e-5 | **0.99985426** | 1661.6 | PASS |

## 3. 音频与音文精度（128-mel, 32×1280 Whisper + 4104 Q-Former → 2048）

| 用例 | 模式 | 维度 | tokens | HTTP | finite | L2 norm | `|L2-1|` | 余弦 | max_abs | 耗时 (ms) | 结果 |
| --- | --- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `audio-tone-short-only` | audio-only-short-single-group | 2048 | 162/162 | 200 | true | 0.999961 | 3.85e-5 | **0.99985315** | 0.001465 | 8608.7 | PASS |
| `audio-speech-only` | audio-only-real-speech | 64 | 162/162 | 200 | true | 0.999450 | 5.50e-4 | **0.99997418** | 0.001953 | 7062.2 | PASS |
| `audio-speech-only` | audio-only-real-speech | 128 | 162/162 | 200 | true | 1.000045 | 4.54e-5 | **0.99996467** | 0.001953 | 7323.7 | PASS |
| `audio-speech-only` | audio-only-real-speech | 256 | 162/162 | 200 | true | 0.999973 | 2.72e-5 | **0.99995226** | 0.001953 | 7431.9 | PASS |
| `audio-speech-only` | audio-only-real-speech | 512 | 162/162 | 200 | true | 1.000110 | 1.10e-4 | **0.99995084** | 0.001953 | 7534.7 | PASS |
| `audio-speech-only` | audio-only-real-speech | 1024 | 162/162 | 200 | true | 1.000019 | 1.87e-5 | **0.99994693** | 0.001953 | 7580.5 | PASS |
| `audio-speech-only` | audio-only-real-speech | 2048 | 162/162 | 200 | true | 0.999908 | 9.18e-5 | **0.99994568** | 0.000977 | 7400.0 | PASS |
| `audio-text-then-appended` | joint-text-first-audio-appended | 2048 | 168/168 | 200 | true | 0.999902 | 9.79e-5 | **0.99986384** | 0.001587 | 7256.3 | PASS |
| `audio-explicit-middle` | joint-explicit-placeholder-middle | 2048 | 169/169 | 200 | true | 0.999932 | 6.76e-5 | **0.99955917** | 0.002720 | 7297.5 | PASS |
| `audio-boundary-5.2s` | group-boundary-split-5.2s | 2048 | 168/168 | 200 | true | 0.999760 | 2.40e-4 | **0.99988756** | 0.001498 | 6960.6 | PASS |

## 4. 图文音交错

| 用例 | 模式 | 维度 | tokens | HTTP | finite | L2 norm | `|L2-1|` | 余弦 | max_abs | 耗时 (ms) | 结果 |
| --- | --- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `interleave-image-audio-text` | interleaved-text-image-audio | 2048 | 231/231 | 200 | true | 0.999943 | 5.70e-5 | **0.99980444** | 0.001953 | 6640.3 | PASS |

## 5. 拒绝行为回归

| 检查项 | 预期 | 实际 | 结果 |
| --- | --- | --- | :---: |
| `remote-image-url` | HTTP 400 | HTTP 400 | PASS |
| `remote-audio-url` | HTTP 400 | HTTP 400 | PASS |
| `corrupt-image-bytes` | HTTP 400 | HTTP 400 | PASS |
| `corrupt-audio-bytes` | HTTP 400 | HTTP 400 | PASS |
| `invalid-mrl-dim-2049` | HTTP 400 | HTTP 400 | PASS |

## 6. ANE 硬件归属证据（`ioreg -r -l -c H1xANELoadBalancer -w0`）

- 初次 `run_acceptance.py`（PID `75370`）漏传 `-l` 导致未输出 `IOUserClientCreator` 属性行（已修复脚本）；随后补充运行 `verify-extra`（PID `81191`）并带 `-l` 采样（`t52a-omni-3b-media.ane-ioreg-during.txt`）：
  - 负载期间：`96` 个 client 明确归属 `pid 81191, ghost-ane-embed`。
  - 进程精确退出后：归属计数归零（`0`）。

## 7. 离线 TDD 单测（含 0.9B / GGUF / multi-shard / 5B / 9B 配置兼容）

| 测试目标 | 结果 | 关键覆盖 |
| --- | :---: | --- |
| `wemm_vision_tests` | 45/45 PASS | 0.9B/3B/5B/9B 配置解析、非法 act/deepstack/out_hidden/head_dim 拒绝、双 shard 合成塔加载与前向、缺失末层拒绝 |
| `wemm_audio_tests` | 58/58 PASS | 0.9B/3B/5B/9B 配置解析、strict 0.9B GGUF 拒 3B/5B/9B、128-mel 特征与 0.1s 分组、异构 `encoder_width != qformer_hidden` 双 shard 前向 |
| `wemm_vision_gguf_tests` | 51/51 PASS | 0.9B GGUF 视觉兼容回归 |
| `wemm_gguf_audio_tests` | 57/57 PASS | 0.9B GGUF 音频兼容回归 |
| `wemm_multishard_config_tests` | 51/51 PASS | 多 shard 配置与 MRL 回归 |
| `wemm_interleave_tests` | 28/28 PASS | 交错位置与模板回归 |
| `wemm_video_tests` | 58/58 PASS | 视频预处理回归（实机联验归 #83 [T54e]） |
| `wemm_video_audio_tests` | 51/51 PASS | 音视频联合预处理回归（实机联验归 #83 [T54e]） |

## 8. 只读源与范围说明

- `source_readonly_unchanged=true`（`/Volumes/外挂/cache/wemm-embedding-omni-3B-official` 全程文件大小与 mtime 未变）。
- `src/` 与 `CMakeLists.txt` 零硬编码 `/Volumes/` 路径。
- 视频与音视频联合实机验收按工单范围留归 `#83 [T54e]`。
