# T52b · WeMM-Embedding-Omni-5B 媒体适配验收证据

- 工单：Ghost233/GhostAneEmbed#69（关联总工单 Ghost233/Ghost233HomeRepo#13，用户故事 9、20；视频联验按工单说明留归 T54f）
- 模型：`tencent/WeMM-Embedding-Omni-5B`（只读 3-shard safetensors，`/Volumes/外挂/cache/wemm-embedding-omni-5B-official`，`source_readonly_unchanged=true`）
- 主机与系统：Apple Silicon arm64，`macOS-27.2.1-arm64`（最终实测记录见 `t52b-omni-5b-media.json` host 字段）
- 引擎：`./build/ghost-ane-embed`（`ghost-ane-embed 0.1.0`，分支 `issue/69-t52b-omni-5b-media`，基于 `ccd9ccf`；运行时零 Python/ffmpeg 子进程依赖）
- 外部参考环境：`/Volumes/外挂/cache/wemm-ref-venv/bin/python`（Python 3.12.15 / PyTorch 2.14.1 / Transformers 5.11.0 / NumPy 2.5.3；独立 CPU FP32 采集，脚本 `tools/t52b_reference/collect_official.py`）
- 隔离环境：`HOME=CFFIXED_USER_HOME=/Volumes/外挂/cache/ghostane-t52b-cache/home`、`TMPDIR=/Volumes/外挂/cache/ghostane-t52b-cache/tmp`、缓存 `--cache-dir /Volumes/外挂/cache/ghostane-t52b-cache/ane-cache`
- 最终实测：`run_acceptance.py` exit code `0`，`all_pass=true`，`geometry_all_pass=true`，`source_readonly_unchanged=true`，PID `27894` 精确退出，`after_pid_clients=0`。

## 1. 输入版本、配置与几何核对（按配置复用 T52a 视觉/音频塔）

| 项目 | 实测/配置值 |
| --- | --- |
| 文本主干 | `hidden_size=2560`, 32 层（24 GDN + 8 full attention）, `function=wemm_ane_32l_h2560_64`, `profile=ane-fp16+cpu-fp32`, `compute_units=privateANE+CPU`, 116 ANE kernels + CPU FP32 辅助 |
| 池化/MRL | `pooling=last`, `pooling_normalization=bf16_prefix`, `output_dimensions=2560`, `mrl_dimensions=[64,128,256,512,1024,2560]`, `context_length=32768` |
| 视觉塔（shard3 `model-00003-of-00003.safetensors`） | Qwen3.5 ViT：`depth=24`, `hidden_size=1024`, `num_heads=16`, `intermediate_size=4096`, `out_hidden_size=2560`, patch 16 / temporal 2 / merge 2, `num_position_embeddings=2304`, `hidden_act=gelu_pytorch_tanh`; merger 4096→4096→2560；297 tensors，FP32 1,334,056,960 bytes；CPU FP32（Accelerate `cblas_sgemm` + scalar FP32） |
| 音频塔（shard1 `model-00001-of-00003.safetensors`） | Whisper encoder `encoder_layers=32`, `d_model=1280`, `heads=20`, `ffn=5120`, `num_mel_bins=128`, `max_source_positions=1500`; `second_per_window=second_stride=0.1` → 5-frame window，**300 tokens/chunk**；2-layer Q-Former `hidden_size=4104`, `encoder_width=1280`, `heads=12`, `intermediate=12288`, `out_hidden_size=2560`; `audio_proj` 4104→2560；544 tensors；CPU FP32 |
| 视觉 source 报告 | `vision_source`: `blocks=24`, `hidden=1024`, `out_hidden=2560`, `weight_tensors=297`, `sha256=d661e0478f103b8f901dad3e4e05b1ee038fd575ab16d25c218aa27d4d8fd7ca`, `profile=cpu-fp32` |
| 音频启动报告 | `whisper_layers=32`, `qformer_layers=2`, `hidden=1280`, `out_hidden=2560`, `weight_tensors=544`, 首次请求 `windows=300`, `audio_tokens=300`, `mel_frames=3000` |
| `config.json` SHA-256 | `deed51f57083845b5a66ded30cc2cc7d50702e9246dd2a3c92bc951c51b6ff65` |
| `preprocessor_config.json` / `processor_config.json` SHA-256 | `27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516` / `d02a1468d5431efc819c7a081e1ba912eecb0edcf4d2de8897c0e79aae59b135` |
| `tokenizer.json` / `tokenizer_config.json` SHA-256 | `9f42668a40f4f3e71cbd14654cc87c86d10a22181188399bbc75bc878799fabe` / `1fc5c245a8105b366e6bb103d448e462fda0e1177405f02678aa0c7b3f1dbeb3` |
| `model.safetensors.index.json` SHA-256 | `9a95fa3849c4fb50787a8f6391c8379a48ceee32a0cc7f74a2bacb5982ed5d7c` |
| 三个 shard SHA-256 | shard1 `c1ce19d8eaa1fc200c118e5119a23b2bb931735fcafa041d49cd6aa8221ebf3b`; shard2 `8b5bdfcfdd84ebc6b38a6454cf7204a02cd830c3159591e1e4ff555f4b26cbf5`; shard3 `d661e0478f103b8f901dad3e4e05b1ee038fd575ab16d25c218aa27d4d8fd7ca` |
| 聚合来源 / 索引签名 | `weight_source_sha256=1d4c803a6109544a16e8bebf0a11a85017eb683b91a59073781abc7d6fd6cdea`; `index_signature_preimage` 与 T47 一致，2560 维签名 `2f6fe29e8cc19851e6ea5ebb6f85263dfff88473a2f394c7d946f745116343e9` |
| 分辨率/预处理核对 | 官方 PyTorch processor 与本机路径对同一 PNG 夹具生成相同 grid：square 96×96→grid `[1,16,16]`/64 tokens；wide 640×240→`[1,16,40]`/160；portrait 180×480→`[1,30,12]`/90；asymmetric 333×197→`[1,14,22]`/77；large wide 1024×448→`[1,28,64]`/448。输入图像预处理配置与 3B 官方文件逐字节一致。 |

几何断言（`geometry_checks`，15 项全 true）：vision ready blocks=24 / tensors=297，`props.vision_source` hidden=1024 / out_hidden=2560 / tensors=297；audio startup out_hidden=2560 / whisper=32 / qformer=2 / tensors=544，audio ready whisper=32 / qformer=2 / tensors=544，首次音频请求 windows=300 / audio_tokens=300 / mel_frames=3000。

## 2. 启动、缓存与独立懒加载

- 最终轮（暖缓存）：`READY in 30.71s`（加载期 `/health` 503 采样 76 次，PID `27894`）；服务日志 `cache_hit=true`, `cache_status=hit`, `total_prepare_ms=30541.7`, `tokenizer_load_ms=262.1`, `weight_prepare_ms=7432.8`, `ane_compile_ms=20993.6`, `ane_load_ms=619.2`, 准备阶段 `peak_rss_mb=2211.4`。
- 冷启动记录（保留于旧/归档日志）：`t52b-omni-5b-media.baseline-failure.log` 首轮冷缓存 `READY in 39.07s`（PID `44838`）；清理隔离缓存后的修正脚本冷启 `READY in 36.19s`（PID `51346`，日志归档在 `/Volumes/外挂/cache/ghostane-t52b-cache/evidence/acceptance-run-final.log`）。
- 初始 `/props`（`t52b-omni-5b-media.props-initial.json`）：`modalities=[text,image,video,audio]`，`modality_towers`: `text=loaded`, `vision=unloaded (available=true)`, `audio=unloaded (available=true)`，`output_dimensions=2560`, `mrl_dimensions=[64,128,256,512,1024,2560]`。
- 首张图片请求后（`props-after-image.json`）：`vision=loaded`, `audio=unloaded`；`wemm vision tower ready`: `load_ms=1133.3`, `peak_rss_mb=3866.5`。
- 首段音频请求后（`props-after-audio.json`）：`vision=loaded`, `audio=loaded`；`wemm audio tower ready`: `load_ms=5758.9`, `peak_rss_mb=6310.2`。

## 3. 视觉与图文精度（对比官方 PyTorch CPU FP32 参考）

门限：高精度源 FP16 对官方 FP32 余弦 `>= 0.999`，`|L2-1| <= 0.005`，有限值，`usage.prompt_tokens` 精确匹配官方分词数。主门禁使用 Pillow 无损 PNG 夹具。

| 用例 | 模式 | 维度 | tokens(实测/参考) | HTTP | finite | L2 norm | `|L2-1|` | 余弦 | max_abs | 耗时 (ms) | 结果 |
| --- | --- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `image-square-only` | image-only | 2560 | 70/70 | 200 | true | 1.000256 | 0.000256 | **0.99996653** | 0.000977 | 2857.4 | PASS |
| `image-wide-text-appended` | joint-text-then-image | 64 | 177/177 | 200 | true | 0.998938 | 0.001062 | **0.99991235** | 0.003906 | 2882.7 | PASS |
| `image-wide-text-appended` | joint-text-then-image | 128 | 177/177 | 200 | true | 1.000520 | 0.000520 | **0.99988768** | 0.003906 | 2932.2 | PASS |
| `image-wide-text-appended` | joint-text-then-image | 256 | 177/177 | 200 | true | 0.999996 | 0.000004 | **0.99986643** | 0.002930 | 3323.5 | PASS |
| `image-wide-text-appended` | joint-text-then-image | 512 | 177/177 | 200 | true | 0.999732 | 0.000268 | **0.99982146** | 0.003540 | 3233.4 | PASS |
| `image-wide-text-appended` | joint-text-then-image | 1024 | 177/177 | 200 | true | 1.000066 | 0.000066 | **0.99979808** | 0.002686 | 3145.5 | PASS |
| `image-wide-text-appended` | joint-text-then-image | 2560 | 177/177 | 200 | true | 0.999941 | 0.000059 | **0.99979474** | 0.001953 | 3442.5 | PASS |
| `image-portrait-array-first` | joint-image-then-text | 2560 | 102/102 | 200 | true | 0.999997 | 0.000003 | **0.99993053** | 0.000977 | 2544.8 | PASS |
| `image-asymmetric-explicit-middle` | joint-explicit-middle (`<\|image\|>`) | 2560 | 88/88 | 200 | true | 1.000197 | 0.000197 | **0.99924830** | 0.003906 | 1904.7 | PASS |
| `image-large-wide-1024x448-only` | image-only-high-resolution | 2560 | 454/454 | 200 | true | 1.000022 | 0.000022 | **0.99987106** | 0.001953 | 12676.1 | PASS |

### 3.1 原始编码器对照（补充，不进入主门禁）

| 用例 | 原始夹具 | 维度 | tokens | HTTP | L2 norm | 余弦 | max_abs | 耗时 (ms) | 结果 |
| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `raw-jpg-wide-text-appended` | `wide_landscape_640x240.jpg` | 2560 | 177/177 | 200 | 0.999832 | 0.99639549 | 0.006378 | 3782.2 | FAIL*（记录） |
| `raw-webp-portrait-array-first` | `portrait_shapes_180x480.webp` | 2560 | 102/102 | 200 | 0.999997 | 0.99993053 | 0.000977 | 1976.0 | PASS |
| `raw-webp-asymmetric-explicit-middle` | `asymmetric_333x197.webp` | 2560 | 88/88 | 200 | 1.000197 | 0.99924830 | 0.003906 | 1814.6 | PASS |

> *原始 JPG 对照低于 0.999 门限，为 Apple ImageIO 与 Pillow libjpeg 色度上采样/IDCT 舍入差异（与 T40/T52a 基线一致）；同一帧经 Pillow 无损转 PNG 后主门禁 `image-wide-text-appended` 全部 6 档通过（0.99979–0.99991）。失败记录保留在 JSON 的 `raw_image_results`。WebP 原始夹具与 PNG 结果一致。

## 4. 音频与音文精度（128-mel, 32×1280 Whisper + 2×4104 Q-Former → 2560, 0.1s/token）

PCM16 mono 16kHz WAV 夹具；官方与引擎分组及 token 数逐例一致（详见第 6 节离线回归）。

| 用例 | 模式 | 维度 | tokens(实测/参考) | HTTP | finite | L2 norm | `|L2-1|` | 余弦 | max_abs | 耗时 (ms) | 结果 |
| --- | --- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `audio-tone-short-only` | audio-only-short-single-group | 2560 | 312/312 | 200 | true | 0.999833 | 0.000167 | **0.99989726** | 0.000977 | 19256.1 | PASS |
| `audio-speech-only` | audio-only-real-speech | 64 | 312/312 | 200 | true | 0.999900 | 0.000100 | **0.99997689** | 0.002441 | 12997.2 | PASS |
| `audio-speech-only` | audio-only-real-speech | 128 | 312/312 | 200 | true | 1.000409 | 0.000409 | **0.99996783** | 0.003906 | 10582.9 | PASS |
| `audio-speech-only` | audio-only-real-speech | 256 | 312/312 | 200 | true | 1.000330 | 0.000330 | **0.99995955** | 0.001953 | 10249.1 | PASS |
| `audio-speech-only` | audio-only-real-speech | 512 | 312/312 | 200 | true | 0.999784 | 0.000216 | **0.99995660** | 0.001465 | 9215.4 | PASS |
| `audio-speech-only` | audio-only-real-speech | 1024 | 312/312 | 200 | true | 1.000012 | 0.000012 | **0.99995294** | 0.000977 | 8942.1 | PASS |
| `audio-speech-only` | audio-only-real-speech | 2560 | 312/312 | 200 | true | 0.999900 | 0.000100 | **0.99995488** | 0.000977 | 8990.0 | PASS |
| `audio-text-then-appended` | joint-text-first-audio-appended | 2560 | 318/318 | 200 | true | 0.999898 | 0.000102 | **0.99975334** | 0.001709 | 8930.4 | PASS |
| `audio-explicit-middle` | joint-explicit-placeholder-middle (`<\|audio\|>`) | 2560 | 319/319 | 200 | true | 1.000098 | 0.000098 | **0.99947884** | 0.002441 | 9440.5 | PASS |
| `audio-boundary-5.2s` | group-boundary-split-5.2s | 2560 | 318/318 | 200 | true | 0.999778 | 0.000222 | **0.99988009** | 0.001221 | 11281.2 | PASS |
| `audio-two-chunk-30.2s` | two-chunk-group-boundary-30.2s | 2560 | 653/653 | 200 | true | 1.000146 | 0.000146 | **0.99982545** | 0.001343 | 21671.2 | PASS |

音频输入/分组/token 实测（与官方参考 manifest 一致）：

| 用例 | 夹具 | 时长(s) | chunks | mel_bins | audio_tokens | prompt tokens | 分组 tokens | 分组时间戳(s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `audio-tone-short-only` | `tone440_0.8s.wav` | 0.8 | 1 | 128 | 300 | 312 | `[300]` | `[0.0]` |
| `audio-speech-only` | `speech.wav` | 2.6707 | 1 | 128 | 300 | 312 | `[300]` | `[0.0]` |
| `audio-text-then-appended` | `chord_1.6s.wav` | 1.6 | 1 | 128 | 300 | 318 | `[300]` | `[0.0]` |
| `audio-explicit-middle` | `tone440_0.8s.wav` | 0.8 | 1 | 128 | 300 | 319 | `[300]` | `[0.0]` |
| `audio-boundary-5.2s` | `boundary_5.2s.wav` | 5.2 | 1 | 128 | 300 | 318 | `[50, 250]` | `[0.0, 5.0]` |
| `audio-two-chunk-30.2s` | `long_30.2s.wav` | 30.2 | 2 | 128 | 600 | 653 | `[50, 50, 50, 50, 50, 50, 300]` | `[0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]` |

官方参考 NPZ 中 `audio_features` 形状为 `[chunks,128,3000]`、`audio_embeds` 形状为 `[chunks,300,2560]`；30.2s 为 `[2,128,3000]` 与 `[2,300,2560]`。

## 5. 图文音交错

| 用例 | 模式 | 维度 | tokens | HTTP | finite | L2 norm | 余弦 | max_abs | 耗时 (ms) | 结果 |
| --- | --- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `interleave-image-audio-text` | interleaved-text-image-audio | 2560 | 381/381 | 200 | true | 1.000142 | **0.99951836** | 0.002930 | 10815.6 | PASS |

交错服务日志：`audio_tokens=300`, `blocks=2`, `chunks=6`, `audio_forward_ms=5586.678`, `peak_rss_mb=7396.3`。

## 6. 拒绝行为与离线定向回归

| 检查项 | 输入 | 预期 | 实际 | 关键诊断 | 结果 |
| --- | --- | --- | --- | --- | :---: |
| `remote-image-url` | 外链图片 | HTTP 400 | HTTP 400 | remote image URL is not supported; never downloads remote media | PASS |
| `remote-audio-url` | 外链音频 | HTTP 400 | HTTP 400 | remote audio URL is not supported; never downloads remote media | PASS |
| `corrupt-image-bytes` | `data:image/png;base64,bm90LWEtcG5n` | HTTP 400 | HTTP 400 | image input rejected: ImageIO could not decode | PASS |
| `corrupt-audio-bytes` | `data:audio/wav;base64,bm90LWEtd2F2` | HTTP 400 | HTTP 400 | audio input rejected: AudioFileOpenWithCallbacks failed | PASS |
| `invalid-mrl-dim-2561` | `dimensions=2561` | HTTP 400 | HTTP 400 | supported dimensions are [64, 128, 256, 512, 1024, 2560] | PASS |

离线 TDD 单测（全部 exit 0，无 ANE/权重依赖）：

| 测试目标 | 结果 | 关键覆盖 |
| --- | :---: | --- |
| `wemm_vision_tests` | 45 checks, 0 failures | 0.9B/3B/5B/9B 配置解析，5B 24×1024→2560/297 tensors，非法配置拒绝 |
| `wemm_audio_tests` | 60 checks, 0 failures | 5B 32×1280/128-mel/0.1s 配置解析、`prepare_wemm_audio_features(128,0.1)` → `[1,128,3000]`/300 tokens、30.2s `{50×6,300}` 两 chunk 分组、多 shard 前向 |
| `wemm_multishard_config_tests` | 69 checks, 0 failures | 5B 文本 config/MRL/三 shard/非对称 GDN |
| `wemm_interleave_tests` | 28 checks, 0 failures | 交错模板/位置/混合音频块 |
| `wemm_video_tests` / `wemm_video_audio_tests` | 58 / 51 checks, 0 failures | 视频预处理回归（实机联验留归 T54f） |
| `wemm_media_tokenizer_tests`（T52b 新增） | 40 checks, 0 failures | 用官方 5B `tokenizer.json` + 参考 manifest 直接核对原生 `<\|image\|>`/`<\|audio\|>` 渲染、音频分组时间戳与官方 `input_ids` 逐 token 相等：8 图像（含显式中间 88/88）+ 6 音频（含显式中间 319/319、5.2s 318、30.2s 653） |

运行命令：
`./build/wemm_media_tokenizer_tests /Volumes/外挂/cache/wemm-embedding-omni-5B-official/tokenizer.json /Volumes/外挂/cache/ghostane-t52b-cache/references-5b-fp32/manifest.json` → exit `0`，`40 checks, 0 failures`。

## 7. 失败基线、根因与修正（保留原始失败记录）

- 首轮失败证据保留为 `docs/evidence/t52b-omni-5b-media.baseline-failure.json` / `.baseline-failure.log` / `.baseline-failure.service.log`（另在 `/Volumes/外挂/cache/ghostane-t52b-cache/evidence/baseline-harness-bug/`）。旧结果：`all_pass=false`, `geometry_all_pass=false`；`image-asymmetric-explicit-middle` 91/88 tokens、cos `0.90700935`；`audio-explicit-middle` 322/319 tokens、cos `0.87545789`。
- 根因：验收脚本首版把显式中间占位请求写成了字面文本 `<image>` / `<audio>`，而统一 HTTP/原生模板协议要求规范化占位 `<\|image\|>` / `<\|audio\|>`（官方参考文本为 `<image>` / `<audio>`）。引擎按字面文本分词多出 3 个 token，图像/音频块位置错位；官方参考也因同脚本错误使用了字面文本。**非引擎实现缺陷，未修改 `src/` 引擎代码。**
- 修正：`tools/t52b_reference/collect_official.py` 使用正确 canonical/official 占位映射，定向重采 3 个受影响参考并更新 manifest canonical 元数据（非显式条目 official_text 与参考向量不变）；新增 `tests/wemm_media_tokenizer_tests.cpp` 离线回归，证明修正后的请求与官方参考使用同一份输入、同一模板、同一分组及 token 计数（40/40 通过，见第 6 节）。
- 旧 `geometry_all_pass=false` 来自脚本误从 vision ready 日志解析未打印的 hidden/out_hidden；已改为读取 `props.vision_source` 的实测字段，最终 15 项几何断言全部通过。
- 修正脚本后完整重跑：所有主门禁 22 行 + 5 项拒绝全部 PASS，最终 `all_pass=true`；原始 JPG 失败对照按预期保留在补充记录。

## 8. ANE 硬件归属证据（外部 `ioreg`）

- 采样命令：`ioreg -r -l -c H1xANELoadBalancer -w0`（`IOUserClientCreator` 需 `-l` 才输出）与 `H11ANEIn`。
- 图像负载期间：`during_image_pid_clients=116`（归属 `pid 27894, ghost-ane-embed`），同一采样总客户端数 117；音频负载期间：`during_audio_pid_clients=116`；退出前 `before_exit_pid_clients=116`。
- 进程精确 `SIGTERM` 退出并确认 PID `27894` 不存活后：`after_pid_clients=0`，总客户端 0。原始文件：`t52b-omni-5b-media.ane-ioreg-during.txt`、`t52b-omni-5b-media.ane-ioreg-during-audio.txt`、`t52b-omni-5b-media.ane-ioreg-H11ANEIn.txt`。

## 9. 执行分布、延迟与资源

- 执行分布：默认档位 `ane-fp16+cpu-fp32`（`privateANE+CPU`）；文本主干 32 层/116 ANE 投影内核在 private ANE，GDN/注意力辅助在 CPU FP32；视觉塔（24 层+merger）与音频塔（Whisper 32 层+Q-Former 2 层+proj）全部诚实 CPU FP32（Accelerate `cblas_sgemm` + scalar FP32），未声称塔在 ANE。
- 媒体请求耗时（ms，HTTP 端到端，含文本主干）：图像主门禁 n=10 min 1904.7 / p50 3038.8 / p95 8521.0 / max 12676.1（大图 1024×448 448 tokens 最慢）；音频 n=11 min 8930.4 / p50 10249.1 / p95 20463.6 / max 21671.2（首个音频请求含懒加载 19256.1；30.2s 两 chunk 21671.2）；交错 10815.6；原始图像 n=3 1814.6–3782.2。
- 媒体塔内部耗时（服务日志示例）：图像 vision forward 0.34–6.42s（大图 6.42s）；音频 0.8–5.2s 单 chunk `audio_forward_ms` 约 5.0–7.3s（含 128-mel 特征 ~1.0s），30.2s 两 chunk `audio_forward_ms=12767.957`、`features_ms=2148.935`；交错 `audio_forward_ms=5586.678`。
- 内存：启动准备 `peak_rss_mb=2211.4`；vision ready 累计 `peak_rss_mb=3866.5`；audio ready `peak_rss_mb=6310.2`；交错请求 `peak_rss_mb=7396.3`。
- 批量/长文本性能与文本主干预热指标见 `docs/evidence/t47-omni-5b-text.md`（同模型同档位）；本单不重复宣称批量吞吐。

## 10. 复现命令

```bash
# 1) 构建与离线单测
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target ghost-ane-embed wemm_vision_tests wemm_audio_tests wemm_multishard_config_tests wemm_video_tests wemm_interleave_tests wemm_video_audio_tests wemm_media_tokenizer_tests -j 8
./build/wemm_audio_tests && ./build/wemm_vision_tests && ./build/wemm_media_tokenizer_tests \
  /Volumes/外挂/cache/wemm-embedding-omni-5B-official/tokenizer.json \
  /Volumes/外挂/cache/ghostane-t52b-cache/references-5b-fp32/manifest.json

# 2) 夹具准备（隔离缓存内，不改源夹具）
PYTHONDONTWRITEBYTECODE=1 /Volumes/外挂/cache/wemm-ref-venv/bin/python -u tools/t52b_reference/prepare_fixtures.py \
  --out-images /Volumes/外挂/cache/ghostane-t52b-cache/fixtures/images-png \
  --manifest /Volumes/外挂/cache/ghostane-t52b-cache/fixtures/manifest.json

# 3) 官方 PyTorch CPU FP32 独立参考采集
HOME=/Volumes/外挂/cache/ghostane-t52b-cache/home CFFIXED_USER_HOME=/Volumes/外挂/cache/ghostane-t52b-cache/home \
TMPDIR=/Volumes/外挂/cache/ghostane-t52b-cache/tmp HF_HOME=/Volumes/外挂/cache/ghostane-t52b-cache/hf-home \
HF_MODULES_CACHE=/Volumes/外挂/cache/ghostane-t52b-cache/hf-modules PYTHONDONTWRITEBYTECODE=1 \
/Volumes/外挂/cache/wemm-ref-venv/bin/python -u tools/t52b_reference/collect_official.py \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-5B-official \
  --images-dir /Volumes/外挂/cache/ghostane-t52b-cache/fixtures/images-png \
  --out-dir /Volumes/外挂/cache/ghostane-t52b-cache/references-5b-fp32

# 4) 独占 ANE 窗口内真实引擎 HTTP 验收
HOME=/Volumes/外挂/cache/ghostane-t52b-cache/home CFFIXED_USER_HOME=/Volumes/外挂/cache/ghostane-t52b-cache/home \
TMPDIR=/Volumes/外挂/cache/ghostane-t52b-cache/tmp PYTHONDONTWRITEBYTECODE=1 \
/Volumes/外挂/cache/wemm-ref-venv/bin/python -u tools/t52b_reference/run_acceptance.py \
  --binary ./build/ghost-ane-embed \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-5B-official \
  --ref-dir /Volumes/外挂/cache/ghostane-t52b-cache/references-5b-fp32 \
  --images-dir /Volumes/外挂/cache/ghostane-t52b-cache/fixtures/images-png \
  --original-images-dir tools/wemm_vision_reference/images \
  --audio-dir tools/wemm_audio_reference/audio \
  --cache-dir /Volumes/外挂/cache/ghostane-t52b-cache/ane-cache \
  --home-dir /Volumes/外挂/cache/ghostane-t52b-cache/home \
  --tmp-dir /Volumes/外挂/cache/ghostane-t52b-cache/tmp \
  --out-dir docs/evidence
```

## 11. 证据文件清单与范围说明

- `docs/evidence/t52b-omni-5b-media.json`（最终实测全量 JSON，`all_pass=true`）、`.service.log`、`.props-initial.json`、`.props-after-image.json`、`.props-after-audio.json`、`.ane-ioreg-during.txt`、`.ane-ioreg-during-audio.txt`、`.ane-ioreg-H11ANEIn.txt`
- `docs/evidence/t52b-omni-5b-media.baseline-failure.{json,log,service.log}`（旧失败记录，按要求保留）
- `tools/t52b_reference/{prepare_fixtures.py,collect_official.py,run_acceptance.py}`
- `tests/wemm_media_tokenizer_tests.cpp`（CMake 目标 `wemm_media_tokenizer_tests`）、`tests/wemm_audio_tests.cpp`（新增 5B 预处理/两 chunk 分组回归）、`CMakeLists.txt`
- 外部隔离产物：参考向量与 manifest 在 `/Volumes/外挂/cache/ghostane-t52b-cache/references-5b-fp32/`；PNG/PCM 夹具与 manifest 在 `/Volumes/外挂/cache/ghostane-t52b-cache/fixtures/`；归档日志在 `/Volumes/外挂/cache/ghostane-t52b-cache/evidence/`。
- 范围：未改 `src/` 引擎实现（按配置复用 T52a 视觉/音频塔与 T47 文本主干）；视频及音视频联合实机验收按工单留归 T54f；源模型目录全程只读，`source_readonly_unchanged=true`；未硬编码本机路径进 `src/`；未推送或合并。
