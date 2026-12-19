# T54h · WeMM-Embedding-2B 无音频视频验收证据

- 工单：Ghost233/GhostAneEmbed#86（关联总工单 Ghost233/Ghost233HomeRepo#13，对应用户故事 7、9）；Timeline `tree=tree-612fa460725aa93b`, `tasks=issue-86`
- 分支 / 工作树：`issue/86-t54h-wemm-2b-video` / `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54h-wemm-2b-video`（主 checkout 只读，未写入）
- 状态：**done**（离线实现/官方参考 + 独占 ANE 窗口内真实服务冷热启动、8 视频用例、MRL、26 项拒绝/恢复、独立 numpy 复核、IOReport 与运行期 IORegistry 全部实际执行并通过；服务均按精确 PID 退出码 0 收尾，`pgrep ghost-ane-embed|ane_trace` 无残留）
- 主机：Apple M5 Pro（`Mac17,8`, arm64, macOS 27.2.1 26B131）；采集 UTC `2026-12-19T14:15:15Z`（独占窗口 `ZERO_ANE_PROCS GO`，tree `tree-612fa460725aa93b`, issue-86）
- 引擎：`./build/ghost-ane-embed`，SHA-256 `12992c386cfff64a24faf572220fa8901afa4ecaf446932bd35f4b59b1334e38`；原生 C++/Objective-C++，运行时零 Python/ffmpeg 子进程、零远程下载、未链接私有 `AppleNeuralEngine.framework`。Python venv 仅用于外部官方参考、证据采集与独立 numpy 复核。
- 模型：`tencent/WeMM-Embedding-2B`（无音频 VL 版，只读目录 `/Volumes/外挂/cache/wemm-embedding-2B-official`；`source_readonly_unchanged=true`）
- 外部参考环境：`/Volumes/外挂/cache/wemm-ref-venv/bin/python`：Python 3.12.15 / torch 2.14.1 / transformers 5.11.0 / torchvision 0.29.2 / qwen-vl-utils 0.0.14 / PyAV 19.1.0；参考 `reference_device=cpu`, `reference_dtype=float32`
- 官方参考 manifest SHA-256：`3e5804bdc9c97cd3c6772d1e67f4c1347fa71ffeca98516536c07eb38e80db12`

## 1. 输入版本、配置与实际执行档位

| 项目 | 值 |
| --- | --- |
| `config.json` | 2853 bytes, sha256=`f6e5925cba6a907adedb9c86ab61f336947c4010eee3bf8583086cb90067eec2` |
| `processor_config.json` | 1192 bytes, sha256=`d601e2fe0de1bc11852de3aa843f01a1677ca84f4dc743916c9ce4b8d30fb384` |
| `tokenizer.json` | 19990378 bytes, sha256=`40e444c744512f423da4c8443c47c21e22ff76056ba4e9796a81c04c13a9daf0` |
| `model.safetensors` | 5441695216 bytes, sha256=`e1a1ad752808c26965aa97d37bf4a9bca71d838513f41e83790cb1e71cac6e59` |
| 文本主干/池化 | 24 层（18 GDN + 6 full attention），hidden=2048，`pooling=last`，`normalization=bf16_prefix`，MRL `[64,128,256,512,1024,2048]`，max context=32768；`modalities=[text,image,video]`，0 个音频张量/无 `audio_config` |
| 视觉塔（真实设备） | CPU FP32，`profile=cpu-fp32`, `compute_units=cpu`；24 blocks，hidden=1024，heads=16，intermediate=4096，out_hidden=2048；297 个 BF16 张量升位 FP32 共 1,325,666,304 bytes；首个视频请求懒加载 `load_ms=210.0`（冷）/`205.1`（热），不虚报 ANE/GPU |
| 文本主干（真实档位） | 请求日志 `/props`：`requested_quant=original`, `source_dtype=bf16-safetensors`, `effective_profile=ane-fp16+cpu-fp32`, `compute_units=privateANE+CPU`；24 层 / 96 个 FP16 常驻 ANE 内核（每层 4 个），64-token 有状态分块；权重 `bf16-source-to-required-ane-fp16-no-lower-bit-requant`，无激活量化/校准 |
| 视频采样/预处理规则 | 官方 model card（`qwen_vl_utils 0.0.14 fetch_video` 默认 + `image_patch_size=16`）：`fps=2.0`, `min_frames=4`, `max_frames=768`, `FRAME_FACTOR=2`；factor=32；`min_pixels=128*32^2=131072`；`max_pixels=max(min(768*32^2, total_pixels/nframes*2), int(131072*1.05))`，`total_pixels=128000*32^2*0.9=117964800`；第一阶段 torchvision BICUBIC `antialias=True`（Keys a=-0.5，float32 累加，uint8 round-to-even）；第二阶段 `Qwen3VLVideoProcessor` factor32、`shortest_edge=4096`、`longest_edge=234881024`；归一化 `(v-127.5)/127.5` |
| 提示词与位置 | 原生 `Qwen3VLProcessor` 模板：`<​|im_start|>user\n` + before + 外层 `<|vision_start|>` + 每个 temporal pair `<{source_frame_index/source_fps 对均值:.1f} seconds><vision_start|>video_pad*merged<vision_end|>` + 外层 `<|vision_end|>` + after + `<​|im_end|>\n` + 尾部 `<embedding>`(248077)；T/H/W MRoPE 每块为 `1 x grid_h/2 x grid_w/2` 网格 |

## 2. 官方参考采集口径（独立于原生引擎）

- 采集器 `tools/t54h_reference/generate_reference.py`；夹具 `tools/t54h_reference/make_videos.py`；参考目录 `tools/t54h_reference/references/WeMM-Embedding-2B-video/`。
- 参考 venv 无 `decord` 且 `torchvision.io.read_video` 不可用，因此采集器在 `qwen_vl_utils.vision_process` 注册外部 PyAV 解码后端 `pyav-external`（独立 RGB 解码、实际帧数、容器平均 fps，镜像 `_read_video_torchvision` 的输入输出）；随后未修改的 `smart_nframes` / `torch.linspace` / `torchvision` 抗锯齿 bicubic / 总像素预算、官方 `Qwen3VLProcessor` 模板展开与时间戳、`Qwen3VLVideoProcessor` patch 布局、`model.model.get_rope_index` 与官方 FP32 前向全部真实执行。
- 官方 FP32 前向：`model.model(**inputs, use_cache=False)`；hook `model.model.visual.merger` 取 `video_embeds`；最终向量按 `bf16_prefix` 池化（2048 维，另存 `final_fp32` 与 MRL 64..2048）。`source_readonly_unchanged=true`。
- 官方参考保存每用例 `final` / `final_fp32` / `last_hidden` / `input_ids` / `position_ids` / `mrl_64..2048`；`video-mp4-only`、`video-mov-prores-resize`、`video-tiny-two-frames` 另存 `tower.npz`（`pixel_values_videos`/`video_embeds` 均 float32）供离线原生塔逐值/余弦核对。`video-sampling-768cap` 仅做官方采样轨迹（不跑前向）。

## 3. 夹具矩阵（输入、预期采样、官方参考实际）

| 用例 | 夹具 | 源视频 | 官方采样帧 / 时间戳 | 缩放尺寸 | grid | video tokens | prompt tokens | 输入/位置对照 |
| --- | --- | --- | --- | --- | --- | ---: | ---: | --- |
| `video-mp4-only` | `video_gradient_12f_64x64.mp4` | H.264 High 4:4:4 qp0 MP4, 64x64, 6 fps, 12f, 无音轨 | `[0,4,7,11]` (4f), ts `[0.3,1.5]` s | 384x384 | 2x24x24 | 288 | 310 | 原生逐 token 相等 |
| `video-mp4-text-leading` | 同上 | 扁平 `{video,text}` canonical 文本在前 | 同上 | 384x384 | 2x24x24 | 288 | 316 | 逐 token 相等 |
| `video-mp4-array-video-then-text` | 同上 | 有序数组 `[{video},{text}]` | 同上 | 384x384 | 2x24x24 | 288 | 315 | 逐 token 相等 |
| `video-mp4-explicit-middle` | 同上 | 显式中间占位符 `before the clip <video marker> after the clip` | 同上 | 384x384 | 2x24x24 | 288 | 317 | 逐 token 相等 |
| `video-audio-track-visual-only` | `video_audio_track_12f_64x64.mp4` | 同视觉帧 + 2.0 s AAC 音轨（PyAV `audio_streams=1`）；仅视觉路径 | `[0,4,7,11]` | 384x384 | 2x24x24 | 288 | 310 | 逐 token 相等 |
| `video-mov-prores-resize` | `video_resize_10f_96x64.mov` | ProRes 4444 MOV, 96x64, 5 fps, 10f, 无音轨 | `[0,3,6,9]` (4f), `[0.3,1.5]` s | 448x320 | 2x20x28 | 280 | 302 | 逐 token 相等 |
| `video-tiny-two-frames` | `video_tiny_3f_64x64.mp4` | H.264 4:4:4 MP4, 64x64, 24 fps, 3f | total<min_frames → even max floor 2 → `[0,2]`, `[0.0]` s | 384x384 | 1x24x24 | 144 | 158 | 逐 token 相等 |
| `video-24frames-2048-bracket` | `video_24f_96source_64x64.mp4` | H.264 4:4:4 MP4, 64x64, 8 fps, 96f | 24f indices `[0,4,...,95]`, pair ts `0.2..11.6` s | 384x384 | 12x24x24 | 1728 | 1832 | 逐 token 相等 |
| `video-sampling-768cap`（仅采样） | `video_sampling_768cap_800f_64x64.mp4` | H.264 4:4:4 MP4, 64x64, 1 fps, 800f | 请求 1600 → even max_frames=768；首 `[0,1,2,3]`，尾 `[796,797,798,799]` | n/a | n/a | n/a | n/a | 原生解码 768 indices 与官方逐项相等 |

## 4. 真实服务逐项结果（输入、预期、实际）

真实 `ghost-ane-embed` CLI 启动、HTTP 仅访问 `/health`, `/props`, `/v1/models`, `POST /v1/embeddings`。原始请求/完整响应见 [t54h-wemm-2b-video.responses.json](t54h-wemm-2b-video.responses.json)，机器可读报告 [t54h-wemm-2b-video.json](t54h-wemm-2b-video.json)，numpy 独立复核 [t54h-wemm-2b-video.compare.json](t54h-wemm-2b-video.compare.json)（`ALL_PASSED=True`）。余弦门限：高精度源经 ANE FP16 文本主干对官方 FP32 ≥0.999；L2 误差 ≤0.005；有限值；`usage.prompt_tokens=total_tokens=官方 token_count`。

| 用例 | 输入模式 | 预期 tokens/grid/video tokens | 实际 HTTP / 维度 / tokens | 官方 final 余弦（bf16_prefix） | 对 `final_fp32` 余弦 | L2 norm | max_abs | 本地路径=data URI | 日志顺序/网格/时间戳 | 判定 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `video-mp4-only` | MP4 无音轨 `{"video":...}` | 310 / 2x24x24 / 288 | 200 / 2048 / 310 | **0.999809619** | 0.999811151 | 1.000019 | 0.001587 | true | 一致 | PASS |
| `video-mp4-text-leading` | 扁平 `{video,text}` 文本在前 | 316 / 2x24x24 / 288 | 200 / 2048 / 316 | **0.999911579** | 0.999914457 | 1.000033 | 0.001465 | true | 一致 | PASS |
| `video-mp4-array-video-then-text` | `[{video},{text}]` | 315 / 2x24x24 / 288 | 200 / 2048 / 315 | **0.999842853** | 0.999846606 | 0.999962 | 0.001465 | true | 一致 | PASS |
| `video-mp4-explicit-middle` | 显式中间占位符 | 317 / 2x24x24 / 288 | 200 / 2048 / 317 | **0.999839348** | 0.999842383 | 1.000012 | 0.001740 | true | 一致 | PASS |
| `video-audio-track-visual-only` | 带 AAC 音轨 MP4，默认/`false` 仅视觉路径 | 310 / 2x24x24 / 288 | 200 / 2048 / 310 | **0.999809619** | 0.999811151 | 1.000019 | 0.001587 | true | 一致 | PASS |
| `video-mov-prores-resize` | ProRes 4444 MOV 96x64→448x320 | 302 / 2x20x28 / 280 | 200 / 2048 / 302 | **0.999602658** | 0.999605429 | 1.000001 | 0.002319 | true | 一致 | PASS |
| `video-tiny-two-frames` | 3 源帧 → 2 采样帧 grid_t=1 | 158 / 1x24x24 / 144 | 200 / 2048 / 158 | **0.999945128** | 0.999946192 | 1.000150 | 0.000977 | true | 一致 | PASS |
| `video-24frames-2048-bracket` | 96 源帧@8fps → 24 帧球 | 1832 / 12x24x24 / 1728 | 200 / 2048 / 1832 | **0.999837679** | 0.999840072 | 1.000037 | 0.001953 | true | 一致 | PASS |

- 8 用例各自日志 `wemm video ok` 的 `source_frames/source_fps/frame_indices/sampled_frames/grid/patches/merged_tokens/token_timestamps/rendered_timestamps` 与官方参考逐项相等；`wemm video request ok` 的 `tokens/video_tokens/dim=2048` 逐项相等，`truncated=false`, `original_tokens=tokens`, `context_limit=32768`。
- 设备日志逐请求为 `wemm video ok: device=cpu profile=cpu-fp32 compute=accelerate-cblas-sgemm+scalar-fp32 ... blocks=24` 与 `wemm video request ok: ... text_trunk_device=privateANE+CPU text_profile=ane-fp16+cpu-fp32 vision_device=cpu vision_profile=cpu-fp32 ... ane_layers=24`；未将 CPU 视觉塔虚报为 ANE/GPU，文本主干经真实私有 ANE 96 内核。

### 4.1 MRL 维度（首用例 `video-mp4-only`）

| dimensions | HTTP | 响应宽度 | 对官方 `mrl_{d}` 向量余弦 | L2 norm | usage.prompt_tokens | 判定 |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 64 | 200 | 64 | 0.999941598 | 1.000159 | 310 | PASS |
| 128 | 200 | 128 | 0.999920803 | 0.999506 | 310 | PASS |
| 256 | 200 | 256 | 0.999878688 | 1.000363 | 310 | PASS |
| 512 | 200 | 512 | 0.999847101 | 0.999911 | 310 | PASS |
| 1024 | 200 | 1024 | 0.999824555 | 0.999903 | 310 | PASS |
| 2048 | 200 | 2048 | 0.999809619 | 1.000019 | 310 | PASS |

### 4.2 无音频边界与协议拒绝/恢复（26 项全通过）

所有音频能力请求均被显式拒绝、无部分向量；完整请求与响见 JSON `rejections`。无音频关键项：

| 用例 | 请求摘要 | 预期 HTTP | 实际 HTTP | 实际诊断摘要 | 判定 |
| --- | --- | ---: | ---: | --- | :---: |
| `flat-audio-only` | `{"input":{"audio":tone440.wav}}` | 501 | 501 | `audio input is not available: no WeMM audio tower is loaded ...` | PASS |
| `array-audio-only` | `{"input":[{"audio":tone440.wav}]}` | 501 | 501 | 同上 | PASS |
| `flat-audio-plus-text` | `{"input":{"audio":wav,"text":"listen to this tone"}}` | 501 | 501 | 同上 | PASS |
| `interleaved-image-audio-text` | `[{image},{audio},{text}]` | 501 | 501 | `audio input is not available: this WeMM model directory has no audio tower weights (model.audio.* tensors)...` | PASS |
| `messages-input-audio` | `messages` content `input_audio`(wav base64) | 501 | 501 | `audio input is not available: no WeMM audio tower is loaded ...` | PASS |
| `use-audio-in-video-true-audio-track-mp4` | 带 AAC 音轨 MP4 + `use_audio_in_video:true` | 501 | 501 | `video audio track input is not available: this WeMM model directory has no audio tower weights (model.audio.* tensors); use_audio_in_video=true requires both vision and audio towers...` | PASS |
| `use-audio-in-video-true-silent-mp4` | 静音 MP4 + `use_audio_in_video:true` | 501 | 501 | 同上 | PASS |
| `use-audio-in-video-nonboolean` | `use_audio_in_video:"no"` | 400 | 400 | `'use_audio_in_video' must be a boolean` | PASS |
| `use-audio-in-video-without-video` | 无 `video` 字段仅开关 | 400 | 400 | `input object must contain 'text', 'image', 'audio' and/or 'video'` | PASS |
| 其余 17 项协议拒绝 | 远程 http/https、缺失/损坏本地、损坏 data URI、`file://`、纯音频容器无视频轨、非法 base64、webm media type、空/非字符串/数组/多视频、图像或音频与视频混合、`input_type`/`prompt_name` | 400 | 400 | 各命中断言诊断（远程明确 `never downloads remote media`；音频容器 `no decodable video track`；混合 `simultaneous video and image/separate audio inputs are not supported` 等） | PASS |

- **带音轨视频视觉路径边界**：对 `video_audio_track_12f_64x64.mp4` 加 `use_audio_in_video:false` 返回 HTTP 200，响应与同用例省略该字段（`video-audio-track-visual-only`）**逐字节一致**，与官方纯视觉参考余弦 0.999809619。
- **拒绝后恢复**：26 项拒绝后重新发送首视频（`video-mp4-only`）HTTP 200，响应与冷启动首视频响应**逐字节一致**。
- **文本不变性**：纯文本 `{"input":"hello"}` 在全部视频/拒绝前后均 HTTP 200 且逐字节一致（SHA-256 `4cd9b2256d6a58cc2b34db0783e548fb41e7f832a0540eaae92999777e9f5653`）。
- **响应结构**：8 用例 `data[0].index=0`, `object="list"`, 向量全有限；`/props` 两次 GET 逐字节一致；`/props` 与 `/v1/models` 均声明 `modalities=["text","image","video"]`；`/props` 的 `modality_towers.audio={available:false,loaded:false,state:"unavailable"}`，视觉塔初始 `unloaded`、视频后 `loaded`。

## 5. 冷/热启动、准备、缓存、内存、执行分布与延迟

| 指标 | 冷启动（新缓存目录 `cache-20261219T141515Z`） | 热启动（同缓存目录） |
| --- | --- | --- |
| CLI 启动→`/health` 200 | 12723.1 ms（loading 503 采样 427 次） | 9488.9 ms |
| `cache_hit` / `cache_status` / `cache_key` | false / `miss_prepared` / `fef466c7a7e6dcd6c252f5b31df084129dbe53fe79e1352187817c1531403ed3` | true / `hit` / 同左 |
| tokenizer_load_ms | 148.7 | 161.8 |
| weight_prepare_ms | 2997.0 | 2810.8 |
| weights_hash_ms（5.4 GB 完整 SHA-256） | 2444.7 | 0.0 |
| cache_read_ms / cache_write_ms | 0.0 / 705.0 | 175.5 / 0.0 |
| ane_compile_ms / ane_load_ms（96 kernels 累计） | 5424.3 / 392.9 | 5417.3 / 286.6 |
| total_prepare_ms（含 tokenizer） | 12394.9 | 9152.3 |
| 文本主干准备完成峰值 RSS | 3378.7 MB | 701.7 MB |
| 首视频懒加载视觉塔 | `load_ms=210.0`, 24 blocks, 297 tensors, 1,325,666,304 bytes CPU FP32 | `load_ms=205.1` 同规格 |
| 首视频请求后服务峰值 RSS | 5321.7 MB（冷进程含全量权重哈希/准备历史峰值） | 2476.6 MB |
| 首视频请求状态 / 与冷启动字节一致性 | HTTP 200 / baseline | HTTP 200, 2986.6 ms / 与冷启动逐字节一致=True |
| 服务退出（精确 PID SIGTERM） | exit 0 | exit 0 |

### 5.1 延迟样本（真实 HTTP 客户端墙钟；单流有效吞吐=1/客户端均值）

短用例每例 3 个独立样本（每次校验响应逐字节一致）；24 帧大用例按 `--long-samples 1` 只取 1 样本，因此其 p50=均值、不宣称统计分位。

| 用例 | tokens | chunks / ANE kernel 评估 | 样本数 | p50 ms | 均值 ms | 最小/最大 ms | 单流有效吞吐 req/s |
| --- | ---: | --- | ---: | ---: | ---: | --- | ---: |
| `video-mp4-only` | 310 | 5 / 480 | 3 | 2701.5 | 2704.1 | 2696.7 / 2714.2 | 0.370 |
| `video-mp4-text-leading` | 316 | 5 / 480 | 3 | 2722.0 | 2705.9 | 2647.8 / 2747.8 | 0.370 |
| `video-mp4-array-video-then-text` | 315 | 5 / 480 | 3 | 2798.6 | 2755.6 | 2639.9 / 2828.4 | 0.363 |
| `video-mp4-explicit-middle` | 317 | 5 / 480 | 3 | 2742.0 | 2720.2 | 2656.1 / 2762.5 | 0.368 |
| `video-audio-track-visual-only` | 310 | 5 / 480 | 3 | 2737.6 | 2743.7 | 2736.4 / 2757.1 | 0.364 |
| `video-mov-prores-resize` | 302 | 5 / 480 | 3 | 2661.8 | 2665.5 | 2654.8 / 2679.9 | 0.375 |
| `video-tiny-two-frames` | 158 | 3 / 288 | 3 | 1386.2 | 1391.7 | 1383.5 / 1405.4 | 0.719 |
| `video-24frames-2048-bracket` | 1832 | 29 / 2784 | 1 | 17165.7 | 17165.7 | 17165.7 / 17165.7 | 0.058 |

> 报告 JSON `metrics.latency_ms` 为精确来源；短用例 3 样本，24 帧大例 1 样本。

### 5.2 每例最后一次请求的日志耗时分解（ms）与设备归属

| 用例 | 解码 decode_ms | 预处理 preprocess_ms | CPU FP32 视觉塔 forward / total | 文本主干 ANE forward_ms | ANE kernel 评估 | 服务 total_ms | 峰值 RSS MB |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `video-mp4-only` | 92.263 | 2.781 | 1609.137 / 1611.918 | 1236.109 | 480 | 2940.593 | 5321.7 |
| `video-mp4-text-leading` | 28.897 | 2.731 | 1544.062 / 1546.793 | 1149.721 | 480 | 2725.727 | 5321.7 |
| `video-mp4-array-video-then-text` | 24.277 | 2.392 | 1497.857 / 1500.249 | 1128.514 | 480 | 2653.351 | 5321.7 |
| `video-mp4-explicit-middle` | 23.512 | 2.406 | 1484.694 / 1487.100 | 1133.392 | 480 | 2644.326 | 5321.7 |
| `video-audio-track-visual-only` | 67.692 | 2.609 | 1515.621 / 1518.231 | 1235.893 | 480 | 2822.106 | 5321.7 |
| `video-mov-prores-resize` | 23.166 | 2.240 | 1455.598 / 1457.838 | 1193.728 | 480 | 2674.998 | 5321.7 |
| `video-tiny-two-frames` | 24.621 | 1.166 | 773.061 / 774.227 | 577.272 | 288 | 1376.294 | 5321.7 |
| `video-24frames-2048-bracket` | 47.413 | 17.960 | 9142.026 / 9159.986 | 8264.086 | 2784 | 17472.939 | 5321.7 |

- 日志明确分责：`wemm video ok device=cpu profile=cpu-fp32 compute=accelerate-cblas-sgemm+scalar-fp32 blocks=24`（patch_embed/position_embed/blocks/merger 分解在 JSON `server_log.last_video_ok`）；`wemm video request ok text_trunk_device=privateANE+CPU text_profile=ane-fp16+cpu-fp32 vision_device=cpu vision_profile=cpu-fp32 ane_layers=24`，`ane_kernels=480`（310/316/315/317 tokens 均 5 chunks×96）/`288`（158 tokens 3 chunks）/`2784`（1832 tokens 29 chunks）。
- 冷进程末尾首用例 MP4 恢复请求日志 `ane_eval_ms=177.944`, `ane_pack_ms=181.314`, `ane_unpack_ms=231.823`, `cpu_aux_ms=607.320`, `embedding_lookup_ms=0.085`, `final_norm_pool_ms=0.071`, `other_ms=3.789`, `ane_forward_ms=1202.346`, `total_ms=2730.402`；`peak_rss_mb=5321.7`。
- 24 帧大例 1728 video tokens 的 CPU FP32 视觉塔 9.14 s、ANE 文本主干 8.26 s 均明显高于短例，如实报告未做性能优化宣称。

## 6. 外部硬件跟踪与运行期 IORegistry（独占窗口）

- IOReport 工具：`./build/ane_trace`（dlopen `/usr/lib/libIOReport.dylib`，无需 root/Python 运行时），interval 50 ms，idle 300 ms。
- **真实 workload**（`t54h-wemm-2b-video.trace-workload.log` / `.trace-workload.json`）：真实服务使用热缓存 `cache-20261219T141515Z` 启动，就绪 `ready_ms=9431.3 ms`，空闲 1000 ms 后循环 8 次真实视频请求（MP4 无音轨、MOV ProRes、tiny MP4、带 AAC 音轨 MP4 视觉路径）×2，再 1 次纯文本；`ok_video=8/8`, `text_status=200`, 视频墙钟 `[2799.9, 2454.9, 1338.1, 2575.9, 2683.8, 2493.8, 1321.1, 2567.6] ms`，`total_wall_ms=28744.9`, `service_exit=0`, `child_exit_code=0`。
- trace host：Apple M5 Pro (`Mac17,8`), macOS 27.2.1 (`26B131`)。`idle_window=339.762 ms / 1 sample`，`workload_window=29120.5 ms / 300 samples`。workload 窗口 PMP0 计数：
  - `PMP0/AF BW/ANE L0 RD/WR/RD+WR`：各 `delta=124249`（events）；L1 同值 `124249`。
  - `PMP0/DCS BW/ANE L0/L1 RD/WR/RD+WR`：各 `delta=124249`（events）。
  - `PMP0/DCS Floor/ANE-DCS-BW`：`delta=697948240`；`PMP0/SOC Floor/ANE-LNK0-AF-BW`/`ANE-LNK1-AF-BW`：`697951810`/`697951808`。
  - `PMP0/SOC-NI Util BW/SOC-NI8 ANE UP`：`delta=7006`；`SOC-NI9 ANEXL U`：`delta=6969`。
  - 空闲对照 `t54h-wemm-2b-video.trace-sleep.json`（`/bin/sleep 1`, `child_exit_code=0`）：仅记录 3 个 floor 通道，`idle_window` 330.58 ms/1 sample 与 `workload_window` 1077.66 ms/12 samples 的 floor delta 分别为 7.95M/24.93M，且无 AF/DCS/SOC-NI 通道；该 floor 基线非零（整机空闲/系统背景），因此不把 sleep 计数宣称为零，也不把整机 floor 计数单独归因到本服务；ANE 归属以逐请求 `ane_kernels` 日志与下述 IORegistry 本进程客户端为准。
- **运行期 IORegistry**：独立热缓存服务进程 PID `42865`（端口 57262，`ready_ms=9399.7`）接收 3 条真实视频请求（MP4 12f、MOV ProRes、tiny MP4），全部 HTTP 200 含 `embedding`；请求后采集：
  - `ioreg -l -w0 -r -c H1xANELoadBalancer` → `t54h-wemm-2b-video.ane-ioreg-during.txt`（43 KB），命中 `IOUserClientCreator = "pid 42865, ghost-ane-embed"` 共 **96 条**（24 层×4 常驻 WeMM kernel）。
  - `ioreg -l -w0 -r -c H11ANEIn` → `t54h-wemm-2b-video.ane-ioreg-H11ANEIn.txt`（1.3 KB，23 行）。
  - 精确 PID SIGTERM 后 `service_exit=0`；随后 `pgrep -fl 'ghost-ane-embed|ane_trace'` 无匹配。服务日志 `t54h-wemm-2b-video.service-ioreg-during.log`。

## 7. 离线原生验证与解码精度差异（保留并补充）

实际执行的离线命令与退出码：

```bash
cmake --build build --target ghost-ane-embed wemm_video_tests wemm_video_2b_offline_tests wemm_video_audio_tests -j 8   # exit 0，无 warning
./build/wemm_video_tests                 # exit 0, 73 checks / 0 failures
./build/wemm_video_audio_tests           # exit 0, 51 checks / 0 failures
HOME=/tmp/ghostane-t54h-home CFFIXED_USER_HOME=/tmp/ghostane-t54h-home TMPDIR=/tmp \
  ./build/wemm_video_2b_offline_tests /Volumes/外挂/cache/wemm-embedding-2B-official \
  tools/t54h_reference/references/WeMM-Embedding-2B-video tools/t54h_reference/videos   # exit 0, 70 checks / 0 failures
GHOSTANE_WEMM_VIDEO_OFFLINE_ONLY=1 ./build/wemm_video_blackbox_tests ./build/ghost-ane-embed \
  /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official tools/wemm_video_reference/references/WeMM-Embedding-Omni-0.9B-video \
  tools/wemm_video_reference/videos /Volumes/外挂/cache/ghostane-t42-cache   # exit 0, 92 checks / 0 failures（既有 Omni 回归）
```

| 用例 | 原生采样/解码 vs 官方 | 原生渲染 token ids / MRoPE | 原生像素 vs 官方像素 | 原生像素→塔 video_embeds | 隔离计算段（官方像素→原生塔） | 判定 |
| --- | --- | --- | --- | --- | --- | --- |
| `video-mp4-only` | 12f@6fps → `[0,4,7,11]` 一致 | 310 / `[3,310]` 完全一致 | max_abs=0.007843 (1 LSB), 29/1,769,472 不同, cos=1.000000 | flat cos=0.999998, token_min=0.999823 | flat cos=1.000000, token_min=0.999999, max_abs=0.002598 | PASS |
| `video-mp4-text-leading` | 同上 | 316 / 完全一致 | 同视频 | — | — | PASS |
| `video-mp4-array-video-then-text` | 同上 | 315 / 完全一致 | 同视频 | — | — | PASS |
| `video-mp4-explicit-middle` | 同上 | 317 / 完全一致 | 同视频 | — | — | PASS |
| `video-audio-track-visual-only` | 12f@6fps → 4f 一致（忽略 AAC） | 310 / 完全一致 | 同视觉内容（独立重编码文件） | — | — | PASS |
| `video-mov-prores-resize` | 10f@5fps → `[0,3,6,9]` 一致 | 302 / `[3,302]` 完全一致 | max_abs=0.015686 (2 LSB), 16,711/1,720,320 不同, cos=0.999999 | flat cos=0.997199, token_min=0.896021（跨解码器±1 LSB 敏感放大） | flat cos=1.000000, token_min=0.999999, max_abs=0.001290 | PASS（计算段） |
| `video-tiny-two-frames` | 3f@24fps → `[0,2]` 一致 | 158 / `[3,158]` 完全一致 | max_abs=0.007843 (1 LSB), 14/884,736 不同, cos=1.000000 | flat cos=0.999999, token_min=0.999983 | flat cos=1.000000, token_min=1.000000, max_abs=0.002059 | PASS |
| `video-24frames-2048-bracket` | 96f@8fps → 24f indices 一致 | 1832 / `[3,1832]` 完全一致 | 未存大塔参考（仅最终向量） | — | — | PASS（tokens/positions） |
| `video-sampling-768cap` | 800f@1fps → 768 indices 逐项一致 | n/a | n/a | — | — | PASS |

- **解码器精度边界与适用范围**：官方参考以 PyAV/FFmpeg 解码 RGB，本机 AVFoundation 默认 BGRA 与之存在差异；2B 24-block 塔对稀疏 ±1 LSB 输入敏感（默认 BGRA 的 H.264 MP4 原生塔 flat cos 仅 0.927842 / token_min 0.420172，不能满足门限）。原生仅对 **H.264 `avc1` / `Depth=24` (8-bit) / `chroma_format_idc=3` (4:4:4) / `separate_colour_plane=0` / `FullRangeVideo=0` 或缺省 / YCbCr matrix 缺省或显式 `ITU_R_601_4`** 的源启用 AVFoundation `444v` YUV + FFmpeg/swscale 对齐 BT.601 定点矩阵（`R=(76312*Y+104600*V+32768)>>16`, `G=(76312*Y-25672*U-53280*V+32768)>>16`, `B=(76312*Y+132200*U+32768)>>16`）。探针确认 444v Y/Cb/Cr 平面与 FFmpeg `yuv444p` 逐值一致，转换 RGB 在夹具 147,456 值上 0 差异；整条预处理后仅 29 个值差 1 LSB。**显式非 BT.601 矩阵、full-range、4:2:0/4:2:2、10/12-bit 与所有非 H.264（含 ProRes MOV）源不套用该矩阵，沿用既有 BGRA 路径**，保留跨解码器 RGB 舍入差异，适用范围写入 `tools/t54h_reference/README.md` 与 `src/wemm_video.h` 注释。
- **ProRes 4444 实测**：沿用 BGRA，原生像素 vs 官方 cos=0.999999（16,711/1,720,320 值差 ≤2 LSB）；跨解码器 `video_embeds` cos=0.997199 / token_min=0.896021，但真实服务最终向量对官方参考 cos=**0.999602658**（经真实 CPU FP32 塔 + ANE FP16 文本主干，≥0.999）；官方模型用原生像素复算最终向量为 0.999612，与实机吻合。隔离计算段 1.000000 证明塔实现本身精确。
- **Omni 0.9B 回归**：`WemmVideoRules::omni09b()` 默认 `exact_h264_444_yuv=false`，保留 T42 既有 AVFoundation BGRA + Pillow13/PyAV 规则；既有 Omni 离线回归 92/0 通过。

## 8. 验收命令与实际退出码（真实窗口）

所有真实引擎/trace 步骤在 lead 发放的 `【ZERO_ANE_PROCS GO】` 独占窗口运行；每次服务均按精确 PID SIGTERM 并确认退出码 0，`pgrep` 无残留。

```bash
# 1) 真实服务冷/热缓存 + 8 用例 + MRL + 拒绝/恢复（collector 写完 JSON/responses/logs）
/Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/t54h_reference/collect_evidence.py \
  --binary ./build/ghost-ane-embed --model-dir /Volumes/外挂/cache/wemm-embedding-2B-official \
  --reference-dir tools/t54h_reference/references/WeMM-Embedding-2B-video \
  --videos-dir tools/t54h_reference/videos \
  --work-dir /Volumes/外挂/cache/ghostane-t54h-evidence-work --out-dir docs/evidence \
  --prefix t54h-wemm-2b-video --samples 3 --long-samples 1                          # exit 0
# 2) 独立 numpy 向量复核
/Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/t54h_reference/compare_vectors.py \
  --responses docs/evidence/t54h-wemm-2b-video.responses.json \
  --reference-dir tools/t54h_reference/references/WeMM-Embedding-2B-video \
  --report docs/evidence/t54h-wemm-2b-video.compare.json                          # exit 0, ALL_PASSED=True
# 3) IOReport 空闲对照与真实视频 workload
./build/ane_trace --interval 50 --idle-ms 300 --output docs/evidence/t54h-wemm-2b-video.trace-sleep.json -- /bin/sleep 1   # exit 0
./build/ane_trace --interval 50 --idle-ms 300 --output docs/evidence/t54h-wemm-2b-video.trace-workload.json -- \
  /Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/t54h_reference/service_trace_workload.py \
  --exe ./build/ghost-ane-embed --model-dir /Volumes/外挂/cache/wemm-embedding-2B-official \
  --cache-dir /Volumes/外挂/cache/ghostane-t54h-evidence-work/cache-20261219T141515Z \
  --videos-dir tools/t54h_reference/videos --log docs/evidence/t54h-wemm-2b-video.trace-workload.log \
  --requests 8 --ready-idle-ms 1000                                              # exit 0, ok_video=8/8, service_exit=0
# 4) 运行期 IORegistry 采样（独立热进程 PID 42865；3 条真实视频后 ioreg；精确 PID SIGTERM exit 0）
ioreg -l -w0 -r -c H1xANELoadBalancer > docs/evidence/t54h-wemm-2b-video.ane-ioreg-during.txt  # 96 条本进程客户端
ioreg -l -w0 -r -c H11ANEIn > docs/evidence/t54h-wemm-2b-video.ane-ioreg-H11ANEIn.txt          # 23 行
# 收尾复查：pgrep -fl 'ghost-ane-embed|ane_trace' → 无匹配
```

采集说明：首次 collector 运行退出码 1 仅因采集脚本对 `image+video`/`audio+video` 混合拒绝的期望诊断子串沿用了 T42 文案，实际引擎已正确返回 HTTP 400 及自身诊断（`simultaneous video and image inputs are not supported` / `simultaneous video and separate audio inputs are not supported`）；修正脚本期望为实际诊断后完整重跑，最终产物来自 exit 0 的干净运行，未把失败尝试数字计入证据。

产物清单（`docs/evidence/`）：

- 说明与逐项证据：`t54h-wemm-2b-video.md`（本文件）
- 机器可读报告：`t54h-wemm-2b-video.json`；原始 HTTP 请求/完整响应：`t54h-wemm-2b-video.responses.json`；独立复核：`t54h-wemm-2b-video.compare.json` / `.compare.txt`
- 真实服务日志：`t54h-wemm-2b-video.service-cold.log`、`.service-warm.log`、`.service-ioreg-during.log`
- 硬件跟踪：`t54h-wemm-2b-video.trace-workload.json` / `.trace-workload.log`、`.trace-sleep.json`、`.ane-ioreg-during.txt`、`.ane-ioreg-H11ANEIn.txt`
- 离线：`t54h-wemm-2b-video.offline-tests.txt`、`.offline-unit.txt`、`.offline-video-audio-unit.txt`、`.omni-regression.txt`
- 外部工具与参考：`tools/t54h_reference/`（README、夹具、官方参考、采集/复核脚本）
