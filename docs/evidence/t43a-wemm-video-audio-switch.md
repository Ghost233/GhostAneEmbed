# T43a WeMM-Embedding-Omni-0.9B 视频音轨开关服务证据

- 工单：GhostAneEmbed #56 [T43a] 视频音轨开关（父项 Home Repo #13；用户故事 7）；Timeline tree=tree-612fa460725aa93b, tasks=issue-56
- 分支：issue/56-t43a-wemm-video-audio-switch（隔离 worktree；主 checkout、其他 worktree 与源模型目录全程未写入）
- 采集时间（UTC）：2026-12-19T04:02:23.463411+00:00；主机：macOS-27.2.1-arm64-arm-64bit / arm64（Apple M5 Pro）
- 最终原生二进制 SHA-256：1adf1e8675d2ea6d7e2fa76541273f119223a17fa59c2010cd36600b097ac148（与冷/热证据采集所用 `build/ghost-ane-embed` 一致）
- 原生 C++20 / Objective-C++ 引擎；运行时零 Python、零 ffmpeg 子进程、不链接私有 AppleNeuralEngine.framework（`otool -L` 只含系统 AudioToolbox/AVFoundation/CoreML 等公开框架）；Python/ffmpeg 仅用于外部官方参考、夹具生成、证据采集与独立 numpy 复核。

## 1. 输入版本、配置与实际档位

- 官方参考模型：tencent/WeMM-Embedding-Omni-0.9B（只读副本 `/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official`）。
- 官方参考实现：checkpoint 自带 `WeMMEmbeddingOmniProcessor` + `WeMMEmbeddingOmniModel`（torch 2.14.1 / transformers 5.11.0 / Python 3.12.15），外部验收 venv CPU FP32 前向；参考记录 `reference_device=cpu`、`reference_dtype=float32`。
- 参考采集器：`tools/wemm_video_audio_reference/generate_reference.py`；夹具生成：`make_videos.py`；参考目录 `tools/wemm_video_audio_reference/references/WeMM-Embedding-Omni-0.9B-video-audio`，参考 manifest SHA-256 `42086edc68d6dd80335b715d8ba209111c28b32a93572ec326be3658dbb58de9`，5 个视频用例；每个视频同时保存联合（含音轨）与仅画面两个官方 FP32 向量。
- 只读官方源文件（SHA-256；完整列表见参考 manifest `source_files`）：
  - `config.json` 6280 B `10311c0ed6d37e1f48528f5b16bcf23166bd9b26bbb0c1797747948bdf696939`
  - `model.safetensors` 1,921,263,018 B `31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34`
  - `tokenizer.json` 19,990,378 B `40e444c744512f423da4c8443c47c21e22ff76056ba4e9796a81c04c13a9daf0`
  - `processing_wemm_embedding.py` 137348 B `974566a2ea2857004062d5070d0d7f8be96d01e54dd9f9f9e343a61e49368591`
  - `media_loader.py` 35875 B `691b5d5d6f79960850589ec741597fe1a7b65dceacb17e1e9536c1550c95ec75`；`decode_worker.py` 18836 B `ee93d6876c85b1c532b904be7fe6c889bdb38a0fa3fa2e428368dc51b6254275`
  - `modeling_qwen3_5.py` 102901 B `16f68fbccbd5f81fdddf6a2f3f2d4ac5697d2a53fb3d734e1f0c999793ea8e4f`
- 官方联合视频音频规则（checkpoint `EmbeddingInputProcessor.prepare` / `ReadVideoAudio` / `decode_worker.py` / `_finalize_video_entry` 实测）：
  - 输入同一容器内恰好一条 video 与一条 audio：`video_audio` 路径，公共窗口 `start=max(video_start,audio_start)`、`end=min(audio_end,start+360s)`、`video_end=min(video_end,end)`；音频按 PyAV/PCM resample 到 16 kHz mono FP32，整段公共窗口送入 Whisper 特征提取（30 s/块、80 mel、3000 帧，每块 150 audio tokens，最多 12 块/1800 tokens）。
  - 视频在 `[start,video_end]` 按 `fps=min(1,64/duration)`、`frames=min(64,max(1,ceil(duration*fps-1e-7)))` 取样，源帧按最近 PTS 匹配，≤64 帧；奇数帧重复末帧到 `temporal_patch_size=2`；共享 8192-token 媒体预算 `visual_tokens=8192-audio_tokens`、`max_pixels=min(524288, visual_tokens*1024/groups)`，经 factor-32 -> factor-64 -> cap factor-32 的 smart resize 与 Qwen3VL patch/merge 布局。
  - 模板按官方 `split_into_groups_3vl([chunks*150],[grid_t],[(2/fps)/0.2])` 用 float32 floor 边界把 audio_pad 分配到每个 timestamped video 块；每块为 `<timestamp><|vision_start|><|video_pad|>×video_tokens<|audio_pad|>×group_tokens<|vision_end|>`；audio_pad 在 `get_rope_index_qwen3_5` 中是普通顺序文本位置，video_pad 保留每块 `1×grid_h/2×grid_w/2` MRoPE 网格。`ReadVideoAudio` 路径 `group_audio_by_pts=false`。
- 引擎实际档位（`t43a-wemm-video-audio-switch.json` / 冷启动日志）：`requested_quant=original`、`source_dtype=bf16-safetensors`、`effective_profile=ane-fp16+cpu-fp32`、24 层（18 GDN + 6 full attention）、96 个常驻私有 ANE kernel、64-token 有状态分块；GDN/注意力 softmax/门控/RoPE/RMSNorm/残差/池化在 CPU FP32 辅助。视频/音频 embedding 分别以 `<|video_pad|>`(248057) 与 `<|audio_pad|>`(248076) 掩码散射进入同一文本主干。
- 前端塔如实归因 **CPU FP32**（Accelerate `cblas_sgemm` + 标量 FP32）：视觉塔 12 层 ViT，153 个 BF16 张量 -> 402,371,584 B FP32，加载约 738 ms；音频塔 Whisper 12 层 + 2 层 Q-Former（1 query/10-frame window）+ `audio_proj 768→1024`，244 个 BF16 张量 -> 431,389,696 B FP32，加载约 1044 ms。没有把 CPU 塔冒充 ANE。
- 原生实现入口：`src/video_decode.mm`（AVFoundation 联合采样/PTS + AudioToolbox 16 kHz mono 音轨）、`src/wemm_video.{h,cpp}`（公共窗口/预算、float32 audio_pad 分组、联合模板、MRoPE 校验）、`src/wemm_vision.cpp`（联合多阶段预处理）、`src/wemm_embedding.{h,cpp}`（双塔 + 双 token 散射）、`src/embedding_http.cpp`（T38 共享 prompt 与 mixed batch AudioInVideo 传播）。
- 请求开关：`use_audio_in_video=true` 走上述联合编码；`false`/省略走 T42 纯视觉路径。要求 canonical prompt 中存在一个相邻的 `<|video|> <|audio|>` 对（HTTP 层自动追加或显式按该顺序），单独 `audio` + video、反向或分隔占位符、多音轨/无音轨/无视频轨、损坏媒体、远程 URL 均显式 400；无部分向量。

## 2. 夹具与两种官方参考对照

外部夹具与参考均为确定性只读输入；原生引擎不调用生成脚本。

| 夹具 | 容器 / 视频编码 / 音频 | 源 | 字节 | SHA-256 |
| --- | --- | --- | ---: | --- |
| video_motion_tone_2s.mov | H.264 High 4:4:4 qp0 64x64 / MOV + PCM s16le 16 kHz mono 2 s | 10 帧 @5 fps，2.0 s | 124062 | ad3816892bb957b3562f3eaf488ba5810e47101bfbdbd87700ffcf006e061d4e |
| video_chord_gradient_4s.mp4 | H.264 High 4:4:4 qp0 64x64 / MP4 + AAC 44.1 kHz stereo 4 s | 32 帧 @8 fps，4.0 s | 237378 | 894d0d191f2675a77a7a694cded69b133608c80cff91cb0c84bc7c1fe3dafe6c |
| video_resize_odd_3s.mov | ProRes 4444 96x64 / MOV + PCM s16le 16 kHz mono 3 s | 90 帧 @30 fps，3.0 s | 587811 | 2722bc6c271976f67bf67393410c1528a76ee8a7c17bff5d623002906baf211d |
| video_long_66f_64x64.mp4 | H.264 High 4:4:4 qp0 64x64 / MP4 + AAC 16 kHz mono 66 s | 66 帧 @1 fps，66.0 s | 843100 | f178f7d0222b01c008180f9906f0aae633f86dd7d17ce8bab0a2e1fa987646eb |
| video_no_audio_2s.mp4 | H.264 High 4:4:4 qp0 64x64 / MP4，无音轨 | 10 帧 @5 fps，2.0 s | 59506 | 254de250000ecc54ce2c091ec9b44c6006bba47c2bc47f32cb32bba4cd47a50d |
| audio_only_2s.m4a | AAC-only，无视频轨 | 2.0 s | 15069 | b11997ab82d81f05428d98957146baff7ce741564fac9b06fdfc819682fdd310 |

官方 reference 对每个用例运行 checkpoint 自身处理器两次：(a) 联合 `media=[{type:video_audio,path}]`；(b) 仅画面 `media=[{type:video,path}]`。两者各自保存 `final` / `visual_final`、`video_embeds`、`audio_embeds`、`pixel_values_videos`、`audio_feature`、`input_ids`、`position_ids` 及 trace。

| 用例（HTTP input） | 视频 | 官方联合取样 PTS / 联合 fps | 联合 grid / patches / video_pad | 音频块 / tokens / 分组 | 联合 tokens | 仅画面 tokens / video_pad | 联合 vs 仅画面官方余弦 |
| --- | --- | --- | --- | --- | ---: | --- | ---: |
| motion-joint-only: `{"video":...,"use_audio_in_video":true}` | MOV 2s | [0,1] / 1.0 | 1x4x4 / 16 / 4 | 1 / 150 / [150] | 168 | 18 / 4 | 0.472623 |
| motion-joint-array-text-first: `[{"text":"a moving tone and colour fields"},{"video":...,"use_audio_in_video":true}]` | MOV 2s | [0,1] / 1.0 | 1x4x4 / 16 / 4 | 1 / 150 / [150] | 175 | 25 / 4 | 0.769111 |
| chord-gradient-joint-text-mp4: text + video + true | MP4 AAC stereo 4s | [0,1,2,3] / 1.0 | 2x4x4 / 32 / 8 | 1 / 150 / [10,140] | 188 | 38 / 8 | 0.696673 |
| resize-odd-joint-explicit-middle: `before the clip <|video|> <|audio|> after the clip` | MOV ProRes 3s | [0,1,2]（奇数补末帧）/ 1.0 | 2x4x8 / 64 / 16 | 1 / 150 / [10,140] | 195 | 45 / 16 | 0.834187 |
| long-overflow-joint-array: `[{video:...,use_audio_in_video:true},{"text":"a long synthetic audiovisual sequence"}]` | MP4 AAC mono 66s | 64 帧源 PTS，跳过源帧 16/49，最近 PTS 规则 / 0.969697 | 32x4x4 / 512 / 128 | 3 / 450 / [10,10,10,11,...,131] | 872 | 422 / 128 | 0.749322 |

- 官方联合取样 PTS 与原生 AVFoundation 实际 PTS 在 5 用例均匹配；长用例 64 帧源 PTS、最近邻选择（含源帧 16/49 不被选中）与官方逐项一致。
- 原生 tokenizer 编码的联合模板与官方 `input_ids` 逐 token 完全相等（168/175/188/195/872），原生 `position_ids[3,1,L]` 与官方逐项完全相等；原生 `audio_group_tokens` 逐项匹配（含长用例 float32 周期 [10,10,10,11,...] 与末组 131）。

## 3. 离线计算段逐项结果（原生 C++ vs 官方 PyTorch FP32）

来自 `docs/evidence/t43a-wemm-video-audio-switch.blackbox-tests.txt` 的离线段（`GHOSTANE_WEMM_VIDEO_AUDIO_OFFLINE_ONLY=1` 时 79 checks / 0 failures；完整 132 checks 文件前 79 条为离线段）。「原生」是 AVFoundation+AudioToolbox 实际解码/预处理后送入原生 CPU FP32 塔；「计算段」是同一原生塔直接输入官方 `pixel_values_videos` / `audio_feature` 的隔离对照。

| 用例 | mel features vs 官方 (max_abs / cos) | 原生解码音频→音频塔 audio_embeds cos | 隔离音频塔官方 features (flat / token_min) | 原生像素 vs 官方 (max_abs / cos / slice_min) | 原生像素→视觉塔 video_embeds cos | 隔离视觉塔官方像素 (flat / token_min) |
| --- | --- | ---: | --- | --- | ---: | --- |
| video-motion-tone-joint-only | 0.000044 / 1.000000 | 1.000000 | 1.000000 / 1.000000 | 0.015686 / 0.999946 / 0.999946 | 0.999966 | 1.000000 / 1.000000 |
| video-motion-tone-joint-array-text-first | 0.000044 / 1.000000 | 1.000000 | 1.000000 / 1.000000 | 0.015686 / 0.999946 / 0.999946 | 0.999966 | 1.000000 / 1.000000 |
| video-chord-gradient-joint-text-mp4 | 0.160158 / 0.999999 | 0.999997 | 1.000000 / 1.000000 | 0.015686 / 0.999946 / 0.999946 | 0.999969 | 1.000000 / 1.000000 |
| video-resize-odd-joint-explicit-middle | 0.000053 / 1.000000 | 1.000000 | 1.000000 / 1.000000 | 0.007843 / 0.999999 / 0.999999 | 0.999997 | 1.000000 / 1.000000 |
| video-long-overflow-joint-array | 0.001691 / 1.000000 | 1.000000 | 1.000000 / 1.000000 | 0.015686 / 0.999945 / 0.999945 | 0.999978 | 1.000000 / 1.000000 |

- CPU FP32 音频塔隔离计算段在官方 `audio_feature` 上 flat/token_min 均 1.000000（要求 ≥0.9999）；CPU FP32 视觉塔隔离计算段在官方 `pixel_values_videos` 上均 1.000000（要求 ≥0.99999）。原生解码的 AAC 44.1 kHz stereo 路径 mel 最大差 0.16 但余弦 0.999999、音频塔输出余弦 0.999997，证明独立解码/重采样差异小且不破坏语义。
- 原生局部 H.264/ProRes 像素与官方 PyAV 有约 1–2 级 uint8 RGB 舍入差（cos ≥0.999945），原生塔输出仍 ≥0.999966。原生音频 PCM 路径 mel 基本逐值一致（4.4e-5）；长 AAC 路径 cos 1.000000。
- 数据 URI：`video_motion_tone_2s.mov` 与 `video_chord_gradient_4s.mp4` 的 `data:video/quicktime;base64` / `data:video/mp4;base64` 解出的帧索引、帧时间、RGB 与音频采样均与本地路径逐字节一致。

## 4. 真实引擎服务逐项结果（输入、预期、实际）

真实服务由 CLI 启动并通过 HTTP 驱动；官方参考由外部 PyTorch FP32 采集；余弦/范数/max_abs 由 `compare_vectors.py` 用独立 numpy 复核（`t43a-wemm-video-audio-switch.compare.json`，ALL_PASSED=True）。原始请求/响应见 `t43a-wemm-video-audio-switch.responses.json`。

| 用例（canonical text） | 预期 tokens / grid / video tokens / 实际 tokens | 联合 HTTP 200 余弦 / L2 范数 / max_abs | 路径=data URI | 仅画面 false/省略：余弦 / tokens / joint-vs-visual cos | 判定 |
| --- | --- | --- | --- | --- | --- |
| video-motion-tone-joint-only：`<|video|> <|audio|>` | 168 / 1x4x4 / 4 / 168 | 0.999681246 / 0.99960612 / 0.002991 | True | 0.999853601 / 18 / 0.475706 | PASS |
| video-motion-tone-joint-array-text-first：`a moving tone and colour fields <|video|> <|audio|>` | 175 / 1x4x4 / 4 / 175 | 0.999634421 / 0.99881281 / 0.003418 | True | 0.999738771 / 25 / 0.768947 | PASS |
| video-chord-gradient-joint-text-mp4：`a synthetic chord over a colour gradient <|video|> <|audio|>` | 188 / 2x4x4 / 8 / 188 | 0.999426324 / 0.99991803 / 0.003937 | True | 0.999664440 / 38 / 0.693939 | PASS |
| video-resize-odd-joint-explicit-middle：`before the clip <|video|> <|audio|> after the clip` | 195 / 2x4x8 / 16 / 195 | 0.999700320 / 1.00047057 / 0.003906 | True | 0.999555883 / 45 / 0.833369 | PASS |
| video-long-overflow-joint-array：`<|video|> <|audio|> a long synthetic audiovisual sequence` | 872 / 32x4x4 / 128 / 872 | 0.999647601 / 1.00011471 / 0.003418 | True | 0.999744737 / 422 / 0.744939 | PASS |

- 5/5 联合用例全部 HTTP 200、1024 维、有限值、L2 范数误差 ≤0.001187、对官方联合向量余弦 **0.999426–0.999700**（≥0.999）；同视频仅画面路径对官方仅画面向量余弦 **0.999556–0.999854**，tokens 18/25/38/45/422；联合与仅画面余弦 0.476–0.833（明显不同向量，证明确实编码音轨）。
- 5 条本地路径与 5 条 data URI 联合响应逐字节一致；`use_audio_in_video=false` 首用例与省略字段的仅画面响应逐字节一致（T42 路径保持）。
- mixed batch：`{"input":["hello",{"video":"...video_motion_tone_2s.mov","use_audio_in_video":true}]}` HTTP 200，返回 2 个向量；第二个视频向量对官方联合余弦 0.999681、usage prompt_tokens=174（15 token "hello" + 168-9? 实际按模板），证明 `embedding_http.cpp` mixed-batch 正确携带 AudioInVideo 媒体项。

### 4.1 MRL（首用例 video-motion-tone-joint-only）

| dimensions | HTTP | 响应宽度 | 对官方 1024 final 前 d 维重归一化余弦 | L2 范数 | 判定 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 64 | 200 | 64 | 0.999848768 | 1.00029994 | PASS |
| 128 | 200 | 128 | 0.999802543 | 1.00010650 | PASS |
| 256 | 200 | 256 | 0.999731456 | 0.99946612 | PASS |
| 512 | 200 | 512 | 0.999695133 | 1.00037328 | PASS |
| 1024 | 200 | 1024 | 0.999681246 | 0.99960612 | PASS |

所有维度 `usage.prompt_tokens=168`；`/props` 报告 `normalization=bf16_prefix`、`output_dimensions=1024`、`mrl_dimensions=[64,128,256,512,1024]` 及 modalities `[text,image,video,audio]`。

## 5. 拒绝行为、边界与恢复

真实服务同进程内 16 项拒绝全部 HTTP 400 且诊断命中预期（完整请求/响应/实际错误见 `t43a-wemm-video-audio-switch.json` 的 `rejections`）：

| 用例 | 输入要点 | 实际 HTTP 与诊断要点 | 判定 |
| --- | --- | --- | --- |
| no-audio-video-with-use-audio-true | 无音轨 MP4 + true | 400 `use_audio_in_video=true ... video file has no decodable audio track` | PASS |
| audio-only-container-with-use-audio-true | AAC-only m4a + true | 400 `no decodable video track` | PASS |
| corrupt-local-video-with-use-audio-true | 非视频内容临时 mp4 + true | 400 `use_audio_in_video=true ... no decodable audio track`（ExtAudioFile 打不开容器，显式拒绝） | PASS |
| corrupt-data-uri-with-use-audio-true | 坏 base64 解码的 data:video/mp4 + true | 400 `joint video-audio data URI ... no decodable audio track` | PASS |
| remote-http-video / remote-https-video | http/https URL + true | 400 `remote video URL is not supported ... never downloads remote media` | PASS |
| missing-local-file | 不存在路径 + true | 400 `video file not found` | PASS |
| unsupported-uri-scheme | `file:///tmp/t43a.mp4` | 400 `unsupported video URI scheme` | PASS |
| invalid-base64 | data:video base64 `***` | 400 `base64 payload length must be a multiple of 4` | PASS |
| nonboolean-toggle | `"use_audio_in_video":"yes"` | 400 `'use_audio_in_video' must be a boolean` | PASS |
| toggle-without-video | 仅 text + true | 400 `'use_audio_in_video' requires a 'video' field` | PASS |
| toggle-true-with-separate-audio | video+audio+true | 400 `... omit the separate 'audio' field` | PASS |
| audio-and-video-mixed-fields | 同 flat 对象 video+audio | 400 `simultaneous video and separate audio inputs are not supported ... omit 'audio' and use use_audio_in_video=true` | PASS |
| explicit-reversed-audio-video-pair | text `<|audio|> over <|video|>` + true | 400 `requires one adjacent <|video|> <|audio|> pair in that order (found reversed or separated markers)` | PASS |
| explicit-separated-video-audio-pair | text `<|video|> text <|audio|>` + true | 400 `requires one adjacent <|video|> <|audio|> pair in that order (markers are separated by text)` | PASS |
| explicit-video-only-placeholder-appended-audio | text `video <|video|> only` + true（HTTP 追加 audio 在尾部，不相邻） | 400 `requires one adjacent pair ...` | PASS |

- 拒绝后恢复：同一首联合请求重新返回 HTTP 200，且响应体与最初冷启动首联合响应逐字节一致：True。
- 纯文本请求在全部请求/拒绝前后均 HTTP 200 且响应逐字节一致（SHA-256 `a32f1b890f6b7b3aa9ec6223096eafa8f5cd92647a299fd02a879bb9d1fe7f16`）。
- 无音轨/损坏/纯音频容器不会静默回退到视觉-only 或文本；远程 URL 永不下载；数据 URI 仅写临时目录后由原生离线框架读取。

## 6. 启动、缓存、内存、延迟与设备分解

| 指标 | 冷启动（新缓存 `cache-20261219T040223Z`，miss_prepared） | 热启动（同缓存目录，hit） |
| --- | --- | --- |
| 进程启动→`/health` 200 | 21068.5 ms | 15051.7 ms |
| 加载期 503 loading 采样 | 有（HTTP 503 `model is loading`） | 有 |
| tokenizer_load_ms | 322.4 | 332.4 |
| weight_prepare_ms | 5723.1 | 2180.1 |
| weights_hash_ms | 1524.4 | 0.0 |
| cache_read_ms / cache_write_ms | 0.0 / 689.1 | 388.3 / 0.0 |
| cache_hit / cache_status / cache_key | false / miss_prepared / b7aacfe4…a576 | true / hit / b7aacfe4…a576 |
| ane_compile_ms（96 kernel 累计） | 9710.9 | 9630.7 |
| ane_load_ms（96 kernel 累计） | 1226.3 | 966.5 |
| total_prepare_ms（含 tokenizer） | 21025.3 | 15006.5 |
| 文本主干准备完成峰值 RSS | 1484.6 MB | 840.9 MB |
| 首联合请求墙钟 / 与冷启动响应逐字节一致 | 10593.1 ms / baseline | 6241.6 ms / True |

- 缓存键 `b7aacfe4beafa0d0cffc198849a862cc81ef73f1d18dba54c209693303a8a576`；冷启动真实写入 995,229,696 B FP16 prepared blobs 到外部证据工作目录缓存；热启动命中并复用。私有 ANE in-memory model 编译/加载仍在每个进程内执行，因此 warm startup 仍约 15 s，不宣称热启动大幅提速；缓存只省去源读取/准备与 blob 写入。此次为独占 ANE 窗口，但主机上其他工单的非 ANE CPU 构建/测试并行收尾，故只记录原始墙钟，不将这些数值宣称为优化后性能基线。

### 6.1 逐用例延迟（真实 HTTP 客户端墙钟，单流有效吞吐=1/客户端均值）

| 用例 | tokens | chunks / ANE kernel 评估 | video tokens | audio tokens | 样本数 | p50 ms | p95 ms | p99 ms | 均值 ms | 最小/最大 ms | 单流有效吞吐 req/s |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| video-motion-tone-joint-only | 168 | 3 / 288 | 4 | 150 | 5 | 10201.13 | 11475.84 | 11583.00 | 9640.27 | 7209.46 / 11609.79 | 0.104 |
| video-motion-tone-joint-array-text-first | 175 | 3 / 288 | 4 | 150 | 5 | 8287.38 | 13011.18 | 13747.39 | 8440.48 | 4373.11 / 13931.44 | 0.118 |
| video-chord-gradient-joint-text-mp4 | 188 | 3 / 288 | 8 | 150 | 5 | 3485.27 | 4710.89 | 4725.28 | 3876.79 | 3170.40 / 4728.87 | 0.258 |
| video-resize-odd-joint-explicit-middle | 195 | 4 / 384 | 16 | 150 | 5 | 3563.30 | 3614.61 | 3622.84 | 3489.64 | 3272.08 / 3624.90 | 0.287 |
| video-long-overflow-joint-array | 872 | 14 / 1344 | 128 | 450 | 3 | 17242.37 | 19764.08 | 19988.23 | 17600.54 | 15514.97 / 20044.27 | 0.057 |

### 6.2 执行设备与耗时分解（每例首次主请求的服务日志；完整字段见 JSON）

| 用例 | decode_ms | preprocess_ms | features_ms | vision_forward_ms | audio_forward_ms | ANE forward_ms | ANE eval / pack / unpack ms | CPU aux ms | total_ms | 峰值 RSS MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| video-motion-tone-joint-only | 4389.2 | 0.191 | 1955.0 | 463.59 | 2627.9 | 1125.6 | 262.1 / 102.7 / 211.9 | 540.5 | 10568.0 | 1484.6 |
| video-motion-tone-joint-array-text-first | 457.8 | 0.049 | 2313.5 | 481.12 | 3997.9 | 2515.5 | 341.2 / 634.1 / 715.2 | 801.1 | 9772.5 | 1484.6 |
| video-chord-gradient-joint-text-mp4 | 175.4 | 0.065 | 1250.3 | 181.31 | 2041.5 | 1151.5 | 178.7 / 129.4 / 257.2 | 578.0 | 4802.4 | 1484.6 |
| video-resize-odd-joint-explicit-middle | 68.8 | 0.279 | 1120.3 | 84.82 | 1349.7 | 688.4 | 113.7 / 75.9 / 126.8 | 367.9 | 3314.2 | 1484.6 |
| video-long-overflow-joint-array | 200.7 | 0.702 | 3374.3 | 274.22 | 4104.8 | 3459.2 | 502.4 / 308.1 / 551.9 | 2082.5 | 11415.7 | 1484.6 |

- 所有联合请求日志均明确区分：`wemm video audio ok: toggle=use_audio_in_video=true device=cpu profile=cpu-fp32 vision_device=cpu audio_device=cpu ... vision_blocks=12 audio_whisper_layers=12 audio_qformer_layers=2`；请求行 `wemm video audio request ok: ... video_tokens=... audio_tokens=... audio_groups=... text_trunk_device=privateANE+CPU text_profile=ane-fp16+cpu-fp32 vision_device=cpu audio_device=cpu ... ane_layers=24`。GPU 未使用；文本主干真实经 ANE，视觉/音频塔与特征提取明确 CPU FP32。首用例 decode_ms=4389 ms 为 AVFoundation/AudioToolbox 首次初始化异常值，后续同用例样本墙钟 p50 约 10.2 s（仍受 CPU 特征/双塔与分块 ANE 主导）；不据此宣称设备加速比。

## 7. 外部硬件跟踪与运行期 IORegistry 交叉证据

- **IOReport**：外部 `build/ane_trace` dlopen 系统 IOReport（无需 root/Python 运行时），真实 warm 服务以 `/Volumes/外挂/cache/ghostane-t43a-cache` 启动（trace 日志准备行 `cache_hit=true`），就绪空闲 1000 ms 后发送 8 次真实联合请求（循环：MOV PCM 2s、MP4 AAC stereo 4s+text、有序数组 ProRes odd3s、长 66s/3 块/872 tokens），最后 1 条文本请求并 SIGTERM。驱动 `t43a-wemm-video-audio-switch.trace-workload.log`：ready_ms=10154.5、8/8 joint HTTP 200、文本 200、请求墙钟 [3716.4, 3387.0, 3445.6, 11528.6, 3995.9, 3719.9, 3567.5, 12146.8] ms、总 wall 56723.2 ms、service_exit=0；服务日志中 8 条 `wemm video audio ok` / `wemm video audio request ok`（188/191/... tokens，chunks 3–14）。
- trace JSON `t43a-wemm-video-audio-switch.trace-workload.json`：host Apple M5 Pro / Mac17,8 / macOS 27.2.1 26B131；interval 50 ms；child_exit_code=0；idle 窗口 352.6 ms / 1 sample；workload 窗口 57488.3 ms / 557 samples / 17 channels。workload 窗口 PMP0 关键计数：
  - PMP0 / AF BW / ANE L0 RD  delta=228131 events；L1 RD delta=228132
  - PMP0 / DCS BW / ANE L0 RD delta=228131；L1 RD delta=228131
  - PMP0 / DCS Floor / ANE-DCS-BW delta=1378407710
  - PMP0 / SOC Floor / ANE-LNK0-AF-BW delta=1378407705；LNK1 delta=1378407704
  - PMP0 / SOC-NI Util BW / SOC-NI8 ANE UP delta=6848；SOC-NI9 ANEXL U delta=6392
- IOReport 是整机计数，窗口同时覆盖服务启动的 ANE 编译/加载与 8 次联合 + 1 次文本推理，不能单独归因某条请求或 CPU 音/视频塔；它与日志内核评估次数（288/384/1344 等）及下述 IORegistry 本进程客户端记录交叉，证明真实联合请求期间文本主干确实经过 ANE。
- **运行期 IORegistry**：独立 warm 进程 PID **19446**（`ioreg_workload.py`，ready_ms=14889.4），发送 3 条真实联合请求（MOV PCM only；MP4 AAC stereo+text；有序数组 ProRes odd3s），全部 HTTP 200 且响应含 embedding，墙钟 [5619.6,5091.7,9558.7] ms；请求后、进程存活时采集 `H1xANELoadBalancer` 与 `H11ANEIn`。快照 `t43a-wemm-video-audio-switch.ane-ioreg-during.txt`（44,958 B）命中 `IOUserClientCreator = "pid 19446, ghost-ane-embed"` **96 条**（24 层 ×4 常驻 kernel 的整组客户端）；`H11ANEIn` 23 行：`H11ANEIn / com.apple.driver.AppleH16ANEInterface`、`IOExclaveProxy = Yes`、`IONameMatch = "ane,t8132exclave"`、`DeviceProperties ANEDevicePropertyANEVersion=256 / ANEMinorVersion=17 / ANECores=16 / ArchitectureTypeStr="h17"`、`"FirmwareLoaded" = Yes`。随后仅对精确子 PID 19446 SIGTERM，service_exit=0；当前无残留 ghost 进程。运行摘要 `t43a-wemm-video-audio-switch.ioreg-summary.json`：requests=3、http_200_embedding=3、balance_pid_creator_hits=96、h11_snapshot_lines=23、h11_firmware_loaded=true、all_passed=true。
  - 说明：`ioreg_workload.py` 首次运行因布尔检查写法只匹配无引号 `FirmwareLoaded = Yes`，而实际键为带引号 `"FirmwareLoaded" = Yes`，脚本以 1 退出（服务自身 exit0、96 客户端与 3/3 HTTP200 都已完成）；已修复脚本解析并用保存的原始 H11 快照重算摘要字段，未重跑服务或伪造采样。最终脚本对引号/无引号两种格式均识别。

## 8. 验收命令与实际退出码

以下为本任务实际执行的关键命令（外部 Python/ffmpeg 仅用于夹具、参考、采集与 numpy 复核；引擎运行时零 Python/ffmpeg）。所有真实 ANE 步骤均在 lead 发放的零争用独占窗口内串行运行。

```bash
# 1) 外部夹具 + 官方 PyTorch FP32 参考（CPU，无 ANE）
HOME=/tmp/ghostane-t43a-home ... /Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/wemm_video_audio_reference/make_videos.py        # exit 0
HOME=/tmp/ghostane-t43a-home ... /Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/wemm_video_audio_reference/generate_reference.py \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --out-dir tools/wemm_video_audio_reference/references/WeMM-Embedding-Omni-0.9B-video-audio    # exit 0, 5 cases × joint+visual
# 2) 离线原生单测 / 黑盒（无 ANE）
./build/wemm_video_audio_tests                                       # exit 0, 51 checks / 0 failures
HOME=/tmp/ghostane-t43a-home ... GHOSTANE_WEMM_VIDEO_AUDIO_OFFLINE_ONLY=1 ./build/wemm_video_audio_blackbox_tests \
  ./build/ghost-ane-embed /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  tools/wemm_video_audio_reference/references/WeMM-Embedding-Omni-0.9B-video-audio \
  tools/wemm_video_audio_reference/videos /Volumes/外挂/cache/ghostane-t43a-cache    # exit 0, 79 checks / 0 failures
ctest --test-dir build -R '^(wemm_video_audio|shared_media_http|wemm_video|wemm_audio)$' --output-on-failure
  # exit 0, 4/4 passed (wemm_video 0.03s, wemm_video_audio 0.03s, wemm_audio 3.95s, shared_media_http 0.02s)
# 3) 真实服务黑盒（独占 ANE 窗口）
HOME=/tmp/ghostane-t43a-home ... ./build/wemm_video_audio_blackbox_tests ./build/ghost-ane-embed \
  /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  tools/wemm_video_audio_reference/references/WeMM-Embedding-Omni-0.9B-video-audio \
  tools/wemm_video_audio_reference/videos /Volumes/外挂/cache/ghostane-t43a-cache       # exit 0, 132 checks / 0 failures
# 4) 冷/热证据采集 + 独立 numpy 复核
HOME=/tmp/ghostane-t43a-home ... /Volumes/外挂/cache/wemm-ref-venv/bin/python -B \
  tools/wemm_video_audio_reference/collect_evidence.py --binary ./build/ghost-ane-embed \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --reference-dir tools/wemm_video_audio_reference/references/WeMM-Embedding-Omni-0.9B-video-audio \
  --videos-dir tools/wemm_video_audio_reference/videos \
  --work-dir /Volumes/外挂/cache/ghostane-t43a-evidence-work --out-dir docs/evidence \
  --prefix t43a-wemm-video-audio-switch --samples 5 --long-samples 3                        # exit 0
HOME=/tmp/ghostane-t43a-home ... /Volumes/外挂/cache/wemm-ref-venv/bin/python -B \
  tools/wemm_video_audio_reference/compare_vectors.py \
  --responses docs/evidence/t43a-wemm-video-audio-switch.responses.json \
  --reference-dir tools/wemm_video_audio_reference/references/WeMM-Embedding-Omni-0.9B-video-audio \
  --report docs/evidence/t43a-wemm-video-audio-switch.compare.json \
  --collected-report docs/evidence/t43a-wemm-video-audio-switch.json                       # exit 0, ALL_PASSED=True
# 5) IOReport 硬件跟踪（真实联合 8 连发 + 1 文本）
HOME=/tmp/ghostane-t43a-home ... ./build/ane_trace --interval 50 --idle-ms 300 \
  --output docs/evidence/t43a-wemm-video-audio-switch.trace-workload.json -- \
  /Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/wemm_video_audio_reference/service_trace_workload.py \
  --exe ./build/ghost-ane-embed --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --cache-dir /Volumes/外挂/cache/ghostane-t43a-cache --videos-dir tools/wemm_video_audio_reference/videos \
  --log docs/evidence/t43a-wemm-video-audio-switch.trace-workload.log --requests 8 --ready-idle-ms 1000
  # exit 0, ok_joint=8/8, text_status=200, service_exit=0
# 6) 运行期 IORegistry：独立 warm 进程 PID 19446；3/3 joint HTTP200，96 条本进程客户端，H11 FirmwareLoaded=Yes，service_exit=0
#    ioreg_workload.py 首次退出码 1 仅因引号字段解析（见第 7 节说明）；原始快照与修正后 ioreg-summary.json all_passed=true。
# 7) 二进制链接/差异卫生
otool -L build/ghost-ane-embed      # 无 AppleNeuralEngine.framework；含系统 AVFoundation/AudioToolbox/CoreML
git diff --check                    # exit 0
```

- 调试与重跑说明：首次真实黑盒运行 132 checks 中仅 1 项失败——测试对「同 flat 对象 audio+video」的后端诊断期望仍是旧文案 `cannot mix 'audio' and 'video'`，实际新诊断 `simultaneous video and separate audio inputs are not supported ... omit 'audio' and use use_audio_in_video=true` 已正确返回 400；修正测试与采集器期望后重跑，黑盒 132 checks / 0 failures exit 0，采集器 exit 0。首轮采集中途因应用同一期望修正而过早 SIGTERM 精确 PID 并清理未完成的 cold cache 目录，最终证据来自修正后的完整新冷/热采集；没有将失败尝试计入 PASS。
- 产物清单（`docs/evidence/`）：`t43a-wemm-video-audio-switch.md`（本文件）、`.json`（机器可读报告：逐项输入/预期/实际、日志分解、拒绝/恢复、冷热、MRL）、`.responses.json`、`.compare.json`、`.service-cold.log` / `.service-warm.log`、`.blackbox-tests.txt`（132 checks）、`.ctest.txt`、`.trace-workload.json` / `.trace-workload.log`、`.ane-ioreg-during.txt` / `.ane-ioreg-H11ANEIn.txt` / `.ioreg-summary.json` / `.service-ioreg-during.log`。

## 9. 范围边界与已知限制

- 本工单交付 WeMM-Embedding-Omni-0.9B 的 `use_audio_in_video=true|false` 视频音轨开关：同一本地/数据 URI 视频在 true 下离线解码其自身音轨、按官方采样率/30 s 窗长/Whisper 特征 + 2 层 Q-Former/audio_proj、官方 timestamp 模板/audio_pad 分配/MRoPE 与文本主干联合编码；false/省略保持 T42 纯视觉语义并各有官方仅画面参考对照。
- 仅支持每请求一个视频（可带文本、有序数组、mixed string/object batch）；要求 muxed 容器恰一条 video + 一条 audio track；无音轨、纯音频容器、损坏/缺失、远程 URL、独立 audio 字段同时给 video、反向/非相邻显式占位符均显式 400。messages 音视频部分/图音文交错仍未实现（T43b）；其他 WeMM 型号与长上下文/MRL 跨型号汇总归 T50+/T24/T55。
- 音/视频特征与两塔全部 CPU FP32，文本主干私有 ANE；未对前端塔做 ANE/GPU 优化。长 66s 用例 872 tokens/14 chunks/1344 kernel 评估的延迟显著高于短用例，符合 CPU 音频 3 块 + 14 状态分块成本；未宣称批量有效吞吐超过单流数据，也未做并发批量验证。
- 小分辨率合成夹具覆盖 MP4/MOV、PCM/AAC、AAC 44.1 kHz stereo→16 kHz mono、ProRes odd-frame resize、最长 66 s/max_frames=64/3 audio chunks/float32 分组边界；不宣称覆盖所有容器/编解码/HDR/旋转/超 360 s 截断、超高分辨率视觉预算或音频 1800-token 上限的完整实测。官方 max_audio_seconds=360 的窗口/预算逻辑由纯单测覆盖。
- 外部参考/夹具/证据脚本都放在 `tools/wemm_video_audio_reference/` 并配有独立 README；复现命令不依赖安装 Python 到运行时。
