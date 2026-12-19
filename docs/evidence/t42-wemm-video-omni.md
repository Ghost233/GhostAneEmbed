# T42 WeMM-Embedding-Omni-0.9B 视频（无音轨）服务证据

- 工单：GhostAneEmbed #55 [T42] Omni 0.9B 视频（父项 Home Repo #13；对应用户故事 7）；Timeline tree=tree-612fa460725aa93b, tasks=issue-55
- 分支：issue/55-t42-wemm-omni-video（隔离 worktree；主 checkout 与源模型目录只读，未写入）
- 采集时间（UTC）：2026-12-19T01:56:02.360741+00:00；主机：macOS-27.2.1-arm64-arm-64bit / arm64（Apple M5 Pro）
- 最终原生二进制 SHA-256：3c73ed9bd27a298f4a7970875d69afc8a8592295d1a3720beb3763f9e84d7c11（与证据采集所用 `build/ghost-ane-embed` 一致）
- 原生 C++20 / Objective-C++ 引擎；运行时零 Python 依赖、零 ffmpeg 子进程、不链接私有 AppleNeuralEngine.framework；Python/ffmpeg 仅用于外部官方参考、夹具生成、证据采集与独立 numpy 复核。

## 输入版本、配置与实际档位

- 官方参考模型：tencent/WeMM-Embedding-Omni-0.9B（本地只读副本 `/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official`，全程未写入）
- 官方参考实现：官方 checkpoint 自带 `WeMMEmbeddingOmniProcessor` + `WeMMEmbeddingOmniModel`（torch 2.14.1 / transformers 5.11.0 / Python 3.12.15），外部验收 venv CPU FP32 前向；参考采集记录 `reference_device=cpu`、`reference_dtype=float32`。
- 参考采集器：`tools/wemm_video_reference/generate_reference.py`；夹具生成：`tools/wemm_video_reference/make_videos.py`；参考目录 `tools/wemm_video_reference/references/WeMM-Embedding-Omni-0.9B-video/`，参考 manifest SHA-256 `8bba52164af061f1b3b391242cd62565d2a344136eda1d1a90d779da9d1f04af`，8 个用例。
- 官方源文件（只读，SHA-256 与字节数；完整列表见参考 manifest `source_files`）：
  - `config.json`: 6280 bytes, sha256=10311c0ed6d37e1f48528f5b16bcf23166bd9b26bbb0c1797747948bdf696939
  - `model.safetensors`: 1921263018 bytes, sha256=31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34
  - `tokenizer.json`: 19990378 bytes, sha256=40e444c744512f423da4c8443c47c21e22ff76056ba4e9796a81c04c13a9daf0
  - `processing_wemm_embedding.py`: 137348 bytes, sha256=974566a2ea2857004062d5070d0d7f8be96d01e54dd9f9f9e343a61e49368591
  - `media_loader.py`: 35875 bytes, sha256=691b5d5d6f79960850589ec741597fe1a7b65dceacb17e1e9536c1550c95ec75
  - `modeling_qwen3_5.py`: 102901 bytes, sha256=16f68fbccbd5f81fdddf6a2f3f2d4ac5697d2a53fb3d734e1f0c999793ea8e4f
  - `video_preprocessor_config.json`: 385 bytes, sha256=7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13
  - `tokenizer_config.json` 1129 / `preprocessor_config.json` 390 / `processor_config.json` 151 / `embedding_output.py` 7360 / `modeling_wemm_embedding.py` 1392 / `inference.py` 3043 等完整见 manifest。
- 官方视频规则（`config.json` 的 `embedding_inference` 与 checkpoint 处理器实测）：`max_frames=64`、`default_sample_fps=1.0`、`pure_video_timestamp_policy=source_frame_index_over_source_fps`、`temporal_patch_size=2`、`spatial_merge_size=2`、`patch_size=16`；路径视频经官方 `qwen_vl_utils.fetch_image`（checkpoint 覆盖版）`smart_resize(height,width,factor=64,min_pixels=4096,max_pixels=262144)` 后 Pillow 13 BICUBIC uint8 缩放；归一化 `(v-127.5)/127.5`；时间戳为源帧索引/源 fps 的逐 temporal pair 平均值（奇数帧重复末帧）格式化为 `<{:.1f} seconds>`。
- 引擎实际档位：文本主干 24 层（18 层 GDN linear_attention + 6 层 full_attention）全部线性投影与 MLP 运行在真实私有 ANE（FP16 weight profile `ane-fp16`，64-token 固定空间桶，96 个常驻 kernel），视频输入按有状态分块执行（66/71/72/73 tokens→2 chunks/192 kernel 评估，38/44/18 tokens→1 chunk/96，418 tokens→7 chunks/672）；GDN 递推、注意力 softmax/门控、RoPE、RMSNorm、残差、池化在 CPU FP32 辅助。视频 embedding 以 `[[video_pad]]`(248057) 掩码散射进入文本主干。
- 视频视觉塔与投影实际执行设备：**CPU FP32**（Accelerate `cblas_sgemm` + 标量 FP32 数学）。12 层 ViT（patch embed Conv3d 等价线性、2-D 插值位置嵌入、每 temporal slice 双向注意力、3072→3072→1024 merger/projector）全部在 CPU 执行；153 个 BF16 视觉张量从只读 safetensors 无损升位 FP32，共 402,371,584 bytes。从不虚报视觉塔为 ANE/GPU。
- 原生视频前端：`src/video_decode.mm`（AVFoundation 离线解码本地 MP4/MOV/M4V 与 `data:video/...;base64`，逐帧计数+官方采样）；`src/wemm_video.cpp`（采样索引、源帧时间戳 pair 平均、原生 `<|video|>` 模板、逐 block 3-D MRoPE）；`src/wemm_vision.cpp`（factor-64 smart_resize、Pillow 13 两遍 uint8 bicubic、temporal patch 布局、grid_t≥1 视觉塔）。
- 请求格式：`POST /v1/embeddings` 扁平 `input` 支持 `{"video":...}`、`{"video":...,"text":"..."}` 或有序扁平对象数组 `[{"video":...},{"text":"..."}]`；文本含 `<|video|>` 时保持位置，否则按扁平顺序追加（仅视频时为 `<|video|>`）。`/props` 与 `/v1/models` 声明 `modalities=["text","image","video","audio"]`（只读 safetensors 同时含视觉 `model.visual.*` 与音频 `model.audio.*` 权重；T40/T41 模态断言已按接入视频后回归更新）。响应 `effective_profile=ane-fp16+cpu-fp32`、`requested_quant=original`、`source_dtype=bf16-safetensors`、`normalization=bf16_prefix`。
- T42 边界：本单只处理无音轨视频（所有视频夹具均只有一条 video stream、无 audio stream）；`use_audio_in_video=true` 与音视频联合编码留给 T43a，本构建显式 HTTP 400 拒绝；`use_audio_in_video=false` 或省略按仅画面编码，响应与不带该字段逐字节一致。

## 夹具与无音轨/多帧对照口径

| 夹具 | 编码/容器 | 源帧数 / fps / 时长 | 字节 | SHA-256 | 官方采样帧索引 → 可选帧 | 目标尺寸 | grid | patches / video tokens |
| --- | --- | --- | ---: | --- | --- | --- | --- | --- |
| video_gradient_41f_64x64.mp4 | H.264 High 4:4:4 qp0 / MP4，无音轨 | 41 / 5 / 8.2 s | 238054 | 40ce166fe12d0823394a463c408956e876fe968292eb4ccfa3c63bdf52df8731 | [0,5,10,15,20,25,30,35,40] → 9 帧 | 64x64 | 5x4x4 | 80 / 20 |
| video_resize_3f_96x64.mov | ProRes 4444 / MOV，无音轨 | 63 / 30 / 2.1 s | 343204 | 4790dc8a921e74ba50cbc922699da732d1b0a2ef1f9a41a572d74b4fc896a2d5 | [0,30,60] → 3 帧（奇数补末帧） | 128x64 | 2x4x8 | 64 / 16 |
| video_short_2f_64x64.mp4 | H.264 High 4:4:4 qp0 / MP4，无音轨 | 48 / 24 / 2.0 s | 278694 | a71f3723e9d593298ee87def46080507d25425a7ef0be5cf4db936a73307ee0d | [0,24] → 2 帧 | 64x64 | 1x4x4 | 16 / 4 |
| video_overflow_64f_64x64.mp4 | H.264 High 4:4:4 qp0 / MP4，无音轨 | 150 / 2 / 75.0 s | 870825 | 72a2f81a20d0b420dbc077bb448a7fec63b0059a55abb66a58f1e027d430dd4c | 初采 75 帧 > max_frames=64 → 均匀 [0,2,5,7,...,147,149] → 64 帧 | 64x64 | 32x4x4 | 512 / 128 |
| audio_only_2s.m4a | AAC-only，无视频轨 | 2.0 s | 17576 | — | 仅用于“无视频资源”拒绝 | — | — | — |

- **无音轨视频 vs 多帧输入官方对照**：`generate_reference.py` 对每个用例同时运行两条官方输入路径——(a) 路径视频 `media=[{type:video,path}]`（官方 `load_video_frames/PyAV` 采样 + 路径 resize），(b) 将同一批 PyAV 解码采样 RGB 帧作为显式多帧输入 `media=[{type:video,frames:[T,H,W,3],sample_fps=1.0,frame_timestamps:[...]}]`（官方 `_sampled_video/_DecodedVideo` 路径）。生成器逐用例断言两条路径的 `pixel_values_videos`、`input_ids`、`video_grid_thw`、`position_ids` 完全相等，并分别跑官方 FP32 CPU 前向。8 个用例全部 `final_cosine_vs_path=1.000000000`，显式多帧 token 用量与路径视频相同（66/72/71/73/38/18/418/44）。
- **帧顺序与 token 用量**：实测日志 `frame_indices` 与 manifest 逐项相等（如 41 帧 5 fps → [0,5,10,...,40]；150 帧 2 fps 溢出 → 均匀 64 帧）；`token_timestamps` 为源时间对平均（如 [0.5,2.5,4.5,6.5,8.0]、[0.5,2.0]）；`rendered_timestamps` 精确匹配官方的顺序替换结果，包括 64 帧溢出用例官方 `_replace_first_media_placeholder` 顺序搜索产生的可观察时间戳串（官方 PyTorch 输出原样逐 token 复现，不被人为排序）。
- 说明：官方 `_DecodedVideo` 路径先 factor-64 再 factor-32 resize；对以上 4 个夹具，因子 32 的第二次 `smart_resize` 为恒等，因此显式多帧与路径视频像素逐值相等（生成器断言）。

## 汇总

- 离线计算段（原生 C++，无 Python/ANE）：`GHOSTANE_WEMM_VIDEO_OFFLINE_ONLY=1 wemm_video_blackbox_tests` 92 checks / 0 failures；`wemm_video_tests` 58 checks / 0 failures。8 用例 `input_ids` 与 `position_ids[3,1,L]` 与官方逐 token 相等；CPU FP32 视觉塔在官方 `pixel_values_videos` 上隔离计算段 flat / token cosine 全部 **1.000000**；原生 AVFoundation/预处理的 `pixel_values` 对 PyAV/官方路径因跨解码器 RGB 舍入（H.264 High 4:4:4 最多约 2 个 uint8 级）整体 cosine ≥0.999945、逐 temporal slice ≥0.999943，视觉塔 `video_embeds` flat cosine ≥0.999956（token min 最低 0.999336，64 帧溢出夹具）。
- 真实引擎服务（`ghost-ane-embed`）：8 用例 × 本地路径/`data:video/...;base64` URI = 16 条 HTTP 200；全部有限值、1024 维、L2 范数误差 ≤ 0.001315、对官方 PyTorch FP32 路径视频参考与多帧参考余弦 **≥ 0.999659993**（最小 `video-mp4-explicit-middle` 0.999659993，最大绝对差 0.002808），路径与 data URI 响应逐字节一致。真实服务最终嵌入经 ANE FP16 文本主干（`ane-fp16+cpu-fp32`），故服务级门限为 ≥0.999；CPU FP32 视觉塔计算段单独以 ≥0.99999 验收（实测 1.000000）。
- 协议拒绝：20 项全部 HTTP 400 且诊断命中预期；拒绝后有效首视频请求 HTTP 200 且响应与最初首视频响应逐字节一致；`use_audio_in_video=false` 与首视频响应逐字节一致；纯文本请求在全部视频请求与拒绝前后逐字节一致（SHA-256 `a32f1b890f6b7b3aa9ec6223096eafa8f5cd92647a299fd02a879bb9d1fe7f16`）。
- 冷缓存启动到 `/health` 200：10132.4 ms；`cache_hit=false/miss_prepared`；权重哈希 896.4 ms、cache_write 341.5 ms、ane_compile 6588.1 ms、ane_load 532.0 ms；请求期峰值 RSS 2322.9 MB。热缓存启动：9872.7 ms；`cache_hit=true/hit`、`weights_hash=0.0`、`cache_read=202.7 ms`、`cache_write=0.0`；首视频响应与冷启动逐字节一致=True，首视频墙钟 528.9 ms。本次为零争用独占窗口原始墙钟；不将热启动微小差异宣称为加速。
- 延迟样本（真实 HTTP 客户端墙钟；单流有效吞吐=1/客户端均值）：短用例（18/38/44/66/71/72/73 tokens，192 或 96 kernel 评估）p50 145.2–369.7 ms；418-token 64 帧溢出用例 7 chunks/672 kernel 评估 p50 1861.8 ms（3 样本）。
- 定向 CTest 回归：wemm_video、wemm_vision、wemm_audio、embedding_http 4/4 通过，总耗时 4.35 s（exit 0）；真实服务黑盒 `wemm_video_blackbox_tests` 146 checks / 0 failures（exit 0）。

## 1. 离线计算段逐项结果（原生 C++ 对官方 PyTorch FP32）

来自 `./build/wemm_video_blackbox_tests ...` 的离线段（`GHOSTANE_WEMM_VIDEO_OFFLINE_ONLY=1`，共 92 checks / 0 failures；完整输出见 [t42-wemm-video-omni.blackbox-tests.txt](t42-wemm-video-omni.blackbox-tests.txt) 的 `[offline: ...]` 段）。`原生塔` 是原生 AVFoundation 解码+预处理后的像素送入原生 CPU FP32 塔；`计算段` 是同一原生塔直接输入官方 `pixel_values_videos` 的隔离对照。

| 用例 | 源视频 | 采样帧 / 时间戳 | grid / patches / video_tokens | tokens | 原生像素 vs 官方 PyAV (cos / 最差 slice) | 原生塔 video_embeds (flat / token_min) | 隔离计算段 (flat / token_min) | 多帧官方对照 |
| --- | --- | --- | --- | ---: | --- | --- | --- | --- |
| video-mp4-only | MP4 41f 64x64 5fps | 9 / [0.5,2.5,4.5,6.5,8.0] | 5x4x4 / 80 / 20 | 66 | 0.999945680 / 0.999945526 | 0.999976871 / 0.999894968 | 1.000000 / 1.000000 | 像素/token/位置相等，final cos 1.000000 |
| video-mp4-text-appended | 同上，视频+文本 | 9 / 同上 | 5x4x4 / 80 / 20 | 72 | 0.999945680 / 0.999945526 | 0.999976871 / 0.999894968 | 1.000000 / 1.000000 | 同上 |
| video-mp4-array-video-first | 同上，有序数组视频在前 | 9 / 同上 | 5x4x4 / 80 / 20 | 71 | 0.999945680 / 0.999945526 | 0.999976871 / 0.999894968 | 1.000000 / 1.000000 | 同上 |
| video-mp4-explicit-middle | 同上，显式中间占位符 | 9 / 同上 | 5x4x4 / 80 / 20 | 73 | 0.999945680 / 0.999945526 | 0.999976871 / 0.999894968 | 1.000000 / 1.000000 | 同上 |
| video-mov-resize-odd-frames | MOV ProRes 63f 96x64 30fps | 3 / [0.5,2.0] | 2x4x8 / 64 / 16 | 38 | 0.999999119 / 0.999998990 | 0.999997185 / 0.999968296 | 1.000000 / 1.000000 | 像素/token/位置相等，final cos 1.000000 |
| video-mp4-two-frames-grid-t1 | MP4 48f 64x64 24fps | 2 / [0.5] | 1x4x4 / 16 / 4 | 18 | 0.999946377 / 0.999946377 | 0.999960884 / 0.999937225 | 1.000000 / 1.000000 | 同上 |
| video-mp4-uniform-overflow-64 | MP4 150f 64x64 2fps | 64 / 32 对源平均 | 32x4x4 / 512 / 128 | 418 | 0.999945321 / 0.999943791 | 0.999956444 / 0.999336477 | 1.000000 / 1.000000 | 同上（含官方时间戳串） |
| video-mov-resize-text-appended | MOV ProRes 63f 96x64 + 文本 | 3 / [0.5,2.0] | 2x4x8 / 64 / 16 | 44 | 0.999999119 / 0.999998990 | 0.999997185 / 0.999968296 | 1.000000 / 1.000000 | 同上 |

- 全部用例原生 `input_ids` 与官方处理器逐 token 完全相等（末尾 `<embedding>=248077`），原生 `position_ids[3,1,L]` 与官方逐项完全相等；`rendered_timestamps` 与官方解码 token 串逐项相等；`T/H/W` 3-D MRoPE 按每个 temporal block 为 `1 x grid_h/2 x grid_w/2` 网格，时间戳、中间 `vision_start/vision_end` 与尾部文本按官方 `get_rope_index_qwen3_5` 递增定位。
- 原生 `frame_indices`、`source_fps`、总帧数、源帧时间戳与官方 PyAV trace 完全一致（见离线日志每例行）；所有输出向量数值有限，L2 归一化由文本主干 bf16_prefix 与服务协议共同保证。

## 2. 真实服务逐项结果（输入、预期、实际）

官方参考由外部 PyTorch FP32 对官方处理器产出的 `input_ids/position_ids/pixel_values_videos` 前向得到；引擎为真实 native 进程 `POST /v1/embeddings` 响应。余弦、范数与 max_abs 由 [compare_vectors.py](../../tools/wemm_video_reference/compare_vectors.py) 用 numpy 独立复核（[t42-wemm-video-omni.compare.json](t42-wemm-video-omni.compare.json)，ALL_PASSED=True）；原始请求/响应见 [t42-wemm-video-omni.responses.json](t42-wemm-video-omni.responses.json)（3.97 MB，含完整 data URI 请求）。

| 用例 | 输入与模式 | 预期 tokens / grid / video tokens | 实际 HTTP 200 | 官方路径余弦 / 多帧余弦 / L2 范数 / max_abs | 路径=data URI | 判定 |
| --- | --- | --- | --- | --- | --- | --- |
| video-mp4-only | MP4 无音轨；`{"video":...}`；canonical `<|video|>` | 66 / 5x4x4 / 20 | prompt_tokens=66，dim=1024，有限 | 0.999891885 / 0.999891885 / 0.99993788 / 0.001953 | 是 | PASS |
| video-mp4-text-appended | MP4 + `a moving synthetic color gradient`；文本在前、视频追加 | 72 / 5x4x4 / 20 | 72，1024，有限 | 0.999818167 / 0.999818167 / 1.00131466 / 0.001953 | 是 | PASS |
| video-mp4-array-video-first | 有序数组 `[{"video":...},{"text":"a moving synthetic color gradient"}]`；视频在前 | 71 / 5x4x4 / 20 | 71，1024，有限 | 0.999826125 / 0.999826125 / 1.00010419 / 0.002075 | 是 | PASS |
| video-mp4-explicit-middle | `before the clip <|video|> after the clip` 显式中间占位符 | 73 / 5x4x4 / 20 | 73，1024，有限 | 0.999659993 / 0.999659993 / 0.99983935 / 0.002808 | 是 | PASS |
| video-mov-resize-odd-frames | MOV ProRes 96x64→128x64；3 帧奇数补末帧；`{"video":...}` | 38 / 2x4x8 / 16 | 38，1024，有限 | 0.999909015 / 0.999909015 / 0.99966987 / 0.001465 | 是 | PASS |
| video-mp4-two-frames-grid-t1 | MP4 24fps 两帧；grid_t=1；`{"video":...}` | 18 / 1x4x4 / 4 | 18，1024，有限 | 0.999867158 / 0.999867158 / 0.99979969 / 0.002258 | 是 | PASS |
| video-mp4-uniform-overflow-64 | MP4 2fps 150 帧 → 均匀 64 帧；32 temporal blocks；`{"video":...}` | 418 / 32x4x4 / 128 | 418，1024，有限 | 0.999909230 / 0.999909230 / 0.99966893 / 0.001465 | 是 | PASS |
| video-mov-resize-text-appended | MOV ProRes + `a resized moving synthetic scene` | 44 / 2x4x8 / 16 | 44，1024，有限 | 0.999711626 / 0.999711626 / 0.99965022 / 0.002441 | 是 | PASS |

- 每条 HTTP 响应 `usage.prompt_tokens=usage.total_tokens` 与官方路径视频 `token_count` 及显式多帧 `multiframe.token_count` 三者完全一致（66/72/71/73/38/18/418/44）；`data[0].index=0`、`object="list"`、无 NaN/Inf。
- 8 条本地路径与 8 条 `data:video/mp4;base64` / `data:video/quicktime;base64` 请求全部 HTTP 200 且同例响应体逐字节一致；服务按网格顶点数生成 20/20/20/20/16/4/128/16 个 `<|video_pad|>` 掩码散射行，日志 `video_tokens`/`merged_tokens`/`tokens` 与用量逐项一致。
- 独立 numpy 复核 1024 维输出对官方 `final`（路径视频）与 `multiframe_final`（显式多帧官方输入）的余弦相等，确认两种官方输入对照一致；L2 范数误差 ≤0.000350（最大 1.00131466-1=0.001315，仍在协议 bf16_prefix 范围），`max_abs` 0.001465–0.002808。

### 2.1 MRL 维度（T25b 视频模板回归，首用例 `video-mp4-only`）

| dimensions | HTTP | 响应宽度 | 对官方 1024 final 前 d 维重归一化方向余弦 | L2 范数 | 判定 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 64 | 200 | 64 | 0.999967238 | 1.00079960 | PASS |
| 128 | 200 | 128 | 0.999948353 | 0.99962366 | PASS |
| 256 | 200 | 256 | 0.999916513 | 1.00023254 | PASS |
| 512 | 200 | 512 | 0.999898677 | 0.99998148 | PASS |
| 1024 | 200 | 1024 | 0.999891885 | 0.99993788 | PASS |

各维度 `usage.prompt_tokens=66`；`/props` 报告 `normalization=bf16_prefix`、`output_dimensions=1024`、`mrl_dimensions=[64,128,256,512,1024]` 与五份 index signature（见 `t42-wemm-video-omni.json` 的 capabilities）。

## 3. 拒绝行为与恢复

来自同一真实服务的 20 项拒绝矩阵（完整请求/响应见 [t42-wemm-video-omni.json](t42-wemm-video-omni.json) 的 `rejections`）；全部在进入视频解码/视觉塔/文本主干前由 HTTP 层或解码入口显式拒绝：

| 用例 | 请求 | 预期 | 实际 HTTP 与错误体 | 判定 |
| --- | --- | --- | --- | --- |
| remote-http | `{"input":{"video":"http://example.com/a.mp4"}}` | 400 含 remote/never downloads | 400，`remote video URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local video file path or data:video/...;base64,... URI` | PASS |
| remote-https | 同上 https | 400 含 remote/never downloads | 400，同上（未发起任何网络访问） | PASS |
| missing-local-file | `/definitely/missing/t42-video.mp4` | 400 含 video file not found | 400，`video input rejected: video file not found: /definitely/missing/t42-video.mp4` | PASS |
| corrupt-local-file | 内容为 `not a valid video file` 的临时 `.mp4` | 400 含 video input rejected | 400，`video input rejected: video file: cannot load video track: Cannot Open (AVFoundationErrorDomain code -11829)` | PASS |
| corrupt-data-uri | `data:video/mp4;base64,bm90IGEgdmlkZW8=` | 400 含 video input rejected | 400，`video input rejected: video data URI: cannot load video track: Cannot Open (AVFoundationErrorDomain code -11829)` | PASS |
| unsupported-uri-scheme | `file:///tmp/t42.mp4` | 400 含 scheme | 400，`unsupported video URI scheme: only local file paths and data:video/...;base64,... data URIs are supported (HTTP 400)` | PASS |
| audio-only-container-no-video-track | `audio_only_2s.m4a`（AAC-only 无视频轨） | 400 含 no decodable video track | 400，`video input rejected: video file: no decodable video track (audio-only, unsupported or corrupt video)` | PASS |
| invalid-data-uri-base64 | `data:video/mp4;base64,***` | 400 含 base64 | 400，`invalid video data URI base64 payload: base64 payload length must be a multiple of 4` | PASS |
| unsupported-data-media-type | `data:video/webm;base64,AAAA` | 400 含 video | 400，`unsupported video media type 'video/webm' in data URI; supported types are video/mp4, video/quicktime, video/mov and video/m4v` | PASS |
| empty-video-reference | `{"input":{"video":""}}` | 400 含 empty | 400，`video reference is empty: provide a local video file path or data:video/...;base64,... URI` | PASS |
| non-string-video | `{"input":{"video":42}}` | 400 含 video | 400，`'video' must be a string containing a local video file path or data:video/...;base64,... URI` | PASS |
| array-valued-video | `{"input":{"video":["a.mp4","a.mp4"]}}` | 400 含 multiple videos | 400，`multiple videos are not supported in this build; 'video' must be a single local video file path or data:video/...;base64,... URI string` | PASS |
| multiple-videos-array | `{"input":[{"video":...},{"video":...}]}` | 400 含 multiple videos | 400，`'input' contains multiple videos; only one video per flat request is supported in this build (interleaved multi-video inputs are not implemented)` | PASS |
| image-and-video-object | 同时传 `image`+`video` | 400 含 cannot mix image/video | 400，`cannot mix 'image' and 'video' in one flat input in this build; send one media item per embedding sample` | PASS |
| audio-and-video-object | 同时传 `audio`+`video` | 400 含 cannot mix audio/video | 400，`cannot mix 'audio' and 'video' in one flat input in this build; send one media item per embedding sample` | PASS |
| use-audio-in-video-true | `video` + `use_audio_in_video:true` | 400 含 use_audio_in_video/audio | 400，`'use_audio_in_video': true is not supported in this build; audio+video joint encoding is not implemented yet (video requests encode sampled video frames only)` | PASS |
| use-audio-in-video-nonboolean | `use_audio_in_video:"no"` | 400 含 use_audio_in_video | 400，`'use_audio_in_video' must be a boolean` | PASS |
| use-audio-in-video-without-video | `{"input":{"use_audio_in_video":false}}` | 400 | 400，`input object must contain 'text', 'image', 'audio' and/or 'video'` | PASS |
| non-raw-input-type-video | `video` + `input_type:"query"` | 400 含 input_type | 400，`'input_type' task prefixes are only supported for text-only inputs in this build; image inputs must be sent with raw/omitted 'input_type'` | PASS |
| prompt-name-video | `video` + `prompt_name:"query"` | 400 含 prompt_name | 400，`'prompt_name' task prefixes are only supported for text-only inputs in this build; image inputs must be sent without a task prefix` | PASS |

- 所有拒绝后恢复：有效首视频（`video_gradient_41f_64x64.mp4` 本地路径）再次返回 HTTP 200，响应与冷启动最初首视频响应逐字节一致：True。
- `use_audio_in_video=false` 视觉边界：同一首视频请求 HTTP 200，与不带该字段的首视频响应逐字节一致：True（T43a 负责 true 联合编码）。
- 纯文本请求前后：status 200，响应 SHA-256 `a32f1b890f6b7b3aa9ec6223096eafa8f5cd92647a299fd02a879bb9d1fe7f16`，始终逐字节一致：True。
- 远程 http/https URL 在 HTTP 层 400 拒绝前绝不进入解码；数据 URI 仅在临时目录离线写文件后由 AVFoundation 读取，不发起任何网络下载；无视频轨的音频容器、缺失/损坏文件均显式拒绝，不静默丢帧或回退到文本/其他模态。

## 4. 启动、准备、缓存、内存、延迟与执行分布

| 指标 | 冷启动（新缓存目录 `cache-20261219T015602Z`，`miss_prepared`） | 热启动（同缓存目录，`hit`） |
| --- | --- | --- |
| 进程启动→`/health` 200 | 10132.4 ms | 9872.7 ms |
| 加载期 503 loading 采样次数 | 348 | 340 |
| 加载期嵌入请求 | HTTP 503 `{"error":"model is loading"}` | HTTP 503 `{"error":"model is loading"}` |
| tokenizer_load_ms | 171.8 | 218.8 |
| weight_prepare_ms | 1439.5 | 1454.1 |
| weights_hash_ms（完整 1.9 GB SHA-256） | 896.4 | 0.0 |
| cache_read_ms / cache_write_ms | 0.0 / 341.5 | 202.7 / 0.0 |
| cache_hit / cache_status / cache_key | false / miss_prepared / 99ab552e…1c03 | true / hit / 99ab552e…1c03 |
| ane_compile_ms（96 kernel 累计） | 6588.1 | 7274.9 |
| ane_load_ms（96 kernel 累计） | 532.0 | 538.3 |
| total_prepare_ms（含分词器） | 10079.0 | 9814.4 |
| 文本主干准备完成峰值 RSS | 2322.9 MB | 1303.2 MB（首视频后日志 1303.0） |
| 首视频请求客户端墙钟 / 字节一致性 | 409.8 ms / baseline | 528.9 ms / 与冷启动逐字节一致=True |

- 视觉塔加载：153 个 BF16 张量 → 402,371,584 bytes FP32，加载约 40 ms；音频塔随官方 checkpoint 同在启动期加载（244 个 BF16 张量、431,389,696 bytes FP32、约 43 ms），本单视频请求不调用音频塔或音轨。
- 准备缓存键：`99ab552ea6a0f3ba45c39ff398c2f542e534c666be3913364b647da2a6461c03`（源模型 SHA-256 `31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34`）；冷启动 96 个 FP16 prepared blob 写入外部证据工作目录缓存；私有 ANE in-memory model 编译/加载仍在每个进程内执行，不持久化。预热运行使用独立克隆的 `/Volumes/外挂/cache/ghostane-t42-cache`（从只读 t23 缓存读取复制），不在仓库/源模型目录内。
- 采集脚本调试说明：正式证据采集前一次脚本字段解析异常导致采集器退出并遗留本任务服务 PID 75949，已按精确 PID `kill -TERM` 清理（确认退出，无 `ghost-ane-embed` 残留）后重新按零争用窗口运行；最终 `collect_evidence.py` exit 0，冷/热启动与所有用例均在全新/同缓存目录成功运行，未把失败尝试记入证据。
- 延迟测量：真实 HTTP 客户端墙钟（含 loopback HTTP/JSON、AVFoundation 解码、预处理、CPU 视觉塔、ANE 文本主干）；每例在就绪并完成首次主请求 + data URI 请求后，再发送 N 次相同本地路径请求并校验响应逐字节一致（短用例 `--samples 5`，418-token 溢出用例 `--long-samples 3`）。构建无批量多请求视频入口（HTTP 层仅支持单视频样本），此处报告单流有效吞吐=1/客户端均值，不伪造批处理吞吐。

### 4.1 逐用例延迟与单流有效吞吐

| 用例 | tokens | chunks / ANE kernel 评估 | video tokens | 样本数 | p50 ms | p95 ms | p99 ms | 均值 ms | 最小/最大 ms | 单流有效吞吐 req/s |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| video-mp4-only | 66 | 2 / 192 | 20 | 5 | 330.79 | 366.09 | 372.90 | 327.79 | 296.20 / 374.61 | 3.051 |
| video-mp4-text-appended | 72 | 2 / 192 | 20 | 5 | 315.69 | 361.62 | 370.58 | 325.81 | 309.61 / 372.82 | 3.069 |
| video-mp4-array-video-first | 71 | 2 / 192 | 20 | 5 | 301.27 | 321.13 | 323.60 | 306.50 | 298.20 / 324.21 | 3.263 |
| video-mp4-explicit-middle | 73 | 2 / 192 | 20 | 5 | 369.66 | 376.76 | 377.12 | 369.43 | 360.89 / 377.22 | 2.707 |
| video-mov-resize-odd-frames | 38 | 1 / 96 | 16 | 5 | 176.65 | 185.81 | 186.71 | 177.40 | 166.03 / 186.93 | 5.637 |
| video-mp4-two-frames-grid-t1 | 18 | 1 / 96 | 4 | 5 | 145.18 | 149.00 | 149.33 | 142.83 | 134.00 / 149.41 | 7.001 |
| video-mp4-uniform-overflow-64 | 418 | 7 / 672 | 128 | 3 | 1861.78 | 1945.87 | 1953.35 | 1800.07 | 1583.21 / 1955.22 | 0.556 |
| video-mov-resize-text-appended | 44 | 1 / 96 | 16 | 5 | 209.74 | 297.04 | 309.46 | 232.98 | 200.72 / 312.56 | 4.292 |

### 4.2 执行设备与耗时分解（每例最后一次请求的服务日志；完整字段在 JSON）

| 用例 | 解码 decode_ms | 预处理 preprocess_ms | patch_embed_ms | position_embed_ms | 12 blocks_ms | merger_ms | vision_forward_ms | vision_total_ms | ANE 主干 ane_forward_ms | ANE eval / pack / unpack ms | CPU aux ms | 服务 total_ms | 峰值 RSS MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| video-mp4-only | 153.4 | 0.099 | 0.371 | 0.024 | 45.425 | 4.869 | 50.689 | 50.788 | 204.875 | 35.3 / 23.53 / 36.859 | 107.177 | 409.191 | 2322.9 |
| video-mp4-text-appended | 80.2 | 0.062 | 0.719 | 0.059 | 35.157 | 2.345 | 38.279 | 38.341 | 216.098 | 34.778 / 25.426 / 39.62 | 115.646 | 335.09 | 2322.9 |
| video-mp4-array-video-first | 130.981 | 0.053 | 0.301 | 0.022 | 33.234 | 1.639 | 35.195 | 35.248 | 215.316 | 36.05 / 25.353 / 38.674 | 114.593 | 381.648 | 2322.9 |
| video-mp4-explicit-middle | 61.753 | 0.051 | 0.232 | 0.018 | 34.159 | 1.764 | 36.172 | 36.224 | 274.087 | 36.353 / 25.252 / 38.678 | 173.11 | 372.178 | 2322.9 |
| video-mov-resize-odd-frames | 54.503 | 0.203 | 0.257 | 0.109 | 28.191 | 1.545 | 30.102 | 30.305 | 114.177 | 19.96 / 13.416 / 20.962 | 59.35 | 199.039 | 2322.9 |
| video-mp4-two-frames-grid-t1 | 386.777 | 0.017 | 0.176 | 0.020 | 14.256 | 1.970 | 16.422 | 16.439 | 64.395 | 18.48 / 7.026 / 10.771 | 27.656 | 467.665 | 2325.3 |
| video-mp4-uniform-overflow-64 | 133.152 | 0.480 | 1.010 | 0.050 | 172.904 | 5.394 | 179.357 | 179.837 | 1201.513 | 153.554 / 138.006 / 212.573 | 694.425 | 1514.753 | 2345.3 |
| video-mov-resize-text-appended | 55.723 | 0.205 | 0.266 | 0.036 | 32.467 | 2.156 | 34.926 | 35.131 | 135.759 | 23.387 / 15.343 / 24.774 | 71.534 | 226.767 | 2347.0 |

- 日志明确区分设备：`wemm video ok: device=cpu profile=cpu-fp32 compute=accelerate-cblas-sgemm+scalar-fp32 ... blocks=12 ...` 与 `wemm video request ok: ... text_trunk_device=privateANE+CPU text_profile=ane-fp16+cpu-fp32 vision_device=cpu vision_profile=cpu-fp32 ... ane_layers=24 ane_kernels=...`。视频视觉塔 30–50 ms/短用例、179 ms/418-token 溢出用例全部 CPU FP32；文本主干每请求经真实 ANE 96 kernel/层组合（2 chunks=192 次、7 chunks=672 次 kernel 评估）；没有任何纯 CPU 冒充 ANE 的回退。
- 视频解码耗时受首次 AVFoundation 初始化影响（两帧用例首次冷日志 decode_ms=386.8 ms；后续同用例样本墙钟 p50 145.2 ms），不作虚假设备归因。

## 5. 外部硬件跟踪与运行期设备交叉证据

- IOReport 独立采样（`build/ane_trace` dlopen `/usr/lib/libIOReport.dylib`，无需 root/Python 运行时）：真实服务以预热缓存 `/Volumes/外挂/cache/ghostane-t42-cache`（`cache_hit=true`）启动，就绪后空闲 1000 ms，再发送 8 次真实视频请求（循环：MP4 纯画面、MOV 纯画面、两帧+文本有序数组），最后 1 次纯文本请求并 SIGTERM。workload 子进程退出码 0，8/8 视频 HTTP 200 + 文本 200，视频墙钟 [474.1,210.5,216.2,328.1,192.7,159.1,310.6,192.0] ms，ready_ms=9613.4 ms，驱动总墙钟 12735.6 ms（`t42-wemm-video-omni.trace-workload.log`）。
- trace 文件 `docs/evidence/t42-wemm-video-omni.trace-workload.json`（采样间隔 50 ms/host Apple M5 Pro Mac17,8 macOS 27.2.1 26B131）；`child_exit_code=0`；idle 窗口 335.6 ms / 1 sample，workload 窗口 13213.4 ms / 133 samples。workload 窗口内 PMP0 计数：
  - PMP0 / AF BW / ANE L0 RD: delta=56471（events）
  - PMP0 / AF BW / ANE L1 RD: delta=56472（events）
  - PMP0 / DCS BW / ANE L0 RD: delta=56471（events）
  - PMP0 / DCS BW / ANE L1 RD: delta=56472（events）
  - PMP0 / DCS Floor / ANE-DCS-BW: delta=316125042（events）
  - PMP0 / SOC Floor / ANE-LNK0-AF-BW: delta=316129213（events）
  - PMP0 / SOC-NI Util BW / SOC-NI8 ANE UP: delta=1550（events）
  - PMP0 / SOC-NI Util BW / SOC-NI9 ANEXL U: delta=1436（events）
- 追踪日志 `t42-wemm-video-omni.trace-workload.log`：准备行 `cache_hit=true ... ane_compile_ms=7154.3 ane_load_ms=561.9 total_prepare_ms=9584.6`；每条视频请求日志记录 `wemm video ok ... device=cpu profile=cpu-fp32` 与 `wemm video request ok ... text_trunk_device=privateANE+CPU text_profile=ane-fp16+cpu-fp32 ... ane_layers=24 ane_kernels=...`（66 tokens→2 chunks/192 kernel 评估、38→1/96、23→1/96；循环重复 8 次）。IOReport 是整机计数视图，workload 窗口同时覆盖服务启动期的 ANE 编译/加载与后续 8 次视频 + 1 次文本推理，无法把整机计数单独归因到某条请求或视频视觉塔（视频视觉塔日志明确为 CPU FP32，不归入 ANE）。该计数与过程内 ANE kernel 评估日志以及下述 IORegistry 本进程客户端记录交叉，证实真实视频请求期间文本主干确实经过 ANE 硬件。
- 运行期 IORegistry：独立 warm 进程 PID 77780（`cache_hit=true`，ready 后接收 3 条真实视频请求：MP4 纯画面 41f、MOV 纯画面 63f、两帧+文本有序数组），全部 HTTP 200 且响应含 embedding；请求后采集 `ioreg -l -w0 -r -c H1xANELoadBalancer`（完整快照 [t42-wemm-video-omni.ane-ioreg-during.txt](t42-wemm-video-omni.ane-ioreg-during.txt)，45 KB），其中命中 `IOUserClientCreator = "pid 77780, ghost-ane-embed"` 共 **96 条**（24 层主干每层 4 个常驻 WeMM kernel 的整组客户端）。服务日志 [t42-wemm-video-omni.service-ioreg-during.log](t42-wemm-video-omni.service-ioreg-during.log) 记录同进程 3 条 `wemm video ok`/`wemm video request ok`（tokens 66/38/23，2/1/1 chunks，192/96/96 kernel 评估，text_trunk_device=privateANE+CPU）；按精确 PID SIGTERM 后服务退出码 0。
- 硬件节点快照 [t42-wemm-video-omni.ane-ioreg-H11ANEIn.txt](t42-wemm-video-omni.ane-ioreg-H11ANEIn.txt)（23 行）：`H11ANEIn` / `com.apple.driver.AppleH16ANEInterface`，`FirmwareLoaded = Yes`、`IOExclaveProxy = Yes`、`IONameMatch = "ane,t8132exclave"`、`ANEDevicePropertyANEVersion = 256`、`ANEDevicePropertyANEMinorVersion = 17`。

## 6. 验收命令与实际退出码

以下均为本次真实执行的命令（外部 venv/ffmpeg 仅用于夹具生成、参考采集、证据采集与独立复核；引擎运行时零 Python、零 ffmpeg 子进程、零外部下载）。所有真实 ANE 步骤均在 lead 发放的零争用独占窗口内运行，并在结束后按精确 PID 清理、确认 `pgrep ghost-ane-embed` 为空：

```bash
# 1) 夹具生成 + 官方 PyTorch FP32 参考（外部 venv/ffmpeg；CPU，无 ANE）
/Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/wemm_video_reference/make_videos.py        # exit 0
HF_HOME=/tmp/ghostane-t42-home /Volumes/外挂/cache/wemm-ref-venv/bin/python -B \
  tools/wemm_video_reference/generate_reference.py \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --out-dir tools/wemm_video_reference/references/WeMM-Embedding-Omni-0.9B-video      # exit 0, 8 cases, path==multiframe
# 2) 原生纯 CPU 单测 + 离线黑盒（无 ANE）
./build/wemm_video_tests                                                               # exit 0, 58 checks 0 failures
HOME=/tmp/ghostane-t42-home CFFIXED_USER_HOME=/tmp/ghostane-t42-home TMPDIR=/tmp/ghostane-t42-tmp \
GHOSTANE_WEMM_VIDEO_OFFLINE_ONLY=1 ./build/wemm_video_blackbox_tests ./build/ghost-ane-embed \
  /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  tools/wemm_video_reference/references/WeMM-Embedding-Omni-0.9B-video \
  tools/wemm_video_reference/videos /Volumes/外挂/cache/ghostane-t42-cache             # exit 0, 92 checks 0 failures
# 3) 真实 WeMM 视频黑盒（独占 ANE 窗口；模型/缓存/夹具参数同上）
HOME=/tmp/ghostane-t42-home CFFIXED_USER_HOME=/tmp/ghostane-t42-home TMPDIR=/tmp/ghostane-t42-tmp \
./build/wemm_video_blackbox_tests ./build/ghost-ane-embed \
  /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  tools/wemm_video_reference/references/WeMM-Embedding-Omni-0.9B-video \
  tools/wemm_video_reference/videos /Volumes/外挂/cache/ghostane-t42-cache             # exit 0, 146 checks 0 failures
# 4) 冷/热真实服务证据采集 + 独立 numpy 复核
HOME=/tmp/ghostane-t42-home CFFIXED_USER_HOME=/tmp/ghostane-t42-home TMPDIR=/tmp/ghostane-t42-tmp \
HF_HOME=/tmp/ghostane-t42-home /Volumes/外挂/cache/wemm-ref-venv/bin/python -B \
  tools/wemm_video_reference/collect_evidence.py --binary ./build/ghost-ane-embed \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --reference-dir tools/wemm_video_reference/references/WeMM-Embedding-Omni-0.9B-video \
  --videos-dir tools/wemm_video_reference/videos \
  --work-dir /Volumes/外挂/cache/ghostane-t42-evidence-work --out-dir docs/evidence \
  --prefix t42-wemm-video-omni --samples 5 --long-samples 3                          # exit 0
HOME=/tmp/ghostane-t42-home CFFIXED_USER_HOME=/tmp/ghostane-t42-home TMPDIR=/tmp/ghostane-t42-tmp \
/Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/wemm_video_reference/compare_vectors.py \
  --responses docs/evidence/t42-wemm-video-omni.responses.json \
  --reference-dir tools/wemm_video_reference/references/WeMM-Embedding-Omni-0.9B-video \
  --report docs/evidence/t42-wemm-video-omni.compare.json                             # exit 0, ALL_PASSED=True
# 5) IOReport 硬件跟踪（真实视频 8 连发 + 1 文本；独占空窗）
HOME=/tmp/ghostane-t42-home CFFIXED_USER_HOME=/tmp/ghostane-t42-home TMPDIR=/tmp/ghostane-t42-tmp \
./build/ane_trace --interval 50 --idle-ms 300 \
  --output docs/evidence/t42-wemm-video-omni.trace-workload.json -- \
  /Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/wemm_video_reference/service_trace_workload.py \
  --exe ./build/ghost-ane-embed --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --cache-dir /Volumes/外挂/cache/ghostane-t42-cache --videos-dir tools/wemm_video_reference/videos \
  --log docs/evidence/t42-wemm-video-omni.trace-workload.log --requests 8 --ready-idle-ms 1000
                                                                                        # exit 0, ok_video=8/8, text=200, service_exit=0
# 6) 运行期 IORegistry：独立 warm 进程 PID 77780 服务 3 条真实视频请求后采集，精确 PID SIGTERM exit 0
ioreg -l -w0 -r -c H1xANELoadBalancer > docs/evidence/t42-wemm-video-omni.ane-ioreg-during.txt    # 96 条本进程客户端
ioreg -l -w0 -r -c H11ANEIn > docs/evidence/t42-wemm-video-omni.ane-ioreg-H11ANEIn.txt           # 23 行
# 7) 定向 CTest（纯 CPU 单测）
ctest --test-dir build -R '^(wemm_video|wemm_vision|wemm_audio|embedding_http)$' --output-on-failure
                                                                                        # exit 0, 4/4 passed, 4.35 s
```

CTest 逐项耗时（完整输出见 [t42-wemm-video-omni.ctest.txt](t42-wemm-video-omni.ctest.txt)）：wemm_vision 0.57 s、wemm_video 0.01 s、wemm_audio 3.43 s、embedding_http 0.34 s。

产物清单（docs/evidence/）：
- 说明与逐项证据：t42-wemm-video-omni.md（本文件）
- 机器可读报告：t42-wemm-video-omni.json（逐项输入/预期/实际、日志分解、拒绝/恢复、冷热启动、MRL）
- 原始 HTTP 请求与完整响应：t42-wemm-video-omni.responses.json
- 独立向量复核：t42-wemm-video-omni.compare.json
- 冷/热真实服务完整日志：t42-wemm-video-omni.service-cold.log / .service-warm.log
- 黑盒/单元/CTest：t42-wemm-video-omni.blackbox-tests.txt / .unit-tests.txt / .ctest.txt
- IOReport 与 IORegistry：t42-wemm-video-omni.trace-workload.json / .trace-workload.log / .ane-ioreg-during.txt / .ane-ioreg-H11ANEIn.txt / .service-ioreg-during.log

## 7. 范围边界与已知限制

- 本工单交付 WeMM-Embedding-Omni-0.9B 的无音轨视频路径：本地/数据 URI MP4/MOV 原生 AVFoundation 解码、官方 fps=1/max_frames=64 采样、时间戳、temporal patch 布局、3-D MRoPE、CPU FP32 视觉塔与私有 ANE 文本主干接入。图像 T40/T41 能力保持；T40/T41 黑盒测试中的模态断言已按新增 video 更新为 `[text,image,video,audio]`。
- 仅支持每请求一个视频（可带文本）；视频+图像、视频+音频、多视频、远程 URL、缺失/损坏/无视频轨容器显式 400 拒绝；`use_audio_in_video=true` 由 T43a 负责，本构建显式拒绝，false/省略为视觉-only。
- 未实现视频音轨解码/联合编码、交错多模态 messages（T43b）、T50+ 其他 WeMM 型号的独立视频验收；`messages` 媒体 part 仍按既有构建拒绝。长文本/32768 边界与 MRL 跨型号汇总见 T24/T55；本单仅回归视频模板下的 MRL 五维（64–1024）。
- 视觉塔、视频预处理与解码为 CPU/AVFoundation 实现（短用例视觉塔 30–50 ms，418-token 溢出 179 ms；解码受 AVFoundation 初始化影响）；本次未对视觉塔做 ANE/GPU 优化或批量视频吞吐宣称，文本主干真实 ANE 设备归属由 IOReport、IORegistry 96 客户端与逐请求日志交叉证明。
- H.264 High 4:4:4 / ProRes 4444 夹具仍存在 FFmpeg/PyAV 与 AVFoundation/VideoToolbox 的少量 uint8 RGB 舍入差（约 1–2 级），跨解码器离线像素/塔余弦低于纯计算段 1.000000，但服务级对官方 FP32 参考仍全部 ≥0.99966；CPU 计算段隔离检查对官方 `pixel_values_videos` cosine=1.000000。
- 合成夹具为小分辨率（64x64、128x64）以覆盖 MP4/MOV、5/24/30/2 fps、奇数帧补末帧、单 temporal pair、超过 max_frames 的 64 帧均匀溢出与官方时间戳替换碰撞；未宣称覆盖所有分辨率/长时视频延迟分布或 HDR/旋转元数据。
