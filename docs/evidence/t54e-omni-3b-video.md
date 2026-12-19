# T54e · Omni 3B 视频联验证据

- 工单：Ghost233/GhostAneEmbed#83（`[T54e] Omni 3B 视频联验`；父项 Home Repo #13，用户故事 7、9）；Timeline `tree=tree-612fa460725aa93b; tasks=issue-83`。
- 分支/工作树：`issue/83-t54e-omni-3b-video`（隔离 worktree；主 checkout 与官方只读模型目录全程未写入）。
- 原生引擎：`./build/ghost-ane-embed`（SHA-256 `bbe756980a950097d92b1cdcc61449eb9916b0238c17e0ee07314da5b5e00f08`，实际服务 PID `40199`，退出码 `0`）。本单零 `src/` 与 `CMakeLists.txt` 改动；仅新增外部验收工具与证据。
- 运行时契约：原生 C++20/Objective-C++；运行时零 Python/ffmpeg 子进程、不链接私有 `AppleNeuralEngine.framework`（`otool -L` 仅系统公开框架）；`src/` 与 `CMakeLists.txt` 零 `/Volumes/` 硬编码。
- 采集日期：2026-12-19（Asia/Shanghai，独占 ANE 窗口；主机 Apple M5 Pro / macOS arm64）。

## 0. 结论摘要（含唯一严格未达标项）

- 真实服务同进程 12 组主用例 + 1 组 PCM 定位对照全部 HTTP 200、单向量 2048 维有限值、L2 范数误差 ≤ 0.000494；token 数、帧序、grid、rendered timestamps、audio chunks/tokens/group 与 8192 预算全部匹配官方参考；路径与 data URI 响应逐字节一致；`use_audio_in_video=false` 与省略逐字节一致。
- **唯一严格门限未达项（保留）**：`va-chord-gradient-mp4-text`（MP4 H.264 4s + AAC 44.1 kHz stereo）`use_audio_in_video=true` joint 对官方 PyTorch CPU FP32 参考余弦 = **0.99882219 < 0.999**（门限 0.999 不降）。同片 visual-only = 0.99951332 PASS；其余 4 组 joint 为 0.99905969–0.99971243，全部 PASS。
- 其余：纯视频 7/7 PASS（最小 cos 0.99912454）；PCM 16 kHz mono 定位对照 joint = **0.99927232 PASS**（仅定位原 AAC，样本不替代）；MRL 18/18 PASS（最小 cos 0.99961800）；混合 batch PASS；10/10 负例 HTTP 400 + 拒绝后恢复 + 文本不变性 + 源目录只读全部 PASS。
- 归因结论：隔离计算段音频塔/视觉塔对官方张量均 cos = 1.000000000；原 AAC 服务的 0.99882219 由三部分叠加：(1) 像素跨解码器差异约使余弦下降 1.406e-4；(2) AAC 44.1 kHz stereo→16 kHz mono AudioToolbox 重采样差异约下降 3.551e-4（原始 44.1 kHz AAC 解码本身与 PyAV cos=0.999999999）；(3) 原生 `ane-fp16+cpu-fp32` 文本主干相对官方 CPU FP32 主干（相同原生前端输入）下降 5.473e-4。官方 CPU FP32 模型只喂原生前端时 cos = 0.99947396 > 0.999（PASS）；再叠加 ANE 主干执行差异后跌破 0.999。PCM 对照消除了重采样差异，原生服务 joint = 0.99927232 PASS（ANE 主干差异约 5.365e-4、像素差异约 1.401e-4）。
- `all_passed=false`、`run_acceptance.py` 与独立 `verify_responses.py` 均退出码 1（唯一失败 `va:va-chord-gradient-mp4-text`），如实记录，不将 PCM 对照冒充原 AAC 达标。

## 1. 输入版本、配置、实际档位与设备

- 官方模型：`tencent/WeMM-Embedding-Omni-3B`，本地只读 `/Volumes/外挂/cache/wemm-embedding-omni-3B-official`（双 shard `model-00001-of-00002.safetensors` + `model-00002-of-00002.safetensors`）；`source_readonly_unchanged=true`（运行前后文件清单/大小/mtime 不变）。
- 独立参考采集：外部 venv `/Volumes/外挂/cache/wemm-ref-venv/bin/python`，torch `2.14.1`、transformers `5.11.0`，官方 checkpoint 自有 `WeMMEmbeddingOmniProcessor` + `AutoModel` CPU FP32（`reference_device=cpu`、`reference_dtype=float32`）；脚本 `tools/t54e_reference/collect_official.py`。
- 参考目录与 manifest：主 12 组 `/Volumes/外挂/cache/ghostane-t54e-cache/references-3b-video/manifest.json`（SHA-256 `054eba38a1490d5eb6b8f6623156014585e0efbfee0f58251b06d14374806977`；本目录副本 `t54e-omni-3b-video.reference-manifest.json`）；PCM 对照参考目录 `/Volumes/外挂/cache/ghostane-t54e-cache/references-3b-video-pcm-control/`。
- Omni-3B 实际 `config.json`（只读）：`embedding_dimension=2048`、`mrl_dimensions=[64,128,256,512,1024,2048]`、`max_frames=64`、`max_tokens=32768`、`max_audio_seconds=360`、`pure_video_timestamp_policy=source_frame_index_over_source_fps`；`audio_config.num_mel_bins=128`、`second_per_window=0.2`、`second_stride=0.2`、`max_source_positions=1500`（`tokens_per_chunk=150`）、`d_model=1280`、`encoder_layers=32`、`qformer_config.hidden_size=4104`、`encoder_width=1280`、`out_hidden_size=2048`、`num_hidden_layers=2`；视觉塔 `depth=24`、`hidden_size=1024`、`out_hidden_size=2048`、`patch_size=16`、`spatial_merge_size=2`、`temporal_patch_size=2`。Omni-3B 的 14 个 Python/预处理器/模板文件与 Omni-0.9B 逐字节一致。
- 引擎实际档位：`effective_profile=ane-fp16+cpu-fp32`、`requested_quant=original`、`source_dtype=bf16-safetensors`、`normalization=bf16_prefix`；文本主干 24 层（18 GDN linear_attention + 6 full_attention）全部线性投影/MLP 在真实私有 ANE（FP16 权重与激活，64-token 桶，96 个常驻 kernel）；GDN 递推、attention softmax/门控、RoPE、RMSNorm、残差、池化在 CPU FP32 辅助。
- 媒体塔如实归因 CPU FP32（Accelerate `cblas_sgemm` + scalar FP32）：视觉塔 24 层 1024→2048（297 张量，shard2）与音频塔 32 层 1280、128-mel、Q-Former 4104→2048（544 张量，shard1）。`/props` 初始 `modalities=[text,image,video,audio]`、`text=loaded`、`vision=unloaded`、`audio=unloaded`；纯视频请求后 `vision=loaded`、`audio=unloaded`；联合音视频请求后 `audio=loaded`（懒加载）。
- 隔离环境：`HOME=/tmp/ghostane-t54e-home`、`CFFIXED_USER_HOME=/tmp/ghostane-t54e-home`、`TMPDIR=/tmp/ghostane-t54e-tmp`；独立缓存 `/Volumes/外挂/cache/ghostane-t54e-cache/ane-cache`（APFS `cp -c -R` 自 T46 缓存克隆，原缓存未改）。
- 服务启动与资源（本次共享宿主机窗口）：热缓存就绪 `19.351 s`（加载期采样 75 次 503 `loading`）；日志显示 96 kernel 常驻、`cache_hit=true`、`cache_status=hit`；运行期请求峰值 RSS `8196.5 MB`（含加载后的 CPU FP32 双塔）。

## 2. 输入夹具与独立参考（SHA-256）

| 夹具 | 容器/编码/音频 | 源帧/fps/时长 | 字节 | SHA-256 |
| --- | --- | --- | ---: | --- |
| `video_gradient_41f_64x64.mp4` | H.264 High 4:4:4 qp0 / MP4 无音轨 64x64 | 41 / 5 / 8.2 s | 238054 | `40ce166fe12d0823394a463c408956e876fe968292eb4ccfa3c63bdf52df8731` |
| `video_resize_3f_96x64.mov` | ProRes 4444 / MOV 无音轨 96x64 | 63 / 30 / 2.1 s | 343204 | `4790dc8a921e74ba50cbc922699da732d1b0a2ef1f9a41a572d74b4fc896a2d5` |
| `video_short_2f_64x64.mp4` | H.264 High 4:4:4 qp0 / MP4 无音轨 64x64 | 48 / 24 / 2.0 s | 278694 | `a71f3723e9d593298ee87def46080507d25425a7ef0be5cf4db936a73307ee0d` |
| `video_overflow_64f_64x64.mp4` | H.264 High 4:4:4 qp0 / MP4 无音轨 64x64 | 150 / 2 / 75.0 s | 870825 | `72a2f81a20d0b420dbc077bb448a7fec63b0059a55abb66a58f1e027d430dd4c` |
| `video_motion_tone_2s.mov` | H.264 High 4:4:4 qp0 + PCM s16le 16 kHz mono 2 s | 10 / 5 / 2.0 s | 124062 | `ad3816892bb957b3562f3eaf488ba5810e47101bfbdbd87700ffcf006e061d4e` |
| `video_chord_gradient_4s.mp4` | H.264 High 4:4:4 qp0 + AAC 44.1 kHz stereo 4 s | 32 / 8 / 4.0 s | 237378 | `894d0d191f2675a77a7a694cded69b133608c80cff91cb0c84bc7c1fe3dafe6c` |
| `video_resize_odd_3s.mov` | ProRes 4444 + PCM s16le 16 kHz mono 3 s 96x64 | 90 / 30 / 3.0 s | 587811 | `2722bc6c271976f67bf67393410c1528a76ee8a7c17bff5d623002906baf211d` |
| `video_long_66f_64x64.mp4` | H.264 High 4:4:4 qp0 + AAC 16 kHz mono 66 s | 66 / 1 / 66.0 s | 843100 | `f178f7d0222b01c008180f9906f0aae633f86dd7d17ce8bab0a2e1fa987646eb` |
| `chord_pcm16k_mono_control.mov`（PCM 定位对照，缓存生成） | **与原 AAC 完全相同的 H.264 压缩流 stream copy** + PCM s16le 16 kHz mono 4 s | 32 / 8 / 4.0 s | 315908 | `31ce6b13ac8e036fc0968a2f15775c83d84e03b60a1130731f16a1ea1593cd74` |

- 官方联合预算公式（checkpoint `VideoAudioPolicy`）：`total_token_budget=8192`，`audio_tokens=chunks*150`，`visual_tokens_budget=8192-audio_tokens`，`groups=grid_t`，`max_pixels=min(512*32*32, (visual_tokens*1024)//groups)`；`audio_group_tokens` 由官方 `split_into_groups_3vl([chunks*150],[grid_t],[(2/fps)/0.2])` float32 floor 边界产生。
- 独立参考采集对 7 个纯视频同时验证官方路径视频与显式多帧输入等价（pixel_values/input_ids/position_ids/grid 逐值相等，final cosine=1.000000000）；对 5 个同片对照分别保存 joint（`final`）与 visual-only（`visual_final`）及 MRL 向量。

## 3. 纯视频（`use_audio_in_video=false` / 省略）逐项输入、预期、实际

全部用例 HTTP 200、单一 2048 维向量、finite=true；L2 误差均 ≤0.005；`frame_indices`、`grid`、`rendered_timestamps` 与官方逐项一致；本地路径与 `data:video/...;base64` 响应逐字节一致；视觉塔 `vision_device=cpu`。

| 用例（输入模式） | 输入夹具 | 预期 tokens / grid / 采样帧 | 预期 rendered timestamps | 实际 HTTP / tokens / dim | L2 norm（误差） | 余弦 vs 官方（路径 / 多帧参考） | max_abs | 路径延迟 ms | 判定 |
| --- | --- | --- | --- | --- | --- | --- | ---: | ---: | :---: |
| `pv-mp4-only`（仅视频） | 41f MP4 | 66 / 5x4x4 / [0,5,10,15,20,25,30,35,40] | [0.5,2.5,4.5,6.5,8.0] | 200 / 66 / 2048 | 0.999860（1.40e-4） | 0.99979297 / 0.99979297 | 0.001648 | 1569.3 | PASS |
| `pv-mp4-text-appended`（text+video） | 41f MP4 | 72 / 5x4x4 / 同上 | 同上 | 200 / 72 / 2048 | 0.999989（1.10e-5） | 0.99962102 / 0.99962102 | 0.002197 | 477.6 | PASS |
| `pv-mp4-array-video-first`（有序数组 video→text） | 41f MP4 | 71 / 5x4x4 / 同上 | 同上 | 200 / 71 / 2048 | 0.999506（4.94e-4） | 0.99951810 / 0.99951810 | 0.002823 | 575.3 | PASS |
| `pv-mp4-explicit-middle`（显式 `<|video|>` 中间） | 41f MP4 | 73 / 5x4x4 / 同上 | 同上 | 200 / 73 / 2048 | 1.000054（5.42e-5） | 0.99912454 / 0.99912454 | 0.003296 | 524.3 | PASS |
| `pv-mov-resize-odd-frames`（奇数 3 帧补末帧到 4；96x64→128x64） | ProRes MOV | 38 / 2x4x8 / [0,30,60] | [0.5,2.0] | 200 / 38 / 2048 | 0.999918（8.22e-5） | 0.99989303 / 0.99989303 | 0.001491 | 361.8 | PASS |
| `pv-mp4-two-frames-grid-t1`（24fps 2 帧 grid_t=1） | 48f MP4 | 18 / 1x4x4 / [0,24] | [0.5] | 200 / 18 / 2048 | 0.999938（6.24e-5） | 0.99990923 / 0.99990923 | 0.001221 | 207.1 | PASS |
| `pv-mp4-uniform-overflow-64`（150f@2fps 初采 75>64 → 均匀 64 帧；保留官方顺序替换的时间戳串） | 150f MP4 | 418 / 32x4x4 / 64 帧 `[0,2,5,7,...,147,149]` | `[0.5,3.0,5.2,7.8,10.0,14.8,12.5,17.0,19.5,22.0,24.2,31.2,29.0,26.5,33.8,36.0,45.5,40.8,43.2,38.5,48.0,50.2,62.0,55.0,57.5,59.8,52.5,64.5,66.8,69.2,71.5,74.0]` | 200 / 418 / 2048 | 1.000107（1.07e-4） | 0.99921444 / 0.99921444 | 0.003052 | 2163.1 | PASS |

> 最小纯视频余弦 = **0.99912454**（`pv-mp4-explicit-middle`）≥ 0.999；官方多帧等价参考与路径参考在本批 7 例完全一致。

## 4. 同片有无音轨对照（`use_audio_in_video=true` vs visual-only）

所有用例均 HTTP 200、单向量、finite；联合请求的 `audio_chunks`、`audio_tokens`、`audio_group_tokens`、`grid`、`frame_indices/PTS`、`rendered_timestamps`、8192 预算与官方逐项匹配；visual-only（`false` 与省略）响应逐字节一致；数据 URI 与路径逐字节一致。

| 用例 | 输入夹具 / 联合预算（grid, frames, chunks/tokens, groups, max_pixels） | 预期 tokens J / V | 实际 tokens J / V | 联合余弦 / L2 / max_abs | 仅画面余弦 / L2 / max_abs | 联合 vs 仅画面 cos（实测 / 官方参考） | 判定 |
| --- | --- | --- | --- | --- | --- | --- | :---: |
| `va-motion-tone-only`（MOV PCM 16k mono 2s） | grid 1x4x4, frames [0.0,1.0], 1c/150t, groups [150], 8042 visual, max_pixels 524288 | 168 / 18 | 168 / 18 | **0.99971243** / 0.999895 / 0.002106 | **0.99991841** / 0.999932 / 0.001099 | 0.7539 / 0.7574 | PASS |
| `va-motion-tone-array-text-first`（有序数组 text→video；PCM 同上） | grid 1x4x4, frames [0.0,1.0], 1c/150t, groups [150], 8042 visual, 524288 | 175 / 25 | 175 / 25 | **0.99944101** / 0.999969 / 0.002441 | **0.99961395** / 0.999966 / 0.002441 | 0.7976 / 0.7937 | PASS |
| `va-chord-gradient-mp4-text`（MP4 AAC 44.1 kHz stereo 4s） | grid 2x4x4, frames [0.0,1.0,2.0,3.0], 1c/150t, groups [10,140], 8042 visual, 524288 | 188 / 38 | 188 / 38 | **0.99882220 FAIL** / 0.999898 / 0.003960 | **0.99951332** / 0.999820 / 0.003906 | 0.6168 / 0.6136 | **FAIL** |
| `va-resize-odd-explicit-middle`（ProRes 96x64 3s PCM；3 帧奇数补末帧；显式占位符对） | grid 2x4x8, frames [0.0,1.0,2.0], 1c/150t, groups [10,140], 8042 visual, 524288 | 195 / 45 | 195 / 45 | **0.99905969** / 1.000033 / 0.004333 | **0.99926631** / 0.999901 / 0.003418 | 0.8120 / 0.8141 | PASS |
| `va-long-overflow-66s`（MP4 AAC 16k mono 66s；fps=64/66=0.969697；3 chunks） | grid 32x4x4, 64 帧 PTS（跳过源帧 16、49，最近邻），3c/450t, visual 7742, max_pixels 247744, groups `[10,10,10,11,...,131]`（32 项） | 872 / 422 | 872 / 422 | **0.99916041** / 0.999995 / 0.003662 | **0.99908271** / 0.999912 / 0.004028 | 0.6908 / 0.6922 | PASS |

- **失败项说明**：`va-chord-gradient-mp4-text` joint 0.9988221962 < 0.999，保留为唯一严格未达标项；其后端/计算段归因见第 8 节。同片 visual-only 0.99951332 PASS。
- `va-long-overflow-66s` 的 `audio_group_tokens` 实测全 32 项：`[10,10,10,11,10,10,11,10,10,11,10,10,11,10,10,11,10,10,10,11,10,10,11,10,10,11,10,10,11,10,10,131]`，与官方逐项相等。

## 5. MRL 逐维结果（64/128/256/512/1024/2048；bf16_prefix）

全部 18 项 HTTP 200、finite、维度精确、L2 误差 ≤0.005、对官方 MRL 参考余弦 ≥0.999；最小余弦 **0.99961800**。

| 用例/视图 | 64 | 128 | 256 | 512 | 1024 | 2048 | 最大 L2 误差 | 判定 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 纯视频 `pv-mp4-text-appended` | 0.99984221 | 0.99978558 | 0.99969965 | 0.99965298 | 0.99961800 | 0.99962102 | 6.058e-4 | 6/6 PASS |
| 联合 `va-motion-tone-only` | 0.99984899 | 0.99980571 | 0.99977143 | 0.99973578 | 0.99970586 | 0.99971243 | 3.096e-4 | 6/6 PASS |
| 仅画面 `va-motion-tone-only` | 0.99996711 | 0.99995939 | 0.99994881 | 0.99992813 | 0.99991511 | 0.99991841 | 1.644e-4 | 6/6 PASS |

（逐项 norm_err 与延迟见 `t54e-omni-3b-video.json` 的 `mrl_results` 及 `t54e-omni-3b-video.compare.json` 的 `mrl`。）

## 6. 混合 batch、负例拒绝与恢复

- 混合 batch：`[text, visual-only video, joint video-audio]`（有序 3 项）HTTP 200、count=3、延迟 7643.22 ms；与单条向量逐一对照全部 PASS（`t54e-omni-3b-video.compare.json` 的 `batch`）。
- 负例 10/10 全部 HTTP 400 且无部分向量：`video-no-audio-with-flag`、`audio-only-container-as-video`、`simultaneous-video-and-separate-audio`、`reversed-audio-video-placeholders`、`separated-video-text-audio-placeholders`、`remote-video-url`、`corrupt-video-data-uri`、`invalid-mrl-dim-2049`、`invalid-mrl-dim-0`、`duplicate-video-placeholders`。
- 拒绝后恢复：再次请求纯视频与联合音视频均 HTTP 200 且与拒绝前首轮原始响应**逐字节一致**；纯文本请求拒绝前后响应 SHA-256 `dbff2a508918dcbbe6b10262071df25e6387af3ec4bc933791d9cf677e6c75bd` 逐字节一致（文本不变性）。

## 7. PCM 16 kHz mono 定位对照（仅定位原 AAC，不替代原样本）

- 生成脚本 `tools/t54e_reference/make_pcm_control.py`：对原 `video_chord_gradient_4s.mp4` 的 AAC 音轨用官方 PyAV `AudioResampler(format=fltp, layout=mono, rate=16000)` 得到 64000 个 float 样本，量化为 `pcm_s16le` 16 kHz mono；视频流 `-c:v copy`（32 帧 PyAV 解码 RGB SHA-256 与源完全一致，`video_frames_bit_exact_copy=true`）；封装为 `chord_pcm16k_mono_control.mov`（SHA-256 `31ce6b13ac8e036fc0968a2f15775c83d84e03b60a1130731f16a1ea1593cd74`）。
- 官方 PyTorch CPU FP32 对 PCM 对照 joint final vs 原 AAC 官方 joint final cos=0.99999923；audio_feature cos=0.99999997；pixels 逐值相等。证明 PCM 对照保留原音频内容，只移除 44.1 kHz→16 kHz 重采样差异（保留 s16 量化微差）。
- 同一真实服务进程（PID 40199）实测 PCM 对照：joint HTTP 200、tokens=188、grid=2x4x4、groups=[10,140]、rendered timestamps=[0.5,2.5]、L2=0.999948、**cos=0.99927232 ≥0.999 PASS**；visual-only tokens=38、L2=0.999820、cos=0.99951332 PASS。
- 该 PASS 仅用于定位原 AAC 样本的误差来源；原始 AAC 的 **0.99882219 FAIL** 记录保留在同一报告与独立复核中。

## 8. 三项差异分离：像素 / 重采样 / ANE 主干执行

以下均为离线 CPU 独立实验（不触碰 ANE），输入/代码/原始数字见 `t54e-omni-3b-video.offline-decomposition.json`、`t54e-omni-3b-video.offline-chord.json`、`t54e-omni-3b-video.offline-pcm-control.json`、`t54e-omni-3b-video.attribution-aac.json`、`t54e-omni-3b-video.attribution-pcm-control.json`；向量存档 `/Volumes/外挂/cache/ghostane-t54e-cache/attribution-{aac,pcm-control}.npz`。

### 8.1 隔离计算段（原生 CPU FP32 塔直接喂官方张量）

| 指标 | 原 AAC 夹具 | PCM 对照 | 结论 |
| --- | ---: | ---: | --- |
| 音频塔 `audio_embeds` on 官方 `audio_feature` | 1.000000000 | 1.000000000 | ≥0.9999，塔实现无误差 |
| 视觉塔 `video_embeds` on 官方 `pixel_values_videos` | 1.000000000 | 1.000000000 | ≥0.9999，塔实现无误差 |

### 8.2 前端数值差异

| 指标 | 原 AAC 44.1 kHz stereo | PCM 16 kHz mono 对照 |
| --- | ---: | ---: |
| 原生 `audio_feature` vs 官方：cos / max_abs / mean_abs | 0.999994634 / 0.775021 / 0.00010414 | 1.000000000 / 5.11e-5 / 3.55e-8 |
| 原生 `pixel_values_videos` vs 官方：cos / max_abs / mean_abs | 0.999946295 / 0.015686 / 0.005400 | 0.999946295 / 0.015686 / 0.005400 |
| 原生音频塔输出（原生前端）vs 官方 audio_embeds | 0.999925719 | 1.000000000 |
| 原生视觉塔输出（原生前端）vs 官方 video_embeds | 0.999801812 | 0.999801812 |

- AAC 原始解码样本级定位：AudioToolbox 解码 44.1 kHz stereo PCM 与 PyAV/FFmpeg 逐值几乎一致（cos=0.999999999，max_abs=2.017e-4，mean_abs=5.71e-6）；差异全部出现在 AudioToolbox ExtAudioFile 的 44.1 kHz stereo→16 kHz mono 下混/重采样：16 kHz mono 波形 cos=0.9930723，mean_abs=0.01905，max_abs=0.1260（RMS 两者一致：0.22593 vs 0.22593）。
- AAC mel 最大差 0.775021 仅发生在第 0 帧边界（reflect padding/重采样起振）；帧 10..390 的 max_abs=0.035753、cos=0.99999887，整体 mean_abs=0.000104。
- PCM 对照中两端读取同一 16 kHz mono PCM，原生音频特征 cos=1.000000000（max_abs 5.11e-5 仅来自解码/量化舍入），重采样差异被消除。

### 8.3 官方 CPU FP32 模型矩阵（分离像素 vs 重采样）

| 官方 CPU FP32 模型输入 | 原 AAC：cos vs 官方 official_final | 降幅 1-cos | PCM 对照：cos vs 官方 PCM final | 降幅 1-cos |
| --- | ---: | ---: | ---: | ---: |
| 官方音频特征 + 官方像素（基准） | 1.000000000 | 0 | 1.000000000 | 0 |
| 仅原生音频前端 + 官方像素（重采样差异） | 0.999644945 | **3.551e-4** | 0.999999977 | 2.274e-8 |
| 官方音频特征 + 仅原生视频像素（像素解码差异） | 0.999859387 | **1.406e-4** | 0.999859908 | **1.401e-4** |
| 原生音频前端 + 原生视频像素（两前端均原生） | **0.999473959**（>0.999 PASS） | **5.260e-4** | **0.999859871**（PASS） | **1.401e-4** |

> 更正：`0.999473959 > 0.999`，仅前端差异时官方模型仍通过 0.999；原 AAC 真实服务跌破门限是再叠加 ANE 主干差异的结果。

### 8.4 ANE 主干执行差异（相同原生前端输入，真实服务 vs 官方 CPU FP32 模型）

| 指标 | 原 AAC 服务 | PCM 对照服务 |
| --- | ---: | ---: |
| 真实服务 `ane-fp16+cpu-fp32` final vs 官方 CPU FP32 final（cos） | **0.9988221962 FAIL** | **0.9992723152 PASS** |
| 官方 CPU FP32 模型 + 相同原生前端输入 vs 官方 final（cos） | 0.9994739591 | 0.9998598708 |
| 真实服务 final vs 官方 CPU FP32 模型+相同原生前端（cos） | 0.9994526682 | 0.9994634580 |
| 原生 ANE 主干/CPU 辅助相对官方 CPU FP32 主干的关联降幅 | **5.473e-4** | **5.365e-4** |
| 总服务降幅 1-cos vs 官方 final | 1.1778e-3 | 7.2768e-4 |

- 解释：ANE 主干降幅（约 5.4e-4）在两个夹具上一致，说明 `ane-fp16+cpu-fp32` 主干相对官方 CPU FP32 存在固定的余弦级误差（含 ANE FP16 权重/激活舍入与原生 CPU FP32 辅助算子实现差异）；像素差异固定约 1.4e-4；重采样差异仅在 AAC 44.1k stereo 夹具叠加 3.55e-4。三者叠加后 AAC 总降幅约 1.18e-3 导致 0.99882 < 0.999，PCM 对照仅 7.28e-4 保持 0.99927 ≥0.999。各降幅并非严格可加（存在交互项），以上为独立单因素口径测量。

## 9. 已有解码契约、最小可修范围与建议（本单未改共享重采样器）

- 现有契约：`src/audio_decode.mm::read_ext_audio_pcm` 对 `ExtAudioFileOpenURL` 设置 `kExtAudioFileProperty_ClientDataFormat` 为 16 kHz mono float32；`decode_audio_source`（独立音频）与 `decode_video_audio_source`（视频容器音轨）共用；`src/video_decode.mm::decode_wemm_video_audio_source` 调用 `decode_video_audio_source` 后按官方公共窗裁剪；`src/wemm_audio.cpp::prepare_wemm_audio_features` 直接对该 16 kHz mono 波形提取 128-mel。修改 `read_ext_audio_pcm` 会同时改变 Gemma 音频、WeMM 独立音频、WeMM 视频音轨（含 0.9B/3B/5B/9B 与 GGUF/MLX 路径），回归面覆盖整个音频栈。本单未修改任何 `src/` 文件。
- 最小旋钮诊断（外部纯离线探针 `/tmp/diag_ext.cpp`，结果 `t54e-omni-3b-video.diagnostic-linear-resampler.json`）：通过 `kExtAudioFileProperty_AudioConverter` 访问 ExtAudioFile 内部转换器，设置 `kAudioConverterSampleRateConverterQuality=127` 或 `Complexity=Mastering` 对本 AAC 夹具的 16 kHz 波形与 PyAV 的 cos 仍为 0.9930723（无实质改善）；设置 `Complexity=Linear` 后波形 cos 提升到 0.9995824、audio_embeds 0.9999257→0.9999865、官方模型+原生前端（加 Linear 重采样特征+原生像素）0.9994739→0.9996266。**但** linear 插值在一般高频语音/音乐可能混叠，仅在单一合成和弦夹具验证，不能作为全局修复；且该改动会触碰共享重采样器并影响全部音频模态，本单不采纳。
- 建议：
  1. T54e 保持原 AAC 真实服务 **0.99882219 FAIL** 记录与 0.999 门限；PCM 对照仅用于归因，不能替代原始格式证据。
  2. 不在 T54e 更换共享重采样器；若产品要求所有真实服务输入严格 ≥0.999，另立后续工单（可从 T55/音频栈负责人排期）：优先方向是原生解码到源采样率/声道（已实测 44.1 kHz stereo 原始解码 PCM 与 PyAV cos=0.999999999），再实现与 libswresample 质量/滤波对齐的 resampler，或评估对 Linear/Normal/Mastering 复杂度做 Gemma/WeMM 全音频回归后再决定；单独调整 quality/Mastering 已测得无效。
  3. 另一独立方向是降低 `ane-fp16+cpu-fp32` 主干相对官方 CPU FP32 的约 5.4e-4 余弦误差（例如主干激活/权重精度或关键算子校验），但这属于文本主干/总体精度工作，不在 T54e 媒体前端范围。
  4. 验收口径建议保留本报告的三项分解（像素/重采样/主干）与 PCM 定位对照作为后续同类跨解码器问题的模板；原始 AAC 夹具继续保留在 `tools/wemm_video_audio_reference/videos/`，不替换。

## 10. 硬件归属、只读源与清理

- `ioreg -r -l -c H1xANELoadBalancer -w0` 在负载活跃期间（`va-chord-gradient-mp4-text` 请求后立即采样，PID 40199）：总 client 100，其中匹配 `IOUserClientCreator = pid 40199, ghost-ane-embed` 的 ANE client = **96**；`H11ANEIn` 快照保存于 `t54e-omni-3b-video.ane-ioreg-H11ANEIn.txt`。
- 服务精确 SIGTERM 退出：服务器退出码 0；退出后 `ioreg` 匹配 PID 40199 的 client = **0**（`after_total_clients=4` 为机器上其他非本进程 client，本单不宣称全局为零）；随后 `pgrep -fl 'ghost-ane-embed|ane_trace'` 确认本单无残留进程。
- 源目录 `/Volumes/外挂/cache/wemm-embedding-omni-3B-official` 运行前后文件大小与 mtime 完全一致（`source_readonly_unchanged=true`）；主 checkout 与其他 worktree 未写入；工作树改动仅 `tools/t54e_reference/` 与 `docs/evidence/t54e-*`。

## 11. 可复现命令与验证退出码

环境：`WD=/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54e-omni-3b-video`；外部 Python `/Volumes/外挂/cache/wemm-ref-venv/bin/python`（不要求用户安装 Python 运行引擎；仅为外部参考/验收工具）。

1. 构建（exit 0）：`cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo && cmake --build build -j --target ghost-ane-embed wemm_video_tests wemm_video_audio_tests wemm_video_blackbox_tests wemm_video_audio_blackbox_tests`。
2. 离线单测（均 exit 0）：`./build/wemm_video_tests`（58 checks / 0 failures）；`./build/wemm_video_audio_tests`（51 checks / 0 failures）。
3. 官方参考采集（exit 0）：`python -B tools/t54e_reference/collect_official.py --model-dir ... --out-dir /Volumes/外挂/cache/ghostane-t54e-cache/references-3b-video`（7 pure + 5 VA，manifest SHA-256 `054eba38...`，readonly=True）。
4. PCM 对照生成（exit 0）：`python -B tools/t54e_reference/make_pcm_control.py --source-video tools/wemm_video_audio_reference/videos/video_chord_gradient_4s.mp4 --out-video /Volumes/外挂/cache/ghostane-t54e-cache/videos/chord_pcm16k_mono_control.mov --out-meta .../chord_pcm16k_mono_control.meta.json`；PCM 参考采集（exit 0）：`collect_official.py --only va --pcm-control-video .../chord_pcm16k_mono_control.mov --out-dir .../references-3b-video-pcm-control`。
5. 真实服务采集（独占 ANE 窗口；exit 1，因 1 个严格案例 FAIL；`all_passed=false`）：
```bash
HOME=/tmp/ghostane-t54e-home CFFIXED_USER_HOME=/tmp/ghostane-t54e-home TMPDIR=/tmp/ghostane-t54e-tmp \
  /Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/t54e_reference/run_acceptance.py \
  --binary ./build/ghost-ane-embed \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-3B-official \
  --reference-dir /Volumes/外挂/cache/ghostane-t54e-cache/references-3b-video \
  --pure-videos-dir tools/wemm_video_reference/videos \
  --va-videos-dir tools/wemm_video_audio_reference/videos \
  --cache-dir /Volumes/外挂/cache/ghostane-t54e-cache/ane-cache \
  --home-dir /tmp/ghostane-t54e-home --tmp-dir /tmp/ghostane-t54e-tmp \
  --out-dir docs/evidence --prefix t54e-omni-3b-video \
  --pcm-reference-dir /Volumes/外挂/cache/ghostane-t54e-cache/references-3b-video-pcm-control \
  --pcm-control-video /Volumes/外挂/cache/ghostane-t54e-cache/videos/chord_pcm16k_mono_control.mov
```
6. 独立 numpy 复核（exit 1，唯一失败 `va:va-chord-gradient-mp4-text`，输出见 `t54e-omni-3b-video.independent-verify.txt` / `.compare.json`）：`python -B tools/t54e_reference/verify_responses.py --responses docs/evidence/t54e-omni-3b-video.responses.json --reference-dir .../references-3b-video --pcm-reference-dir .../references-3b-video-pcm-control --report docs/evidence/t54e-omni-3b-video.compare.json`。
7. 离线计算段/归因探针（exit 0）：`tools/t54e_reference/offline_chord_probe.cpp`（编译命令见文件头注释；分别对 AAC 与 PCM 对照运行，输出 `offline-chord.json` / `offline-pcm-control.json`）；`tools/t54e_reference/analyze_chord_official.py`（分别对 AAC 与 PCM 对照运行，输出 `attribution-aac.json` / `attribution-pcm-control.json` 及归因 npz 到缓存）；诊断 Linear 旋钮结果见 `diagnostic-linear-resampler.json`。

## 12. 证据文件索引

- 机器可读主报告/原始响应/独立复核：`docs/evidence/t54e-omni-3b-video.json`、`t54e-omni-3b-video.responses.json`（1.79 MB，全部原始 HTTP 响应体）、`t54e-omni-3b-video.compare.json`、`t54e-omni-3b-video.independent-verify.txt`。
- 原始服务日志、状态与硬件：`t54e-omni-3b-video.service.log`、`t54e-omni-3b-video.props-{initial,after-pure-video,after-video-audio}.json`、`t54e-omni-3b-video.ane-ioreg-during.txt`、`t54e-omni-3b-video.ane-ioreg-H11ANEIn.txt`、`t54e-omni-3b-video.ane-ioreg-after.txt`。
- 独立参考与归因：`t54e-omni-3b-video.reference-manifest.json`、`t54e-omni-3b-video.offline-chord.json`、`t54e-omni-3b-video.offline-pcm-control.json`、`t54e-omni-3b-video.pcm-control-fixture.json`、`t54e-omni-3b-video.offline-decomposition.json`、`t54e-omni-3b-video.attribution-aac.json`、`t54e-omni-3b-video.attribution-pcm-control.json`、`t54e-omni-3b-video.diagnostic-linear-resampler.json`。
- 外部验收工具（不参与运行时）：`tools/t54e_reference/{collect_official.py,run_acceptance.py,verify_responses.py,make_pcm_control.py,offline_chord_probe.cpp,analyze_chord_official.py}`。


## 13. 候选修复（视频音轨入口限定，离线实现与回归；待实机复验）

> 第 0–12 节为修复前基线实测证据，保持原样；其中 `va-chord-gradient-mp4-text` 真实服务 joint=0.99882220 < 0.999 的失败记录不变。以下为修复候选的离线实现与验证结果，尚未用真实服务复测，不能替代实机门禁结论。

### 13.1 候选范围与实现

- 接缝限定在 `src/audio_decode.mm::decode_video_audio_source`（视频容器音轨入口）；新增文件内辅助 `set_stereo_client_format`、`StereoDownmixSource`、`stereo_downmix_input`、`read_stereo_to_mono_16k_pcm`。不改变独立音频 `decode_audio_source`、`read_ext_audio_pcm`、16 kHz mono 视频音轨或 >2 声道既有路径。
- 生效条件：ExtAudioFile `kExtAudioFileProperty_FileDataFormat` 成功返回且 `mChannelsPerFrame == 2`、`mSampleRate` 有限且 >0；其它情况原样回退 `read_ext_audio_pcm`。
- 处理流程：读取源采样率 stereo float32 PCM（不累积整段原生 PCM）；按 PyAV/libswresample 实测系数每声道 `1/√2 = 0.70710678` 显式等功率下混（`mono = 0.70710678 * (L + R)`）；若源采样率已是 16 kHz，直接流式下混输出；否则用已链接的 AudioToolbox `AudioConverter` 对 mono 流重采样到 16 kHz，尽力设置 `kAudioConverterSampleRateConverterComplexity_Mastering` 与 `quality=127`（若系统拒绝设置则保留默认）。
- 临时内存与分块：ExtAudioFile 固定 4096 帧分块读取（8 KiB 原生缓冲）；AudioConverter 输入只保留最多 4096 个待消费 mono 样本；输出按 4096 样本分块收集；沿用 3600 秒安全上限（输出 16 kHz 样本数上限）。这样避免把 44.1/48 kHz stereo 整段解码缓冲放大 4–6 倍。
- 错误处理：保留非有限样本/解码失败/超时长显式诊断；所有路径在返回前释放 AudioConverter 与 ExtAudioFile；data URI 仍先落临时文件后走同一解码路径。

### 13.2 先红后绿离线回归

- 新测试：`tests/wemm_video_audio_decode_tests.cpp`，CMake 目标/CTest `wemm_video_audio_decode`；纯 AudioToolbox/AVFoundation CPU 路径，不加载模型、不触碰私有 ANE。
- Goldens：`tools/t54e_reference/golden/`（manifest 记录 SHA-256）——`t54e_chord_gradient_pyav16k_f32.raw`、`t54e_motion_tone_2s_pyav16k_f32.raw`（官方 PyAV `AudioResampler(format=fltp, layout=mono, rate=16000)`）、`t54e_audio_only_2s_44k1_mono_standalone_f32.raw`、`t54e_multichannel_6ch_16k_fallback_f32.raw`（候选前原生基线）、`t54e_stereo_16k_600ms_pyav16k_f32.raw`、`t54e_stereo_48k_750ms_pyav16k_f32.raw`。
- 回归夹具：`tools/t54e_reference/fixtures/t54e_multichannel_6ch_16k_250ms.mov`（6ch fallback）、`t54e_stereo_16k_600ms.mov`（16 kHz stereo 无重采样）、`t54e_stereo_48k_750ms.mov`（48 kHz stereo 重采样）；均只读置于外部工具目录，不参与引擎运行时。
- **红阶段**（修改 `src/` 前）：`wemm_video_audio_decode_tests` 21 checks / **5 failures**，全部集中在原 AAC chord：16 kHz 波形对 PyAV golden cos=0.9930722767（门限 0.9999）、mean_abs=0.01905186（门限 1e-3）、重采样尾部最后 64 样本 max_abs=0.008788（门限 0.002）；`decode_wemm_video_audio_source` 同源重复 3 项。兼容边界（16 kHz mono、standalone、6ch）在红阶段全部通过。
- **绿阶段**（候选实现后）：`wemm_video_audio_decode_tests` **27 checks / 0 failures**（连续 10 次运行全部 0 failures）；新增 16k/48k stereo PCM 夹具与尾部检查。CTest 离线子集 6/6 通过（exit 0）：`wemm_video_audio_decode`、`shared_media_audio_decode`、`wemm_video_audio`、`wemm_video`、`wemm_audio`、`wemm_interleave`。
- 回归原始日志：`docs/evidence/t54e-omni-3b-video.candidate-regression.txt`、`t54e-omni-3b-video.candidate-ctest.txt`。

### 13.3 候选离线量化（关键）

| 指标 | 修复前基线 | 候选修复（视频音轨 stereo 路径） |
| --- | ---: | ---: |
| chord 16k 波形 vs PyAV golden cos | 0.9930722767 | **0.9999999997** |
| chord 波形 mean_abs / max_abs | 0.01905186 / 0.126018 | **4.08e-6 / 4.00e-4** |
| chord 尾 64 样本 max_abs vs golden | 0.008788 | **1.15e-4** |
| chord 输出样本数 | 64000 | 64000 |
| native audio_feature vs 官方 cos / max_abs / mean_abs | 0.999994634 / 0.775021 / 1.0414e-4 | **0.9999999950 / 0.015280 / 3.70e-6** |
| native audio_embeds vs 官方 audio_embeds cos | 0.9999257191 | **0.9999999707（打印 1）** |
| 官方 CPU FP32 模型：仅原生音频前端 vs 官方 | 0.9996449454 | **0.9999980801** |
| 官方 CPU FP32 模型：原生音频+像素 vs 官方 | 0.9994739591 | **0.9998591658** |
| 隔离计算段（官方张量喂原生塔） | 1.000000000 | 1.000000000（未变） |
| 前端重采样降幅 | 3.551e-4 | ~1.92e-6（已消除） |
| 剩余前端降幅（像素解码差异） | 1.406e-4（单独） | 1.408e-4（现为前端主要项） |

- 其他 stereo 夹具：16 kHz stereo PCM 解码 cos=1.0000000000、mean_abs=0、尾 max_abs=0（无重采样分支）；48 kHz stereo PCM 解码 cos=0.9999998989、mean_abs=2.69e-6、尾 max_abs=1.63e-3（含尾部滤波边沿差异仍过门限）；16 kHz mono PCM 仍与基线/PyAV 逐值相同；standalone 44.1k mono AAC 相对基线 max_abs ≤1e-5（仅 AudioToolbox AAC 跨进程 ULP 波动约 3e-7，阈值放宽至 1e-5，未改变 standalone 路径）；6ch fallback 逐值等同基线。
- 离线预测：候选把前端重采样误差基本消除；若独占窗口真实服务中 `ane-fp16+cpu-fp32` 主干关联降幅保持约 5.4–5.5e-4，则原 AAC chord 服务总余弦预计约 **0.9993 > 0.999**（与 PCM 对照实测 0.99927232 同量级）。**这只是离线预测；真实服务原 AAC 与整组视频门禁复跑尚未执行，需等待独占 ANE 窗口并收到明确批复。**
- 候选证据文件（新增，不改动原失败证据）：`docs/evidence/t54e-omni-3b-video.candidate-offline-chord.json`、`t54e-omni-3b-video.candidate-attribution-aac.json`、`t54e-omni-3b-video.candidate-regression.txt`、`t54e-omni-3b-video.candidate-ctest.txt`；归因向量 `/Volumes/外挂/cache/ghostane-t54e-cache/attribution-candidate-video-track.npz`；候选特征/像素转储 `/Volumes/外挂/cache/ghostane-t54e-cache/candidate-dump/`。

### 13.4 影响范围与未决

- 影响：仅 `decode_video_audio_source` 的 stereo 视频音轨产出样本值；时间戳/帧序/公共窗裁剪逻辑未改（离线回归确认 chord frame_indices [0,8,16,24]、PTS/相对时间戳 [0,1,2,3]、common window [0,4]、64000 样本裁剪与 `decode_video_audio_source` 一致）。
- 未覆盖：>2 声道仍走既有 ExtAudioFile 直接路径（未验证对所有多声道布局与 PyAV 的一致性，按需求保持既有行为）；mono 非 16 kHz 视频音轨同理保持旧行为；独立音频路径完全未改。
- 待完成：收到独占 ANE 窗口批复后，用新二进制复跑原 AAC 与整组视频门禁（门限 0.999），更新 `t54e-omni-3b-video.json`/`.compare.json` 等最终实机证据并如实报告；此前不得宣称原 AAC 已通过。


## 14. 候选实机复验（独占 ANE 窗口，最终结果）

- 二进制：`./build/ghost-ane-embed` SHA-256 `569d202457f6ae1d0da6784ca153f0e898c209df0bef5ffeaec2a0faaf1b5a07`（候选源码含 stereo 视频音轨修复；`otool -L` 仅系统公开框架）。
- 服务进程：PID `29608`，精确 SIGTERM 退出码 `0`；热缓存就绪 `10.418 s`（加载期 503 轮询 38 次）；`effective_profile=ane-fp16+cpu-fp32`、`model=wemm-embedding-omni-3b`；请求峰值 RSS `8098.3 MB`。
- 结果汇总：`run_acceptance.py` **exit 0，all_passed=true**；独立 numpy 复核 `verify_responses.py` **exit 0，all_passed=true，failed_items=[]（pure=7、va=5、mrl=18、batch、pcm_control 全部通过）**。
- 原始失败证据保持不变：运行前后 `shasum -a 256 -c` 校验 `t54e-omni-3b-video.json`（`58122079…`）、`.responses.json`（`86709ba6…`）、`.compare.json`（`d3c064a2…`）、`.service.log`（`68793c80…`）全部 OK；本文件第 0–12 节保留修复前 `0.99882220 < 0.999` 失败记录，候选最终结果单独归档于 `t54e-omni-3b-video.candidate.*`，不覆盖原失败证据。

### 14.1 候选实机逐项结果（门限 0.999 不变）

| 用例 | 实测 tokens（J/V） | 联合余弦 | 仅画面余弦 | L2 联合/画面 | max_abs 联合/画面 | 联合 vs 仅画面 cos（实测/参考） | 联合延迟 / 仅画面延迟 ms | 判定 |
| --- | :---: | ---: | ---: | :---: | :---: | :---: | ---: | :---: |
| `va-chord-gradient-mp4-text`（原 AAC 44.1k stereo） | 188 / 38 | **0.99922174** | 0.99951332 | 1.000021 / 0.999820 | 0.003296 / 0.003906 | 0.6199 / 0.6136 | 7851.6 / 287.3 | **PASS** |
| `va-motion-tone-only`（PCM 16k mono） | 168 / 18 | 0.99971243 | 0.99991841 | 0.999895 / 0.999932 | 0.002106 / 0.001099 | 0.7539 / 0.7574 | 9109.5 / 186.1 | PASS |
| `va-motion-tone-array-text-first`（PCM） | 175 / 25 | 0.99944101 | 0.99961395 | 0.999969 / 0.999966 | 0.002441 / 0.002441 | 0.7976 / 0.7937 | 7357.2 / 254.9 | PASS |
| `va-resize-odd-explicit-middle`（ProRes+PCM 奇数帧） | 195 / 45 | 0.99905969 | 0.99926631 | 1.000033 / 0.999901 | 0.004333 / 0.003418 | 0.8120 / 0.8141 | 7684.1 / 311.3 | PASS |
| `va-long-overflow-66s`（AAC mono 66s，3 chunks/450t，32 pods） | 872 / 422 | 0.99916041 | 0.99908271 | 0.999995 / 0.999912 | 0.003662 / 0.004028 | 0.6908 / 0.6922 | 23115.3 / 2389.4 | PASS |
| PCM 16k 定位对照（同一进程） | 188 / 38 | 0.99927232 | 0.99951332 | 0.999948 / 0.999820 | 0.003174 / 0.003906 | — | 7146.9 / 261.4 | PASS |

- 纯视频 7/7 PASS（与修复前一致，未受视频音轨修复影响；实测余弦）：`pv-mp4-only` 0.99979297 (66t)、`pv-mp4-text-appended` 0.99962102 (72t)、`pv-mp4-array-video-first` 0.99951810 (71t)、`pv-mp4-explicit-middle` 0.99912454 (73t)、`pv-mov-resize-odd-frames` 0.99989303 (38t)、`pv-mp4-two-frames-grid-t1` 0.99990923 (18t)、`pv-mp4-uniform-overflow-64` 0.99921444 (418t)。全部 L2 误差 ≤0.000494、max_abs ≤0.003296、路径=data URI 逐字节一致、frame_indices/grid/rendered_timestamps 精确匹配；最小余弦 **0.99912454**。
- 原 AAC `va-chord-gradient-mp4-text` 从修复前 **0.99882220 FAIL** 提升到 **0.99922174 PASS**（+0.00039954）；同片仅画面保持 0.99951332；joint tokens 188、grid 2x4x4、groups `[10,140]`、1 chunk/150t、budget_ok=true、joint vs visual 0.6199（参考 0.6136）均正确。
- MRL 18/18 PASS（最小余弦 **0.99961800**，pure 1024；pure 6 档 0.999618–0.999842；joint 6 档 0.999706–0.999849；visual 6 档 0.999915–0.999967；最大 L2 误差 6.058e-4，全部 <0.005）。
- 混合 batch `[text, visual-only video, joint video-audio]` HTTP 200、count=3、延迟 7081.98 ms，逐项 PASS（text 1.0、visual 0.99991841、joint 0.99971243）。
- 负例 10/10 HTTP 400 PASS（名单同第 6 节）；拒绝后原纯视频/联合请求响应逐字节恢复 True，文本不变性 SHA-256 `dbff2a50…` 一致 True。
- `use_audio_in_video=false` 与省略逐字节一致；路径与 `data:video/...;base64` 逐字节一致；`source_readonly_unchanged=true`。

### 14.2 硬件归属与清理（候选运行）

- `ioreg -r -l -c H1xANELoadBalancer -w0` 负载期间：总 client `97`，匹配 `pid 29608, ghost-ane-embed` 的 ANE client = **96**；退出后：总 client `0`，本 PID client `0`；随后 `pgrep -fl 'ghost-ane-embed|ane_trace'` 返回零进程。
- 服务精确 PID 29608 已退出，退出码 0；本单无残留进程。原始只读模型目录未改（`source_readonly_unchanged=true`）。

### 14.3 候选最终证据索引（新增，不改写原失败记录）

- `docs/evidence/t54e-omni-3b-video.candidate.json`（all_passed=true，含 PCM 对照、props 等完整字段）、`t54e-omni-3b-video.candidate.responses.json`（全部原始响应向量）、`t54e-omni-3b-video.candidate.compare.json` 与 `t54e-omni-3b-video.candidate.independent-verify.txt`（独立 numpy 复核 exit 0，failed_items=[]）。
- `docs/evidence/t54e-omni-3b-video.candidate.service.log`、`t54e-omni-3b-video.candidate.props-{initial,after-pure-video,after-video-audio}.json`、`t54e-omni-3b-video.candidate.ane-ioreg-{during,H11ANEIn,after}.txt`。
- `docs/evidence/t54e-omni-3b-video.candidate-offline-chord.json`、`t54e-omni-3b-video.candidate-attribution-aac.json`、`t54e-omni-3b-video.candidate-regression.txt`、`t54e-omni-3b-video.candidate-ctest.txt`（候选离线归因与回归）。
- 原失败基线证据（未改写）：`t54e-omni-3b-video.{md,json,responses.json,compare.json,service.log,props-*.json,ane-ioreg-*.txt,offline-*.json,attribution-*.json,reference-manifest*.json}`。

### 14.4 复现命令（候选最终）

```bash
# 离线回归（无 ANE；exit 0）
cmake --build build -j --target wemm_video_audio_decode_tests ghost-ane-embed wemm_interleave_tests
./build/wemm_video_audio_decode_tests tools/wemm_video_audio_reference/videos tools/t54e_reference/golden tools/t54e_reference/fixtures tools/wemm_video_reference/videos/audio_only_2s.m4a
ctest --test-dir build -R '^(wemm_video_audio_decode|shared_media_audio_decode|wemm_video_audio|wemm_video|wemm_audio|wemm_interleave)$' --output-on-failure
# 独占 ANE 窗口真实服务（exit 0, all_passed=true）
HOME=/tmp/ghostane-t54e-home CFFIXED_USER_HOME=/tmp/ghostane-t54e-home TMPDIR=/tmp/ghostane-t54e-tmp \
  /Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/t54e_reference/run_acceptance.py \
  --binary ./build/ghost-ane-embed --model-dir /Volumes/外挂/cache/wemm-embedding-omni-3B-official \
  --reference-dir /Volumes/外挂/cache/ghostane-t54e-cache/references-3b-video \
  --pure-videos-dir tools/wemm_video_reference/videos --va-videos-dir tools/wemm_video_audio_reference/videos \
  --cache-dir /Volumes/外挂/cache/ghostane-t54e-cache/ane-cache \
  --home-dir /tmp/ghostane-t54e-home --tmp-dir /tmp/ghostane-t54e-tmp \
  --out-dir docs/evidence --prefix t54e-omni-3b-video.candidate \
  --pcm-reference-dir /Volumes/外挂/cache/ghostane-t54e-cache/references-3b-video-pcm-control \
  --pcm-control-video /Volumes/外挂/cache/ghostane-t54e-cache/videos/chord_pcm16k_mono_control.mov
# 独立 numpy 复核（exit 0, all_passed=true）
/Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/t54e_reference/verify_responses.py \
  --responses docs/evidence/t54e-omni-3b-video.candidate.responses.json \
  --reference-dir /Volumes/外挂/cache/ghostane-t54e-cache/references-3b-video \
  --pcm-reference-dir /Volumes/外挂/cache/ghostane-t54e-cache/references-3b-video-pcm-control \
  --report docs/evidence/t54e-omni-3b-video.candidate.compare.json
```

### 14.5 最终结论与边界

- T54e 视频联验在保持 0.999 门限与保留原失败记录的前提下，经视频音轨 stereo 候选修复后，原 AAC `va-chord-gradient-mp4-text` 真实服务 joint = **0.99922174 ≥ 0.999 PASS**；整组视频门禁（7 纯视频、5 同片音视频、18 MRL、混合 batch、10 拒绝、恢复/文本不变性、源只读、ioreg 归属与精确 PID 清理）全部通过；独立 numpy 复核全通过（exit 0）。
- 保留边界：候选仅作用于 stereo 视频容器音轨；standalone、16k mono 与 >2 声道仍走既有路径（离线回归确认既有输出保留）；原始 AAC、PCM 对照、goldens 与修复前失败证据均保留在 worktree 内，不覆盖。

