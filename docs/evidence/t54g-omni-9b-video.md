# T54g · Omni-9B 视频联验证据（离线候选 · PARTIAL）

- **状态：PARTIAL（仅离线候选；完整 9B PyTorch FP32 参考与真实引擎验收尚未运行，等待 lead 明确内存/ANE 窗口）**
- 工单：Ghost233/GhostAneEmbed#85（`[T54g] Omni 9B 视频联验`；父项 Home Repo #13，用户故事 7、9）；Timeline `tree=tree-612fa460725aa93b; tasks=issue-85`。
- 分支/工作树：`issue/85-t54g-omni-9b-video`（基准 `fd961f9`；隔离 worktree `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54g-omni-9b-video`；主 checkout 与官方只读模型目录未写入）。
- 原生候选：`./build/ghost-ane-embed`（SHA-256 `0dc08e08bcce76ca7d40591d2f74ea3fd15fa9606eecd111f5924a8c3f15facc`；本单仅离线编译与测试，**未启动该二进制进程**）。
- 主机：Apple Silicon `arm64` / macOS `27.2.1`（build `26B131`）；离线工作日期 2026-12-20（Asia/Shanghai）。
- 参考/探针环境：外部 venv `/Volumes/外挂/cache/wemm-ref-venv/bin/python`（torch 2.14.1、transformers 5.11.0、Pillow、numpy、av、qwen_vl_utils）；独立缓存 `/Volumes/外挂/cache/ghostane-t54g-omni-9b-video-cache/`。

## 0. 结论摘要（如实区分已完成与未完成）

### 已完成（可复现离线证据）

- **无需修改生产代码**：Omni-9B 的原生视频/joint 模板、NFC-only 7-token 边界、tokenizer、3 轴 MRoPE 位置、配置驱动 joint 音视频预算（`0.1 s`/300 tokens/chunk）与音频分组已与官方 9B processor 完全一致；未触发任何真实失败场景，`src/` 零改动，旧型号行为与诊断不变。
- **官方 9B processor-only preflight**（仅 `AutoProcessor`，无模型权重、无 ANE，小内存）：7 纯视频 + 5 同片联合音视频全部通过，`all_checked=True`，`elapsed_s=9.455`；显式核对每条 prompt 的 NFC 7-token 边界 `[198,248045,846,198] … [248046,198,248077]`、帧序/PTS、rendered timestamps、128-mel/`0.1 s`/300 tokens/chunk、8192 AV 预算、32 组音频分配、`[chunks,128,3000]` 特征形状与同片 joint/visual-only 帧序一致。输出见 `t54g-omni-9b-video.preflight-geometry.{json,log}`。
- **原生模板/token/位置逐 token 对拍**（`tools/t54g_reference/native_prompt_probe.cpp`，仅 native CPU tokenizer/模板/位置，无模型/ANE）：12/12 cases 的 `input_ids`、3 轴 MRoPE `position_ids` 与 NFC 7-token 边界全部相等（`12 checks, 0 failures`，exit 0）。
- **新增 9B 定向离线单测**（`tests/wemm_video_9b_offline_tests.cpp`，真实 CPU AVFoundation/AudioToolbox 解码 + 规划函数，无权重/无 ANE）：37 checks / 0 failures（exit 0）。覆盖 2 s/3 s/4 s/66 s/360 s 预算与分组、NFC 7-token 视频/joint 精确适配/截断/拒绝与 MRoPE、同片有/无音轨解码帧序/PTS/可选音轨正反例。
- **既有回归全部通过**（exit 0）：`wemm_video_tests` 73/0、`wemm_video_audio_tests` 68/0、`wemm_video_audio_decode_tests` 30/0、`wemm_audio_tests` 60/0、`wemm_long_context_tests` 96/0、`wemm_omni9b_media_tests` 71/0（实际 9B config/processor manifest）、`wemm_media_tokenizer_tests` 40/0（9B tokenizer + processor manifest）；离线 ctest 子集 7/7 passed（8.97 s）。
- **外部验收工具已就绪**：`tools/t54g_reference/{README.md,preflight_geometry.py,native_prompt_probe.cpp,collect_official.py,run_acceptance.py,verify_responses.py,render_evidence.py}`；全部 Python 脚本 AST_OK、`--help` exit 0；未改 `tools/t54e_reference/`、`tools/t54f_reference/`、`tools/t52c_reference/`。
- **静态边界核对**：`src/` 与 `CMakeLists.txt` 零 `/Volumes/` 硬编码；`otool -L build/ghost-ane-embed` 仅系统公开框架（Accelerate/AudioToolbox/AVFoundation/CoreMedia/CoreVideo/CoreFoundation/CoreGraphics/CoreML/Foundation/ImageIO/IOSurface/libicu/libz/libc++/libobjc/libSystem）；`git diff --check` exit 0。

### 未完成 / 明确未生成（不得据本报告关闭 #85）

- **未运行完整 9B PyTorch CPU FP32 官方参考采集**（约 38 GB 权重常驻，需独占大内存窗口）：`/Volumes/外挂/cache/ghostane-t54g-omni-9b-video-cache/references-9b-video/`、`.npz` 向量、`manifest.json` **尚未生成**；`t54g-omni-9b-video.reference-manifest.json` 未生成。
- **未启动真实 `ghost-ane-embed` 服务验收**：`t54g-omni-9b-video.json`、`.responses.json`、`.compare.json`、`.service.log`、`.props-*.json`、`.ane-ioreg-*` **尚未生成**；没有真实服务延迟/RSS/单向量/余弦/预算实测数据。
- **未采集真实 ANE 硬件归属跟踪**；未运行 `ane_trace`。
- 本报告的“实际结果”仅指离线预检、原生模板/MRoPE 对拍、CPU 解码与规划单测；processor-only preflight 不冒充正式参考或计算段，单向量/余弦门禁仍需真实服务 + 官方 FP32 参考。
- 阻塞原因：用户侧 GhostSplash 等持续占用大量 wired 内存，按 lead 指示仅做轻量构建、CPU 小单测与 AutoProcessor/原生探针，不启动大模型 PyTorch、`ghost-ane-embed` 或 `ane_trace`，先收口离线候选。

## 1. 输入版本、配置与计划档位（只读静态核对）

- 官方模型：`tencent/WeMM-Embedding-Omni-9B`，本地只读 `/Volumes/外挂/cache/wemm-embedding-omni-9B-official`（4 个 shard `model-00001-of-00004.safetensors` … `model-00004-of-00004.safetensors`；完整源文件哈希将在 `collect_official.py` 的参考 manifest 中记录；T52c 已登记 1305 tensors / 18,940,989,938 bytes）。
- 关键只读输入 SHA-256（本单实测 `shasum -a 256`）：
  - `config.json` `49d630b3ecc1d6f870d47743522bdd520d04e36d3c354f153a061d77670d1adb`
  - `tokenizer.json` `4773b760be4a316c71d9718cc4cd5299a876b326b7ab665d1184a9aeebb8b05b`（NFC-only，保留模板首尾换行 token 198）
  - `tokenizer_config.json` `1fc5c245a8105b366e6bb103d448e462fda0e1177405f02678aa0c7b3f1dbeb3`
  - `preprocessor_config.json` `27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516`
  - `processor_config.json` `d02a1468d5431efc819c7a081e1ba912eecb0edcf4d2de8897c0e79aae59b135`
  - `video_preprocessor_config.json` `7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13`
- `config.json` 实际口径：`embedding_dimension=4096`、`mrl_dimensions=[64,128,256,512,1024,2048,4096]`（7 档）、`pooling_type=LAST`、`embedding_inference.pooling_normalization=bf16_prefix`、`embedding_inference.max_frames=64`、`max_tokens=32768`、`max_audio_seconds=360`、`pure_video_timestamp_policy=source_frame_index_over_source_fps`、`embedding_token_id=248077`、`video_token_id=248057`、`audio_token_id=248076`、`vision_start/end=248053/248054`。
- 文本主干（T48/T52c 已实测）：`hidden_size=4096`、32 层（24 GDN + 8 full attention）、context 32768；计划档位 `effective_profile=ane-fp16+cpu-fp32`、`requested_quant=original`、`source_dtype=bf16-safetensors`，文本主干 private ANE，视觉/音频塔与 CPU 辅助路径如实 CPU FP32（**待实机 `/props` 确认**）。
- 视觉塔：`depth=27`、`hidden_size=1152`、`num_heads=16`（head_dim 72）、`intermediate_size=4304`、`out_hidden_size=4096`、`patch_size=16`、`temporal_patch_size=2`、`spatial_merge_size=2`、`num_position_embeddings=2304`、merger 4608→4608→4096（333 tensors）。
- 音频塔：Whisper `encoder_layers=32`、`d_model=1280`、`encoder_attention_heads=20`、`encoder_ffn_dim=5120`、`num_mel_bins=128`、`max_source_positions=1500`、`second_per_window=second_stride=0.1` → 300 windows/chunk、**300 tokens/chunk**；2 层 Q-Former `hidden_size=4104`、`encoder_width=1280`、`num_attention_heads=12`、`intermediate_size=12288`、`out_hidden_size=4096`（544 tensors）。
- **NFC 7-token 模板边界**：9B `tokenizer.json` 为 NFC-only，保留渲染模板首尾换行（token 198）。官方全部视频/joint prompt 均以 `[198,248045,846,198]` 开头、`[248046,198,248077]` 结尾（4-token 前缀 + 3-token 后缀 = 7 个受保护模板边界 token）。同一夹具的 9B prompt token 数比已存 5B preflight 高 2–3 个（保留模板换行 + 9B tokenizer 编码差异，非固定增量）。

## 2. 本单改动（仅测试、工具与证据，无生产代码改动）

| 文件 | 改动 | 说明 |
| --- | --- | --- |
| `tests/wemm_video_9b_offline_tests.cpp`（新） | 37 项离线断言：9B joint 几何/预算/分组；NFC 7-token 视频/joint 规划、截断与 MRoPE；4 条纯视频夹具与 4 条同片有音轨夹具 + 无音轨/纯音频反例的真实 CPU 解码帧序/PTS/可选音轨核对 | 无模型权重/无 ANE/无 Python；纯 CPU AVFoundation/AudioToolbox |
| `CMakeLists.txt` | 新增 `wemm_video_9b_offline_tests` 可执行目标与 ctest `wemm_video_9b_offline`（TIMEOUT 300） | 不改动既有目标与编译选项 |
| `tools/t54g_reference/*`（新） | 从 T54f/T54e 适配的 9B 外部验收工具：preflight、native probe、collector、runner、verifier、renderer、README | 仅外部验收/离线，不参与运行时；未改 t54e/t54f/t52c 原文件 |
| `docs/evidence/t54g-omni-9b-video*`（新） | 本报告、离线回归原始日志、preflight JSON/log | 详见 §8 |

- `src/` 下零改动：原生 renderer 已输出前后换行 `"\n<im_start|>user\n…<im_end|>\n"`，`plan_wemm_media_run` 的 `detect_wemm_template_boundaries` 已识别 NFC 4+3 边界，`audio_tower->geometry()` 已把 9B 的 `0.1/300` 传入 joint 预算与分组；对拍未发现真实失败，按 lead 要求不修改生产代码。

## 3. 离线验证逐项结果（实际已运行）

| 检查 | 命令 | 退出码 | 实际结果 |
| --- | --- | ---: | --- |
| 9B processor-only preflight | `/Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/t54g_reference/preflight_geometry.py --model-dir /Volumes/外挂/cache/wemm-embedding-omni-9B-official --out $OUT/logs/preflight-9b-geometry.json` | 0 | `all_checked=True`，`elapsed_s=9.455`；7 pure + 5 VA 全 OK |
| native prompt/token/MRoPE/NFC 对拍 | `/usr/bin/c++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -I src tools/t54g_reference/native_prompt_probe.cpp -o $OUT/logs/t54g_native_prompt_probe build/libghostane_core.a <系统框架>`；`$OUT/logs/t54g_native_prompt_probe --preflight $OUT/logs/preflight-9b-geometry.json --tokenizer <9B>/tokenizer.json` | 0 | `12 checks, 0 failures`；12/12 `ids=equal positions=equal nfc7=ok`；编译无警告 |
| 新增 9B 定向离线单测 | `./build/wemm_video_9b_offline_tests tools/wemm_video_reference/videos tools/wemm_video_audio_reference/videos` | 0 | `37 checks, 0 failures` |
| 纯视频/模板/位置回归 | `./build/wemm_video_tests` | 0 | `73 checks, 0 failures` |
| joint 规划/分组回归 | `./build/wemm_video_audio_tests` | 0 | `68 checks, 0 failures` |
| 真实解码/音频下混/重采样回归 | `./build/wemm_video_audio_decode_tests tools/wemm_video_audio_reference/videos tools/t54e_reference/golden tools/t54e_reference/fixtures tools/wemm_video_reference/videos/audio_only_2s.m4a` | 0 | `30 checks, 0 failures` |
| 音频几何回归 | `./build/wemm_audio_tests` | 0 | `60 checks, 0 failures` |
| NFC 模板/截断回归 | `./build/wemm_long_context_tests` | 0 | `96 checks, 0 failures` |
| 9B 实际 config/probe 与 processor manifest | `./build/wemm_omni9b_media_tests /Volumes/外挂/cache/wemm-embedding-omni-9B-official /Volumes/外挂/cache/ghostane-t52c-omni-9b-media-cache/references-9b-processor/manifest.json /Volumes/外挂/cache/ghostane-t52c-omni-9b-media-cache/fixtures/images-png tools/wemm_audio_reference/audio` | 0 | `71 checks, 0 failures` |
| 9B tokenizer 媒体模板对照 | `./build/wemm_media_tokenizer_tests /Volumes/外挂/cache/wemm-embedding-omni-9B-official/tokenizer.json /Volumes/外挂/cache/ghostane-t52c-omni-9b-media-cache/references-9b-processor/manifest.json` | 0 | `40 checks, 0 failures` |
| 离线 ctest 子集 | `ctest --test-dir build -R '^(wemm_video_9b_offline|wemm_video_audio_decode|shared_media_audio_decode|wemm_video_audio|wemm_video|wemm_audio|wemm_interleave)$' --output-on-failure` | 0 | 7/7 passed（8.97 s） |
| 外部工具语法/帮助 | `ast.parse` 全部 t54g Python；5 个脚本 `--help`；`native_prompt_probe.cpp` `-Wall -Wextra -Wpedantic` 编译 | 0 | 5/5 AST_OK；5/5 HELP=0；探针编译无警告 |
| 渲染器合成数据冒烟 | `render_evidence.py --manifest $OUT/logs/render-smoke/manifest.json --report ... --compare ... --preflight $OUT/logs/preflight-9b-geometry.json --out $OUT/logs/render-smoke/out.md` | 0 | 150 行无异常；验证 NFC/7 档 MRL/同片表代码路径（**合成占位数值，仅工具冒烟，不冒充实测向量或验收结果**） |
| 工作树卫生 | `git diff --check`；`grep -R '/Volumes/' src CMakeLists.txt` | 0 | OK；源/构建零 `/Volumes/` 硬编码 |

原始输出见 `t54g-omni-9b-video.offline-regression.txt`（892 行）。

## 4. 官方 9B 处理器的输入/预期（processor-only，逐项）

以下均由 `preflight_geometry.py` 在只读 9B checkpoint 上实际通过 `AutoProcessor.prepare` 得到（无模型权重、无向量）：

### 4.1 纯视频 7 例

| 用例 | 输入夹具 | 预期 tokens / grid / 采样帧 | 预期 rendered timestamps | NFC 7-token 边界 | 原生 ids/MRoPE 对拍 |
| --- | --- | --- | --- | :---: | :---: |
| `pv-mp4-only` | `video_gradient_41f_64x64.mp4` | 69 / `5×4×4` / `[0,5,10,15,20,25,30,35,40]` | `[0.5,2.5,4.5,6.5,8.0]` | OK | equal |
| `pv-mp4-text-appended` | 同上 + text appended | 74 / `5×4×4` / 同帧序 | 同上 | OK | equal |
| `pv-mp4-array-video-first` | 有序数组 video→text | 74 / `5×4×4` / 同帧序 | 同上 | OK | equal |
| `pv-mp4-explicit-middle` | 显式中间占位 | 75 / `5×4×4` / 同帧序 | 同上 | OK | equal |
| `pv-mov-resize-odd-frames` | ProRes 96×64 奇数 3 帧 | 41 / `2×4×8` / `[0,30,60]` | `[0.5,2.0]` | OK | equal |
| `pv-mp4-two-frames-grid-t1` | 24 fps 2 帧 | 21 / `1×4×4` / `[0,24]` | `[0.5]` | OK | equal |
| `pv-mp4-uniform-overflow-64` | 150f@2fps 均匀 64 帧 | 421 / `32×4×4` / 64 帧（见 JSON） | 官方顺序替换 32 项（含碰撞重排，见 JSON） | OK | equal |

- 全部 7 例 `multiframe_identical=True`：路径视频与显式多帧 `pixel_values_videos/input_ids/position_ids/video_grid_thw` 逐值相等。
- `pv-mp4-uniform-overflow-64` 的 rendered timestamps 为官方 sequential finalize 结果（如 `…47.5,64.5,50.5…`），原生 renderer 逐 token 复现（native probe ids/positions 相等）。

### 4.2 同片有无音轨 5 例

| 用例 | 输入夹具（同片） | 联合帧序/PTS(s) / grid | 预算：chunks/audio_tokens/visual/groups/max_pixels/total_pixels | audio_group_tokens | 联合/仅画面 tokens | 仅画面 grid / timestamps | 同片帧序 | 原生 ids/MRoPE 对拍 |
| --- | --- | --- | --- | --- | --- | --- | :---: | :---: |
| `va-motion-tone-only` | `video_motion_tone_2s.mov`（PCM 16k mono 2 s） | `[0,1]` / `1×4×4` | `1 / 300 / 7892 / 1 / 524288 / 8081408` | `[300]` | 321 / 21 | `1×4×4` / `[0.5]` | OK | equal |
| `va-motion-tone-array-text-first` | 同上，有序数组 text→joint | 同上 | 同上 | `[300]` | 327 / 27 | `1×4×4` / `[0.5]` | OK | equal |
| `va-chord-gradient-mp4-text` | `video_chord_gradient_4s.mp4`（AAC 44.1k stereo 4 s） | `[0,1,2,3]` / `2×4×4` | `1 / 300 / 7892 / 2 / 524288 / 8081408` | `[20,280]` | 340 / 40 | `2×4×4` / `[0.5,2.5]` | OK | equal |
| `va-resize-odd-explicit-middle` | `video_resize_odd_3s.mov`（PCM 3 s 奇数帧） | `[0,1,2]` / `2×4×8` | `1 / 300 / 7892 / 2 / 524288 / 8081408` | `[20,280]` | 347 / 47 | `2×4×8` / `[0.5,2.0]` | OK | equal |
| `va-long-overflow-66s` | `video_long_66f_64x64.mp4`（AAC 16k mono 66 s） | 64 帧 @fps 64/66，`[0..15,17..48,50..65]` / `32×4×4` | `3 / 900 / 7292 / 32 / 233344 / 7467008` | 32 项（和 900；见 JSON） | 1325 / 425 | `32×4×4` / 联合/仅画面 rendered 顺序在 64 帧溢出时有差异（见下） | OK | equal |

- 全部 5 例 `audio_feature_shape=[chunks,128,3000]`、`audio_lengths=[chunks*300]`、`trace_budget_matches_config_policy=True`，且同片 joint 与 visual-only 的 `frame_timestamps` 一致。
- **64 帧溢出时间戳口径记录**：`va-long-overflow-66s` 的官方仅画面流 rendered timestamps 在 sequential finalize 中重排为 `[…47.5,64.5,50.5,…,62.5]`，联合流为顺序解析 `[…47.5,50.5,…,64.5]`；这是官方 processor 输出本身，preflight 以 `same_clip_rendered_timestamps_equal=false` 如实记录，原生探针对两条流分别逐 token 相等。其余 4 例两流 rendered timestamps 相等。
- 完整 JSON（含每个 case 的 `input_ids`/`position_ids`/`timestamps`/`groups`/`budget`/`nfc_boundaries`）见 `t54g-omni-9b-video.preflight-geometry.json`（231,642 bytes）。

## 5. 原生 CPU 解码离线核对：帧序、PTS 与可选音轨（已实际运行）

`wemm_video_9b_offline_tests` 对提交夹具执行真实 AVFoundation/AudioToolbox 解码（无模型/无 ANE），与本报告 §4 官方 preflight 预期逐项对照：

### 5.1 纯视频夹具（visual-only 路径）

| 夹具 | 原生采样帧序 | 原生 PTS/时间戳(s) | 源元数据 | 同片 `use_audio_in_video=true` 预期/实际 |
| --- | --- | --- | --- | --- |
| `video_gradient_41f_64x64.mp4` | `[0,5,10,15,20,25,30,35,40]` | `[0,1,2,3,4,5,6,7,8]`（token 平均 `[0.5,2.5,4.5,6.5,8.0]`） | 41f@5fps/8.2s | 无音轨 → 400 类拒绝（`requires one video track and one audio track`） |
| `video_overflow_64f_64x64.mp4` | 官方预检 64 帧序（`[0,2,5,7,…,149]`） | 与 `frame_index/source_fps` 逐项一致 | 150f@2fps/75s | 无音轨 → 拒绝 |
| `video_resize_3f_96x64.mov` | `[0,30,60]` | `[0,1,2]`（token `[0.5,2.0]`） | 63f@30fps/2.1s | 无音轨 → 拒绝 |
| `video_short_2f_64x64.mp4` | `[0,24]` | `[0,1]`（token `[0.5]`） | 48f@24fps/2.0s | 无音轨 → 拒绝 |

- `video_no_audio_2s.mp4`：visual-only 接受，帧序 `[0,5]`、PTS `[0,1] s`；`use_audio_in_video=true` 拒绝并返回 `no decodable audio track` + `requires one video track and one audio track`。
- `audio_only_2s.m4a`：纯视频路径拒绝 `video file: no decodable video track (audio-only, unsupported or corrupt video)`，不产出帧。

### 5.2 同片有音轨夹具（visual-only vs joint 9B 配置）

| 夹具 | 纯画面解码帧序/PTS(s) | joint 解码帧序/PTS(s) | audio samples | 预算（chunks/tokens/visual/groups/max_pixels/total） | audio_pad 分组（实测=预检） |
| --- | --- | --- | ---: | --- | --- |
| `video_motion_tone_2s.mov` | `[0,5]` / `[0,1]` | `[0,5]` / `[0,1]` | 32000 | `1/300/7892/1/524288/8081408` | `[300]` |
| `video_chord_gradient_4s.mp4` | `[0,8,16,24]` / `[0,1,2,3]` | `[0,8,16,24]` / `[0,1,2,3]` | 64000 | `1/300/7892/2/524288/8081408` | `[20,280]` |
| `video_resize_odd_3s.mov` | `[0,30,60]` / `[0,1,2]` | `[0,30,60]` / `[0,1,2]` | 48000 | `1/300/7892/2/524288/8081408` | `[20,280]` |
| `video_long_66f_64x64.mp4` | `[0..15,17..48,50..65]` / 同帧号秒 | 同左 | 1056000 | `3/900/7292/32/233344/7467008` | 32 项（`[20,21,…,261]`，和 900） |

- 4 条有音轨夹具的 joint 解码均满足 `second_per_window=0.1`、`tokens_per_chunk=300`、`frame_indices==frame_timestamps/ PTS 与官方预检一致`、音频样本全有限且长度与预检 `audio_samples` 相等、8192 预算与分组逐项相等；同片 visual-only 与 joint 的采样帧序/PTS 完全一致。
- 以上为**原生解码/规划离线证据**，不包含模型前向或向量输出；正式“同片有无音轨分别对照本款参考、核对单向量输出”须由 §6 的真实服务 + 官方 FP32 参考完成。

## 6. 官方参考与实机验收：待运行计划（尚无可引用实测结果）

待 lead 分配独占内存/ANE 窗口后按顺序执行，所有输出写入本单隔离缓存，不触碰主 checkout/官方模型：

```bash
PY=/Volumes/外挂/cache/wemm-ref-venv/bin/python
MODEL=/Volumes/外挂/cache/wemm-embedding-omni-9B-official
OUT=/Volumes/外挂/cache/ghostane-t54g-omni-9b-video-cache
export HOME=$OUT/home CFFIXED_USER_HOME=$OUT/home TMPDIR=$OUT/tmp HF_HOME=$OUT/hf-home HF_MODULES_CACHE=$OUT/hf-modules PYTHONDONTWRITEBYTECODE=1
mkdir -p $HOME $TMPDIR $HF_HOME $HF_MODULES_CACHE

# 0) 已运行：processor-only preflight（exit 0）与原生对拍（exit 0）
$PY -B tools/t54g_reference/preflight_geometry.py --model-dir $MODEL --out $OUT/logs/preflight-9b-geometry.json

# 1) 完整 9B CPU FP32 官方参考（约 38 GB；独占大内存窗口；尚未运行）
$PY -B tools/t54g_reference/collect_official.py --model-dir $MODEL --out-dir $OUT/references-9b-video

# 2) 真实引擎 HTTP 验收（独占 ANE 窗口；尚未运行；需先构建 ./build/ghost-ane-embed）
$PY -B tools/t54g_reference/run_acceptance.py --binary ./build/ghost-ane-embed --model-dir $MODEL \
  --reference-dir $OUT/references-9b-video --pure-videos-dir tools/wemm_video_reference/videos \
  --va-videos-dir tools/wemm_video_audio_reference/videos --cache-dir $OUT/ane-cache \
  --home-dir $OUT/home --tmp-dir $OUT/tmp --out-dir docs/evidence --prefix t54g-omni-9b-video

# 3) 独立 numpy 复核（尚未运行）
$PY -B tools/t54g_reference/verify_responses.py --responses docs/evidence/t54g-omni-9b-video.responses.json \
  --reference-dir $OUT/references-9b-video --report docs/evidence/t54g-omni-9b-video.compare.json

# 4) 从原始 JSON 自动渲染最终报告（尚未运行；需替换本离线 PARTIAL 报告）
$PY -B tools/t54g_reference/render_evidence.py --manifest docs/evidence/t54g-omni-9b-video.reference-manifest.json \
  --report docs/evidence/t54g-omni-9b-video.json --compare docs/evidence/t54g-omni-9b-video.compare.json \
  --preflight docs/evidence/t54g-omni-9b-video.preflight-geometry.json --out docs/evidence/t54g-omni-9b-video.md
```

验收工具已按 9B 口径准备：
- `collect_official.py`：读取实际 config（4096-d、MRL 7 档、max_frames 64、max_tokens 32768、max_audio_seconds 360、128-mel/0.1 s/300 tokens），采集 7 纯视频（含显式多帧等价与 7 档 MRL）与 5 同片 joint vs visual-only（含 66 s 3 chunks/900 tokens 与 7 档 MRL）；记录只读源快照/全部 shard 哈希/模型与 processor 版本。
- `run_acceptance.py`：单次真实进程驱动 `/health`、`/props`、`/v1/models`、`POST /v1/embeddings`；7 纯视频（path + data URI）、5 同片 joint/visual（`use_audio_in_video=false` 与省略）、MRL 7 档 × 3 视图、混合 batch、10 个 HTTP 400 拒绝（invalid MRL high=`output_dimension+1=4097`）、拒绝后恢复/文本不变性、`ioreg H1xANELoadBalancer/H11ANEIn` during/after、逐项延迟/RSS/内部耗时与 `performance_summary`；仅终止自身精确子 PID（SIGTERM→SIGKILL 兜底）。
- `verify_responses.py`：仅 numpy 独立复核有限值、维度、L2 误差 ≤0.005、余弦 ≥0.999、token 数、单向量输出（每个请求恰 1 个 `data` 项）、path/URI 与 false/省略向量一致、8192 预算和、`audio_tokens == chunks * 300`。
- `render_evidence.py`：从原始 manifest/report/compare/preflight 自动生成最终表格（含 NFC 7-token、同片帧序/预算/时间戳差异），不手抄实测数字。

## 7. 资源、隔离与清理

- 独立缓存 `/Volumes/外挂/cache/ghostane-t54g-omni-9b-video-cache/`：`home/`、`tmp/`、`hf-home/`、`hf-modules/`、`logs/`（预检 JSON/log、native probe 输出、单测/ctest 原始日志、输入/二进制哈希）；未创建 `ane-cache/`（未启动真实引擎）。
- 本单实际运行的最大负载仅为：轻量 CMake 编译（`ghostane_core` + 测试目标 + `ghost-ane-embed` 链接）、CPU 小单测/真实夹具解码（最长 66 s 夹具约 2 s 级）与官方 `AutoProcessor` processor-only 预检（约 9–14 s，无权重）。**未加载任何模型权重、未启动 `ghost-ane-embed` 服务、未运行 `ane_trace`、未访问网络/远程媒体。**
- 只读官方模型目录未写入；`wemm_omni9b_media_tests`/`wemm_media_tokenizer_tests` 只读取 T52c 既有 9B processor manifest 与 fixtures；未触碰其他 worktree/主 checkout 或 #64/#66/#67/#70/#86/#87 缓存。
- 临时探针源与日志均在隔离缓存或 `/tmp`；仓库内无临时探测目录/脚本、无 `__pycache__`；无残留后台进程。

## 8. 证据文件索引

- 本报告：`docs/evidence/t54g-omni-9b-video.md`（PARTIAL 离线候选）。
- 离线回归原始日志：`docs/evidence/t54g-omni-9b-video.offline-regression.txt`（892 行，含构建、全部单测/ctest、preflight、native probe、工具冒烟、哈希与静态边界）。
- 官方 9B processor-only preflight：`docs/evidence/t54g-omni-9b-video.preflight-geometry.json`（231,642 bytes，含 12 cases 的 `input_ids`/`position_ids`/`timestamps`/`groups`/`budget`/`nfc_boundaries`）与 `t54g-omni-9b-video.preflight-geometry.log`。
- 外部工具（仅离线/验收，不参与运行时）：`tools/t54g_reference/{README.md,preflight_geometry.py,native_prompt_probe.cpp,collect_official.py,run_acceptance.py,verify_responses.py,render_evidence.py}`。
- 新增离线测试：`tests/wemm_video_9b_offline_tests.cpp`（CMake 目标 `wemm_video_9b_offline_tests` / ctest `wemm_video_9b_offline`）。
- 尚未生成（等待 lead 窗口）：`t54g-omni-9b-video.reference-manifest.json`、`.json`、`.responses.json`、`.compare.json`、`.service.log`、`.props-*.json`、`.ane-ioreg-*`，以及 `/Volumes/外挂/cache/ghostane-t54g-omni-9b-video-cache/references-9b-video/` 与 `ane-cache/`。
