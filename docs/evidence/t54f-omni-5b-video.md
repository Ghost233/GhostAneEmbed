# T54f · Omni-5B 视频联验证据（离线候选 · PARTIAL）

- **状态：PARTIAL（仅离线候选；真实 5B FP32 参考与实机验收尚未运行）**
- 工单：Ghost233/GhostAneEmbed#84（`[T54f] Omni 5B 视频联验`；父项 Home Repo #13，用户故事 7、9）；Timeline `tree=tree-612fa460725aa93b; tasks=issue-84`。
- 分支/工作树：`issue/84-t54f-omni-5b-video`（`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54f-omni-5b-video`；主 checkout 与官方只读模型目录未写入）。
- 原生候选：`./build/ghost-ane-embed`（SHA-256 `32798ad915560493f48e56aabf4c1ff5a248a7384a31a312e3249ba62bb20932`；本单仅离线编译与测试，**未启动该二进制进程**）。
- 主机：Apple Silicon `arm64` / macOS `27.2.1`（build `26B131`）；离线工作日期 2026-12-19 至 2026-12-20（Asia/Shanghai）。

## 0. 结论摘要（如实区分已完成与未完成）

### 已完成（可复现离线证据）

- **根因定位并修复**：主线 joint video-audio 的音频预算与 `audio_pad` 分组仍硬编码 3B 的 `0.2 s/token` 与 `150 tokens/chunk`；5B checkpoint 声明 `audio_config.second_per_window=second_stride=0.1`（`tokens_per_chunk=300`）。旧代码在 5B 上会把 joint 预算算成 `chunks*150`，并且随后与真实音频特征 `chunks*300` 不一致而在 `wemm_embedding.cpp` 拒绝请求。现改为从已加载 `audio_tower->geometry()` 传入 `second_per_window` 与 `tokens_per_chunk()`，保留 `0.2/150` 作为缺省以兼容旧型号。
- **先红后绿离线回归**（均 exit 0）：`wemm_video_audio_tests` 68 checks / 0 failures（新增 17 项 5B 预算/分组/非法参数断言）；`wemm_video_audio_decode_tests` 30 checks / 0 failures（新增 3 项真实 chord 解码 5B 几何断言）；`wemm_video_tests` 58/0；`wemm_audio_tests` 60/0；离线 ctest 6/6；`wemm_media_tokenizer_tests` 40/0。详见 `t54f-omni-5b-video.offline-regression.txt`。
- **官方 5B processor-only preflight**（仅 `AutoProcessor`，无模型权重、无 ANE，小内存）：7 纯视频 + 5 联合音视频全部通过；实测确认 `tokens_per_chunk=300`、chord `groups=[20,280]`、66 s `3c/900t groups=[20,21,...,261]`、`max_pixels` 524288/233344、`total_pixels` 8081408/7467008 等。`all_checked=True`、`elapsed_s=7.644`；输出已保留为 `t54f-omni-5b-video.preflight-geometry.{json,log}`。
- **原生模板/token/位置逐 token 对拍**（`native_prompt_probe.cpp`，仅 native tokenizer/模板/位置，无模型/ANE）：12/12 cases（7 pure + 5 joint）`input_ids` 与 3 轴 MRoPE `position_ids` 对官方 5B preflight 全部相等（`12 checks, 0 failures`）。
- **外部验收工具与证据渲染器已就绪**：`tools/t54f_reference/{preflight_geometry.py,native_prompt_probe.cpp,collect_official.py,run_acceptance.py,verify_responses.py,render_evidence.py,README.md}`；未改 `tools/t54e_reference/` 原文件。
- **静态边界核对**：`src/`、`CMakeLists.txt` 零 `/Volumes/` 硬编码；`otool -L build/ghost-ane-embed` 仅系统公开框架（Accelerate/AudioToolbox/AVFoundation/CoreMedia/CoreVideo/CoreFoundation/CoreGraphics/CoreML/Foundation/ImageIO/IOSurface/libicu/libz/libc++/libobjc/libSystem）；`git diff --check` OK；5B 官方 `processing_wemm_embedding.py`/`media_loader.py`/`decode_worker.py`/`modeling_wemm_embedding.py`/`embedding_output.py` 与 3B 逐字节相同，差异仅在 `config.json` 的维度/几何。

### 未完成 / 明确未生成（不得据本报告关闭 #84）

- **未运行完整 5B PyTorch CPU FP32 官方参考采集**：`/Volumes/外挂/cache/ghostane-t54f-cache/references-5b-video/` 及 `.npz` 向量、完整参考 manifest **尚未生成**。
- **未启动真实 `ghost-ane-embed` 服务验收**：`t54f-omni-5b-video.json`、`.responses.json`、`.compare.json`、`.service.log`、`.props-*.json`、`.ane-ioreg-*` **尚未生成**；没有真实服务延迟/RSS/单向量/余弦/预算实测数据。
- **未采集真实 ANE 硬件归属跟踪**；本报告不声称任何真实服务门禁通过，也不把 processor-only preflight 冒充正式参考或计算段。
- 阻塞原因：采集期间用户侧 GhostSplash/llama-server 等持续占约 28 GB wired，主机内存空闲仅约 28%，无安全的大内存/独占 ANE 窗口；按 lead 指示停止等待并先收口离线候选。期间未启动重任务、未启动服务或 `ane_trace`。

## 1. 5B 输入版本、配置与实际档位（只读静态核对）

- 官方模型：`tencent/WeMM-Embedding-Omni-5B`，本地只读 `/Volumes/外挂/cache/wemm-embedding-omni-5B-official`（三 shard `model-00001-of-00003.safetensors`、`model-00002-of-00003.safetensors`、`model-00003-of-00003.safetensors`）。完整源文件 SHA-256 将在 `collect_official.py` 的参考 manifest 中记录。
- `config.json` SHA-256 `deed51f57083845b5a66ded30cc2cc7d50702e9246dd2a3c92bc951c51b6ff65`：`embedding_dimension=2560`、`mrl_dimensions=[64,128,256,512,1024,2560]`、`max_frames=64`、`max_tokens=32768`、`max_audio_seconds=360`、`pooling=LAST`、`pooling_normalization=bf16_prefix`、`pure_video_timestamp_policy=source_frame_index_over_source_fps`。
- 音频塔：`num_mel_bins=128`、`second_per_window=second_stride=0.1`、`max_source_positions=1500`、`d_model=1280`、`encoder_layers=32`、Q-Former 2 层 `hidden_size=4104`、`out_hidden_size=2560` → **300 tokens/chunk**（官方 `VideoAudioPolicy.tokens_per_audio_chunk=30*round(1/0.1)=300`）。
- 视觉塔：`depth=24`、`hidden_size=1024`、`out_hidden_size=2560`、`num_heads=16`、`intermediate_size=4096`、`patch_size=16`、`spatial_merge_size=2`、`temporal_patch_size=2`。
- 其他只读 SHA-256：`preprocessor_config.json 27225450…4e516`、`processor_config.json d02a1468…9b135`、`video_preprocessor_config.json 7768af27…86d13`、`tokenizer.json 9f42668a…fabe`、`tokenizer_config.json 1fc5c245…dbeb3`、`model.safetensors.index.json 9a95fa38…d5d7c`。
- 计划中的引擎档位（由 T52b/配置静态核对，**待实机 `/props` 实测确认**）：`effective_profile=ane-fp16+cpu-fp32`、`requested_quant=original`、`source_dtype=bf16-safetensors`、文本主干 private ANE、视觉/音频塔 CPU FP32。

## 2. 代码改动（本单唯一 `src/` 范围）

| 文件 | 改动 | 复用/兼容 |
| --- | --- | --- |
| `src/wemm_video.h` / `src/wemm_video.cpp` | `WemmJointVideoAudioPlan` 保存 `second_per_window`（缺省 `kWemmAudioSecondsPerToken=0.2`）与 `tokens_per_chunk`（缺省 `kWemmAudioTokensPerChunk=150`）；`wemm_plan_joint_video_audio`、`wemm_finalize_joint_audio_video_budget`、`wemm_joint_audio_group_tokens` 按配置值校验并计算；新增带几何参数的重载，旧签名委托缺省值。 | 0.9B/3B 旧调用与旧测试行为不变；预算公式与官方 `VideoAudioPolicy` 一致；分组保持 float32 floor 边界。 |
| `src/video_decode.mm` | `decode_wemm_video_audio_source` 新增 `(second_per_window, tokens_per_chunk)` 重载并传入 joint plan/budget；旧签名委托 0.2/150。 | 真实 AVFoundation/AudioToolbox 解码、#83 的 stereo 视频音轨下混/重采样路径未改。 |
| `src/wemm_embedding.cpp` | `embed_video_audio_request` 从 `audio_tower->geometry()` 传入 `second_per_window`、`tokens_per_chunk()` 给 joint 解码预算与 `wemm_joint_audio_group_tokens`；与 `prepare_wemm_audio_features` 共用同一几何来源。 | 纯视频、单音频、图文音交错、MRL/文本主干路径未改。 |
| `tests/wemm_video_audio_tests.cpp` | 新增 5B 2s/4s/66s/360s 预算、`groups`（[300]、[20,280]、66s 32 项、360s 交替 112/113）与非法 `second_per_window`/`tokens_per_chunk` 拒绝断言。 | 原 51 checks 保留为缺省 0.2/150 回归（现 68 checks）。 |
| `tests/wemm_video_audio_decode_tests.cpp` | 真实 chord 夹具以 5B 几何 `(0.1,300)` 解码，断言计划预算 1c/300t/visual7892/groups2/max_pixels524288/total8081408，且 frame order、PTS、16 kHz mono 样本与旧几何一致。 | 原有 27 checks 保留（现 30 checks）。 |

## 3. 离线验证逐项结果（实际已运行）

| 检查 | 命令 | 退出码 | 实际结果 |
| --- | --- | ---: | --- |
| 先红（改实现前） | `cmake --build build --target wemm_video_audio_tests wemm_video_audio_decode_tests` | 非 0 | 新 5B API 断言因缺重载/成员编译失败（`too many arguments` / `no member named second_per_window`），见 offline-regression.txt Red 段。 |
| 视频联合几何单测 | `./build/wemm_video_audio_tests` | 0 | 68 checks, 0 failures；5B 2s/4s/66s/360s 预算与分组全部匹配官方公式/预检。 |
| 真实解码+5B 几何 | `./build/wemm_video_audio_decode_tests tools/wemm_video_audio_reference/videos tools/t54e_reference/golden tools/t54e_reference/fixtures tools/wemm_video_reference/videos/audio_only_2s.m4a` | 0 | 30 checks, 0 failures；5B chord plan 1 chunk/300 audio tokens/visual 7892/groups 2/max_pixels 524288/total 8081408，frame order/PTS/samples 不变。 |
| 纯视频回归 | `./build/wemm_video_tests` | 0 | 58 checks, 0 failures。 |
| 音频几何回归 | `./build/wemm_audio_tests` | 0 | 60 checks, 0 failures（含 5B 32×1280/128-mel/0.1s 配置与两 chunk 分组）。 |
| 离线 ctest 子集 | `ctest --test-dir build -R '^(wemm_video_audio_decode\|shared_media_audio_decode\|wemm_video_audio\|wemm_video\|wemm_audio\|wemm_interleave)$' --output-on-failure` | 0 | 6/6 passed（6.21s）。 |
| 5B tokenizer 媒体模板回归 | `./build/wemm_media_tokenizer_tests <5B tokenizer.json> /Volumes/外挂/cache/ghostane-t52b-cache/references-5b-fp32/manifest.json` | 0 | 40 checks, 0 failures。 |
| 官方 5B processor-only preflight | `python -B tools/t54f_reference/preflight_geometry.py --model-dir <5B> --out .../preflight-5b-geometry.json` | 0 | `all_checked=True elapsed=7.644s`；7 pure + 5 VA 全部 OK；输出副本见同名 evidence 文件。 |
| native prompt/token/positions 对拍 | `/tmp/t54f_native_prompt_probe --preflight .../preflight-5b-geometry.json --tokenizer <5B>/tokenizer.json`（源码 `native_prompt_probe.cpp`） | 0 | 12 checks, 0 failures；所有 case `input_ids`/`position_ids` 逐 token 与官方一致。 |
| 工具语法/渲染器冒烟 | `ast.parse` 全部 t54f Python 脚本；renderer 用既有 3B 产物渲染到 `/tmp` | 0 | 所有脚本 AST_OK；renderer 输出 187 行无异常（只验证不崩溃，不作为 5B 结果）。 |
| 工作树卫生 | `git diff --check` | 0 | OK；无空白错误。 |

## 4. 官方 5B 处理器的预期输入/预算（processor-only，逐项）

以下为 `preflight_geometry.py` 在只读 5B checkout 上实际通过 `AutoProcessor.prepare` 得到的预期（无模型权重、无向量）：

| 用例 | 输入类型 | 预期关键量 |
| --- | --- | --- |
| `pv-mp4-only` | 41f MP4 | grid `5x4x4`，tokens 66，frames `[0,5,10,15,20,25,30,35,40]`，视频 timestamps `[0.5,2.5,4.5,6.5,8.0]` |
| `pv-mp4-text-appended` | 41f MP4 + text | tokens 72（MRL 6 档），同帧序/grid/timestamps |
| `pv-mp4-array-video-first` | 有序数组 video→text | tokens 71，同帧序/grid/timestamps |
| `pv-mp4-explicit-middle` | 显式中间占位 | tokens 73，同帧序/grid/timestamps |
| `pv-mov-resize-odd-frames` | ProRes 96x64 奇数 3 帧 | tokens 38，grid `2x4x8`，frames `[0,30,60]`，timestamps `[0.5,2.0]` |
| `pv-mp4-two-frames-grid-t1` | 24fps 2 帧 | tokens 18，grid `1x4x4`，frames `[0,24]`，timestamps `[0.5]` |
| `pv-mp4-uniform-overflow-64` | 150f@2fps | tokens 418，grid `32x4x4`，均匀 64 帧与官方顺序替换 timestamps |
| `va-motion-tone-only` | PCM 16k mono 2s | frames 2，grid `1x4x4`，1 chunk/300 audio tokens，visual 7892，groups `[300]`，max_pixels 524288，total_pixels 8081408，tokens J/V `318/18` |
| `va-motion-tone-array-text-first` | 有序数组 text→joint | 同上预算/分组，tokens `325/25` |
| `va-chord-gradient-mp4-text` | AAC 44.1k stereo 4s | frames 4，grid `2x4x4`，1c/300t，groups `[20,280]`，max_pixels 524288，total_pixels 8081408，tokens `338/38` |
| `va-resize-odd-explicit-middle` | ProRes 96x64 3s PCM | frames 3，grid `2x4x8`，1c/300t，groups `[20,280]`，tokens `345/45` |
| `va-long-overflow-66s` | AAC 16k mono 66s | frames 64，fps 64/66，grid `32x4x4`，3 chunks/900 audio tokens，visual 7292，groups `[20,21,20,21,21,20,21,21,20,21,20,21,21,20,21,21,20,21,20,21,21,20,21,21,20,21,20,21,21,20,21,261]`，max_pixels 233344，total_pixels 7467008，tokens `1322/422` |

- 所有纯视频用例 path 与显式多帧 `pixel_values_videos/input_ids/position_ids/video_grid_thw` 逐值相等（`multiframe_identical=True`）。
- 完整 JSON（含每个 case 的 `input_ids`/`position_ids`/timestamps/groups）见 `t54f-omni-5b-video.preflight-geometry.json`。

## 5. 官方参考与实机验收：待运行计划（尚无可引用实测结果）

待 lead 分配独占内存/ANE 窗口后按以下顺序执行并生成最终证据（当前均未运行）：

```bash
PY=/Volumes/外挂/cache/wemm-ref-venv/bin/python
MODEL=/Volumes/外挂/cache/wemm-embedding-omni-5B-official
OUT=/Volumes/外挂/cache/ghostane-t54f-cache
export HOME=$OUT/home CFFIXED_USER_HOME=$OUT/home TMPDIR=$OUT/tmp HF_HOME=$OUT/hf-home HF_MODULES_CACHE=$OUT/hf-modules PYTHONDONTWRITEBYTECODE=1

# 1) 完整 5B CPU FP32 参考（独占大内存窗口；尚未运行）
$PY -B tools/t54f_reference/collect_official.py --model-dir $MODEL --out-dir $OUT/references-5b-video
# 2) 真实引擎 HTTP 验收（独占 ANE 窗口；尚未运行）
$PY -B tools/t54f_reference/run_acceptance.py --binary ./build/ghost-ane-embed --model-dir $MODEL \
  --reference-dir $OUT/references-5b-video --pure-videos-dir tools/wemm_video_reference/videos \
  --va-videos-dir tools/wemm_video_audio_reference/videos --cache-dir $OUT/ane-cache \
  --home-dir $OUT/home --tmp-dir $OUT/tmp --out-dir docs/evidence --prefix t54f-omni-5b-video
# 3) 独立 numpy 复核（尚未运行）
$PY -B tools/t54f_reference/verify_responses.py --responses docs/evidence/t54f-omni-5b-video.responses.json \
  --reference-dir $OUT/references-5b-video --report docs/evidence/t54f-omni-5b-video.compare.json
# 4) 从原始 JSON 自动渲染最终报告（尚未运行）
$PY -B tools/t54f_reference/render_evidence.py --manifest docs/evidence/t54f-omni-5b-video.reference-manifest.json \
  --report docs/evidence/t54f-omni-5b-video.json --compare docs/evidence/t54f-omni-5b-video.compare.json \
  --preflight docs/evidence/t54f-omni-5b-video.preflight-geometry.json --out docs/evidence/t54f-omni-5b-video.md
```

验收工具已按 5B 口径准备：7 纯视频（path + data URI，MRL 6 档 ×1，含显式多帧参考）、5 同片 joint vs visual-only（`false`/省略逐字节、path/data URI 逐字节、RFS/单向量、8192 预算、300 tokens/chunk、`groups`/timestamps/grid 匹配）、MRL 6 档 ×3 视图、混合 batch、10 个 HTTP 400 拒绝（invalid MRL high=`output_dimension+1=2561`）、恢复/文本不变性、`ioreg` during/after、逐项延迟/RSS/内部耗时与 `performance_summary`。`verify_responses.py` 独立核对向量/单向量/预算；`render_evidence.py` 只从原始 JSON 引用实测字段。

## 6. 资源、隔离与清理

- 独立缓存 `/Volumes/外挂/cache/ghostane-t54f-cache/`：`home/`、`tmp/`、`hf-home/`、`hf-modules/`、`preflight-5b-geometry.{json,log}`；`ane-cache/` 为 APFS clone 自 T52b 同 key（`ff67915d…`）缓存（6.1 GB，118 files），原 T52b/T47 目录未改。未触碰 #64/#66/#67/#70/#86/#87 的缓存或进程。
- 本单离线阶段启动的最大负载仅为官方 `AutoProcessor` processor-only preflight（无模型权重，8 秒内完成，小内存）与小规模单测/编译；**未启动任何 `ghost-ane-embed` 服务、`ane_trace` 或完整 5B PyTorch 参考**。
- 本单无残留后台进程；`tools/t54f_reference/__pycache__` 已清理；临时探针/日志均在 `/tmp` 或本单隔离缓存，不在仓库内。

## 7. 证据文件索引

- 离线回归原始日志：`docs/evidence/t54f-omni-5b-video.offline-regression.txt`（含 red 编译失败、全部单测/ctest/tokenizer parity、processor preflight 与 native prompt parity 原始输出）。
- 官方 5B processor-only preflight：`docs/evidence/t54f-omni-5b-video.preflight-geometry.json`（216 KB，含 input_ids/position_ids/groups/budget）与 `.preflight-geometry.log`。
- 本报告：`docs/evidence/t54f-omni-5b-video.md`。
- 外部工具（仅验收/离线，不参与运行时）：`tools/t54f_reference/{README.md,preflight_geometry.py,native_prompt_probe.cpp,collect_official.py,run_acceptance.py,verify_responses.py,render_evidence.py}`。
- 尚未生成（等待窗口）：`t54f-omni-5b-video.reference-manifest.json`、`.json`、`.responses.json`、`.compare.json`、`.service.log`、`.props-*.json`、`.ane-ioreg-*`，以及 `/Volumes/外挂/cache/ghostane-t54f-cache/references-5b-video/`。
