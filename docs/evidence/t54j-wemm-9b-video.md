# T54j · WeMM-Embedding-9B 无音频视频（离线交付 · partial）

- 工单：Ghost233/GhostAneEmbed#88（关联总工单 Ghost233/Ghost233HomeRepo#13，用户故事 7、9）
- Timeline：`tree=tree-612fa460725aa93b` / `issue-88`；分支 `issue/88-t54j-wemm-9b-video`，基线 `fd961f9`
- 模型：`tencent/WeMM-Embedding-9B`（无音频 VL；只读官方目录 `/Volumes/外挂/cache/wemm-embedding-9B-official`，dr-xr-xr-x）
- **当前状态：partial（仅轻量离线准备完成）**。完整官方 CPU FP32 参考（约 36 GB FP32 权重）尚未运行；真实 `ghost-ane-embed` 服务、MRL/拒绝/恢复、性能/ANE 跟踪也尚未运行。原因：用户侧 GhostSplash 仍占大量 wired 内存，lead 要求继续等待明确内存/ANE 窗口。本文件不宣称工单验收完成。
- 生产运行时代码未改：复用 `fd961f9` 的通用 VL 视频规则、配置驱动视觉塔与分词声明。实际改动仅测试、外部参考/验收工具与离线证据。

## 1. 输入版本与隔离环境

| 官方文件 | 字节 | SHA-256 |
| --- | ---: | --- |
| `config.json` | 3068 | `34abd67be4bab3d749ba7b3ad2daa5fc0a09ab12064a64f053fa244fa26c6004` |
| `processor_config.json` | 1191 | `d89ef49ce9cd37fbf510158e13c1ef063d9286411c1ec9049932dbe0487143b1` |
| `tokenizer.json` | 19990378 | `40e444c744512f423da4c8443c47c21e22ff76056ba4e9796a81c04c13a9daf0` |
| `tokenizer_config.json` | 1148 | `bef247a6b4d35e878d074738ae63532fb230d31d2fe362c326b6a729a5c7a7bb` |
| `chat_template.jinja` | 7755 | `273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80` |
| `model.safetensors` | 18815757458 | `b6d5dff9e632973991f1d0cbfcfd26c42ffd66fbb8ebd6f852aece08e9794fa4` |

- 隔离缓存：`/Volumes/外挂/cache/ghostane-t54j-wemm-9b-video-cache/{home,tmp,hf-home}`（探针）及后续 `evidence-work`；源目录前后快照一致（`source_readonly_unchanged=true`）。
- 外部探针环境：`/Volumes/外挂/cache/wemm-ref-venv/bin/python`（Python 3.12.15 / torch 2.14.1 / transformers 5.11.0 / torchvision 0.29.2 / qwen-vl-utils 0.0.14 / PyAV 19.1.0），仅 AutoProcessor，无 AutoModel/权重加载/前向。
- 主机：Apple M5 Pro arm64，64 GiB RAM，macOS 27.2.1。当前 AutoProcessor-only 峰值 RSS `1,134,297,088 B`；无 `ghost-ane-embed`/`ane_trace`/参考生成进程运行。

## 2. 9B processor/video config、分词声明与现有规则核对

| 项目 | 4B 官方 | 9B 官方（本款实测/配置） | 现有原生规则实际 |
| --- | --- | --- | --- |
| text hidden / intermediate | 2560 / 9216 | 4096 / 12288 | `load_wemm_config` 从 config 读取，无需常量改动 |
| MRL | `[64,128,256,512,1024,2560]` | `[64,128,256,512,1024,2048,4096]` | 配置驱动；9B 单测锁定 7 档 |
| vision depth / hidden / intermediate / out_hidden | 24 / 1024 / 4096 / 2560 | 27 / 1152 / 4304 / 4096 | `WemmVisionGeometry` 配置驱动，27 blocks；333 张量升位 FP32 共 `1,824,041,920 B` |
| processor `patch×merge` / temporal | 32 / 2 | 32 / 2 | 同为因子 32，temporal=2 |
| processor `shortest_edge` | 4096 | 4096 | `processor_min_pixels=4096` |
| processor `longest_edge` | 234881024 | **25165824** | `processor_max_pixels=25165824`，由 9B `processor_config.json` 读入 |
| processor resample / mean/std / rescale | 3 (BICUBIC) / 0.5 / 1/255 | 同左 | `qwen3vl_processor_resize` 使用配置 bounds，torchvision antialias 阶段按既有 VL 规则 |
| `video_processor` 声明 fps/min/max | 2 / 4 / 768 | 2 / 4 / 768 | qwen-vl-utils 0.0.14 `process_vision_info` 按自身 fps=2/min=4/max=768 采样并传 `do_sample_frames=False`；与既有 VL 规则一致 |
| normalizer | `Sequence[Replace(Regex("\\n$"), ""), NFC]` | **相同**（tokenizer.json 与 2B/4B 字节相同） | `WemmTokenizer` 按声明 legacy newline-strip；**不是** T52c 合成 Omni-9B NFC-only 用例的声明 |
| vision/video token ids | 248056 / 248057 / <embedding>248077 | 同左（probe 实测） | 原生模板/分词沿用 248057、248077 |

**结论**：9B 唯一新增的 processor/video 差异 `longest_edge=25165824` 已由现有多型号配置驱动读取；deeper/wider vision 与 4096 维 trunk/MRL 已由共享实现覆盖。未发现具体 9B 失败场景，因此不改生产规则，旧型号行为保持。AutoProcessor 实测视频首例 `input_ids` 头为 `[248045,846,248053,...]`（无前导 198），尾为 `[...,248054,248046,248077]`（无尾随 198），与 legacy 声明一致。

## 3. 官方 AutoProcessor-only 探针（实际运行 exit 0）

- 工具：`tools/t54j_reference/probe_processor.py`；输入为只读官方 9B 目录 + 共享 T54h 视频夹具 + T50 图文夹具。
- 产物：`tools/t54j_reference/references/WeMM-Embedding-9B-video/processor_manifest.json`（SHA-256 `c7115854e8d14f47849d5833ef8632855c387789afcb01ffe5886fe04db2ba90`）；日志 `t54j-wemm-9b-video.processor-probe.txt`。
- 探针只加载 AutoProcessor；未保存全量权重参考，未启动引擎/ANE。官方处理器按未修改的 qwen_vl_utils 采样/缩放/模板与 Qwen3VLVideoProcessor 执行。

### 3.1 视频 8 用例 + 768 帧上限（输入 → 官方处理器预期/实得）

| 用例 | 输入夹具 | 采样 indices（实际源 fps） | 时间戳 token / 解码文本 | 缩放尺寸 / grid | patches / video tokens | prompt tokens（预期=官方实得） |
| --- | --- | --- | --- | --- | ---: | ---: |
| `video-mp4-only` | `video_gradient_12f_64x64.mp4`，12f@6fps | `[0,4,7,11]` | `[0.333333,1.5]` / `<0.3 seconds>,<1.5 seconds>` | 384×384 / 2×24×24 | 1152 / 288 | 310 |
| `video-mp4-text-leading` | 同片，扁平文本在前 | `[0,4,7,11]` | 同上 | 384×384 / 2×24×24 | 1152 / 288 | 316 |
| `video-mp4-array-video-then-text` | 同片，有序数组视频在前文本后 | `[0,4,7,11]` | 同上 | 384×384 / 2×24×24 | 1152 / 288 | 315 |
| `video-mp4-explicit-middle` | 同片，显式 `<\|video\|>` 在中间 | `[0,4,7,11]` | 同上 | 384×384 / 2×24×24 | 1152 / 288 | 317 |
| `video-audio-track-visual-only` | `video_audio_track_12f_64x64.mp4`，AAC 2s 音轨，视觉路径 | `[0,4,7,11]` | 同上 | 384×384 / 2×24×24 | 1152 / 288 | 310 |
| `video-mov-prores-resize` | `video_resize_10f_96x64.mov`，ProRes4444 10f@5fps | `[0,3,6,9]` | `[0.3,1.5]` / `<0.3 seconds>,<1.5 seconds>` | 448×320 / 2×20×28 | 1120 / 280 | 302 |
| `video-tiny-two-frames` | `video_tiny_3f_64x64.mp4`，3f@24fps | `[0,2]` | `[0.041667]` / `<0.0 seconds>` | 384×384 / 1×24×24 | 576 / 144 | 158 |
| `video-24frames-2048-bracket` | `video_24f_96source_64x64.mp4`，96f@8fps | 24 帧 `[0,4,8,...,95]` | 12 对 `0.25..11.625` s | 384×384 / 12×24×24 | 6912 / 1728 | 1832 |
| `video-sampling-768cap`（仅采样） | `video_sampling_768cap_800f_64x64.mp4`，800f@1fps | 请求 1600 → 偶数 cap 768（首 0..，尾 ..799） | n/a | n/a | n/a | n/a |

- 预算：每例 `patches=grid_t*grid_h*grid_w`、`video_tokens=patches/4`，prompt tokens 最大 1832 ≤ 上下文 32768；768 cap 生效。
- 每一视频 prompt 的 `input_ids` 尾均为 `<embedding>`=248077；官方处理器实际返回这些值作为后续原生对照预期。

### 3.2 图文 4 用例（官方 9B AutoProcessor 实际）

| 用例 | 官方 input_ids tokens | image grid | 尾部 | 原生引擎实际 |
| --- | ---: | --- | --- | --- |
| `image-square-only` (`square_gradient_96x96.png`) | 70 | 1×16×16 | `...,248054,248046,248077` | 待授权真实服务 |
| `image-wide-text-appended` (`wide_landscape_640x240.png` + 扁平文本) | 177 | 1×16×40 | 同尾 | 待授权真实服务 |
| `image-portrait-array-first` (`portrait_shapes_180x480.png`，数组图像先文本后) | 102 | 1×30×12 | 同上 | 待授权真实服务 |
| `image-asymmetric-explicit-middle` (`asymmetric_333x197.png`，显式中间占位) | 88 | 1×14×22 | 同上 | 待授权真实服务 |

## 4. 原生离线前端对照（实际运行 exit 0：63 checks / 0 failures）

命令：`wemm_video_9b_offline_tests <9B只读模型> tools/t54j_reference/references/WeMM-Embedding-9B-video tools/t54h_reference/videos tools/t50_reference/images --frontend-only`。
输入官方 9B `AutoProcessor` 探针 manifest + 只读 9B config/tokenizer；未加载视觉/文本权重，未启动 ANE。日志 `t54j-wemm-9b-video.offline-frontend.txt`（SHA-256 `6cf89a90d2b92d9d52961fae8a1eff860c662efe47b486da5d41b25352e81e02`）。

| 用例 | 预期（官方 9B manifest） | 原生实际 | 判定 |
| --- | --- | --- | --- |
| `video-mp4-only` | indices `[0,4,7,11]`，384×384/2×24×24，288 tokens，L=310 | AVFoundation 解码/采样、预处理网格、时间戳、Qwen3VL 模板分词逐项一致；input_ids 310 逐 token 相等，尾 248077 | PASS |
| `video-mp4-text-leading` | 288 video tokens，L=316 | 逐项一致；316 逐 token 相等 | PASS |
| `video-mp4-array-video-then-text` | 288 video tokens，L=315 | 逐项一致；315 逐 token 相等（顺序正确） | PASS |
| `video-mp4-explicit-middle` | 288 video tokens，L=317 | 逐项一致；317 逐 token 相等（前后文本位置保持） | PASS |
| `video-audio-track-visual-only` | 288 video tokens，L=310 | 只走视觉路径，忽略 AAC；310 逐 token 相等 | PASS |
| `video-mov-prores-resize` | indices `[0,3,6,9]`，448×320/2×20×28，280 tokens，L=302 | 逐项一致；302 逐 token 相等 | PASS |
| `video-tiny-two-frames` | indices `[0,2]`，384×384/1×24×24，144 tokens，L=158 | 逐项一致；158 逐 token 相等 | PASS |
| `video-24frames-2048-bracket` | 24 帧 indices，384×384/12×24×24，1728 tokens，L=1832 | 逐项一致；1832 逐 token 相等 | PASS |
| `video-sampling-768cap` | 768 indices | AVFoundation 原生选择 768 个 indices，与官方逐项一致 | PASS |

- 另锁定 9B 非音频视频规则（fps=2/min=4/max=768、factor32、总像素预算、processor 4096..25165824）、模型身份 `wemm-embedding-9b`、32 层 H4096、输出维/MRL 声明、embedding id 248077、非法音频容器/远程 URL/损坏 data URI 的前端拒绝。
- **未在本节验证**：像素值 vs 官方处理器/视觉塔输出、MRoPE `position_ids`、最终向量；这些依赖全量官方参考/模型前向，尚待窗口。

## 5. 配置与既有回归（实际运行 exit 0）

- `wemm_multishard_config_tests`：**134 checks / 0 failures**（日志 `t54j-wemm-9b-video.offline-config-unit.txt`）。新增 T54j 段 16 项：实际形态的合成 9B config/processor，验证非音频、身份/IndexSignature 与 Omni-9B 隔离、H4096/32层、MRL 七档、`wemm_ane_32l_h4096_64`、`processor_max_pixels=25165824`、配置驱动 vision 27/H1152/I4304/out4096 及 333 张量/1,824,041,920 B。旧 4B/Omni 测试保持通过。
- `wemm_video_tests`：**73 checks / 0 failures**（日志 `t54j-wemm-9b-video.offline-video-unit.txt`），既有 Omni-0.9B/2B/4B 视频规则回归通过。
- 工具脚本：7 个 Python 文件 `compile()` 语法通过，5 个 CLI `--help` 均 exit 0；`compare_vectors.py` 合成 4096/MRL 精确向量正例 exit 0 `ALL_PASSED=True`、篡改 data URI 向量的负例 exit 1；未留 `__pycache__`。
- 轻量构建：CMake configure exit 0；`cmake --build build --target wemm_video_9b_offline_tests wemm_multishard_config_tests wemm_video_tests -j 8` exit 0（仅有既有源文件未使用符号 warning，新文件无 warning）。

## 6. 尚未运行（解锁条件与计划）

| 待办 | 所需独家窗口 | 命令/预期输出 |
| --- | --- | --- |
| 官方 9B CPU FP32 参考：8 视频 + 4 图文，final/final_fp32/MRL/positions，3 个 tower npz | **内存窗口 A**（约 36GB FP32 权重+激活；由 lead 确认 GhostSplash/内存释放） | `PY -B tools/t54j_reference/generate_reference.py --model-dir <9B> --out-dir tools/t54j_reference/references/WeMM-Embedding-9B-video` |
| 全量原生离线（CPU FP32 27-block 视觉塔，无 ANE）：像素对比、MRoPE、视觉塔计算段与官方参考余弦 | 可在 A 完成后、内存允许时；视觉塔权重 FP32 约1.82GB | `./build/wemm_video_9b_offline_tests <9B> <refs> <videos> <images>`（去掉 `--frontend-only`） |
| 构建/真实 `ghost-ane-embed`：冷/热缓存、8 视频+4 图文、MRL、26 无音频/协议拒绝与恢复、延迟/内存/实际档位 | **ANE 窗口 B** | `collect_evidence.py --binary ./build/ghost-ane-embed --prefix t54j-wemm-9b-video ...` + `compare_vectors.py` |
| 外部 IOReport workload/idle 与运行期/退出 IORegistry | 同窗口 B | `./build/ane_trace ...` + `service_trace_workload.py`；精确 PID SIGTERM 收尾 |

因此当前验收项均未最终关闭：AutoProcessor/原生前端的 9B 配置、分词、顺序、采样/网格/token 预算已实测；FP32 精度门限、输出 4096/MRL 维度、真实引擎无音频拒绝及 ANE 分布证据尚待追加。

## 7. 改动与产物清单

- 工具：`tools/t54j_reference/{README.md,cases.py,official_helpers.py,probe_processor.py,generate_reference.py,collect_evidence.py,compare_vectors.py,service_trace_workload.py}`；轻量参考 `tools/t54j_reference/references/WeMM-Embedding-9B-video/processor_manifest.json`。
- 测试：`tests/wemm_video_9b_offline_tests.cpp`（新）；`tests/wemm_multishard_config_tests.cpp`（增 9B 段）；`CMakeLists.txt`（新 target/test `wemm_video_9b_offline_tests` / `wemm_video_9b_offline`）。
- 证据：本说明 + `t54j-wemm-9b-video.{processor-probe,offline-frontend,offline-config-unit,offline-video-unit}.txt`。尚无 `t54j-wemm-9b-video.json`、`.responses.json`、`.compare.json`、真实服务日志或 trace，不伪造。
