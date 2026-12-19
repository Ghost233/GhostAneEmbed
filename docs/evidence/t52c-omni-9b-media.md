# T52c · WeMM-Embedding-Omni-9B 媒体适配验收证据

- 工单：Ghost233/GhostAneEmbed#70（关联总工单 Ghost233/Ghost233HomeRepo#13，用户故事 9、20；视频联验按工单说明留归 T54g）
- 模型：`tencent/WeMM-Embedding-Omni-9B`（只读 4-shard safetensors，`/Volumes/外挂/cache/wemm-embedding-omni-9B-official`，`source_readonly_unchanged=true`）
- 主机与系统：Apple Silicon arm64，`macOS-27.2.1-arm64-arm-64bit`（Python `platform.platform()`）
- 引擎：`./build/ghost-ane-embed`（`ghost-ane-embed 0.1.0`，分支 `issue/70-t52c-omni-9b-media`，基准 `2845ca4`；运行时零 Python/ffmpeg 子进程依赖）。媒体验收时修复后二进制 SHA-256：`34e8d7b4b8d9ce202d500f736d745b23df25099a2e38f81f6f8164e6f2a36ba1`；随后按 lead 指示补齐纯文本 `--allow-truncate` NFC 边界后重新构建，当前二进制 SHA-256：`171807c950e4a3d37e21d50b74c8fd8ecad9a5da59684a6a90571dcbb7d45e37`（本次仅改文本规划，未再启动 ANE；最终 FP32 复验须用最新二进制）
- 外部参考环境：`/Volumes/外挂/cache/wemm-ref-venv/bin/python`（Python 3.12.15 / PyTorch 2.14.1 / Transformers 5.11.0 / NumPy 2.5.3）
- 隔离环境：`HOME=CFFIXED_USER_HOME=/Volumes/外挂/cache/ghostane-t52c-omni-9b-media-cache/home`、`TMPDIR=.../tmp`、`HF_HOME=.../hf-home`、`HF_MODULES_CACHE=.../hf-modules`、缓存 `--cache-dir .../ane-cache`
- 范围：按实际 9B config 复用主线配置驱动视觉/音频塔、9B 分词声明修复与 32 层 ANE 预算；未引入新权重格式或动态 MoE/生成/远程媒体下载/宿主集成。
- **当前状态（待最终 FP32）**：离线 85/71/40 与既有回归全通过；真实服务功能/几何/懒加载/拒绝/恢复/ioreg/资源释放全通过；对官方 CPU BF16 诊断参考 14/24 行 ≥0.999、10/24 行 <0.999（`all_pass=false`）。最终 0.999 门禁须待官方 CPU FP32 全模型参考复验，BF16 仅作诊断、不替代最终口径（见 §4、§5.6）。

## 1. 输入版本、实际配置与几何核对

| 项目 | 实测/配置值 |
| --- | --- |
| 文本主干 | `hidden_size=4096`, 32 层（24 GDN + 8 full attention），`function=wemm_ane_32l_h4096_64`，`profile=ane-fp16+cpu-fp32`，116 ANE 私有程序（含尾 12 层 `mlp_down` CPU FP32 辅助） |
| 池化/MRL | `pooling=last`, `pooling_normalization=bf16_prefix`, `embedding_dimension=4096`, `mrl_dimensions=[64,128,256,512,1024,2048,4096]`, `context_length=32768` |
| 视觉塔（shard4 `model-00004-of-00004.safetensors`） | Qwen3.5 ViT：`depth=27`, `hidden_size=1152`, `num_heads=16`（head_dim 72）, `intermediate_size=4304`, `out_hidden_size=4096`, patch 16 / temporal 2 / merge 2, `num_position_embeddings=2304`（48×48）, `hidden_act=gelu_pytorch_tanh`; merger 4608→4608→4096；333 tensors，FP32 1,824,041,920 bytes；CPU FP32（Accelerate `cblas_sgemm` + scalar FP32） |
| 音频塔（shard1 `model-00001-of-00004.safetensors`） | Whisper encoder `encoder_layers=32`, `d_model=1280`, `encoder_attention_heads=20`, `encoder_ffn_dim=5120`, `num_mel_bins=128`, `max_source_positions=1500`; `second_per_window=second_stride=0.1` → 5-frame window，**300 tokens/chunk**；2-layer Q-Former `hidden_size=4104`, `encoder_width=1280`, `num_attention_heads=12`（head_dim 342）, `intermediate_size=12288`, `out_hidden_size=4096`; `audio_proj` 4104→4096；544 BF16 tensors（另 1 个 I64 `position_ids` 常量不加载），FP32 4,315,156,512 bytes；CPU FP32 |
| 预处理配置 | `preprocessor_config.json` SHA-256 `27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516`（size shortest_edge 65536 / longest_edge 16777216，patch16 temporal2 merge2，mean/std 0.5/0.5）；`processor_config.json` `d02a1468...e59b135`；`video_preprocessor_config.json` `7768af27...6986d13`；与 0.9B/3B/5B 官方文件逐字节相同 |
| 官方处理/模型脚本 | `processing_wemm_embedding.py` `974566a2...9368591`、`media_loader.py` `691b5d5d...5ec75`、`decode_worker.py` `ee93d687...254275`、`h5_modeling_bert.py` `3f62ed49...61955f`、`h5_modeling_whisper.py` `30fb8763...0f3f8`、`modeling_wemm_embedding.py` `8e3715c3...d53d02b`、`modeling_qwen3_5.py` `83cb0b31...cf78ca6`（仅 9B 该文件与 5B 不同） |
| `config.json` SHA-256 | `49d630b3ecc1d6f870d47743522bdd520d04e36d3c354f153a061d77670d1adb`（6367 bytes） |
| `tokenizer.json` / `tokenizer_config.json` SHA-256 | `4773b760be4a316c71d9718cc4cd5299a876b326b7ab665d1184a9aeebb8b05b`（normalizer NFC-only，保留模板首尾换行 token 198）/ `1fc5c245a8105b366e6bb103d448e462fda0e1177405f02678aa0c7b3f1dbeb3` |
| `model.safetensors.index.json` SHA-256 | `9514ae0b2d5a11e39c66ef5edbe55dd2bc37059ae9b42bf2bfa59c5d447afa4e`；1305 tensors（text 426 / visual 333 / audio 545 / logit_scale 1），total_size 18,940,989,938 bytes |
| 四个 shard SHA-256 | shard1 `8bc490c6f11cf0c032584e0f8364cae5bb1fd9d0f4f71e0cf2f915d3bb97c606`; shard2 `86a81195b8d7a3051ffba96ab4a1ac85ee794e49ff0b281120e5518bfb98cfc6`; shard3 `9127ed3c1a59688230df558d1007ddef04d33ae800aae42ae66303399e966b17`; shard4 `4a58e7b4dd3203d0ccb912da4765a0e2773499cb1e0b7bd61f5f095a716fc6dc` |
| 完整哈希清单 | `docs/evidence/t52c-omni-9b-media.input-hashes.json`（只读官方目录，逐文件 SHA-256/bytes/mtime） |

## 2. 离线核对：原生配置、头部 probe、预处理与分词（均未加载权重，不占 ANE）

### 2.1 原生配置解析与 header-only probe（`wemm_omni9b_media_tests`，71 checks / 0 failures）

- 从实际官方 `config.json` 解析：视觉 27×1152、16 heads（head_dim 72）、ffn 4304、merger 4608→4608→4096、pos 2304、333 tensors/1,824,041,920 FP32 bytes；音频 Whisper 32×1280/20 heads/ffn 5120/128 mel/1500 positions/0.1s→300 windows/chunk，Q-Former 2×4104（12 heads/head_dim 342，encoder_width 1280，ffn 12288）→4096，544 tensors/4,315,156,512 FP32 bytes。
- `WemmVisionTower::probe`：`available=true, state=unloaded, profile=cpu-fp32, compute_units=cpu, blocks=27, hidden=1152, out_hidden=4096, weight_tensors=333, source_file=model-00004-of-00004.safetensors, projector_type=qwen3vl_merger`。
- `WemmAudioTower::probe`：`available=true, state=unloaded, profile=cpu-fp32, compute_units=cpu, format=safetensors, whisper_layers=32, qformer_layers=2, hidden=1280, encoder_width=1280, qformer_hidden=4104, out_hidden=4096, mel_bins=128, second_per_window=0.1, tokens_per_chunk=300, weight_tensors=544`，资源指向 shard1。
- 外部 processor-only manifest 的 `vision_config/audio_config/qformer_config/output_dimension/mrl_dimensions` 与原生解析结果逐项一致；manifest 由 `collect_official.py --processor-only` 生成，未加载任何模型权重（`processor_only=true`）。

### 2.2 预处理对照（官方 PyTorch processor-only vs 原生 ImageIO/AudioToolbox + 预处理）

主夹具为 Pillow 无损 PNG（原始 JPG/WebP 另存对照，不进入主门禁）与 PCM16 mono 16kHz WAV。

| 用例 | 原始尺寸 | 原生/官方 resized | 官方 grid [T,H,W] | merged tokens | pixel_values 形状 | max_abs（原生 vs 官方） |
| --- | --- | --- | --- | ---: | --- | ---: |
| `image-square-only` | 96×96 | 256×256 | [1,16,16] | 64 | [256,1536] | 0.000000 |
| `image-wide-text-appended` | 640×240 | 640×256 | [1,16,40] | 160 | [640,1536] | 0.000000 |
| `image-portrait-array-first` | 180×480 | 192×480 | [1,30,12] | 90 | [360,1536] | 0.000000 |
| `image-asymmetric-explicit-middle` | 333×197 | 352×224 | [1,14,22] | 77 | [308,1536] | 0.000000 |
| `image-large-wide-1024x448-only` | 1024×448 | 1024×448 | [1,28,64] | 448 | [1792,1536] | 0.000000 |

| 音频用例 | 夹具 | 时长(s) | 官方/原生 chunks | mel bins | audio_tokens | 分组 tokens | 分组时间戳(s) | audio_features 形状 | max_abs（原生 vs 官方） |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | ---: |
| `audio-tone-short-only` | `tone440_0.8s.wav` | 0.8 | 1/1 | 128 | 300 | `[300]` | `[0.0]` | [1,128,3000] | 0.000008 |
| `audio-speech-only` | `speech.wav` | 2.6707 | 1/1 | 128 | 300 | `[300]` | `[0.0]` | [1,128,3000] | 0.000022 |
| `audio-text-then-appended` | `chord_1.6s.wav` | 1.6 | 1/1 | 128 | 300 | `[300]` | `[0.0]` | [1,128,3000] | 0.000014 |
| `audio-explicit-middle` | `tone440_0.8s.wav` | 0.8 | 1/1 | 128 | 300 | `[300]` | `[0.0]` | [1,128,3000] | 0.000008 |
| `audio-boundary-5.2s` | `boundary_5.2s.wav` | 5.2 | 1/1 | 128 | 300 | `[50,250]` | `[0.0,5.0]` | [1,128,3000] | 0.000058 |
| `audio-two-chunk-30.2s` | `long_30.2s.wav` | 30.2 | 2/2 | 128 | 600 | `[50,50,50,50,50,50,300]` | `[0.0,5.0,10.0,15.0,20.0,25.0,30.0]` | [2,128,3000] | 0.000058 |

- 全部 11 个预处理用例通过有限值检查；图片归一化 patch 逐元素完全相等，128-mel 特征最大绝对差 5.8e-5（阈值 1e-4）。官方 `audio_embeds` 形状应为 `[chunks,300,4096]`，`image_embeds` 应为 `[merged_tokens,4096]`（由全量参考采集验证，见 §4）。

### 2.3 原生模板/分词/分组对照（`wemm_media_tokenizer_tests` 对 9B 官方 manifest，40 checks / 0 failures）

- 8 个图像用例（5 PNG 主门禁 + 3 原始 JPG/WebP）与 6 个音频用例：原生 `<\|image\|>` / `<\|audio\|>` 渲染后经 9B 官方 `tokenizer.json` 分词，`input_ids` 与官方 processor 逐 token 相等。
- 9B 实际 token 数示例：图像 73/73（square）、179/179（wide+text）、105/105（portrait）、90/90（asymmetric）、457/457（large wide）；音频 315/315（tone/speech）、320/320（chord+text）、321/321（explicit middle、5.2s boundary）、656/656（30.2s two-chunk 600 audio tokens）。
- 独立音频分组（0.0s/5.0s 边界，300 tokens/chunk）与官方 manifest 的分组 token 数、时间戳逐项相等。

### 2.4 定向回归与既有测试

| 测试目标 | 结果 | 关键覆盖 |
| --- | :---: | --- |
| `wemm_long_context_tests`（T52c 增补；含后续文本截断补齐） | 96 checks, 0 failures | 原 71 项旧模板/截断/拒绝不变；新增 14 项 9B NFC-only 媒体模板回归 + 11 项 9B NFC-only 纯文本 `--allow-truncate` 回归（见 §2.5）；旧 5-token 行为与错误诊断保持 |
| `wemm_omni9b_media_tests`（T52c 新增） | 71 checks, 0 failures | 实际 9B config/probe + 官方 processor 预处理逐值对照（见 §2.1–2.2） |
| `wemm_media_tokenizer_tests`（T52b 工具复用） | 40 checks, 0 failures | 9B 官方 tokenizer + processor-only manifest 的模板/分词/分组对照 |
| `wemm_vision_tests` / `wemm_audio_tests` | 49 / 60 checks, 0 failures | 0.9B–9B 配置解析、非法配置拒绝、预处理/分组回归 |
| `wemm_multishard_config_tests` | 114 checks, 0 failures | 9B 文本配置/MRL/4-shard 非对称 GDN/IndexSignature |
| `wemm_interleave_tests` / `wemm_video_tests` / `wemm_video_audio_tests` | 28 / 73 / 51 checks, 0 failures | 交错模板与位置、视频/联合预处理回归（视频实机留 T54g） |

### 2.5 相邻风险补齐：9B NFC 7-token 纯文本 `--allow-truncate` 边界（离线红→绿）

- 风险披露：`plan_wemm_text_run` 原先对任何文本都按旧 5-token（前缀 3 + 后缀 2）截断。9B NFC-only 实际纯文本 token 为 `[198, im_start, user, 198, content..., im_end, 198, embedding]`，旧逻辑在超长截断时会丢掉 `<im_end>`、错留/错删模板换行，并把 `context_limit=6` 误判为可截断。
- 红测（先写测试、修复前运行）：`./build/wemm_long_context_tests` exit `1`，`96 checks, 5 failures`（新增 11 项中 5 项复现缺陷：65→64 截断边界错误、截断到 7 未保留 `<im_end>`、context 6 未拒绝、直接 marker 前缀截断错误、直接 marker context 5 未拒绝）；完整输出 `t52c-omni-9b-media.offline-text-truncation-red.txt`。
- 修复：把媒体规划已用的边界识别抽取为共享 `detect_wemm_template_boundaries`（匿名命名空间），媒体与文本规划共用。文本规划仅对声明的 NFC 模板（保留前导换行）使用识别长度：普通文本前缀 4 + 后缀 3 = 7 protected tokens，直接 `vision_start/audio_start` 前缀 3 + 后缀 3 = 6 protected tokens；对 NFC 畸形边界返回边界诊断、不静默回退旧逻辑。旧 5-token 前缀 3/后缀 2、`<5` 拒绝及错误文案、精确/超长默认拒绝行为保持不变。
- 绿测（修复后重建运行）：`./build/wemm_long_context_tests` exit `0`，`96 checks, 0 failures`。新增 11 项覆盖：NFC exact fit 64（关闭/开启 `--allow-truncate` 均不变）；超长默认拒绝含 `--allow-truncate` 提示；65→64 保留 4-token 前缀 + 57 leading content + 完整 `[im_end,198,embedding]`；截断到 7 仅保留 protected 边界；context 6 < 7 拒绝且报真实 protected 数；直接 marker 前缀（3+3）截断正确且 context 5 < 6 拒绝；legacy 3+2 截断、最小 5-token 截断、context 4 旧诊断均不变；拒绝/截断后正常 NFC 32-token 输入仍原样通过。输出 `t52c-omni-9b-media.offline-text-truncation-green.txt`。
- 回归：重建后全部离线测试见 §2.4 与 `t52c-omni-9b-media.offline-regression.txt`（`wemm_long_context_tests` 96 / vision 49 / audio 60 / multishard 114 / interleave 28 / video 73 / video_audio 51，全部 0 failures；`wemm_omni9b_media_tests` 71、`wemm_media_tokenizer_tests` 40 仍通过）。当前二进制 SHA-256 `171807c9...d45e37`。为保证 #87 B 独占 ANE，补齐文本边界后未再启动真实引擎，待最终 FP32 窗口用最新二进制复验。

## 3. 首次真实服务失败基线、根因与修复（TDD 回归）

- 首轮真实服务使用修复前二进制（SHA-256 `21ab21c2...9234e1a`）：冷缓存启动 `READY in 73.12s`（loading 503 采样 181 次，PID 70640），`/props` 几何与懒加载校验通过；首张图像请求 HTTP 400：`native WeMM multimodal template boundary tokens are malformed: expected the <​|im_start|>user prefix and the trailing <​|im_end|><embedding> suffix`；进程由脚本精确 SIGTERM 回收，exit `1`。原始记录：`t52c-omni-9b-media.baseline-failure.log`、`.baseline-failure.service.log`、`.baseline-failure.props-initial.json`。
- 根因：T48 的分词修复让原生 tokenizer 遵守 9B `tokenizer.json` 的 NFC-only normalizer，保留模板首尾换行；9B 实际媒体 prompt 边界为 `[198, im_start, user, 198, ..., im_end, 198, embedding]`（前缀 4 + 后缀 3）。`src/wemm_long_context.cpp` 的 `plan_wemm_media_run` 仍按旧 0.9B/3B/5B 5-token 模板校验前缀 `[im_start,user,(newline|marker)]`、后缀 `[im_end,embedding]`，故所有 9B 媒体请求在规划阶段被拒。T48 只验文本未覆盖媒体规划。
- 修复：`plan_wemm_media_run` 动态识别旧 5-token 模板（前缀 2/3，后缀 2）与 Omni-9B NFC-only 模板（前缀 3/4，后缀 3）；保护区间、截断与 `protected_tokens/protected_media_tokens` 计数改用识别出的 `prefix_len/suffix_len`；要求旧/NFC 风格一致，否则按原 malformed 诊断拒绝；旧 5-token 行为与错误子串保持。新增 §2.4 的 14 项 9B 回归并在重建后全部通过（`wemm_long_context_tests` exit 0）。
- 修复未放宽任何业务门限，未改权重格式、模型识别或 ANE 预算。

## 4. 独立官方参考采集（诊断口径：CPU BF16，非最终 FP32 门禁）

按 lead 决策，在用户侧 wired 内存紧张期间先采官方 PyTorch CPU **bfloat16** 全模型参考作为诊断对照，**不能替代最终官方 CPU FP32 门槛（0.999 不降）**；完整 FP32 参考仍待后续内存释放或另行批准。

- 采集命令：`tools/t52c_reference/collect_official.py --dtype bfloat16`（隔离 HOME/TMPDIR/HF；只读官方 4 shard；独立输出目录 `/Volumes/外挂/cache/ghostane-t52c-omni-9b-media-cache/references-9b-bf16`）。退出码 `0`，`source_readonly_unchanged=true`。
- 参考环境/身份：`reference_device=cpu`, `reference_dtype=bfloat16`, PyTorch 2.14.1 / Transformers 5.11.0 / Python 3.12.15 / `WeMMEmbeddingOmniProcessor`；manifest SHA-256 `63f082d74779d9c8d2bd7e58e050eb6392e3b21364f5c64336ececafdf4befe0`（15 个 NPZ 哈希见 `.reference-bf16.sha256`）。
- 资源：权重加载（含 4 shard SHA-256 与 1305 tensors）`load_s=3.97`；加载后峰值 RSS 1287.5 MB（safetensors/惰性驻留），采集全程峰值 RSS **15,037.5 MB**（约 14.68 GiB）；运行期间 memory free 34–47%，未触发中止；用例间按 `checkpoint()` 增量落盘。每例 forward 耗时（含 CPU BF16 约 60–111s 音频与 12–72s 图像/交错）与有限值/范数记录在 `t52c-omni-9b-media.reference-bf16.manifest.json`（摘要表见下）。

| 参考用例 | tokens | MRL 档位 | 官方 forward 耗时 (s) | finite | 最终范数 |
| --- | ---: | --- | ---: | :---: | ---: |
| `image-square-only` | 73 | 4096 only | 21.18 | true | 0.996943 |
| `image-wide-text-appended` | 179 | 64/128/256/512/1024/2048/4096 | 27.27 | true | 1.002255 |
| `image-portrait-array-first` | 105 | 4096 only | 14.57 | true | 1.000290 |
| `image-asymmetric-explicit-middle` | 90 | 4096 only | 12.03 | true | 1.000684 |
| `image-large-wide-1024x448-only` | 457 | 4096 only | 53.83 | true | 0.998129 |
| `raw-jpg-wide-text-appended` | 179 | 4096 only | 21.51 | true | 1.002255 |
| `raw-webp-portrait-array-first` | 105 | 4096 only | 15.14 | true | 1.000290 |
| `raw-webp-asymmetric-explicit-middle` | 90 | 4096 only | 22.24 | true | 1.000684 |
| `audio-tone-short-only` | 315 | 4096 only | 71.19 | true | 1.001623 |
| `audio-speech-only` | 315 | 64/128/256/512/1024/2048/4096 | 60.86 | true | 0.997833 |
| `audio-text-then-appended` | 320 | 4096 only | 60.89 | true | 0.999128 |
| `audio-explicit-middle` | 321 | 4096 only | 58.83 | true | 1.000643 |
| `audio-boundary-5.2s` | 321 | 4096 only | 62.45 | true | 0.996716 |
| `audio-two-chunk-30.2s` | 656 | 4096 only | 111.05 | true | 1.001018 |
| `interleave-image-audio-text` | 383 | 4096 only | 72.60 | true | 0.999280 |

## 5. 真实引擎进程 HTTP 验收（独占 ANE；修复后待重跑）

### 5.1 启动、几何、懒加载与执行分布

- 修复后二进制（SHA-256 `34e8d7b4...a36ba1`）在独占 ANE 窗口执行 `run_acceptance.py --ref-dir .../references-9b-bf16`：引擎 PID `74355`，脚本退出码 `1`（报告 `all_pass=false`，仅因 §5.2 中 10/24 行对 BF16 诊断参考余弦 `<0.999`）。进程精确 SIGTERM 后 `ps -p 74355` 无结果、`pgrep -x ghost-ane-embed` 无进程、`exit_code=0`。
- 启动（暖缓存）：`READY in 33.34s`（加载期 `/health` 503 采样 80 次）；`cache_hit=true`, `cache_status=hit`, `total_prepare_ms=32296.4`, `tokenizer_load_ms=141.6`, `weight_prepare_ms=12336.8`, `ane_compile_ms=16984.7`, `ane_load_ms=639.8`, 准备阶段 `peak_rss_mb=3661.6`；32 层（24 GDN + 8 full attention）/116 个 ANE 私有内核，profile `ane-fp16+cpu-fp32`，`output_dim=4096`。
- 初始 `/props`（`.props-initial.json`）：`model=wemm-embedding-omni-9b`, `output_dimensions=4096`, `mrl_dimensions=[64,128,256,512,1024,2048,4096]`, `context_length=32768`, `modalities=[text,image,video,audio]`, `modality_towers`: `text=loaded`, `vision=unloaded(available=true)`, `audio=unloaded(available=true)`；`vision_source`: blocks=27, hidden=1152, out_hidden=4096, source_tensors=333, weight_tensors=333, weight_bytes_fp32=1824041920, source_file=model-00004-of-00004.safetensors。
- 首图请求后（`.props-after-image.json`）：`vision=loaded`, `audio=unloaded`，独立懒加载成立；服务日志 `wemm vision tower ready: blocks=27 weight_tensors=333 weight_bytes_fp32=1824041920 load_ms=1317.8 peak_rss_mb=5540.5 total_ms=1322.7`。
- 首音频请求后（`.props-after-audio.json`）：`vision=loaded`, `audio=loaded`；服务日志 `wemm audio tower ready: whisper_layers=32 qformer_layers=2 weight_tensors=544 weight_bytes_fp32=4315156512 load_ms=4588.9 peak_rss_mb=6626.1 total_ms=4599.7`；首音频请求日志 `chunks=1 mel_frames=3000 windows=300 audio_tokens=300 decode_ms=16.109 features_ms=1097.973 audio_forward_ms=6096.849`。
- 几何断言 `geometry_all_pass=true`（15/15）：vision ready blocks=27 / tensors=333 / `props.vision_source` hidden=1152 / out_hidden=4096 / tensors=333；audio startup/ready whisper_layers=32, qformer_layers=2, out_hidden=4096, weight_tensors=544；首音频请求 windows=300, audio_tokens=300, mel_frames=3000。
- 执行分布：默认档位 `ane-fp16+cpu-fp32`（`privateANE+CPU`）；9B 文本主干 32 层/116 个 ANE 私有投影程序，GDN 递推/注意力 softmax/RoPE/RMSNorm/gate/residual/embedding lookup/pooling 在 CPU FP32；视觉塔（27 层+merger）与音频塔（Whisper 32 层+Q-Former 2 层+audio_proj）全部诚实 CPU FP32（Accelerate `cblas_sgemm` + scalar FP32），未声称塔在 ANE。

### 5.2 对官方 CPU BF16 诊断参考的向量结果（**诊断口径，非最终门禁**）

门限保持 `0.999`（不调整）；`all_pass=false` 的原因是下列 10 行对 BF16 诊断参考余弦低于 0.999。BF16 参考不能替代官方 CPU FP32 门槛，不能据此判定最终通过或失败；最终需 FP32 参考复验。

| 用例 | 维度 | tokens(实测/参考) | HTTP | finite | L2 norm | `|L2-1|` | 余弦 vs BF16 诊断 | max_abs | 耗时 (ms) | 对 0.999 |
| --- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `image-square-only` | 4096 | 73/73 | 200 | true | 0.999660 | 0.000340 | **0.99961111** | 0.002045 | 4293.3 | PASS |
| `image-wide-text-appended` | 64 | 179/179 | 200 | true | 1.000106 | 0.000106 | **0.99945907** | 0.010132 | 3396.3 | PASS |
| `image-wide-text-appended` | 128 | 179/179 | 200 | true | 0.999844 | 0.000156 | **0.99927357** | 0.008240 | 3148.4 | PASS |
| `image-wide-text-appended` | 256 | 179/179 | 200 | true | 1.000010 | 0.000010 | **0.99914147** | 0.006836 | 3312.6 | PASS |
| `image-wide-text-appended` | 512 | 179/179 | 200 | true | 0.999770 | 0.000230 | **0.99906372** | 0.005798 | 3121.2 | PASS |
| `image-wide-text-appended` | 1024 | 179/179 | 200 | true | 1.000171 | 0.000171 | **0.99895858** | 0.005493 | 3115.1 | FAIL（<0.999） |
| `image-wide-text-appended` | 2048 | 179/179 | 200 | true | 0.999931 | 0.000069 | **0.99886819** | 0.004150 | 3094.6 | FAIL（<0.999） |
| `image-wide-text-appended` | 4096 | 179/179 | 200 | true | 0.999890 | 0.000110 | **0.99895154** | 0.002991 | 3087.1 | FAIL（<0.999） |
| `image-portrait-array-first` | 4096 | 105/105 | 200 | true | 1.000064 | 0.000064 | **0.99951734** | 0.002441 | 1823.3 | PASS |
| `image-asymmetric-explicit-middle` | 4096 | 90/90 | 200 | true | 1.000081 | 0.000081 | **0.99828818** | 0.003784 | 1559.5 | FAIL（<0.999） |
| `image-large-wide-1024x448-only` | 4096 | 457/457 | 200 | true | 0.998705 | 0.001295 | **0.99703682** | 0.004650 | 10773.7 | FAIL（<0.999） |
| `audio-tone-short-only` | 4096 | 315/315 | 200 | true | 1.000224 | 0.000224 | **0.99890380** | 0.002930 | 17724.7 | FAIL（<0.999） |
| `audio-speech-only` | 64 | 315/315 | 200 | true | 1.000603 | 0.000603 | **0.99959178** | 0.009277 | 14698.3 | PASS |
| `audio-speech-only` | 128 | 315/315 | 200 | true | 0.999957 | 0.000043 | **0.99941117** | 0.008301 | 10858.7 | PASS |
| `audio-speech-only` | 256 | 315/315 | 200 | true | 1.000080 | 0.000080 | **0.99924244** | 0.007324 | 10407.6 | PASS |
| `audio-speech-only` | 512 | 315/315 | 200 | true | 1.000358 | 0.000358 | **0.99916545** | 0.006348 | 10571.6 | PASS |
| `audio-speech-only` | 1024 | 315/315 | 200 | true | 0.999861 | 0.000139 | **0.99916254** | 0.004639 | 10018.1 | PASS |
| `audio-speech-only` | 2048 | 315/315 | 200 | true | 1.000018 | 0.000018 | **0.99910249** | 0.003662 | 10401.4 | PASS |
| `audio-speech-only` | 4096 | 315/315 | 200 | true | 0.999933 | 0.000067 | **0.99909824** | 0.002808 | 10460.7 | PASS |
| `audio-text-then-appended` | 4096 | 320/320 | 200 | true | 1.000002 | 0.000002 | **0.99879119** | 0.003174 | 9711.0 | FAIL（<0.999） |
| `audio-explicit-middle` | 4096 | 321/321 | 200 | true | 1.000067 | 0.000067 | **0.99787376** | 0.004227 | 9927.4 | FAIL（<0.999） |
| `audio-boundary-5.2s` | 4096 | 321/321 | 200 | true | 1.000029 | 0.000029 | **0.99896299** | 0.003235 | 9892.1 | FAIL（<0.999） |
| `audio-two-chunk-30.2s` | 4096 | 656/656 | 200 | true | 1.000133 | 0.000133 | **0.99930852** | 0.002319 | 22645.5 | PASS |
| `interleave-image-audio-text` | 4096 | 383/383 | 200 | true | 1.000146 | 0.000146 | **0.99890000** | 0.003174 | 14880.8 | FAIL（<0.999） |

- 汇总：24 行全部 HTTP 200、`finite=true`、`tokens` 与官方参考逐例相等、`L2 norm` 与 1 偏差最大 0.001295（≤0.005）；其中 14 行对 BF16 诊断参考 ≥0.999，10 行 <0.999（最小值 `image-large-wide-1024x448-only` 0.99703682、`audio-explicit-middle` 0.99787376）。
- 补充原始编码器夹具（不进入主门禁，仅记录）：`raw-jpg-wide-text-appended` 0.99839474（FAIL <0.999）；`raw-webp-portrait-array-first` 0.99951734（PASS）；`raw-webp-asymmetric-explicit-middle` 0.99828818（FAIL <0.999）。原始 JPG/WebP 与同帧无损 PNG 的主结果在有效位内一致，编码差异不改变结论方向。
- 归因限制：在缺少官方 CPU FP32 全模型参考前，不能把与 BF16 诊断参考的差异拆分为「引擎 FP16/FP32 近似误差」与「BF16 参考自身舍入误差」；T48 文本经验已证明 BF16 参考自身可低于 0.999（其最终以 FP32 参考判定通过）。因此这里只如实记录诊断数值，不宣称最终精度达标。

### 5.3 拒绝与恢复行为

| 检查项 | 输入 | 预期 | 实际 | 关键诊断 | 结果 |
| --- | --- | --- | --- | --- | :---: |
| `remote-image-url` | `https://example.com/a.png` | HTTP 400 | HTTP 400 | remote image URL is not supported (HTTP 400): ... never downloads remote media | PASS |
| `remote-audio-url` | `https://example.com/a.wav` | HTTP 400 | HTTP 400 | remote audio URL is not supported (HTTP 400): ... never downloads remote media | PASS |
| `corrupt-image-bytes` | `data:image/png;base64,bm90LWEtcG5n` | HTTP 400 | HTTP 400 | image input rejected: image data URI: ImageIO could not decode the image (unsupported or corrupt media) | PASS |
| `corrupt-audio-bytes` | `data:audio/wav;base64,bm90LWEtd2F2` | HTTP 400 | HTTP 400 | audio input rejected: cannot open audio data URI: AudioFileOpenWithCallbacks failed (AudioToolbox OSStatus 19...) | PASS |
| `invalid-mrl-dim-4097` | `dimensions=4097` | HTTP 400 | HTTP 400 | supported dimensions are [64, 128, 256, 512, 1024, 2048, 4096] | PASS |
| `recovery-image-square-only` | 全部拒绝后重发首张图 | HTTP 200，有限、单位范数、对参考 ≥0.999 且与拒绝前一致 | HTTP 200, tokens 73/73, finite=true, L2 0.999660, cos vs BF16 0.99961111, cos_vs_pre_rejection **1.0**, max_abs_vs_pre **0.0**, 2235.8ms | 恢复成功且输出与拒绝前逐值一致 | PASS |

### 5.4 ANE 硬件归属（外部 `ioreg`，独占窗口）

- 采样命令：`ioreg -r -l -c H1xANELoadBalancer -w0` 与 `ioreg -r -l -c H11ANEIn -w0`；归档 `t52c-omni-9b-media.ane-ioreg-during.txt`、`.ane-ioreg-during-audio.txt`、`.ane-ioreg-H11ANEIn.txt`。
- 图像负载期间 `during_image_pid_clients=116`（归属 `pid 74355, ghost-ane-embed`），同次采样总客户端 117；音频负载期间 `during_audio_pid_clients=116`（同 pid），总客户端 117；退出前 `before_exit_pid_clients=116`，总客户端 117。
- 进程精确 SIGTERM 退出并确认 PID 74355 不存活后 `after_pid_clients=0`, `after_total_clients=0`；末次采样后无任何本任务引擎或参考采集进程。H11ANEIn 样本中 `IOUserClientCreator` 计数为 0，ANE 客户端归属以 H1xANELoadBalancer 中 116 条本 pid 记录为准。

### 5.5 延迟、内存与资源

- HTTP 端到端延迟（ms，含文本主干与塔内计算）：图像主门禁 n=11 min 1559.5 / p50 3121.2 / p95 10773.7 / max 10773.7（大图 1024×448，448 media tokens 最慢）；音频 n=12 min 9711.0 / p50 10434.1 / p95 17724.7 / max 22645.5（首个音频请求含 audio 懒加载 17724.7；30.2s 两 chunk 22645.5）；交错 14880.8；补充原始图像 n=3 min 1669.5 / p50 1887.8 / max 3387.9。
- 媒体塔内部耗时示例（服务日志）：视觉 `vision_forward_ms` 约 0.43–5.31s（大图 448 tokens 5.31s；首图含懒加载 vision_ms=456.9ms）；音频单 chunk `audio_forward_ms` 约 6.0–8.1s（`features_ms≈1.1s`），30.2s 两 chunk `audio_ms=13611.8`、总 `total_ms=22639.4`；交错请求 `total_ms≈14.9s`。
- 进程内存：启动准备 `peak_rss_mb=3661.6`；vision ready `peak_rss_mb=5540.5`；audio ready `peak_rss_mb=6626.1`；全部媒体/交错请求日志 `peak_rss_mb` 最大 **7555.9 MB**（约 7.38 GiB），运行期间 memory free 最低约 16% 后回升，未中止；未观察到 OOM。此前 10–15GB 为启动前粗估，实测峰值以服务日志 7555.9MB 为准。
- 未宣称批量有效吞吐：本次脚本串行逐例验收（`parallelism=1`），批量/长文本性能另见 T48 文本证据；本次不重复测量批量吞吐。

### 5.6 当前验收状态

- 已达成：按 9B 实际配置复用视觉/音频塔与 32 层 ANE 预算；离线配置/头部 probe/预处理/分词/回归全通过；真实引擎几何、懒加载、独立模态、拒绝、恢复、确定性、源只读、精确 PID 回收与 ioreg 归属均已实测通过。相邻的 9B NFC 纯文本 `--allow-truncate` 边界缺陷已按红→绿离线修复（§2.5），同一 `wemm_long_context_tests` 现 96 checks / 0 failures。
- 未达成/待定：官方 CPU FP32 全模型独立参考与最终 0.999 门禁复验待用户释放大内存后由 lead 批准执行；当前 BF16 诊断 14/24 行 ≥0.999、10/24 行 <0.999，**工单保持待最终 FP32 状态，不合入/不关闭**。本次运行结束后未再启动任何 ANE 任务（ANE 交 #87 B）。

## 6. 复现命令

```bash
# 1) 配置、构建与离线单测（无真实 ANE/权重解码）
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target ghost-ane-embed wemm_long_context_tests wemm_vision_tests wemm_audio_tests \
  wemm_multishard_config_tests wemm_interleave_tests wemm_video_tests wemm_video_audio_tests \
  wemm_media_tokenizer_tests wemm_omni9b_media_tests -j 4
export TMPDIR=/Volumes/外挂/cache/ghostane-t52c-omni-9b-media-cache/tmp
./build/wemm_long_context_tests
./build/wemm_omni9b_media_tests /Volumes/外挂/cache/wemm-embedding-omni-9B-official \
  /Volumes/外挂/cache/ghostane-t52c-omni-9b-media-cache/references-9b-processor/manifest.json \
  /Volumes/外挂/cache/ghostane-t52c-omni-9b-media-cache/fixtures/images-png tools/wemm_audio_reference/audio
./build/wemm_media_tokenizer_tests /Volumes/外挂/cache/wemm-embedding-omni-9B-official/tokenizer.json \
  /Volumes/外挂/cache/ghostane-t52c-omni-9b-media-cache/references-9b-processor/manifest.json

# 2) 夹具准备（隔离缓存内，不改源夹具）
PYTHONDONTWRITEBYTECODE=1 /Volumes/外挂/cache/wemm-ref-venv/bin/python -u tools/t52c_reference/prepare_fixtures.py \
  --out-images /Volumes/外挂/cache/ghostane-t52c-omni-9b-media-cache/fixtures/images-png \
  --manifest /Volumes/外挂/cache/ghostane-t52c-omni-9b-media-cache/fixtures/manifest.json

# 3) 官方 processor-only 对照 manifest（不加载权重）
HOME=/Volumes/外挂/cache/ghostane-t52c-omni-9b-media-cache/home \
CFFIXED_USER_HOME=/Volumes/外挂/cache/ghostane-t52c-omni-9b-media-cache/home \
TMPDIR=/Volumes/外挂/cache/ghostane-t52c-omni-9b-media-cache/tmp \
HF_HOME=/Volumes/外挂/cache/ghostane-t52c-omni-9b-media-cache/hf-home \
HF_MODULES_CACHE=/Volumes/外挂/cache/ghostane-t52c-omni-9b-media-cache/hf-modules PYTHONDONTWRITEBYTECODE=1 \
/Volumes/外挂/cache/wemm-ref-venv/bin/python -u tools/t52c_reference/collect_official.py \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-9B-official \
  --images-dir /Volumes/外挂/cache/ghostane-t52c-omni-9b-media-cache/fixtures/images-png \
  --out-dir /Volumes/外挂/cache/ghostane-t52c-omni-9b-media-cache/references-9b-processor \
  --processor-only --skip-weight-hashes

# 4) 官方 CPU BF16 诊断参考（约 15GB 峰值；FP32 需另获内存批准后以 --dtype float32 输出到独立目录）
HOME=... CFFIXED_USER_HOME=... TMPDIR=... HF_HOME=... HF_MODULES_CACHE=... PYTHONDONTWRITEBYTECODE=1 \
/Volumes/外挂/cache/wemm-ref-venv/bin/python -u tools/t52c_reference/collect_official.py \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-9B-official \
  --images-dir /Volumes/外挂/cache/ghostane-t52c-omni-9b-media-cache/fixtures/images-png \
  --original-images-dir tools/wemm_vision_reference/images --audio-dir tools/wemm_audio_reference/audio \
  --out-dir /Volumes/外挂/cache/ghostane-t52c-omni-9b-media-cache/references-9b-bf16 --dtype bfloat16

# 5) 独占 ANE 窗口内真实引擎 HTTP 验收（门限默认 0.999；BF16 结果标为诊断）
HOME=... CFFIXED_USER_HOME=... TMPDIR=... PYTHONDONTWRITEBYTECODE=1 \
/Volumes/外挂/cache/wemm-ref-venv/bin/python -u tools/t52c_reference/run_acceptance.py \
  --binary ./build/ghost-ane-embed \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-9B-official \
  --ref-dir /Volumes/外挂/cache/ghostane-t52c-omni-9b-media-cache/references-9b-bf16 \
  --images-dir /Volumes/外挂/cache/ghostane-t52c-omni-9b-media-cache/fixtures/images-png \
  --original-images-dir tools/wemm_vision_reference/images \
  --audio-dir tools/wemm_audio_reference/audio \
  --cache-dir /Volumes/外挂/cache/ghostane-t52c-omni-9b-media-cache/ane-cache \
  --home-dir /Volumes/外挂/cache/ghostane-t52c-omni-9b-media-cache/home \
  --tmp-dir /Volumes/外挂/cache/ghostane-t52c-omni-9b-media-cache/tmp \
  --out-dir docs/evidence
```

## 7. 证据与工具文件清单

- 实现：`src/wemm_long_context.cpp`（9B NFC 模板边界识别）、`tests/wemm_long_context_tests.cpp`（+14 项）、`tests/wemm_omni9b_media_tests.cpp`（新）、`CMakeLists.txt`（+目标）
- 工具：`tools/t52c_reference/{prepare_fixtures.py,collect_official.py,run_acceptance.py}`
- 离线记录：`t52c-omni-9b-media.offline-{omni9b-media-tests,media-tokenizer-tests,nfc-template-regression,regression}.txt`、`.input-hashes.json`
- 失败基线：`t52c-omni-9b-media.baseline-failure.{log,service.log,props-initial.json}`
- BF16 诊断参考：`t52c-omni-9b-media.reference-bf16.{manifest.json,log,sha256}`（NPZ 向量保留于外部隔离缓存）
- 真实服务验收：`t52c-omni-9b-media.json`、`.service.log`、`.acceptance.log`、`.props-{initial,after-image,after-audio}.json`、`.ane-ioreg-{during,during-audio,H11ANEIn}.txt`
- 纯文本截断补齐证据：`.offline-text-truncation-{red,green}.txt`（红 5 failures → 绿 0 failures）
- 外部隔离缓存：`/Volumes/外挂/cache/ghostane-t52c-omni-9b-media-cache/{fixtures,references-9b-processor,references-9b-bf16,ane-cache,home,tmp,hf-home,hf-modules,evidence}`；源模型目录全程只读，`source_readonly_unchanged=true`；未提交/未推送/未合并。
