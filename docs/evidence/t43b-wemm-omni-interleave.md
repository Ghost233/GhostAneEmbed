# T43b WeMM-Embedding-Omni-0.9B 图音文交错服务证据

- 工单：GhostAneEmbed #57 [T43b] Omni 图音文交错（父项 Home Repo #13；对应用户故事 5）；Timeline tree=tree-612fa460725aa93b, tasks=issue-57
- 分支：issue/57-t43b-wemm-omni-interleave（隔离 worktree；主 checkout 与源模型目录只读，未写入；未执行 git add/commit/push）
- 证据采集时间（UTC）：2026-12-19T04:24:27.791355+00:00；主机：macOS-27.2.1-arm64-arm-64bit / arm64（Apple M5 Pro Mac17,8，macOS 27.2.1 26B131）
- 证据采集所用原生二进制 SHA-256：`67827ace42fa78865cbaf7d71dd605647f7ae2e385d26fae8df4b1585873ca47`（`collect_evidence.py` 启动时对 `build/ghost-ane-embed` 实测）。采集后仅做离线收尾：清理新增测试的未使用变量、恢复 `src/embedding_http.h` 注释并重编，最终 `build/ghost-ane-embed` SHA-256 为 `a4377a1a070381113e490b1fce5e3d50e82e60a77fac9c38c5842d90c5c309f8`；`src/` 内容与采集时一致（仅注释/测试收尾），离线段在最终构建仍 39/0（exit 0），未再占用 ANE 复采。
- 原生 C++20 / Objective-C++ 引擎；运行时零 Python、零 ffmpeg 子进程依赖，不链接私有 AppleNeuralEngine.framework；Python 仅用于外部官方参考采集、证据采集与独立 numpy 复核。

## 输入版本、配置与实际档位

- 官方参考模型：tencent/WeMM-Embedding-Omni-0.9B（本地只读副本 `/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official`，全程未写入）
- 官方参考：checkpoint 自带 `WeMMEmbeddingOmniProcessor` + `WeMMEmbeddingOmniModel`（torch 2.14.1 / transformers 5.11.0 / Python 3.12.15），外部验收 venv CPU FP32 前向；manifest 记录 `reference_device=cpu`、`reference_dtype=float32`、模型参数纯 FP32 断言。参考目录 `tools/wemm_interleave_reference/references/WeMM-Embedding-Omni-0.9B-interleave/`，manifest SHA-256 `1cd59fd23744bd0cec0598a68a1e66f00cd594bdeee84c2916cfbf220efb8d00`，8 个用例。
- 官方源文件（只读，SHA-256 与字节数，完整 15 文件见参考 manifest `source_files`）：
  - `config.json`: 6280 bytes, sha256=10311c0ed6d37e1f48528f5b16bcf23166bd9b26bbb0c1797747948bdf696939
  - `model.safetensors`: 1921263018 bytes, sha256=31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34
  - `tokenizer.json`: 19990378 bytes, sha256=40e444c744512f423da4c8443c47c21e22ff76056ba4e9796a81c04c13a9daf0
  - `processing_wemm_embedding.py`: 137348 bytes, sha256=974566a2ea2857004062d5070d0d7f8be96d01e54dd9f9f9e343a61e49368591
  - `media_loader.py`: 35875 bytes, sha256=691b5d5d6f79960850589ec741597fe1a7b65dceacb17e1e9536c1550c95ec75
  - `modeling_qwen3_5.py`: 102901 bytes, sha256=16f68fbccbd5f81fdddf6a2f3f2d4ac5697d2a53fb3d734e1f0c999793ea8e4f
  - `embedding_output.py`: 7360 bytes, sha256=a5378a7385ac9229ed9253fd53a8a5d70ed21720c9ab5e7fcf212461842e4b5c
- 官方交错规则（checkpoint 处理器实测）：混合图像+音频样本走 `self.processor`（`enable_audio_timestamps=False`），音频块为 `<|audio_start|>` + N×`<|audio_pad|>` + `<|audio_end|>`，无时间戳 token；所有媒体均为音频时走 `audio_processor`（`enable_audio_timestamps=True`、`default_audio_sample_fps=0.2`），每个音频源独立从 0.0 起按 5 秒分组并插入 `<0.0 seconds>`/`<5.0 seconds>`…；文本片段在占位符两侧按官方 `_build_message_content` Python-strip。每张图一个 3-D MRoPE 网格（temporal=1，空间 H/W 为 `grid/2`），文本、标记和 1-D 音频占位符顺序递增位置。
- 夹具（复用既有基础格式）：图像 `square_gradient_96x96.png` (1955 B, sha256 4cfc5447…f85, 官方 grid [1,16,16] / 64 tokens) 与 `wide_landscape_640x240.jpg` (52954 B, sha256 94685a28…521, grid [1,16,40] / 160 tokens)；音频 `tone440_0.8s.wav` (25644 B, sha256 b52e238d…702b, 1 chunk / 150 tokens) 与 `chord_1.6s.wav` (51244 B, sha256 a63fd865…28fb, 1 chunk / 150 tokens)。
- 引擎实际档位：文本主干 24 层（18 层 GDN linear_attention + 6 层 full_attention）全部线性投影与 MLP 运行在真实私有 ANE（FP16 weight profile `ane-fp16`，64-token 固定空间桶，96 个常驻 kernel），交错输入按有状态 64-token 分块执行；GDN 递推、注意力 softmax/门控、RoPE、RMSNorm、残差、池化在 CPU FP32 辅助；`<|image_pad|>`(248056) 与 `<|audio_pad|>`(248076) 同时经掩码散射进入同一主干。
- 视觉塔/音频塔实际执行设备：**CPU FP32**（Accelerate `cblas_sgemm` + 标量 FP32）；视觉 153 个 BF16 张量 → 402,371,584 bytes FP32；音频 244 个 BF16 张量 → 431,389,696 bytes FP32；从不虚报为 ANE/GPU。
- 请求格式：`POST /v1/embeddings` 支持有序扁平对象数组（文本与 `image`/`audio` 任意顺序交错，可多图多音）、单对象 `image`+`audio`+`text`、`messages` 单组或嵌套批次（每组一个向量；`content` 支持 `text`、`image`、`image_url`、`audio`、OpenAI `input_audio` 的 `data`+`format`/`url`/`path`/字符串形式）；本地路径或 `data:image|audio/...;base64,...`；`/props` 与 `/v1/models` 声明 `modalities=[text,image,video,audio]`、`normalization=bf16_prefix`、`default_dimensions=1024`、`mrl_dimensions=[64,128,256,512,1024]`、`effective_profile=ane-fp16+cpu-fp32`、`requested_quant=original`、`source_dtype=bf16-safetensors`。

## 汇总

- 离线计算段（原生 C++，无 Python/ANE）：`wemm_interleave_tests` 28 checks / 0 failures；`interleaved_media_http_tests` 51 checks / 0 failures；`wemm_interleave_blackbox_tests` 离线段（`GHOSTANE_WEMM_INTERLEAVE_OFFLINE_ONLY=1`）39 checks / 0 failures。8 用例原生 `input_ids` 与 `position_ids[3,1,L]` 与官方逐 token 相等；原生拼接 Whisper `audio_features` 对官方 FP32 cosine=1.000000、max_abs ≤ 7e-6（单/双音频源共 240000–480000 元素）。
- 真实引擎服务（`ghost-ane-embed`）：`wemm_interleave_blackbox_tests` 90 checks / 0 failures（exit 0）；8 用例 × 本地路径/`data:audio|image/...;base64` = 16 条 HTTP 200；全部有限、1024 维、L2 范数误差 ≤ 0.000416、对官方 PyTorch FP32 余弦 **0.999584721–0.999879743**（最小 `interleave-two-audios-standalone` 0.999584721，最大绝对差 0.00390625），路径与 data URI 响应逐字节一致。真实服务最终嵌入经 ANE FP16 文本主干（`ane-fp16+cpu-fp32`），服务级门限 ≥0.999。
- 交换媒体位置分别对照各自官方参考：`interleave-multi-ab` vs `interleave-multi-swap-images`（仅交换两图位置）：0.999750140 / 0.999795422；vs `interleave-multi-swap-audios`（仅交换两段音频位置）：0.999725031；三者官方参考彼此不同（AB 与 swap-images 余弦 0.979672，AB 与 swap-audios 0.976801）。`interleave-image-text-audio`（图→音）0.999779938 与 `interleave-audio-text-image`（音→图）0.999744423 各自匹配对应参考。
- 嵌套批次每组一向量：`messages` 三组嵌套批次 `[interleaved, plain text, swapped]` HTTP 200、3 个向量 index 0/1/2、usage 461 = 226+9+226，各组对官方余弦 0.999780/0.999880/0.999744，与各自单发请求 max_abs=0；两组 `[two-audios-standalone, plain text]` HTTP 200、usage 333 = 324+9，余弦 0.999585/0.999880。
- 协议拒绝：collect 31 项全部 HTTP 400 且诊断命中预期；黑盒另含 28 项拒绝/边界；缺塔 CoW 探针两项 HTTP 501 且恢复 200；拒绝后有效首交错请求 HTTP 200 且响应与最初首请求逐字节一致；纯文本请求前后逐字节一致。
- 冷缓存启动到 /health 200：13413.5 ms；cache_hit=false/miss_prepared；权重哈希 1717.1 ms、cache_write 557.7 ms、ane_compile 6411.2 ms、ane_load 750.7 ms。热缓存启动：13648.6 ms；cache_hit=true/hit、weights_hash=0.0 ms、cache_read 335.6 ms、cache_write=0.0 ms；首交错响应与冷启动逐字节一致=True，首请求墙钟 3361.7 ms。
- 延迟样本（真实 HTTP 客户端墙钟；单流有效吞吐=1/客户端均值；音频块≥2 的长用例 2 样本，其余 5 样本）：见 §4.1；所有样本响应逐字节一致。
- 定向 CTest 回归：`wemm_interleave`、`interleaved_media_http`、`wemm_audio`、`wemm_video`、`wemm_vision`、`embedding_http`、`shared_media_http`、`gemma_vision`、`gemma_video`、`wemm_unit`、`wemm_task_prompt`、`wemm_tokenizer` 共 12/12 通过，总耗时 9.86 s（exit 0）。

## 1. 离线计算段逐项结果（原生 C++ 对官方 PyTorch FP32）

离线日志见 [t43b-wemm-omni-interleave.blackbox-tests.txt](t43b-wemm-omni-interleave.blackbox-tests.txt) 前 39 行；官方参考来自 [manifest.json](../../tools/wemm_interleave_reference/references/WeMM-Embedding-Omni-0.9B-interleave/manifest.json) 与各 `.npz`。

| 用例 | canonical 输入（`<|image|>`/`<|audio|>` 占位符） | tokens | image grid / tokens | audio lengths / tokens | block order | `input_ids`/`positions` | audio_features cos / max_abs | 参考 fwd s | 判定 |
| --- | --- | ---: | --- | --- | --- | --- | --- | ---: | --- |
| interleave-image-text-audio | `before <|image|> between <|audio|> after` | 226 | [[1, 16, 16]] / [64] | [150] / 150 | image → audio | 逐 token 相等 | 1.000000 / 7e-6 | 6.82 | PASS |
| interleave-audio-text-image | `before <|audio|> between <|image|> after` | 226 | [[1, 16, 16]] / [64] | [150] / 150 | audio → image | 逐 token 相等 | 1.000000 / 7e-6 | 7.43 | PASS |
| interleave-multi-ab | `start <|image|> middle one <|audio|> middle two <|image|> middle three <|audio|> finish` | 545 | [[1, 16, 16], [1, 16, 40]] / [64, 160] | [150, 150] / 300 | image → audio → image → audio | 逐 token 相等 | 1.000000 / 7e-6 | 8.78 | PASS |
| interleave-multi-swap-images | `start <|image|> middle one <|audio|> middle two <|image|> middle three <|audio|> finish` | 545 | [[1, 16, 40], [1, 16, 16]] / [160, 64] | [150, 150] / 300 | image → audio → image → audio | 逐 token 相等 | 1.000000 / 7e-6 | 12.18 | PASS |
| interleave-multi-swap-audios | `start <|image|> middle one <|audio|> middle two <|image|> middle three <|audio|> finish` | 545 | [[1, 16, 16], [1, 16, 40]] / [64, 160] | [150, 150] / 300 | image → audio → image → audio | 逐 token 相等 | 1.000000 / 7e-6 | 14.11 | PASS |
| interleave-two-images | `left <|image|> middle <|image|> right` | 236 | [[1, 16, 16], [1, 16, 40]] / [64, 160] | — / 0 | image → image | 逐 token 相等 | — | 7.11 | PASS |
| interleave-two-audios-standalone | `begin <|audio|> between <|audio|> end` | 324 | — / — | [150, 150] / 300 | audio → audio | 逐 token 相等 | 1.000000 / 7e-6 | 8.04 | PASS |
| text-plain-group | `between groups plain text` | 9 | — / — | — / 0 | — | 逐 token 相等 | — | 4.38 | PASS |

- 全部用例原生 `input_ids` 与官方处理器逐 token 完全相等（末尾 `<embedding>=248077`），原生 `position_ids[3,1,L]` 与官方逐项完全相等；`wemm_interleave_tests` 另以字面期望验证 2×2 + 音频 1-D + 3×3 网格的位置公式与错误边界。
- 官方参考 sanity：AB 与 swap-images/swap-audios 的最终向量余弦分别 0.979672 / 0.976801，证明交换媒体位置确实改变语义且各自有独立参考。

## 2. 真实服务逐项结果（输入、预期、实际）

官方参考由外部 PyTorch FP32 对官方处理器产出的 `input_ids/position_ids/audio_feature` 前向得到；引擎为真实 native 进程 `POST /v1/embeddings` 响应。余弦、范数与 max_abs 由 [compare_vectors.py](../../tools/wemm_interleave_reference/compare_vectors.py) 用 numpy 独立复核（[t43b-wemm-omni-interleave.compare.json](t43b-wemm-omni-interleave.compare.json)，ALL_PASSED=True）；原始请求/响应见 [t43b-wemm-omni-interleave.responses.json](t43b-wemm-omni-interleave.responses.json)。

| 用例 | 媒体顺序/模式（canonical 文本） | 预期 tokens | 实际 HTTP 200 | 官方余弦 / L2 范数 / max_abs | 路径=data URI | p50 ms | 判定 |
| --- | --- | ---: | --- | --- | --- | ---: | --- |
| interleave-image-text-audio | image-then-audio-ordered-flat-parts-mixed-processor；`before <|image|> between <|audio|> after` | 226 | prompt_tokens=226、dim=1024、finite=True | 0.999779938 / 0.99995491 / 0.002319 | True | 2989.7 | PASS |
| interleave-audio-text-image | audio-then-image-position-swapped-mixed-processor；`before <|audio|> between <|image|> after` | 226 | prompt_tokens=226、dim=1024、finite=True | 0.999744423 / 1.00020080 / 0.002106 | True | 3796.3 | PASS |
| interleave-multi-ab | two-images-two-audios-interleaved-starting-image；`start <|image|> middle one <|audio|> middle two <|image|> middle three <|audio|> finish` | 545 | prompt_tokens=545、dim=1024、finite=True | 0.999750140 / 0.99996845 / 0.002686 | True | 6791.4 | PASS |
| interleave-multi-swap-images | same-skeleton-swap-image-positions-only；`start <|image|> middle one <|audio|> middle two <|image|> middle three <|audio|> finish` | 545 | prompt_tokens=545、dim=1024、finite=True | 0.999795422 / 0.99987731 / 0.002197 | True | 8122.4 | PASS |
| interleave-multi-swap-audios | same-skeleton-swap-audio-positions-only；`start <|image|> middle one <|audio|> middle two <|image|> middle three <|audio|> finish` | 545 | prompt_tokens=545、dim=1024、finite=True | 0.999725031 / 0.99993547 / 0.002502 | True | 7439.7 | PASS |
| interleave-two-images | multi-image-only-ordered-parts；`left <|image|> middle <|image|> right` | 236 | prompt_tokens=236、dim=1024、finite=True | 0.999640199 / 1.00015612 / 0.002838 | True | 1176.7 | PASS |
| interleave-two-audios-standalone | multi-audio-only-standalone-timestamps-per-source；`begin <|audio|> between <|audio|> end` | 324 | prompt_tokens=324、dim=1024、finite=True | 0.999584721 / 1.00011353 / 0.003906 | True | 5069.9 | PASS |
| text-plain-group | plain-text-group-for-nested-messages-batch；`between groups plain text` | 9 | prompt_tokens=9、dim=1024、finite=True | 0.999879743 / 1.00004709 / 0.001953 | True | 44.7 | PASS |

- 每条响应的 `usage.prompt_tokens=usage.total_tokens` 与官方 `token_count` 完全一致（226/226/545/545/545/236/324/9）；`data[0].index=0`、`object=list`、无 NaN/Inf；服务日志逐条记录 `wemm interleave request ok:` 的 `tokens/images/audios/image_tokens/audio_tokens/standalone_audio/chunks` 与官方 manifest 逐项一致（如 `interleave-two-audios-standalone: standalone_audio=true, tokens=324, chunks=6, audios=2`；混合用例 `standalone_audio=false`）。
- 8 条本地路径与 8 条 data URI 请求全部 HTTP 200 且同例响应体逐字节一致；图像为 PNG/JPEG data URI，音频为 `data:audio/wav;base64`。

### 2.1 MRL 维度（首用例 `interleave-image-text-audio`，图+文+音）

| dimensions | HTTP | 响应宽度 | 对官方 1024 final 前 d 维重归一化方向余弦 | L2 范数 | usage prompt_tokens | 判定 |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 64 | 200 | 64 | 0.999916995 | 1.00023342 | 226 | PASS |
| 128 | 200 | 128 | 0.999875597 | 1.00001930 | 226 | PASS |
| 256 | 200 | 256 | 0.999835048 | 0.99958038 | 226 | PASS |
| 512 | 200 | 512 | 0.999806126 | 1.00002156 | 226 | PASS |
| 1024 | 200 | 1024 | 0.999779938 | 0.99995491 | 226 | PASS |

各维度 `dimensions=d` 与 `usage.prompt_tokens=226` 正确；`dimensions=1024` 响应体与默认请求逐字节一致；`/props` 报告 `normalization=bf16_prefix`、`mrl_dimensions=[64,128,256,512,1024]`。

### 2.2 messages 与嵌套批次（每组一向量）

| 用例 | 输入/预期 | 实际 | 判定 |
| --- | --- | --- | --- |
| messages native parts（text+image+text+audio+text） | 单组一向量，应与 flat 有序 parts 响应一致 | HTTP 200，与 `interleave-image-text-audio` 响应逐字节一致 | PASS |
| messages OpenAI 风格（`input_audio` data+format、`image_url` data URI、text） | 单组音→文→图，应与 swapped flat 响应一致 | HTTP 200，与 `interleave-audio-text-image` 响应逐字节一致 | PASS |
| nested batch 三组 `[interleaved, plain text, swapped]` | 3 个独立样本向量，index 0/1/2，usage=461 | HTTP 200，3 向量；各组官方余弦 0.999780/0.999880/0.999744，对单发 max_abs=0，usage=461 | PASS |
| nested batch 两组 `[two-audios-standalone, plain text]` | 2 个独立样本向量，index 0/1，usage=333 | HTTP 200，2 向量；余弦 0.999585/0.999880，usage=333 | PASS |

完整请求/响应与 `expected/actual/passed` 见 [t43b-wemm-omni-interleave.json](t43b-wemm-omni-interleave.json) 的 `messages_single_groups`、`nested_batches` 与 [responses.json](t43b-wemm-omni-interleave.responses.json)。

## 3. 拒绝行为与恢复

### 3.1 混合模态非法/超长请求（全部 HTTP 400，进入后端前或解码入口显式拒绝）

| 用例 | 预期 | 实际 HTTP 与错误体（截断） | 判定 |
| --- | --- | --- | --- |
| remote-image-http | 400 含 `remote, never downloads`，无 data | 400，`{"error":"remote image URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local image file path or data:image/...;…` | PASS |
| remote-image-https | 400 含 `remote, never downloads`，无 data | 400，`{"error":"remote image URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local image file path or data:image/...;…` | PASS |
| remote-audio-https | 400 含 `remote, never downloads`，无 data | 400，`{"error":"remote audio URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local audio file path or data:audio/...;…` | PASS |
| missing-image | 400 含 `image input rejected, not found`，无 data | 400，`{"error":"image input rejected (image at index 0 of 1): image file not found or is not a regular file: '/definitely/missing/t43b.png'"}` | PASS |
| missing-audio | 400 含 `audio input rejected, not found`，无 data | 400，`{"error":"audio input rejected (audio at index 0 of 1): audio file not found or is not a regular file: '/definitely/missing/t43b.wav'"}` | PASS |
| corrupt-image-file | 400 含 `image input rejected`，无 data | 400，`{"error":"image input rejected (image at index 0 of 1): image file '/Volumes/外挂/cache/ghostane-t43b-evidence-work/corrupt_image.png': ImageIO could no…` | PASS |
| corrupt-audio-file | 400 含 `audio input rejected`，无 data | 400，`{"error":"audio input rejected (audio at index 0 of 1): audio decode rejected: cannot open media (ExtAudioFileOpen failed (AudioToolbox OSStatus 19541…` | PASS |
| corrupt-image-data-uri | 400 含 `image input rejected`，无 data | 400，`{"error":"image input rejected (image at index 0 of 1): image data URI: ImageIO could not decode the image (unsupported or corrupt media)"}` | PASS |
| corrupt-audio-data-uri | 400 含 `audio input rejected`，无 data | 400，`{"error":"audio input rejected (audio at index 0 of 1): cannot open audio data URI: AudioFileOpenWithCallbacks failed (AudioToolbox OSStatus 195411564…` | PASS |
| unsupported-audio-scheme | 400 含 `scheme`，无 data | 400，`{"error":"unsupported audio URI scheme: only local file paths and data:audio/...;base64,... data URIs are supported (HTTP 400)"}` | PASS |
| unsupported-image-scheme | 400 含 `scheme`，无 data | 400，`{"error":"unsupported image URI scheme: only local file paths and data:image/...;base64,... data URIs are supported (HTTP 400)"}` | PASS |
| empty-audio-source | 400 含 `empty`，无 data | 400，`{"error":"audio source is empty"}` | PASS |
| empty-image-source | 400 含 `empty`，无 data | 400，`{"error":"image reference is empty: provide a local file path or data:image/...;base64,... URI"}` | PASS |
| explicit-image-placeholder-mismatch | 400 含 `placeholder, 1, 2`，无 data | 400，`{"error":"explicit <\|image\|> placeholder count (1) must match the number of images (2) so every image keeps its position in order"}` | PASS |
| explicit-audio-placeholder-mismatch | 400 含 `placeholder, 1, 2`，无 data | 400，`{"error":"explicit <\|audio\|> placeholder count (1) must match the number of audio sources (2) so every audio keeps its position in order"}` | PASS |
| placeholder-without-audio-source | 400 含 `placeholder, audio`，无 data | 400，`{"error":"explicit <\|audio\|> placeholder count (1) must match the number of audio sources (0) so every audio keeps its position in order"}` | PASS |
| placeholder-without-image-source | 400 含 `placeholder, image`，无 data | 400，`{"error":"explicit <\|image\|> placeholder count (1) must match the number of images (0) so every image keeps its position in order"}` | PASS |
| array-valued-single-image-field | 400 含 `multiple images`，无 data | 400，`{"error":"multiple images in one flat 'image' field are not supported; send each image as an ordered input part or a messages image content part ('ima…` | PASS |
| array-valued-single-audio-field | 400 含 `multiple audio`，无 data | 400，`{"error":"multiple audio inputs are not supported in this build; 'audio' must be a single local path or data:audio/...;base64,... URI string"}` | PASS |
| non-raw-input-type-interleaved | 400 含 `text-only`，无 data | 400，`{"error":"'input_type' task prefixes are only supported for text-only inputs in this build; image inputs must be sent with raw/omitted 'input_type'"}` | PASS |
| prompt-name-interleaved | 400 含 `text-only`，无 data | 400，`{"error":"'prompt_name' task prefixes are only supported for text-only inputs in this build; image inputs must be sent without a task prefix"}` | PASS |
| messages-remote-audio | 400 含 `remote, never downloads`，无 data | 400，`{"error":"remote audio URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local audio file path or data:audio/...;…` | PASS |
| messages-missing-audio | 400 含 `audio input rejected, not found`，无 data | 400，`{"error":"audio input rejected: audio file not found or is not a regular file: '/definitely/missing/t43b.wav'"}` | PASS |
| messages-missing-image | 400 含 `image input rejected, not found`，无 data | 400，`{"error":"image input rejected: image file not found or is not a regular file: '/definitely/missing/t43b.png'"}` | PASS |
| messages-audio-missing-source | 400 含 `audio, requires`，无 data | 400，`{"error":"'messages' message 0 content part 0 of type 'audio' requires a string 'audio' field"}` | PASS |
| messages-input-audio-missing-format | 400 含 `format`，无 data | 400，`{"error":"'input_audio' in 'messages' message 0 content part 0 with 'data' requires a non-empty 'format'"}` | PASS |
| messages-input-audio-unsafe-format | 400 含 `unsupported characters`，无 data | 400，`{"error":"'input_audio.format' in 'messages' message 0 content part 0 contains unsupported characters"}` | PASS |
| messages-placeholder-mismatch | 400 含 `placeholder, 1, 2`，无 data | 400，`{"error":"'messages': explicit <\|image\|> placeholder count (1) must match the number of images (2) so every image keeps its position in order"}` | PASS |
| messages-video-part | 400 含 `unsupported content part type 'video'`，无 data | 400，`{"error":"unsupported content part type 'video' in 'messages' message 0: ordered messages support text, image and audio parts in this build; video and…` | PASS |
| messages-file-part | 400 含 `unsupported content part type 'file'`，无 data | 400，`{"error":"unsupported content part type 'file' in 'messages' message 0: ordered messages support text, image and audio parts in this build; video and …` | PASS |
| overlong-interleaved-input | 400 含 `too long, 32768`，无 data | 400，`{"error":"interleaved multimodal input is too long: 40136 tokens (native WeMM image/audio interleaved template plus trailing <embedding>) exceeds mode…` | PASS |

- 完整 31 项请求体/期望/实际见 [t43b-wemm-omni-interleave.json](t43b-wemm-omni-interleave.json) 的 `rejections`；超长交错请求（2 图 + 40000 词文本）在交错路径显式返回 400 `interleaved multimodal input is too long: 40136 tokens ... exceeds model max_tokens 32768 (no silent truncation)`。
- 拒绝后恢复：有效首交错请求再次 HTTP 200 且响应与冷启动首响应逐字节一致=True；纯文本请求前后响应逐字节一致=True；未下载任何远程媒体（http/https 在 HTTP 层 400 `never downloads`）。

### 3.2 缺失模态 501（外部 CoW 只读源克隆等长改名可选塔头前缀，不改官方目录）

| 探针 | 模型目录（外部 /Volumes/外挂/cache/ghostane-t43b-models） | `/props` modalities | 混合图+音请求预期/实际 | 恢复请求预期/实际 | 服务退出 | 判定 |
| --- | --- | --- | --- | --- | ---: | --- |
| without-audio | `/Volumes/外挂/cache/ghostane-t43b-models/without-audio`（`model.audio.`/`model.visual.` 头前缀改名为 `modelxaudio.`/`modelxvisual.`，字节长度不变） | ['text', 'image', 'video'] | 501 含 `audio input is not available`；实际 501，`{"error":"audio input is not available: this WeMM model directory has no audio tower weights (model.audio.* tensors); other modali…` | 200；实际 200（image-only ordered part） | 0 | PASS |
| without-vision | `/Volumes/外挂/cache/ghostane-t43b-models/without-vision`（`model.audio.`/`model.visual.` 头前缀改名为 `modelxaudio.`/`modelxvisual.`，字节长度不变） | ['text', 'audio'] | 501 含 `image input is not available`；实际 501，`{"error":"image input is not available: this WeMM model directory has no vision weights (model.visual.* tensors); text-only servin…` | 200；实际 200（audio+text） | 0 | PASS |

- 缺塔检查在交错后端入口先于任何解码/塔投影覆盖全部请求模态：without-audio 只隐藏音频塔、视觉仍可用，故混合请求 501 audio input is not available，而 image-only 恢复 200；without-vision 只隐藏视觉塔、音频仍可用，故混合请求 501 image input is not available，而 audio+text 恢复 200。原始响应见 [responses.json](t43b-wemm-omni-interleave.responses.json) `missing_tower`；启动日志见 `.service-without-audio.log` / `.service-without-vision.log`。

## 4. 启动、准备、缓存、内存、延迟与执行分布

| 指标 | 冷启动（新缓存目录 `cache-20261219T042427Z`，`miss_prepared`） | 热启动（同缓存目录，`hit`） |
| --- | --- | --- |
| 进程启动→/health 200 | 13413.5 ms | 13648.6 ms |
| 加载期 503 loading 采样次数 | 463 | 464 |
| 加载期嵌入请求 | HTTP 503 model is loading | 同左（两轮均采样到 503） |
| tokenizer_load_ms | 245.8 | 276.3 |
| weight_prepare_ms | 2667.0 | 2132.8 |
| weights_hash_ms | 1717.1 | 0.0 |
| cache_read_ms / cache_write_ms | 0.0 / 557.7 | 335.6 / 0.0 |
| cache_hit / cache_status | false / miss_prepared | true / hit |
| cache_key | b7aacfe4beafa0d0…a576 | 同左 |
| ane_compile_ms（96 kernel 累计） | 6411.2 | 9411.2 |
| ane_load_ms（96 kernel 累计） | 750.7 | 788.5 |
| total_prepare_ms（含分词器） | 13378.8 | 13620.3 |
| 文本主干准备完成峰值 RSS | 2000.9 MB | 1078.9 MB |
| 首交错请求墙钟 / 字节一致性 | 3881.0 ms / baseline | 3361.7 ms / 与冷启动逐字节一致=True |

- 精确准备缓存键：`b7aacfe4beafa0d0cffc198849a862cc81ef73f1d18dba54c209693303a8a576`（源模型 SHA-256 `31da1f39…93e34`）；冷启动 96 个 FP16 prepared blob 写入外部证据工作目录缓存；热启动 `weights_hash_ms=0.0`、`cache_read_ms=335.6` 且 `cache_hit=true`，证明复用 prepared 权重；私有 ANE in-memory model 编译/加载仍每个进程内执行，不持久化。
- 视觉塔/音频塔在启动期加载：视觉 153 tensor / 402,371,584 bytes FP32、load_ms≈150–308；音频 244 tensor / 431,389,696 bytes FP32、load_ms≈175–571（共享主机冷/热取样）；从不虚报为 ANE。

### 4.1 逐用例延迟与单流有效吞吐（真实 HTTP 客户端墙钟）

| 用例 | tokens | chunks / ANE kernel 评估 | 样本数 | p50 ms | p95 ms | p99 ms | 均值 ms | 最小/最大 ms | 单流有效吞吐 req/s |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| interleave-image-text-audio | 226 | 4 / 384 | 5 | 2989.73 | 3473.94 | 3560.45 | 3086.57 | 2896.22 / 3582.08 | 0.324 |
| interleave-audio-text-image | 226 | 4 / 384 | 5 | 3796.29 | 4759.09 | 4919.79 | 3800.06 | 3081.96 / 4959.97 | 0.263 |
| interleave-multi-ab | 545 | 9 / 864 | 2 | 6791.41 | 6976.82 | 6993.30 | 6791.41 | 6585.40 / 6997.42 | 0.147 |
| interleave-multi-swap-images | 545 | 9 / 864 | 2 | 8122.40 | 8902.74 | 8972.11 | 8122.40 | 7255.35 / 8989.45 | 0.123 |
| interleave-multi-swap-audios | 545 | 9 / 864 | 2 | 7439.75 | 8355.29 | 8436.68 | 7439.75 | 6422.48 / 8457.02 | 0.134 |
| interleave-two-images | 236 | 4 / 384 | 5 | 1176.72 | 1243.66 | 1255.58 | 1186.61 | 1148.80 / 1258.56 | 0.843 |
| interleave-two-audios-standalone | 324 | 6 / 576 | 2 | 5069.86 | 5170.10 | 5179.01 | 5069.86 | 4958.49 / 5181.24 | 0.197 |
| text-plain-group | 9 | 96 (text-only) | 5 | 44.67 | 46.39 | 46.70 | 44.97 | 44.22 / 46.78 | 22.238 |

- 延迟测量：真实 HTTP 客户端墙钟（含 loopback HTTP/JSON、本地解码、特征、CPU 塔、ANE 文本主干）；每例在就绪并完成首次主请求 + data URI 请求后，再发送 N 次相同本地路径请求并校验响应逐字节一致（音频 tokens≥300 的多块用例 `--long-samples 2`，其余 `--samples 5`）。构建无批量多请求入口，此处报告单流有效吞吐=1/客户端均值，不虚构批处理吞吐。

### 4.2 执行设备与耗时分解（每例最后一次本地请求的服务日志；完整字段在 JSON）

| 用例 | image decode ms | image preprocess ms | vision CPU ms | audio features ms | audio CPU forward ms | ANE forward ms | ANE eval / pack / unpack ms | CPU aux ms | 服务 total_ms | 峰值 RSS MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| interleave-image-text-audio | 11.652 | 0.580 | 218.676 | 1147.811 | 1528.894 | 950.317 | 141.114 / 105.998 / 180.621 | 518.065 | 3879.657 | 2138.9 |
| interleave-audio-text-image | 0.601 | 0.916 | 136.516 | 1002.824 | 1087.998 | 763.753 | 112.735 / 88.596 / 148.697 | 411.567 | 2993.288 | 2211.2 |
| interleave-multi-ab | 5.705 | 2.202 | 588.217 | 2268.913 | 2318.686 | 1914.900 | 269.942 / 208.095 / 350.348 | 1076.122 | 7101.671 | 2211.2 |
| interleave-multi-swap-images | 2.579 | 1.936 | 615.259 | 2450.577 | 2355.287 | 1949.957 | 281.502 / 218.648 / 346.559 | 1089.990 | 7377.752 | 2211.2 |
| interleave-multi-swap-audios | 3.351 | 3.077 | 1527.512 | 3203.892 | 4206.174 | 3517.098 | 599.982 / 318.636 / 646.866 | 1918.342 | 12482.949 | 2211.2 |
| interleave-two-images | 1.824 | 1.642 | 499.475 | 0.000 | 0.000 | 823.346 | 106.800 / 77.534 / 130.365 | 490.300 | 1326.676 | 2211.2 |
| interleave-two-audios-standalone | 0.000 | 0.000 | 0.000 | 1924.895 | 2013.424 | 985.494 | 139.266 / 114.948 / 180.302 | 546.264 | 4926.236 | 2211.2 |
| text-plain-group (text-only) | 0 | 0 | 0 | 0 | 0 | 45.999 | 18.726 / 4.479 / 7.647 | 14.034 | 46.222 | 2211.2 |

- 日志明确区分设备：逐媒体 `wemm interleave image ok: device=cpu profile=cpu-fp32` / `wemm interleave audio ok: device=cpu profile=cpu-fp32 ... standalone_grouping=false|true groups=...` 与 `wemm interleave request ok: ... text_trunk_device=privateANE+CPU text_profile=ane-fp16+cpu-fp32 vision_device=cpu vision_profile=cpu-fp32 audio_device=cpu audio_profile=cpu-fp32 ... ane_layers=24 ane_kernels=...`。文本主干每请求实际经 96 kernel/层组合（226 tokens→4 chunks/384 次、545→9/864、324→6/576、236→4/384）；没有纯 CPU 冒充 ANE 的回退。
- 媒体耗时如实归因 CPU：单块音频 features ~1.0–1.3 s + Whisper/Q-Former/proj ~1.1–1.7 s；双音频源合计 ~2.3–4.2 s；短图视觉塔 ~137–255 ms（双图合计 ~499–615 ms 或共享主机下更高）；文本主干 ANE 950–1949 ms（226/545 tokens 正常样本），CPU aux 在 412–1090 ms。

## 5. 外部硬件跟踪与运行期设备交叉证据

- IOReport 独立采样（`build/ane_trace` dlopen `/usr/lib/libIOReport.dylib`，无需 root/Python 运行时）：调用参数 `--interval 50 --idle-ms 300`；真实服务以预热缓存 `/Volumes/外挂/cache/ghostane-t43b-cache` 启动（`cache_hit=true`，ready_ms=8024.1），就绪空闲 1000 ms 后发送 8 次真实交错请求（交替 `interleave-image-text-audio` 正序与 `interleave-audio-text-image` 反序），最后 1 次纯文本请求并 SIGTERM。workload 子进程退出码 0，8/8 交错 HTTP 200 + 文本 200，交错请求墙钟 [3695.6, 3885.2, 3298.8, 3533.9, 3738.8, 4255.7, 3526.9, 3457.5] ms，驱动总墙钟 38463.6 ms（[trace-workload.log](t43b-wemm-omni-interleave.trace-workload.log)）。
- trace 文件 [t43b-wemm-omni-interleave.trace-workload.json](t43b-wemm-omni-interleave.trace-workload.json)（host Apple M5 Pro Mac17,8 macOS 27.2.1 26B131）；`child_exit_code=0`；idle 窗口 338.093 ms / 1 sample，workload 窗口 38976 ms / 387 samples。workload 窗口 PMP0 计数（events）：
  - PMP0 / AF BW / ANE L0 RD: delta=169380；ANE L1 RD: delta=169381
  - PMP0 / DCS BW / ANE L0 RD: delta=169380；ANE L1 RD: delta=169381
  - PMP0 / DCS Floor / ANE-DCS-BW: delta=934384586
  - PMP0 / SOC Floor / ANE-LNK0-AF-BW: delta=934380735；ANE-LNK1-AF-BW: delta=934380734
  - PMP0 / SOC-NI Util BW / SOC-NI8 ANE UP: delta=4498；SOC-NI9 ANEXL U: delta=4362
- 追踪日志启动准备行：`cache_hit=true ... ane_compile_ms=4694.5 ane_load_ms=638.6 total_prepare_ms=7974.1`；8 条 `wemm interleave request ok:` 均记录 `text_trunk_device=privateANE+CPU ... ane_layers=24 ane_kernels=384`（226 tokens→4 chunks），与 IOReport ANE 通道计数、下述 IORegistry 本进程客户端交叉，证实真实交错请求期间文本主干确实经过 ANE 硬件；视觉/音频塔日志明确 CPU FP32，不归入 ANE。
- 运行期 IORegistry：独立 warm 进程 PID 34764（`cache_hit=true`，ready_ms=8744.7）接收 3 条真实交错请求（图→文→音、音→文→图、双图），全部 HTTP 200；请求后采集 `ioreg -l -w0 -r -c H1xANELoadBalancer`（完整快照 [t43b-wemm-omni-interleave.ane-ioreg-during.txt](t43b-wemm-omni-interleave.ane-ioreg-during.txt)，44 KB），命中 `IOUserClientCreator = pid 34764, ghost-ane-embed` 共 **96 条**（24 层主干每层 4 个常驻 WeMM kernel 的整组客户端）；服务日志 [t43b-wemm-omni-interleave.service-ioreg-during.log](t43b-wemm-omni-interleave.service-ioreg-during.log) 记录同进程 3 条 `wemm interleave request ok:`（tokens 226/226/236，4/4/4 chunks，384/384/384 kernel 评估，text_trunk_device=privateANE+CPU）；按精确 PID SIGTERM 后服务退出码 0。
- 硬件节点快照 [t43b-wemm-omni-interleave.ane-ioreg-H11ANEIn.txt](t43b-wemm-omni-interleave.ane-ioreg-H11ANEIn.txt)（23 行）：`H11ANEIn` / `com.apple.driver.AppleH16ANEInterface`，`FirmwareLoaded = Yes`、`IOExclaveProxy = Yes`、`IONameMatch = ane,t8132exclave`、`ANEDevicePropertyANEVersion = 256`、`ANEDevicePropertyANEMinorVersion = 17`、16 核 `h17`。

## 6. 验收命令与实际退出码

以下均为本次真实执行（外部 venv 仅用于参考/采集/复核；引擎运行时零 Python/ffmpeg/外部下载）。所有真实 ANE 步骤均在 lead 发放的零争用独占窗口内运行，结束后按精确 PID 清理并确认 `pgrep ghost-ane-embed` 为空：

```bash
# 1) 官方 PyTorch CPU FP32 交错参考（外部 venv，无 ANE）
HF_HOME=/Volumes/外挂/cache/hf-home /Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/wemm_interleave_reference/generate_reference.py \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --out-dir tools/wemm_interleave_reference/references/WeMM-Embedding-Omni-0.9B-interleave   # exit 0, 8 cases, 75.3 s
# 2) 原生纯 C++ 单测 / HTTP 解析单测 / 离线官方对照（无 ANE）
./build/wemm_interleave_tests                                  # exit 0, 28 checks 0 failures
./build/interleaved_media_http_tests                         # exit 0, 51 checks 0 failures
HOME=/tmp/ghostane-t43b-home CFFIXED_USER_HOME=/tmp/ghostane-t43b-home TMPDIR=/tmp/ghostane-t43b-tmp \
GHOSTANE_WEMM_INTERLEAVE_OFFLINE_ONLY=1 ./build/wemm_interleave_blackbox_tests ./build/ghost-ane-embed \
  /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official tools/wemm_interleave_reference/references/WeMM-Embedding-Omni-0.9B-interleave \
  tools/wemm_vision_reference/images tools/wemm_audio_reference/audio /Volumes/外挂/cache/ghostane-t43b-cache   # exit 0, 39 checks 0 failures
# 3) 真实 WeMM 交错黑盒（独占 ANE 窗口；预热 prepared 缓存）
HOME=/tmp/ghostane-t43b-home CFFIXED_USER_HOME=/tmp/ghostane-t43b-home TMPDIR=/tmp/ghostane-t43b-tmp \
./build/wemm_interleave_blackbox_tests ./build/ghost-ane-embed \
  /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official tools/wemm_interleave_reference/references/WeMM-Embedding-Omni-0.9B-interleave \
  tools/wemm_vision_reference/images tools/wemm_audio_reference/audio /Volumes/外挂/cache/ghostane-t43b-cache   # exit 0, 90 checks 0 failures
# 4) 冷/热真实服务证据采集（含 messages/nested/MRL/31 拒绝 + CoW 缺塔 501 恢复）+ 独立 numpy 复核
HOME=/tmp/ghostane-t43b-home CFFIXED_USER_HOME=/tmp/ghostane-t43b-home TMPDIR=/tmp/ghostane-t43b-tmp \
  /Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/wemm_interleave_reference/collect_evidence.py \
  --binary ./build/ghost-ane-embed --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --reference-dir tools/wemm_interleave_reference/references/WeMM-Embedding-Omni-0.9B-interleave \
  --images-dir tools/wemm_vision_reference/images --audio-dir tools/wemm_audio_reference/audio \
  --work-dir /Volumes/外挂/cache/ghostane-t43b-evidence-work --out-dir docs/evidence \
  --prefix t43b-wemm-omni-interleave --samples 5 --long-samples 2 --max-ready-seconds 600 \
  --without-audio-model-dir /Volumes/外挂/cache/ghostane-t43b-models/without-audio \
  --without-vision-model-dir /Volumes/外挂/cache/ghostane-t43b-models/without-vision   # exit 0
  /Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/wemm_interleave_reference/compare_vectors.py \
  --responses docs/evidence/t43b-wemm-omni-interleave.responses.json \
  --reference-dir tools/wemm_interleave_reference/references/WeMM-Embedding-Omni-0.9B-interleave \
  --report docs/evidence/t43b-wemm-omni-interleave.compare.json  # exit 0, ALL_PASSED=True
# 5) IOReport 硬件跟踪（真实交错 8 连发 + 1 文本；独占空窗）
./build/ane_trace --interval 50 --idle-ms 300 --output docs/evidence/t43b-wemm-omni-interleave.trace-workload.json -- \
  /Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/wemm_interleave_reference/service_trace_workload.py \
  --exe ./build/ghost-ane-embed --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --cache-dir /Volumes/外挂/cache/ghostane-t43b-cache \
  --reference-dir tools/wemm_interleave_reference/references/WeMM-Embedding-Omni-0.9B-interleave \
  --images-dir tools/wemm_vision_reference/images --audio-dir tools/wemm_audio_reference/audio \
  --log docs/evidence/t43b-wemm-omni-interleave.trace-workload.log --requests 8 --ready-idle-ms 1000  # exit 0
# 6) 运行期 IORegistry：独立 warm 进程 PID 34764 服务 3 条真实交错请求后采集，精确 PID SIGTERM exit 0
/Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/wemm_interleave_reference/ioreg_probe.py \
  --binary ./build/ghost-ane-embed --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --cache-dir /Volumes/外挂/cache/ghostane-t43b-cache \
  --reference-dir tools/wemm_interleave_reference/references/WeMM-Embedding-Omni-0.9B-interleave \
  --images-dir tools/wemm_vision_reference/images --audio-dir tools/wemm_audio_reference/audio \
  --out-dir docs/evidence --prefix t43b-wemm-omni-interleave      # exit 0, pid=34764 creator_hits=96 h11_lines=23 service_exit=0
# 7) 定向纯 CTest 回归（无 ANE）
ctest --test-dir build -R '^(wemm_interleave|interleaved_media_http|wemm_audio|wemm_video|wemm_vision|embedding_http|shared_media_http|gemma_vision|gemma_video|wemm_unit|wemm_task_prompt|wemm_tokenizer)$' --output-on-failure  # exit 0, 12/12 passed, 9.86 s
```

- 调试记录（如实保留）：首次真实黑盒测试在新增的 nested two-audio+text 组构造中误用文本模板导致测试进程 `JsonError` abort（离线段 39/0 与前面 8 例/消息/三组嵌套均通过）；已按精确 PID `kill -TERM 21448` 清理遗留服务、修复后完整重跑 90/0 exit 0。首次 collect 因报告归因把纯文本组误按交错日志断言、且缺塔探针未把 CoW 模型目录传入启动参数导致 exit 1；修复后在独占窗口重新完整采集 exit 0，证据文件均为最终成功运行覆盖；失败尝试未写入正式证据。

## 7. 范围边界与已知限制

- 本工单聚焦 WeMM-Embedding-Omni-0.9B 图像/音频/文本任意交错；视频字段与 `use_audio_in_video=true` 联合音轨仍由 T43a 范围负责（本构建 Wemm 视频+音频混合保持显式 400）；不实现视频与图音文混合。
- HTTP 层通过 `EmbeddingBackend::supports_interleaved_media()` 启用新交错解析/多图多音/消息音频；WeMM 返回 true，EmbeddingGemma 2 等旧后端保持原有单图/单音及 messages text+image 边界（旧纯测全部回归通过）。
- 缺失模态 501 由外部 CoW 只读源克隆验证（仅在外部缓存目录改等长头前缀，不改官方模型目录）；官方目录在采集前后未被写入。
- MRL 仅覆盖模型声明的 64/128/256/512/1024；长序列/8192/32768 桶专项与跨型号清单汇总归 T24/T55。本单超长边界仅验证 2 图 + 长文本 >32768 的显式 400 不静默截断；未宣称 32768 满载交错延迟或内存。
- 视觉/音频塔与解码为诚实的 CPU/AudioToolbox/ImageIO 实现；未做媒体塔 ANE 优化或批处理吞吐宣称；延迟/内存为共享主机零争用独占窗口实测原始值。
- 证据采集所用二进制 SHA 与重编后的最终二进制 SHA 说明见文首；重编仅发生在离线测试/注释收尾，未再次占用 ANE 复采。

产物清单（docs/evidence/）：
- 说明与逐项证据：t43b-wemm-omni-interleave.md（本文件）
- 机器可读报告：t43b-wemm-omni-interleave.json（逐项输入/预期/实际、日志分解、拒绝/恢复、MRL、messages/nested、缺塔探针、冷热启动）
- 原始 HTTP 请求与完整响应：t43b-wemm-omni-interleave.responses.json
- 独立向量复核：t43b-wemm-omni-interleave.compare.json
- 服务日志：.service-cold.log / .service-warm.log / .service-without-audio.log / .service-without-vision.log / .service-ioreg-during.log
- 测试日志：.blackbox-tests.txt / .unit-tests.txt / .http-tests.txt / .ctest.txt
- IOReport 与 IORegistry：.trace-workload.json / .trace-workload.log / .ane-ioreg-during.txt / .ane-ioreg-H11ANEIn.txt
