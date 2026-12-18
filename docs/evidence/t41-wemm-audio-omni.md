# T41 WeMM-Embedding-Omni-0.9B 音频与音文联合服务证据

- 工单：GhostAneEmbed #54 [T41] Omni 0.9B 音频（父项 Home Repo #13；对应用户故事 8、9）；Timeline tree=tree-612fa460725aa93b, tasks=issue-54
- 分支：issue/54-t41-wemm-omni-audio（隔离 worktree；主 checkout 与源模型目录只读，未写入）
- 采集时间（UTC）：2026-12-18T22:18:52.846755+00:00；主机：macOS-27.2.1-arm64-arm-64bit / arm64（Apple Silicon）
- 最终原生二进制 SHA-256：e84b86e2a172f008a0cc0b705b76f1eb1b95a14d8222a151ce5230629a3f1750（与证据采集所用 `build/ghost-ane-embed` 一致）
- 原生 C++20 / Objective-C++ 引擎；运行时零 Python 依赖、不链接私有 AppleNeuralEngine.framework；Python 仅用于外部官方参考采集、证据采集与独立 numpy 复核。

## 输入版本、配置与实际档位

- 官方参考模型：tencent/WeMM-Embedding-Omni-0.9B（本地只读副本 `/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official`，全程未写入）
- 官方参考实现：官方 checkpoint 自带 `WeMMEmbeddingOmniProcessor` + `WeMMEmbeddingOmniModel`（transformers 5.11.0，torch 2.14.1），外部验收 venv 以 CPU FP32 前向；参考采集记录 `audio_tower_param_dtypes=["torch.float32"]`、`reference_device=cpu`、`reference_dtype=float32`。
- 参考采集器：`tools/wemm_audio_reference/generate_reference.py`；夹具：`tools/wemm_audio_reference/make_audio.py` 与静态 `audio/speech.wav`（由仓库既有 T36 真实语音夹具复制）；参考目录 `tools/wemm_audio_reference/references/WeMM-Embedding-Omni-0.9B-audio/`，参考 manifest SHA-256 `994ba7997d748200f1d003b8a7bbb716adc765d3d37e05763ae36ad2c8523abf`，9 个用例。
- 官方源文件（只读，SHA-256 与字节数，完整列表见参考 manifest 的 `source_files`）：
  - `config.json`: 6280 bytes, sha256=10311c0ed6d37e1f48528f5b16bcf23166bd9b26bbb0c1797747948bdf696939
  - `model.safetensors`: 1921263018 bytes, sha256=31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34
  - `tokenizer.json`: 19990378 bytes, sha256=40e444c744512f423da4c8443c47c21e22ff76056ba4e9796a81c04c13a9daf0
  - `processing_wemm_embedding.py`: 137348 bytes, sha256=974566a2ea2857004062d5070d0d7f8be96d01e54dd9f9f9e343a61e49368591
  - `modeling_qwen3_5.py`: 102901 bytes, sha256=16f68fbccbd5f81fdddf6a2f3f2d4ac5697d2a53fb3d734e1f0c999793ea8e4f
  - `embedding_output.py`: 7360 bytes, sha256=a5378a7385ac9229ed9253fd53a8a5d70ed21720c9ab5e7fcf212461842e4b5c
  - `h5_modeling_whisper.py`: 69750 bytes, sha256=30fb87637df9d2080af1843a2ee28c5403e08c85d931949610b6cbc093c0f3f8
  - `h5_modeling_bert.py`: 50135 bytes, sha256=3f62ed4924fab1acb9baacb0c27676b1dd59731218be28e7f2c6d49c3361955f
  - `chat_template.jinja`: 7755 bytes, sha256=273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80
- 引擎实际档位：文本主干 24 层（18 层 GDN linear_attention + 6 层 full_attention）全部线性投影与 MLP 运行在真实私有 ANE（FP16 weight profile `ane-fp16`，64-token 固定空间桶，96 个常驻 kernel），本次音频输入按有状态分块执行（162 tokens→3 chunks/288 kernel 评估、353 tokens→6 chunks/576 评估），跨块携带 GDN conv/recurrence 与全注意力 KV；GDN 递推、注意力 softmax/门控、RoPE、RMSNorm、残差、池化在 CPU FP32 辅助。音频输入 embedding 以 `[[audio_pad]]`(248076) 掩码散射进入文本主干。
- 音频塔与投影实际执行设备：**CPU FP32**（Accelerate `cblas_sgemm` + 标量 FP32 数学）。Whisper 编码器 12 层（conv stem 80→768 k3 stride1 + GELU、768→768 k3 stride2 + GELU、1500 可学习位置、12 层 pre-LN 自注意力 + 3072 FFN、final LayerNorm）→ 1500 帧切为 150 个不重叠 10 帧窗口 → 2 层 BERT Q-Former（每窗 1 query、自注意力 + 对 10 帧 cross-attention + query FFN，LayerNorm eps=1e-12）→ `audio_proj 768→1024` 全部在 CPU 执行；从不虚报音频塔为 ANE/GPU。权重 244 个 BF16 张量从只读 safetensors 无损升位 FP32，共 431,389,696 bytes；音频塔加载 66.4 ms。
- 原生离线解码与特征：复用 `src/audio_decode.mm`（AudioToolbox 离线解码本地路径或 `data:audio/...;base64,...` 到 16 kHz mono float32；零网络下载）；`src/wemm_audio.cpp` 原生复现官方 Torch `WhisperFeatureExtractor`：30 s（480000 样本）零填充分块、短于 1 s 先补到 16000 样本、`n_fft=400`、`hop=160`、periodic Hann、`center=True` 反射填充、80 个 Slaney 三角 mel 滤波器、`log10(max(mel,1e-10))`、`max-8` 下限与 `(x+4)/4`，输出 `[chunks,80,3000]`，每块 150 个音频 soft token。
- 独立音频分组与模板：standalone 音频（媒体仅 audio，含 audio+text）按官方 `second_per_window=0.2`、`sample_fps=0.2` 分组：每组 25 个 `[[audio_pad]]`（5 s），组边界插入 `<0.0 seconds>`/`<5.0 seconds>`/… 普通文本 token，填充 token 计入最后一组；0.8 s/精确 5.0 s 为 `[150]`（0.0），5.2 s 为 `[25,125]`（0.0/5.0），10.2 s 为 `[25,25,100]`（0.0/5.0/10.0），30.2 s 为 2 块 300 pads、`[25,25,25,25,25,25,150]`（0.0…30.0）。原生模板与官方完整字符串一致：`\n<|im_start|>user\n` + Python-strip 左文本 + `<|audio_start|>` + 各组时间戳/pads + `<|audio_end|>` + strip 右文本 + `<|im_end|>\n` + 末尾 `<embedding>`(248077)。音频位置与官方 `get_rope_index_qwen3_5` 一致为 T/H/W 三轴顺序 `0..L-1`，不做空间 MRoPE。
- 请求格式：`POST /v1/embeddings` 扁平 `input` 支持 `{"audio":...}`、`{"audio":...,"text":"..."}` 或有序扁平对象数组 `[{"audio":...},{"text":"..."}]`。文本含 `<|audio|>` 占位符时保持位置，否则按扁平顺序追加（仅音频时为 `<|audio|>`）；HTTP 层复用共用 `canonical_audio_prompt`。`/props` 与 `/v1/models` 声明 `modalities=["text","image","audio"]`（仅当只读 safetensors 含 `model.audio.*` 权重；缺失时 honest unavailable 且音频请求 501）。响应 `effective_profile=ane-fp16+cpu-fp32`、`requested_quant=original`、`source_dtype=bf16-safetensors`、`normalization=bf16_prefix`。

## 汇总

- 离线计算段（原生 C++，无 Python）：9 个官方参考用例的 111 checks 全部通过。`input_ids` 与 `position_ids[3,1,L]` 逐 token 相等（含短音、5.0/5.2/10.2/30.2 s 分组边界、音文追加/数组前置/显式中间、多块 300 tokens）；原生 `audio_features` 对官方 FP32 cosine=1.000000、max_abs ≤ 5.3e-5；原生 Whisper+Q-Former+audio_proj `audio_embeds` 对官方 FP32 flat/token cosine=1.000000、max_abs ≤ 4.8e-5。
- 真实引擎服务（`ghost-ane-embed`）：9 用例 × 本地路径/`data:audio/wav;base64` URI = 18 条 HTTP 200；全部有限值、1024 维、L2 范数误差 ≤ 5.21e-4、相对官方 PyTorch FP32 余弦 ≥ 0.999418283（最小 `audio-tone-short-only` 0.999418283，最大绝对差 0.00390625），路径与 data URI 响应逐字节一致。真实服务最终嵌入经 ANE FP16 文本主干（`ane-fp16+cpu-fp32`），故服务级门限为 ≥0.999；CPU FP32 音频塔本身以 ≥0.99999 单独验收（见第 1 节）。
- 协议拒绝：11 项全部 HTTP 400 且诊断命中预期；拒绝后有效首音请求 HTTP 200 且响应与最初首音响应逐字节一致；纯文本请求在全部音频请求与拒绝前后逐字节一致（SHA-256 `cf890d51c0dc571db26a6978928b3c52434c774ab647f331bcd950de684d1308`）。
- 冷缓存启动到 /health 200：16603.2 ms；cache_hit=false/miss_prepared；权重哈希 1128.6 ms、cache_write 344.9 ms、ane_compile 12553.2 ms、ane_load 665.5 ms；音频塔加载 66.4 ms；请求期峰值 RSS 2322.8 MB。加载期 503 loading 采样 522 次；加载期嵌入请求返回 503 `model is loading`。
- 热缓存启动到 /health 200：38429.9 ms；prepared cache_hit=true/hit、cache_read 225.7 ms、weights_hash=0.0、cache_write=0.0；首音响应与冷启动逐字节一致=True；首音墙钟 2939.1 ms。本次热启动 ANE in-memory compile 累计 35616.4 ms（共享主机竞争下的原始墙钟，仅作观测，不用于宣称热启动收益）。
- 延迟样本（真实 HTTP 客户端墙钟，主请求+data URI 后计时；单块音频 11 次，双块 30.2 s 用例 5 次）：单块 p50 2697.7–3069.96 ms；双块 30.2 s p50 5583.99 ms；单流有效吞吐 0.179–0.368 req/s。共享主机上部分样本出现 5.7–7.9 s 尾延迟（见 §4 表），如实保留。
- 定向 CTest 回归：10/10 通过，总耗时 231.74 s（exit 0）；含更新模态断言后的 T40 wemm_vision_blackbox（52.15 s）、T41 wemm_audio_blackbox（99.24 s）、T23 wemm_serving（76.63 s）与全部快速单测。

## 1. 离线计算段逐项结果（原生 C++ 对官方 PyTorch FP32）

来自 `./build/wemm_audio_blackbox_tests ... ` 的离线段（`GHOSTANE_WEMM_AUDIO_OFFLINE_ONLY=1`，共 111 checks / 0 failures；完整输出见 [blackbox-tests.txt](t41-wemm-audio-omni.blackbox-tests.txt) 的 `[offline...]` 段）。

| 用例 | 音频（时长/块/audio tokens） | 官方分组 tokens / 时间戳 | 总 tokens（官方 input order） | a_features cos / max_abs | audio_embeds flat cos / token_min / max_abs | 判定 |
| --- | --- | --- | --- | --- | --- | --- |
| audio-tone-short-only | tone440_0.8s.wav / 0.8 s / 1块 / 150 | [150] / [0.0] | 162 | 1.000000 / 7e-6 | 1.000000 / 1.000000 / 3.7e-5 | PASS |
| audio-speech-only | speech.wav / 2.67075 s / 1 / 150 | [150] / [0.0] | 162 | 1.000000 / 2.2e-5 | 1.000000 / 1.000000 / 4.8e-5 | PASS |
| audio-text-then-appended | chord_1.6s.wav / 1.6 s / 1 / 150 | [150] / [0.0] | 168 | 1.000000 / 7e-6 | 1.000000 / 1.000000 / 3.5e-5 | PASS |
| audio-array-first-then-text | speech.wav / 2.67075 s / 1 / 150 | [150] / [0.0] | 166 | 1.000000 / 2.2e-5 | 1.000000 / 1.000000 / 4.8e-5 | PASS |
| audio-explicit-middle | tone440_0.8s.wav / 0.8 s / 1 / 150 | [150] / [0.0] | 169 | 1.000000 / 7e-6 | 1.000000 / 1.000000 / 3.7e-5 | PASS |
| audio-boundary-exact-5s | boundary_5.0s.wav / 5.0 s / 1 / 150 | [150] / [0.0] | 162 | 1.000000 / 5.3e-5 | 1.000000 / 1.000000 / 2.9e-5 | PASS |
| audio-boundary-5.2s | boundary_5.2s.wav / 5.2 s / 1 / 150 | [25,125] / [0.0,5.0] | 168 | 1.000000 / 5.3e-5 | 1.000000 / 1.000000 / 3.1e-5 | PASS |
| audio-boundary-10.2s | boundary_10.2s.wav / 10.2 s / 1 / 150 | [25,25,100] / [0.0,5.0,10.0] | 175 | 1.000000 / 5.3e-5 | 1.000000 / 1.000000 / 4.6e-5 | PASS |
| audio-long-30.2s-two-chunks | long_30.2s.wav / 30.2 s / 2块 / 300 | [25,25,25,25,25,25,150] / [0.0,5.0,10.0,15.0,20.0,25.0,30.0] | 353 | 1.000000 / 5.3e-5 | 1.000000 / 1.000000 / 4.1e-5 | PASS |

- 所有用例的原生 `input_ids` 与官方处理器逐 token 完全相等（末尾 `<embedding>=248077`），原生 `position_ids[3,1,L]` 与官方逐项完全相等；音频模板字符串经原生 `WemmTokenizer`（`encode_rendered_prompt`）跑出的普通时间戳 token（`<0.0 seconds>` 等）与官方一致。
- 官方输入顺序逐项核对：audio-text-then-appended 采用扁平对象文本在前、无显式占位符→模板文本在 `<|audio_start|>` 前，音频在文本后；audio-array-first-then-text 采用有序数组 audio 在前→模板 `<|audio_start|>` 紧随 user 之后、文本在 `<|audio_end|>` 后；audio-explicit-middle 保留 `before the tone <|audio|> after the tone` 中间位置（两侧 Python-strip 与官方一致）；16k 单声道夹具均无解码偏差。
- 官方参考的 `final_norm` 在 0.99647107–1.00284081 之间（`bf16_prefix` 协议）；本引擎输出保持同样的 bf16_prefix 归一化语义，CPU FP32 音频塔 `audio_embeds` 与官方 FP32 数值逐窗 cosine=1.000000。
- 夹具：`tone440_0.8s.wav` (12800 samples, SHA-256 b52e238d…702b)、`speech.wav` (42732 samples, 0497e70d…9880；真实语音，来自 T36 夹具)、`chord_1.6s.wav` (25600, a63fd865…89d0)、`boundary_5.0s.wav` (80000, a19e3a3e…8119)、`boundary_5.2s.wav` (83200, 6563a540…cbb)、`boundary_10.2s.wav` (163200, 72ac39c4…38cb8)、`long_30.2s.wav` (483200, 9dab3644…4255f)；完整 SHA 见参考 manifest 与 [make_audio.py](../../tools/wemm_audio_reference/make_audio.py)。

## 2. 真实服务逐项结果（输入、预期、实际）

官方参考由外部 PyTorch FP32 对官方处理器产出的 `input_ids/position_ids/audio_feature` 前向得到；引擎为真实 native 进程 `POST /v1/embeddings` 响应。余弦、范数与 max_abs 由 [compare_vectors.py](../../tools/wemm_audio_reference/compare_vectors.py) 用 numpy 独立复核（[t41-wemm-audio-omni.compare.json](t41-wemm-audio-omni.compare.json)，ALL_PASSED=True）；原始请求/响应见 [t41-wemm-audio-omni.responses.json](t41-wemm-audio-omni.responses.json)。

| 用例 | 输入与模式（官方输入顺序） | 预期 | 实际（HTTP 200） | 官方余弦 / L2 范数 / max_abs | 路径=data URI | 判定 |
| --- | --- | --- | --- | --- | --- | --- |
| audio-tone-short-only | tone440_0.8s.wav 仅音频；canonical=`<|audio|>`；分组[150]@0.0 | 162 tokens，1024d L2，cos≥0.999 | prompt_tokens=162，audio_tokens=150，1组，有限1024d | 0.999418283 / 0.99982399 / 0.003418 | 是 | PASS |
| audio-speech-only | speech.wav 仅音频；`<|audio|>` | 162 tokens，1024d L2，cos≥0.999 | 162，150，1组，有限1024d | 0.999864268 / 0.99992619 / 0.001953 | 是 | PASS |
| audio-text-then-appended | chord_1.6s.wav + `a two-note synthetic chord`；canonical=`a two-note synthetic chord <|audio|>`（文本在前、音频追加） | 168 tokens，1024d L2，cos≥0.999 | 168，150，1组，有限1024d | 0.999506402 / 0.99988147 / 0.003418 | 是 | PASS |
| audio-array-first-then-text | 有序数组 `[{"audio":speech.wav},{"text":"a short spoken passage"}]`；canonical=`<|audio|> a short spoken passage`（音频在前） | 166 tokens，1024d L2，cos≥0.999 | 166，150，1组，有限1024d | 0.999702138 / 1.00004906 / 0.002686 | 是 | PASS |
| audio-explicit-middle | tone440_0.8s.wav + `before the tone <|audio|> after the tone`（显式中间占位符） | 169 tokens，1024d L2，cos≥0.999 | 169，150，1组，有限1024d | 0.999436578 / 1.00013262 / 0.003906 | 是 | PASS |
| audio-boundary-exact-5s | boundary_5.0s.wav 仅音频；精确 5.0 s 不切组 | 162 tokens，[150]@0.0，cos≥0.999 | 162，150，1组，组边界时间戳[0.0] | 0.999789737 / 1.00001972 / 0.002457 | 是 | PASS |
| audio-boundary-5.2s | boundary_5.2s.wav 仅音频；5.2 s 跨 5.0 s 边界 | 168 tokens，[25,125]@[0.0,5.0]，cos≥0.999 | 168，150，2组，时间戳[0.0,5.0] | 0.999786517 / 0.99989742 / 0.002563 | 是 | PASS |
| audio-boundary-10.2s | boundary_10.2s.wav 仅音频；10.2 s 三组 | 175 tokens，[25,25,100]@[0.0,5.0,10.0]，cos≥0.999 | 175，150，3组，时间戳[0.0,5.0,10.0] | 0.999927974 / 1.00015539 / 0.001465 | 是 | PASS |
| audio-long-30.2s-two-chunks | long_30.2s.wav 仅音频；30.2 s 两块共 300 tokens | 353 tokens，300 audio tokens，7 组@[0.0…30.0]，cos≥0.999 | 353，300，7组，时间戳[0.0,5.0,10.0,15.0,20.0,25.0,30.0] | 0.999954308 / 0.99947990 / 0.001465 | 是 | PASS |

- 逐项 HTTP 请求的 `usage.prompt_tokens=total_tokens` 与官方 `token_count` 完全一致（162/162/168/166/169/162/168/175/353）。
- 9 条本地路径请求与 9 条 `data:audio/wav;base64` 请求全部 HTTP 200，且每条路径/data URI 响应体逐字节一致；响应向量经独立 numpy 复核有限、1024 维、L2 范数误差 ≤0.000521（最大 1-0.99947990）。
- 服务日志明确区分设备：`wemm audio ok: device=cpu profile=cpu-fp32 compute=accelerate-cblas-sgemm+scalar-fp32 whisper_layers=12 qformer_layers=2 ...` 与 `wemm audio request ok: ... text_trunk_device=privateANE+CPU text_profile=ane-fp16+cpu-fp32 audio_device=cpu audio_profile=cpu-fp32 ane_layers=24 ane_kernels=...`。没有任何纯 CPU 冒充 ANE 的回退。

## 3. 拒绝行为与恢复

来自同一真实服务的拒绝/恢复矩阵（完整请求/响应见 [t41-wemm-audio-omni.json](t41-wemm-audio-omni.json) 的 `rejections` 与 [responses.json](t41-wemm-audio-omni.responses.json)）；全部在进入音频塔/文本主干前由 HTTP 层或解码/特征入口显式拒绝：

| 用例 | 请求 | 预期 | 实际 HTTP 与错误体 | 判定 |
| --- | --- | --- | --- | --- |
| remote-http | `{"input":{"audio":"http://example.com/a.wav"}}` | 400 且含 remote, never downloads | 400，`{"error":"remote audio URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local audio file path or data:audio/...;base64,... URI"}` | PASS |
| remote-https | `{"input":{"audio":"https://example.com/a.wav"}}` | 400 且含 remote, never downloads | 400，同上 | PASS |
| missing-local-file | `{"input":{"audio":"/definitely/missing/t41-audio.wav"}}` | 400 且含 not found | 400，`{"error":"audio input rejected: audio file not found or is not a regular file: '/definitely/missing/t41-audio.wav'"}` | PASS |
| corrupt-local-file | 含文本 `not a valid audio file` 的 `corrupt_audio.wav` | 400 且含 audio input rejected | 400，`{"error":"audio input rejected: audio decode rejected: cannot open media (ExtAudioFileOpen failed (AudioToolbox OSStatus 1954115647))"}` | PASS |
| corrupt-data-uri | `{"input":{"audio":"data:audio/wav;base64,bm90IGFuIGF1ZGlv"}}` | 400 且含 audio input rejected | 400，`{"error":"audio input rejected: cannot open audio data URI: AudioFileOpenWithCallbacks failed (AudioToolbox OSStatus 1954115647)"}` | PASS |
| unsupported-uri-scheme | `{"input":{"audio":"file:///tmp/t41.wav"}}` | 400 且含 scheme | 400，`{"error":"unsupported audio URI scheme: only local file paths and data:audio/...;base64,... data URIs are supported (HTTP 400)"}` | PASS |
| multiple-audio | `{"input":{"audio":[".../tone440_0.8s.wav",".../tone440_0.8s.wav"]}}` | 400 且含 multiple audio | 400，`{"error":"multiple audio inputs are not supported in this build; 'audio' must be a single local path or data:audio/...;base64,... URI string"}` | PASS |
| audio-and-image-object | `{"input":{"audio":".../tone440_0.8s.wav","image":".../square_gradient_96x96.png"}}` | 400 且含 simultaneous audio and image | 400，`{"error":"simultaneous audio and image inputs are not supported in this build; send audio-only, audio+text, image-only or image+text requests"}` | PASS |
| audio-and-image-array | `{"input":[{"audio":".../tone440_0.8s.wav"},{"image":".../square_gradient_96x96.png"}]}` | 400 且含 simultaneous audio and image | 400，`{"error":"simultaneous audio and image inputs are not supported in this build"}` | PASS |
| video-unsupported | `{"input":{"video":"/tmp/t41.mp4"}}` | 400 且含 'video' input is not supported | 400，`{"error":"'video' input is not supported in this build; audio, image and text are supported"}` | PASS |
| too-long-over-360s | 361 s 静默 WAV 本地路径 | 400 且含 360 | 400，`{"error":"audio input rejected: audio duration exceeds the official 360-second max_audio_seconds limit"}` | PASS |

- 所有拒绝后恢复：有效首音（tone440_0.8s.wav，本地路径）再次返回 HTTP 200，响应与冷启动最初首音响应逐字节一致：True。
- 纯文本请求前后：status 200，响应 SHA-256 `cf890d51c0dc571db26a6978928b3c52434c774ab647f331bcd950de684d1308`，始终逐字节一致：True。
- 远程 http/https URL 在进入后端前由共用 HTTP 层以 400 拒绝；`audio_decode` 只读本地文件或内存 data URI，不发起任何网络下载。音频+图像混合（对象或数组）显式拒绝，不静默丢弃任一模态；多音频与视频字段同样显式拒绝。

## 4. 启动、准备、缓存、内存、延迟与执行分布

| 指标 | 冷启动（新缓存目录，miss_prepared） | 热启动（同缓存目录，hit） |
| --- | --- | --- |
| 进程启动→/health 200 | 16603.2 ms | 38429.9 ms |
| 加载期 503 loading 采样次数 | 522 | 1183 |
| 加载期嵌入请求 | HTTP 503 `{"error":"model is loading"}`（0.29 ms） | HTTP 503 `{"error":"model is loading"}` |
| tokenizer_load_ms | 192.4 | 234.6 |
| weight_prepare_ms（源读取/融合/编码/staging 余量） | 1543.9 | 1579.4 |
| weights_hash_ms（完整 1.9 GB SHA-256） | 1128.6 | 0.0 |
| cache_read_ms / cache_write_ms | 0.0 / 344.9 | 225.7 / 0.0 |
| cache_hit / cache_status / cache_key | false / miss_prepared / 99ab552e…1c03 | true / hit / 99ab552e…1c03 |
| ane_compile_ms（96 kernel 累计） | 12553.2 | 35616.4 |
| ane_load_ms（96 kernel 累计） | 665.5 | 600.6 |
| total_prepare_ms（含分词器） | 16588.8 | 38376.9 |
| 文本主干准备完成/音频塔加载时峰值 RSS | 2263.5 MB（音频塔 load_ms=66.4，已含前级 RSS） | 1190.5 MB |
| 首个音频请求客户端墙钟 | 见 §2 主请求 | 2939.1 ms，HTTP 200，响应与冷启动逐字节一致=True |

- 准备缓存键：`99ab552ea6a0f3ba45c39ff398c2f542e534c666be3913364b647da2a6461c03`（源模型 SHA-256 `31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34`）；96 个 FP16 prepared blob 写入外部缓存目录 `/Volumes/外挂/cache/ghostane-t41-evidence-work/cache-20261218T221852Z`（不属于仓库/源模型目录）。热启动 `weights_hash_ms=0.0`、`cache_read_ms=225.7` 且 `cache_hit=true`，证明复用 prepared 权重；私有 ANE in-memory model 编译/加载仍在每个进程内执行，不持久化。
- 观测环境说明：冷启动 ane_compile_ms=12553.2；热启动同一组 96 kernel 编译累计 35616.4 ms，反映共享主机上其他 worktree 的 ANE 作业竞争；这是原始墙钟，不用于宣称热启动加速比。首次冷启动尝试曾因共享主机 ANECCompile 临时缓存冲突失败（未记入成功证据），竞争缓解后按新进程/新端口重试得到本次 0 退出码成功运行；prepared 缓存命中、首音响应一致性均单独验证为 true。音频塔 load_ms=66.4、weight_tensors=244、weight_bytes_fp32=431389696 来自启动日志。
- 音频塔常驻峰值 RSS：请求期间日志记录 2322.8 MB（首个请求后），文本主干 ready 时 2263.5 MB；音频塔 CPU FP32 权重 431,389,696 bytes（244 张量）常驻。请求期峰值 RSS 在冷启动后各例 ≤2322.8 MB（见下表）；热启动首个请求日志峰值 RSS 见 service-warm.log（共享主机下不同次运行 allocator 保留差异，不用于宣称优化）。
- 延迟测量：真实 HTTP 客户端墙钟（含 loopback HTTP/JSON、音频解码、特征、塔、文本主干）；每例在就绪并完成首次主请求 + data URI 请求后，再发送 N 次相同本地路径请求并校验响应逐字节一致（单块用例 `--samples 11`；30.2 s 双块用例 `--long-samples 5`）。构建无批量多请求入口（HTTP 层仅支持单样本音频），此处报告单流有效吞吐=1/客户端均值，不伪造批处理吞吐。

### 4.1 逐用例延迟与单流有效吞吐

| 用例 | 总 tokens | 音频块/ audio tokens | ANE chunk 数 | ANE kernel 评估次数 | 样本数 | p50 ms | p95 ms | p99 ms | 均值 ms | 最小/最大 ms | 单流有效吞吐 req/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| audio-tone-short-only | 162 | 1 / 150 | 3 | 288 | 11 | 3002.88 | 5774.53 | 5974.26 | 3620.26 | 2702.87 / 6024.19 | 0.276 |
| audio-speech-only | 162 | 1 / 150 | 3 | 288 | 11 | 2740.90 | 2817.15 | 2826.23 | 2741.11 | 2674.76 / 2828.51 | 0.365 |
| audio-text-then-appended | 168 | 1 / 150 | 3 | 288 | 11 | 2854.20 | 3902.53 | 4175.12 | 3048.72 | 2714.59 / 4243.26 | 0.328 |
| audio-array-first-then-text | 166 | 1 / 150 | 3 | 288 | 11 | 2685.84 | 3073.55 | 3237.51 | 2740.26 | 2611.43 / 3278.51 | 0.365 |
| audio-explicit-middle | 169 | 1 / 150 | 3 | 288 | 11 | 2697.70 | 2784.84 | 2792.83 | 2713.82 | 2627.56 / 2794.83 | 0.368 |
| audio-boundary-exact-5s | 162 | 1 / 150 | 3 | 288 | 11 | 2742.53 | 2787.27 | 2804.55 | 2738.63 | 2682.17 / 2808.87 | 0.365 |
| audio-boundary-5.2s | 168 | 1 / 150 | 3 | 288 | 11 | 2878.85 | 6377.00 | 7559.02 | 3612.38 | 2737.59 / 7854.53 | 0.277 |
| audio-boundary-10.2s | 175 | 1 / 150 | 3 | 288 | 11 | 3069.96 | 4536.77 | 4598.49 | 3456.44 | 2737.39 / 4613.92 | 0.289 |
| audio-long-30.2s-two-chunks | 353 | 2 / 300 | 6 | 576 | 5 | 5583.99 | 5648.25 | 5660.91 | 5589.15 | 5546.47 / 5664.07 | 0.179 |

- 尾延迟说明：tone-short、boundary-5.2、boundary-10.2 的少量样本出现 4.2–7.9 s 高值，同时冷启动证据采集期间共享主机上有其他 worktree 的 ANE 作业并发占用（不归因于本实现算法）；其余单块用例 p50 稳定在 2.69–3.07 s，双块用例 p50 5.58 s。所有样本响应逐字节一致。

### 4.2 执行设备与耗时分解（每例最后一次请求的服务日志；完整字段在 JSON）

| 用例 | 特征 features_ms | conv_ms | Whisper whisper_ms | Q-Former qformer_ms | audio_proj project_ms | audio_total_ms | 文本主干 ane_forward_ms | ANE eval ms | ANE pack ms | ANE unpack ms | CPU aux ms | 服务日志 total_ms | 峰值 RSS MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| audio-tone-short-only | 1087.955 | 13.796 | 1160.400 | 20.378 | 0.641 | 2283.179 | 494.589 | 72.526 | 60.394 | 95.139 | 264.568 | 2780.263 | 2310.3 |
| audio-speech-only | 1073.598 | 12.246 | 1142.875 | 13.791 | 0.276 | 2242.794 | 476.961 | 70.907 | 55.295 | 84.134 | 265.555 | 2720.670 | 2322.8 |
| audio-text-then-appended | 1069.773 | 11.063 | 1163.968 | 13.082 | 0.265 | 2258.158 | 494.995 | 71.264 | 56.929 | 87.061 | 278.446 | 2754.445 | 2322.8 |
| audio-array-first-then-text | 1096.307 | 11.903 | 1135.867 | 14.163 | 0.283 | 2258.530 | 508.661 | 72.107 | 60.115 | 93.441 | 281.499 | 2768.329 | 2322.8 |
| audio-explicit-middle | 1040.196 | 11.013 | 1133.829 | 13.958 | 0.276 | 2199.279 | 502.406 | 71.909 | 54.897 | 85.718 | 288.150 | 2702.918 | 2322.8 |
| audio-boundary-exact-5s | 1038.279 | 11.195 | 1126.226 | 13.638 | 0.287 | 2189.632 | 469.326 | 69.811 | 55.708 | 84.081 | 258.015 | 2660.162 | 2322.8 |
| audio-boundary-5.2s | 1078.232 | 11.312 | 1140.961 | 14.296 | 0.283 | 2245.093 | 536.243 | 76.717 | 65.085 | 102.824 | 289.352 | 2782.543 | 2322.8 |
| audio-boundary-10.2s | 1079.070 | 11.664 | 1162.424 | 13.662 | 0.392 | 2267.224 | 524.799 | 72.776 | 60.017 | 89.900 | 299.862 | 2793.582 | 2322.8 |
| audio-long-30.2s-two-chunks | 2192.549 | 24.529 | 2271.844 | 27.487 | 0.555 | 4516.977 | 1016.856 | 137.834 | 119.990 | 180.072 | 574.640 | 5535.865 | 2322.8 |

- 音频塔如实记录 `device=cpu profile=cpu-fp32 compute=accelerate-cblas-sgemm+scalar-fp32`；特征 log-mel CPU 约 1.04–1.10 s/单块（双块 2.19 s），Whisper 编码器 CPU 约 1.13–1.16 s/块（双块 2.27 s），Q-Former ~13–20 ms/单块（双块 27.5 ms），audio_proj <0.7 ms。文本主干记录 `text_trunk_device=privateANE+CPU text_profile=ane-fp16+cpu-fp32`，每例 24 层 96 个私有 ANE kernel；162–175 token 用例执行 3 个 64-token 分块（288 次 kernel 评估），353 token 用例 6 块（576 次评估），ane_forward_ms 为 469–536 ms（双块 1016.9 ms）；GDN/attention 辅助在 CPU FP32（cpu_aux_ms 258–300 ms；双块 574.6 ms）。从未将音频塔耗时计入 ANE 硬件归因。

## 5. 外部硬件跟踪与运行期设备交叉证据

- IOReport 独立采样（`build/ane_trace` dlopen `/usr/lib/libIOReport.dylib`，无需 root/Python 运行时）：真实服务以 prepared 缓存 `/Volumes/外挂/cache/ghostane-t41-cache`（cache_hit=true）启动，就绪后空闲 1000 ms，再发送 8 次真实音频请求（循环：tone440_0.8s.wav 纯音；有序数组 `[{"audio":speech.wav},{"text":"a short spoken passage"}]`；boundary_5.2s.wav 边界分组），最后 1 次纯文本请求并 SIGTERM。workload 子进程退出码 0，8/8 音频 HTTP 200 + 文本 200，音频墙钟 [3037.8, 2887.0, 2816.4, 2831.0, 2934.7, 2960.8, 2903.1, 2813.5] ms，ready_ms=10357.7 ms，驱动总墙钟 34591.2 ms。
- trace 文件 `docs/evidence/t41-wemm-audio-omni.trace-workload.json`（命令/采样间隔 50 ms/host Apple M5 Pro Mac17,8 macOS 27.2.1 26B131）；`child_exit_code=0`；整机 idle 窗口 343.4 ms / 1 sample，workload 窗口 35136.5 ms / 339 samples。窗口内 PMP0 计数：
  - PMP0 / AF BW / ANE L0 RD: delta=154208（events）
  - PMP0 / AF BW / ANE L1 RD: delta=154210（events）
  - PMP0 / DCS BW / ANE L0 RD: delta=154208（events）
  - PMP0 / DCS BW / ANE L1 RD: delta=154210（events）
  - PMP0 / DCS Floor / ANE-DCS-BW: delta=842192469（events）
  - PMP0 / SOC Floor / ANE-LNK0-AF-BW: delta=842192471（events）
  - PMP0 / SOC-NI Util BW / SOC-NI8 ANE UP: delta=15556（events）
  - PMP0 / SOC-NI Util BW / SOC-NI9 ANEXL U: delta=12771（events）
- 追踪日志 `t41-wemm-audio-omni.trace-workload.log`：准备行 `cache_hit=true ... ane_compile_ms=7287.3 ane_load_ms=605.5 total_prepare_ms=10273.4`；每条音频请求日志记录 `text_trunk_device=privateANE+CPU text_profile=ane-fp16+cpu-fp32 ... ane_layers=24 ane_kernels=...`（单块音频 162/166/168 tokens→3 chunks/288 kernel 评估，双块未纳入该 8 次负载）。IOReport 是整机计数视图，workload 窗口同时覆盖服务启动期的 ANE 编译/加载与后续 8 次音频推理、1 次文本推理；无法把整机计数单独归因到某条请求或音频塔（音频塔日志明确为 CPU FP32，不归入 ANE）。该计数与过程内 ANE kernel 评估日志以及下述 IORegistry 本进程客户端记录交叉，证实真实音频请求期间文本主干确实经过 ANE 硬件。
- 运行期 IORegistry：独立 warm 进程 PID 95830（`cache_hit=true`，ready_ms=9146.8）接收 3 条真实音频请求（tone440_0.8s 纯音、speech+text 音频前置数组、boundary_5.2s 边界分组），全部 HTTP 200 且响应含 embedding；请求后采集 `ioreg -l -w0 -r -c H1xANELoadBalancer`（完整快照 [t41-wemm-audio-omni.ane-ioreg-during.txt](t41-wemm-audio-omni.ane-ioreg-during.txt)，45 KB），其中命中 `IOUserClientCreator = "pid 95830, ghost-ane-embed"` 共 **96 条**（24 层主干每层 4 个常驻 WeMM kernel 的整组客户端）。服务日志 [t41-wemm-audio-omni.service-ioreg-during.log](t41-wemm-audio-omni.service-ioreg-during.log) 记录同进程 3 条 `wemm audio request ok ... text_trunk_device=privateANE+CPU ...`；SIGTERM 后进程退出码 0。
- 硬件节点快照 [t41-wemm-audio-omni.ane-ioreg-H11ANEIn.txt](t41-wemm-audio-omni.ane-ioreg-H11ANEIn.txt)（23 行）：`H11ANEIn` / `com.apple.driver.AppleH16ANEInterface`，`FirmwareLoaded = Yes`、`IOExclaveProxy = Yes`、`IONameMatch = "ane,t8132exclave"`、`ANEDevicePropertyANEVersion = 256`、`ANEDevicePropertyANEMinorVersion = 17`。

## 6. 验收命令与实际退出码

以下均为本次真实执行的命令（外部 venv 仅用于参考/采集/复核；引擎运行时零 Python、零外部下载）。除证据采集冷启动首次因共享主机 ANECCompile 临时失败后重试成功外，均一次执行成功：

```bash
# 1) 夹具与官方 PyTorch FP32 参考（外部 venv）
python3 tools/wemm_audio_reference/make_audio.py                                       # exit 0
HF_HOME=/Volumes/外挂/cache/hf-home /Volumes/外挂/cache/wemm-ref-venv/bin/python -B \
  tools/wemm_audio_reference/generate_reference.py \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --out-dir tools/wemm_audio_reference/references/WeMM-Embedding-Omni-0.9B-audio      # exit 0, 9 cases
# 2) 原生单元测试（模型/ANE 无关）
./build/wemm_audio_tests                                                               # exit 0, 41 checks 0 failures
# 3) 真实 WeMM 音频黑盒 + 离线官方对照
HOME=/tmp/ghostane-t41-home CFFIXED_USER_HOME=/tmp/ghostane-t41-home TMPDIR=/tmp/ghostane-t41-tmp \
  ./build/wemm_audio_blackbox_tests ./build/ghost-ane-embed \
  /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  tools/wemm_audio_reference/references/WeMM-Embedding-Omni-0.9B-audio \
  tools/wemm_audio_reference/audio /Volumes/外挂/cache/ghostane-t41-cache              # exit 0, 151 checks 0 failures
# 4) 真实服务冷/热证据采集与独立 numpy 复核
HOME=/tmp/ghostane-t41-home CFFIXED_USER_HOME=/tmp/ghostane-t41-home TMPDIR=/tmp/ghostane-t41-tmp \
  HF_HOME=/Volumes/外挂/cache/hf-home /Volumes/外挂/cache/wemm-ref-venv/bin/python -B \
  tools/wemm_audio_reference/collect_evidence.py --binary ./build/ghost-ane-embed \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --reference-dir tools/wemm_audio_reference/references/WeMM-Embedding-Omni-0.9B-audio \
  --audio-dir tools/wemm_audio_reference/audio --work-dir /Volumes/外挂/cache/ghostane-t41-evidence-work \
  --out-dir docs/evidence --prefix t41-wemm-audio-omni --samples 11 --long-samples 5 \
  --max-ready-seconds 600                                                              # exit 0
HOME=/tmp/ghostane-t41-home TMPDIR=/tmp/ghostane-t41-tmp /Volumes/外挂/cache/wemm-ref-venv/bin/python -B \
  tools/wemm_audio_reference/compare_vectors.py --responses docs/evidence/t41-wemm-audio-omni.responses.json \
  --reference-dir tools/wemm_audio_reference/references/WeMM-Embedding-Omni-0.9B-audio \
  --report docs/evidence/t41-wemm-audio-omni.compare.json                             # exit 0, ALL_PASSED=True
# 5) IOReport 硬件跟踪（真实音频 8 连发 + 1 文本；独占空窗）
HOME=/tmp/ghostane-t41-home CFFIXED_USER_HOME=/tmp/ghostane-t41-home TMPDIR=/tmp/ghostane-t41-tmp \
  ./build/ane_trace --interval 50 --idle-ms 300 \
  --output docs/evidence/t41-wemm-audio-omni.trace-workload.json -- \
  /Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/wemm_audio_reference/service_trace_workload.py \
  --exe ./build/ghost-ane-embed --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --cache-dir /Volumes/外挂/cache/ghostane-t41-cache --audio-dir tools/wemm_audio_reference/audio \
  --log docs/evidence/t41-wemm-audio-omni.trace-workload.log --requests 8 --ready-idle-ms 1000
                                                                                        # exit 0, ready_ms=10357.7, ok_audio=8/8, text_status=200, service_exit=0
# 6) 运行期 IORegistry：独立 warm 进程 PID 95830 服务 3 条真实音频请求后采集
ioreg -l -w0 -r -c H1xANELoadBalancer > docs/evidence/t41-wemm-audio-omni.ane-ioreg-during.txt   # exit 0; 96 条本进程客户端，随后按精确 PID SIGTERM exit 0
ioreg -l -w0 -r -c H11ANEIn > docs/evidence/t41-wemm-audio-omni.ane-ioreg-H11ANEIn.txt          # exit 0, 23 lines
# 7) 定向 CTest 回归（含 T40 vision 黑盒模态更新、T23 wemm_serving）
ctest --test-dir build -R '^(wemm_unit|wemm_vision|wemm_vision_blackbox|wemm_audio|wemm_audio_blackbox|embedding_http|model_metadata|ane_quant|wemm_tokenizer|wemm_serving)$' --output-on-failure
                                                                                        # exit 0, 10/10 passed, 231.74 s
```

CTest 逐项耗时（完整输出见 [t41-wemm-audio-omni.ctest.txt](t41-wemm-audio-omni.ctest.txt)）：wemm_unit 0.01 s、wemm_vision 0.30 s、wemm_audio 3.13 s、wemm_vision_blackbox 52.15 s、wemm_audio_blackbox 99.24 s、wemm_tokenizer 0.24 s、wemm_serving 76.63 s、embedding_http 0.01 s、model_metadata 0.01 s、ane_quant 0.01 s。

产物清单（docs/evidence/）：
- 说明与逐项证据：t41-wemm-audio-omni.md（本文件）
- 机器可读报告：t41-wemm-audio-omni.json（逐项输入/预期/实际、日志分解、拒绝/恢复、冷热启动）
- 原始 HTTP 请求与完整响应：t41-wemm-audio-omni.responses.json
- 独立向量复核：t41-wemm-audio-omni.compare.json
- 冷/热真实服务完整日志：t41-wemm-audio-omni.service-cold.log / .service-warm.log
- 黑盒/单元/CTest：t41-wemm-audio-omni.blackbox-tests.txt / .unit-tests.txt / .ctest.txt
- IOReport 与 IORegistry：t41-wemm-audio-omni.trace-workload.json / .trace-workload.log / .ane-ioreg-during.txt / .ane-ioreg-H11ANEIn.txt / .service-ioreg-during.log

## 8. 范围边界与已知限制

- 本工单交付 WeMM 0.9B 音频（Whisper + Q-Former + audio_proj + 原生 log-mel/分组/模板 + 音文联合主干）与真实服务证据；图像 T40/tokenizer/文本主干保持原状（T40 vision 黑盒的模态声明断言已按同一 checkpoint 同时含音频权重更新为 [text,image,audio] 并回归）。
- 仅支持每请求一个音频（可带文本）；音频+图像混合、多音频、视频字段、远程 URL、超过 360 秒音频显式 400 拒绝；>30 s 的本地 16k mono WAV 通过多 30 s 块支持（实测 30.2 s 两块 / 300 tokens / 7 组时间戳），未将 360 s 最大时长的延迟/内存宣称为实测。
- 音频塔/投影为诚实的 CPU FP32 实现（约 2.2–2.5 s/块总计）；本次不做 ANE 音频塔优化或批量吞吐宣称。文本主干仍使用既有 24 层私有 ANE 有状态 64-token 分块，无 CPU 冒充 ANE 回退。
- 夹具覆盖合成多分量音、扫频边界音和 1 条真实语音（来自仓库既有 T36 夹具）；解码格式验证覆盖本地 PCM16 16 kHz WAV 与 data URI（以及远端/缺失/损坏媒体的拒绝），未宣称覆盖所有编码格式的参考余弦，也未重新定义 Gemma audio_decode 的 128-bin 语义（WeMM 使用独立 Whisper 80-bin 特征路径，共用 AudioToolbox 解码器）；44.1 kHz/容器转码沿用 T36 对共用解码器的冒烟结论。
- 共享主机上其他 worktree 的 ANE 作业竞争会导致首次冷启动 ANECCompile 或 no ANE resources 瞬时失败，以及延迟尾部波动；所有正式成功证据均在竞争缓解后以真实进程退出码 0 采集并保留原始日志/时间；失败尝试未被冒认为成功。视频 T42/T43、图像+音频混合、MRL/长文本 T24 等未在本单扩展。
