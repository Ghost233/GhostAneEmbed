# T54i · WeMM-Embedding-4B 无音频视频独立验收证据

- 工单：Ghost233/GhostAneEmbed#87（关联总工单 Ghost233/Ghost233HomeRepo#13，用户故事 7、9）
- Timeline：`tree=tree-612fa460725aa93b` / `issue-87`
- 模型：`tencent/WeMM-Embedding-4B`（无音频 VL 版；只读单文件 safetensors `/Volumes/外挂/cache/wemm-embedding-4B-official`，目录 `dr-xr-xr-x`）
- 分支/基线：`issue/87-t54i-wemm-4b-video`，HEAD `2845ca4`（本单未改生产运行时代码，仅新增/加强配置、离线与外部验收工具）
- 主机：Apple M5 Pro（`Mac17,8`，arm64，64 GiB RAM，macOS 27.2.1 `26B131`）；真实执行档位 `ane-fp16+cpu-fp32`：32 层文本主干 `privateANE+CPU`（116 个 FP16 ANE 内核，64-token 分块），24-block 视觉塔 `cpu/cpu-fp32`（out_hidden=2560）
- 候选二进制：`./build/ghost-ane-embed` SHA-256 `9ce2a2f407866b25bb48ed66bbb4fdb21c699eb7b8d22921b4ae091d56b66567`；`./build/ane_trace` SHA-256 `4f2676042444576053ffe08b67be7e9d978225bdee96e39e2c7acec6c5ed2b82`
- 外部参考环境：`/Volumes/外挂/cache/wemm-ref-venv/bin/python`（Python 3.12.15 / PyTorch 2.14.1 / Transformers 5.11.0 / torchvision 0.29.2 / PyAV 19.1.0 / qwen-vl-utils 0.0.14），仅外部采集与复核；引擎运行时零 Python/ffmpeg/网络/私有 AppleNeuralEngine.framework 链接
- 隔离环境：`/Volumes/外挂/cache/ghostane-t54i-wemm-4b-video-cache/{home,tmp,hf-home,evidence-work}`；真实服务缓存 `.../evidence-work/cache-20261219T152638Z`；官方源目录前后只读未变

## 1. 4B 视频规则与输入版本

| 项目 | 值 |
| --- | --- |
| `config.json` | 3058 B，SHA-256 `c7f7f7416997863d984010a7567bf1467108475d6982e132f99c067eb01e9a50` |
| `processor_config.json` | 1192 B，SHA-256 `d601e2fe0de1bc11852de3aa843f01a1677ca84f4dc743916c9ce4b8d30fb384`（与 2B 官方文件逐字节相同） |
| `tokenizer.json` | 19990378 B，SHA-256 `40e444c744512f423da4c8443c47c21e22ff76056ba4e9796a81c04c13a9daf0` |
| `model.safetensors` | 10347541240 B，SHA-256 `880c33762729584656223d1235bf13d035b2a842c28eac9ae6ea50bbc3d1ac45` |
| 文本主干 | `Qwen3_5ForConditionalGeneration`/`qwen3_5`，HF `auto_map=modeling_wemm_embedding.WeMMEmbedding`；32 层（24 GDN + 8 full attention），hidden=2560，16 Q heads / 4 KV，head_dim=256，MLP=9216，GDN 16 key / 32 value heads |
| 输出/MRL/池化 | 2560 维，MRL `[64,128,256,512,1024,2560]`，`LAST`，`bf16_prefix`，`<embedding>`=248077，上下文/最大 32768 |
| 视觉塔 | 24 blocks，hidden=1024，heads=16，MLP=4096，patch=16，spatial merge=2，temporal=2，out_hidden=2560，position embeddings=2304；权重 297 个 `model.visual.*` BF16 张量 = 1,334,056,960 B FP32；全 checkpoint 724 张量，0 个 audio 张量 |
| 无音频声明 | 无 `audio_config`；`/props`：`modalities=["text","image","video"]`，`audio={available:false,loaded:false,state:"unavailable"}`，初始 `vision.state=unloaded`，首个视觉请求后 `loaded` |
| 模型身份 | `/props`、`/v1/models`：`id=model=underlying_model=wemm-embedding-4b`，`output_dimensions=2560`，`mrl_dimensions=[64,128,256,512,1024,2560]`，`context_length=32768`，`pooling=last` |
| 参考版本 | CPU FP32 `model.model(**inputs)`；参考 `manifest.json` SHA-256 `16229bd56f2209898cc1d990f59da91bfb58f10fec6bc011358361140a3d96f4`；AutoProcessor-only `processor_manifest.json` SHA-256 `0d36ff79876848c80094b3040c5c3c0c5311a40c9eb5790122506029cfcf8df2` |

- **规则核对**：4B 与 2B 的 `config.json` 差异仅在文本几何和视觉 `out_hidden_size`；`processor_config.video_processor` 完全相同：fps=2/min_frames=4/max_frames=768，patch16×merge2=32，temporal2，resample=BICUBIC(3)，mean/std=0.5，size `[4096,234881024]`。qwen_vl_utils 0.0.14 `process_vision_info` 用自己的 `fps=2/min_frames=4/max_frames=768` 采样并传 `do_sample_frames=False`，checkpoint `Qwen3VLVideoProcessor` 第二级使用其 size/patch/merge/temporal/归一化。原生 `WemmVideoRules::wemm_vl_qwen3vl()` 与配置读取已匹配 4B；**未发现具体 4B 失败场景，因此不改生产运行时代码**。新增单测锁定 4B 默认规则、配置驱动 factor/size 及非法 factor=28 拒绝。

## 2. 外部官方参考采集（独占内存窗口 A）

- `tools/t54i_reference/generate_reference.py`（官方 AutoProcessor/AutoModel + 外部 PyAV RGB reader）运行 exit 0；`source_readonly_unchanged=true`；峰值 RSS **16,044,785,664 B（14.94 GiB）**；加载 10.903 s；13 次完整前向：8 视频 + 4 图文；另 1 条 768 帧仅采样轨迹。
- 前向耗时（s）：`video-mp4-only` 20.304，`video-mp4-text-leading` 10.643，`video-mp4-array-video-then-text` 10.308，`video-mp4-explicit-middle` 10.250，`video-audio-track-visual-only` 10.650，`video-mov-prores-resize` 10.676，`video-tiny-two-frames` 9.535，`video-24frames-2048-bracket` 27.714；图文 `image-square-only` 10.304、`image-wide-text-appended` 11.594、`image-portrait-array-first` 10.444、`image-asymmetric-explicit-middle` 9.640。全部 `finite=True`；进程已退出、无残留。
- 保存 `manifest.json`、8 视频+4 图文 per-case npz（final/final_fp32/last_hidden/input_ids/MRL，视频含 `position_ids`）、3 个 tower npz（`pixel_values_videos`/`video_embeds`）。日志见 [reference-generation.txt](t54i-wemm-4b-video.reference-generation.txt)。
- 轻量 `probe_processor.py` 仅加载 AutoProcessor（不加载权重，峰值 RSS 1,074,135,040 B）exit 0；其 4B 采样/网格/时间戳/token ids 与 4B 全量参考一致，并已提交用于窗口前原生对照。

## 3. 输入、预期与实际：视频 8 用例 + 768 cap + 图文 4 用例

### 3.1 视频矩阵与离线原生对照（`wemm_video_4b_offline_tests`，88 checks / 0 failures）

夹具复用只读 `tools/t54h_reference/videos/`（H.264 4:4:4 MP4、AAC 音轨 MP4、ProRes 4444 MOV、audio-only M4A）。8 例逐用例核对官方采样的源帧顺序、时间戳、缩放/grid/patches/video tokens、prompt tokens 及预算；全量模式还核对 T/H/W MRoPE 与官方 `get_rope_index` 逐项相等。

| 用例 | 输入/预期（源→采样→缩放/grid→video/prompt tokens） | 实际原生解码/预处理/token/MRoPE | 实际像素 vs 官方 | 实际原生像素→4B 塔 | 官方像素→原生塔隔离计算段 |
| --- | --- | --- | --- | --- | --- |
| `video-mp4-only` | 64x64 6fps 12f，4f `[0,4,7,11]`，ts `[0.3,1.5]`；384x384，2x24x24，1152 patches，288/310 | 逐项一致；input_ids 310 逐 token 相等；MRoPE [3,310] 相等 | max_abs=0.007843(1LSB)，29/1,769,472 不同，cos=1.000000 | flat=1.000000，token_min=0.999984 | flat=1.000000，token_min=1.000000，max_abs=0.001654 |
| `video-mp4-text-leading` | 扁平文本在前；同视频，预期 316 | 逐项一致；input_ids 316 相等；MRoPE [3,316] 相等 | 同源视频 | —（仅最终向量） | — |
| `video-mp4-array-video-then-text` | 有序数组视频在前文本后；预期 315 | 逐项一致；input_ids 315 相等；MRoPE [3,315] 相等 | 同源视频 | — | — |
| `video-mp4-explicit-middle` | 显式 `<video>` 占位符在中间；预期 317 | 逐项一致；input_ids 317 相等（前后文本顺序保持）；MRoPE [3,317] 相等 | 同源视频 | — | — |
| `video-audio-track-visual-only` | 同视觉 12f+2s AAC 音轨；只走视觉路径，288/310 | 逐项一致；input_ids 310 相等；MRoPE [3,310] 相等 | 同视觉独立编码文件 | — | — |
| `video-mov-prores-resize` | ProRes4444 MOV 96x64 5fps 10f；4f `[0,3,6,9]`，ts `[0.3,1.5]`；448x320，2x20x28，1120 patches，280/302 | 逐项一致；input_ids 302 相等；MRoPE [3,302] 相等 | max_abs=0.015686(≤2LSB)，16,711/1,720,320 不同，cos=0.999999 | flat=0.998801，token_min=0.978537（跨解码器诊断） | flat=1.000000，token_min=1.000000，max_abs=0.000381 |
| `video-tiny-two-frames` | H.264 64x64 24fps 3f，total<min_frames→2f `[0,2]`，ts `[0.0]`；384x384，1x24x24，576 patches，144/158 | 逐项一致；input_ids 158 相等；MRoPE [3,158] 相等 | max_abs=0.007843(1LSB)，14/884,736 不同，cos=1.000000 | flat=1.000000，token_min=0.999998 | flat=1.000000，token_min=1.000000，max_abs=0.000311 |
| `video-24frames-2048-bracket` | 64x64 8fps 96f；24f `[0,4,8,12,17,21,25,29,33,37,41,45,50,54,58,62,66,70,74,78,83,87,91,95]`，ts `[0.2,1.2,2.4,3.4,4.4,5.4,6.5,7.5,8.5,9.5,10.6,11.6]`；384x384，12x24x24，6912 patches，1728/1832 | 逐项一致；input_ids 1832 相等；MRoPE [3,1832] 相等；1832≤32768 无截断 | 未存大塔 npz（仅最终向量） | — | — |
| `video-sampling-768cap` | 800f@1fps 请求1600→偶数上限768；首 `[0,1,2,3]`，尾 `[796,797,798,799]` | AVFoundation 原生解码选出768 indices 与官方逐项相等（仅采样） | n/a | n/a | n/a |

- **预算核对**：每例 `patches=grid_t*grid_h*grid_w`，`video_tokens=patches/4=merged_tokens`，`prompt_tokens=video_tokens+文本/模板标记`，均 ≤32768；采样 `max_frames=768` cap 生效；上下文未被截断（服务日志 `truncated=false`,`text_tokens_dropped=0`）。
- **解码精度范围**：与 T54h 相同，原生仅对 H.264 8-bit 4:4:4 limited-range BT.601 使用 AVFoundation `444v` YUV + BT.601 定点矩阵，与官方 PyAV 像素差最多 1 LSB；ProRes 4444 沿用 BGRA，跨解码器 ±2 LSB，使 24-block 塔 tokens 余弦轻微下降（此处 isolated compute 仍为 1.000000；真实最终向量见 §4，保持 ≥0.999）。

### 3.2 图文 4 用例（本款 4B 参考，验证顺序/维度）

输入复用只读 `tools/t50_reference/images/`；4B 官方处理器实测 token ids 均以 `<embedding>`=248077 结束，原生真实服务逐项结果见 §4.2。

| 用例 | 输入模式 | 官方预期 tokens / image grid | 实际原生输入与输出 |
| --- | --- | --- | --- |
| `image-square-only` | PNG 仅图像 | 70 / 1x16x16 | tokens 70，2560 维，cos 0.999955133 |
| `image-wide-text-appended` | 扁平 `{image,text}`（处理器实际文本先于图像模板） | 177 / 1x16x40 | tokens 177，2560 维，cos 0.999873032 |
| `image-portrait-array-first` | 有序数组 `[{image},{text}]` | 102 / 1x30x12 | tokens 102，2560 维，cos 0.999856574 |
| `image-asymmetric-explicit-middle` | 显式 `<image>` 占位符在文本中间 | 88 / 1x14x22 | tokens 88，2560 维，cos 0.999900051 |

## 4. 真实 `ghost-ane-embed` 服务逐项实测

统一入口：CLI 启动，HTTP 仅 `/health`,`/props`,`/v1/models`,`POST /v1/embeddings`。原始请求/响应见 [t54i-wemm-4b-video.responses.json](t54i-wemm-4b-video.responses.json)，机器报告 [t54i-wemm-4b-video.json](t54i-wemm-4b-video.json)，独立 numpy 复核 [t54i-wemm-4b-video.compare.json](t54i-wemm-4b-video.compare.json)（`ALL_PASSED=True`, exit 0）。门限：有限、2560 维、L2 误差≤0.005、对官方 CPU FP32 final 余弦≥0.999、usage 精确一致、本地路径与 data URI 响应逐字节一致。

### 4.1 视频 8 用例

| 用例（输入摘要同 §3.1） | 预期 tokens/grid/video | HTTP / 实际 tokens / 维度 | 对官方 final 余弦 | 对 final_fp32 余弦 | L2 | max_abs | path=data | 日志顺序/时间戳 | 延迟 p50 / 均值 ms (n) | 判定 |
| --- | --- | --- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | :---: |
| `video-mp4-only` | 310 / 2x24x24 / 288 | 200 / 310 / 2560 | **0.999850713** | 0.999854400 | 1.000020637 | 0.001465 | true | 一致 | 5547.8 / 5454.8 (3) | PASS |
| `video-mp4-text-leading` | 316 / 2x24x24 / 288 | 200 / 316 / 2560 | **0.999821157** | 0.999823322 | 1.000027995 | 0.001556 | true | 一致 | 4628.8 / 4638.5 (3) | PASS |
| `video-mp4-array-video-then-text` | 315 / 2x24x24 / 288 | 200 / 315 / 2560 | **0.999883602** | 0.999886166 | 1.000008631 | 0.001160 | true | 一致 | 4652.3 / 4653.9 (3) | PASS |
| `video-mp4-explicit-middle` | 317 / 2x24x24 / 288 | 200 / 317 / 2560 | **0.999741158** | 0.999744761 | 1.000008293 | 0.001953 | true | 一致 | 4620.1 / 4620.7 (3) | PASS |
| `video-audio-track-visual-only` | 310 / 2x24x24 / 288 | 200 / 310 / 2560 | **0.999850713** | 0.999854400 | 1.000020637 | 0.001465 | true | 一致 | 4623.4 / 4599.2 (3) | PASS |
| `video-mov-prores-resize` | 302 / 2x20x28 / 280 | 200 / 302 / 2560 | **0.999578590** | 0.999583493 | 1.000059388 | 0.002075 | true | 一致 | 4128.2 / 4192.5 (3) | PASS |
| `video-tiny-two-frames` | 158 / 1x24x24 / 144 | 200 / 158 / 2560 | **0.999837302** | 0.999840016 | 1.000006373 | 0.001587 | true | 一致 | 2452.3 / 2455.9 (3) | PASS |
| `video-24frames-2048-bracket` | 1832 / 12x24x24 / 1728 | 200 / 1832 / 2560 | **0.999864493** | 0.999868091 | 1.000077909 | 0.001221 | true | 一致 | 34136.5 / 34136.5 (1) | PASS |

- 最低视频余弦为 ProRes `0.999578590`（≥0.999），与跨解码器像素±1–2 LSB 的塔诊断一致；H.264 精确 YUV 路径余弦更高。带 AAC 音轨只用视觉路径时最终响应与无音轨同源视觉一致（余弦与 L2 相同）。
- 每例服务日志 `wemm video ok` 的 `source_frames/source_fps/frame_indices/sampled_frames/padded_frames/grid/original/resized/patches/merged_tokens/token_timestamps/rendered_timestamps/blocks` 与参考逐项一致；`wemm video request ok` 的 `tokens/chunks/video_tokens/dim=2560/ane_layers=32/text_trunk_device=privateANE+CPU/text_profile=ane-fp16+cpu-fp32/vision_device=cpu/vision_profile=cpu-fp32/truncated=false/original_tokens=tokens/text_tokens_dropped=0/context_limit=32768` 逐项一致。视觉塔如实为 CPU FP32，不虚报 ANE/GPU。

### 4.2 图文 4 用例（真实服务，含本地/data URI 一致性）

| 用例 | HTTP/tokens/维度 | 对官方 final 余弦 | 对 final_fp32 | L2 | max_abs | path=data | p50 / 均值 ms (n) | 判定 |
| --- | --- | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| `image-square-only` | 200 / 70 / 2560 | 0.999955133 | 0.999957481 | 0.999846877 | 0.000732 | true | 1106.7 / 1108.1 (3) | PASS |
| `image-wide-text-appended` | 200 / 177 / 2560 | 0.999873032 | 0.999874785 | 1.000006921 | 0.001099 | true | 2747.6 / 2755.7 (3) | PASS |
| `image-portrait-array-first` | 200 / 102 / 2560 | 0.999856574 | 0.999860133 | 1.000057928 | 0.001282 | true | 1530.5 / 1528.0 (3) | PASS |
| `image-asymmetric-explicit-middle` | 200 / 88 / 2560 | 0.999900051 | 0.999903033 | 1.000159062 | 0.001099 | true | 1313.5 / 1324.9 (3) | PASS |

### 4.3 MRL（首视频 `video-mp4-only`，官方逐维参考）

| dimensions | HTTP | 响应维度 | 对官方 `mrl_d` 余弦 | L2 | usage tokens | 判定 |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 64 | 200 | 64 | 0.999955606 | 0.999656205 | 310 | PASS |
| 128 | 200 | 128 | 0.999934686 | 1.000515003 | 310 | PASS |
| 256 | 200 | 256 | 0.999913611 | 0.999795556 | 310 | PASS |
| 512 | 200 | 512 | 0.999893895 | 1.000045430 | 310 | PASS |
| 1024 | 200 | 1024 | 0.999870958 | 1.000034107 | 310 | PASS |
| 2560 | 200 | 2560 | 0.999850713 | 1.000020637 | 310 | PASS |

### 4.4 无音频边界与协议拒绝/恢复（26/26 PASS）

所有音频能力请求显式拒绝、无 `data`/部分向量。完整请求与响应正文见 `responses.json` 及 `report.json.rejections`。

| 用例 | 请求摘要 | 预期 HTTP | 实际 HTTP | 实际诊断摘要 | 判定 |
| --- | --- | ---: | ---: | --- | :---: |
| `flat-audio-only` | `{"input":{"audio":tone440.wav}}` | 501 | 501 | `audio input is not available: no WeMM audio tower is loaded` | PASS |
| `array-audio-only` | `[{"audio":wav}]` | 501 | 501 | 同上 | PASS |
| `flat-audio-plus-text` | `{audio,text}` | 501 | 501 | 同上 | PASS |
| `interleaved-image-audio-text` | `[{image},{audio},{text}]` | 501 | 501 | `audio input is not available: this WeMM model directory has no audio tower weights` | PASS |
| `messages-input-audio` | messages `input_audio` wav base64 | 501 | 501 | `audio input is not available` | PASS |
| `use-audio-in-video-true-audio-track-mp4` | 带 AAC 视频+开关 true | 501 | 501 | `video audio track input is not available ... no audio tower` | PASS |
| `use-audio-in-video-true-silent-mp4` | 静音视频+开关 true | 501 | 501 | 同上 | PASS |
| `use-audio-in-video-nonboolean` | 开关 `"no"` | 400 | 400 | `use_audio_in_video must be a boolean` | PASS |
| `use-audio-in-video-without-video` | 仅开关无视频 | 400 | 400 | `input object must contain text,image,audio and/or video` | PASS |
| `remote-http` | `http://example.com/a.mp4` | 400 | 400 | `never downloads remote media` | PASS |
| `remote-https` | `https://example.com/a.mp4` | 400 | 400 | 同上 | PASS |
| `missing-local-file` | 不存在的本地路径 | 400 | 400 | `video file not found` | PASS |
| `corrupt-local-file` | 非视频字节文件 | 400 | 400 | `video input rejected ... cannot load video track` | PASS |
| `corrupt-data-uri` | `data:video/mp4;base64,bm90IGEgdmlkZW8=` | 400 | 400 | `video input rejected ... video data URI` | PASS |
| `unsupported-uri-scheme` | `file:///tmp/t54i.mp4` | 400 | 400 | `unsupported video URI scheme` | PASS |
| `audio-only-container-no-video-track` | 2s AAC-only M4A 作为 video | 400 | 400 | `no decodable video track` | PASS |
| `invalid-data-uri-base64` | `data:video/mp4;base64,***` | 400 | 400 | `invalid video data URI base64 payload` | PASS |
| `unsupported-data-media-type` | `data:video/webm;base64,AAAA` | 400 | 400 | `unsupported video media type video/webm` | PASS |
| `empty-video-reference` | `video:""` | 400 | 400 | `video reference is empty` | PASS |
| `non-string-video` | `video:42` | 400 | 400 | `video must be a string` | PASS |
| `array-valued-video` | `video:[path,path]` | 400 | 400 | `multiple videos are not supported in this build` | PASS |
| `multiple-videos-array` | 数组两个 video 对象 | 400 | 400 | `contains multiple videos; only one video per flat request` | PASS |
| `image-and-video-object` | 同请求 image+video | 400 | 400 | `simultaneous video and image inputs are not supported in this build` | PASS |
| `audio-and-video-object` | 同请求 audio+video | 400 | 400 | `simultaneous video and separate audio inputs are not supported in this build` | PASS |
| `non-raw-input-type-video` | video+`input_type=query` | 400 | 400 | `input_type task prefixes are only supported for text-only inputs` | PASS |
| `prompt-name-video` | video+`prompt_name=query` | 400 | 400 | `prompt_name task prefixes are only supported for text-only inputs` | PASS |

- **视觉路径与音频开关边界**：`video_audio_track_12f_64x64.mp4` 加 `use_audio_in_video:false` HTTP 200，响应与省略字段 `video-audio-track-visual-only` **逐字节一致**。
- **拒绝后恢复**：26 项拒绝后重发首视频 HTTP 200，与冷启动第一视频基线 **逐字节一致**；`hello` 纯文本在之前/之后均 200 且逐字节一致（SHA-256 `4b39118d04078434a70e5d2e5128569a329ef8d02002cebdb063b07662a95f2f`）。
- `/props` 两次 GET 逐字节一致；初始视觉塔 unloaded，视频后 loaded，audio 始终 unavailable；`/v1/models` modalities 同样 `["text","image","video"]`。

## 5. 冷/热启动、缓存、内存、执行分布与延迟

| 指标 | 冷启动（新目录，PID75587） | 热启动（同缓存，PID77789） |
| --- | --- | --- |
| CLI→`/health` 200 | 31.859 s（loading 503采样1023次；加载期 embed 503） | 20.808 s（loading 503采样653次） |
| cache状态/key | `miss_prepared` / `14553d2be6d1638c4e25540df3ca32c8699d9256a03dcebfaa56a3f1c4c5c733` | `hit` / 同 key |
| tokenizer/weight_prepare/ane_compile/ane_load ms | 173.2 / 11637.6 / 11822.4 / 573.7 | 156.6 / 7134.3 / 11212.0 / 501.8 |
| total_prepare_ms / weights_hash_ms | 31522.0 / 5513.2 | 20460.1 / **0.0** |
| cache_read_ms / cache_write_ms | 0.0 / 1513.8 | 1174.4 / 0.0 |
| prepared cached bytes | 6,571,950,080（116 kernels） | 同左 |
| 准备日志 peak_rss_mb | 6458.9 | 2035.1 |
| 首个视频懒加载视觉塔 | 1224.3 ms，24 blocks，297 tensors，1,334,056,960 B CPU FP32 | 1049.7 ms，同规格 |
| 视觉塔加载后日志 peak_rss_mb | 8922.4 MB | 3603.3 MB |
| 首视频/与冷基线 | HTTP200，客户端墙钟7265.2 ms（含首请求校准），响应为基线 | HTTP200，6362.7 ms，响应 **逐字节一致** |
| 服务退出（精确 PID SIGTERM） | exit 0 | exit 0 |

执行档位确认：`requested_quant=original/source_dtype=bf16-safetensors → ane-fp16+cpu-fp32`；文本主干32层，116个常驻 FP16 ANE 内核（每64-token chunk 116次 kernel evaluation：5 chunks→580，3→348，29→3364）；GDN 递推/辅助与最终 norm/pool 在 CPU FP32；视觉塔24-block CPU FP32（Accelerate cblas+scalar）。请求日志 `peak_rss_mb=8922.4`（冷进程峰值）。

### 5.1 每例最后一次请求耗时分解（服务日志 ms）

| 用例 | decode | preprocess | vision_forward | 文本主干 ane_forward | total_ms | chunks / ane_kernels |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `video-mp4-only` | 357.206 | 3.672 | 1897.598 | 3775.144 | 6034.746 | 5 / 580 |
| `video-mp4-text-leading` | 34.252 | 2.496 | 1968.023 | 3248.866 | 5254.560 | 5 / 580 |
| `video-mp4-array-video-then-text` | 32.667 | 2.368 | 1638.152 | 2900.027 | 4573.608 | 5 / 580 |
| `video-mp4-explicit-middle` | 62.611 | 2.258 | 1736.276 | 2943.870 | 4745.505 | 5 / 580 |
| `video-audio-track-visual-only` | 82.597 | 2.620 | 1566.277 | 2862.102 | 4513.961 | 5 / 580 |
| `video-mov-prores-resize` | 62.172 | 2.027 | 1472.586 | 2666.774 | 4203.883 | 5 / 580 |
| `video-tiny-two-frames` | 72.363 | 1.203 | 816.534 | 1615.141 | 2505.453 | 3 / 348 |
| `video-24frames-2048-bracket` | 584.499 | 25.747 | 10288.784 | 21759.530 | 32660.579 | 29 / 3364 |

- 短例每例3个独立延迟样本均校验响应逐字节一致；24帧大例仅1样本（`p50=均值`，不宣称统计分位）。单流有效吞吐=1/客户端均值：短例 0.183–0.407 req/s，24帧 0.0293 req/s。较 T54h 2B（24层）4B 32层文本主干和 out_hidden2560 视觉塔耗时更高，未作性能优化宣称。

## 6. 外部硬件跟踪与运行期 IORegistry（独占窗口 B）

- **IOReport idle 对照** `t54i-wemm-4b-video.trace-sleep.json`：`/bin/sleep 1`，child_exit=0；idle窗口343.37 ms/1 sample，workload窗口1102.87 ms/12 samples。仅3个 floor 通道，idle delta `ANE-DCS-BW=8175273`、`ANE-LNK0-AF-BW=8175268`、`ANE-LNK1-AF-BW=8175269`；work窗口 25504846/25504848/25504849；无 AF/DCS/SOC-NI活动通道。整机 floor 非零，不单独归因本服务。
- **真实 workload** `trace-workload.json` / `.trace-workload.log`：host Apple M5 Pro `Mac17,8`, macOS 27.2.1 `26B131`；interval 50 ms，child_exit=0；workload窗口 **53560.1 ms / 547 samples**；8/8 视频 HTTP200 + 文本200，视频墙钟 `[5038.2,4254.3,2331.4,4326.3,4329.6,4225.2,2304.8,4343.8] ms`，`total_wall_ms=52971.6`，service_exit=0（PID78164）。
  - `PMP0/AF BW/ANE L0 RD`、`L0 RD+WR`、`L0 WR` 各 delta **231672**；`L1 RD` **231672**、`L1 RD+WR` **231673**、`L1 WR` **231673**。
  - `PMP0/DCS BW/ANE L0 RD/RD+WR/WR` 各 **231672**；`L1 RD`、`L1 RD+WR`、`L1 WR` 各 **231673**。
  - `SOC-NI8 ANE UP` **12292**；`SOC-NI9 ANEXL U` **12139**。
  - `DCS Floor/ANE-DCS-BW` **1284506535**；`SOC Floor/ANE-LNK0-AF-BW` 与 `ANE-LNK1-AF-BW` 各 **1284506537**。上述为整窗计数，不把 floor 基线单独归因；ANE归属结合逐请求 kernels 与外设客户端快照。
- **IORegistry**：冷服务 PID75587 在全部视频/图文之后采集 `ioreg -l -w0 -r -c H1xANELoadBalancer` → `ane-ioreg-during.txt`（52509 B），命中 `IOUserClientCreator="pid 75587, ghost-ane-embed"` **116 条**；`H11ANEIn` → `AppleH16ANEInterface`，`AppleH16ANEInterface` 16 核 `h17`，`FirmwareLoaded=Yes`（1337 B）。精确 PID SIGTERM exit0 后 `ane-ioreg-after-exit.txt` 同 PID 命中 **0 条**。
- **清理**：采集后 `pgrep -fl "ghost-ane-embed|ane_trace|collect_evidence.py|service_trace_workload.py|generate_reference.py"` 无匹配；冷/热/工作负载均精确 PID 退出0。

## 7. 离线验证、构建与独立复核命令（实际退出码）

```bash
# 轻量构建（ccache只读既有共享缓存；仅写本worktree build/） exit 0
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_OBJCXX_COMPILER_LAUNCHER=ccache \
  -DGHOSTANE_WEMM_4B_MODEL_DIR=/Volumes/外挂/cache/wemm-embedding-4B-official
cmake --build build --target wemm_video_tests wemm_video_4b_offline_tests wemm_multishard_config_tests -j 8   # exit 0
cmake --build build --target wemm_multishard_config_tests -j 8   # after test edit, exit 0
cmake --build build --target ghost-ane-embed ane_trace -j 8        # exit 0

# 轻量自测
./build/wemm_video_tests                       # exit 0, 73 checks / 0 failures
./build/wemm_multishard_config_tests           # exit 0, 117 checks / 0 failures (含新增3项4B视频配置断言)
HOME=... TMPDIR=... ./build/wemm_video_4b_offline_tests <4B模型> <t54i参考目录> tools/t54h_reference/videos tools/t50_reference/images --frontend-only   # exit 0, 61/0
# 轻量官方AutoProcessor-only探针（无模型权重）:
python -B tools/t54i_reference/probe_processor.py --model-dir <4B模型> --out <processor_manifest.json>   # exit 0

# 完整官方 CPU FP32 参考（窗口A，峰值14.94GiB）
python -B tools/t54i_reference/generate_reference.py --model-dir <4B模型> --out-dir tools/t54i_reference/references/WeMM-Embedding-4B-video   # exit 0
# 全量原生离线（CPU FP32视觉塔，无ANE）
./build/wemm_video_4b_offline_tests <4B模型> <t54i参考目录> tools/t54h_reference/videos tools/t50_reference/images   # exit 0, 88 checks / 0 failures

# 真实服务冷/热 + 8视频 + 4图文 + MRL + 26拒绝 + ioreg（窗口B）
python -B tools/t54i_reference/collect_evidence.py --binary ./build/ghost-ane-embed \
  --model-dir <4B模型> --reference-dir tools/t54i_reference/references/WeMM-Embedding-4B-video \
  --videos-dir tools/t54h_reference/videos --images-dir tools/t50_reference/images \
  --work-dir /Volumes/外挂/cache/ghostane-t54i-wemm-4b-video-cache/evidence-work \
  --out-dir docs/evidence --prefix t54i-wemm-4b-video --samples 3 --long-samples 1   # exit 0, all summary true
python -B tools/t54i_reference/compare_vectors.py --responses docs/evidence/t54i-wemm-4b-video.responses.json \
  --reference-dir tools/t54i_reference/references/WeMM-Embedding-4B-video \
  --report docs/evidence/t54i-wemm-4b-video.compare.json   # exit 0, ALL_PASSED=True

# 外部硬件跟踪
./build/ane_trace --interval 50 --idle-ms 300 --output docs/evidence/t54i-wemm-4b-video.trace-sleep.json -- /bin/sleep 1   # exit 0
./build/ane_trace --interval 50 --idle-ms 300 --output docs/evidence/t54i-wemm-4b-video.trace-workload.json -- \
  python -B tools/t54i_reference/service_trace_workload.py --exe ./build/ghost-ane-embed --model-dir <4B模型> \
  --cache-dir /Volumes/外挂/cache/ghostane-t54i-wemm-4b-video-cache/evidence-work/cache-20261219T152638Z \
  --videos-dir tools/t54h_reference/videos --log docs/evidence/t54i-wemm-4b-video.trace-workload.log \
  --requests 8 --ready-idle-ms 1000   # exit 0, ok_video=8/8, text_status=200, service_exit=0
```

- 额外轻量自检：`compare_vectors.py` 合成精确向量正例 exit0/ALL_PASSED=True、错向量反例 exit1/FAIL；全脚本 `--help` exit0；Python `compile()` 语法检查通过；未留 `__pycache__`。

## 8. 产物清单与未决边界

- 说明：[t54i-wemm-4b-video.md](t54i-wemm-4b-video.md)；机器报告：[t54i-wemm-4b-video.json](t54i-wemm-4b-video.json)；原始请求/响应：[t54i-wemm-4b-video.responses.json](t54i-wemm-4b-video.responses.json)；独立复核：[compare.json](t54i-wemm-4b-video.compare.json) / [compare.txt](t54i-wemm-4b-video.compare.txt)。
- 日志/跟踪：`.service-cold.log/.stdout`、`.service-warm.log/.stdout`、`.trace-workload.log/.json`、`.trace-sleep.json`、`.ane-ioreg-during.txt`、`.ane-ioreg-H11ANEIn.txt`、`.ane-ioreg-after-exit.txt`。
- 离线/参考日志：`.offline-full.txt`、`.offline-frontend.txt`、`.offline-config-unit.txt`、`.offline-video-unit.txt`、`.reference-generation.txt`、`.ctest.txt`；参考向量与工具见 `tools/t54i_reference/README.md`。
- **适用范围/未决**：本单覆盖 WeMM-Embedding-4B 无音频 VL 的视频（扁平/顺序/显式位置）+ 图文（既有 T50 输入复验）与无音频拒绝；同请求 image+video 混合仍被显式 HTTP400 拒绝（官方模型卡支持混合序列，但属本单外能力边界，未静默部分编码）；多视频/远程媒体/生成/动态 MoE/宿主集成不在范围。性能仅记录本次同条件实测，未作优化或统计分位夸大。
