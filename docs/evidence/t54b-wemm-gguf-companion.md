# T54b Omni 配套资源联验证据（WeMM-Embedding-Omni-0.9B GGUF 视觉 + 音频 + 视频）

- 工单：GhostAneEmbed #79 [T54b] Omni companion-resource combined validation；Timeline tree=tree-612fa460725aa93b，tasks=issue-79；父项 Home Repo #13（用户故事 4、7、10）。
- 分支：issue/79-t54b-omni-gguf-companion-combo（隔离 worktree；主 checkout 与只读源缓存全程只读）。
- 采集时间（UTC）：2026-12-19T07:28:14.279091+00:00；主机：macOS-27.2.1-arm64-arm-64bit / arm64；外部 Python：3.12.15。
- 原生二进制：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54b-omni-gguf-companion-combo/build/ghost-ane-embed`，SHA-256 `d8b2117327757c150b62085bcc50de4757a05bf944d43e169b20d69955e4fc29`。原生 C++20/ObjC++ 引擎；运行时零 Python/ffmpeg 子进程依赖，不链接私有 AppleNeuralEngine.framework（仅运行时 dlopen）。Python 仅用于外部证据采集、官方参考与独立 numpy 复核。

## 输入版本、配置、实际档位与只读审计

| 输入 | 路径 | 字节 | mode | SHA-256 | source_dtype / 类型 | 采集前后一致（size/mode/mtime_ns/SHA-256） |
| --- | --- | --- | --- | --- | --- | --- |
| generated BF16 语言 GGUF 文本包 | `/Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf` | 1516243296 | 0o444 | 1fc50074392296b07a6c90b06dd943be032eabae260f29c61b0b745b7d6b46e6 | bf16-gguf | True |
| 官方 Q6_K 语言 GGUF 文本包 | `/Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf` | 1204521312 | 0o444 | 08171cda2db1d6f0d1a52d22ca527ad6f7b17b7ce5becec771fe4de3dafa1b9b | q6_k-gguf | True |
| 官方视觉 clip mmproj GGUF | `/Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf` | 204986688 | 0o444 | 849e9e10dc96d2a71e71efcc0a54fc63d6926e9a11dde028e6dff126b5eda925 | f16+f32-mmproj | True |
| 官方音频 wemm_audio GGUF | `/Volumes/外挂/cache/wemm-gguf-audio/audio.gguf` | 216005024 | 0o444 | 7fc0a6d5a8c1b11d533663dfa969526e0d77e8635e8245930310eb73124f54ab | f16-gguf | True |

- 官方参考向量（外部独立采集，复用仓库已有参考）：视觉 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54b-omni-gguf-companion-combo/tools/wemm_vision_reference/references/WeMM-Embedding-Omni-0.9B-vision`（5 用例，manifest SHA-256 `dd91e76a80fc8c7e9a6e8f97b5cc478de339f884973a962cc6e968966b195a1e`）；音频 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54b-omni-gguf-companion-combo/tools/wemm_audio_reference/references/WeMM-Embedding-Omni-0.9B-audio`（9 用例，manifest SHA-256 `994ba7997d748200f1d003b8a7bbb716adc765d3d37e05763ae36ad2c8523abf`）；图音文交错 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54b-omni-gguf-companion-combo/tools/wemm_interleave_reference/references/WeMM-Embedding-Omni-0.9B-interleave`（8 用例，manifest SHA-256 `1cd59fd23744bd0cec0598a68a1e66f00cd594bdeee84c2916cfbf220efb8d00`）；视频音轨开关 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54b-omni-gguf-companion-combo/tools/wemm_video_audio_reference/references/WeMM-Embedding-Omni-0.9B-video-audio`（5 用例，manifest SHA-256 `42086edc68d6dd80335b715d8ba209111c28b32a93572ec326be3658dbb58de9`）。
- 参考环境：torch 2.14.1 / transformers 5.11.0；参考设备 cpu / float32；官方模型 tencent/WeMM-Embedding-Omni-0.9B（官方 safetensors 升位 FP32 前向）。
- 挂载方式：`ghost-ane-embed -m <language.gguf> -mm <vision-mmproj.gguf> --audio-mmproj <audio.gguf>`。`-mm/--mmproj` 保持单值视觉语义，新增 `--audio-mmproj` 显式音频配套；同类型重复/错配/损坏在 ANE 准备前拒绝。
- 实际档位：文本主干 24 层（18 GDN + 6 full attention）全部线性投影/MLP 在真实私有 ANE（profile=`ane-fp16+cpu-fp32`，64-token 固定桶，96 个常驻 kernel）；GDN 递推、注意力 softmax/门控、RoPE/RMSNorm、残差、嵌入查表、池化在 CPU FP32 辅助。视觉塔 12 层 ViT + spatial merger（gguf-mmproj 153 canonical/154 GGUF 张量，402,371,584 FP32 bytes）实际在 **CPU FP32**；音频塔 Whisper-12 + Q-Former-2 + audio_proj（244 张量，431,389,696 FP32 bytes）实际在 **CPU FP32**；均不虚报为 ANE/GPU。
- 指纹隔离：双配套时 `weight_source_files` 同时包含语言 GGUF、视觉 mmproj、audio.gguf 三个文件的 SHA-256；聚合 `weight_source_sha256` 与 5 个 MRL `IndexSignatures` 同时覆盖三者与文本源 `source_dtype`，与纯文本/仅视觉/仅音频挂载均不同。
- 请求格式：`POST /v1/embeddings` 扁平 `input` 的 `image`/`audio`/`video`/`text`、有序数组与 `messages`；视频 `use_audio_in_video=true/false` 控制是否联合编码视频自带音轨；本地文件与 `data:...;base64` URI 均支持。

## 汇总

- 真实服务能力审计：BF16 双配套 all_passed=True（52/52 项通过）；Q6_K 双配套 all_passed=True（49/49 项通过）；`/props` 重复请求逐字节一致=True / True。
- 正例（BF16 文本包 + 官方视觉/音频资源；5 视觉 + 9 音频 + 7 图音文交错 + 5 视频音轨开关 + MRL/messages/混合批）：全部 HTTP 200、有限值、1024 维、L2 范数误差 ≤0.005、prompt_tokens 与官方 token_count 一致；对官方 PyTorch FP32 参考余弦最小 **0.999414654**（门限 ≥0.999）；path 与 data URI 响应逐字节一致。
- 正例（Q6_K 文本包 + 官方视觉/音频资源；2 视觉 + 3 音频 + 3 图音文交错 + 2 视频音轨开关 + MRL）：全部 HTTP 200 且对官方 PyTorch FP32 参考余弦最小 **0.996214118**（已量化文本源门限 ≥0.995；同时保留 Q6_K 单独对官方音频参考 ≥0.995 的共同口径）。
- 独立 numpy 复核（`tools/t54b_reference/compare_vectors.py`）：55/55 向量条目通过，视频音轨开关 7/7，额外断言 4/4；**ALL_PASSED=True**。
- CLI 配套挂载拒绝：14/14 通过（usage 重复/缺 -m/非服务模式 exit 2；错配/重复音频/缺失/损坏/错架构/错协议/语言包误用/safetensors 目录 exit 1，全部在 ANE 准备前退出并给出明确诊断）。
- 双配套请求侧拒绝/恢复：11/11 通过（远程 URL、缺失/损坏媒体、无音轨视频、纯音频容器、视频+独立音频、反向占位符均 HTTP 400 且无部分 data；恢复后首图音文交错向量逐字节一致=True，文本前后逐字节一致=True）。
- 缺塔矩阵（同一 BF16 语言包）：text_only=True（请求 6/6）；vision_only=True（请求 6/6）；audio_only（--audio-mmproj 单独传入）=True（请求 6/6）；缺失模态均显式 HTTP 501 且无部分向量，可用模态向量与双配套挂载逐字节一致。
- `--pack-only -m <BF16 GGUF> -mm <vision> --audio-mmproj <audio>`：exit=0，status=ok，modalities=['text', 'image', 'video', 'audio']，prepared_towers=['text', 'vision', 'audio']，vision_source.format=gguf-mmproj，audio_resource.architecture=wemm_audio，passed=True。
- 冷启动（新缓存目录，BF16 双配套）：ready_ms=8297.2，cache_status=miss_prepared，peak_rss_mb=2305.2，exit=0；日志 `.service-cold.log`。
- 热启动（同缓存目录，BF16 双配套）：ready_ms=7133.0，cache_hit=True，首音响应与冷启动逐字节一致=True，exit=0；日志 `.service-warm.log`。
- Q6_K 双配套冷启动（独立缓存目录）：ready_ms=8050.7，cache_status=miss_prepared，exit=0；日志 `.service-q6k.log`。
- 原包只读审计：采集前后 4 个输入文件的 size/mode/mtime_ns/inode/SHA-256 全部一致=True；所有临时派生拒绝输入位于 work-dir，不写源、不入库。

## 1. 能力、来源元数据与指纹核对（真实 /props 与 /v1/models）

### BF16 文本包 + 官方视觉 mmproj + 官方 audio.gguf（双配套）

| 检查项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| modalities | ["text", "image", "video", "audio"] | ["text", "image", "video", "audio"] | PASS |
| models_modalities | ["text", "image", "video", "audio"] | ["text", "image", "video", "audio"] | PASS |
| text_tower_loaded | "text loaded" | {"available": true, "loaded": true, "state": "loaded"} | PASS |
| vision_tower | {"available": true, "loaded": true} | {"available": true, "loaded": true, "state": "loaded"} | PASS |
| audio_tower | {"available": true, "loaded": true} | {"available": true, "loaded": true, "state": "loaded"} | PASS |
| vision_source_presence | "available=True" | true | PASS |
| vision_source.format | "gguf-mmproj" | "gguf-mmproj" | PASS |
| vision_source.source_dtype | "f16+f32-mmproj" | "f16+f32-mmproj" | PASS |
| vision_source.architecture | "clip" | "clip" | PASS |
| vision_source.projector_type | "qwen3vl_merger" | "qwen3vl_merger" | PASS |
| vision_source.profile | "cpu-fp32" | "cpu-fp32" | PASS |
| vision_source.compute_units | "cpu" | "cpu" | PASS |
| vision_source.blocks | 12 | 12 | PASS |
| vision_source.source_tensors | 154 | 154 | PASS |
| vision_source.weight_tensors | 153 | 153 | PASS |
| vision_source.weight_bytes_fp32 | 402371584 | 402371584 | PASS |
| vision_source.file | "mmproj.gguf" | "mmproj.gguf" | PASS |
| vision_source.sha256 | "849e9e10dc96d2a71e71efcc0a54fc63d6926e9a11dde028e6dff126b5eda925" | "849e9e10dc96d2a71e71efcc0a54fc63d6926e9a11dde028e6dff126b5eda925" | PASS |
| vision_source.tensor_type_counts | {"F32": 102, "F16": 52} | {"F16": 52, "F32": 102} | PASS |
| audio_resource_presence | "present=True" | {"available": true, "loaded": true, "format": "gguf", "architecture": "wemm_audio", "protocol": "wemm_embedding_whisper30_qformer_v1", "source_dtype": "f16-gguf", "file": "audio.gguf", "sha256": "7fc0a6d5a8c1b11d533663dfa969526e0d77e8635e8245930310eb73124f54ab", "config_sha256": "cada0a96aaed21516ba539ffadb2b905b72ae8ff233c0f8558cfc241d5c499c1", "source_config_sha256": "5964df503a1b487f9e9c184d2e7 | PASS |
| audio_resource.available_loaded | "available/loaded true" | {"available": true, "loaded": true} | PASS |
| audio_resource.format | "gguf" | "gguf" | PASS |
| audio_resource.architecture | "wemm_audio" | "wemm_audio" | PASS |
| audio_resource.protocol | "wemm_embedding_whisper30_qformer_v1" | "wemm_embedding_whisper30_qformer_v1" | PASS |
| audio_resource.source_dtype | "f16-gguf" | "f16-gguf" | PASS |
| audio_resource.source_config_sha256 | "5964df503a1b487f9e9c184d2e7805da029578095295616f8d29de05de366c93" | "5964df503a1b487f9e9c184d2e7805da029578095295616f8d29de05de366c93" | PASS |
| audio_resource.weight_source | "read-only-f16-gguf-decoded-to-cpu-fp32" | "read-only-f16-gguf-decoded-to-cpu-fp32" | PASS |
| audio_resource.profile | "cpu-fp32" | "cpu-fp32" | PASS |
| audio_resource.compute_units | "cpu" | "cpu" | PASS |
| audio_resource.whisper_layers | 12 | 12 | PASS |
| audio_resource.qformer_layers | 2 | 2 | PASS |
| audio_resource.weight_tensors | 244 | 244 | PASS |
| audio_resource.weight_bytes_fp32 | 431389696 | 431389696 | PASS |
| audio_resource.resource_bytes | 216005024 | 216005024 | PASS |
| audio_resource.file | "audio.gguf" | "audio.gguf" | PASS |
| audio_resource.sha256 | "7fc0a6d5a8c1b11d533663dfa969526e0d77e8635e8245930310eb73124f54ab" | "7fc0a6d5a8c1b11d533663dfa969526e0d77e8635e8245930310eb73124f54ab" | PASS |
| audio_resource.config_sha256_is_64hex | "64 lowercase hex" | "cada0a96aaed21516ba539ffadb2b905b72ae8ff233c0f8558cfc241d5c499c1" | PASS |
| weight_source_files_exact | {"language-BF16.gguf": "1fc50074392296b07a6c90b06dd943be032eabae260f29c61b0b745b7d6b46e6", "mmproj.gguf": "849e9e10dc96d2a71e71efcc0a54fc63d6926e9a11dde028e6dff126b5eda925", "audio.gguf": "7fc0a6d5a8c1b11d533663dfa969526e0d77e8635e8245930310eb73124f54ab"} | {"audio.gguf": "7fc0a6d5a8c1b11d533663dfa969526e0d77e8635e8245930310eb73124f54ab", "language-BF16.gguf": "1fc50074392296b07a6c90b06dd943be032eabae260f29c61b0b745b7d6b46e6", "mmproj.gguf": "849e9e10dc96d2a71e71efcc0a54fc63d6926e9a11dde028e6dff126b5eda925"} | PASS |
| weight_source_sha256_recomputed | "25fc0c47eaa157b030cff1b879c5700d46085d038ef9384f71089909b0e22dd2" | "25fc0c47eaa157b030cff1b879c5700d46085d038ef9384f71089909b0e22dd2" | PASS |
| index_signature[64] | "1478a4b1a5800ab5f59820d4bbb1a0e23e4b0159baab959b3c511ded290b72cb" | "1478a4b1a5800ab5f59820d4bbb1a0e23e4b0159baab959b3c511ded290b72cb" | PASS |
| index_signature[128] | "fe3bf7e2439f38d934edd95b2c3cd84f791801084395abaed620a7d66a38b5e3" | "fe3bf7e2439f38d934edd95b2c3cd84f791801084395abaed620a7d66a38b5e3" | PASS |
| index_signature[256] | "a9bcd759aa352aa72da95947608b1b6454cd349b73a40bdf56134e07d8504651" | "a9bcd759aa352aa72da95947608b1b6454cd349b73a40bdf56134e07d8504651" | PASS |
| index_signature[512] | "d9b80da64a91115e8dbe49fb9969de6ec1dfcbc761f905089362fe88411681ad" | "d9b80da64a91115e8dbe49fb9969de6ec1dfcbc761f905089362fe88411681ad" | PASS |
| index_signature[1024] | "9d934ff5fa6b03d4991203c28571c2cd9c8c121f1eb007cb5009617f783571ba" | "9d934ff5fa6b03d4991203c28571c2cd9c8c121f1eb007cb5009617f783571ba" | PASS |
| index_signature_preimage | "GhostAneEmbed\|index-signature-v1\|model=wemm-embedding-omni-0.9b\|dimensions=1024\|normalization=bf16_prefix\|weight_source_sha256=25fc0c47eaa157b030cff1b879c5700d46085d038ef9384f71089909b0e22dd2\|profile=ane-fp16+cpu-fp32\|compute_units=privateANE+CPU\|source_dtype=bf16-gguf" | "GhostAneEmbed\|index-signature-v1\|model=wemm-embedding-omni-0.9b\|dimensions=1024\|normalization=bf16_prefix\|weight_source_sha256=25fc0c47eaa157b030cff1b879c5700d46085d038ef9384f71089909b0e22dd2\|profile=ane-fp16+cpu-fp32\|compute_units=privateANE+CPU\|source_dtype=bf16-gguf" | PASS |
| index_signature_default | "9d934ff5fa6b03d4991203c28571c2cd9c8c121f1eb007cb5009617f783571ba" | "9d934ff5fa6b03d4991203c28571c2cd9c8c121f1eb007cb5009617f783571ba" | PASS |
| models_mirror_weight_source | {"weight_source_sha256": "25fc0c47eaa157b030cff1b879c5700d46085d038ef9384f71089909b0e22dd2", "index_signature": "9d934ff5fa6b03d4991203c28571c2cd9c8c121f1eb007cb5009617f783571ba"} | {"weight_source_sha256": "25fc0c47eaa157b030cff1b879c5700d46085d038ef9384f71089909b0e22dd2", "index_signature": "9d934ff5fa6b03d4991203c28571c2cd9c8c121f1eb007cb5009617f783571ba"} | PASS |
| source_dtype | "bf16-gguf" | "bf16-gguf" | PASS |
| profile_compute_units | {"profile": "ane-fp16+cpu-fp32", "compute_units": "privateANE+CPU"} | {"profile": "ane-fp16+cpu-fp32", "compute_units": "privateANE+CPU"} | PASS |
| fingerprint_isolated_from_text_only | "aggregate != f96d7a0d8ed95872a567657c6c7db7e1eb2311989815001092d6b8838cab3679" | "25fc0c47eaa157b030cff1b879c5700d46085d038ef9384f71089909b0e22dd2" | PASS |
| fingerprint_isolated_from_vision_only | "aggregate != 5d38091edd8a67f6c7529c1339cd912200276e6bc0ab5b07255873143cf59751" | "25fc0c47eaa157b030cff1b879c5700d46085d038ef9384f71089909b0e22dd2" | PASS |
| fingerprint_isolated_from_audio_only | "aggregate != 7b9836b873080f30b738fd9d578bb8b78617225b4a36d4fddb0b641e927fba61" | "25fc0c47eaa157b030cff1b879c5700d46085d038ef9384f71089909b0e22dd2" | PASS |

### Q6_K 文本包 + 官方视觉 mmproj + 官方 audio.gguf（双配套）

| 检查项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| modalities | ["text", "image", "video", "audio"] | ["text", "image", "video", "audio"] | PASS |
| models_modalities | ["text", "image", "video", "audio"] | ["text", "image", "video", "audio"] | PASS |
| text_tower_loaded | "text loaded" | {"available": true, "loaded": true, "state": "loaded"} | PASS |
| vision_tower | {"available": true, "loaded": true} | {"available": true, "loaded": true, "state": "loaded"} | PASS |
| audio_tower | {"available": true, "loaded": true} | {"available": true, "loaded": true, "state": "loaded"} | PASS |
| vision_source_presence | "available=True" | true | PASS |
| vision_source.format | "gguf-mmproj" | "gguf-mmproj" | PASS |
| vision_source.source_dtype | "f16+f32-mmproj" | "f16+f32-mmproj" | PASS |
| vision_source.architecture | "clip" | "clip" | PASS |
| vision_source.projector_type | "qwen3vl_merger" | "qwen3vl_merger" | PASS |
| vision_source.profile | "cpu-fp32" | "cpu-fp32" | PASS |
| vision_source.compute_units | "cpu" | "cpu" | PASS |
| vision_source.blocks | 12 | 12 | PASS |
| vision_source.source_tensors | 154 | 154 | PASS |
| vision_source.weight_tensors | 153 | 153 | PASS |
| vision_source.weight_bytes_fp32 | 402371584 | 402371584 | PASS |
| vision_source.file | "mmproj.gguf" | "mmproj.gguf" | PASS |
| vision_source.sha256 | "849e9e10dc96d2a71e71efcc0a54fc63d6926e9a11dde028e6dff126b5eda925" | "849e9e10dc96d2a71e71efcc0a54fc63d6926e9a11dde028e6dff126b5eda925" | PASS |
| vision_source.tensor_type_counts | {"F32": 102, "F16": 52} | {"F16": 52, "F32": 102} | PASS |
| audio_resource_presence | "present=True" | {"available": true, "loaded": true, "format": "gguf", "architecture": "wemm_audio", "protocol": "wemm_embedding_whisper30_qformer_v1", "source_dtype": "f16-gguf", "file": "audio.gguf", "sha256": "7fc0a6d5a8c1b11d533663dfa969526e0d77e8635e8245930310eb73124f54ab", "config_sha256": "cada0a96aaed21516ba539ffadb2b905b72ae8ff233c0f8558cfc241d5c499c1", "source_config_sha256": "5964df503a1b487f9e9c184d2e7 | PASS |
| audio_resource.available_loaded | "available/loaded true" | {"available": true, "loaded": true} | PASS |
| audio_resource.format | "gguf" | "gguf" | PASS |
| audio_resource.architecture | "wemm_audio" | "wemm_audio" | PASS |
| audio_resource.protocol | "wemm_embedding_whisper30_qformer_v1" | "wemm_embedding_whisper30_qformer_v1" | PASS |
| audio_resource.source_dtype | "f16-gguf" | "f16-gguf" | PASS |
| audio_resource.source_config_sha256 | "5964df503a1b487f9e9c184d2e7805da029578095295616f8d29de05de366c93" | "5964df503a1b487f9e9c184d2e7805da029578095295616f8d29de05de366c93" | PASS |
| audio_resource.weight_source | "read-only-f16-gguf-decoded-to-cpu-fp32" | "read-only-f16-gguf-decoded-to-cpu-fp32" | PASS |
| audio_resource.profile | "cpu-fp32" | "cpu-fp32" | PASS |
| audio_resource.compute_units | "cpu" | "cpu" | PASS |
| audio_resource.whisper_layers | 12 | 12 | PASS |
| audio_resource.qformer_layers | 2 | 2 | PASS |
| audio_resource.weight_tensors | 244 | 244 | PASS |
| audio_resource.weight_bytes_fp32 | 431389696 | 431389696 | PASS |
| audio_resource.resource_bytes | 216005024 | 216005024 | PASS |
| audio_resource.file | "audio.gguf" | "audio.gguf" | PASS |
| audio_resource.sha256 | "7fc0a6d5a8c1b11d533663dfa969526e0d77e8635e8245930310eb73124f54ab" | "7fc0a6d5a8c1b11d533663dfa969526e0d77e8635e8245930310eb73124f54ab" | PASS |
| audio_resource.config_sha256_is_64hex | "64 lowercase hex" | "cada0a96aaed21516ba539ffadb2b905b72ae8ff233c0f8558cfc241d5c499c1" | PASS |
| weight_source_files_exact | {"language-Q6_K.gguf": "08171cda2db1d6f0d1a52d22ca527ad6f7b17b7ce5becec771fe4de3dafa1b9b", "mmproj.gguf": "849e9e10dc96d2a71e71efcc0a54fc63d6926e9a11dde028e6dff126b5eda925", "audio.gguf": "7fc0a6d5a8c1b11d533663dfa969526e0d77e8635e8245930310eb73124f54ab"} | {"audio.gguf": "7fc0a6d5a8c1b11d533663dfa969526e0d77e8635e8245930310eb73124f54ab", "language-Q6_K.gguf": "08171cda2db1d6f0d1a52d22ca527ad6f7b17b7ce5becec771fe4de3dafa1b9b", "mmproj.gguf": "849e9e10dc96d2a71e71efcc0a54fc63d6926e9a11dde028e6dff126b5eda925"} | PASS |
| weight_source_sha256_recomputed | "fe9937f22490e3efbe32c8afd5b2aed115767fffe265168a5406f06ce9291059" | "fe9937f22490e3efbe32c8afd5b2aed115767fffe265168a5406f06ce9291059" | PASS |
| index_signature[64] | "b7771c4cf1c83edf41a05f58d8c24da4d1cc9f78f1998042e10cfff2ae3d9429" | "b7771c4cf1c83edf41a05f58d8c24da4d1cc9f78f1998042e10cfff2ae3d9429" | PASS |
| index_signature[128] | "d91adf35e72b6f4dfdee639342bcf5b27064d9f69dc55763736e9ab72971eacd" | "d91adf35e72b6f4dfdee639342bcf5b27064d9f69dc55763736e9ab72971eacd" | PASS |
| index_signature[256] | "b20cf042692c7415d97150839924ac97b546e950a77215ff8d0ac49721c5ee52" | "b20cf042692c7415d97150839924ac97b546e950a77215ff8d0ac49721c5ee52" | PASS |
| index_signature[512] | "3e86c250bf31312ec8a69282dc391cf1827bf8e3ad6604b7cfc4ba662bfcd1f9" | "3e86c250bf31312ec8a69282dc391cf1827bf8e3ad6604b7cfc4ba662bfcd1f9" | PASS |
| index_signature[1024] | "0e00ecbffe028f3cb34c10a0afb16fd03818081254d70f8e8168313881947702" | "0e00ecbffe028f3cb34c10a0afb16fd03818081254d70f8e8168313881947702" | PASS |
| index_signature_preimage | "GhostAneEmbed\|index-signature-v1\|model=wemm-embedding-omni-0.9b\|dimensions=1024\|normalization=bf16_prefix\|weight_source_sha256=fe9937f22490e3efbe32c8afd5b2aed115767fffe265168a5406f06ce9291059\|profile=ane-fp16+cpu-fp32\|compute_units=privateANE+CPU\|source_dtype=q6_k-gguf" | "GhostAneEmbed\|index-signature-v1\|model=wemm-embedding-omni-0.9b\|dimensions=1024\|normalization=bf16_prefix\|weight_source_sha256=fe9937f22490e3efbe32c8afd5b2aed115767fffe265168a5406f06ce9291059\|profile=ane-fp16+cpu-fp32\|compute_units=privateANE+CPU\|source_dtype=q6_k-gguf" | PASS |
| index_signature_default | "0e00ecbffe028f3cb34c10a0afb16fd03818081254d70f8e8168313881947702" | "0e00ecbffe028f3cb34c10a0afb16fd03818081254d70f8e8168313881947702" | PASS |
| models_mirror_weight_source | {"weight_source_sha256": "fe9937f22490e3efbe32c8afd5b2aed115767fffe265168a5406f06ce9291059", "index_signature": "0e00ecbffe028f3cb34c10a0afb16fd03818081254d70f8e8168313881947702"} | {"weight_source_sha256": "fe9937f22490e3efbe32c8afd5b2aed115767fffe265168a5406f06ce9291059", "index_signature": "0e00ecbffe028f3cb34c10a0afb16fd03818081254d70f8e8168313881947702"} | PASS |
| source_dtype | "q6_k-gguf" | "q6_k-gguf" | PASS |
| profile_compute_units | {"profile": "ane-fp16+cpu-fp32", "compute_units": "privateANE+CPU"} | {"profile": "ane-fp16+cpu-fp32", "compute_units": "privateANE+CPU"} | PASS |

## 2. 真实服务正例逐项结果（输入、预期、实际；官方参考余弦）

### BF16 + official companions（门限 ≥0.999）

| 模态/路径 | 用例 | 输入 | 预期 tokens | 实际 tokens | L2 / 官方余弦 / max_abs | path==data URI | 门限 | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| image | image-square-only | {'image': 'square_gradient_96x96.png'} | 70 | 70 | 1.000225072 / 0.999953324 / 0.00106468 | True | 0.999 | PASS |
| image | image-wide-text-appended | {'image': 'wide_landscape_640x240.jpg', 'text': 'a wide mountain lake at sunrise with warm orange sky'} | 177 | 177 | 0.999842831 / 0.999445258 / 0.00356343 | None | 0.999 | PASS |
| image | image-portrait-array-first | [{'image': 'portrait_shapes_180x480.webp'}, {'text': 'a tall portrait of geometric shapes'}] | 102 | 102 | 1.000225998 / 0.999915978 / 0.00142317 | None | 0.999 | PASS |
| image | image-asymmetric-explicit-middle | {'text': 'left side <\|image\|> right side', 'image': 'asymmetric_333x197.webp'} | 88 | 88 | 1.000081832 / 0.999803763 / 0.00267168 | None | 0.999 | PASS |
| image | image-large-text-appended | {'image': 'large_wide_1024x448.png', 'text': 'a large synthetic scene with a blue circle and yellow stripes'} | 466 | 466 | 1.000381801 / 0.999837476 / 0.00233983 | None | 0.999 | PASS |
| audio | audio-tone-short-only | {'audio': 'tone440_0.8s.wav'} | 162 | 162 | 0.999903761 / 0.999588027 / 0.00322709 | True | 0.999 | PASS |
| audio | audio-speech-only | {'audio': 'speech.wav'} | 162 | 162 | 0.999823930 / 0.999883184 / 0.00145828 | None | 0.999 | PASS |
| audio | audio-text-then-appended | {'audio': 'chord_1.6s.wav', 'text': 'a two-note synthetic chord'} | 168 | 168 | 0.999758927 / 0.999457983 / 0.00344551 | None | 0.999 | PASS |
| audio | audio-array-first-then-text | [{'audio': 'speech.wav'}, {'text': 'a short spoken passage'}] | 166 | 166 | 1.000031680 / 0.999585084 / 0.00300706 | None | 0.999 | PASS |
| audio | audio-explicit-middle | {'text': 'before the tone <\|audio\|> after the tone', 'audio': 'tone440_0.8s.wav'} | 169 | 169 | 1.000261679 / 0.999503656 / 0.00381051 | None | 0.999 | PASS |
| audio | audio-boundary-exact-5s | {'audio': 'boundary_5.0s.wav'} | 162 | 162 | 1.000084039 / 0.999766578 / 0.00224235 | None | 0.999 | PASS |
| audio | audio-boundary-5.2s | {'audio': 'boundary_5.2s.wav'} | 168 | 168 | 1.000017429 / 0.999773033 / 0.00234149 | None | 0.999 | PASS |
| audio | audio-boundary-10.2s | {'audio': 'boundary_10.2s.wav'} | 175 | 175 | 1.000099603 / 0.999927814 / 0.00136515 | None | 0.999 | PASS |
| audio | audio-long-30.2s-two-chunks | {'audio': 'long_30.2s.wav'} | 353 | 353 | 0.999441494 / 0.999945631 / 0.00146473 | None | 0.999 | PASS |
| interleave | interleave-image-text-audio | before <\|image\|> between <\|audio\|> after | 226 | 226 | 0.999959535 / 0.999757692 / 0.00331638 | True | 0.999 | PASS |
| interleave | interleave-audio-text-image | before <\|audio\|> between <\|image\|> after | 226 | 226 | 1.000085603 / 0.999711497 / 0.00235911 | None | 0.999 | PASS |
| interleave | interleave-multi-ab | start <\|image\|> middle one <\|audio\|> middle two <\|image\|> middle three <\|audio\|> finish | 545 | 545 | 1.000008742 / 0.999752253 / 0.00227691 | None | 0.999 | PASS |
| interleave | interleave-multi-swap-images | start <\|image\|> middle one <\|audio\|> middle two <\|image\|> middle three <\|audio\|> finish | 545 | 545 | 1.000073843 / 0.999812339 / 0.00208844 | None | 0.999 | PASS |
| interleave | interleave-multi-swap-audios | start <\|image\|> middle one <\|audio\|> middle two <\|image\|> middle three <\|audio\|> finish | 545 | 545 | 1.000037939 / 0.999728178 / 0.00320546 | None | 0.999 | PASS |
| interleave | interleave-two-images | left <\|image\|> middle <\|image\|> right | 236 | 236 | 1.000232319 / 0.999623172 / 0.00285646 | None | 0.999 | PASS |
| interleave | interleave-two-audios-standalone | begin <\|audio\|> between <\|audio\|> end | 324 | 324 | 0.999903845 / 0.999646951 / 0.00335861 | None | 0.999 | PASS |

| 视频用例 | 源文件 | use_audio_in_video=true（音轨联合） | false/省略（仅画面） | 联合 vs 仅画面余弦 | 显式 false 与省略逐字节一致 | 判定 |
| --- | --- | --- | --- | --- | --- | --- |
| video-motion-tone-joint-only | video_motion_tone_2s.mov | tokens=168/168 cos=0.999670049 | tokens=18/18 cos=0.999856496 | 0.474329 | True | PASS |
| video-motion-tone-joint-array-text-first | video_motion_tone_2s.mov | tokens=175/175 cos=0.999694495 | tokens=25/25 cos=0.999728134 | 0.768813 | n/a | PASS |
| video-chord-gradient-joint-text-mp4 | video_chord_gradient_4s.mp4 | tokens=188/188 cos=0.999414654 | tokens=38/38 cos=0.999674461 | 0.692902 | n/a | PASS |
| video-resize-odd-joint-explicit-middle | video_resize_odd_3s.mov | tokens=195/195 cos=0.999713505 | tokens=45/45 cos=0.999579410 | 0.833998 | n/a | PASS |
| video-long-overflow-joint-array | video_long_66f_64x64.mp4 | tokens=872/872 cos=0.999723923 | tokens=422/422 cos=0.999690174 | 0.749411 | n/a | PASS |

| MRL 维度 | tokens | L2 范数 | 官方前 d 维重归一化余弦 | dimensions 字段一致 | 1024 与默认响应一致 | 判定 |
| --- | --- | --- | --- | --- | --- | --- |
| 64 | 226 | 0.999561236 | 0.999890897 | True | n/a | PASS |
| 128 | 226 | 0.999482295 | 0.999851842 | True | n/a | PASS |
| 256 | 226 | 0.999894074 | 0.999804691 | True | n/a | PASS |
| 512 | 226 | 1.000044714 | 0.999779226 | True | n/a | PASS |
| 1024 | 226 | 0.999959535 | 0.999757692 | True | True | PASS |

- messages `single-group-image+text+audio`：预期 byte-identical to flat ordered-parts interleave-image-text-audio；实际 {"http_status": 200, "byte_identical": true}；PASS。
- messages `nested-batch-interleave+text+swapped`：预期 3 indexed vectors, each cosine>=gate vs own reference, summed tokens；实际 {"http_status": 200, "cosines": [0.9997576915190326, 0.999879743036638, 0.9997114974867233], "prompt_tokens": 461, "expected_tokens": 461}；PASS。
- 批次 `mixed-batch-text+image+audio`：预期 3 indexed vectors in input order; image/audio match refs; text sample matches single text; throughput recorded；实际 {"http_status": 200, "image_audio_cosines": [0.9999533241691558, 0.9995880265470326], "usage": {"prompt_tokens": 238, "total_tokens": 238}, "text_sample_matches_single_text": true, "batch_latency_ms": {"samples": 3, "min": 2890.0999579927884, "p50": 2909.708417020738, "p95": 2923.9816295012133, "p99": 2925.250359499478, "mean": 2908.45863900419, "max": 2925.567541999044, "single_stream_effective_rps": 0.3438247278436059, "samples_per_second": 1.0314741835308177}}；PASS。

### Q6_K + official companions（门限 ≥0.995）

| 模态/路径 | 用例 | 输入 | 预期 tokens | 实际 tokens | L2 / 官方余弦 / max_abs | path==data URI | 门限 | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| image | image-square-only | {'image': 'square_gradient_96x96.png'} | 70 | 70 | 1.000074615 / 0.999672370 / 0.00305462 | True | 0.995 | PASS |
| image | image-wide-text-appended | {'image': 'wide_landscape_640x240.jpg', 'text': 'a wide mountain lake at sunrise with warm orange sky'} | 177 | 177 | 0.999719169 / 0.998715778 / 0.00582329 | None | 0.995 | PASS |
| audio | audio-tone-short-only | {'audio': 'tone440_0.8s.wav'} | 162 | 162 | 1.000106620 / 0.997396254 / 0.00775856 | True | 0.995 | PASS |
| audio | audio-boundary-5.2s | {'audio': 'boundary_5.2s.wav'} | 168 | 168 | 1.000051437 / 0.996214118 / 0.00856456 | None | 0.995 | PASS |
| audio | audio-text-then-appended | {'audio': 'chord_1.6s.wav', 'text': 'a two-note synthetic chord'} | 168 | 168 | 0.999986803 / 0.996989525 / 0.00843711 | None | 0.995 | PASS |
| interleave | interleave-image-text-audio | before <\|image\|> between <\|audio\|> after | 226 | 226 | 0.999900781 / 0.998746793 / 0.00706441 | True | 0.995 | PASS |
| interleave | interleave-audio-text-image | before <\|audio\|> between <\|image\|> after | 226 | 226 | 1.000205063 / 0.998207117 / 0.00699445 | None | 0.995 | PASS |
| interleave | interleave-multi-ab | start <\|image\|> middle one <\|audio\|> middle two <\|image\|> middle three <\|audio\|> finish | 545 | 545 | 1.000073446 / 0.998991802 / 0.00506757 | None | 0.995 | PASS |

| 视频用例 | 源文件 | use_audio_in_video=true（音轨联合） | false/省略（仅画面） | 联合 vs 仅画面余弦 | 显式 false 与省略逐字节一致 | 判定 |
| --- | --- | --- | --- | --- | --- | --- |
| video-motion-tone-joint-only | video_motion_tone_2s.mov | tokens=168/168 cos=0.997340308 | tokens=18/18 cos=0.999376854 | 0.486283 | True | PASS |
| video-chord-gradient-joint-text-mp4 | video_chord_gradient_4s.mp4 | tokens=188/188 cos=0.997464601 | tokens=38/38 cos=0.998072081 | 0.697396 | n/a | PASS |

| MRL 维度 | tokens | L2 范数 | 官方前 d 维重归一化余弦 | dimensions 字段一致 | 1024 与默认响应一致 | 判定 |
| --- | --- | --- | --- | --- | --- | --- |
| 64 | 226 | 0.999977407 | 0.999364412 | True | n/a | PASS |
| 128 | 226 | 1.000072395 | 0.999232653 | True | n/a | PASS |
| 256 | 226 | 0.999843597 | 0.998974473 | True | n/a | PASS |
| 512 | 226 | 1.000242772 | 0.998888009 | True | n/a | PASS |
| 1024 | 226 | 0.999900781 | 0.998746793 | True | True | PASS |


独立 numpy 复核（`tools/t54b_reference/compare_vectors.py`，不信任采集器指标，从原始 HTTP 响应与官方 npz 重新计算）：

| suite | key | kind | dims | finite | numpy L2 | numpy 余弦 / 门限 | tokens/预期 | path==data | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bf16 | vision:image-square-only | vision | 1024 | True | 1.00022507 | 0.999953324 / 0.999 | 70/70 | True | PASS |
| bf16 | vision:image-wide-text-appended | vision | 1024 | True | 0.99984283 | 0.999445258 / 0.999 | 177/177 | True | PASS |
| bf16 | vision:image-portrait-array-first | vision | 1024 | True | 1.00022600 | 0.999915978 / 0.999 | 102/102 | True | PASS |
| bf16 | vision:image-asymmetric-explicit-middle | vision | 1024 | True | 1.00008183 | 0.999803763 / 0.999 | 88/88 | True | PASS |
| bf16 | vision:image-large-text-appended | vision | 1024 | True | 1.00038180 | 0.999837476 / 0.999 | 466/466 | True | PASS |
| bf16 | audio:audio-tone-short-only | audio | 1024 | True | 0.99990376 | 0.999588027 / 0.999 | 162/162 | True | PASS |
| bf16 | audio:audio-speech-only | audio | 1024 | True | 0.99982393 | 0.999883184 / 0.999 | 162/162 | True | PASS |
| bf16 | audio:audio-text-then-appended | audio | 1024 | True | 0.99975893 | 0.999457983 / 0.999 | 168/168 | True | PASS |
| bf16 | audio:audio-array-first-then-text | audio | 1024 | True | 1.00003168 | 0.999585084 / 0.999 | 166/166 | True | PASS |
| bf16 | audio:audio-explicit-middle | audio | 1024 | True | 1.00026168 | 0.999503656 / 0.999 | 169/169 | True | PASS |
| bf16 | audio:audio-boundary-exact-5s | audio | 1024 | True | 1.00008404 | 0.999766578 / 0.999 | 162/162 | True | PASS |
| bf16 | audio:audio-boundary-5.2s | audio | 1024 | True | 1.00001743 | 0.999773033 / 0.999 | 168/168 | True | PASS |
| bf16 | audio:audio-boundary-10.2s | audio | 1024 | True | 1.00009960 | 0.999927814 / 0.999 | 175/175 | True | PASS |
| bf16 | audio:audio-long-30.2s-two-chunks | audio | 1024 | True | 0.99944149 | 0.999945631 / 0.999 | 353/353 | True | PASS |
| bf16 | interleave:interleave-image-text-audio | interleave | 1024 | True | 0.99995953 | 0.999757692 / 0.999 | 226/226 | True | PASS |
| bf16 | interleave:interleave-audio-text-image | interleave | 1024 | True | 1.00008560 | 0.999711497 / 0.999 | 226/226 | True | PASS |
| bf16 | interleave:interleave-multi-ab | interleave | 1024 | True | 1.00000874 | 0.999752253 / 0.999 | 545/545 | True | PASS |
| bf16 | interleave:interleave-multi-swap-images | interleave | 1024 | True | 1.00007384 | 0.999812339 / 0.999 | 545/545 | True | PASS |
| bf16 | interleave:interleave-multi-swap-audios | interleave | 1024 | True | 1.00003794 | 0.999728178 / 0.999 | 545/545 | True | PASS |
| bf16 | interleave:interleave-two-images | interleave | 1024 | True | 1.00023232 | 0.999623172 / 0.999 | 236/236 | True | PASS |
| bf16 | interleave:interleave-two-audios-standalone | interleave | 1024 | True | 0.99990385 | 0.999646951 / 0.999 | 324/324 | True | PASS |
| bf16 | video:video-motion-tone-joint-only:joint | video_joint | 1024 | True | 0.99961103 | 0.999670049 / 0.999 | 168/168 | True | PASS |
| bf16 | video:video-motion-tone-joint-only:visual | video_visual | 1024 | True | 1.00000937 | 0.999856496 / 0.999 | 18/18 | True | PASS |
| bf16 | video:video-motion-tone-joint-array-text-first:joint | video_joint | 1024 | True | 0.99898542 | 0.999694495 / 0.999 | 175/175 | True | PASS |
| bf16 | video:video-motion-tone-joint-array-text-first:visual | video_visual | 1024 | True | 0.99977653 | 0.999728134 / 0.999 | 25/25 | True | PASS |
| bf16 | video:video-chord-gradient-joint-text-mp4:joint | video_joint | 1024 | True | 0.99995029 | 0.999414654 / 0.999 | 188/188 | True | PASS |
| bf16 | video:video-chord-gradient-joint-text-mp4:visual | video_visual | 1024 | True | 0.99984503 | 0.999674461 / 0.999 | 38/38 | True | PASS |
| bf16 | video:video-resize-odd-joint-explicit-middle:joint | video_joint | 1024 | True | 1.00014036 | 0.999713505 / 0.999 | 195/195 | True | PASS |
| bf16 | video:video-resize-odd-joint-explicit-middle:visual | video_visual | 1024 | True | 1.00029422 | 0.999579410 / 0.999 | 45/45 | True | PASS |
| bf16 | video:video-long-overflow-joint-array:joint | video_joint | 1024 | True | 1.00011029 | 0.999723923 / 0.999 | 872/872 | True | PASS |
| bf16 | video:video-long-overflow-joint-array:visual | video_visual | 1024 | True | 0.99973529 | 0.999690174 / 0.999 | 422/422 | True | PASS |
| bf16 | mrl:interleave-image-text-audio:64 | mrl | 64 | True | 0.99956124 | 0.999890897 / 0.999 | 226/226 | True | PASS |
| bf16 | mrl:interleave-image-text-audio:128 | mrl | 128 | True | 0.99948230 | 0.999851842 / 0.999 | 226/226 | True | PASS |
| bf16 | mrl:interleave-image-text-audio:256 | mrl | 256 | True | 0.99989407 | 0.999804691 / 0.999 | 226/226 | True | PASS |
| bf16 | mrl:interleave-image-text-audio:512 | mrl | 512 | True | 1.00004471 | 0.999779226 / 0.999 | 226/226 | True | PASS |
| bf16 | mrl:interleave-image-text-audio:1024 | mrl | 1024 | True | 0.99995953 | 0.999757692 / 0.999 | 226/226 | True | PASS |
| q6k | vision:image-square-only | vision | 1024 | True | 1.00007461 | 0.999672370 / 0.995 | 70/70 | True | PASS |
| q6k | vision:image-wide-text-appended | vision | 1024 | True | 0.99971917 | 0.998715778 / 0.995 | 177/177 | True | PASS |
| q6k | audio:audio-tone-short-only | audio | 1024 | True | 1.00010662 | 0.997396254 / 0.995 | 162/162 | True | PASS |
| q6k | audio:audio-boundary-5.2s | audio | 1024 | True | 1.00005144 | 0.996214118 / 0.995 | 168/168 | True | PASS |
| q6k | audio:audio-text-then-appended | audio | 1024 | True | 0.99998680 | 0.996989525 / 0.995 | 168/168 | True | PASS |
| q6k | interleave:interleave-image-text-audio | interleave | 1024 | True | 0.99990078 | 0.998746793 / 0.995 | 226/226 | True | PASS |
| q6k | interleave:interleave-audio-text-image | interleave | 1024 | True | 1.00020506 | 0.998207117 / 0.995 | 226/226 | True | PASS |
| q6k | interleave:interleave-multi-ab | interleave | 1024 | True | 1.00007345 | 0.998991802 / 0.995 | 545/545 | True | PASS |
| q6k | video:video-motion-tone-joint-only:joint | video_joint | 1024 | True | 0.99980703 | 0.997340308 / 0.995 | 168/168 | True | PASS |
| q6k | video:video-motion-tone-joint-only:visual | video_visual | 1024 | True | 1.00027099 | 0.999376854 / 0.995 | 18/18 | True | PASS |
| q6k | video:video-chord-gradient-joint-text-mp4:joint | video_joint | 1024 | True | 0.99990786 | 0.997464601 / 0.995 | 188/188 | True | PASS |
| q6k | video:video-chord-gradient-joint-text-mp4:visual | video_visual | 1024 | True | 1.00005291 | 0.998072081 / 0.995 | 38/38 | True | PASS |
| q6k | mrl:interleave-image-text-audio:64 | mrl | 64 | True | 0.99997741 | 0.999364412 / 0.995 | 226/226 | True | PASS |
| q6k | mrl:interleave-image-text-audio:128 | mrl | 128 | True | 1.00007240 | 0.999232653 / 0.995 | 226/226 | True | PASS |
| q6k | mrl:interleave-image-text-audio:256 | mrl | 256 | True | 0.99984360 | 0.998974473 / 0.995 | 226/226 | True | PASS |
| q6k | mrl:interleave-image-text-audio:512 | mrl | 512 | True | 1.00024277 | 0.998888009 / 0.995 | 226/226 | True | PASS |
| q6k | mrl:interleave-image-text-audio:1024 | mrl | 1024 | True | 0.99990078 | 0.998746793 / 0.995 | 226/226 | True | PASS |

| 视频音轨开关（numpy） | suite | 用例 | joint vs visual 余弦 | 响应不同 | 判定 |
| --- | --- | --- | --- | --- | --- |
| 1 | bf16 | video-chord-gradient-joint-text-mp4 | 0.692902 | True | PASS |
| 2 | bf16 | video-long-overflow-joint-array | 0.749411 | True | PASS |
| 3 | bf16 | video-motion-tone-joint-array-text-first | 0.768813 | True | PASS |
| 4 | bf16 | video-motion-tone-joint-only | 0.474329 | True | PASS |
| 5 | bf16 | video-resize-odd-joint-explicit-middle | 0.833998 | True | PASS |
| 6 | q6k | video-chord-gradient-joint-text-mp4 | 0.697396 | True | PASS |
| 7 | q6k | video-motion-tone-joint-only | 0.486283 | True | PASS |

| 额外 numpy 断言 | 结果 | 详情 |
| --- | --- | --- |
| warm_audio_byte_identical_to_cold | PASS |  |
| messages_single_group_matches_flat_interleave | PASS |  |
| nested_messages_batch_three_vectors | PASS | [0.9997576915190326, 0.999879743036638, 0.9997114974867233] |
| mixed_batch_image_audio_vectors | PASS | img=0.9999533241691558 aud=0.9995880265470326 |

### 延迟样本、单流有效吞吐与峰值内存（真实 HTTP 客户端墙钟）

| 用例 | 样本 | min ms | p50 ms | p95 ms | p99 ms | 均值 ms | max ms | 单流有效吞吐 req/s | 首请求墙钟 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| image-square-only | 3 | 319.8 | 320.49 | 322.52 | 322.70 | 321.0 | 322.7 | 3.115 | 325.6 |
| audio-tone-short-only | 3 | 2521.9 | 2536.18 | 2548.54 | 2549.64 | 2536.0 | 2549.9 | 0.394 | 2545.3 |
| audio-boundary-5.2s | 3 | 2551.6 | 2561.82 | 2568.99 | 2569.63 | 2561.1 | 2569.8 | 0.390 | 2550.3 |
| interleave-image-text-audio | 3 | 2826.1 | 2836.93 | 2849.40 | 2850.51 | 2838.0 | 2850.8 | 0.352 | 2807.6 |
| interleave-multi-ab | 3 | 6137.3 | 6145.93 | 6156.81 | 6157.78 | 6147.1 | 6158.0 | 0.163 | 6167.3 |
| video-motion-tone-joint-only:joint | 3 | 2601.1 | 2622.88 | 2636.49 | 2637.70 | 2620.7 | 2638.0 | 0.382 | 2732.0 |
| video-motion-tone-joint-only:visual | 3 | 113.7 | 124.61 | 129.29 | 129.70 | 122.7 | 129.8 | 8.149 | 119.9 |
| video-chord-gradient-joint-text-mp4:joint | 3 | 2665.4 | 2691.57 | 2705.30 | 2706.51 | 2687.9 | 2706.8 | 0.372 | 2656.8 |

- 批量有效吞吐（`mixed-batch-text+image+audio`，3 样本/批，3 样本）：mean=2908.5 ms，p50=2909.7 ms，p95=2924.0 ms，有效吞吐=1.031 samples/s。
- 冷启动准备时间（BF16 双配套）：weight_prepare_ms=1760.3，ane_compile_ms=3298.6，ane_load_ms=578.6，total_prepare_ms=8021.6，peak_rss_mb=2305.2；vision load_ms=231.2，audio load_ms=172.6。

## 3. 缺塔矩阵（真实 /props、/v1/models 与对应 501，无部分向量）

### 仅文本（无任何配套）

- 能力审计：all_passed=True（19/19）；modalities=['text']；modality_towers={"text": {"available": true, "loaded": true, "state": "loaded"}, "vision": {"available": false, "loaded": false, "state": "unavailable"}, "audio": {"available": false, "loaded": false, "state": "unavailable"}}；文本向量与双配套一致且签名隔离=True；exit=0。

| 请求 | 输入 | 预期 HTTP | 实际 HTTP | 实际说明 | 判定 |
| --- | --- | --- | --- | --- | --- |
| text | {"input": "hello"} | 200 | 200 | cos=None dims=1024 vec_eq_dual_iso_sig=None | PASS |
| image-square-only | {"input": {"image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54b-omni-gguf-companion-combo/tools/wemm_vision_reference/images/ | 501 | 501 | {"error":"image input is not available: this WeMM instance has no vision tower loaded (no model.visual.* weights or --mmproj vision resource); text-only serving remains available"} | PASS |
| audio-tone-short-only | {"input": {"audio": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54b-omni-gguf-companion-combo/tools/wemm_audio_reference/audio/to | 501 | 501 | {"error":"audio input is not available: no WeMM audio tower is loaded (a WeMM safetensors model directory is missing model.audio.* weights, or a WeMM GGUF text pack was started without -mm/--mmproj <audio.gguf> or --audio-mmproj <audio.gguf>); other modalities | PASS |
| interleave-image-text-audio | {"input": [{"text": "before"}, {"image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54b-omni-gguf-companion-combo/tools/wemm_vis | 501 | 501 | {"error":"image input is not available: this WeMM model directory has no vision weights (model.visual.* tensors); text-only serving remains available"} | PASS |
| video-visual-only | {"input": {"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54b-omni-gguf-companion-combo/tools/wemm_video_audio_reference/vi | 501 | 501 | {"error":"video input is not available: this WeMM instance has no vision tower loaded (no model.visual.* weights or --mmproj vision resource); text-only serving remains available"} | PASS |
| video-use-audio-in-video-true | {"input": {"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54b-omni-gguf-companion-combo/tools/wemm_video_audio_reference/vi | 501 | 501 | {"error":"video input is not available: this WeMM model directory has no vision weights (model.visual.* tensors); use_audio_in_video=true requires both vision and audio towers"} | PASS |

- 拒绝后恢复：可用文本与可用模态请求均 HTTP 200 且与拒绝前/双配套挂载逐字节一致=True。

### 仅视觉（-mm vision）

- 能力审计：all_passed=True（32/32）；modalities=['text', 'image', 'video']；modality_towers={"text": {"available": true, "loaded": true, "state": "loaded"}, "vision": {"available": true, "loaded": true, "state": "loaded"}, "audio": {"available": false, "loaded": false, "state": "unavailable"}}；文本向量与双配套一致且签名隔离=True；exit=0。

| 请求 | 输入 | 预期 HTTP | 实际 HTTP | 实际说明 | 判定 |
| --- | --- | --- | --- | --- | --- |
| text | {"input": "hello"} | 200 | 200 | cos=None dims=1024 vec_eq_dual_iso_sig=None | PASS |
| image-square-only | {"input": {"image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54b-omni-gguf-companion-combo/tools/wemm_vision_reference/images/ | 200 | 200 | cos=0.9999533241691558 dims=1024 vec_eq_dual_iso_sig=True | PASS |
| audio-tone-short-only | {"input": {"audio": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54b-omni-gguf-companion-combo/tools/wemm_audio_reference/audio/to | 501 | 501 | {"error":"audio input is not available: no WeMM audio tower is loaded (a WeMM safetensors model directory is missing model.audio.* weights, or a WeMM GGUF text pack was started without -mm/--mmproj <audio.gguf> or --audio-mmproj <audio.gguf>); other modalities | PASS |
| interleave-image-text-audio | {"input": [{"text": "before"}, {"image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54b-omni-gguf-companion-combo/tools/wemm_vis | 501 | 501 | {"error":"audio input is not available: this WeMM model directory has no audio tower weights (model.audio.* tensors); other modalities remain available"} | PASS |
| video-visual-only | {"input": {"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54b-omni-gguf-companion-combo/tools/wemm_video_audio_reference/vi | 200 | 200 | cos=0.9998564955221451 dims=1024 vec_eq_dual_iso_sig=True | PASS |
| video-use-audio-in-video-true | {"input": {"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54b-omni-gguf-companion-combo/tools/wemm_video_audio_reference/vi | 501 | 501 | {"error":"video audio track input is not available: this WeMM model directory has no audio tower weights (model.audio.* tensors); use_audio_in_video=true requires both vision and audio towers; other modalities remain available"} | PASS |

- 拒绝后恢复：可用文本与可用模态请求均 HTTP 200 且与拒绝前/双配套挂载逐字节一致=True。

### 仅音频（--audio-mmproj audio 单独传入）

- 能力审计：all_passed=True（36/36）；modalities=['text', 'audio']；modality_towers={"text": {"available": true, "loaded": true, "state": "loaded"}, "vision": {"available": false, "loaded": false, "state": "unavailable"}, "audio": {"available": true, "loaded": true, "state": "loaded"}}；文本向量与双配套一致且签名隔离=True；exit=0。

| 请求 | 输入 | 预期 HTTP | 实际 HTTP | 实际说明 | 判定 |
| --- | --- | --- | --- | --- | --- |
| text | {"input": "hello"} | 200 | 200 | cos=None dims=1024 vec_eq_dual_iso_sig=None | PASS |
| image-square-only | {"input": {"image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54b-omni-gguf-companion-combo/tools/wemm_vision_reference/images/ | 501 | 501 | {"error":"image input is not available: this WeMM instance has no vision tower loaded (no model.visual.* weights or --mmproj vision resource); text-only serving remains available"} | PASS |
| audio-tone-short-only | {"input": {"audio": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54b-omni-gguf-companion-combo/tools/wemm_audio_reference/audio/to | 200 | 200 | cos=0.9995880265470326 dims=1024 vec_eq_dual_iso_sig=True | PASS |
| interleave-image-text-audio | {"input": [{"text": "before"}, {"image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54b-omni-gguf-companion-combo/tools/wemm_vis | 501 | 501 | {"error":"image input is not available: this WeMM model directory has no vision weights (model.visual.* tensors); text-only serving remains available"} | PASS |
| video-visual-only | {"input": {"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54b-omni-gguf-companion-combo/tools/wemm_video_audio_reference/vi | 501 | 501 | {"error":"video input is not available: this WeMM instance has no vision tower loaded (no model.visual.* weights or --mmproj vision resource); text-only serving remains available"} | PASS |
| video-use-audio-in-video-true | {"input": {"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54b-omni-gguf-companion-combo/tools/wemm_video_audio_reference/vi | 501 | 501 | {"error":"video input is not available: this WeMM model directory has no vision weights (model.visual.* tensors); use_audio_in_video=true requires both vision and audio towers"} | PASS |

- 拒绝后恢复：可用文本与可用模态请求均 HTTP 200 且与拒绝前/双配套挂载逐字节一致=True。

## 4. CLI 配套资源挂载拒绝（真实引擎进程，退出即验证不进入 ANE）

| 场景 | 命令 | 预期 | 实际输出（尾部） | 判定 |
| --- | --- | --- | --- | --- |
| duplicate-audio-mmproj-option | ./build/ghost-ane-embed --pack-only -m /Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf --audio-mmproj /Volumes/外挂/cache/wemm-gguf-audio/audio.gguf --audio-mmproj /Volumes/外挂/cache/wemm-gguf-audio/audio.gguf --cache-dir /Volumes/外挂/cache/ghostane-t54b-cache/evidence-work/rejections-20261219T072814Z/cache | {"exit_code": 2, "stderr_contains": ["--audio-mmproj", "cannot be given more than once"]} | exit=2，6.9 ms ghost-ane-embed: option '--audio-mmproj' cannot be given more than once Try 'ghost-ane-embed --help' for more information.  | PASS |
| duplicate-mmproj-option-unchanged | ./build/ghost-ane-embed --pack-only -m /Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf -mm /Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf -mm /Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf --cache-dir /Volumes/外挂/cache/ghostane-t54b-cache/evidence-work/rejections-20261219T072814Z/cache | {"exit_code": 2, "stderr_contains": ["--mmproj", "cannot be given more than once"]} | exit=2，6.8 ms ghost-ane-embed: option '--mmproj' cannot be given more than once Try 'ghost-ane-embed --help' for more information.  | PASS |
| audio-mmproj-without-model | ./build/ghost-ane-embed --audio-mmproj /Volumes/外挂/cache/wemm-gguf-audio/audio.gguf | {"exit_code": 2, "stderr_contains": ["--audio-mmproj", "requires", "-m"]} | exit=2，6.2 ms ghost-ane-embed: option '--audio-mmproj' requires '-m' / '--model' naming a WeMM GGUF text pack Try 'ghost-ane-embed --help' for more information.  | PASS |
| audio-mmproj-with-self-check | ./build/ghost-ane-embed --self-check -m /Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf --audio-mmproj /Volumes/外挂/cache/wemm-gguf-audio/audio.gguf | {"exit_code": 2, "stderr_contains": ["--audio-mmproj", "serving mode"]} | exit=2，6.3 ms ghost-ane-embed: option '--audio-mmproj' is only valid in serving mode Try 'ghost-ane-embed --help' for more information.  | PASS |
| vision-as-audio-mmproj-kind-mismatch | ./build/ghost-ane-embed --pack-only -m /Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf -mm /Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf --audio-mmproj /Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf --cache-dir /Volumes/外挂/cache/ghostane-t54b-cache/evidence-work/rejections-20261219T072814Z/cache | {"exit_code": 1, "stderr_contains": ["WeMM GGUF audio mmproj", "expected a WeMM audio GGUF projection resource", "vision clip mmproj"]} | exit=1，130.1 ms ot: /Volumes/外挂/cache/ghostane-t54b-cache/evidence-work/rejections-20261219T072814Z/cache (source=cli:--cache-dir) ghost-ane-embed: pack-only failed: WeMM GGUF audio mmproj '/Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf' rejected: expected a WeMM audio GGUF projection resource (general.architecture=wemm_audio), but this file is a vision clip mmproj (general.architecture=clip); pass vision resources via -mm/--mmproj  | PASS |
| audio-as-both-companions-duplicate-audio | ./build/ghost-ane-embed --pack-only -m /Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf -mm /Volumes/外挂/cache/wemm-gguf-audio/audio.gguf --audio-mmproj /Volumes/外挂/cache/wemm-gguf-audio/audio.gguf --cache-dir /Volumes/外挂/cache/ghostane-t54b-cache/evidence-work/rejections-20261219T072814Z/cache | {"exit_code": 1, "stderr_contains": ["both -mm/--mmproj", "--audio-mmproj", "name WeMM audio GGUF projection resources", "pass the vision clip mmproj"]} | exit=1，133.7 ms s-20261219T072814Z/cache (source=cli:--cache-dir) ghost-ane-embed: pack-only failed: WeMM GGUF companion resources rejected: both -mm/--mmproj '/Volumes/外挂/cache/wemm-gguf-audio/audio.gguf' and --audio-mmproj '/Volumes/外挂/cache/wemm-gguf-audio/audio.gguf' name WeMM audio GGUF projection resources (general.architecture=wemm_audio); pass the vision clip mmproj via -mm/--mmproj and the audio resource via --audio-mmproj  | PASS |
| vision-with-missing-audio-mmproj | ./build/ghost-ane-embed --pack-only -m /Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf -mm /Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf --audio-mmproj /Volumes/外挂/cache/ghostane-t54b-cache/evidence-work/rejections-20261219T072814Z/missing-audio.gguf --cache-dir /Volumes/外挂/cache/ghostane-t54b-cache/evidence-work/rejections-20261219T072814Z/cache | {"exit_code": 1, "stderr_contains": ["WeMM GGUF audio mmproj", "missing-audio.gguf", "cannot open"]} | exit=1，129.9 ms e-work/rejections-20261219T072814Z/cache (source=cli:--cache-dir) ghost-ane-embed: pack-only failed: WeMM GGUF audio mmproj '/Volumes/外挂/cache/ghostane-t54b-cache/evidence-work/rejections-20261219T072814Z/missing-audio.gguf' rejected: WeMM GGUF vision mmproj rejected: cannot open model file '/Volumes/外挂/cache/ghostane-t54b-cache/evidence-work/rejections-20261219T072814Z/missing-audio.gguf': No such file or directory  | PASS |
| vision-with-non-gguf-audio-mmproj | ./build/ghost-ane-embed --pack-only -m /Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf -mm /Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf --audio-mmproj /Volumes/外挂/cache/ghostane-t54b-cache/evidence-work/rejections-20261219T072814Z/not-gguf.bin --cache-dir /Volumes/外挂/cache/ghostane-t54b-cache/evidence-work/rejections-20261219T072814Z/cache | {"exit_code": 1, "stderr_contains": ["WeMM GGUF audio mmproj", "not a GGUF", "bad magic"]} | exit=1，134.6 ms che/ghostane-t54b-cache/evidence-work/rejections-20261219T072814Z/cache (source=cli:--cache-dir) ghost-ane-embed: pack-only failed: WeMM GGUF audio mmproj '/Volumes/外挂/cache/ghostane-t54b-cache/evidence-work/rejections-20261219T072814Z/not-gguf.bin' rejected: WeMM GGUF vision mmproj rejected: '/Volumes/外挂/cache/ghostane-t54b-cache/evidence-work/rejections-20261219T072814Z/not-gguf.bin' is not a GGUF file (bad magic)  | PASS |
| vision-with-truncated-audio-mmproj | ./build/ghost-ane-embed --pack-only -m /Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf -mm /Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf --audio-mmproj /Volumes/外挂/cache/ghostane-t54b-cache/evidence-work/rejections-20261219T072814Z/truncated-audio.gguf --cache-dir /Volumes/外挂/cache/ghostane-t54b-cache/evidence-work/rejections-20261219T072814Z/cache | {"exit_code": 1, "stderr_contains": ["WeMM GGUF audio mmproj", "GGUF tensor", "exceeds file size"]} | exit=1，127.9 ms source=cli:--cache-dir) ghost-ane-embed: pack-only failed: WeMM GGUF audio mmproj '/Volumes/外挂/cache/ghostane-t54b-cache/evidence-work/rejections-20261219T072814Z/truncated-audio.gguf' rejected: WeMM audio GGUF resource rejected: '/Volumes/外挂/cache/ghostane-t54b-cache/evidence-work/rejections-20261219T072814Z/truncated-audio.gguf': GGUF tensor 'a.audio_proj.weight' data range [23456, 1596320) exceeds file size 65536  | PASS |
| vision-with-wrong-architecture-audio-mmproj | ./build/ghost-ane-embed --pack-only -m /Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf -mm /Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf --audio-mmproj /Volumes/外挂/cache/ghostane-t54b-cache/evidence-work/rejections-20261219T072814Z/wrong-arch-audio.gguf --cache-dir /Volumes/外挂/cache/ghostane-t54b-cache/evidence-work/rejections-20261219T072814Z/cache | {"exit_code": 1, "stderr_contains": ["unsupported WeMM audio GGUF architecture", "general.architecture='clip_audio'"]} | exit=1，122.9 ms ed WeMM GGUF vision mmproj: general.architecture='clip_audio' (expected 'clip'); WeMM audio GGUF resource '/Volumes/外挂/cache/ghostane-t54b-cache/evidence-work/rejections-20261219T072814Z/wrong-arch-audio.gguf' rejected: unsupported WeMM audio GGUF architecture: general.architecture='clip_audio' (expected 'wemm_audio' for an audio projection resource; vision mmproj/other GGUF packs are rejected by the audio importer)  | PASS |
| vision-with-wrong-protocol-audio-mmproj | ./build/ghost-ane-embed --pack-only -m /Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf -mm /Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf --audio-mmproj /Volumes/外挂/cache/ghostane-t54b-cache/evidence-work/rejections-20261219T072814Z/wrong-protocol-audio.gguf --cache-dir /Volumes/外挂/cache/ghostane-t54b-cache/evidence-work/rejections-20261219T072814Z/cache | {"exit_code": 1, "stderr_contains": ["unsupported WeMM audio GGUF protocol", "wemm_embedding_whisper30_qformer_v2"]} | exit=1，116.7 ms  audio mmproj '/Volumes/外挂/cache/ghostane-t54b-cache/evidence-work/rejections-20261219T072814Z/wrong-protocol-audio.gguf' rejected: WeMM audio GGUF resource '/Volumes/外挂/cache/ghostane-t54b-cache/evidence-work/rejections-20261219T072814Z/wrong-protocol-audio.gguf' rejected: unsupported WeMM audio GGUF protocol: wemm.audio.protocol='wemm_embedding_whisper30_qformer_v2' (expected 'wemm_embedding_whisper30_qformer_v1')  | PASS |
| language-pack-as-audio-mmproj | ./build/ghost-ane-embed --pack-only -m /Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf -mm /Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf --audio-mmproj /Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf --cache-dir /Volumes/外挂/cache/ghostane-t54b-cache/evidence-work/rejections-20261219T072814Z/cache | {"exit_code": 1, "stderr_contains": ["WeMM GGUF audio mmproj", "general.architecture", "expected 'wemm_audio'"]} | exit=1，197.9 ms guf/generated/language-BF16.gguf' rejected: unsupported WeMM GGUF vision mmproj: general.architecture='qwen35' (expected 'clip'); WeMM audio GGUF resource '/Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf' rejected: unsupported WeMM audio GGUF architecture: general.architecture='qwen35' (expected 'wemm_audio' for an audio projection resource; vision mmproj/other GGUF packs are rejected by the audio importer)  | PASS |
| language-pack-as-vision-mmproj-with-valid-audio | ./build/ghost-ane-embed --pack-only -m /Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf -mm /Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf --audio-mmproj /Volumes/外挂/cache/wemm-gguf-audio/audio.gguf --cache-dir /Volumes/外挂/cache/ghostane-t54b-cache/evidence-work/rejections-20261219T072814Z/cache | {"exit_code": 1, "stderr_contains": ["WeMM GGUF mmproj", "general.architecture", "expected 'clip'"]} | exit=1，197.5 ms guf/generated/language-BF16.gguf' rejected: unsupported WeMM GGUF vision mmproj: general.architecture='qwen35' (expected 'clip'); WeMM audio GGUF resource '/Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf' rejected: unsupported WeMM audio GGUF architecture: general.architecture='qwen35' (expected 'wemm_audio' for an audio projection resource; vision mmproj/other GGUF packs are rejected by the audio importer)  | PASS |
| audio-mmproj-with-safetensors-directory | ./build/ghost-ane-embed -m /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official --audio-mmproj /Volumes/外挂/cache/wemm-gguf-audio/audio.gguf | {"exit_code": 1, "stderr_contains": ["--audio-mmproj", "only supported for WeMM GGUF text packs"]} | exit=1，7.1 ms ghost-ane-embed: option '--audio-mmproj' is only supported for WeMM GGUF text packs  | PASS |

## 5. 双配套请求侧拒绝与恢复

| 场景 | 请求 | 预期 | 实际 HTTP/错误体 | 判定 |
| --- | --- | --- | --- | --- |
| remote-http-image | {"input": {"image": "http://example.com/a.png"}} | {"http_status": 400, "body_contains": ["remote", "never downloads"], "no_data": true} | {"http_status": 400, "body": "{\"error\":\"remote image URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local image file path or data:image/...;base64,... URI\"}"} | PASS |
| remote-https-audio | {"input": {"audio": "https://example.com/a.wav"}} | {"http_status": 400, "body_contains": ["remote", "never downloads"], "no_data": true} | {"http_status": 400, "body": "{\"error\":\"remote audio URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local audio file path or data:audio/...;base64,... URI\"}"} | PASS |
| remote-http-video | {"input": {"video": "http://example.com/a.mp4", "use_audio_in_video": true}} | {"http_status": 400, "body_contains": ["remote", "never downloads"], "no_data": true} | {"http_status": 400, "body": "{\"error\":\"remote video URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local video file path or data:video/...;base64,... URI\"}"} | PASS |
| missing-local-image | {"input": {"image": "/definitely/missing/t54b.png"}} | {"http_status": 400, "body_contains": ["not found"], "no_data": true} | {"http_status": 400, "body": "{\"error\":\"image input rejected: image file not found or is not a regular file: '/definitely/missing/t54b.png'\"}"} | PASS |
| corrupt-local-audio | {"input": {"audio": "/Volumes/外挂/cache/ghostane-t54b-cache/evidence-work/corrupt_audio.wav"}} | {"http_status": 400, "body_contains": ["audio input rejected"], "no_data": true} | {"http_status": 400, "body": "{\"error\":\"audio input rejected: audio decode rejected: cannot open media (ExtAudioFileOpen failed (AudioToolbox OSStatus 1954115647))\"}"} | PASS |
| corrupt-local-video-with-audio-track | {"input": {"video": "/Volumes/外挂/cache/ghostane-t54b-cache/evidence-work/corrupt_video.mp4", "use_audio_in_video": true}} | {"http_status": 400, "body_contains": ["use_audio_in_video"], "no_data": true} | {"http_status": 400, "body": "{\"error\":\"video input rejected for use_audio_in_video=true: joint video-audio file: video file has no decodable audio track (cannot open media: ExtAudioFileOpen failed (AudioToolbox OSStatus 1954115647)) (use_audio_in_video=true requires one video track and one audio track)\"}"} | PASS |
| video-without-audio-track-use-audio-true | {"input": {"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54b-omni-gguf-companion-combo/tools/wemm_video_audio_reference/videos/video_no_audio_2s.mp4", "use_audio_in_video": true}} | {"http_status": 400, "body_contains": ["use_audio_in_video", "no decodable audio track"], "no_data": true} | {"http_status": 400, "body": "{\"error\":\"video input rejected for use_audio_in_video=true: joint video-audio file: video file has no decodable audio track (cannot open media: ExtAudioFileOpen failed (AudioToolbox OSStatus 1685348671)) (use_audio_in_video=true requires one video track and one audio track)\"}"} | PASS |
| audio-only-container-as-video | {"input": {"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54b-omni-gguf-companion-combo/tools/wemm_video_audio_reference/videos/audio_only_2s.m4a", "use_audio_in_video": true}} | {"http_status": 400, "body_contains": ["no decodable video track"], "no_data": true} | {"http_status": 400, "body": "{\"error\":\"video input rejected for use_audio_in_video=true: joint video-audio file: no decodable video track (audio-only, unsupported or corrupt video)\"}"} | PASS |
| simultaneous-video-and-separate-audio | {"input": {"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54b-omni-gguf-companion-combo/tools/wemm_video_audio_reference/videos/video_motion_tone_2s.mov", "audio": "/Volumes/外挂/Ghost2 | {"http_status": 400, "body_contains": ["separate audio", "omit 'audio'"], "no_data": true} | {"http_status": 400, "body": "{\"error\":\"simultaneous video and separate audio inputs are not supported in this build; omit 'audio' and use use_audio_in_video=true to encode the video's own audio track\"}"} | PASS |
| toggle-true-with-separate-audio | {"input": {"video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54b-omni-gguf-companion-combo/tools/wemm_video_audio_reference/videos/video_motion_tone_2s.mov", "audio": "/Volumes/外挂/Ghost2 | {"http_status": 400, "body_contains": ["use_audio_in_video", "omit"], "no_data": true} | {"http_status": 400, "body": "{\"error\":\"'use_audio_in_video': true reads the audio track from the 'video' source; omit the separate 'audio' field\"}"} | PASS |
| reversed-explicit-video-audio-pair | {"input": {"text": "<\|audio\|> over <\|video\|>", "video": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54b-omni-gguf-companion-combo/tools/wemm_video_audio_reference/videos/video_motion_tone_2 | {"http_status": 400, "body_contains": ["adjacent", "<\|video\|> <\|audio\|>"], "no_data": true} | {"http_status": 400, "body": "{\"error\":\"joint video-audio prompt requires one adjacent <\|video\|> <\|audio\|> pair in that order (found reversed or separated markers)\"}"} | PASS |

- 恢复：有效首图音文交错请求 status=200，与冷启动最初响应逐字节一致=True。
- 纯文本请求前后：status 200→200，SHA-256 eacb17e7f768189c818a9eae04d6b600771426245178c0f5e462d039f9593bdb，逐字节一致=True。

## 6. 执行设备、硬件跟踪与离线测试记录

- 启动日志设备分布：device=ane+cpu profile=ane-fp16+cpu-fp32 trunk_ane=24_layers_all_linear_mlp gdn_state_dtype=fp32 cpu_aux=gdn_recurrence_attention_softmax_rope_rmsnorm_gate_residual_embedding_lookup_pooling formal_ane_success=true weight_precision=fp16 activation_precision=fp16 weight_quantization=none activation_calibration=none activation_quant_kernels=0 ane_models=96
- 视觉塔日志：state=loaded available=yes profile=cpu-fp32 compute_units=cpu source_format=gguf-mmproj source_file=mmproj.gguf source_path=/Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf source_sha256=849e9e10dc96d2a71e71efcc0a54fc63d6926e9a11dde028e6dff126b5eda925 source_dtype=f16+f32-mmproj architecture=clip projector_type=qwen3vl_merger source_tensors=154 device_scope=vision_cpu_fp32 execution=accelerate-cblas-sgemm+scalar-fp32 blocks=12 hidden=768 out_hidden=1024 weight_tensors=153 weight_bytes_fp32=402371584 load_ms=231.2 peak_rss_mb=1882.3 modalities=[text,image,video,audio] text_trunk=device=privateANE+CPU profile=ane-fp16+cpu-fp32
- 音频塔日志：state=loaded available=yes profile=cpu-fp32 compute_units=cpu format=gguf source_dtype=f16-gguf weight_source=read-only-f16-gguf-decoded-to-cpu-fp32 resource=/Volumes/外挂/cache/wemm-gguf-audio/audio.gguf device_scope=audio_cpu_fp32 execution=accelerate-cblas-sgemm+scalar-fp32 whisper_layers=12 qformer_layers=2 hidden=768 out_hidden=1024 weight_tensors=244 weight_bytes_fp32=431389696 resource_bytes=216005024 load_ms=172.6 peak_rss_mb=2305.1 modalities=[text,image,video,audio] text_trunk=device=privateANE+CPU profile=ane-fp16+cpu-fp32
- 实际执行交叉证据：文本主干 24 层重投影/MLP 经私有 ANE 96 个常驻 kernel（日志含 `formal_ane_success=true`、`ane_layers=24`、每请求分段耗时）；视觉塔与音频塔在 CPU FP32 并由请求日志 `vision_device=cpu` / `audio_device=cpu` 与分段耗时（patch_embed/blocks/merger、conv/whisper/qformer/project）交叉证实。
- 外部 IOReg 跟踪（独立脚本精确 PID=41926，ready_ms=6717.6，modalities=['text', 'image', 'video', 'audio']，vision_source.format=gguf-mmproj，audio_resource.source_dtype=f16-gguf，请求状态=[200, 200, 200, 200, 200]，service_exit_code=0）。
- `H1xANELoadBalancer` 中 `pid 41926, ghost-ane-embed` 相关行数=96；含 ghost-ane-embed 行数=96；样例=`['  |     "IOUserClientCreator" = "pid 41926, ghost-ane-embed"', '  |     "IOUserClientCreator" = "pid 41926, ghost-ane-embed"', '  |     "IOUserClientCreator" = "pid 41926, ghost-ane-embed"', '  |     "IOUserClientCreator" = "pid 41926, ghost-ane-embed"']`；`H11ANEIn` 快照行数=23。IOReg 是整机客户端归属视图，与 96 ANE kernel 日志及请求分段耗时交叉印证文本主干实际使用私有 ANE。

### 纯 C++ 单元测试（含 CLI 配对/错配诊断与只读真实文件分类）

```text
ok   --help documents --audio-mmproj, dual vision+audio mounting and preserves existing vision/audio honesty

[companion resolver: classification, pairing and mismatch diagnostics]
ok   no companion paths -> no towers
ok   vision only via -mm
ok   audio only via -mm (legacy single-resource semantics)
ok   audio only via --audio-mmproj
ok   vision via -mm + audio via --audio-mmproj -> both towers
ok   audio.gguf passed to both -mm and --audio-mmproj rejected as duplicate audio -> WeMM GGUF companion resources rejected: both -mm/--mmproj '/Volumes/外挂/cache/wemm-gguf-audio/audio.gguf' and --audio-mmproj '/Volumes/外挂/cache/wemm-gguf-audio/audio.gguf' name WeMM audio GGUF projection resources (general.architecture=wemm_audio); pass the vision clip mmproj via -mm/--mmproj and the audio resou
ok   vision mmproj passed to --audio-mmproj rejected as kind mismatch -> WeMM GGUF audio mmproj '/Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf' rejected: expected a WeMM audio GGUF projection resource (general.architecture=wemm_audio), but this file is a vision clip mmproj (general.architecture=clip); pass vision resources via -mm/--mmproj
ok   vision via -mm + vision via --audio-mmproj rejected as kind mismatch -> WeMM GGUF audio mmproj '/Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf' rejected: expected a WeMM audio GGUF projection resource (general.architecture=wemm_audio), but this file is a vision clip mmproj (general.architecture=clip); pass vision resources via -mm/--mmproj
ok   vision via -mm + language GGUF as --audio-mmproj rejected -> WeMM GGUF audio mmproj '/Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf' rejected: unsupported WeMM GGUF vision mmproj: general.architecture='qwen35' (expected 'clip'); WeMM audio GGUF resource '/Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf' rejected: unsupported WeMM audio GGUF arch
ok   language GGUF as -mm rejected even with valid --audio-mmproj -> WeMM GGUF mmproj '/Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf' rejected: unsupported WeMM GGUF vision mmproj: general.architecture='qwen35' (expected 'clip'); WeMM audio GGUF resource '/Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf' rejected: unsupported WeMM audio GGUF architectu
ok   missing --audio-mmproj file rejected naming path -> WeMM GGUF audio mmproj '/tmp/ghostane-t54b-tmp/ghostane-t54b-unit-42130/missing-audio.gguf' rejected: WeMM GGUF vision mmproj rejected: cannot open model file '/tmp/ghostane-t54b-tmp/ghostane-t54b-unit-42130/missing-audio.gguf': No such file or directory
ok   non-GGUF --audio-mmproj rejected -> WeMM GGUF audio mmproj '/tmp/ghostane-t54b-tmp/ghostane-t54b-unit-42130/not-gguf.bin' rejected: WeMM GGUF vision mmproj rejected: '/tmp/ghostane-t54b-tmp/ghostane-t54b-unit-42130/not-gguf.bin' is not a GGUF file (bad magic)
ok   truncated --audio-mmproj rejected -> WeMM GGUF audio mmproj '/tmp/ghostane-t54b-tmp/ghostane-t54b-unit-42130/truncated-audio.gguf' rejected: WeMM GGUF vision mmproj rejected: '/tmp/ghostane-t54b-tmp/ghostane-t54b-unit-42130/truncated-audio.gguf': unexpected end of file while reading GGUF metadata

23 checks, 0 failures
EXIT:0
=== wemm_gguf_companion_tests (no env) ===

[CLI --mmproj + --audio-mmproj dual companion mounting]
ok   serving accepts -m text + -mm vision + --audio-mmproj audio
ok   --pack-only accepts both --mmproj vision and --audio-mmproj audio
ok   serving accepts --audio-mmproj alone (audio-only companion)
ok   --audio-mmproj without -m rejected as usage error: option '--audio-mmproj' requires '-m' / '--model' naming a WeMM GGUF text pack
ok   --audio-mmproj without value rejected: option '--audio-mmproj' requires a value
ok   duplicate --audio-mmproj rejected as usage error: option '--audio-mmproj' cannot be given more than once
ok   existing duplicate --mmproj rejection unchanged: option '--mmproj' cannot be given more than once
ok   --audio-mmproj rejected outside serving/pack-only mode: option '--audio-mmproj' is only valid in serving mode
ok   --audio-mmproj rejected in chunk-state mode: option '--audio-mmproj' is only valid in serving mode
ok   --help documents --audio-mmproj, dual vision+audio mounting and preserves existing vision/audio honesty

[companion resolver read-only real-file probe skipped; set GHOSTANE_T54B_* paths to run]

10 checks, 0 failures
EXIT:0
=== wemm_vision_gguf_tests (with mmproj probe) ===

[clip mmproj metadata]
ok   official clip/mmproj container detected as a vision mmproj candidate
ok   official WeMM-0.9B vision clip metadata accepted: 
ok   accepted metadata clears the error diagnostic
ok   qwen35 text pack metadata is not a vision mmproj candidate
ok   mismatched architecture (qwen35 text pack as mmproj) rejected: unsupported WeMM GGUF vision mmproj: general.architecture='qwen35' (expected 'clip')
ok   wemm_audio container is not a vision mmproj candidate
ok   audio GGUF passed as vision mmproj rejected with architecture diagnostic
ok   general.type != mmproj rejected: unsupported WeMM GGUF vision mmproj: general.type='model' (expected 'mmproj')
ok   clip.has_vision_encoder=false (audio-only/other mmproj) rejected: unsupported WeMM GGUF vision mmproj: clip.has_vision_encoder=false (expected true)
ok   missing clip.has_vision_encoder rejected: WeMM GGUF vision mmproj metadata 'clip.has_vision_encoder' is missing or not a boolean (expected true)
ok   mismatched projector_type rejected: unsupported WeMM GGUF vision mmproj: clip.projector_type='mlp' (expected 'qwen3vl_merger')
ok   clip.vision.projection_dim=768 rejected naming projection_dim: unsupported WeMM GGUF vision mmproj: clip.vision.projection_dim=768 (expected 1024)
ok   clip.vision.image_size=1024 rejected naming image_size: unsupported WeMM GGUF vision mmproj: clip.vision.image_size=1024 (expected 768)
ok   clip.vision.patch_size=14 rejected naming patch_size: unsupported WeMM GGUF vision mmproj: clip.vision.patch_size=14 (expected 16)
ok   clip.vision.embedding_length=1024 rejected naming embedding_length: unsupported WeMM GGUF vision mmproj: clip.vision.embedding_length=1024 (expected 768)
ok   clip.vision.feed_forward_length=4096 rejected naming feed_forward_length: unsupported WeMM GGUF vision mmproj: clip.vision.feed_forward_length=4096 (expected 3072)
ok   clip.vision.block_count=24 rejected naming block_count: unsupported WeMM GGUF vision mmproj: clip.vision.block_count=24 (expected 12)
ok   clip.vision.attention.head_count=16 rejected naming head_count: unsupported WeMM GGUF vision mmproj: clip.vision.attention.head_count=16 (expected 12)
ok   clip.vision.spatial_merge_size=1 rejected naming spatial_merge_size: unsupported WeMM GGUF vision mmproj: clip.vision.spatial_merge_size=1 (expected 2)
ok   mismatched layer_norm_epsilon rejected: unsupported WeMM GGUF vision mmproj: clip.vision.attention.layer_norm_epsilon=0.000100 (expected 0.000001)
ok   clip.use_gelu=false rejected: unsupported WeMM GGUF vision mmproj: clip.use_gelu=false (expected true)
ok   deepstack vision layers rejected: unsupported WeMM GGUF vision mmproj: deepstack vision layer 3 is enabled (deepstack is not supported in this build; expected all false)
ok   mismatched clip.vision.image_mean rejected: unsupported WeMM GGUF vision mmproj: clip.vision.image_mean[2]=0.250000 (expected 0.500000)
ok   malformed clip.vision.image_std rejected: WeMM GGUF vision mmproj metadata 'clip.vision.image_std' is missing or not a 3-element float array (expected [0.500000,0.500000,0.500000])

[canonical <-> GGUF vision tensor mapping]
ok   153 canonical vision tensors mapped (got 153)
ok   unique canonical names (153) and raw GGUF tensor names (154 incl. patch temporal slice .1)
ok   every canonical mapping has matching element count and type/quantization flags
ok   50 quantizable matrices + 101 auxiliary norms/biases + 1 position table + 1 patch Conv3d tensor
ok   patch Conv3d maps two [16,16,3,768] temporal slices into canonical [768,3,2,16,16]
ok   both GGUF patch slice names resolve to the one canonical patch tensor
ok   ViT block qkv maps GGUF ne [768,2304] to canonical [2304,768] matrix
ok   ViT last block ffn_down maps to canonical MLP linear_fc2 [768,3072]
ok   spatial merger maps mm.0/mm.2 to canonical linear_fc1/linear_fc2
ok   merger LayerNorm maps v.post_ln as high-precision auxiliary

[per-tensor type/shape rules]
ok   2-D matrix weight type F32 accepted
ok   2-D matrix weight type F16 accepted
ok   2-D matrix weight type BF16 accepted
ok   2-D matrix weight type Q8_0 accepted
ok   2-D matrix weight type Q4_K accepted
ok   2-D matrix weight type Q6_K accepted
ok   2-D matrix weight type Q4_0 rejected: tensor 'v.blk.0.attn_qkv.weight' (canonical 'model.visual.blocks.0.attn.qkv.weight') has unsupported GGML type Q4_0 (expected F32, F16, BF16, Q8_0 or K-quant Q2_K..Q6_K)
ok   wrong matrix shape rejected naming tensor, actual and expected shapes: tensor 'v.blk.0.attn_qkv.weight' (canonical 'model.visual.blocks.0.attn.qkv.weight') has shape [512, 2304], expected [768, 2304] ([2304, 768] canonical)
ok   quantized v.blk.0.ln1.weight rejected as high-precision-only tensor: tensor 'v.blk.0.ln1.weight' (canonical 'model.visual.blocks.0.norm1.weight') is a high-precision norm/bias/position/patch tensor and must remain F32/F16/BF16; found Q8_0
ok   quantized v.position_embd.weight rejected as high-precision-only tensor: tensor 'v.position_embd.weight' (canonical 'model.visual.pos_embed.weight') is a high-precision norm/bias/position/patch tensor and must remain F32/F16/BF16; found Q8_0
ok   quantized v.patch_embd.weight rejected as high-precision-only tensor: tensor 'v.patch_embd.weight' (canonical 'model.visual.patch_embed.proj.weight') is a high-precision norm/bias/position/patch tensor and must remain F32/F16/BF16; found Q8_0
ok   official F16 patch temporal slice accepted

[CLI --mmproj validation and help]
ok   --pack-only accepts -m text pack + --mmproj vision GGUF
ok   serving -mm is accepted alongside -m
ok   --mmproj without -m rejected as usage error: option '--mmproj' requires '-m' / '--model' naming a text model or WeMM GGUF text pack
ok   duplicate --mmproj rejected as usage error: option '--mmproj' cannot be given more than once
ok   --help documents WeMM GGUF --mmproj clip/qwen3vl_merger input and honest modalities

[read-only probe official-mmproj-f16-f32: /Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf]
ok   official-mmproj-f16-f32: validate_wemm_vision_gguf_file accepts read-only mmproj: 
ok   official-mmproj-f16-f32: read_model succeeds: 
ok   official-mmproj-f16-f32: 154 GGUF source tensors read
ok   official-mmproj-f16-f32: source_dtype=f16+f32-mmproj (expected f16+f32-mmproj)
ok   official-mmproj-f16-f32: manifest exposes format/source_dtype/type counts/153 canonical/154 GGUF mappings
ok   official-mmproj-f16-f32: load_from_gguf succeeds: 
ok   official-mmproj-f16-f32: load info honestly reports cpu-fp32, 12 blocks, 153/154 tensors, 402371584 FP32 bytes, source file/sha/sha256/clip/qwen3vl_merger

58 checks, 0 failures
EXIT:0
=== wemm_gguf_audio_tests (with audio.gguf probe) ===

[audio GGUF metadata/config validation]
ok   wemm_audio architecture is recognized as candidate
ok   valid wemm_audio protocol + config accepted: 
ok   empty metadata is not an audio candidate
ok   vision/other architecture rejected naming expected wemm_audio
ok   missing general.architecture rejected
ok   missing wemm.audio.protocol rejected
ok   wrong protocol rejected with actual/expected diagnostic
ok   missing wemm.audio.config rejected
ok   malformed wemm.audio.config JSON rejected
ok   malformed source_config_sha256 rejected
ok   encoder_layers mismatch: WeMM audio GGUF config: unsupported WeMM audio_config geometry (expected Whisper encoder 12x768 + 80 mel bins)
ok   d_model mismatch: WeMM audio GGUF config: unsupported WeMM audio_config geometry (expected Whisper encoder 12x768 + 80 mel bins)
ok   mel bins mismatch: WeMM audio GGUF config: unsupported WeMM audio_config geometry (expected Whisper encoder 12x768 + 80 mel bins)
ok   max positions mismatch: WeMM audio GGUF config: unsupported WeMM audio_config geometry (expected Whisper encoder 12x768 + 80 mel bins)
ok   second_per_window mismatch: WeMM audio GGUF config: unsupported WeMM audio_config geometry (expected Whisper encoder 12x768 + 80 mel bins)
ok   second_stride mismatch: WeMM audio GGUF config: unsupported WeMM audio_config geometry (expected Whisper encoder 12x768 + 80 mel bins)
ok   activation_function mismatch: WeMM audio GGUF config: unsupported audio_config.activation_function (expected gelu)
ok   scale_embedding true rejected: WeMM audio GGUF config: audio_config.scale_embedding=true is not supported
ok   missing qformer_config rejected: WeMM audio GGUF config: audio_config has no qformer_config
ok   qformer layers mismatch: WeMM audio GGUF config: unsupported WeMM qformer_config geometry (expected 2x768, 1 query, out 1024)
ok   qformer query_length mismatch: WeMM audio GGUF config: unsupported WeMM qformer_config geometry (expected 2x768, 1 query, out 1024)
ok   qformer out_hidden mismatch: WeMM audio GGUF config: unsupported WeMM qformer_config geometry (expected 2x768, 1 query, out 1024)
ok   qformer hidden_act mismatch: WeMM audio GGUF config: unsupported qformer_config activation/position embedding settings

[244-tensor canonical <-> official wemm_audio GGUF mapping]
ok   mapping contains exactly 244 audio tensors (got 244)
ok   every canonical name starts model.audio. and every GGUF name starts a.
ok   canonical names and GGUF names are each unique
ok   canonical and GGUF shapes have equal non-zero element counts
ok   148 auxiliary high-precision tensors (biases/norm weights/q_tokens) and 96 2-D weights (got 148 auxiliary)
ok   conv1.weight canonical [768,80,3] <-> GGUF [3,80,768] a.conv1.weight
ok   conv1.bias official GGUF shape [1,768] maps to canonical [768] auxiliary tensor
ok   embed_positions.weight canonical [1500,768] <-> GGUF [768,1500]
ok   q_tokens canonical [1,1,768] <-> GGUF [768,1,1] high precision
ok   audio_proj.weight canonical [1024,768] <-> GGUF [768,1024]
ok   layers.11.fc2.weight canonical [768,3072] <-> GGUF [3072,768]
ok   Whisper k_proj has weight only (no bias), matching official audio.gguf
ok   qformer.bert.* compacts to a.qf.* in the GGUF mapping
ok   Q-Former layer 1 cross-attention key weight maps to compact a.qf.* name

[read-only audio GGUF inventory validation and diagnostics]
ok   synthetic-full: accepted
ok   missing-tensor: WeMM audio GGUF resource '/tmp/ghostane-t54b-tmp/ghostane-t44b-unit-Z8IO93/missing-tensor.gguf' rejected: WeMM audio GGUF resource is missing tensor 'a.audio_proj.bias' (canonical 'model.audio.audio_proj.bias')
ok   extra-vision-tensor: WeMM audio GGUF resource '/tmp/ghostane-t54b-tmp/ghostane-t44b-unit-Z8IO93/extra-vision-tensor.gguf' rejected: WeMM audio GGUF resource contains unexpected tensor 'v.blk.0.attn_q.weight' (type F16); expected the exact 244-tensor wemm_audio inventory (vision/non-audio/extras are rejected)
ok   wrong-shape: WeMM audio GGUF resource '/tmp/ghostane-t54b-tmp/ghostane-t44b-unit-Z8IO93/wrong-shape.gguf' rejected: tensor 'a.conv1.weight' (canonical 'model.audio.conv1.weight') has shape [3, 80, 512], expected [3, 80, 768] ([768, 80, 3] canonical)
ok   quantized-bias-rejected: WeMM audio GGUF resource '/tmp/ghostane-t54b-tmp/ghostane-t44b-unit-Z8IO93/quantized-bias-rejected.gguf' rejected: tensor 'a.layer_norm.bias' (canonical 'model.audio.layer_norm.bias') is a norm/bias/auxiliary tensor and must remain high precision F32/F16/BF16; found Q8_0
ok   unsupported-type: WeMM audio GGUF resource rejected: '/tmp/ghostane-t54b-tmp/ghostane-t44b-unit-Z8IO93/unsupported-type.gguf': GGUF tensor 'a.audio_proj.weight' has unsupported ggml type type_99 (code 99); GGUF import supports F32, F16, BF16, Q8_0 and K-quant Q2_K, Q3_K, Q4_K, Q5_K, Q6_K
ok   quantized-q-tokens-rejected: WeMM audio GGUF resource '/tmp/ghostane-t54b-tmp/ghostane-t44b-unit-Z8IO93/quantized-q-tokens-rejected.gguf' rejected: tensor 'a.q_tokens' (canonical 'model.audio.q_tokens') is a norm/bias/auxiliary tensor and must remain high precision F32/F16/BF16; found Q8_0
ok   wrong-architecture: WeMM audio GGUF resource '/tmp/ghostane-t54b-tmp/ghostane-t44b-unit-Z8IO93/wrong-architecture.gguf' rejected: unsupported WeMM audio GGUF architecture: general.architecture='qwen35' (expected 'wemm_audio' for an audio projection resource; vision mmproj/other GGUF packs are rejected by the audio importer)
ok   wrong-protocol: WeMM audio GGUF resource '/tmp/ghostane-t54b-tmp/ghostane-t44b-unit-Z8IO93/wrong-protocol.gguf' rejected: unsupported WeMM audio GGUF protocol: wemm.audio.protocol='wemm_embedding_whisper30_qformer_v2' (expected 'wemm_embedding_whisper30_qformer_v1')
ok   bad magic rejected: WeMM audio GGUF resource rejected: '/tmp/ghostane-t54b-tmp/ghostane-t44b-unit-Z8IO93/bad-magic.gguf' is not a GGUF file (bad magic)
ok   truncated audio GGUF rejected: WeMM audio GGUF resource rejected: '/tmp/ghostane-t54b-tmp/ghostane-t44b-unit-Z8IO93/truncated.gguf': GGUF tensor 'a.audio_proj.bias' data range [216000864, 216004960) exceeds file size 216000864
ok   missing --mmproj path rejected clearly: WeMM audio GGUF resource rejected: cannot open model file '/tmp/ghostane-t54b-tmp/ghostane-t44b-unit-Z8IO93/missing.gguf': No such file or directory
ok   load_gguf rejects a non-audio GGUF (e.g. vision mmproj) clearly

[audio GGUF decode reuse: F32/F16/Q8_0, shape and finite guards]
ok   synthetic F16 q_proj GGUF written
ok   synthetic F16 GGUF read-only mmap succeeds: 
ok   F16 q_proj decoded row-major FP32 values widen exactly as expected
ok   F32 conv1.bias GGUF shape [1,768] decodes to canonical 768 FP32 values
ok   Q8_0 weight decodes through shared gguf::q8_0_dequantize path with exact block values
ok   non-finite F16 payload rejected naming the tensor
ok   wrong shape rejected naming both GGUF tensor and expected shape

[official read-only audio.gguf probe: /Volumes/外挂/cache/wemm-gguf-audio/audio.gguf]
ok   official audio.gguf mmap/header read succeeds: 
ok   official 244-tensor wemm_audio inventory validates: 
ok   official source dtype is f16-gguf (F16 weights + F32 aux)
ok   official type counts F16=97, F32=147, total=244
ok   every official audio.gguf tensor name resolves through the audio mapping
ok   manifest details report architecture, protocol, source dtype, type counts and full 244 mapping
ok   manifest records wemm.audio.config SHA-256 and upstream source_config_sha256
ok   official decode model.audio.conv1.bias: 768 finite non-zero values
ok   official decode model.audio.q_tokens: 768 finite non-zero values
ok   official decode model.audio.embed_positions.weight: 1152000 finite non-zero values
ok   official decode model.audio.layers.11.fc2.weight: 2359296 finite non-zero values
ok   official decode model.audio.qformer.bert.encoder.layer.1.crossattention.self.key.weight: 589824 finite non-zero values
ok   official decode model.audio.audio_proj.weight: 786432 finite non-zero values

70 checks, 0 failures
EXIT:0
=== wemm_gguf_source_tests ===

[GGUF qwen35 metadata -> WeMM config]
ok   valid official qwen35 metadata accepted: 
ok   geometry fields mapped from qwen35 metadata
ok   recurrent_layers -> 18 linear_attention + 6 full_attention in official every-4th pattern
ok   wemm.embedding_token_id and WeMM-0.9B bf16_prefix MRL contract populated
ok   pooling/normalization/max_tokens/attention gate/rope contract populated
ok   rope.freq_base and RMS epsilon carried from metadata
ok   non-qwen35 architecture rejected: unsupported WeMM GGUF architecture: general.architecture='gemma-embedding2' (expected 'qwen35' for a WeMM-Embedding-Omni-0.9B GGUF text pack)
ok   missing wemm.embedding_token_id rejected: GGUF metadata 'wemm.embedding_token_id' is missing or not an integer (expected the WeMM-Embedding-Omni-0.9B <embedding> token id 248077)
ok   wrong block_count rejected: unsupported WeMM GGUF qwen35 architecture: qwen35.block_count=23 (expected 24)
ok   wrong embedding_length rejected: unsupported WeMM GGUF qwen35 architecture: qwen35.embedding_length=512 (expected 1024)
ok   wrong head_count rejected: unsupported WeMM GGUF qwen35 architecture: qwen35.attention.head_count=16 (expected 8)
ok   wrong ssm.group_count rejected: unsupported WeMM GGUF qwen35 architecture: qwen35.ssm.group_count=8 (expected 16)
ok   wrong ssm.inner_size rejected: unsupported WeMM GGUF qwen35 architecture: qwen35.ssm.inner_size=1024 (expected 2048)
ok   wrong rope.dimension_count rejected: unsupported WeMM GGUF qwen35 architecture: qwen35.rope.dimension_count=128 (expected 64)
ok   wrong vocab_size rejected: unsupported WeMM GGUF qwen35 architecture: qwen35.vocab_size=151936 (expected 248078)
ok   wrong full_attention_interval rejected: unsupported WeMM GGUF qwen35 architecture: qwen35.full_attention_interval=2 (expected 4)
ok   recurrent pattern mismatch rejected: GGUF metadata 'qwen35.attention.recurrent_layers' pattern mismatch at layer 1: got 0 (expected 1 for the official every-4th full-attention pattern)
ok   wrong recurrent array length rejected: GGUF metadata 'qwen35.attention.recurrent_layers' must list 24 booleans/integers
ok   non-finite epsilon rejected: GGUF metadata 'qwen35.attention.layer_norm_rms_epsilon' is missing or not a finite float (expected 0.000001)
ok   embedding_token_id outside vocab rejected: WeMM GGUF config: embedding_token_id out of range

[Canonical WeMM <-> llama.cpp qwen35 GGUF tensor mapping]
ok   mapping table lists all 320 WeMM-0.9B text-trunk tensors
ok   canonical and GGUF names are unique and round-trip lookup resolves the same entry
ok   embed_tokens -> token_embd.weight with reversed ne dims
ok   final norm -> output_norm.weight
ok   input/post-attention layernorms -> attn_norm/post_attention_norm
ok   GDN quantized/attention projections mapped to qwen35 attn_qkv/attn_gate/ssm_beta/ssm_alpha/ssm_out
ok   conv1d/A_log/dt_bias/gated norm mapped to ssm_conv1d/ssm_a/ssm_dt.bias/ssm_norm
ok   full-attention q/k/v/o/q_norm/k_norm mapped to attn_q/attn_k/attn_v/attn_output/attn_q_norm/attn_k_norm
ok   MLP gate/up/down mapped to ffn_gate/ffn_up/ffn_down
ok   only zero-centered RMSNorm weights use +1 subtraction; gated ssm_norm stays direct; ssm_a uses log(-v)
ok   non-text and off-pattern tensor names are not mapped

[WemmWeightSource GGUF logical decoding + per-tensor transforms]
ok   F32 attn_norm decoded through logical canonical name: 
ok   RMSNorm +1 source offset subtracted exactly in FP32
ok   describe reports canonical 1-D shape and source dtype
ok   all-F32 synthetic tensor classifies as f32-gguf: f32-gguf
ok   Qwen3_5RMSNormGated ssm_norm.weight is read directly without subtracting one
ok   ssm_a decoded: 
ok   ssm_a -exp(A_log) inverted to A_log within FP32 exp/log rounding
ok   non-negative ssm_a rejected as invalid llama.cpp qwen35 -exp(A_log) transform: tensor 'blk.1.ssm_a' (canonical 'model.language_model.layers.1.linear_attn.A_log') ssm_a transform requires finite negative -exp(A_log) values; found 1.000000
ok   F16 2-D tensor decoded exactly and reversed GGUF dims treated row-major: 
ok   F16 classification = f16-gguf, got f16-gguf
ok   BF16 2-D tensor decoded exactly and reversed GGUF dims treated row-major: 
ok   BF16 classification = bf16-gguf, got bf16-gguf
ok   Q8_0 blocks decoded through gguf::q8_0_dequantize row-major canonical shape: 
ok   Q8_0 classification = q8_0-gguf, got q8_0-gguf
ok   row_to_float32 decodes only the requested Q8_0 canonical row
ok   q2_k-gguf golden first two super-blocks decoded exactly through logical MLP down projection: 
ok   q2_k-gguf remaining zero-scaled super-blocks decode to zero across full matrix
ok   q2_k-gguf classification matches, got q2_k-gguf
ok   q3_k-gguf golden first two super-blocks decoded exactly through logical MLP down projection: 
ok   q3_k-gguf remaining zero-scaled super-blocks decode to zero across full matrix
ok   q3_k-gguf classification matches, got q3_k-gguf
ok   q4_k-gguf golden first two super-blocks decoded exactly through logical MLP down projection: 
ok   q4_k-gguf remaining zero-scaled super-blocks decode to zero across full matrix
ok   q4_k-gguf classification matches, got q4_k-gguf
ok   q5_k-gguf golden first two super-blocks decoded exactly through logical MLP down projection: 
ok   q5_k-gguf remaining zero-scaled super-blocks decode to zero across full matrix
ok   q5_k-gguf classification matches, got q5_k-gguf
ok   q6_k-gguf golden first two super-blocks decoded exactly through logical MLP down projection: 
ok   q6_k-gguf remaining zero-scaled super-blocks decode to zero across full matrix
ok   q6_k-gguf classification matches, got q6_k-gguf
ok   quantized auxiliary/norm tensor rejected with tensor name and high-precision requirement: tensor 'blk.0.ssm_norm.weight' (canonical 'model.language_model.layers.0.linear_attn.norm.weight') is a norm/auxiliary tensor and must remain high precision F32/F16/BF16; found Q8_0
ok   shape mismatch rejected naming tensor, expected and actual: tensor 'blk.0.attn_norm.weight' (canonical 'model.language_model.layers.0.input_layernorm.weight') has shape [512], expected [1024] ([1024] canonical)
ok   missing mapped tensor rejected naming GGUF tensor: WeMM GGUF text pack is missing tensor 'blk.1.attn_norm.weight' (canonical 'model.language_model.layers.1.input_layernorm.weight')

[GGUF text-pack inventory validation + mixed source_dtype]
ok   metadata-only synthetic GGUF opens read-only: 
ok   config parsed from metadata-only GGUF: 
ok   inventory rejects missing text-trunk tensors naming token_embd.weight: WeMM GGUF text pack is missing tensor 'token_embd.weight' (canonical 'model.language_model.embed_tokens.weight')
ok   synthetic media GGUF opens: 
ok   vision/media tensor rejected as non-text outside T26 language pack scope: WeMM GGUF text pack contains unsupported non-text or extra tensor 'model.visual.blocks.0.attn.qkv.weight' (type BF16); T26 imports text-trunk language packs only (vision/audio/media tensors are rejected)
ok   mixed Q6_K + BF16 + F32 synthetic model opens: 
ok   mixed source_dtype summarises quantized tensor types as q6_k-gguf (embedding stays BF16), got q6_k-gguf
ok   mixed K layout reports actual composition q4_k+q6_k-gguf, got q4_k+q6_k-gguf

[WeMM GGUF source_dtype IndexSignature isolation across 5 bf16_prefix dimensions]
ok   default BF16 safetensors keeps the legacy preimage without source_dtype
ok   BF16 GGUF preimage appends |source_dtype=bf16-gguf
ok   Q6_K GGUF preimage appends |source_dtype=q6_k-gguf
ok   all 5 MRL dimensions (64/128/256/512/1024) isolate BF16 safetensors / BF16 GGUF / Q6_K GGUF / mixed K
ok   explicit fp16 adds requested_quant after GGUF source_dtype

[WeMM tokenizer from GGUF tokenizer.ggml.* metadata]
ok   synthetic tokenizer metadata GGUF reads: 
ok   tokenizer built from GGUF metadata: 
ok   embedding token id and vocab size derived from tokenizer metadata
ok   prompt template uses added special tokens and BPE merge 'a b' -> id 3, trailing <embedding>
ok   longest added-token match recognizes <embedding> and appends trailing marker
ok   unknown tokenizer.ggml.pre rejected: WeMM GGUF tokenizer.ggml.pre is missing or not 'qwen35'
ok   unsupported tokenizer model rejected: WeMM GGUF tokenizer.ggml.model is missing or not 'gpt2'
ok   missing <embedding> token rejected: WeMM GGUF tokenizer.ggml.tokens has no <embedding> token
ok   token_type size mismatch rejected: WeMM GGUF tokenizer.ggml.token_type must be an integer array matching tokens (22 entries)
ok   malformed merge rejected: WeMM GGUF tokenizer.ggml.merges[0] is malformed (expected 'left right' joined by a single space)
ok   eos/embedding disagreement rejected: WeMM GGUF tokenizer.ggml.eos_token_id must equal the <embedding> token id 21

88 checks, 0 failures
EXIT:0
=== wemm_interleave_tests ===

[canonical placeholder parsing and native rendering]
ok   ordered image/audio/image canonical prompt parses: 
ok   parser preserves exact sequence order and raw text segments around placeholders
ok   mixed image+audio block has no timestamps and exact <|audio_pad|> count
ok   render strips each text segment and expands image/audio blocks in order
ok   swapped image/audio positions parse in the new placeholder order
ok   swapped prompt renders audio block before image block
ok   missing placeholders for ordered media are rejected with counts
ok   adjacent markers without text parse into adjacent media tokens
ok   adjacent media blocks render with no spurious text
ok   placeholder order that disagrees with ordered media is rejected
ok   unreferenced trailing media are rejected
ok   extra placeholders beyond ordered media are rejected
ok   pair parses
ok   render rejects fewer prepared images than placeholders
ok   render rejects fewer prepared audio blocks than placeholders
ok   render rejects extra prepared images

[interleaved 3-D MRoPE positions with sequential audio]
ok   two images with interleaved audio block build positions: 
ok   first image block occupies T=3 with H/W 3..4 (2x2 merged grid)
ok   vision_end, audio markers/pads and following text advance 1-D sequentially on T/H/W
ok   second image block gets its own 3x3 MRoPE grid at base 13
ok   trailing vision_end, text and <embedding> resume from max(grid)+1 sequentially
ok   single-image grid prefix/grid/tail positions match official formula
ok   image_pad total mismatch against grids rejected
ok   temporal grid_t != 1 rejected for still-image interleaving
ok   odd grid dimension rejected
ok   sequence not ending in <embedding> rejected
ok   video pad token in image/audio interleaved positions rejected
ok   image block without preceding vision_start rejected

28 checks, 0 failures
EXIT:0
=== pack_only_tests ===

[CLI --pack-only]
ok   --pack-only with model and cache dir parses
ok   --pack-only sets pack_only
ok   --pack-only preserves model and cache dir options
ok   --pack-only without -m/--model is a usage error (exit 2)
ok   --ane-quant fp16 is accepted in --pack-only mode and bound to the cache key
ok   --ane-quant w8a16 is accepted in --pack-only mode and bound to the isolated cache key
ok   --ane-quant w4a16 is accepted in --pack-only mode and bound to the isolated cache key
ok   --ane-quant w8a8 is accepted in --pack-only mode and bound to the cache key
ok   unknown --ane-quant value remains an explicit exit-2 rejection in --pack-only
ok   --pack-only and --self-check are mutually exclusive
ok   --pack-only and --chunk-state-check are mutually exclusive
ok   --embedding is rejected with --pack-only as serving-only
ok   --embeddings is rejected with --pack-only as serving-only
ok   --metrics is rejected with --pack-only as serving-only
ok   --alias is rejected with --pack-only as serving-only
ok   --api-key is rejected with --pack-only as serving-only
ok   --mmproj is accepted with --pack-only so explicit media packs are validated
ok   --port is parsed but ignored by --pack-only (no listener is created)
ok   --help documents --pack-only offline preparation, JSON output, no listening and warm reuse

[cache entry invalidation for incomplete packs]
ok   synthetic fingerprint
ok   sibling entry staging prepared
ok   sibling entry published
ok   target entry staging prepared
ok   manifest built before invalidation
ok   target entry published
ok   published target entry validates as hit before invalidation
ok   invalidate_coreml_cache_entry succeeds
ok   invalidation removes manifest.json so the pack is no longer marked valid
ok   invalidation removes the cached artifact directory
ok   invalidated entry is a miss, never a hit
ok   invalidation leaves sibling cache entries untouched
ok   invalidation is idempotent on an absent entry
ok   invalidation is a no-op for an absent cache root

33 checks, 0 failures
EXIT:0
```

### 真实进程黑盒测试（双配套 + 缺塔 + 音轨开关 + 只读源）

```text
ok   CLI reject audio-mmproj-with-safetensors-directory: exit=1

[real service dual companion mount bf16 (bf16-gguf): -m text -mm vision --audio-mmproj audio]
ok   bf16: real ghost-ane-embed reached /health 200 with dual companions; log=/tmp/ghostane-t54b-tmp/ghostane-t54b-bb-MsodeR/service-dual-bf16.log
ok   bf16: observed HTTP 503 loading state before ready
ok   bf16: loading state rejects embeddings with HTTP 503 model is loading
ok   bf16: startup log reports CPU FP32 vision+audio towers, modalities=[text,image,video,audio], 96-kernel private ANE trunk
ok   bf16: GET /props HTTP 200 and repeat deterministic
ok   bf16: /props and /v1/models declare modalities=[text,image,video,audio], all three towers loaded, source_dtype/profile/compute_units
ok   bf16: vision_source reports gguf-mmproj clip/qwen3vl_merger sha/file/dtype/154 tensors CPU FP32
ok   bf16: audio_resource reports wemm_audio audio.gguf sha/file/dtype/244 tensors CPU FP32
ok   bf16: weight_source_files contain text+vision+audio SHA-256 with recomputed 3-file aggregate fingerprint
ok   bf16: all 5 MRL IndexSignatures and default preimage fingerprint text+vision+audio plus source_dtype
ok   bf16: dual-mount aggregate/IndexSignature differ from text-only, vision-only and audio-only fingerprints
ok   bf16: /v1/models mirrors modalities, weight_source_sha256, index_signature, vision_source and audio_resource
ok   bf16: text-only request with both towers loaded is HTTP 200 finite 1024-d (tokens=6)
ok   bf16 image-square-only: HTTP 200 dim=1024 finite=true tokens=70 norm=1.000225 cosine_vs_official=0.999953 gate=0.999000
ok   bf16 image-square-only: data:image/...;base64 URI returns byte-identical response to local path
ok   bf16 image-wide-text-appended: HTTP 200 dim=1024 finite=true tokens=177 norm=0.999843 cosine_vs_official=0.999445 gate=0.999000
ok   bf16: image request logs report CPU FP32 vision tower and private ANE+CPU text trunk
ok   bf16 audio-tone-short-only: HTTP 200 dim=1024 finite=true tokens=162 norm=0.999904 cosine_vs_official=0.999588 gate=0.999000
ok   bf16 audio-tone-short-only: data:audio/wav;base64 URI returns byte-identical response to local path
ok   bf16 audio-boundary-5.2s: HTTP 200 dim=1024 finite=true tokens=168 norm=1.000017 cosine_vs_official=0.999773 gate=0.999000
ok   bf16 audio-text-then-appended: HTTP 200 dim=1024 finite=true tokens=168 norm=0.999759 cosine_vs_official=0.999458 gate=0.999000
ok   bf16: audio request logs report GGUF CPU FP32 audio tower and private ANE+CPU text trunk
ok   bf16 interleave-image-text-audio: HTTP 200 dim=1024 finite=true tokens=226 norm=0.999960 cosine_vs_official=0.999758 gate=0.999000
ok   bf16 interleave-image-text-audio: data URI media in interleaved request returns byte-identical response
ok   bf16 interleave-audio-text-image: HTTP 200 dim=1024 finite=true tokens=226 norm=1.000086 cosine_vs_official=0.999711 gate=0.999000
ok   bf16 interleave-multi-ab: HTTP 200 dim=1024 finite=true tokens=545 norm=1.000009 cosine_vs_official=0.999752 gate=0.999000
ok   bf16: messages single group with image+audio parts matches flat ordered-parts vector byte-identically (HTTP 200)
ok   bf16: interleaved request logs report both media kinds on the private ANE+CPU trunk
ok   bf16: MRL dim=64 interleaved image+audio HTTP 200 norm=0.999561 cosine_vs_official_prefix=0.999891
ok   bf16: MRL dim=128 interleaved image+audio HTTP 200 norm=0.999482 cosine_vs_official_prefix=0.999852
ok   bf16: MRL dim=256 interleaved image+audio HTTP 200 norm=0.999894 cosine_vs_official_prefix=0.999805
ok   bf16: MRL dim=512 interleaved image+audio HTTP 200 norm=1.000045 cosine_vs_official_prefix=0.999779
ok   bf16: MRL dim=1024 interleaved image+audio HTTP 200 norm=0.999960 cosine_vs_official_prefix=0.999758
ok   bf16 video-motion-tone-joint-only use_audio_in_video=true: HTTP 200 dim=1024 finite=true tokens=168 norm=0.999611 cosine_vs_official=0.999670 gate=0.999000
ok   bf16 video-motion-tone-joint-only use_audio_in_video=false/omitted: HTTP 200 dim=1024 finite=true tokens=18 norm=1.000009 cosine_vs_official=0.999856 gate=0.999000
ok   bf16 video-motion-tone-joint-only: audio-track toggle yields distinct vectors (joint vs visual cosine=0.474329)
ok   bf16 video-motion-tone-joint-only: data:video/...;base64 URI returns byte-identical joint response to local path
ok   bf16 video-motion-tone-joint-only: explicit use_audio_in_video=false is byte-identical to omitted visual-only encoding
ok   bf16 video-chord-gradient-joint-text-mp4 use_audio_in_video=true: HTTP 200 dim=1024 finite=true tokens=188 norm=0.999950 cosine_vs_official=0.999415 gate=0.999000
ok   bf16 video-chord-gradient-joint-text-mp4 use_audio_in_video=false/omitted: HTTP 200 dim=1024 finite=true tokens=38 norm=0.999845 cosine_vs_official=0.999674 gate=0.999000
ok   bf16 video-chord-gradient-joint-text-mp4: audio-track toggle yields distinct vectors (joint vs visual cosine=0.692902)
ok   bf16 video-chord-gradient-joint-text-mp4: explicit use_audio_in_video=false is byte-identical to omitted visual-only encoding
ok   bf16: joint video request logs report use_audio_in_video=true, CPU vision+audio towers and private ANE+CPU trunk

[dual-mount request rejections and recovery]
ok   bf16: reject remote-http-image HTTP 400 body={"error":"remote image URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local image file path or data:image/...;base64,... URI"}
ok   bf16: reject remote-https-audio HTTP 400 body={"error":"remote audio URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local audio file path or data:audio/...;base64,... URI"}
ok   bf16: reject remote-http-video HTTP 400 body={"error":"remote video URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local video file path or data:video/...;base64,... URI"}
ok   bf16: reject missing-local-image HTTP 400 body={"error":"image input rejected: image file not found or is not a regular file: '/definitely/missing/t54b.png'"}
ok   bf16: reject corrupt-local-audio HTTP 400 body={"error":"audio input rejected: audio decode rejected: cannot open media (ExtAudioFileOpen failed (AudioToolbox OSStatus 1954115647))"}
ok   bf16: reject corrupt-local-video-with-audio-track HTTP 400 body={"error":"video input rejected for use_audio_in_video=true: joint video-audio file: video file has no decodable audio track (cannot open media: ExtAudioFileOpen failed (AudioToolbox OSStatus 1954115647)) (use_audio_in_vi
ok   bf16: reject video-without-audio-track-use-audio-true HTTP 400 body={"error":"video input rejected for use_audio_in_video=true: joint video-audio file: video file has no decodable audio track (cannot open media: ExtAudioFileOpen failed (AudioToolbox OSStatus 1685348671)) (use_audio_in_vi
ok   bf16: reject audio-only-container-as-video HTTP 400 body={"error":"video input rejected for use_audio_in_video=true: joint video-audio file: no decodable video track (audio-only, unsupported or corrupt video)"}
ok   bf16: reject simultaneous-video-and-separate-audio HTTP 400 body={"error":"simultaneous video and separate audio inputs are not supported in this build; omit 'audio' and use use_audio_in_video=true to encode the video's own audio track"}
ok   bf16: reject toggle-true-with-separate-audio HTTP 400 body={"error":"'use_audio_in_video': true reads the audio track from the 'video' source; omit the separate 'audio' field"}
ok   bf16: after all rejections, first interleaved request recovers byte-identically
ok   bf16: text-only response after media requests/rejections is byte-identical to before
ok   bf16: dual-mount service shuts down cleanly on SIGTERM (exit 0)

[real service dual companion mount q6k (q6_k-gguf): -m text -mm vision --audio-mmproj audio]
ok   q6k: real ghost-ane-embed reached /health 200 with dual companions; log=/tmp/ghostane-t54b-tmp/ghostane-t54b-bb-MsodeR/service-dual-q6k.log
ok   q6k: observed HTTP 503 loading state before ready
ok   q6k: loading state rejects embeddings with HTTP 503 model is loading
ok   q6k: startup log reports CPU FP32 vision+audio towers, modalities=[text,image,video,audio], 96-kernel private ANE trunk
ok   q6k: GET /props HTTP 200 and repeat deterministic
ok   q6k: /props and /v1/models declare modalities=[text,image,video,audio], all three towers loaded, source_dtype/profile/compute_units
ok   q6k: vision_source reports gguf-mmproj clip/qwen3vl_merger sha/file/dtype/154 tensors CPU FP32
ok   q6k: audio_resource reports wemm_audio audio.gguf sha/file/dtype/244 tensors CPU FP32
ok   q6k: weight_source_files contain text+vision+audio SHA-256 with recomputed 3-file aggregate fingerprint
ok   q6k: all 5 MRL IndexSignatures and default preimage fingerprint text+vision+audio plus source_dtype
ok   q6k: dual-mount aggregate/IndexSignature differ from text-only, vision-only and audio-only fingerprints
ok   q6k: /v1/models mirrors modalities, weight_source_sha256, index_signature, vision_source and audio_resource
ok   q6k: text-only request with both towers loaded is HTTP 200 finite 1024-d (tokens=6)
ok   q6k image-square-only: HTTP 200 dim=1024 finite=true tokens=70 norm=1.000075 cosine_vs_official=0.999672 gate=0.995000
ok   q6k image-square-only: data:image/...;base64 URI returns byte-identical response to local path
ok   q6k image-wide-text-appended: HTTP 200 dim=1024 finite=true tokens=177 norm=0.999719 cosine_vs_official=0.998716 gate=0.995000
ok   q6k: image request logs report CPU FP32 vision tower and private ANE+CPU text trunk
ok   q6k audio-tone-short-only: HTTP 200 dim=1024 finite=true tokens=162 norm=1.000107 cosine_vs_official=0.997396 gate=0.995000
ok   q6k audio-tone-short-only: data:audio/wav;base64 URI returns byte-identical response to local path
ok   q6k audio-boundary-5.2s: HTTP 200 dim=1024 finite=true tokens=168 norm=1.000051 cosine_vs_official=0.996214 gate=0.995000
ok   q6k audio-text-then-appended: HTTP 200 dim=1024 finite=true tokens=168 norm=0.999987 cosine_vs_official=0.996990 gate=0.995000
ok   q6k: audio request logs report GGUF CPU FP32 audio tower and private ANE+CPU text trunk
ok   q6k interleave-image-text-audio: HTTP 200 dim=1024 finite=true tokens=226 norm=0.999901 cosine_vs_official=0.998747 gate=0.995000
ok   q6k interleave-image-text-audio: data URI media in interleaved request returns byte-identical response
ok   q6k interleave-audio-text-image: HTTP 200 dim=1024 finite=true tokens=226 norm=1.000205 cosine_vs_official=0.998207 gate=0.995000
ok   q6k interleave-multi-ab: HTTP 200 dim=1024 finite=true tokens=545 norm=1.000073 cosine_vs_official=0.998992 gate=0.995000
ok   q6k: messages single group with image+audio parts matches flat ordered-parts vector byte-identically (HTTP 200)
ok   q6k: interleaved request logs report both media kinds on the private ANE+CPU trunk
ok   q6k: MRL dim=64 interleaved image+audio HTTP 200 norm=0.999977 cosine_vs_official_prefix=0.999364
ok   q6k: MRL dim=128 interleaved image+audio HTTP 200 norm=1.000072 cosine_vs_official_prefix=0.999233
ok   q6k: MRL dim=256 interleaved image+audio HTTP 200 norm=0.999844 cosine_vs_official_prefix=0.998974
ok   q6k: MRL dim=512 interleaved image+audio HTTP 200 norm=1.000243 cosine_vs_official_prefix=0.998888
ok   q6k: MRL dim=1024 interleaved image+audio HTTP 200 norm=0.999901 cosine_vs_official_prefix=0.998747
ok   q6k video-motion-tone-joint-only use_audio_in_video=true: HTTP 200 dim=1024 finite=true tokens=168 norm=0.999807 cosine_vs_official=0.997340 gate=0.995000
ok   q6k video-motion-tone-joint-only use_audio_in_video=false/omitted: HTTP 200 dim=1024 finite=true tokens=18 norm=1.000271 cosine_vs_official=0.999377 gate=0.995000
ok   q6k video-motion-tone-joint-only: audio-track toggle yields distinct vectors (joint vs visual cosine=0.486283)
ok   q6k video-motion-tone-joint-only: data:video/...;base64 URI returns byte-identical joint response to local path
ok   q6k video-motion-tone-joint-only: explicit use_audio_in_video=false is byte-identical to omitted visual-only encoding
ok   q6k video-chord-gradient-joint-text-mp4 use_audio_in_video=true: HTTP 200 dim=1024 finite=true tokens=188 norm=0.999908 cosine_vs_official=0.997465 gate=0.995000
ok   q6k video-chord-gradient-joint-text-mp4 use_audio_in_video=false/omitted: HTTP 200 dim=1024 finite=true tokens=38 norm=1.000053 cosine_vs_official=0.998072 gate=0.995000
ok   q6k video-chord-gradient-joint-text-mp4: audio-track toggle yields distinct vectors (joint vs visual cosine=0.697396)
ok   q6k video-chord-gradient-joint-text-mp4: explicit use_audio_in_video=false is byte-identical to omitted visual-only encoding
ok   q6k: joint video request logs report use_audio_in_video=true, CPU vision+audio towers and private ANE+CPU trunk
ok   q6k: dual-mount service shuts down cleanly on SIGTERM (exit 0)

[real service missing-tower control text-only: BF16 text pack with honest 501 matrix]
ok   single-text-only: real ghost-ane-embed reached /health 200; log=/tmp/ghostane-t54b-tmp/ghostane-t54b-bb-MsodeR/service-single-text-only.log
ok   single-text-only: startup log reports the exact loaded/unavailable tower set
ok   single-text-only: GET /props HTTP 200 and repeat deterministic
ok   single-text-only: modalities/towers honest for text-only and source_dtype=bf16-gguf
ok   single-text-only: weight_source_files, aggregate fingerprint and all 5 IndexSignatures match the loaded companion set
ok   single-text-only: vision_source honest for text-only
ok   single-text-only: audio_resource presence/identity honest for text-only
ok   single-text-only: /v1/models mirrors modalities and fingerprint for text-only
ok   single-text-only: text-only vector/usage match dual-mount exactly with isolated index_signature
ok   single-text-only: image request returns HTTP 501 body={"error":"image input is not available: this WeMM instance has no vision tower loaded (no model.visual.* weights or --mmproj vision resource); text-only serving remains available"}
ok   single-text-only: audio request returns HTTP 501 body={"error":"audio input is not available: no WeMM audio tower is loaded (a WeMM safetensors model directory is missing model.audio.* weights, or a WeMM GGUF text pack was started without -mm/--mmproj <a
ok   single-text-only: interleaved image+audio request returns HTTP 501 body={"error":"image input is not available: this WeMM model directory has no vision weights (model.visual.* tensors); text-only serving remains available"}
ok   single-text-only: visual-only video request returns HTTP 501 body={"error":"video input is not available: this WeMM instance has no vision tower loaded (no model.visual.* weights or --mmproj vision resource); text-only serving remains available"}
ok   single-text-only: video use_audio_in_video=true request returns HTTP 501 body={"error":"video input is not available: this WeMM model directory has no vision weights (model.visual.* tensors); use_audio_in_video=true requires both vision and audio towers"}
ok   single-text-only: text response after missing-tower rejections is byte-identical to before
ok   single-text-only: service shuts down cleanly on SIGTERM (exit 0)

[real service missing-tower control vision-only: BF16 text pack with honest 501 matrix]
ok   single-vision-only: real ghost-ane-embed reached /health 200; log=/tmp/ghostane-t54b-tmp/ghostane-t54b-bb-MsodeR/service-single-vision-only.log
ok   single-vision-only: startup log reports the exact loaded/unavailable tower set
ok   single-vision-only: GET /props HTTP 200 and repeat deterministic
ok   single-vision-only: modalities/towers honest for vision-only and source_dtype=bf16-gguf
ok   single-vision-only: weight_source_files, aggregate fingerprint and all 5 IndexSignatures match the loaded companion set
ok   single-vision-only: vision_source honest for vision-only
ok   single-vision-only: audio_resource presence/identity honest for vision-only
ok   single-vision-only: /v1/models mirrors modalities and fingerprint for vision-only
ok   single-vision-only: text-only vector/usage match dual-mount exactly with isolated index_signature
ok   single-vision-only image-square-only: HTTP 200 dim=1024 finite=true tokens=70 norm=1.000225 cosine_vs_official=0.999953 gate=0.999000
ok   single-vision-only: image vector/usage match dual-mount exactly with isolated index_signature
ok   single-vision-only visual-only video: HTTP 200 dim=1024 finite=true tokens=18 norm=1.000009 cosine_vs_official=0.999856 gate=0.999000
ok   single-vision-only: visual-only video vector/usage match dual-mount exactly with isolated index_signature
ok   single-vision-only: audio request returns HTTP 501 body={"error":"audio input is not available: no WeMM audio tower is loaded (a WeMM safetensors model directory is missing model.audio.* weights, or a WeMM GGUF text pack was started without -mm/--mmproj <a
ok   single-vision-only: interleaved image+audio request returns HTTP 501 body={"error":"audio input is not available: this WeMM model directory has no audio tower weights (model.audio.* tensors); other modalities remain available"}
ok   single-vision-only: video use_audio_in_video=true request returns HTTP 501 body={"error":"video audio track input is not available: this WeMM model directory has no audio tower weights (model.audio.* tensors); use_audio_in_video=true requires both vision and audio towers; other m
ok   single-vision-only: text response after missing-tower rejections is byte-identical to before
ok   single-vision-only: image request recovers exact vector/usage after 501 rejections (isolated index_signature)
ok   single-vision-only: service shuts down cleanly on SIGTERM (exit 0)

[real service missing-tower control audio-only: BF16 text pack with honest 501 matrix]
ok   single-audio-only: real ghost-ane-embed reached /health 200; log=/tmp/ghostane-t54b-tmp/ghostane-t54b-bb-MsodeR/service-single-audio-only.log
ok   single-audio-only: startup log reports the exact loaded/unavailable tower set
ok   single-audio-only: GET /props HTTP 200 and repeat deterministic
ok   single-audio-only: modalities/towers honest for audio-only and source_dtype=bf16-gguf
ok   single-audio-only: weight_source_files, aggregate fingerprint and all 5 IndexSignatures match the loaded companion set
ok   single-audio-only: vision_source honest for audio-only
ok   single-audio-only: audio_resource presence/identity honest for audio-only
ok   single-audio-only: /v1/models mirrors modalities and fingerprint for audio-only
ok   single-audio-only: text-only vector/usage match dual-mount exactly with isolated index_signature
ok   single-audio-only audio-tone-short-only: HTTP 200 dim=1024 finite=true tokens=162 norm=0.999904 cosine_vs_official=0.999588 gate=0.999000
ok   single-audio-only: audio vector/usage match dual-mount exactly with isolated index_signature (--audio-mmproj alone)
ok   single-audio-only: image request returns HTTP 501 body={"error":"image input is not available: this WeMM instance has no vision tower loaded (no model.visual.* weights or --mmproj vision resource); text-only serving remains available"}
ok   single-audio-only: interleaved image+audio request returns HTTP 501 body={"error":"image input is not available: this WeMM model directory has no vision weights (model.visual.* tensors); text-only serving remains available"}
ok   single-audio-only: visual-only video request returns HTTP 501 body={"error":"video input is not available: this WeMM instance has no vision tower loaded (no model.visual.* weights or --mmproj vision resource); text-only serving remains available"}
ok   single-audio-only: video use_audio_in_video=true request returns HTTP 501 body={"error":"video input is not available: this WeMM model directory has no vision weights (model.visual.* tensors); use_audio_in_video=true requires both vision and audio towers"}
ok   single-audio-only: text response after missing-tower rejections is byte-identical to before
ok   single-audio-only: audio request recovers exact vector/usage after 501 rejections (isolated index_signature)
ok   single-audio-only: service shuts down cleanly on SIGTERM (exit 0)
ok   read-only source files (text packs, vision mmproj, audio GGUF) unchanged: size/mode/mtime/inode/SHA-256

166 checks, 0 failures
```

## 7. 复现命令

- 详见 [tools/t54b_reference/README.md](../../tools/t54b_reference/README.md)。只读外部源路径、构建与全部真实进程采集/独立 numpy 复核/渲染/IOReg 命令及 CTest 目标均在该 README 中逐条列出；引擎运行时不依赖 Python 或 ffmpeg。
