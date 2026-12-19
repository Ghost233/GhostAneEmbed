# T44b Omni GGUF 音频资源证据（WeMM-Embedding-Omni-0.9B）

- 工单：GhostAneEmbed #59 [T44b] Omni GGUF audio resource；Timeline tree=tree-612fa460725aa93b，tasks=issue-59。
- 分支：issue/59-t44b-wemm-gguf-audio（隔离 worktree；主 checkout、官方源 safetensors、语言 GGUF 与音频 GGUF 全程只读）。
- 采集时间（UTC）：2026-12-19T04:36:57.176526+00:00；主机：macOS-27.2.1-arm64-arm-64bit / arm64。
- 原生二进制：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t44b-wemm-gguf-audio/build/ghost-ane-embed`，SHA-256 `c43fe58d50b98a42ef84be0536003cc1ff0fcd058d8d72168700c635e6591fc1`。原生 C++20/ObjC++ 引擎；运行时零 Python/ffmpeg 子进程与零私有 AppleNeuralEngine.framework 链接；Python 仅用于外部官方参考、证据采集与独立 numpy 复核。

## 输入版本、配置、实际档位与来源

- 语言 GGUF 文本包：`/Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf`，1204521312 bytes，mode 0o444，SHA-256 `08171cda2db1d6f0d1a52d22ca527ad6f7b17b7ce5becec771fe4de3dafa1b9b`（官方 tencent/WeMM-Embedding-Omni-0.9B-GGUF language-Q6_K.gguf；source_dtype=q6_k-gguf）。
- 独立音频 GGUF 资源：`/Volumes/外挂/cache/wemm-gguf-audio/audio.gguf`，216005024 bytes，mode 0o444，SHA-256 `7fc0a6d5a8c1b11d533663dfa969526e0d77e8635e8245930310eb73124f54ab`（官方 tencent/WeMM-Embedding-Omni-0.9B-GGUF audio.gguf；与 HF LFS oid 7fc0a6d5…f54ab 一致；`--mmproj` / `-mm` 显式传入）。
- 音频 GGUF 实际结构：GGUF v3，architecture=`wemm_audio`，protocol=`wemm_embedding_whisper30_qformer_v1`，`wemm.audio.config` 为 Whisper-30/Q-Former JSON（768 维、12 Whisper 层 + 2 Q-Former 层、80 mel、1500 帧、out 1024、second_per_window=stride=0.2），244 张量（97 F16 + 147 F32；96 个 2-D F16 权重 + q_tokens F16 + 147 F32 bias/norm），upstream source_config_sha256=`5964df503a1b487f9e9c184d2e7805da029578095295616f8d29de05de366c93`。
- 官方参考向量（外部独立采集，复用 T41）：`tools/wemm_audio_reference/references/WeMM-Embedding-Omni-0.9B-audio`，manifest SHA-256 `994ba7997d748200f1d003b8a7bbb716adc765d3d37e05763ae36ad2c8523abf`；9 个用例；torch 2.14.1 / transformers 5.11.0；参考设备 cpu / float32；音频塔参数 dtypes=['torch.float32']（官方 BF16 safetensors 升位 FP32 前向）。
- 实际档位：文本主干 24 层（18 GDN + 6 full_attention）全部线性投影/MLP 在真实私有 ANE（profile=`ane-fp16+cpu-fp32`，64-token 桶，96 个常驻 kernel）；GDN 递推/注意力 softmax/门控/RoPE/RMSNorm/池化在 CPU FP32 辅助。音频塔（Whisper 12 层 + 2 层 Q-Former + audio_proj 768→1024，244 张量，431,389,696 FP32 bytes）在 **CPU FP32**（Accelerate cblas_sgemm + 标量 FP32 数学）执行；文本主干实际使用 ANE，音频塔从不虚报为 ANE/GPU。
- 模态声明：`modalities=[text,audio]`；`vision`=`available:false, loaded:false, state:unavailable`；不声明 image/video，不读取视觉资源。音频资源来源以 `audio_resource` 对象暴露（format/architecture/protocol/source_dtype/file/sha256/config_sha256/source_config_sha256/weight_source/profile/compute_units/whisper_layers/qformer_layers/weight_tensors/weight_bytes_fp32/resource_bytes）。`weight_source_files` 同时包含语言 GGUF 与 audio.gguf 的 SHA-256，聚合 `weight_source_sha256` 覆盖二者。

## 汇总

- 真实服务能力审计：props/models 200，props 重复请求逐字节一致=True；28/28 项能力/来源元数据检查通过；all_passed=True。
- 正例（9 个官方音频参考用例 × 本地路径/data URI）：全部 HTTP 200 且有限值、1024 维、L2 范数误差 ≤0.005、path 与 data URI 响应逐字节一致；最终嵌入对官方 PyTorch FP32 余弦最小 0.996214118（门限 ≥0.995：官方 language-Q6_K 为已量化文本源按口径 ≥0.995；离线 F16 audio 塔单独对官方音频参考 ≥0.999）；usage.prompt_tokens 等于官方 token_count 逐项一致。
- 审计：独立 numpy 复核 ALL_PASSED=True。
- CLI 资源拒绝/错配诊断：7/7 通过（全部 exit 1 且 stderr 命中预期诊断，不进入 ANE 工作）。
- 请求侧拒绝/恢复：9/9 通过；拒绝后有效首音 200 且与最初冷启动首音响应逐字节一致=True；纯文本前后逐字节一致=True。
- 缺失音频资源降级（无 -mm）：7/7 通过，modalities=[text]、vision/audio unavailable、文本 200、音频请求 HTTP 501 且诊断含 `-mm/--mmproj`；all_passed=True，exit=0。
- --pack-only（-m language -mm audio）：exit=0，status=ok，modalities=['text', 'audio']，prepared_towers=['text', 'audio']，audio_resource.architecture=wemm_audio，passed=True。
- 冷启动（新缓存目录）：ready_ms=13583.4，cache_hit=false/miss_prepared，log 见 2026-12-19T04:36:57.176526+00:00 对应 `.service-cold.log`；exit=0。
- 热启动（同缓存目录）：ready_ms=13927.9，cache_hit=true=True，首音响应与冷启动逐字节一致=True；exit=0。
- 源只读审计：采集前后语言 GGUF/音频 GGUF 的 size/mode/mtime_ns/SHA-256 全部一致=True；全部临时派生拒绝输入位于 work-dir，不写源、不入库。

## 1. 能力与音频来源元数据逐项核对（真实 /props 与 /v1/models）

| 检查项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| modalities | ["text", "audio"] | ["text", "audio"] | PASS |
| models_modalities | ["text", "audio"] | ["text", "audio"] | PASS |
| no_vision_modalities | "no image/video claimed" | ["text", "audio"] | PASS |
| text_tower_loaded | "text loaded" | {"available": true, "loaded": true, "state": "loaded"} | PASS |
| vision_tower_unavailable | "vision unavailable/false/unloaded" | {"available": false, "loaded": false, "state": "unavailable"} | PASS |
| audio_tower_loaded | "audio loaded" | {"available": true, "loaded": true, "state": "loaded"} | PASS |
| audio_resource_present | "available/loaded true" | {"available": true, "loaded": true, "format": "gguf", "architecture": "wemm_audio", "protocol": "wemm_embedding_whisper30_qformer_v1", "source_dtype": "f16-gguf", "file": "audio.gguf", "sha256": "7fc0a6d5a8c1b11d533663dfa969526e0d77e8635e8245930310eb73124f54ab", "config_sha256": "cada0a96aaed21516ba539ffadb2b905b72ae8ff233c0f8558cfc241d5c499c1", "source_config_sha256": "5964df503a1b487f9e9c184d2e7805da029578095295616f8d29de05de366c93", "weight_source": "read-only-f16-gguf-decoded-to-cpu-fp32", "profile": "cpu-fp32", "compute_units": "cpu", "whisper_layers": 12, "qformer_layers": 2, "weight_tensors": 244, "weight_bytes_fp32": 431389696, "resource_bytes": 216005024} | PASS |
| audio_resource.format | "gguf" | "gguf" | PASS |
| audio_resource.architecture | "wemm_audio" | "wemm_audio" | PASS |
| audio_resource.protocol | "wemm_embedding_whisper30_qformer_v1" | "wemm_embedding_whisper30_qformer_v1" | PASS |
| audio_resource.source_dtype | "f16-gguf" | "f16-gguf" | PASS |
| audio_resource.file | "audio.gguf" | "audio.gguf" | PASS |
| audio_resource.sha256 | "7fc0a6d5a8c1b11d533663dfa969526e0d77e8635e8245930310eb73124f54ab" | "7fc0a6d5a8c1b11d533663dfa969526e0d77e8635e8245930310eb73124f54ab" | PASS |
| audio_resource.source_config_sha256 | "5964df503a1b487f9e9c184d2e7805da029578095295616f8d29de05de366c93" | "5964df503a1b487f9e9c184d2e7805da029578095295616f8d29de05de366c93" | PASS |
| audio_resource.weight_source | "read-only-f16-gguf-decoded-to-cpu-fp32" | "read-only-f16-gguf-decoded-to-cpu-fp32" | PASS |
| audio_resource.profile | "cpu-fp32" | "cpu-fp32" | PASS |
| audio_resource.compute_units | "cpu" | "cpu" | PASS |
| audio_resource.whisper_layers | 12 | 12 | PASS |
| audio_resource.qformer_layers | 2 | 2 | PASS |
| audio_resource.weight_tensors | 244 | 244 | PASS |
| audio_resource.weight_bytes_fp32 | 431389696 | 431389696 | PASS |
| audio_resource.resource_bytes | 216005024 | 216005024 | PASS |
| audio_resource.config_sha256_is_64hex | "64 lowercase hex" | "cada0a96aaed21516ba539ffadb2b905b72ae8ff233c0f8558cfc241d5c499c1" | PASS |
| weight_source_files_contains_audio | "7fc0a6d5a8c1b11d533663dfa969526e0d77e8635e8245930310eb73124f54ab" | "7fc0a6d5a8c1b11d533663dfa969526e0d77e8635e8245930310eb73124f54ab" | PASS |
| weight_source_files_contains_language | "08171cda2db1d6f0d1a52d22ca527ad6f7b17b7ce5becec771fe4de3dafa1b9b" | "08171cda2db1d6f0d1a52d22ca527ad6f7b17b7ce5becec771fe4de3dafa1b9b" | PASS |
| weight_source_sha256_recomputed | "d4f90f327b2d7fa3378fdf79365bd5ea356ff480e9844139a7e5d4281814e4a8" | "d4f90f327b2d7fa3378fdf79365bd5ea356ff480e9844139a7e5d4281814e4a8" | PASS |
| models_mirror_audio_resource | {"available": true, "loaded": true, "format": "gguf", "architecture": "wemm_audio", "protocol": "wemm_embedding_whisper30_qformer_v1", "source_dtype": "f16-gguf", "file": "audio.gguf", "sha256": "7fc0a6d5a8c1b11d533663dfa969526e0d77e8635e8245930310eb73124f54ab", "config_sha256": "cada0a96aaed21516ba539ffadb2b905b72ae8ff233c0f8558cfc241d5c499c1", "source_config_sha256": "5964df503a1b487f9e9c184d2e7805da029578095295616f8d29de05de366c93", "weight_source": "read-only-f16-gguf-decoded-to-cpu-fp32", "profile": "cpu-fp32", "compute_units": "cpu", "whisper_layers": 12, "qformer_layers": 2, "weight_tensors": 244, "weight_bytes_fp32": 431389696, "resource_bytes": 216005024} | {"available": true, "loaded": true, "format": "gguf", "architecture": "wemm_audio", "protocol": "wemm_embedding_whisper30_qformer_v1", "source_dtype": "f16-gguf", "file": "audio.gguf", "sha256": "7fc0a6d5a8c1b11d533663dfa969526e0d77e8635e8245930310eb73124f54ab", "config_sha256": "cada0a96aaed21516ba539ffadb2b905b72ae8ff233c0f8558cfc241d5c499c1", "source_config_sha256": "5964df503a1b487f9e9c184d2e7805da029578095295616f8d29de05de366c93", "weight_source": "read-only-f16-gguf-decoded-to-cpu-fp32", "profile": "cpu-fp32", "compute_units": "cpu", "whisper_layers": 12, "qformer_layers": 2, "weight_tensors": 244, "weight_bytes_fp32": 431389696, "resource_bytes": 216005024} | PASS |
| source_dtype_text_pack | "q6_k-gguf" | "q6_k-gguf" | PASS |

## 2. 真实服务正例逐项结果（输入、预期、实际；独立 numpy 复核）

| 用例 | 音频 | 时长/块/tokens | canonical 输入 | 实际 HTTP 200 | 官方余弦 / max_abs | path=data URI | 判定 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| audio-tone-short-only | tone440_0.8s.wav | 1块/150 tokens，0.8000s | <\|audio\|> | tokens=162（官方 162），1024d，L2=1.000106620 | 0.997396254 / max_abs 0.0078125 | 是 | PASS |
| audio-speech-only | speech.wav | 1块/150 tokens，2.6707s | <\|audio\|> | tokens=162（官方 162），1024d，L2=1.000107442 | 0.999292728 / max_abs 0.00439453 | 是 | PASS |
| audio-text-then-appended | chord_1.6s.wav | 1块/150 tokens，1.6000s | a two-note synthetic chord <\|audio\|> | tokens=168（官方 168），1024d，L2=0.999986803 | 0.996989525 / max_abs 0.00854492 | 是 | PASS |
| audio-array-first-then-text | speech.wav | 1块/150 tokens，2.6707s | <\|audio\|> a short spoken passage | tokens=166（官方 166），1024d，L2=0.999981929 | 0.998891151 / max_abs 0.00488281 | 是 | PASS |
| audio-explicit-middle | tone440_0.8s.wav | 1块/150 tokens，0.8000s | before the tone <\|audio\|> after the tone | tokens=169（官方 169），1024d，L2=1.000116503 | 0.998421621 / max_abs 0.00578308 | 是 | PASS |
| audio-boundary-exact-5s | boundary_5.0s.wav | 1块/150 tokens，5.0000s | <\|audio\|> | tokens=162（官方 162），1024d，L2=0.999758834 | 0.997701677 / max_abs 0.0110168 | 是 | PASS |
| audio-boundary-5.2s | boundary_5.2s.wav | 1块/150 tokens，5.2000s | <\|audio\|> | tokens=168（官方 168），1024d，L2=1.000051437 | 0.996214118 / max_abs 0.00854492 | 是 | PASS |
| audio-boundary-10.2s | boundary_10.2s.wav | 1块/150 tokens，10.2000s | <\|audio\|> | tokens=175（官方 175），1024d，L2=1.000223505 | 0.999190307 / max_abs 0.00415039 | 是 | PASS |
| audio-long-30.2s-two-chunks | long_30.2s.wav | 2块/300 tokens，30.2000s | <\|audio\|> | tokens=353（官方 353），1024d，L2=0.999358728 | 0.999448650 / max_abs 0.00390625 | 是 | PASS |

独立 numpy 复核（`tools/t44b_reference/compare_vectors.py`，门限 ≥0.995）：ALL_PASSED=True

| 用例 | numpy 余弦 | numpy L2 范数 | tokens | path==data | 判定 |
| --- | --- | --- | --- | --- | --- |
| audio-tone-short-only | 0.997396254 | 1.00010662 | 162 | True | PASS |
| audio-speech-only | 0.999292728 | 1.00010744 | 162 | True | PASS |
| audio-text-then-appended | 0.996989525 | 0.99998680 | 168 | True | PASS |
| audio-array-first-then-text | 0.998891151 | 0.99998193 | 166 | True | PASS |
| audio-explicit-middle | 0.998421621 | 1.00011650 | 169 | True | PASS |
| audio-boundary-exact-5s | 0.997701677 | 0.99975883 | 162 | True | PASS |
| audio-boundary-5.2s | 0.996214118 | 1.00005144 | 168 | True | PASS |
| audio-boundary-10.2s | 0.999190307 | 1.00022351 | 175 | True | PASS |
| audio-long-30.2s-two-chunks | 0.999448650 | 0.99935873 | 353 | True | PASS |

### 延迟样本与单流有效吞吐（真实 HTTP 客户端墙钟，含解码/特征/音频塔/文本主干）

| 用例 | 样本 | min ms | p50 ms | p95 ms | p99 ms | 均值 ms | max ms | 单流有效吞吐 req/s | 首请求墙钟 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| audio-tone-short-only | 2 | 2894.3 | 2926.83 | 2956.13 | 2958.73 | 2926.8 | 2959.4 | 0.342 | 2994.3 |
| audio-speech-only | 2 | 2999.2 | 3086.71 | 3165.45 | 3172.45 | 3086.7 | 3174.2 | 0.324 | 2907.2 |
| audio-text-then-appended | 2 | 3203.5 | 3364.17 | 3508.78 | 3521.64 | 3364.2 | 3524.9 | 0.297 | 3252.7 |
| audio-array-first-then-text | 2 | 2925.0 | 3029.63 | 3123.77 | 3132.14 | 3029.6 | 3134.2 | 0.330 | 2896.4 |
| audio-explicit-middle | 2 | 2690.4 | 2699.62 | 2707.89 | 2708.62 | 2699.6 | 2708.8 | 0.370 | 2664.4 |
| audio-boundary-exact-5s | 2 | 2776.3 | 2812.56 | 2845.18 | 2848.08 | 2812.6 | 2848.8 | 0.356 | 2669.9 |
| audio-boundary-5.2s | 2 | 3148.2 | 3168.71 | 3187.16 | 3188.81 | 3168.7 | 3189.2 | 0.316 | 3172.0 |
| audio-boundary-10.2s | 2 | 2895.7 | 3109.86 | 3302.61 | 3319.75 | 3109.9 | 3324.0 | 0.322 | 2954.0 |
| audio-long-30.2s-two-chunks | 1 | 7190.8 | 7190.81 | 7190.81 | 7190.81 | 7190.8 | 7190.8 | 0.139 | 6739.6 |

## 3. 资源拒绝/错配诊断（真实 CLI，启动即失败，验证不进入正常服务）

| 场景 | 命令 | 预期 | 实际输出（尾部） | 判定 |
| --- | --- | --- | --- | --- |
| missing-audio-path | ./build/ghost-ane-embed -m /Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf -mm /Volumes/外挂/cache/ghostane-t44b-evidence-work/rejections-20261219T043657Z/missing-audio.gguf --host 127.0.0.1 --port 55172 --cache-dir /Volumes/外挂/cache/ghostane-t44b-evidence-work/rejections-20261219T043657Z/cache | {"exit_code": 1, "stderr_contains": ["WeMM audio GGUF resource rejected", "cannot open model file"]} | exit=1，338.2 ms ghost-ane-embed: WeMM audio GGUF resource rejected: cannot open model file '/Volumes/外挂/cache/ghostane-t44b-evidence-work/rejections-20261219T043657Z/missing-audio.gguf': No such file or directory  | PASS |
| language-pack-as-audio-resource | ./build/ghost-ane-embed -m /Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf -mm /Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf --host 127.0.0.1 --port 55177 --cache-dir /Volumes/外挂/cache/ghostane-t44b-evidence-work/rejections-20261219T043657Z/cache | {"exit_code": 1, "stderr_contains": ["unsupported WeMM audio GGUF architecture", "general.architecture='qwen35'", "expected 'wemm_audio'"]} | exit=1，355.3 ms ghost-ane-embed: WeMM audio GGUF resource '/Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf' rejected: unsupported WeMM audio GGUF architecture: general.architecture='qwen35' (expected 'wemm_audio' for an audio projection resource; vision mmproj/other GGUF packs are rejected by the audio importer)  | PASS |
| wrong-architecture-audio | ./build/ghost-ane-embed -m /Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf -mm /Volumes/外挂/cache/ghostane-t44b-evidence-work/rejections-20261219T043657Z/wrong-arch.gguf --host 127.0.0.1 --port 55178 --cache-dir /Volumes/外挂/cache/ghostane-t44b-evidence-work/rejections-20261219T043657Z/cache | {"exit_code": 1, "stderr_contains": ["unsupported WeMM audio GGUF architecture", "general.architecture='clip_audio'"]} | exit=1，285.8 ms ghost-ane-embed: WeMM audio GGUF resource '/Volumes/外挂/cache/ghostane-t44b-evidence-work/rejections-20261219T043657Z/wrong-arch.gguf' rejected: unsupported WeMM audio GGUF architecture: general.architecture='clip_audio' (expected 'wemm_audio' for an audio projection resource; vision mmproj/other GGUF packs are rejected by the audio importer)  | PASS |
| wrong-protocol-audio | ./build/ghost-ane-embed -m /Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf -mm /Volumes/外挂/cache/ghostane-t44b-evidence-work/rejections-20261219T043657Z/wrong-protocol.gguf --host 127.0.0.1 --port 55181 --cache-dir /Volumes/外挂/cache/ghostane-t44b-evidence-work/rejections-20261219T043657Z/cache | {"exit_code": 1, "stderr_contains": ["unsupported WeMM audio GGUF protocol", "wemm_embedding_whisper30_qformer_v2"]} | exit=1，284.8 ms ghost-ane-embed: WeMM audio GGUF resource '/Volumes/外挂/cache/ghostane-t44b-evidence-work/rejections-20261219T043657Z/wrong-protocol.gguf' rejected: unsupported WeMM audio GGUF protocol: wemm.audio.protocol='wemm_embedding_whisper30_qformer_v2' (expected 'wemm_embedding_whisper30_qformer_v1')  | PASS |
| extra-tensor-audio | ./build/ghost-ane-embed -m /Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf -mm /Volumes/外挂/cache/ghostane-t44b-evidence-work/rejections-20261219T043657Z/extra-tensor.gguf --host 127.0.0.1 --port 55185 --cache-dir /Volumes/外挂/cache/ghostane-t44b-evidence-work/rejections-20261219T043657Z/cache | {"exit_code": 1, "stderr_contains": ["unexpected tensor 'a.audio_proj.biax'"]} | exit=1，290.9 ms ghost-ane-embed: WeMM audio GGUF resource '/Volumes/外挂/cache/ghostane-t44b-evidence-work/rejections-20261219T043657Z/extra-tensor.gguf' rejected: WeMM audio GGUF resource contains unexpected tensor 'a.audio_proj.biax' (type F32); expected the exact 244-tensor wemm_audio inventory (vision/non-audio/extras are rejected)  | PASS |
| truncated-audio | ./build/ghost-ane-embed -m /Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf -mm /Volumes/外挂/cache/ghostane-t44b-evidence-work/rejections-20261219T043657Z/truncated-audio.gguf --host 127.0.0.1 --port 55187 --cache-dir /Volumes/外挂/cache/ghostane-t44b-evidence-work/rejections-20261219T043657Z/cache | {"exit_code": 1, "stderr_contains": ["WeMM audio GGUF resource rejected", "exceeds file size"]} | exit=1，264.4 ms ghost-ane-embed: WeMM audio GGUF resource rejected: '/Volumes/外挂/cache/ghostane-t44b-evidence-work/rejections-20261219T043657Z/truncated-audio.gguf': GGUF tensor 'a.audio_proj.weight' data range [23456, 1596320) exceeds file size 1048576  | PASS |
| non-gguf-magic | ./build/ghost-ane-embed -m /Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf -mm /Volumes/外挂/cache/ghostane-t44b-evidence-work/rejections-20261219T043657Z/not-gguf.bin --host 127.0.0.1 --port 55188 --cache-dir /Volumes/外挂/cache/ghostane-t44b-evidence-work/rejections-20261219T043657Z/cache | {"exit_code": 1, "stderr_contains": ["WeMM audio GGUF resource rejected", "bad magic"]} | exit=1，277.5 ms ghost-ane-embed: WeMM audio GGUF resource rejected: '/Volumes/外挂/cache/ghostane-t44b-evidence-work/rejections-20261219T043657Z/not-gguf.bin' is not a GGUF file (bad magic)  | PASS |

说明：缺失张量的原生 inventory 拒绝（命名 `a.audio_proj.bias`）、低精度辅助张量误量化、错形状、不支持 dtype、非有限值/F16 解码等由纯 C++ `wemm_gguf_audio_tests` 覆盖（见 §6 日志）；上表为真实引擎进程在启动阶段的对应拒绝证据。

## 4. 请求侧拒绝、视觉未声明与恢复

| 场景 | 请求 | 预期 | 实际 HTTP/错误体 | 判定 |
| --- | --- | --- | --- | --- |
| remote-http | {"input": {"audio": "http://example.com/a.wav"}} | {"http_status": 400, "body_contains": ["remote", "never downloads"]} | {"http_status": 400, "body": "{\"error\":\"remote audio URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local audio file path or data:audio/...;base64,... URI\"}"} | PASS |
| remote-https | {"input": {"audio": "https://example.com/a.wav"}} | {"http_status": 400, "body_contains": ["remote", "never downloads"]} | {"http_status": 400, "body": "{\"error\":\"remote audio URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local audio file path or data:audio/...;base64,... URI\"}"} | PASS |
| missing-local-file | {"input": {"audio": "/definitely/missing/t44b-audio.wav"}} | {"http_status": 400, "body_contains": ["not found"]} | {"http_status": 400, "body": "{\"error\":\"audio input rejected: audio file not found or is not a regular file: '/definitely/missing/t44b-audio.wav'\"}"} | PASS |
| corrupt-local-file | {"input": {"audio": "/Volumes/外挂/cache/ghostane-t44b-evidence-work/corrupt_audio.wav"}} | {"http_status": 400, "body_contains": ["audio input rejected"]} | {"http_status": 400, "body": "{\"error\":\"audio input rejected: audio decode rejected: cannot open media (ExtAudioFileOpen failed (AudioToolbox OSStatus 1954115647))\"}"} | PASS |
| corrupt-data-uri | {"input": {"audio": "data:audio/wav;base64,bm90IGFuIGF1ZGlv"}} | {"http_status": 400, "body_contains": ["audio input rejected"]} | {"http_status": 400, "body": "{\"error\":\"audio input rejected: cannot open audio data URI: AudioFileOpenWithCallbacks failed (AudioToolbox OSStatus 1954115647)\"}"} | PASS |
| unsupported-uri-scheme | {"input": {"audio": "file:///tmp/t44b.wav"}} | {"http_status": 400, "body_contains": ["scheme"]} | {"http_status": 400, "body": "{\"error\":\"unsupported audio URI scheme: only local file paths and data:audio/...;base64,... data URIs are supported (HTTP 400)\"}"} | PASS |
| multiple-audio | {"input": {"audio": ["/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t44b-wemm-gguf-audio/tools/wemm_audio_reference/audio/tone440_0.8s.wav", "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t44b-wemm-gguf-audio/tools/wemm_audio_ | {"http_status": 400, "body_contains": ["multiple audio"]} | {"http_status": 400, "body": "{\"error\":\"multiple audio inputs are not supported in this build; 'audio' must be a single local path or data:audio/...;base64,... URI string\"}"} | PASS |
| too-long-over-360s | {"input": {"audio": "/Volumes/外挂/cache/ghostane-t44b-evidence-work/too_long_361s.wav"}} | {"http_status": 400, "body_contains": ["360"]} | {"http_status": 400, "body": "{\"error\":\"audio input rejected: audio duration exceeds the official 360-second max_audio_seconds limit\"}"} | PASS |
| image-not-claimed-without-vision | {"input": {"image": "/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t44b-wemm-gguf-audio/tools/wemm_audio_reference/wemm_vision_reference/images/square_gradient_96x96.png"}} | {"http_status": 501, "body_contains": ["image input is not available", "vision"]} | {"http_status": 501, "body": "{\"error\":\"image input is not available: no vision tower is loaded (a WeMM safetensors model directory is missing model.visual.* tensors, or a WeMM GGUF text pack has no vision resource loaded); text-only serving remains available\"}"} | PASS |

- 恢复：有效首音再次请求 status=200，与冷启动最初首音响应逐字节一致=True。
- 纯文本请求前后：before status=200 sha256=488ee9c0d88de086d2a1f07085bdd613ccc6867edae9507c5ec29cf1df5d945d；after status=200，逐字节一致=True。

## 5. 缺失音频资源时的诚实降级（同一语言 GGUF，不带 -mm）

| 检查项 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| textonly_modalities | ["text"] | ["text"] | PASS |
| textonly_models_modalities | ["text"] | ["text"] | PASS |
| textonly_vision_unavailable | "vision unavailable" | {"available": false, "loaded": false, "state": "unavailable"} | PASS |
| textonly_audio_unavailable | "audio unavailable" | {"available": false, "loaded": false, "state": "unavailable"} | PASS |
| textonly_no_audio_resource | "absent" | null | PASS |
| textonly_text_embedding_200 | "HTTP 200, same usage tokens, 1024 finite values, cosine>=0.9999 vs cold text response" | {"status": 200, "dims": 1024, "tokens": 6, "cold_tokens": 6, "cosine_vs_cold": 1.0000000000000002, "byte_identical": false, "sha256": "b68ec257ade615fb2d8fb42f6f533f145d618b319537867295f17c059a52d9cd"} | PASS |
| textonly_audio_request_501 | {"status": 501, "body_contains": ["audio input is not available", "-mm/--mmproj"]} | {"status": 501, "body": "{\"error\":\"audio input is not available: no WeMM audio tower is loaded (a WeMM safetensors model directory is missing model.audio.* weights, or a WeMM GGUF text pack was started without -mm/--mmproj <audio.gguf>); other modalities remain available\"}"} | PASS |

## 6. 离线原生计算段与真实黑盒测试记录

### 纯 C++ 单测（含官方 audio.gguf 只读探针）

```text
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
ok   missing-tensor: WeMM audio GGUF resource '/tmp/ghostane-t44b-tmp/ghostane-t44b-unit-q6lz11/missing-tensor.gguf' rejected: WeMM audio GGUF resource is missing tensor 'a.audio_proj.bias' (canonical 'model.audio.audio_proj.bias')
ok   extra-vision-tensor: WeMM audio GGUF resource '/tmp/ghostane-t44b-tmp/ghostane-t44b-unit-q6lz11/extra-vision-tensor.gguf' rejected: WeMM audio GGUF resource contains unexpected tensor 'v.blk.0.attn_q.weight' (type F16); expected the exact 244-tensor wemm_audio inventory (vision/non-audio/extras are rejected)
ok   wrong-shape: WeMM audio GGUF resource '/tmp/ghostane-t44b-tmp/ghostane-t44b-unit-q6lz11/wrong-shape.gguf' rejected: tensor 'a.conv1.weight' (canonical 'model.audio.conv1.weight') has shape [3, 80, 512], expected [3, 80, 768] ([768, 80, 3] canonical)
ok   quantized-bias-rejected: WeMM audio GGUF resource '/tmp/ghostane-t44b-tmp/ghostane-t44b-unit-q6lz11/quantized-bias-rejected.gguf' rejected: tensor 'a.layer_norm.bias' (canonical 'model.audio.layer_norm.bias') is a norm/bias/auxiliary tensor and must remain high precision F32/F16/BF16; found Q8_0
ok   unsupported-type: WeMM audio GGUF resource rejected: '/tmp/ghostane-t44b-tmp/ghostane-t44b-unit-q6lz11/unsupported-type.gguf': GGUF tensor 'a.audio_proj.weight' has unsupported ggml type type_99 (code 99); GGUF import supports F32, F16, BF16, Q8_0 and K-quant Q2_K, Q3_K, Q4_K, Q5_K, Q6_K
ok   quantized-q-tokens-rejected: WeMM audio GGUF resource '/tmp/ghostane-t44b-tmp/ghostane-t44b-unit-q6lz11/quantized-q-tokens-rejected.gguf' rejected: tensor 'a.q_tokens' (canonical 'model.audio.q_tokens') is a norm/bias/auxiliary tensor and must remain high precision F32/F16/BF16; found Q8_0
ok   wrong-architecture: WeMM audio GGUF resource '/tmp/ghostane-t44b-tmp/ghostane-t44b-unit-q6lz11/wrong-architecture.gguf' rejected: unsupported WeMM audio GGUF architecture: general.architecture='qwen35' (expected 'wemm_audio' for an audio projection resource; vision mmproj/other GGUF packs are rejected by the audio importer)
ok   wrong-protocol: WeMM audio GGUF resource '/tmp/ghostane-t44b-tmp/ghostane-t44b-unit-q6lz11/wrong-protocol.gguf' rejected: unsupported WeMM audio GGUF protocol: wemm.audio.protocol='wemm_embedding_whisper30_qformer_v2' (expected 'wemm_embedding_whisper30_qformer_v1')
ok   bad magic rejected: WeMM audio GGUF resource rejected: '/tmp/ghostane-t44b-tmp/ghostane-t44b-unit-q6lz11/bad-magic.gguf' is not a GGUF file (bad magic)
ok   truncated audio GGUF rejected: WeMM audio GGUF resource rejected: '/tmp/ghostane-t44b-tmp/ghostane-t44b-unit-q6lz11/truncated.gguf': GGUF tensor 'a.audio_proj.bias' data range [216000864, 216004960) exceeds file size 216000864
ok   missing --mmproj path rejected clearly: WeMM audio GGUF resource rejected: cannot open model file '/tmp/ghostane-t44b-tmp/ghostane-t44b-unit-q6lz11/missing.gguf': No such file or directory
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
```

### 离线音频塔对官方 T41 参考（零 ANE、零真实进程）

```text
ok   audio-tone-short-only: GGUF-tokenizer input_ids match official exactly (162 tokens, trailing <embedding>=248077)
ok   audio-tone-short-only: 3-D MRoPE position ids match official [3,1,L]
ok   audio-tone-short-only: GGUF audio tower Whisper+Q-Former+audio_proj output shape matches official
ok   audio-tone-short-only: audio_embeds vs official FP32 flat cosine=1.000000 token_min=1.000000 max_abs=0.000031 (gate >=0.999 high-precision F16 source)
     audio-tone-short-only: GGUF tower conv=22.737 whisper=1520.603 qformer=22.499 proj=0.732 forward=1566.663 ms
ok   audio-speech-only: native AudioToolbox decode yields official 42732 samples
ok   audio-speech-only: native Whisper log-mel features [chunks=1,80,3000]
ok   audio-speech-only: audio_features vs official FP32 cosine=1.000000
ok   audio-speech-only: standalone audio grouping matches official processor (1 groups, 150 pads)
ok   audio-speech-only: GGUF-tokenizer input_ids match official exactly (162 tokens, trailing <embedding>=248077)
ok   audio-speech-only: 3-D MRoPE position ids match official [3,1,L]
ok   audio-speech-only: GGUF audio tower Whisper+Q-Former+audio_proj output shape matches official
ok   audio-speech-only: audio_embeds vs official FP32 flat cosine=1.000000 token_min=1.000000 max_abs=0.000044 (gate >=0.999 high-precision F16 source)
     audio-speech-only: GGUF tower conv=18.313 whisper=1605.622 qformer=43.300 proj=0.659 forward=1667.911 ms
ok   audio-text-then-appended: native AudioToolbox decode yields official 25600 samples
ok   audio-text-then-appended: native Whisper log-mel features [chunks=1,80,3000]
ok   audio-text-then-appended: audio_features vs official FP32 cosine=1.000000
ok   audio-text-then-appended: standalone audio grouping matches official processor (1 groups, 150 pads)
ok   audio-text-then-appended: GGUF-tokenizer input_ids match official exactly (168 tokens, trailing <embedding>=248077)
ok   audio-text-then-appended: 3-D MRoPE position ids match official [3,1,L]
ok   audio-text-then-appended: GGUF audio tower Whisper+Q-Former+audio_proj output shape matches official
ok   audio-text-then-appended: audio_embeds vs official FP32 flat cosine=1.000000 token_min=1.000000 max_abs=0.000030 (gate >=0.999 high-precision F16 source)
     audio-text-then-appended: GGUF tower conv=20.888 whisper=1697.935 qformer=24.181 proj=0.582 forward=1743.598 ms
ok   audio-array-first-then-text: native AudioToolbox decode yields official 42732 samples
ok   audio-array-first-then-text: native Whisper log-mel features [chunks=1,80,3000]
ok   audio-array-first-then-text: audio_features vs official FP32 cosine=1.000000
ok   audio-array-first-then-text: standalone audio grouping matches official processor (1 groups, 150 pads)
ok   audio-array-first-then-text: GGUF-tokenizer input_ids match official exactly (166 tokens, trailing <embedding>=248077)
ok   audio-array-first-then-text: 3-D MRoPE position ids match official [3,1,L]
ok   audio-array-first-then-text: GGUF audio tower Whisper+Q-Former+audio_proj output shape matches official
ok   audio-array-first-then-text: audio_embeds vs official FP32 flat cosine=1.000000 token_min=1.000000 max_abs=0.000044 (gate >=0.999 high-precision F16 source)
     audio-array-first-then-text: GGUF tower conv=14.140 whisper=1240.927 qformer=19.435 proj=0.397 forward=1274.914 ms
ok   audio-explicit-middle: native AudioToolbox decode yields official 12800 samples
ok   audio-explicit-middle: native Whisper log-mel features [chunks=1,80,3000]
ok   audio-explicit-middle: audio_features vs official FP32 cosine=1.000000
ok   audio-explicit-middle: standalone audio grouping matches official processor (1 groups, 150 pads)
ok   audio-explicit-middle: GGUF-tokenizer input_ids match official exactly (169 tokens, trailing <embedding>=248077)
ok   audio-explicit-middle: 3-D MRoPE position ids match official [3,1,L]
ok   audio-explicit-middle: GGUF audio tower Whisper+Q-Former+audio_proj output shape matches official
ok   audio-explicit-middle: audio_embeds vs official FP32 flat cosine=1.000000 token_min=1.000000 max_abs=0.000031 (gate >=0.999 high-precision F16 source)
     audio-explicit-middle: GGUF tower conv=16.082 whisper=1152.784 qformer=21.446 proj=0.354 forward=1190.716 ms
ok   audio-boundary-exact-5s: native AudioToolbox decode yields official 80000 samples
ok   audio-boundary-exact-5s: native Whisper log-mel features [chunks=1,80,3000]
ok   audio-boundary-exact-5s: audio_features vs official FP32 cosine=1.000000
ok   audio-boundary-exact-5s: standalone audio grouping matches official processor (1 groups, 150 pads)
ok   audio-boundary-exact-5s: GGUF-tokenizer input_ids match official exactly (162 tokens, trailing <embedding>=248077)
ok   audio-boundary-exact-5s: 3-D MRoPE position ids match official [3,1,L]
ok   audio-boundary-exact-5s: GGUF audio tower Whisper+Q-Former+audio_proj output shape matches official
ok   audio-boundary-exact-5s: audio_embeds vs official FP32 flat cosine=1.000000 token_min=1.000000 max_abs=0.000022 (gate >=0.999 high-precision F16 source)
     audio-boundary-exact-5s: GGUF tower conv=15.498 whisper=1134.998 qformer=15.971 proj=0.316 forward=1166.792 ms
ok   audio-boundary-5.2s: native AudioToolbox decode yields official 83200 samples
ok   audio-boundary-5.2s: native Whisper log-mel features [chunks=1,80,3000]
ok   audio-boundary-5.2s: audio_features vs official FP32 cosine=1.000000
ok   audio-boundary-5.2s: standalone audio grouping matches official processor (2 groups, 150 pads)
ok   audio-boundary-5.2s: GGUF-tokenizer input_ids match official exactly (168 tokens, trailing <embedding>=248077)
ok   audio-boundary-5.2s: 3-D MRoPE position ids match official [3,1,L]
ok   audio-boundary-5.2s: GGUF audio tower Whisper+Q-Former+audio_proj output shape matches official
ok   audio-boundary-5.2s: audio_embeds vs official FP32 flat cosine=1.000000 token_min=1.000000 max_abs=0.000034 (gate >=0.999 high-precision F16 source)
     audio-boundary-5.2s: GGUF tower conv=19.418 whisper=1246.471 qformer=18.788 proj=0.809 forward=1285.504 ms
ok   audio-boundary-10.2s: native AudioToolbox decode yields official 163200 samples
ok   audio-boundary-10.2s: native Whisper log-mel features [chunks=1,80,3000]
ok   audio-boundary-10.2s: audio_features vs official FP32 cosine=1.000000
ok   audio-boundary-10.2s: standalone audio grouping matches official processor (3 groups, 150 pads)
ok   audio-boundary-10.2s: GGUF-tokenizer input_ids match official exactly (175 tokens, trailing <embedding>=248077)
ok   audio-boundary-10.2s: 3-D MRoPE position ids match official [3,1,L]
ok   audio-boundary-10.2s: GGUF audio tower Whisper+Q-Former+audio_proj output shape matches official
ok   audio-boundary-10.2s: audio_embeds vs official FP32 flat cosine=1.000000 token_min=1.000000 max_abs=0.000047 (gate >=0.999 high-precision F16 source)
     audio-boundary-10.2s: GGUF tower conv=19.742 whisper=1233.504 qformer=19.868 proj=0.338 forward=1273.462 ms
ok   audio-long-30.2s-two-chunks: native AudioToolbox decode yields official 483200 samples
ok   audio-long-30.2s-two-chunks: native Whisper log-mel features [chunks=2,80,3000]
ok   audio-long-30.2s-two-chunks: audio_features vs official FP32 cosine=1.000000
ok   audio-long-30.2s-two-chunks: standalone audio grouping matches official processor (7 groups, 300 pads)
ok   audio-long-30.2s-two-chunks: GGUF-tokenizer input_ids match official exactly (353 tokens, trailing <embedding>=248077)
ok   audio-long-30.2s-two-chunks: 3-D MRoPE position ids match official [3,1,L]
ok   audio-long-30.2s-two-chunks: GGUF audio tower Whisper+Q-Former+audio_proj output shape matches official
ok   audio-long-30.2s-two-chunks: audio_embeds vs official FP32 flat cosine=1.000000 token_min=1.000000 max_abs=0.000042 (gate >=0.999 high-precision F16 source)
     audio-long-30.2s-two-chunks: GGUF tower conv=36.620 whisper=2498.696 qformer=47.669 proj=0.867 forward=2583.885 ms

T44b offline summary: min_flat_cos=1.000000000 min_token_cos=0.999999999 max_abs=4.74452972e-05 tower_load_ms=595.615
79 checks, 0 failures
```

### 真实进程黑盒测试

```text
ok   text-only request with audio resource loaded is HTTP 200
ok   audio-tone-short-only: local path HTTP 200, tokens=162 dim=1024 finite, L2 norm=1.000107, cosine_vs_official=0.997396, max_abs=0.007812, gate=0.995000 (q6_k-gguf)
ok   audio-tone-short-only: data:audio/wav;base64 URI returns byte-identical response to local path
ok   audio-speech-only: local path HTTP 200, tokens=162 dim=1024 finite, L2 norm=1.000107, cosine_vs_official=0.999293, max_abs=0.004395, gate=0.995000 (q6_k-gguf)
ok   audio-speech-only: data:audio/wav;base64 URI returns byte-identical response to local path
ok   audio-text-then-appended: local path HTTP 200, tokens=168 dim=1024 finite, L2 norm=0.999987, cosine_vs_official=0.996990, max_abs=0.008545, gate=0.995000 (q6_k-gguf)
ok   audio-text-then-appended: data:audio/wav;base64 URI returns byte-identical response to local path
ok   audio-array-first-then-text: local path HTTP 200, tokens=166 dim=1024 finite, L2 norm=0.999982, cosine_vs_official=0.998891, max_abs=0.004883, gate=0.995000 (q6_k-gguf)
ok   audio-array-first-then-text: data:audio/wav;base64 URI returns byte-identical response to local path
ok   audio-explicit-middle: local path HTTP 200, tokens=169 dim=1024 finite, L2 norm=1.000117, cosine_vs_official=0.998422, max_abs=0.005783, gate=0.995000 (q6_k-gguf)
ok   audio-explicit-middle: data:audio/wav;base64 URI returns byte-identical response to local path
ok   audio-boundary-exact-5s: local path HTTP 200, tokens=162 dim=1024 finite, L2 norm=0.999759, cosine_vs_official=0.997702, max_abs=0.011017, gate=0.995000 (q6_k-gguf)
ok   audio-boundary-exact-5s: data:audio/wav;base64 URI returns byte-identical response to local path
ok   audio-boundary-5.2s: local path HTTP 200, tokens=168 dim=1024 finite, L2 norm=1.000051, cosine_vs_official=0.996214, max_abs=0.008545, gate=0.995000 (q6_k-gguf)
ok   audio-boundary-5.2s: data:audio/wav;base64 URI returns byte-identical response to local path
ok   audio-boundary-10.2s: local path HTTP 200, tokens=175 dim=1024 finite, L2 norm=1.000224, cosine_vs_official=0.999190, max_abs=0.004150, gate=0.995000 (q6_k-gguf)
ok   audio-boundary-10.2s: data:audio/wav;base64 URI returns byte-identical response to local path
ok   audio-long-30.2s-two-chunks: local path HTTP 200, tokens=353 dim=1024 finite, L2 norm=0.999359, cosine_vs_official=0.999449, max_abs=0.003906, gate=0.995000 (q6_k-gguf)
ok   audio-long-30.2s-two-chunks: data:audio/wav;base64 URI returns byte-identical response to local path
ok   request logs report GGUF audio tower on CPU FP32 and private ANE+CPU text trunk

[rejections, vision-not-claimed and recovery]
ok   reject remote-http: HTTP 400 body={"error":"remote audio URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local audio file path or data:audio/...;base64,... URI"}
ok   reject remote-https: HTTP 400 body={"error":"remote audio URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local audio file path or data:audio/...;base64,... URI"}
ok   reject missing-local-file: HTTP 400 body={"error":"audio input rejected: audio file not found or is not a regular file: '/definitely/missing/t44b.wav'"}
ok   reject corrupt-local-file: HTTP 400 body={"error":"audio input rejected: audio decode rejected: cannot open media (ExtAudioFileOpen failed (AudioToolbox OSStatus 1954115647))"}
ok   reject corrupt-data-uri: HTTP 400 body={"error":"audio input rejected: cannot open audio data URI: AudioFileOpenWithCallbacks failed (AudioToolbox OSStatus 1954115647)"}
ok   reject unsupported-uri-scheme: HTTP 400 body={"error":"unsupported audio URI scheme: only local file paths and data:audio/...;base64,... data URIs are supported (HTTP 400)"}
ok   reject multiple-audio: HTTP 400 body={"error":"multiple audio inputs are not supported in this build; 'audio' must be a single local path or data:audio/...;base64,... URI string"}
ok   reject too-long-over-360s: HTTP 400 body={"error":"audio input rejected: audio duration exceeds the official 360-second max_audio_seconds limit"}
ok   reject image-not-claimed-without-vision: HTTP 501 body={"error":"image input is not available: no vision tower is loaded (a WeMM safetensors model directory is missing model.visual.* tensors, or a WeMM GGUF text pack has no vision resource loaded); text-only serving remains 
ok   after all rejections, valid first audio request returns HTTP 200 byte-identical vector (recovery)
ok   text-only request after audio requests and rejections is byte-identical to before
ok   real service shuts down cleanly on SIGTERM (exit 0)

[CLI resource rejection diagnostics before ANE work]
ok   CLI reject missing-audio-path: exit=1 output=ghost-ane-embed: WeMM audio GGUF resource rejected: cannot open model file '/tmp/ghostane-t44b-tmp/ghostane-t44b-bb-n1xkCF/cli-scratch/missing-audio.gguf': No such file or directory

ok   CLI reject language-pack-as-audio-resource: exit=1 output=ghost-ane-embed: WeMM audio GGUF resource '/Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf' rejected: unsupported WeMM audio GGUF architecture: general.architecture='qwen35' (expected 'wemm_audio' for an audio projection resource; vision mmproj/other GGUF packs a
ok   CLI reject truncated-audio: exit=1 output=ghost-ane-embed: WeMM audio GGUF resource rejected: '/tmp/ghostane-t44b-tmp/ghostane-t44b-bb-n1xkCF/cli-scratch/truncated-audio.gguf': GGUF tensor 'a.audio_proj.weight' data range [23456, 1596320) exceeds file size 1048576

ok   CLI reject non-gguf-magic: exit=1 output=ghost-ane-embed: WeMM audio GGUF resource rejected: '/tmp/ghostane-t44b-tmp/ghostane-t44b-bb-n1xkCF/cli-scratch/not-gguf.bin' is not a GGUF file (bad magic)


[text-only fallback without -mm: honest unavailable + explicit 501]
ok   text-only service without -mm reached /health 200; log=/tmp/ghostane-t44b-tmp/ghostane-t44b-bb-n1xkCF/service-90.log
ok   without -mm: modalities=[text] only, vision/audio unavailable, no audio_resource claimed
ok   without -mm: text-only embedding stays HTTP 200 with same tokens/1024 finite vector, cosine=1.000000 (byte_identical=false)
ok   without -mm: audio request returns explicit HTTP 501 naming missing audio resource (-mm/--mmproj)
ok   without -mm: startup log reports honest audio unavailable reason mentioning -mm/--mmproj
ok   text-only fallback service shuts down cleanly on SIGTERM (exit 0)

53 checks, 0 failures
```

## 7. 复现命令

- 详见 [tools/t44b_reference/README.md](../../tools/t44b_reference/README.md)；外部 venv 仅用于官方参考/证据采集/独立 numpy 复核；引擎运行时不依赖 Python 或 ffmpeg。

## 8. 外部硬件跟踪与运行期设备交叉证据

- IOReport（`build/ane_trace` 外部采样，interval=50 ms，idle=300 ms，host={"chip": "Apple M5 Pro", "hw_model": "Mac17,8", "os_version": "27.2.1", "os_build": "26B131"}）：command=`['/Volumes/外挂/cache/wemm-ref-venv/bin/python', '-B', 'tools/t44b_reference/service_trace_workload.py', '--exe', './build/ghost-ane-embed', '--language-gguf', '/Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf', '--audio-gguf', '/Volumes/外挂/cache/wemm-gguf-audio/audio.gguf', '--cache-dir', '/Volumes/外挂/cache/ghostane-t44b-cache/evidence-20261219T123656Z', '--audio-dir', 'tools/wemm_audio_reference/audio', '--log', 'docs/evidence/t44b-wemm-gguf-audio.trace-workload.log', '--requests', '8', '--ready-idle-ms', '1000']`，child_exit_code=0；idle 窗口 340.572 ms / 1 samples，workload 窗口 46617.7 ms / 443 samples。
| group | subgroup | name | unit | delta |
| --- | --- | --- | --- | --- |
| PMP0 | AF BW | ANE L0 RD | events | 201605 |
| PMP0 | AF BW | ANE L0 RD+WR | events | 201606 |
| PMP0 | AF BW | ANE L0 WR | events | 201606 |
| PMP0 | AF BW | ANE L1 RD | events | 201605 |
| PMP0 | AF BW | ANE L1 RD+WR | events | 201604 |
| PMP0 | AF BW | ANE L1 WR | events | 201604 |
| PMP0 | DCS BW | ANE L0 RD | events | 201606 |
| PMP0 | DCS BW | ANE L0 RD+WR | events | 201606 |
| PMP0 | DCS BW | ANE L0 WR | events | 201606 |
| PMP0 | DCS BW | ANE L1 RD | events | 201604 |
| PMP0 | DCS BW | ANE L1 RD+WR | events | 201605 |
| PMP0 | DCS BW | ANE L1 WR | events | 201604 |
| PMP0 | DCS Floor | ANE-DCS-BW | events | 1117666939 |
| PMP0 | SOC Floor | ANE-LNK0-AF-BW | events | 1117672263 |
| PMP0 | SOC Floor | ANE-LNK1-AF-BW | events | 1117672262 |
| PMP0 | SOC-NI Util BW | SOC-NI8 ANE UP | events | 3839 |
| PMP0 | SOC-NI Util BW | SOC-NI9 ANEXL U | events | 3381 |

workload 日志关键行：

```text
ghost-ane-embed: wemm audio ok: device=cpu profile=cpu-fp32 compute=accelerate-cblas-sgemm+scalar-fp32 audio_format=gguf audio_source_dtype=f16-gguf whisper_layers=12 qformer_layers=2 chunks=1 mel_frames=3000 windows=150 audio_tokens=150 duration_s=0.8000 samples=12800 decode_ms=1.340 features_ms=1453.788 conv_ms=25.278 whisper_ms=1515.341 qformer_ms=27.715 project_ms=0.506 audio_forward_ms=1568.841 audio_total_ms=3022.637
ghost-ane-embed: wemm audio request ok: tokens=162 chunks=3 audio_tokens=150 audio_groups=1 dim=1024 text_trunk_device=privateANE+CPU text_profile=ane-fp16+cpu-fp32 audio_device=cpu audio_profile=cpu-fp32 tokenize_ms=0.314 decode_ms=1.340 audio_ms=3023.042 ane_forward_ms=546.057 total_ms=3570.463 ane_layers=24 ane_kernels=288 ane_eval_ms=95.012 ane_pack_ms=67.850 ane_unpack_ms=97.179 cpu_aux_ms=284.451 embedding_lookup_ms=0.101 final_norm_pool_ms=0.026 other_ms=1.437 peak_rss_mb=1087.8
ghost-ane-embed: wemm audio ok: device=cpu profile=cpu-fp32 compute=accelerate-cblas-sgemm+scalar-fp32 audio_format=gguf audio_source_dtype=f16-gguf whisper_layers=12 qformer_layers=2 chunks=1 mel_frames=3000 windows=150 audio_tokens=150 duration_s=2.6707 samples=42732 decode_ms=1.374 features_ms=1135.077 conv_ms=14.257 whisper_ms=1321.755 qformer_ms=18.485 project_ms=0.432 audio_forward_ms=1354.929 audio_total_ms=2490.014
ghost-ane-embed: wemm audio request ok: tokens=166 chunks=3 audio_tokens=150 audio_groups=1 dim=1024 text_trunk_device=privateANE+CPU text_profile=ane-fp16+cpu-fp32 audio_device=cpu audio_profile=cpu-fp32 tokenize_ms=0.406 decode_ms=1.374 audio_ms=2490.511 ane_forward_ms=596.810 total_ms=3088.715 ane_layers=24 ane_kernels=288 ane_eval_ms=92.918 ane_pack_ms=55.747 ane_unpack_ms=99.166 cpu_aux_ms=345.202 embedding_lookup_ms=0.122 final_norm_pool_ms=0.033 other_ms=3.622 peak_rss_mb=1090.6
ghost-ane-embed: wemm audio ok: device=cpu profile=cpu-fp32 compute=accelerate-cblas-sgemm+scalar-fp32 audio_format=gguf audio_source_dtype=f16-gguf whisper_layers=12 qformer_layers=2 chunks=1 mel_frames=3000 windows=150 audio_tokens=150 duration_s=5.2000 samples=83200 decode_ms=0.821 features_ms=1117.964 conv_ms=14.118 whisper_ms=1288.740 qformer_ms=17.746 project_ms=0.424 audio_forward_ms=1321.028 audio_total_ms=2439.006
ghost-ane-embed: wemm audio request ok: tokens=168 chunks=3 audio_tokens=150 audio_groups=2 dim=1024 text_trunk_device=privateANE+CPU text_profile=ane-fp16+cpu-fp32 audio_device=cpu audio_profile=cpu-fp32 tokenize_ms=0.069 decode_ms=0.821 audio_ms=2439.168 ane_forward_ms=565.109 total_ms=3005.114 ane_layers=24 ane_kernels=288 ane_eval_ms=89.721 ane_pack_ms=58.362 ane_unpack_ms=97.088 cpu_aux_ms=316.908 embedding_lookup_ms=0.080 final_norm_pool_ms=0.036 other_ms=2.916 peak_rss_mb=1090.6
ghost-ane-embed: wemm audio ok: device=cpu profile=cpu-fp32 compute=accelerate-cblas-sgemm+scalar-fp32 audio_format=gguf audio_source_dtype=f16-gguf whisper_layers=12 qformer_layers=2 chunks=1 mel_frames=3000 windows=150 audio_tokens=150 duration_s=0.8000 samples=12800 decode_ms=0.784 features_ms=1163.449 conv_ms=12.410 whisper_ms=1273.024 qformer_ms=15.906 project_ms=0.348 audio_forward_ms=1301.688 audio_total_ms=2465.150
ghost-ane-embed: wemm audio request ok: tokens=162 chunks=3 audio_tokens=150 audio_groups=1 dim=1024 text_trunk_device=privateANE+CPU text_profile=ane-fp16+cpu-fp32 audio_device=cpu audio_profile=cpu-fp32 tokenize_ms=0.059 decode_ms=0.784 audio_ms=2465.301 ane_forward_ms=607.959 total_ms=3074.059 ane_layers=24 ane_kernels=288 ane_eval_ms=96.365 ane_pack_ms=56.704 ane_unpack_ms=107.043 cpu_aux_ms=346.257 embedding_lookup_ms=0.055 final_norm_pool_ms=0.025 other_ms=1.511 peak_rss_mb=1090.6
ghost-ane-embed: wemm audio ok: device=cpu profile=cpu-fp32 compute=accelerate-cblas-sgemm+scalar-fp32 audio_format=gguf audio_source_dtype=f16-gguf whisper_layers=12 qformer_layers=2 chunks=1 mel_frames=3000 windows=150 audio_tokens=150 duration_s=2.6707 samples=42732 decode_ms=0.492 features_ms=1113.945 conv_ms=13.281 whisper_ms=1527.156 qformer_ms=38.162 project_ms=0.666 audio_forward_ms=1579.264 audio_total_ms=2693.218
ghost-ane-embed: wemm audio request ok: tokens=166 chunks=3 audio_tokens=150 audio_groups=1 dim=1024 text_trunk_device=privateANE+CPU text_profile=ane-fp16+cpu-fp32 audio_device=cpu audio_profile=cpu-fp32 tokenize_ms=0.194 decode_ms=0.492 audio_ms=2693.501 ane_forward_ms=603.929 total_ms=3297.942 ane_layers=24 ane_kernels=288 ane_eval_ms=114.266 ane_pack_ms=73.228 ane_unpack_ms=111.942 cpu_aux_ms=302.676 embedding_lookup_ms=0.060 final_norm_pool_ms=0.029 other_ms=1.729 peak_rss_mb=1090.6
ghost-ane-embed: wemm native pooling: strategy=last marker=<embedding> marker_token_id=248077 final_token_id=248077 final_token_matches=true normalization=bf16_prefix
ghost-ane-embed: wemm request ok: tokens=6 dim=1024 ane_layers=24 ane_kernels=96 tokenize_ms=0.112 forward_ms=43.811 total_ms=43.926 ane_eval_ms=20.920 ane_pack_ms=4.215 ane_unpack_ms=7.978 cpu_aux_ms=9.984 embedding_lookup_ms=0.481 final_norm_pool_ms=0.018 other_ms=0.217 peak_rss_mb=1090.6 profile=ane-fp16+cpu-fp32 weight_precision=fp16 activation_precision=fp16
```

### 运行期 IORegistry（独立进程精确 PID）

- 独立进程 PID=48701，ready_ms=11042.0，modalities=['text', 'audio']，audio_resource.format=gguf，audio_resource.source_dtype=f16-gguf，请求状态=[200, 200, 200]，service_exit_code=0。
- `H1xANELoadBalancer` 中 `pid 48701, ghost-ane-embed` 相关行数=96；含 ghost-ane-embed 行数=96；样例=`['  |     "IOUserClientCreator" = "pid 48701, ghost-ane-embed"', '  |     "IOUserClientCreator" = "pid 48701, ghost-ane-embed"', '  |     "IOUserClientCreator" = "pid 48701, ghost-ane-embed"', '  |     "IOUserClientCreator" = "pid 48701, ghost-ane-embed"']`；`H11ANEIn` 快照行数=23。

