# T49 · WeMM-Embedding-2B（无音频 VL 版）独立验收证据

- 工单：Ghost233/GhostAneEmbed#65（关联总工单 Ghost233/Ghost233HomeRepo#13，对应用户故事 9、20；视频验收留归 #86 [T54h]）
- 模型：`tencent/WeMM-Embedding-2B`（无音频 VL 版，单 shard `model.safetensors`，618 个 BF16 张量，0 个音频张量；只读目录 `/Volumes/外挂/cache/wemm-embedding-2B-official`，`source_readonly_unchanged=true`）
- 主机与系统：Apple M5 Pro（`Mac17,8`，`arm64`，`macOS-27.2.1-arm64`）
- 引擎：`./build/ghost-ane-embed`（分支 `issue/65-t49-wemm-2b-acceptance`，基线 `23b1169`，运行时零 Python/ffmpeg 子进程依赖，未链接私有 `AppleNeuralEngine.framework`）
- 外部参考环境：`/Volumes/外挂/cache/wemm-ref-venv/bin/python`（PyTorch 2.14.1 / Transformers 5.11.0 / Pillow 13.0.0，CPU FP32 独立参考采集见 `tools/t49_reference/collect_official.py`）
- 隔离环境：`HOME=/tmp/ghostane-t49-home`、`CFFIXED_USER_HOME=/tmp/ghostane-t49-home`、`TMPDIR=/tmp/ghostane-t49-tmp`、独立缓存 `/Volumes/外挂/cache/ghostane-t49-cache/ane-cache`
- 执行档位：默认 `--ane-quant original` → `ane-fp16+cpu-fp32`（`privateANE+CPU`，24 层 / 96 个 FP16 ANE 投影与 MLP 内核；CPU FP32 GDN 递推、注意力辅助计算及 24 层视觉塔 Accelerate `cblas_sgemm` + scalar FP32）

## 1. 输入版本、配置、模型身份与只读源核对

| 项目 | 值 |
| --- | --- |
| `architectures` / `auto_map` | `Qwen3_5ForConditionalGeneration` / `AutoModel: modeling_wemm_embedding.WeMMEmbedding` |
| `model_type` / 音频塔 | `qwen3_5` / `has_audio_config=false`（0 个 `model.audio.*` 张量） |
| 文本主干几何 | `hidden_size=2048`, `num_hidden_layers=24`（18 GDN + 6 full attention）, `num_attention_heads=8`, `num_key_value_heads=2`, `head_dim=256`, `intermediate_size=6144`, `linear_num_key_heads=16`, `linear_num_value_heads=16`, `vocab_size=248078` |
| 视觉塔几何 | `depth=24`, `hidden_size=1024`, `num_heads=16`, `intermediate_size=4096`, `out_hidden_size=2048`, `weight_tensors=297`, `weight_bytes_fp32=1325666304`（`cpu-fp32`） |
| 原生池化与维度 | `pooling=last`, `pooling_marker=<embedding>`（来自 `tokenizer.json` id `248077`）, `pooling_normalization=bf16_prefix`, `output_dimensions=2048`, `mrl_dimensions=[64,128,256,512,1024,2048]`, `max_context_length=32768` |
| `config.json` SHA-256 | `f6e5925cba6a907adedb9c86ab61f336947c4010eee3bf8583086cb90067eec2` |
| `tokenizer.json` SHA-256 | `40e444c744512f423da4c8443c47c21e22ff76056ba4e9796a81c04c13a9daf0` |
| `model.safetensors` SHA-256 | `e1a1ad752808c26965aa97d37bf4a9bca71d838513f41e83790cb1e71cac6e59` |
| 聚合 `weight_source_sha256` | `c72b6964f77422c1300119b71a6910d5ac7845051b283925db1888daaef3f0d6` |
| 2048 维 `index_signature` | `6e0319421a8699c269c03518362e45c2685cf88b8f321c82f7def96239b6dd55` |
| `index_signature_preimage` | `GhostAneEmbed|index-signature-v1|model=wemm-embedding-2b|dimensions=2048|normalization=bf16_prefix|weight_source_sha256=c72b6964f77422c1300119b71a6910d5ac7845051b283925db1888daaef3f0d6|profile=ane-fp16+cpu-fp32|compute_units=privateANE+CPU` |
| `/props` 模态与塔状态 | 初始 `modalities=["text","image","video"]`（不含 `audio`），`text=loaded`, `vision=unloaded (available=true)`, `audio=unavailable (available=false)`；首图后 `vision=loaded`（见 `t49-wemm-2b.props-initial.json`、`t49-wemm-2b.props-after-image.json`） |
| 只读源核验 | `source_readonly_unchanged=true`（参考采集与真实服务全流程前后文件名、字节数、mtime 均未变） |
| 与 Omni-3B 隔离 | `id/model/underlying_model=wemm-embedding-2b` vs `wemm-embedding-omni-3b`，`IndexSignature` 严格隔离 |

## 2. CLI 拒绝与冷/热启动、延迟与吞吐

- CLI `--pooling mean` 拒绝：`exit_code=1`，报错点名 `model 'wemm-embedding-2b' only supports its native 'last' pooling over the final <embedding> token (token id 248077)`。
- 冷启动编译（`t49-wemm-2b.service-cold.log`）：`cache_hit=false`（`cache_key=fef466c7a7e6dcd6c252f5b31df084129dbe53fe79e1352187817c1531403ed3`），`tokenizer_load_ms=181.6`, `weights_hash_ms=3062.9`, `weight_prepare_ms=3746.5`, `ane_compile_ms=6418.3`, `ane_load_ms=661.0`, `cache_write_ms=764.0`, `total_prepare_ms=15121.4`, `peak_rss_mb=3233.1`, `cached_weight_bytes=2745434112`（96 个 FP16 内核）。
- 热缓存启动（`t49-wemm-2b.service-warm-accept.log`）：`cache_hit=true`, `weights_hash_ms=0.0`, `cache_read_ms=510.9`, `ane_compile_ms=6301.2`, `ane_load_ms=544.6`, `total_prepare_ms=10655.4`, `peak_rss_mb=533.9`, `/health` 200 就绪 `11.305s`（`loading_503=27`）。
- 热重启一致性（`t49-wemm-2b.service-warm.log`）：`/health` 200 就绪 `12.531s`（`loading_503=30`），冷热向量余弦 `cos_vs_cold=1.00000000`。
- 短文本 64 桶延迟（10 次，d=2048）：`p50=90.25 ms`, `p95=104.39 ms`, `max=111.39 ms`。
- Batch-4 有效吞吐（4 条短文本，总 tokens=69，d=2048）：`403.21 ms` → `9.92 vectors/s`（`isolation=fresh_zero_state_per_item`）。
- 服务期峰值 RSS（`t49-wemm-2b.service-warm-accept.log`）：`2584.8 MiB`（`2710359244 bytes`）；冷启动跑完全量 8192×6 与视觉塔后 `peak_rss_mb=5134.4`。

## 3. 文本精度（对比官方 PyTorch CPU FP32 参考）

门限：高精度源 FP16 对官方 CPU FP32 余弦 `>= 0.999`，`|L2 - 1| <= 0.005`（`bf16_prefix`），有限值，`usage.prompt_tokens` 精确匹配。

| 用例 | 桶 | 维度 | tokens | HTTP | L2 norm | 余弦 (bf16_prefix) | 余弦 (fp32) | max_abs | 耗时 (ms) | 结果 |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `short_en_weather` | 64 | 64 | 13/13 | 200 | 1.000437 | 0.99997000 | 0.99996983 | 0.002441 | 144.6 | PASS |
| `short_en_weather` | 64 | 128 | 13/13 | 200 | 0.999625 | 0.99995536 | 0.99995911 | 0.002930 | 88.6 | PASS |
| `short_en_weather` | 64 | 256 | 13/13 | 200 | 0.999892 | 0.99994816 | 0.99995303 | 0.002930 | 80.9 | PASS |
| `short_en_weather` | 64 | 512 | 13/13 | 200 | 0.999964 | 0.99994130 | 0.99994227 | 0.001953 | 77.3 | PASS |
| `short_en_weather` | 64 | 1024 | 13/13 | 200 | 1.000048 | 0.99993066 | 0.99993314 | 0.001465 | 79.7 | PASS |
| `short_en_weather` | 64 | 2048 | 13/13 | 200 | 0.999939 | 0.99992916 | 0.99993140 | 0.001102 | 79.9 | PASS |
| `short_zh_ai` | 64 | 64 | 18/18 | 200 | 0.999973 | 0.99996790 | 0.99997118 | 0.003906 | 95.2 | PASS |
| `short_zh_ai` | 64 | 128 | 18/18 | 200 | 1.000287 | 0.99996956 | 0.99996847 | 0.002930 | 92.2 | PASS |
| `short_zh_ai` | 64 | 256 | 18/18 | 200 | 0.999931 | 0.99995969 | 0.99996204 | 0.002441 | 94.7 | PASS |
| `short_zh_ai` | 64 | 512 | 18/18 | 200 | 1.000048 | 0.99995569 | 0.99995699 | 0.001953 | 90.9 | PASS |
| `short_zh_ai` | 64 | 1024 | 18/18 | 200 | 1.000013 | 0.99994902 | 0.99995246 | 0.001709 | 93.5 | PASS |
| `short_zh_ai` | 64 | 2048 | 18/18 | 200 | 0.999973 | 0.99994693 | 0.99995058 | 0.000977 | 92.3 | PASS |
| `short_code_math` | 64 | 64 | 25/25 | 200 | 1.000308 | 0.99992423 | 0.99992986 | 0.002930 | 113.5 | PASS |
| `short_code_math` | 64 | 128 | 25/25 | 200 | 0.999987 | 0.99991774 | 0.99992608 | 0.002930 | 113.2 | PASS |
| `short_code_math` | 64 | 256 | 25/25 | 200 | 1.000266 | 0.99990322 | 0.99990880 | 0.002441 | 113.9 | PASS |
| `short_code_math` | 64 | 512 | 25/25 | 200 | 0.999932 | 0.99989828 | 0.99990134 | 0.002197 | 114.5 | PASS |
| `short_code_math` | 64 | 1024 | 25/25 | 200 | 0.999972 | 0.99988270 | 0.99988589 | 0.001587 | 113.1 | PASS |
| `short_code_math` | 64 | 2048 | 25/25 | 200 | 1.000098 | 0.99988047 | 0.99988208 | 0.001221 | 114.0 | PASS |
| `len_512_en` | 512 | 64 | 468/468 | 200 | 0.999988 | 0.99996083 | 0.99996469 | 0.002930 | 1748.5 | PASS |
| `len_512_en` | 512 | 128 | 468/468 | 200 | 1.000496 | 0.99994487 | 0.99994487 | 0.002808 | 1783.9 | PASS |
| `len_512_en` | 512 | 256 | 468/468 | 200 | 1.000226 | 0.99992512 | 0.99992644 | 0.002167 | 1790.3 | PASS |
| `len_512_en` | 512 | 512 | 468/468 | 200 | 1.000211 | 0.99991465 | 0.99991441 | 0.001953 | 1743.8 | PASS |
| `len_512_en` | 512 | 1024 | 468/468 | 200 | 1.000098 | 0.99990527 | 0.99990680 | 0.001709 | 1774.8 | PASS |
| `len_512_en` | 512 | 2048 | 468/468 | 200 | 1.000098 | 0.99989252 | 0.99989430 | 0.001221 | 1783.7 | PASS |
| `len_2048_mixed` | 2048 | 64 | 1960/1960 | 200 | 0.999469 | 0.99996741 | 0.99996737 | 0.002930 | 8129.8 | PASS |
| `len_2048_mixed` | 2048 | 128 | 1960/1960 | 200 | 1.001386 | 0.99995778 | 0.99995833 | 0.002075 | 8130.5 | PASS |
| `len_2048_mixed` | 2048 | 256 | 1960/1960 | 200 | 1.000164 | 0.99994571 | 0.99994411 | 0.002197 | 7989.9 | PASS |
| `len_2048_mixed` | 2048 | 512 | 1960/1960 | 200 | 1.000167 | 0.99992824 | 0.99992880 | 0.001831 | 8128.6 | PASS |
| `len_2048_mixed` | 2048 | 1024 | 1960/1960 | 200 | 0.999929 | 0.99991538 | 0.99991857 | 0.001465 | 7999.7 | PASS |
| `len_2048_mixed` | 2048 | 2048 | 1960/1960 | 200 | 0.999973 | 0.99990321 | 0.99990611 | 0.001099 | 7574.1 | PASS |
| `len_8192_en`（首轮冷 run 实测） | 8192 | 64 | 8070/8070 | 200 | 0.999715 | 0.99994551 | — | — | 40573.6 | PASS |
| `len_8192_en`（首轮冷 run 实测） | 8192 | 128 | 8070/8070 | 200 | 0.999373 | 0.99992593 | — | — | 38188.2 | PASS |
| `len_8192_en`（首轮冷 run 实测） | 8192 | 256 | 8070/8070 | 200 | 0.999468 | 0.99991713 | — | — | 42908.6 | PASS |
| `len_8192_en`（首轮冷 run 实测） | 8192 | 512 | 8070/8070 | 200 | 1.000009 | 0.99989641 | — | — | 38910.1 | PASS |
| `len_8192_en`（首轮冷 run 实测） | 8192 | 1024 | 8070/8070 | 200 | 0.999789 | 0.99988823 | — | — | 36781.5 | PASS |
| `len_8192_en`（热 run + 冷 run 复核） | 8192 | 2048 | 8070/8070 | 200 | 1.000070 | 0.99987997 | 0.99988386 | 0.001343 | 36656.8 | PASS |

> 注：`t49-wemm-2b.service-cold.log` 完整保留了首轮 8192×6（127 chunks, 12192 ANE kernel evals/请求）的引擎日志；二轮 `t49-wemm-2b.json` 对 8192 执行 `d=2048` 复核（余弦逐位一致 `0.99987997`）。

## 4. 视觉与图文精度（无损 PNG，避免 libjpeg 解码差异）

| 用例 | 模式 | 维度 | tokens | HTTP | L2 norm | 余弦 (bf16_prefix) | 余弦 (fp32) | max_abs | 耗时 (ms) | 结果 |
| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `image-square-only` | `image-only` | 2048 | 70/70 | 200 | 0.999942 | 0.99995714 | 0.99996005 | 0.000793 | 1069.7 | PASS |
| `image-wide-text-appended` | `joint-text-then-image` | 64 | 177/177 | 200 | 1.000032 | 0.99996613 | 0.99996929 | 0.002930 | 1816.2 | PASS |
| `image-wide-text-appended` | `joint-text-then-image` | 128 | 177/177 | 200 | 0.999692 | 0.99995767 | 0.99996102 | 0.002014 | 1720.3 | PASS |
| `image-wide-text-appended` | `joint-text-then-image` | 256 | 177/177 | 200 | 1.000050 | 0.99994833 | 0.99994841 | 0.001953 | 1941.6 | PASS |
| `image-wide-text-appended` | `joint-text-then-image` | 512 | 177/177 | 200 | 1.000016 | 0.99993422 | 0.99993582 | 0.001953 | 1912.0 | PASS |
| `image-wide-text-appended` | `joint-text-then-image` | 1024 | 177/177 | 200 | 1.000218 | 0.99992095 | 0.99992233 | 0.001587 | 1898.9 | PASS |
| `image-wide-text-appended` | `joint-text-then-image` | 2048 | 177/177 | 200 | 1.000097 | 0.99990994 | 0.99991238 | 0.001465 | 1697.4 | PASS |
| `image-portrait-array-first` | `joint-image-then-text` | 2048 | 102/102 | 200 | 0.999973 | 0.99994245 | 0.99994437 | 0.000977 | 939.0 | PASS |
| `image-asymmetric-explicit-middle` | `joint-explicit-middle` | 2048 | 88/88 | 200 | 0.999879 | 0.99993543 | 0.99993859 | 0.001221 | 877.7 | PASS |

## 5. 全形态音频拒绝与拒绝后恢复

| 用例 | 预期 HTTP | 实际 HTTP | 诊断摘要 | 结果 |
| --- | :---: | :---: | --- | :---: |
| `flat-audio-only` | 501 | 501 | `audio input is not available: no WeMM audio tower is loaded...` | PASS |
| `array-audio-only` | 501 | 501 | `audio input is not available: no WeMM audio tower is loaded...` | PASS |
| `flat-audio-plus-text` | 501 | 501 | `audio input is not available: no WeMM audio tower is loaded...` | PASS |
| `interleaved-image-audio-text` | 501 | 501 | `audio input is not available: this WeMM model directory has no audio tower weights (model.audio.* tensors)...` | PASS |
| `messages-input-audio` | 501 | 501 | `audio input is not available: no WeMM audio tower is loaded...` | PASS |
| `flat-use-audio-in-video` | 501 | 501 | `video audio track input is not available: this WeMM model directory has no audio tower weights...` | PASS |

拒绝后恢复：文本 `HTTP 200`, `cosine_vs_before=1.00000000`；图片 `HTTP 200`, `cosine_vs_before=1.00000000`。

## 6. ANE 硬件归属取证（`ioreg` + `ane_trace`）

- `t49-wemm-2b.ane-ioreg-H1xANELoadBalancer.txt`（冷启动 `len_512_en` 期间采样）：命中 **96 个** `"IOUserClientCreator" = "pid 5816, ghost-ane-embed"` 客户端；所有测试进程退出后复查为 **0**。
- `t49-wemm-2b.trace-sleep.json`（空闲对照 `/bin/sleep 1`，`1082.2 ms`，12 samples）：`PMP0/AF BW/ANE L0/L1`、`PMP0/DCS BW/ANE L0/L1`、`SOC-NI8 ANE UP`、`SOC-NI9 ANEXL U` 均为 **0**。
- `t49-wemm-2b.trace-workload.json`（真实 WeMM-2B HTTP `4×468 tokens`，`18003.7 ms`，183 samples）：
  - `PMP0/AF BW/ANE L0 RD/WR/RD+WR`: `delta=75185`（各通道）
  - `PMP0/AF BW/ANE L1 RD/WR/RD+WR`: `delta=75185`（各通道）
  - `PMP0/DCS BW/ANE L0/L1 RD/WR/RD+WR`: `delta=75185`（各通道）
  - `PMP0/SOC-NI Util BW/SOC-NI8 ANE UP`: `delta=6123`
  - `PMP0/SOC-NI Util BW/SOC-NI9 ANEXL U`: `delta=6107`
  - `PMP0/DCS Floor/ANE-DCS-BW`: `delta=431052683`
  - `PMP0/SOC Floor/ANE-LNK0-AF-BW` / `ANE-LNK1-AF-BW`: `delta=431052695` / `431052694`

## 7. 已知非阻塞备注、ccd9ccf 集成与 32768/32769 边界补测

- 启动期早期静态日志文案已随主线 `ccd9ccf`（#63 / T47）集成更新为 `WeMM-Embedding-Omni private ANE trunk (CPU FP32 GDN/attention aux)`。
- WeMM-2B 视频路径验收归属后续 `#86 [T54h]`。
- 32768/32769 边界补测（按 lead 补充要求独立准备，未重复既有实机项）：
  - 离线工具：`tools/t49_reference/prepare_boundary.py` 与 `tools/t49_reference/run_boundary.py`。
  - 离线已用官方 WeMM-2B `AutoProcessor.apply_chat_template` + `processor(text=rendered, return_tensors="pt")` 及原生 C++ `./build/wemm_tokenizer_tests` 交叉核对（`7 checks, 0 failures`）：
    - `boundary_32768.txt`：`32768` tokens，SHA-256 `22ee9b73a8c0193b5d9623a6db294fe379a483b81e7983b752bdb711e016c1b9`（与 #63 边界文本一致，复用 #63 构造与检查方法）
    - `boundary_32769.txt`：`32769` tokens，SHA-256 `def4027782ceb37824ccd09d4f14a1509b9f242dc716b93389d481acbd527d60`
    - 预边界基线/恢复短句 `What is the weather in Tokyo tomorrow?`：`13` tokens
  - 离线证据：`docs/evidence/t49-wemm-2b.boundary-pretest.json`；边界文本与 manifest 位于 `/Volumes/外挂/cache/ghostane-t49-cache/ref-fp32/boundary/`。
  - **实机补测结果（`【ZERO_ANE_PROCS GO】`，暖缓存启动 `READY 11.379s`，同一真实服务，PID `43097`）**：
    - `/props`：`model=wemm-embedding-2b`, `context_length=32768`, `max_context_length=32768`, `allow_truncate=false`, `truncation_policy=reject-overlong`, `output_dimensions=2048`。
    - 预边界基线短句：HTTP `200`, `prompt_tokens=13/13`, L2=`0.999939`, vector SHA-256 `0b8b06f776d54d593df42eb5009214eb43b1681958d2962536a17e9699ae63e1`。
    - 真实 32768-token 请求：HTTP `200`, `latency=205039.43 ms`, `prompt_tokens=32768/32768`, 2048 维, `finite=true`, L2=`1.000229`（`|L2-1|=0.000229<=0.005`）, vector SHA-256 `e7ada2b0a70019fceca7355b50df34a5deff32b1662902fc94caf8224ccf4793`；引擎日志 `tokens=32768 dim=2048 chunks=512 truncated=false original_tokens=32768 context_limit=32768 ane_layers=24 ane_kernels=49152 forward_ms=205027.162 total_ms=205038.292 peak_rss_mb=1690.2`。
    - 真实 32769-token 拒绝：HTTP `400`, `latency=11.26 ms`, `has_data=false`, `error="input is too long: 32769 tokens ... exceeds the configured 32768-token context limit; start the service with --allow-truncate ... (no silent truncation)"`；引擎日志 `wemm request rejected: tokens=32769 limit=32768 allow_truncate=false`。
    - 拒绝后恢复短句：HTTP `200`, `latency=75.44 ms`, `prompt_tokens=13/13`, `cosine_vs_baseline=1.0`, `/health=200`。
    - 精确 PID 退出归零：`exit_code=0`, `ioreg_lb_pid_clients_after_exit=0`, 独立 `ioreg` 复查 `ghost-ane-embed` 客户端数 `0`, `source_readonly_unchanged=true`, `all_pass=true`；证据：`docs/evidence/t49-wemm-2b.boundary.json` 与 `t49-wemm-2b.boundary.log`。

## 8. 复现产物清单

- `docs/evidence/t49-wemm-2b.json`
- `docs/evidence/t49-wemm-2b.props-initial.json`、`docs/evidence/t49-wemm-2b.props-after-image.json`、`docs/evidence/t49-wemm-2b.models.json`
- `docs/evidence/t49-wemm-2b.metrics.prom`
- `docs/evidence/t49-wemm-2b.service-cold.log`、`docs/evidence/t49-wemm-2b.service-warm-accept.log`、`docs/evidence/t49-wemm-2b.service-warm.log`
- `docs/evidence/t49-wemm-2b.ane-ioreg-H11ANEIn.txt`、`docs/evidence/t49-wemm-2b.ane-ioreg-H1xANELoadBalancer.txt`
- `docs/evidence/t49-wemm-2b.trace-sleep.json`、`docs/evidence/t49-wemm-2b.trace-workload.json`、`docs/evidence/t49-wemm-2b.trace-workload.log`
- `tools/t49_reference/collect_official.py`、`tools/t49_reference/run_acceptance.py`、`tools/t49_reference/images/*.png`