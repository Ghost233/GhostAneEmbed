# T50 · WeMM-Embedding-4B 独立验收证据

- 工单：Ghost233/GhostAneEmbed#66（关联总工单 Ghost233/Ghost233HomeRepo#13，对应用户故事 9、20）
- 模型：`tencent/WeMM-Embedding-4B`（无音频 VL 版；只读单文件 safetensors，`/Volumes/外挂/cache/wemm-embedding-4B-official`，`dr-xr-xr-x`）
- 主机与系统：Apple M5 Pro（`Mac17,8`，`arm64`，64 GiB RAM，`macOS 27.2.1`）
- 分支与基线：`issue/66-t50-wemm-4b-acceptance`；已离线集成 `origin/main` **465b405**（含 #65 通用无音频 VL 解析、#63 的 32 层 ANE 预算），并保留 T50 4B 独立测试、参考与验收工具。
- 引擎：`./build/ghost-ane-embed`（`ghost-ane-embed 0.1.0`，SHA-256 `b4148a0dd9388c40e0757ee5ea5e6b4dd3cccdd97b923c8cd5fcdf453c5d98fe`）；`./build/ane_trace`（SHA-256 `ad32f7f77e6cb7b308fc1f037d1c19c6f2d57a470c3c431165732aaccb5fd6a6`）；`otool -L` 无私有 `AppleNeuralEngine.framework` 或 Python 链接。
- 外部参考环境：`/Volumes/外挂/cache/wemm-ref-venv/bin/python`（Python 3.12.15 / PyTorch 2.14.1 / Transformers 5.11.0 / NumPy 2.5.3 / Pillow 13.0.0）；仅用于外部参考采集与证据脚本，引擎运行时零 Python/ffmpeg 子进程。
- 隔离环境：`HOME=/tmp/ghostane-t50-home`、`CFFIXED_USER_HOME=/tmp/ghostane-t50-home`、`TMPDIR=/Volumes/外挂/cache/ghostane-t50-cache/tmp`、缓存 `/Volumes/外挂/cache/ghostane-t50-cache/ane-cache`、官方参考 `/Volumes/外挂/cache/ghostane-t50-cache/references-4b-fp32`。
- 执行档位：默认 `--ane-quant original` → `ane-fp16+cpu-fp32`（`privateANE+CPU`）；32 层文本主干：**116 个 FP16 私有 ANE 内核** + 顶部 12 层 `mlp_down` CPU Accelerate FP32 + CPU FP32 GDN 递推/注意力辅助；视觉塔 24 块 CPU FP32（Accelerate `cblas_sgemm` + scalar）。
- **实机验收结论：PASS。** `run_acceptance.py` exit `0`、`all_pass=true`；`run_boundary.py` exit `0`、`all_pass=true`；源目录全程只读未变；所有引擎/ane_trace 子进程已按精确 PID 退出，退出后 `ioreg` 客户端计数 0，`pgrep` 无残留，ANE 窗口已释放。

## 1. 输入版本、配置、身份与只读源核对

| 项目 | 值 |
| --- | --- |
| `architectures` / `model_type` | `Qwen3_5ForConditionalGeneration` / `qwen3_5`（HF 打包；`auto_map` 指向 `modeling_wemm_embedding.WeMMEmbedding`，无 WeMM 根元数据） |
| 主干几何 | `hidden_size=2560`, `num_hidden_layers=32`（24 GDN + 8 full attention，每 4 层 1 个 full）, `num_attention_heads=16`, `num_key_value_heads=4`, `head_dim=256`, `intermediate_size=9216`, `linear_num_key_heads=16`, `linear_num_value_heads=32`, `linear_key_head_dim=128`, `linear_value_head_dim=128`, `linear_conv_kernel_dim=4`, `vocab_size=248078` |
| 原生池化与维度 | `/props` 实测：`output_dimensions=2560`，`mrl_dimensions=[64,128,256,512,1024,2560]`，`pooling=last`，`pooling_marker=<embedding>`，`pooling_marker_token_id=248077`，`pooling_normalization=bf16_prefix`，`context_length=max_context_length=32768`，`allow_truncate=false` |
| 视觉塔 | `/props` 与日志实测：`blocks=24`, `hidden=1024`, `out_hidden=2560`, `weight_tensors=297`, `profile=cpu-fp32`, `compute_units=cpu`，`vision_source.out_hidden=2560`；`vision_config` 中 `num_heads=16`, `intermediate_size=4096`, `patch_size=16`, `spatial_merge_size=2`, `temporal_patch_size=2`, `num_position_embeddings=2304`, `deepstack_visual_indexes=[]` |
| 音频塔 | **无**：`config.json` 无 `audio_config`，safetensors 无 `model.audio.*`；`/props` 实测 `modalities=[text,image,video]`、`audio.available=false, state=unavailable`；6 类音频请求全部 HTTP 501（见第 5 节） |
| 实际模型身份 | `/props` 与 `/v1/models`：`id=model=underlying_model=wemm-embedding-4b`；`index_signature_preimage` 含 `model=wemm-embedding-4b|dimensions=2560|normalization=bf16_prefix|...`；与 `wemm-embedding-omni-5b` 严格隔离 |
| 源文件 SHA-256 | `config.json=c7f7f7416997863d984010a7567bf1467108475d6982e132f99c067eb01e9a50`；`tokenizer.json=40e444c744512f423da4c8443c47c21e22ff76056ba4e9796a81c04c13a9daf0`；`model.safetensors=880c33762729584656223d1235bf13d035b2a842c28eac9ae6ea50bbc3d1ac45`；`modules.json=be6481eec30eb56a0020baea14d5fc6d14a2134a44c6485e3595781cceb04f8f`；`tokenizer_config.json=35db43580d8c551641a5fe1d1daafb10e73d0a1243db18ff7bc00413a6152ff5` |
| 只读源校验 | `source_readonly_unchanged=true`：参考采集、run_acceptance、run_boundary 前后文件字节数与 mtime 均未变 |

塔/模态实测状态：初始 `/props` `modality_towers={text:loaded, vision:available/unloaded, audio:unavailable}`；首个图文请求后 `vision=available/loaded`（`t50-wemm-4b.props-initial.json`、`t50-wemm-4b.props-after-image.json`）。

## 2. 冷/热缓存、准备时间与内存

| 指标 | 冷启动（`service-cold.log`） | 热启动（`service-warm.log`） |
| --- | ---: | ---: |
| `cache_status` | `miss_prepared` | `hit` |
| `cache_key` | `14553d2be6d1638c4e25540df3ca32c8699d9256a03dcebfaa56a3f1c4c5c733` | 同左 |
| `/health` 就绪耗时 | 26.412 s | 23.438 s |
| 加载期 `/health` 503 次数 | 64 | 57 |
| `tokenizer_load_ms` | 194.2 | 136.3 |
| `weight_prepare_ms` | 7465.7 | 6804.1 |
| `ane_compile_ms` | 10976.5 | 13628.7 |
| `ane_load_ms` | 556.1 | 834.5 |
| `total_prepare_ms` | 25911.6 | 22873.6 |
| `weights_hash_ms` | 4920.0 | **0.0** |
| `cache_read_ms` / `cache_write_ms` | 0.0 / 1499.2 | 1171.6 / 0.0 |
| `cached_weight_bytes`（116 核） | 6,571,950,080 | 6,571,950,080 |
| 准备期日志 `peak_rss_mb` | 8627.0 | 2028.2 |
| 进程峰值 RSS（报告） | 10,321,552,998 字节（日志最大 `peak_rss_mb=9843.4`） | 2,694,001,459 字节（日志最大 `peak_rss_mb=2569.2`） |
| 与冷启动向量余弦 | — | **1.0000000000** |

- 冷启动真实加载日志：`profile=ane-fp16+cpu-fp32 bucket=64 output_dim=2560 kernels=116 trunk_ane=32_layers_mixed_linear_mlp cpu_mlp_down_layers=12 formal_ane_success=true weight_precision=fp16 activation_precision=fp16 weight_quantization=none activation_calibration=none activation_quant_kernels=0 ane_models=116`。
- 热重启命中同一缓存键，`weights_hash_ms=0.0` 且未重读 9.7G 权重；服务期内存显著低于冷启动。
- 32768 边界独立热启动（`run_boundary.py`）：`ready_s=22.632`，`loading_503=55`，32768 请求日志 `peak_rss_mb=4210.8`。

## 3. 文本精度：64 / 512 / 2048 / 8192 × 全 MRL（36/36 PASS）

门限：有限值、`len(vec)==dimension`、`usage.prompt_tokens` 与官方精确一致、`|L2-1| ≤ 0.005`（`bf16_prefix` 协议）、对官方 PyTorch CPU FP32 参考余弦 `≥ 0.999`；验收脚本同时要求对 `official_*` 与 `bf16_prefix_*` 两种参考协议均 `≥ 0.999`。输入文本、`text_sha256`、期望 tokens 与参考向量见 `/Volumes/外挂/cache/ghostane-t50-cache/references-4b-fp32/manifest.json`。

| 用例 | 桶 | 维度 | tokens（实/期） | HTTP | L2 norm | 余弦 vs `official_*` | 余弦 vs `bf16_prefix_*` | max_abs(official) | 耗时 (ms) | 结果 |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `short_en_weather` | 64 | 64 | 13/13 | 200 | 0.999810 | 0.9999568353 | 0.9999523595 | 0.002533 | 374.32 | PASS |
| `short_en_weather` | 64 | 128 | 13/13 | 200 | 0.999845 | 0.9999403004 | 0.9999298701 | 0.002507 | 242.57 | PASS |
| `short_en_weather` | 64 | 256 | 13/13 | 200 | 0.998753 | 0.9999247677 | 0.9999201053 | 0.001975 | 200.62 | PASS |
| `short_en_weather` | 64 | 512 | 13/13 | 200 | 0.999940 | 0.9999218232 | 0.9999172124 | 0.001842 | 225.34 | PASS |
| `short_en_weather` | 64 | 1024 | 13/13 | 200 | 0.999942 | 0.9999159366 | 0.9999118599 | 0.001378 | 199.18 | PASS |
| `short_en_weather` | 64 | 2560 | 13/13 | 200 | 1.000096 | 0.9999074017 | 0.9999041397 | 0.000981 | 225.09 | PASS |
| `short_zh_ai` | 64 | 64 | 18/18 | 200 | 1.000345 | 0.9999650863 | 0.9999580705 | 0.002964 | 243.46 | PASS |
| `short_zh_ai` | 64 | 128 | 18/18 | 200 | 1.000241 | 0.9999596149 | 0.9999565000 | 0.002219 | 240.55 | PASS |
| `short_zh_ai` | 64 | 256 | 18/18 | 200 | 0.999666 | 0.9999598478 | 0.9999602912 | 0.001804 | 240.95 | PASS |
| `short_zh_ai` | 64 | 512 | 18/18 | 200 | 1.000309 | 0.9999545054 | 0.9999532576 | 0.001496 | 236.42 | PASS |
| `short_zh_ai` | 64 | 1024 | 18/18 | 200 | 0.999923 | 0.9999512326 | 0.9999496271 | 0.001175 | 236.30 | PASS |
| `short_zh_ai` | 64 | 2560 | 18/18 | 200 | 0.999946 | 0.9999474590 | 0.9999447531 | 0.000665 | 237.18 | PASS |
| `short_code_math` | 64 | 64 | 25/25 | 200 | 0.999975 | 0.9996999028 | 0.9997048393 | 0.007515 | 291.70 | PASS |
| `short_code_math` | 64 | 128 | 25/25 | 200 | 1.000260 | 0.9996942244 | 0.9996887712 | 0.005585 | 290.48 | PASS |
| `short_code_math` | 64 | 256 | 25/25 | 200 | 0.999957 | 0.9996726234 | 0.9996653693 | 0.004445 | 289.83 | PASS |
| `short_code_math` | 64 | 512 | 25/25 | 200 | 0.999854 | 0.9996258821 | 0.9996233285 | 0.003444 | 294.98 | PASS |
| `short_code_math` | 64 | 1024 | 25/25 | 200 | 1.000040 | 0.9995860911 | 0.9995832543 | 0.003304 | 291.31 | PASS |
| `short_code_math` | 64 | 2560 | 25/25 | 200 | 1.000121 | 0.9995608785 | 0.9995575919 | 0.002147 | 292.60 | PASS |
| `len_512_en` | 512 | 64 | 510/510 | 200 | 1.000008 | 0.9996793471 | 0.9996804917 | 0.007372 | 4500.20 | PASS |
| `len_512_en` | 512 | 128 | 510/510 | 200 | 1.000308 | 0.9996306176 | 0.9996274046 | 0.005832 | 4698.66 | PASS |
| `len_512_en` | 512 | 256 | 510/510 | 200 | 0.999381 | 0.9995281826 | 0.9995229367 | 0.006033 | 4923.28 | PASS |
| `len_512_en` | 512 | 512 | 510/510 | 200 | 1.000091 | 0.9994614650 | 0.9994593801 | 0.004869 | 4997.49 | PASS |
| `len_512_en` | 512 | 1024 | 510/510 | 200 | 1.000011 | 0.9994064435 | 0.9994032396 | 0.004174 | 4491.99 | PASS |
| `len_512_en` | 512 | 2560 | 510/510 | 200 | 0.999956 | 0.9993852104 | 0.9993821851 | 0.002739 | 4707.45 | PASS |
| `len_2048_mixed` | 2048 | 64 | 2725/2725 | 200 | 1.000014 | 0.9996520270 | 0.9996629421 | 0.007680 | 25890.42 | PASS |
| `len_2048_mixed` | 2048 | 128 | 2725/2725 | 200 | 1.000068 | 0.9996234332 | 0.9996211883 | 0.007381 | 25167.49 | PASS |
| `len_2048_mixed` | 2048 | 256 | 2725/2725 | 200 | 1.000026 | 0.9995282701 | 0.9995256649 | 0.005955 | 25064.33 | PASS |
| `len_2048_mixed` | 2048 | 512 | 2725/2725 | 200 | 0.999948 | 0.9994645453 | 0.9994586385 | 0.004813 | 25133.36 | PASS |
| `len_2048_mixed` | 2048 | 1024 | 2725/2725 | 200 | 1.000036 | 0.9993752387 | 0.9993717571 | 0.004129 | 25041.34 | PASS |
| `len_2048_mixed` | 2048 | 2560 | 2725/2725 | 200 | 1.000022 | 0.9993586725 | 0.9993553782 | 0.002704 | 25282.03 | PASS |
| `len_8192_en` | 8192 | 64 | 8196/8196 | 200 | 1.000936 | 0.9997107517 | 0.9997086268 | 0.009180 | 89851.39 | PASS |
| `len_8192_en` | 8192 | 128 | 8196/8196 | 200 | 1.000301 | 0.9996352819 | 0.9996290709 | 0.007255 | 84204.21 | PASS |
| `len_8192_en` | 8192 | 256 | 8196/8196 | 200 | 0.999729 | 0.9994867752 | 0.9994817876 | 0.005782 | 84044.16 | PASS |
| `len_8192_en` | 8192 | 512 | 8196/8196 | 200 | 1.000130 | 0.9994427949 | 0.9994450010 | 0.004625 | 90974.12 | PASS |
| `len_8192_en` | 8192 | 1024 | 8196/8196 | 200 | 1.000194 | 0.9993971196 | 0.9993910021 | 0.003704 | 86201.48 | PASS |
| `len_8192_en` | 8192 | 2560 | 8196/8196 | 200 | 1.000000 | 0.9993357887 | 0.9993335270 | 0.002458 | 85633.44 | PASS |

- **最低余弦**：对官方 `0.9993357887`、对 `bf16_prefix_*` `0.9993335270`，均出现在 `len_8192_en` d=2560，高于门限 0.999；36 项全部 PASS（全 MRL 维度逐桶逐维覆盖）。
- 短文本三条 64 桶用例全部 6 个 MRL 维度通过；`short_code_math` 的 d=2560 余弦最低 0.9995608785（桶内）。
- 参考生成与协议差异：同一 GPU/CPU FP32 官方 `last_hidden` 经模型卡语义（`official_*`）与引擎家族 `bf16_prefix_*` 分别归一化；两套参考与引擎向量的余弦均记录在报告 `docs/evidence/t50-wemm-4b.json`。

## 4. 图文精度（无损 PNG，含修正后 88-token 显式中间用例；9/9 PASS）

| 用例 | 模式 | 维度 | tokens（实/期） | HTTP | L2 norm | 余弦 vs `official_*` | 余弦 vs `bf16_prefix_*` | max_abs(official) | 耗时 (ms) | 结果 |
| --- | --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `image-square-only` | image-only | 2560 | 70/70 | 200 | 0.999847 | 0.9999574810 | 0.9999551328 | 0.000613 | 2395.26 | PASS |
| `image-wide-text-appended` | joint-text-then-image | 64 | 177/177 | 200 | 0.999188 | 0.9999550074 | 0.9999512580 | 0.002820 | 2567.43 | PASS |
| `image-wide-text-appended` | joint-text-then-image | 128 | 177/177 | 200 | 0.999922 | 0.9999377158 | 0.9999379614 | 0.002770 | 2539.01 | PASS |
| `image-wide-text-appended` | joint-text-then-image | 256 | 177/177 | 200 | 1.000203 | 0.9999245005 | 0.9999205759 | 0.002386 | 2673.39 | PASS |
| `image-wide-text-appended` | joint-text-then-image | 512 | 177/177 | 200 | 0.999912 | 0.9998999461 | 0.9998961830 | 0.002052 | 2537.86 | PASS |
| `image-wide-text-appended` | joint-text-then-image | 1024 | 177/177 | 200 | 0.999911 | 0.9998879263 | 0.9998861353 | 0.001607 | 2551.07 | PASS |
| `image-wide-text-appended` | joint-text-then-image | 2560 | 177/177 | 200 | 1.000007 | 0.9998747848 | 0.9998730321 | 0.001100 | 2570.24 | PASS |
| `image-portrait-array-first` | joint-image-then-text | 2560 | 102/102 | 200 | 1.000058 | 0.9998601334 | 0.9998565744 | 0.001238 | 1461.31 | PASS |
| `image-asymmetric-explicit-middle` | joint-explicit-middle | 2560 | 88/88 | 200 | 1.000159 | 0.9999030326 | 0.9999000514 | 0.001101 | 1530.13 | PASS |

- 首个图文请求触发视觉塔懒加载；`props-after-image.json` 中 `vision.state=loaded`；引擎日志示例：`wemm vision ok: device=cpu profile=cpu-fp32 compute=accelerate-cblas-sgemm+scalar-fp32 blocks=24 original=96x96 resized=256x256 grid=16x16 patches=256 merged_tokens=64 preprocess_ms=0.476 patch_embed_ms=1.763 position_embed_ms=1.021 blocks_ms=355.704 merger_ms=5.376 vision_forward_ms=363.864 vision_total_ms=364.340`。文本主干仍为 `privateANE+CPU`，视觉塔仅用 CPU FP32（诚实记录非 ANE 执行）。
- 图像输入均为无损 PNG，`http_input` 原样重放自参考 manifest；`image-square-only` 70 tokens、`image-wide-text-appended` 177 tokens（6 个 MRL 维度全通过）、`image-portrait-array-first` 102 tokens、`image-asymmetric-explicit-middle` **88/88 tokens**（修正后真正位于文本中间，见第 9 节）。最低图文余弦对官方 `0.9998601334`（portrait）与 `0.9998747848`（wide d=2560），均 PASS。
- 视觉塔输出 2560 维与文本主干同宽；`out_hidden=2560`、`297` 张量、`blocks=24` 均与配置一致；最终图像向量由文本主干处理视觉块后池化，整个链路实测通过。

## 5. CLI / HTTP 拒绝、音频拒绝与恢复

### CLI

| 检查 | 实际结果 | 退出码 | 结论 |
| --- | --- | ---: | :---: |
| `--version` | `ghost-ane-embed 0.1.0` | 0 | PASS |
| `--pooling mean` | `option '--pooling' value 'mean' is rejected ... model 'wemm-embedding-4b' only supports its native 'last' pooling over the final <embedding> token (token id 248077)` | 1 | PASS（点名 4B） |
| `--ane-quant w8a8` | `explicit --ane-quant w8a8 rejected: embedded activation calibration 'wemm-w8a8-cal-v2-852d82908d5ea27b' does not match this model's projection layout (expected 96 calibrated projection kernels but model layout has 128)` | 1 | PASS（无匹配校准表拒绝） |

### HTTP 音频拒绝（无音频塔，全部预期 501）

| 输入路径 | HTTP | 结果 |
| --- | ---: | :---: |
| flat audio-only `{"input":{"audio":data:audio/wav;...}}` | 501 | PASS |
| array audio-only `{"input":[{"audio":...}]}` | 501 | PASS |
| flat audio + text | 501 | PASS |
| interleaved image + audio + text | 501 | PASS |
| `messages` 中 `input_audio` | 501 | PASS |
| flat video + `use_audio_in_video:true` | 501 | PASS |

所有响应均明确提示缺少 audio tower（`no WeMM audio tower is loaded ...` 或 `video audio track input is not available ... no audio tower weights`），未伪装成功。

### 其他拒绝与恢复

| 检查 | 请求/输入 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- | :---: |
| 非法维度 | `dimensions=2561` | 400 | 400 `'dimensions' value 2561 is not supported; supported dimensions are [64, 128, 256, 512, 1024, 2560]` | PASS |
| 远程图片 URL | `{"input":{"image":"https://example.com/a.png"}}` | 400 | 400 明确拒绝远程媒体下载 | PASS |
| 超长 >32768 | `"a " * 32775`（32780 tokens） | 400 | 400 `input is too long: 32780 tokens ... exceeds ... 32768-token context limit`（无静默截断） | PASS |
| `input`/`messages` 互斥 | 同时传递两者 | 400 | 400 `'input' and 'messages' are mutually exclusive` | PASS |
| 拒绝后文本恢复 | 13-token 短句 d=2560 | 200 且与拒绝前一致 | 200，`cosine_vs_before=1.0` | PASS |
| 拒绝后图像恢复 | `image-square-only` d=2560 | 200 且与拒绝前一致 | 200，`cosine_vs_before=1.0` | PASS |

## 6. 32768 / 32769 精确边界与恢复（`run_boundary.py`）

- 边界文本由 `tools/t50_reference/prepare_boundary.py` 使用官方 4B processor/tokenizer 离线生成：`boundary_32768.txt` = 32768 tokens，SHA-256 `22ee9b73a8c0193b5d9623a6db294fe379a483b81e7983b752bdb711e016c1b9`；`boundary_32769.txt` = 32769 tokens，SHA-256 `def4027782ceb37824ccd09d4f14a1509b9f242dc716b93389d481acbd527d60`；恢复短句 13 tokens。

| 阶段 | 输入/预期 | 实际结果 | 结果 |
| --- | --- | --- | :---: |
| 独立热启动 | `/health` 就绪 | `ready_s=22.632`, `loading_503=55`（`cache_status=hit`） | PASS |
| `/props` | 4B、32768、无音频 | `model=wemm-embedding-4b`, `context_length=max_context_length=32768`, `allow_truncate=false`, `truncation_policy=reject-overlong`, `output_dimensions=2560`, `modalities=[text,image,video]` | PASS |
| 边界前基线 | 短句 13 tokens | HTTP 200，`prompt_tokens=13/13`，`finite=true`，L2=`1.000096`，vector SHA-256 `47fccfcca58e4f1fca65cff70161c71d7302713b83202e5cfff7af15337b1641` | PASS |
| `boundary_32768` | 32768 tokens，预期 200/有限/归一化/2560 维 | HTTP 200，`prompt_tokens=32768/32768`，`dimension=2560`，`finite=true`，L2=`1.000108`（`|L2-1|=0.000108≤0.005`），耗时 `574303.66 ms`，vector SHA-256 `159c6d5e7b3799d7f1cf9be74843f7a0f479eab564da1ba691946eca21022351`；日志 `chunks=512 ane_kernels=59392 ane_eval_ms=41171.067 ane_pack_ms=36483.174 ane_unpack_ms=53209.658 cpu_aux_ms=442642.373 peak_rss_mb=4210.8 truncated=false` | PASS |
| `boundary_32769` | 32769 tokens，预期 400 且无 data | HTTP 400（`latency_ms=13.75`），`has_data=false`，错误 `input is too long: 32769 tokens ... exceeds the configured 32768-token context limit ... (no silent truncation)`；日志 `wemm request rejected: tokens=32769 limit=32768 allow_truncate=false` | PASS |
| 边界后恢复 | 短句 13 tokens，预期与基线一致 | HTTP 200，`prompt_tokens=13/13`，`cosine_vs_baseline=1.0`，vector SHA-256 同基线 `47fccf...1641` | PASS |
| 进程清理 | 精确 PID 退出后 `ioreg` | `exit_code=0`，`ioreg_clean_after_exit=true`（H1xANELoadBalancer 无 ghost-ane-embed 客户端） | PASS |

`run_boundary.py` 综合结果 `all_pass=true`、退出码 0；`source_readonly_unchanged=true`。证据：`t50-wemm-4b.boundary.json`、`t50-wemm-4b.boundary.log`、`t50-wemm-4b.boundary-ioreg-after-exit.txt`。

## 7. 性能、延迟与执行分布（真实服务实测）

### 7.1 短文本延迟与批量吞吐

- 短文本 64 桶 d=2560（首次 13 tokens，随后 10 次采样）：`min=209.33 ms`, `p50=223.19 ms`, `p95=237.18 ms`, `p99=238.32 ms`, `max=238.60 ms`（首次冷态/首次调用约 374 ms 已单列在文本表中）。
- Batch-4（3 条不同短文本 + 第 1 条重复，d=2560）：`total=947.32 ms` → 有效吞吐 **4.22 vectors/s**；顺序与隔离由 `run_acceptance.py` 记录，向量逐条按索引保存。
- 服务期进程峰值 RSS：`10,321,552,998` 字节（对应冷运行最大日志 `peak_rss_mb=9843.4`）；热启动 `2,694,001,459` 字节。Prometheus 指标快照：`docs/evidence/t50-wemm-4b.metrics.prom`。

### 7.2 请求级设备时间分解（来自服务日志 `wemm request ok`）

| 负载 | chunks | ane_kernels（次） | forward/total (ms) | ane_eval (ms) | ane_pack (ms) | ane_unpack (ms) | cpu_aux (ms) | 日志峰值 RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 13 tokens d=2560 | 1 | 116 | 223.991 / 224.039 | 61.790 | 16.136 | 25.494 | 120.263 | 9303.1 |
| 510 tokens d=2560 | 8 | 928 | 4705.328 / 4706.095 | 570.760 | 333.176 | 545.112 | 3250.715 | 9610.2 |
| 2725 tokens d=2560 | 43 | 4988 | 25275.985 / 25280.810 | 3014.219 | 2850.115 | 4052.328 | 15312.999 | 9776.8 |
| 8196 tokens d=2560 | 129 | 14964 | 85621.191 / 85631.176 | 9172.849 | 8604.600 | 12269.705 | 55283.155 | 9843.4 |
| 32768 tokens d=2560（边界日志） | 512 | 59392 | 574275.695 / 574286.984 | 41171.067 | 36483.174 | 53209.658 | 442642.373 | 4210.8 |

日志同时记录真实执行分布：32 层文本主干，116 个私有 ANE 内核/块步（`ane_layers=32`, `ane_kernels` 随 chunks 线性累加），GDN 状态 FP32；顶部 12 层 `mlp_down` 为 CPU Accelerate FP32（`cpu_mlp_down_layers=12`）；视觉塔单次 96×96 PNG 预处理 `0.476 ms`、24 个 block `355.704 ms`、merger `5.376 ms`、vision total `364.340 ms`（CPU FP32），端到端图文请求（含文本主干）约 1.46–2.67 s。

## 8. ANE 硬件归属证据（`ioreg` + `ane_trace`）

1. **进程存活期 `ioreg`**：冷运行 `len_512_en` d=2560 请求期间采样 `docs/evidence/t50-wemm-4b.ane-ioreg-H1xANELoadBalancer.txt`，其中 `ghost-ane-embed` 客户端行 **116** 个，示例 `"IOUserClientCreator" = "pid 44876, ghost-ane-embed"`；与本模型 116 个私有 ANE 内核数一致。另有系统 `aned` 客户端（非本进程），不计入归属。
2. **精确 PID 退出后复查**：`t50-wemm-4b.ane-ioreg-after-exit.txt`（主验收）与 `t50-wemm-4b.boundary-ioreg-after-exit.txt`（边界）均无 `ghost-ane-embed` 客户端（计数 0）；`pgrep -fl 'ghost-ane-embed|ane_trace'` 无输出。
3. **`ane_trace` 进程外 IOReport 计数**（`--ane-trace ./build/ane_trace`，两者 `child_exit_code=0`）：

| 通道 | `trace-sleep.json`（`/bin/sleep 1`，1076.45 ms / 11 samples） | `trace-workload.json`（真实 4B 服务 10×13-token HTTP 请求，28416.3 ms / 280 samples） |
| --- | --- | --- |
| `PMP0\|AF BW\|ANE L0 RD+WR` | delta=4528（全部 `2GB/s`） | delta=**124668**（`2GB/s` 122205，其余落入更高带宽档） |
| `PMP0\|AF BW\|ANE L1 RD+WR` | delta=4531（全部 `2GB/s`） | delta=**124667**（`2GB/s` 122189，其余更高档） |
| `PMP0\|DCS BW\|ANE L0/L1 RD+WR` | 4529 / 4530 | **124668 / 124667** |
| `PMP0\|DCS Floor\|ANE-DCS-BW` | 全部 `F1`（delta=24,772,204） | 出现低带宽档 `VMIN` 主导（delta=**680,858,705**，`F1` 599,331,921） |
| `PMP0\|SOC Floor\|ANE-LNK0/1-AF-BW` | 全部 `VMAX`（VOVD/VMIN 为 0） | 出现 `VMIN` 档（`ANE-LNK0` 587,596,100 / `ANE-LNK1` 587,596,078；delta 约 6.81e8） |
| `PMP0\|SOC-NI Util BW\|SOC-NI8 ANE UP` | delta=2（全部 `2GB/s`） | delta=**3752**（`2GB/s` 1289，其余更高档） |
| `PMP0\|SOC-NI Util BW\|SOC-NI9 ANEXL U` | 0/未出现 | delta=**3500**（`2GB/s` 1022，其余更高档） |

`trace-workload.log` 同时包含 10 条真实 `wemm request ok` 且 `cache_status=hit`，进程在 `ane_trace` 下按精确 PID 退出、`child_exit_code=0`。证据文件：`t50-wemm-4b.trace-sleep.json`、`t50-wemm-4b.trace-workload.json`、`t50-wemm-4b.trace-workload.log`。

## 9. 显式中间图文占位符审计与修正记录（实机前）

- **发现**：首版 `tools/t50_reference/collect_official.py` 的 `IMAGE_CASES` 中 `image-asymmetric-explicit-middle` 误把显式占位符写成单竖线字面 `<image>`，而 HTTP/引擎约定及官方 collector helper 识别的是 `<|image|>`。结果字面 `<image>` 留在正文、图像块追加到末尾，共 **91 tokens**，未测试中间位置；旧记录保留于 `/Volumes/外挂/cache/ghostane-t50-cache/references-4b-fp32.superseded-asymmetric-91t.json`（`ids_sha256=7d561767d718068928cc97edd265e13c32f4d86adb96929884471d09e1578c19`）。
- **修正与逐 ID 核对（离线，无引擎进程）**：改用正确 `<|image|>` 后，官方 processor 渲染为 `left side` + `<|vision_start|><image_pad>…<vision_end|>` + `right side`，网格 `[1,14,22]` → `merged_image_tokens=77`，**88 tokens**；按主线 Wemm 模板路径（`wemm_split_canonical_image_prompt` → `wemm_render_image_prompt(...,77)` → `WemmTokenizer::encode_rendered_prompt`）离线得到 88 个 ID，与官方 88 个 ID 逐位一致，`ids_sha256=deb78d563b6f9010b9d27209cf4bbe35f72ee7c98bcef454dbd542104fa637d9`。
- **实机验证结果**：修正后的 manifest `http_input` 重放至真实 4B 服务，HTTP 200、`actual_tokens=88/88`、`finite=true`、L2=`1.000159`、对官方余弦 **0.9999030326**（对 `bf16_prefix_*` 0.9999000514）、`max_abs=0.001101`、`latency_ms=1530.13`、PASS。其余三个图文用例 tokens 70/177/102 不受影响。完整审计记录见 `docs/evidence/t50-wemm-4b.placeholder-audit.json`。

## 10. 离线集成与单元测试摘要

- **与 465b405 的离线集成**：worktree 中 `465b405` 的 2841 个主树 blob 与磁盘逐一校验一致（除本单主动追加的两个测试文件）；与主线重复的 `src/wemm_model.cpp`、`src/wemm_vision.cpp` 自行实现已移除，完全复用 #65 通用无音频 VL 解析与 #63 的 32 层预算；`HEAD/index` 未在本单改写。
- **4B 独立测试**：`tests/wemm_multishard_config_tests.cpp` 新增 4B 配置/身份/MRL/IndexSignature 16 项（总计 **100 checks, 0 failures**）；`tests/wemm_vision_tests.cpp` 新增 4B 视觉几何 24×1024→2560 项（总计 **49 checks, 0 failures**）。回归全绿：`wemm_tests` 54、`wemm_video_tests` 58、`wemm_video_audio_tests` 51、`wemm_audio_tests` 58、`wemm_interleave_tests` 28、`wemm_long_context_tests` 71、`wemm_vision_gguf_tests` 51、`wemm_gguf_source_tests` 91、`wemm_mlx_source_tests` 94、`wemm_tokenizer_tests`（4B tokenizer）117、`wemm_task_prompt_tests`（4B tokenizer）74，全部 exit 0。
- **官方参考**：`tools/t50_reference/collect_official.py` 在 CPU FP32 采集 6 文本 + 4 无损 PNG 图文（110 数组），`source_readonly_unchanged=true`；原生 `WemmModel` CPU FP32 对官方参考 6 维余弦最小 `0.999994875`（门限 0.9999，exit 0）；离线 `WemmVisionTower` CPU 探测 4B 视觉塔 `load_ms=788.1`/`forward_ms=393.4`，`64×2560` 有限值。
- 离线/实机均未修改官方只读源；实机工具仅通过 CLI/HTTP 访问真实进程，`run_acceptance.py`/`run_boundary.py` 按精确 PID 发送 SIGTERM/SIGKILL，无宽泛 `pkill`。

## 11. 复现命令

```bash
# 1. 构建与离线单测
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8 --target ghost-ane-embed ane_trace wemm_multishard_config_tests wemm_vision_tests wemm_tests
./build/wemm_multishard_config_tests && ./build/wemm_vision_tests && ./build/wemm_tests

# 2. 官方 PyTorch CPU 参考（外部独立采集，不进入引擎运行时）
HOME=/tmp/ghostane-t50-home CFFIXED_USER_HOME=/tmp/ghostane-t50-home \
  TMPDIR=/Volumes/外挂/cache/ghostane-t50-cache/tmp HF_HOME=/Volumes/外挂/cache/hf-home \
  PYTHONDONTWRITEBYTECODE=1 /Volumes/外挂/cache/wemm-ref-venv/bin/python -u tools/t50_reference/collect_official.py \
  --model-dir /Volumes/外挂/cache/wemm-embedding-4B-official \
  --out-dir /Volumes/外挂/cache/ghostane-t50-cache/references-4b-fp32 --dtype float32

# 3. 离线准备 32768/32769 边界文本
HOME=/tmp/ghostane-t50-home CFFIXED_USER_HOME=/tmp/ghostane-t50-home \
  TMPDIR=/Volumes/外挂/cache/ghostane-t50-cache/tmp HF_HOME=/Volumes/外挂/cache/hf-home \
  PYTHONDONTWRITEBYTECODE=1 /Volumes/外挂/cache/wemm-ref-venv/bin/python -u tools/t50_reference/prepare_boundary.py \
  --model-dir /Volumes/外挂/cache/wemm-embedding-4B-official \
  --out-dir /Volumes/外挂/cache/ghostane-t50-cache/boundary

# 4. 真实服务验收（需独占 ANE 窗口；本单已执行，exit 0 / all_pass=true）
HOME=/tmp/ghostane-t50-home CFFIXED_USER_HOME=/tmp/ghostane-t50-home \
  TMPDIR=/Volumes/外挂/cache/ghostane-t50-cache/tmp \
  PYTHONDONTWRITEBYTECODE=1 /Volumes/外挂/cache/wemm-ref-venv/bin/python -u tools/t50_reference/run_acceptance.py \
  --binary ./build/ghost-ane-embed --ane-trace ./build/ane_trace \
  --model-dir /Volumes/外挂/cache/wemm-embedding-4B-official \
  --ref-dir /Volumes/外挂/cache/ghostane-t50-cache/references-4b-fp32 \
  --cache-dir /Volumes/外挂/cache/ghostane-t50-cache/ane-cache \
  --home-dir /tmp/ghostane-t50-home --tmp-dir /Volumes/外挂/cache/ghostane-t50-cache/tmp \
  --out-dir docs/evidence --prefix t50-wemm-4b

# 5. 32768/32769 边界验收（同一独占窗口内、复用热缓存；本单已执行，exit 0 / all_pass=true）
HOME=/tmp/ghostane-t50-home CFFIXED_USER_HOME=/tmp/ghostane-t50-home \
  TMPDIR=/Volumes/外挂/cache/ghostane-t50-cache/tmp \
  PYTHONDONTWRITEBYTECODE=1 /Volumes/外挂/cache/wemm-ref-venv/bin/python -u tools/t50_reference/run_boundary.py \
  --binary ./build/ghost-ane-embed \
  --model-dir /Volumes/外挂/cache/wemm-embedding-4B-official \
  --boundary-dir /Volumes/外挂/cache/ghostane-t50-cache/boundary \
  --cache-dir /Volumes/外挂/cache/ghostane-t50-cache/ane-cache \
  --home-dir /tmp/ghostane-t50-home --tmp-dir /Volumes/外挂/cache/ghostane-t50-cache/tmp \
  --out-dir docs/evidence --prefix t50-wemm-4b
```

## 12. 证据文件清单

- 报告与审计：`docs/evidence/t50-wemm-4b.md`、`t50-wemm-4b.json`、`t50-wemm-4b.placeholder-audit.json`
- 属性/指标：`t50-wemm-4b.props-initial.json`、`t50-wemm-4b.props-after-image.json`、`t50-wemm-4b.models.json`、`t50-wemm-4b.metrics.prom`
- 冷/热与负载日志：`t50-wemm-4b.service-cold.log`、`t50-wemm-4b.service-warm.log`、`t50-wemm-4b.trace-workload.log`
- 边界：`t50-wemm-4b.boundary.json`、`t50-wemm-4b.boundary.log`、`t50-wemm-4b.boundary-ioreg-after-exit.txt`
- 硬件归属：`t50-wemm-4b.ane-ioreg-H11ANEIn.txt`、`t50-wemm-4b.ane-ioreg-H1xANELoadBalancer.txt`、`t50-wemm-4b.ane-ioreg-after-exit.txt`、`t50-wemm-4b.trace-sleep.json`、`t50-wemm-4b.trace-workload.json`
- 参考与记录：`/Volumes/外挂/cache/ghostane-t50-cache/references-4b-fp32/{manifest.json,vectors.npz}`；旧错误占位记录 `/Volumes/外挂/cache/ghostane-t50-cache/references-4b-fp32.superseded-asymmetric-91t.json`；边界 `/Volumes/外挂/cache/ghostane-t50-cache/boundary/`

## 13. 已知非阻塞观察

1. 4B checkpoint 未声明 `embedding_inference` / `pooling_type` / `embedding_dimension` / `embedding_token_id`；主线 #65 按无音频 VL 通用规则从 `text_config.hidden_size`、`matryoshka_dimensions`、`tokenizer.json` 与 `max_position_embeddings` 推导，`pooling_normalization` 取家族约定 `bf16_prefix`、`pooling_type` 取 `LAST`。实机结果与该协议及官方参考一致。
2. 启动横幅仍打印静态文案 `loading WeMM-Embedding-Omni private ANE trunk`；`/props`、`/v1/models`、池化约束报错、`IndexSignature` 与日志其余字段均正确报告 `wemm-embedding-4b`。
3. 视觉塔运行在 CPU FP32（`cpu_aux`/`vision` 明确上报 `compute_units=cpu`），文本主干在私有 ANE；未将视觉计算冒充 ANE 执行。
4. 全部验收进程已退出，`ioreg` 与 `pgrep` 均无残留；ANE 窗口已释放。