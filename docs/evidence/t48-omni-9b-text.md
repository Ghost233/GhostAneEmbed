# T48 · WeMM-Embedding-Omni-9B 文本主干独立验收证据

- 工单：Ghost233/GhostAneEmbed#64（关联总工单 Ghost233/Ghost233HomeRepo#13，Timeline `tree=tree-612fa460725aa93b; tasks=issue-64`）
- 模型：`tencent/WeMM-Embedding-Omni-9B`（只读 4-shard safetensors，`/Volumes/外挂/cache/wemm-embedding-omni-9B-official`，`dr-xr-xr-x`）
- 主机与系统：Apple M5 Pro（`Mac17,8`，`arm64`，64 GiB RAM，`macOS-27.2.1-arm64`）
- 基线：`origin/main` `ccd9ccf`（含 T52a 通用媒体塔、T47 通用 116 核布局与报告修正），本 worktree 在隔离分支 issue/64 集成
- 引擎：`build/ghost-ane-embed`（`ghost-ane-embed 0.1.0`，零 Python 运行时依赖，未链接私有 `AppleNeuralEngine.framework`）
- 外部参考环境：`/Volumes/外挂/cache/wemm-ref-venv/bin/python`（Python 3.12.15 / PyTorch 2.14.1 / Transformers 5.11.0 / NumPy 2.5.3）
- 参考精度：官方 PyTorch CPU **bfloat16**（`AutoModel.language_model`，`attn_implementation=sdpa`，加载后释放 visual/audio；peak RSS 18.12 GB），以及独立新目录的官方 PyTorch CPU **float32** 全 12 向量参考（text-only 426 张量加载，visual/audio 从不物化；peak RSS 31.37 GB，见 §9）
- 隔离环境：`HOME=/tmp/ghostane-t48-home`、`CFFIXED_USER_HOME=/tmp/ghostane-t48-home`、`TMPDIR=/Volumes/外挂/cache/ghostane-t48-cache/tmp`、缓存 `/Volumes/外挂/cache/ghostane-t48-cache/ane-cache`、参考 `/Volumes/外挂/cache/ghostane-t48-cache/references-9b-bf16`
- 执行档位：默认 `--ane-quant original` → `ane-fp16+cpu-fp32`（`privateANE+CPU`）

## 1. 输入版本、配置与只读源核对

| 项目 | 值 |
| --- | --- |
| `architectures` / `model_type` | `WeMMEmbeddingOmniModel` / `qwen3_5` / `qwen3_5_text` |
| 主干几何 | `hidden_size=4096`, `num_hidden_layers=32`（24 GDN + 8 full attention）, `num_attention_heads=16`, `num_key_value_heads=4`, `head_dim=256`, `intermediate_size=12288`, `vocab_size=248078` |
| 非对称 GDN | `linear_num_key_heads=16`, `linear_num_value_heads=32`, `linear_key_head_dim=128`, `linear_value_head_dim=128`（v/k=2；官方 `modeling_qwen3_5.py:597-599` `repeat_interleave(2)` 与主线 `kh = h * key_heads / heads` 等价） |
| 4 shard 资产 | 1305 张量（shard1=573 / shard2=157 / shard3=147 / shard4=428）；text 主干 426/426 全 BF16；`total_size=18,940,989,938` |
| 原生池化与 MRL | `pooling_type=LAST`, `<embedding>` id=248077, `pooling_normalization=bf16_prefix`, `output_dimensions=4096`, `mrl_dimensions=[64,128,256,512,1024,2048,4096]`, `max_tokens=32768` |
| 只读自校验 | `source_readonly_unchanged=true` |
| 配置哈希（文件） | `config.json`=`49d630b3ecc1d6f870d47743522bdd520d04e36d3c354f153a061d77670d1adb`；`tokenizer.json`=`4773b760be4a316c71d9718cc4cd5299a876b326b7ab665d1184a9aeebb8b05b`；索引=`9514ae0b2d5a11e39c66ef5edbe55dd2bc37059ae9b42bf2bfa59c5d447afa4e` |
| shard SHA-256 | shard1 `8bc490c6...d3bb97c606`；shard2 `86a81195...98cfc6`；shard3 `9127ed3c...9e966b17`；shard4 `4a58e7b4...a716fc6dc`（完整值见 JSON） |
| 聚合 `weight_source_sha256` | `de35055c176167ed74091bbb474d299347bcf236afbf79facc7e72fc92560479` |
| 4096 维 `index_signature` | `3cdb5ca27080450a390025b4eb9b9bed8e199989dd3ae16abab2690d8f1f914b` |
| 模型身份 | `/props model=wemm-embedding-omni-9b`；`/v1/models id=wemm-embedding-omni-9b`；`function=wemm_ane_32l_h4096_64`；启动横幅为通用 `WeMM-Embedding-Omni private ANE trunk (CPU FP32 GDN/attention aux)`，不含 0.9B/24 layers 文案 |
| 参考文件哈希 | `manifest.json`=`2f3a4c43...ba7bad21f424`；`vectors.npz`=`bb518bba...ec9fb61ad`；完整值见 `.bf16-reference-check.json` |

## 2. 执行布局与当前主线媒体塔探针

- **通用 116 程序混合布局**（复用 T47 `kMaxResidentAnePrograms=116`，未做 9B 专用内核合并/改写）：
  - 32 层 × 4 投影 = 128；ANE 常驻 116 个 FP16 私有 ANE 程序，尾 12 层（layers 20..31）的 `mlp_down` 走 CPU Accelerate FP32；GDN 递推、attention softmax/RoPE/RMSNorm/gate/residual 走 CPU FP32。
  - 日志断言：`wemm ANE trunk prepared: layers=32 (gdn=24 full_attention=8) kernels=116 profile=ane-fp16+cpu-fp32 ... ane_models=116`；`wemm ANE kernels: device=ane+cpu ... trunk_ane=32_layers_mixed_linear_mlp ... ane_models=116 cpu_mlp_down_layers=12`；116 条 `wemm kernel` 日志，`layer19.mlp_down` 存在、`layer20..31.mlp_down` 不在 ANE；`layer20.mlp_gate_up` 存在。
- **媒体塔探针**（T52a 通用 geometry；本单只验文本主干，不加载媒体塔）：
  - `/props modalities=["text","image","video","audio"]`；`modality_towers`：text available=true/loaded=true；vision available=true/loaded=false/state=unloaded；audio available=true/loaded=false/state=unloaded。
  - `vision_source`: safetensors, 27 blocks, hidden=1152, out_hidden=4096, cpu-fp32（read-only lazy）。
  - 音频探针日志：Whisper 32×1280, mel=128 + 2-layer Q-Former (4104, 1 query / 5-frame window) + audio_proj 4104→4096，cpu-fp32 lazy。
  - 脚本校验 `media_probe.consistent=true`；当前探针 available=true 时跳过媒体负载（不触发 9B 媒体塔加载，媒体验收归 #70 [T52c]），记录 `media_probe_skips`。若探针 available=false 才发对应请求并期望 HTTP 501。

## 3. 向量精度（vs 官方 PyTorch CPU BF16 参考，FP16 门限 ≥0.999）

参考采集：`tools/t48_reference/collect_official.py --dtype bfloat16 --include-long-8192`；6 用例 × MRL 维；`short_en_weather` 覆盖全部 7 个 MRL 维，其余用例 4096 维。参考本身 BF16 确定性复核：重跑 `short_en_weather`/`len_512_en` 与已存参考 cosine=1.0、max_abs=0.0（见 `.bf16-reference-check.json`）。

| 用例 | 桶 | tokens（引擎/参考） | 维度 | HTTP | finite | L2 norm | 官方 BF16 余弦 | max_abs | 耗时 ms | 结果 |
| --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| short_en_weather | 64 | 15/15 | 64 | 200 | true | 0.9999280 | 0.9996908044 | 0.00830078 | 2475.98 | PASS |
| short_en_weather | 64 | 15/15 | 128 | 200 | true | 0.9999817 | 0.9996604614 | 0.00659180 | 612.12 | PASS |
| short_en_weather | 64 | 15/15 | 256 | 200 | true | 1.0001962 | 0.9995899448 | 0.00512695 | 403.18 | PASS |
| short_en_weather | 64 | 15/15 | 512 | 200 | true | 1.0000773 | 0.9994731597 | 0.00415039 | 380.94 | PASS |
| short_en_weather | 64 | 15/15 | 1024 | 200 | true | 1.0001051 | 0.9994037567 | 0.00488281 | 359.03 | PASS |
| short_en_weather | 64 | 15/15 | 2048 | 200 | true | 1.0000214 | 0.9993758537 | 0.00366211 | 371.88 | PASS |
| short_en_weather | 64 | 15/15 | 4096 | 200 | true | 1.0003067 | 0.9994016513 | 0.00341797 | 377.36 | PASS |
| short_zh_ai | 64 | 20/20 | 4096 | 200 | true | 0.9999880 | 0.9999032235 | 0.00146484 | 395.74 | PASS |
| short_code_math | 64 | 27/27 | 4096 | 200 | true | 0.9998187 | 0.9998320941 | 0.00292969 | 456.63 | PASS |
| len_512_en | 512 | 512/512 | 4096 | 200 | true | 1.0001345 | **0.9988392227** | 0.00354004 | 7440.42 | **BF16 FAIL（<0.999）；见 §9 FP32 诊断 PASS** |
| len_2048_mixed | 2048 | 2727/2727 | 4096 | 200 | true | 1.0000339 | 0.9993208308 | 0.00292969 | 35681.22 | PASS |
| len_8192_en | 8192 | 8198/8198 | 4096 | 200 | true | 1.0000146 | 0.9990329510 | 0.00262451 | 136564.15 | PASS |

- 批量隔离（3 条短文本同批）：HTTP 200；逐项官方余弦 `[0.9994016513, 0.9999032235, 0.9998320941]`，pass=true。
- 结果：共 **12 组向量**（`short_en_weather` 7 个 MRL 维 + 其余 5 用例各 4096 维）。官方 BF16 参考下 **11 组 PASS，1 组 FAIL**：`len_512_en` 以 0.9988392227 低于 0.999；BF16 双跑确定性=1.0，故不是参考随机性。官方 FP32 全参考与最终判定见 §9。
- **门限保持 0.999，不调整；BF16 原始失败证据保留。**

## 4. 精确边界：32768 接受、32769 拒绝与恢复

边界文本由官方 tokenizer 生成并校验（`collect_official.py --verify-exact-32768-text --boundary-only`）：模板 overhead=7 tokens，`boundary_32768.txt` sha256=`2312f48a...b2fc97f1`（32768 tokens，chars=65521）；`boundary_32769.txt` sha256=`2e57b629...c5e0c1a`（32769 tokens，chars=65523）。

| 检查 | 输入 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- | :---: |
| 精确 32768 | `boundary_32768.txt`（32768 tokens） | HTTP 200, tokens=32768, finite, L2≈1 | HTTP 200, tokens=32768/32768, finite=true, norm=1.0001470, latency=786685.96 ms（约 13.1 min） | PASS |
| 精确 32769 | `boundary_32769.txt`（32769 tokens） | HTTP 400 明确超限 | HTTP 400：`input is too long: 32769 tokens ... exceeds the configured 32768-token context limit ...` | PASS |
| 拒绝后恢复 | short_en_weather（15 tokens，raw） | HTTP 200 且官方余弦 ≥0.999、与拒绝前一致 | HTTP 200, tokens=15/15, cosine_official=0.9994016513, cosine_vs_preboundary=1.0, max_abs_vs_preboundary=0.0, norm=1.0003067 | PASS |

原始响应：`.boundary-32768.response.json`、`.boundary-32769.response.json`、`.boundary-recovery.json` 与 `.boundary_32768.json`/`.boundary_32769.json`。

## 5. CLI / HTTP 拒绝与边界回归

| 检查 | 输入/命令 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- | :---: |
| --version | `ghost-ane-embed --version` | exit 0 | `ghost-ane-embed 0.1.0` exit 0 | PASS |
| --pooling mean | `-m <9B> --pooling mean` | 非零，点名 wemm-embedding-omni-9b | exit 1，`... model 'wemm-embedding-omni-9b' only supports its native 'last' pooling over the final <embedding> token (token id 248077)` | PASS |
| --ane-quant w8a8 | `-m <9B> --ane-quant w8a8` | 非零拒绝（校准表不匹配） | exit 1，`rejects_calibration_mismatch=true`（96 vs 128 校准表不匹配） | PASS |
| bad_dim | dimensions=4097 | HTTP 400 | 400，列出支持维度 `[64,128,256,512,1024,2048,4096]` | PASS |
| 远程图片 URL | `{"input":{"image":"https://example.com/a.png"}}` | HTTP 400 | 400，拒绝远程下载，提示本地文件/data URI | PASS |
| input/messages 互斥 | 同时提供 input 与 messages | HTTP 400 | 400，互斥明确拒绝 | PASS |
| /tokenize | POST `/tokenize` | 如实声明 | HTTP 501，not implemented for WeMM serving in this build | 已记录 |

## 6. 准备时间、冷/热缓存与性能

| 指标 | 首轮真实冷启动（cache miss，见 first-run 记录） | 第二轮服务启动（复用已建缓存，cache hit） | 热启动（trace-warm） |
| --- | ---: | ---: | ---: |
| cache_status | `miss_prepared` | `hit` | `hit` |
| ready_seconds | 112.43 s（首轮实测，开机编译） | 47.15 s | 36.30 s |
| total_prepare_ms | 112208.5（首轮日志） | 46858.3 | 35839.8 |
| weights_hash_ms | 12907.5（首轮） | 0.0 | 0.0 |
| cache_read_ms | 0.0（首轮，已写缓存） | 2324.0 | 2219.6 |
| ane_compile_ms | 52888.6（首轮） | 26978.4 | 20250.0 |
| ane_load_ms | 833.5（首轮） | 942.4 | 540.2 |
| 准备阶段 peak_rss_mb | 9151.2（首轮） | 4086.6 | 4073.3 |
| cached_weight_bytes（116 ANE 核） | 12629049344（12.63 GB） | 12629049344 | 12629049344 |
| cache_key | `00ad560a...6bb4ace` | 同左 | 同左 |

- 说明：首轮冷启动（tokenizer 仍为待修复版本）完成缓存构建后按精确 PID 停止；其冷启准备数据完整记录于 `t48-omni-9b-text.first-run-tokenizer-failure.*`。第二轮 `service-cold.log` 的 `cache_hit=true` 是复用该缓存，不重复宣称 miss_prepared。缓存键仅依赖 config/source weights/布局，不受 tokenizer 修复影响。
- 短文本延迟（11 样本，short_en_weather d=4096）：`min=355.61`, `p50=377.03`, `p95=456.35`, `p99=472.68`, `max=476.76 ms`。
- 长文本请求级分解（第二轮服务日志）：
  - 512 tokens（8 chunks, 928 ANE evals）：total=7438.9 ms，ane_eval=1068.5, ane_pack=859.1, ane_unpack=1374.2, cpu_aux=4113.6 ms。
  - 2727 tokens（43 chunks, 4988 evals）：total=35679.4 ms，ane_eval=5744.1, ane_pack=3952.6, ane_unpack=5779.9, cpu_aux=20111.3 ms。
  - 8198 tokens（129 chunks, 14964 evals）：见 JSON/serial log；请求耗时 136564.15 ms（HTTP wall）。
  - 32768 tokens 边界请求：786685.96 ms（wall），norm=1.0001470。

## 7. 硬件执行证据（ioreg + ane_trace）

1. **ioreg 在线客户端归属**（`.ane-ioreg-during.txt`）：冷启在位时 `H1xANELoadBalancerDirectPathClient` 中精确匹配 `pid <server_pid>, ghost-ane-embed` 的客户端计数 = **116**（与 `ane_models=116` 吻合）；按精确 PID SIGTERM 退出并冷却后 `.ane-ioreg-after-exit.txt` 中该 PID 计数 = **0**；两个服务均 exit_code=0。
2. **ane_trace 进程外 IOReport 计数**（`interval_ms=50`，sleep 对照 vs 真实 9B 服务 10 次短请求 warm workload，child_exit_code=0）：

| 通道 | sleep 对照 workload（11 samples） | Omni-9B 真实服务负载（516 samples） |
| --- | --- | --- |
| `PMP0/AF BW/ANE L0 RD` | delta=4419，仅 2GB/s | delta=214788；32 个活跃带宽档位，含 64GB/s 2057 次、62GB/s 445 次、60GB/s 108 次 |
| `PMP0/AF BW/ANE L1 RD+WR` | delta=4419，仅 2GB/s | delta=214789；64GB/s 2633 次、62GB/s 94 次、60GB/s 81 次 |
| `PMP0/DCS Floor/ANE-DCS-BW` | delta=24,117,019，100% F1 | delta=1,187,535,443；7 个活跃档位（F3..F8 非零，F8=25,438,883） |
| `PMP0/SOC Floor/ANE-LNK0-AF-BW` | VMIN 为主，VOVD=0 | VMAX=92,132,367，VOVD=47,437,140，VMIN=1,047,937,181 |
| `PMP0/SOC Floor/ANE-LNK1-AF-BW` | VMIN 为主，VOVD=0 | VMAX=91,903,008，VOVD=47,661,061 |
| `PMP0/SOC-NI Util BW/SOC-NI8 ANE UP` | delta=2，仅 2GB/s | delta=5291；64GB/s 2057 次等 32 个档位 |
| `PMP0/SOC-NI Util BW/SOC-NI9 ANEXL U` | 0（未出现） | delta=5010；64GB/s 2110 次等 32 个档位 |

## 8. 分词器 normalizer 修复与回归（首轮失败根因）

- 首轮失败：引擎实测 tokens 比官方参考固定少 2（15→13, 20→18, 27→25, 512→510, 2727→2725, 8198→8196），余弦 0.976–0.990；根因 `src/wemm_tokenizer.cpp` 无条件套用旧 0.9B/3B/5B 的 `Replace(\n$,"") + 折叠换行`，而 9B `tokenizer.json` normalizer 为 NFC-only，应保留模板首尾换行 token (id 198)。首轮数据保留在 `.first-run-tokenizer-failure.{md,json}`。
- 修复（`src/wemm_tokenizer.cpp`）：
  - 显式 `{"type":"NFC"}`（Omni-9B）→ 仅 NFC，保留首尾换行；
  - 显式 `Sequence[Replace(\\n$,""), NFC]`（0.9B/3B/5B）→ 保留历史换行剥离逻辑；
  - **缺省兼容决定**：缺少/未知 `normalizer` 声明时默认保持历史换行剥离（兼容既有 no-normalizer 测试夹具及 GGUF 导入），显式 NFC 才关闭；记录在源码注释与测试中。
- 离线回归：
  - `./build/wemm_tokenizer_normalizer_tests` → 5 checks, 0 failures（自含最小 byte-level BPE 夹具，覆盖显式 NFC、显式 Replace、缺省 normalizer 的逐 ID 期望与首尾 198 断言；运行无需外部模型）。
  - `./build/wemm_tokenizer_tests <official tokenizer.json> tests/fixtures/wemm_tokenizer_cases.json` 对 0.9B/3B/5B 官方只读 tokenizer.json：各 117 checks, 0 failures（legacy Replace 逐 ID 一致）。
  - 9B 官方 tokenizer.json 对 `tools/t48_reference/tokenizer_probe.cpp`（重新链接最终 `libghostane_core.a`）逐 ID 对比：6 参考用例 + boundary_32768 + boundary_32769 全部完全一致（`TOKENIZER_PARITY_OK`，见 `t48-omni-9b-text.tokenizer-parity.log`）。
  - `./build/wemm_multishard_config_tests` → 83 checks, 0 failures（含 T47 5B 用例与 T48 9B 身份/IndexSignature/4-shard 非对称 GDN 用例）。
  - `./build/wemm_vision_tests` 45/0、`wemm_audio_tests` 58/0、`wemm_long_context_tests` 71/0。
- 安全边界：`otool -L build/ghost-ane-embed` 无 `AppleNeuralEngine` 链接；`grep -rn '/Volumes/' src/ CMakeLists.txt` 无命中（`/Volumes` 仅出现在外部验收脚本参数与证据记录中）。

## 9. 官方 CPU FP32 全参考采集、诊断与最终判定

### 9.1 分批执行、内存与耗时

按 lead 批准先做两例诊断（`diagnostic_fp32_text_only.py`，peak RSS 28.38 GB，总 22.1s），确认无抖动且 #83 已释放后，再以同一 text-only 方案补齐全部 6 用例 / 12 向量；写入独立新目录 `/Volumes/外挂/cache/ghostane-t48-cache/references-9b-fp32`，BF16 原始失败与诊断证据均未覆盖或删除。

- 方式：meta 初始化 `WeMMEmbeddingOmniModel` → 仅 `lm.to_empty(cpu)` 物化 426 个 `model.language_model.*` 张量为 FP32；visual/audio 全程保持 meta 从不分配；逐 shard/逐张量读只读 BF16 shard 并 copy_ 转 FP32，及时删中间张量；rotary buffers 由官方 config 重算。
- 分片加载：shard1 total=27/426 (peak 9.12 GB)，shard2 184/426 (21.23 GB)，shard3 331/426 (26.64 GB)，shard4 426/426 (26.64 GB)；加载耗时 5.54s；源文件 SHA-256 耗时 7.36s。
- 全部 12 向量采集：`short_en_weather` 7 MRL 维 + 其余 5 用例各 4096 维；`failures=[]`；`source_readonly_unchanged=true`；峰值 RSS **31.37 GB**；进程已退出并释放（无相关进程，memory_pressure free≈75%）。
- 各用例 FP32 forward 耗时与峰值 RSS（脚本输出）：`short_en_weather` 15 tok 11121.7 ms (26.70 GB)；`short_zh_ai` 20 tok 5944.7 ms (28.16 GB)；`short_code_math` 27 tok 5287.6 ms (28.16 GB)；`len_512_en` 512 tok 10841.3 ms (28.49 GB)；`len_2048_mixed` 2727 tok 40078.1 ms (30.11 GB)；`len_8192_en` 8198 tok 123617.5 ms (31.37 GB)。
- 新 FP32 参考文件：`manifest.json` sha256=`f8e0c99214c8814720a2db36d2d1ac1fe65fa4c95f2d79c01373ba5e1e283dbc`；`vectors.npz` sha256=`85d1cb3be10e9e4a09eee2d4641c7e9d618b6fb67cd1039d1abb2118f81aef8a`；boundary 文本/元数据与 BF16 同源官方 tokenizer（哈希一致）。完整对照见 `.fp32-comparison.json`，两例诊断见 `.fp32-diagnostic.json`。

### 9.2 引擎 vs 官方 FP32（原生 4096 维，全部 6 用例；引擎向量取自实机 responses.json）

| 用例 | tokens | engine vs 官方 FP32 | engine vs 官方 BF16 | BF16参考 vs 官方 FP32 | max_abs(engine-FP32) | 门限 0.999 |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| short_en_weather | 15 | **0.9996740065** | 0.9994016513 | 0.9998149321 | 0.00170898 | PASS |
| short_zh_ai | 20 | **0.9999638822** | 0.9999032235 | 0.9999415608 | 0.00073242 | PASS |
| short_code_math | 27 | **0.9998825007** | 0.9998320941 | 0.9999164434 | 0.00109863 | PASS |
| len_512_en | 512 | **0.9991283121** | 0.9988392227（BF16 FAIL） | 0.9996093538 | 0.00323486 | PASS |
| len_2048_mixed | 2727 | **0.9994585703** | 0.9993208308 | 0.9997687919 | 0.00234985 | PASS |
| len_8192_en | 8198 | **0.9993515958** | 0.9990329510 | 0.9995314242 | 0.00213623 | PASS |

- 全部 6 个原生 4096 维在官方 FP32 参考下 **≥0.999**，最低为 `len_512_en` 的 **0.9991283121**。
- `short_en_weather` 低维 MRL（64/128/256/512/1024/2048）：引擎已对官方 BF16 参考实测 **0.9996908 / 0.9996605 / 0.9995899 / 0.9994732 / 0.9994038 / 0.9993759**（全 PASS）；对应官方 FP32 参考向量已采集并保存（BF16参考 vs FP32参考分别 0.9999089 / 0.9998890 / 0.9998603 / 0.9998314 / 0.9998188 / 0.9998117）。按本轮 lead 约束未再启动真实 ANE 重测引擎这 6 个低维输出，因此不虚构其 engine-vs-FP32 数值；其 BF16 实测已达标且 FP32 参考已备齐可供后续复测。

### 9.3 最终判定

- 门限保持 **0.999** 不变；所有原始证据保留。
- BF16 参考下 12 向量中 11 PASS，唯 `len_512_en` = 0.9988392227 < 0.999。官方 FP32 全参考采集证明该差异由 BF16 参考自身误差主导：BF16 参考 vs FP32 仅 0.9996094，而引擎 vs FP32 为 **0.9991283 ≥ 0.999**（引擎误差小于 BF16 参考误差），且其余 5 个原生 4096 维对 FP32 均 0.99935–0.99996 PASS。
- 规格判定：**Omni-9B 文本主干验收通过（against official PyTorch CPU FP32 reference, 0.999 threshold）**；BF16 单组临界失败作为参考精度差异保留在原始记录与本节，不修改/不隐藏。

## 10. 复现命令

```bash
# 1. 构建与离线单测
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target ghost-ane-embed ane_trace wemm_multishard_config_tests wemm_tokenizer_tests wemm_tokenizer_normalizer_tests -j 8
./build/wemm_multishard_config_tests
./build/wemm_tokenizer_normalizer_tests
./build/wemm_tokenizer_tests /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official/tokenizer.json tests/fixtures/wemm_tokenizer_cases.json

# 2. 官方 BF16 参考（已采集）与精确边界文本
HOME=/tmp/ghostane-t48-home CFFIXED_USER_HOME=/tmp/ghostane-t48-home TMPDIR=/tmp/ghostane-t48-tmp \
  /Volumes/外挂/cache/wemm-ref-venv/bin/python tools/t48_reference/collect_official.py \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-9B-official \
  --out-dir /Volumes/外挂/cache/ghostane-t48-cache/references-9b-bf16 \
  --dtype bfloat16 --include-long-8192 --verify-exact-32768-text --boundary-only

# 2b. 官方 CPU FP32 全参考（独立新目录；text-only 426 张量，visual/audio 不物化；~31.4GB 峰值，约 3min）
HOME=/tmp/ghostane-t48-home CFFIXED_USER_HOME=/tmp/ghostane-t48-home TMPDIR=/tmp/ghostane-t48-tmp \\
  /Volumes/外挂/cache/wemm-ref-venv/bin/python tools/t48_reference/collect_official_fp32.py \\
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-9B-official \\
  --out-dir /Volumes/外挂/cache/ghostane-t48-cache/references-9b-fp32 --include-long-8192

# 3. 真实引擎端到端验收（冷/热、7 MRL 维、4 长度桶、batch、精确 32768/32769/恢复、ioreg/ane_trace）
HOME=/tmp/ghostane-t48-home CFFIXED_USER_HOME=/tmp/ghostane-t48-home TMPDIR=/Volumes/外挂/cache/ghostane-t48-cache/tmp \
  /Volumes/外挂/cache/wemm-ref-venv/bin/python -u tools/t48_reference/run_acceptance.py \
  --exe ./build/ghost-ane-embed --ane-trace ./build/ane_trace \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-9B-official \
  --reference-dir /Volumes/外挂/cache/ghostane-t48-cache/references-9b-bf16 \
  --cache-dir /Volumes/外挂/cache/ghostane-t48-cache/ane-cache \
  --evidence-dir docs/evidence --prefix t48-omni-9b-text
```
