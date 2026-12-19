# T45b Gemma 音频包自动转换证据

- 工单：GhostAneEmbed #61 [T45b] Gemma 音频包自动转换（关联 Home Repo #13，用户故事 10、11）
- 分支 / 基准：`issue/61-t45b-gemma-audio-auto-convert` / `52a36d0`
- 采集时间：2026-12-19（Asia/Shanghai）
- 主机：arm64 / macOS 27.2.1；H11ANEIn（h17，16 核，FirmwareLoaded=Yes）
- 证据采集引擎二进制 SHA-256：`0792eca1e88065647f7099cc6ec4ba943400d59c6e39adc6688b7a6f97ed23df`（完整黑盒 60 checks/0 failures 在此构建上采集）。simplify 清理未使用字段/常量后的最终重建二进制：`44ea4f79ad6ad7a39c9bd9c0dc0a7303b2312d44d8e30e43a957714a2459a8b2`；清理不改变转换/缓存/HTTP 行为，最终重建上已重跑核心单测与 ctest 子集（4/4 Passed，见 §7 与 [ctest-core.txt](t45b-gemma-audio-auto-convert.ctest-core.txt)）。
- 运行时零 Python：转换、缓存校验、Core ML 编译/加载、HTTP 服务均为原生 C++/ObjC++ 进程；Python 仅用于外部独立采集/比对与夹具准备，不在引擎运行路径。
- 范围：EmbeddingGemma 2 官方只读 safetensors 目录 → 原生 `EmbeddingGemma2Audio.mlpackage`（`audio_512`，FP16 ML Program，`cpuAndNeuralEngine`）首次音频请求自动转换 + 编译；双层内容寻址缓存（生成包层、编译产物层）；源/配置变化失效；缺音频权重纯文本源诚实 `unavailable` + HTTP 501。静态桶仍为 T36 的 512 soft tokens（2048 mel frames）；8192 共享上下文、视觉 T45a、音图混合不在本单范围。

## 1. 输入、版本与配置

- 官方参考模型：`google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e`（Apache-2.0）
- 只读源目录：`/Volumes/外挂/cache/gemma-official/google-embeddinggemma-2`；转换仅以只读方式打开，所有缓存/输出写入外部 `--cache-dir`，绝不写源目录。
- 源文件 SHA-256（采集后复核；与 T14/T36 固定源一致）：
  - `model.safetensors`：1,488,915,288 bytes，`197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79`
  - `config.json`：4,455 bytes，`b8f1e9931b57fbc054acdb445c41765d55b0074c58d145fa82839941ad1b5bb3`
  - `tokenizer.json`：32,170,510 bytes，`4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4`
- 官方参考（外部独立采集，沿用 T36 同口径）：`tools/gemma_audio_reference/references/google-embeddinggemma-2/audio_cases.json`；`official-pytorch-fp32-cpu`（FP32 compute over official BF16 checkpoint weights；PyTorch 2.14.1 / transformers 5.22.2）；门限余弦 ≥ **0.999**。
- 实际档位/设备：`audio_512`、bucket 512 tokens / 2048 frames、profile `fp16`、MLComputeUnits `cpuAndNeuralEngine`、requested_quant `original`、converter version `native-audio-mlprogram-fp16-v1`；ML Program 指纹：
  - `model.mlmodel` 372,673 bytes SHA-256 `a9474fc0ee8afe6425e0652a252513ffb3e617de41dcb7ec77c576b01ff0c393`
  - `weight.bin` 586,417,088 bytes SHA-256 `ca72661f4ca0cd7cd6f191e5eeb6b5f9f1ecc1cc07f1380e5f1e40cf65baea2e`
  - 与原 T36 转换报告逐字节哈希一致（重构后真实转换复验：248 张量 / 293,026,592 元素 / 3069 MIL ops / 277 weight blobs / overflow=0 / nonfinite=0 / max_abs=106）。
- 环境隔离：`HOME=CFFIXED_USER_HOME=/tmp/ghostane-t45b-home`，`TMPDIR=/tmp/ghostane-t45b-tmp`；真实黑盒工作与缓存目录 `/Volumes/外挂/cache/t45b-evidence-work/ghostane-t45b-audio-blackbox-QAVIy8`（仓库外，测试进程动态预留端口，退出仅按精确子进程 PID/句柄回收）。

## 2. 原生自动转换与双层内容寻址缓存

- **实现边界**：
  - `src/gemma_audio_converter.{h,cpp}`：`GemmaAudioWeightProvider` 可注入权重的 MIL 构图接口 + 真实 `SafetensorsFile` provider；新增只读权重清单校验 `inspect_gemma_audio_safetensors_weights`（config `audio_config` 与 752 个规范张量/形状/dtype，不读取权重 payload）。真实构图与 T36 输出逐字节一致。
  - `src/gemma_audio_cache.{h,cpp}`：纯 C++ 内容寻址缓存辅助（无 CoreML/ObjC 依赖）：只读源指纹（复用 raw 源排序全文件聚合）、生成包 manifest、编译源指纹（生成包 3 文件 + 原始源清单）、原子暂存/发布/失效；复用 `coreml_cache` manifest 校验与原子发布。
  - `src/gemma_audio.{h,mm}`：首个音频请求在真实引擎进程内自动完成“生成层校验/原生转换 → 编译层校验/编译/加载”，不需要用户准备 `-mm` 音频包；两层均有 checksum manifest、原子发布、损坏失效重建与缓存命中校验。
  - `src/coreml_cache.{h,cpp}`：可选 `converter_version` 与自定义 artifact 目录名（默认空/文本名保持 T13a/T14/T28 既有键与行为不变）；`SafetensorsFile::tensor_names` 只读枚举。
- **缓存布局与键隔离**：
  - 生成包层：`<cache>/audio_generated/<generation_key>/`，含 `EmbeddingGemma2Audio.mlpackage`、`conversion_report.json`、`manifest.json`。`generation_key = SHA256(format/version + raw-source SHA256 + config{model,audio_512,512,fp16,cpuAndNeuralEngine,original,converter_version})`；raw 源指纹覆盖 `config.json`/`model.safetensors`/`tokenizer.json` 等全部只读常规文件。
  - 编译产物层：`<cache>/coreml_audio/<compile_key>/`，含 `EmbeddingGemma2Audio.mlmodelc` 与 `manifest.json`；`compile_key` 绑定生成包 3 文件哈希、原始源清单（即使配置变化后重新生成的包字节相同也不复用旧编译产物）、OS 版本与运行配置/转换版本。
  - 校验：命中时必须重算并验证 manifest 的源/配置/键、全部生成资产与编译文件的大小与 SHA-256；失败/缺清单则失效重建，manifest 最后以 fsync+rename 原子写出，半成品不会被视为命中。
- 真实冷启动日志（[cold.service.log](t45b-gemma-audio-auto-convert.cold.service.log)）：
  - `gemma audio native conversion ready: decision=generated ... ops=3069 blobs=277 model_bytes=372673 weight_bytes=586417088 conversion_ms=4132.584 key=f3284e...3beefa`
  - `gemma audio tower ready: ... cache_decision=miss cache_action=compile key=4aa3955c...50ea ... compile_ms=569.954 load_ms=11834.706 total_ms=31142.365 compile_calls=1 ...`
  - 冷启动文本塔 ready 36,181.2 ms（含 raw 文本转换+编译）；首条音频 HTTP 52,782.9 ms（含音频转换 4,132.6 ms + 编译 570.0 ms + Core ML/ANE 加载 11,834.7 ms）；随后同进程音频请求 88–124 ms。
- 真实热启动（相同缓存、同源目录；[warm.service.log](t45b-gemma-audio-auto-convert.warm.service.log)）：
  - `gemma audio native conversion ready: decision=cache-hit ... validate_ms=285.065 conversion_ms=0.000 reason="manifest and artifact checksums verified (3 compiled files, 1 generated assets)"`
  - `gemma audio tower ready: cache_decision=hit cache_action=load ... compile_ms=0.000 load_ms=96.635 ... compile_calls=0 ...`
  - 热进程 `/health` ready 2,344.4 ms（独立采集器复测 2,054.4 ms）；缓存 manifest 内容与 mtime 在命中运行前后完全一致。

## 3. 真实服务 6 例官方参考逐项对照（冷启动 vs 缓存命中）

入口：`POST /v1/embeddings`，扁平 `input` 为 `{"audio": <本地 WAV 路径>[, "text": ...]}`；服务由真实引擎进程启动：`ghost-ane-embed -m /Volumes/外挂/cache/gemma-official/google-embeddinggemma-2 --host 127.0.0.1 --port <ephemeral> --cache-dir <cache>`（**无 `-mm/--mmproj`**）。

| 用例 | 输入（audio + text） | 预期 | 冷启动实际 | 热缓存实际 | 判定 |
| --- | --- | --- | --- | --- | --- |
| audio-tone440-only | tone440_0.8s.wav；无 text | 200，768d，有限，L2，tokens 24，cos ≥ 0.999 | 200，768d，norm 1.000000004，cos **0.999980210**，tokens 24/24，52,782.9 ms（含转换+编译+加载） | 200，768d，norm 1.000000004，cos **0.999980210**，tokens 24/24，3,056.1 ms（含塔加载） | PASS |
| audio-chirp-only | chirp_0.5s.wav；无 text | 200，768d，L2，tokens 17，cos ≥ 0.999 | 200，768d，norm 1.000000011，cos **0.999991381**，tokens 17/17，124.2 ms | 200，768d，norm 1.000000011，cos **0.999991381**，tokens 17/17，89.1 ms | PASS |
| audio-tone1k-text | tone1k_1.6s.wav；`a steady pure tone of one kilohertz` | 200，768d，L2，tokens 54，cos ≥ 0.999 | 200，768d，norm 1.000000005，cos **0.999916949**，tokens 54/54，88.4 ms | 200，768d，norm 1.000000005，cos **0.999916949**，tokens 54/54，88.8 ms | PASS |
| audio-speech-only | speech.wav；无 text | 200，768d，L2，tokens 71，cos ≥ 0.999 | 200，768d，norm 1.000000004，cos **0.999997459**，tokens 71/71，91.8 ms | 200，768d，norm 1.000000004，cos **0.999997459**，tokens 71/71，90.2 ms | PASS |
| audio-speech-text | speech.wav；`a spoken sentence about a quick brown fox` | 200，768d，L2，tokens 80，cos ≥ 0.999 | 200，768d，norm 1.000000003，cos **0.999997009**，tokens 80/80，91.5 ms | 200，768d，norm 1.000000003，cos **0.999997009**，tokens 80/80，91.7 ms | PASS |
| audio-speech-explicit-placeholder | speech.wav；`The spoken sentence: <|audio|> is a clear voice sample.` | 200，768d，L2，tokens 82，cos ≥ 0.999 | 200，768d，norm 1.000000002，cos **0.999997716**，tokens 82/82，92.0 ms | 200，768d，norm 1.000000002，cos **0.999997716**，tokens 82/82，92.4 ms | PASS |

- 6/6 全部有限、768 维、L2 范数误差 ≤ 1.1e-8、prompt_tokens 与官方逐项一致；最小余弦 **0.999916949**（门限 0.999）。
- 冷/热向量逐元素最大绝对差 **0.000000**（黑盒断言 max abs diff ≤ 1e-6；完整热响应向量在 JSON 的 `warm_run.cases[*].actual.response`）。
- 独立采集器 20 次已加载音频塔纯音频请求延迟：min 89.247 / p50 90.402 / p95 92.679 / max 92.679 / mean 90.622 ms（仅记录同条件实测，不宣称分位优化或批量吞吐优化；有效吞吐约 11.0 请求/秒，1 worker 顺序请求）。
- 记录限制：首条冷请求延迟包含一次性转换、编译与加载；热缓存首条请求包含 Core ML 加载；延迟样本来自上述 6 条及 20 次重复请求，不构成 8192 长上下文或媒体性能承诺。

## 4. 源/配置变化失效与只读源不变

- **config.json 变化**：同一只读源克隆（外部工作目录），`config.json` 追加一个换行字节（其余不变），以同一缓存启动真实服务：
  - 新生成键 `908304a7ad621af6abcec4a44fa7341ba402b5df509f239f377215af188195d1`（≠ 冷键 `f3284e...beefa`），日志 `decision=generated conversion_ms=3801.419`；
  - 新编译键 `ca96f5c0320cd5a372adbfb6167680b2e954b482b3868db439bbc9796632fd72`（≠ 冷键 `4aa395...50ea`），`cache_decision=miss cache_action=compile compile_calls=1`；
  - 新缓存条目 manifest/checksum 校验命中；转换报告 `source_config_sha256=840cf8...` 与官方不同；变体源目录快照保持不变。日志：[config-variant.service.log](t45b-gemma-audio-auto-convert.config-variant.service.log)。
- **model.safetensors 变化**：克隆源中翻转一个真实音频权重（`audio_tower.layers.0.feed_forward1.ffw_layer_1.linear.weight` 首值最低尾数位）：
  - 源 `model.safetensors` SHA-256 `197a3296...553d79` → `ff4152f3...58675`；
  - 生成键 `93340f76e4442c59d122c9fe6651f04dd6840f3544fa526d3ab88386ade88bd3`、编译键 `42acdee1def447796518b6a690476cef83b7825a7672a30213f7e66983b708c6`，均与冷键/配置变体键不同；`decision=generated conversion_ms=3483.800`、`compile_calls=1`；
  - 生成 `weight.bin` SHA-256 `ca7266...baea2e` → `9d258f83...10e766`，证明权重变化真实传播；变体源目录快照保持不变。日志：[source-variant.service.log](t45b-gemma-audio-auto-convert.source-variant.service.log)。
- **只读源不变**：黑盒在运行前对官方源目录采集逐常规文件 `inode/mtime_ns/size/SHA-256` 快照；冷转换+编译后、全部冷/热与变体运行后均逐项相等（见 [blackbox-tests.txt](t45b-gemma-audio-auto-convert.blackbox-tests.txt) 的 4 条 unchanged 断言与 JSON `source.files`）。源目录未被修改。

## 5. 缺音频权重的纯文本目录：诚实 unavailable + HTTP 501

- 夹具（仓库外测试夹具，外部 Python 一次性改写，不参与运行时）：`/Volumes/外挂/cache/t45b-fixtures/pure-text-official`：从官方只读 `model.safetensors` 删除全部 752 个 `audio_tower.*`/`embed_audio.*` 张量，保留 624 个非音频张量（877,599,782 bytes，SHA-256 `1ae258a0...895d6`）；`config.json`/`tokenizer.json` 原样复制（**config 仍声明 audio_config**，证明判定来自只读 safetensors 头部而非仅看配置）。
- 只读权重校验：`inspect_gemma_audio_safetensors_weights` 返回 `kAbsent`、observed audio tensors=0、无错误；`looks_like_gemma_audio_safetensors_directory` 为 false。
- 真实服务（独立缓存 `cache-pure-text`）：
  - `/props` HTTP 200，`modalities=["text"]`（不含 audio）；`/v1/models` 同样仅 text；
  - `POST /v1/embeddings {"input":{"audio":".../speech.wav"}}` → **HTTP 501**，`{"error":"audio input is not available: this model instance has no audio resources (EmbeddingGemma2Audio.mlpackage or convertible official audio_tower/embed_audio weights). ..."}`；
  - 随后纯文本请求 HTTP 200、768d，重复请求响应逐字节一致（恢复）；
  - 启动日志 `gemma audio tower: state=unavailable available=no source=unavailable reason="raw safetensors directory has no audio weights: model.safetensors contains no audio_tower/embed_audio tensors (text-only source)"`，且缓存目录不产生 `audio_generated`。
  - 日志：[pure-text.service.log](t45b-gemma-audio-auto-convert.pure-text.service.log)、[pure-text-collector-service.log](t45b-gemma-audio-auto-convert.pure-text-collector-service.log)；实际响应在 JSON `pure_text_degradation.actual`。
- 其他拒绝/降级单测：缺 `audio_config`、部分音频张量、错 dtype（F16）、错形状、损坏 safetensors 均不被误报为可用；部分缺失给出 `incomplete audio resources` 诊断；缺资源 `GemmaAudioTower::create` 拒绝创建。

## 6. 计算计划、设备与运行期 ANE 实证

- 冷/热真实服务加载日志均打印：`compute plan: function=audio_512 ops=3069; cpu ops=26 weight=0.027487; neural_engine ops=2414 weight=0.972448; unassigned ops=629 weight=0.000000`。主干 97.2448% 算子权重分配给 ANE（CPU/未分配为辅助/编译折算项；不以 compute plan 代替运行期观测）。
- 运行期：外部采集器在已加载音频塔的真实服务发送多条本地音频 HTTP 请求期间，每 50 ms 采样 `ioreg -l -w0 -r -c H1xANELoadBalancer`：68 个样本全部命中目标服务 PID 的 `ghost-ane-embed` 客户端记录（68/68）；完整快照 [ane-ioreg-during.txt](t45b-gemma-audio-auto-convert.ane-ioreg-during.txt)（含目标服务 PID 的 59 条 direct-path client 记录，目标服务日志为 [warm-collector-service.log](t45b-gemma-audio-auto-convert.warm-collector-service.log)）。
- 硬件节点快照 [ane-ioreg-H11ANEIn.txt](t45b-gemma-audio-auto-convert.ane-ioreg-H11ANEIn.txt)：H11ANEIn，ANE 核数 16，架构 h17，FirmwareLoaded=Yes。

## 7. 纯单元测试（秒级，合成夹具，无真实模型/CoreML）

命令（真实退出码均为 0；原始输出见对应文件）：

| 测试目标 | 命令 | 退出码 | 结果 | 原始输出 |
| --- | --- | ---: | --- | --- |
| gemma_audio（含 T45b 新纯单测） | `HOME=/tmp/ghostane-t45b-home CFFIXED_USER_HOME=/tmp/ghostane-t45b-home TMPDIR=/tmp/ghostane-t45b-tmp ./build/gemma_audio_tests tools/gemma_audio_reference/audio` | 0 | 63 checks, 0 failures（63 checks 含 T45b 权重/MIL/缓存/降级 + 音频预处理） | [gemma-audio-unit.txt](t45b-gemma-audio-auto-convert.gemma-audio-unit.txt) |
| gemma_converter（T14 回归） | `./build/gemma_converter_tests` | 0 | 41 checks, 0 failures | [gemma-converter-unit.txt](t45b-gemma-audio-auto-convert.gemma-converter-unit.txt) |
| gemma_audio_blackbox（T36 原生 mel 回归） | `./build/gemma_audio_blackbox_tests tools/gemma_audio_reference/audio tools/gemma_audio_reference/references/google-embeddinggemma-2` | 0 | 6 checks, 0 failures | [gemma-audio-blackbox.txt](t45b-gemma-audio-auto-convert.gemma-audio-blackbox.txt) |
| gemma_cache（T13a 缓存回归） | `./build/gemma_cache_tests` | 0 | 85 checks, 0 failures | [gemma-cache-unit.txt](t45b-gemma-audio-auto-convert.gemma-cache-unit.txt) |

T45b 纯单测逐项覆盖（全部合成 safetensors 头/小文件，无 293M 权重分配）：

- **音频权重校验**：规范清单 752 = 248 weights + 480 clipped-linear scalars + 12 relative_k_proj + 12 per_dim_scale；完整清单接受（observed=752）；缺 config、零音频张量诚实 absent；部分缺失/错 dtype/错 shape/损坏文件拒绝为 incomplete 并给出张量名诊断。
- **MIL 构建**：注入合成 provider（shape-only placeholder 权重、逐张量不同 scalar 值避免常量去重），图恰好消费全部 752 个张量各一次（248/480/24 调用），`audio_512` 构图序列化 3239 MIL ops + 29 derived blobs（官方真实模型因 310 个不同 clip 常量去重后为 3069 ops，真实转换 CLI 复验已核对 T36 哈希与 3069/277）；序列化模型声明 `audio_512`/`input_features`/`conv_mask0`/`attention_bias`/`audio_tokens`；bucket 0/33 被拒绝。
- **缓存键隔离**：同源同配置确定性；config/model/tokenizer 任一变化 → 新 generation key；bucket/profile/converter_version/OS 变化 → 键隔离；恢复源恢复原键；生成层与编译层各自 manifest+checksum 验证；篡改 conversion_report / 生成包 weight / 编译产物 byte → invalid 且失效重建/恢复命中；raw config 变化即使生成包字节相同也使编译键变化。
- **缺权重优雅降级**：`resolve_gemma_audio_resources` 对纯文本 raw / 包模式目录均 `available=false, source=unavailable`，不虚报 audio；partial 返回 incomplete 诊断；`GemmaAudioTower::create` 拒绝 unavailable 资源。

## 8. 真实服务黑盒验收（CLI + HTTP，外部参考与硬件跟踪）

命令（真实退出码 0；360 秒级，含冷/热/配置变体/源变体/纯文本）：

```bash
HOME=/tmp/ghostane-t45b-home CFFIXED_USER_HOME=/tmp/ghostane-t45b-home TMPDIR=/tmp/ghostane-t45b-tmp \
GHOSTANE_T45B_HOME=/tmp/ghostane-t45b-home GHOSTANE_T45B_TMPDIR=/tmp/ghostane-t45b-tmp \
GHOSTANE_T45B_WORK_DIR=/Volumes/外挂/cache/t45b-evidence-work \
GHOSTANE_T45B_PURE_TEXT_RAW_DIR=/Volumes/外挂/cache/t45b-fixtures/pure-text-official \
./build/gemma_audio_auto_blackbox_tests ./build/ghost-ane-embed \
  /Volumes/外挂/cache/gemma-official/google-embeddinggemma-2 \
  tools/gemma_audio_reference/audio \
  tools/gemma_audio_reference/references/google-embeddinggemma-2
```

结果：**60 checks, 0 failures（total 358.7 s）**，退出码 0；完整输出 [blackbox-tests.txt](t45b-gemma-audio-auto-convert.blackbox-tests.txt)。逐项输入/预期/实际机器可读汇总见 [t45b-gemma-audio-auto-convert.json](t45b-gemma-audio-auto-convert.json)：

- 冷启动：无 `-mm`，`/props` 声明 audio；6/6 官方参考 PASS；conversion generated + compile_calls=1；生成层/编译层 manifest 校验 hit；源目录不变。
- 热重启：生成层 `decision=cache-hit`、编译层 `cache_decision=hit cache_action=load compile_calls=0`；6/6 PASS；冷/热向量 max abs diff 0.000000；缓存 manifest 未被改写。
- config 变体与源变体：新生成键/编译键，均 generate+compile，重算 manifest 校验 hit，源变体 weight.bin 哈希变化，变体源目录不变。
- 纯文本夹具：unavailable + 501 + 文本 200 恢复，全部断言 PASS。
- 官方源目录：运行前后 inode/mtime_ns/size/SHA-256 全部一致。

独立采集器产物（外部运行，用于交叉核对真实响应与硬件）：

- 完整热响应向量/逐项预期实际/延迟/失效与会话状态：[t45b-gemma-audio-auto-convert.json](t45b-gemma-audio-auto-convert.json)
- 冷/热/变体/纯文本真实服务日志：[cold.service.log](t45b-gemma-audio-auto-convert.cold.service.log)、[warm.service.log](t45b-gemma-audio-auto-convert.warm.service.log)、[config-variant.service.log](t45b-gemma-audio-auto-convert.config-variant.service.log)、[source-variant.service.log](t45b-gemma-audio-auto-convert.source-variant.service.log)、[pure-text.service.log](t45b-gemma-audio-auto-convert.pure-text.service.log)
- 缓存 manifest 与转换报告：[manifest.generated.json](t45b-gemma-audio-auto-convert.manifest.generated.json)、[manifest.compiled.json](t45b-gemma-audio-auto-convert.manifest.compiled.json)、[conversion-report.json](t45b-gemma-audio-auto-convert.conversion-report.json)
- 硬件跟踪：[ane-ioreg-during.txt](t45b-gemma-audio-auto-convert.ane-ioreg-during.txt)、[ane-ioreg-H11ANEIn.txt](t45b-gemma-audio-auto-convert.ane-ioreg-H11ANEIn.txt)

## 9. 代码边界与未决风险

- 新增：`src/gemma_audio_cache.{h,cpp}`、`tests/gemma_audio_auto_blackbox_tests.cpp`；扩展：`src/gemma_audio_converter.{h,cpp}`（重量清单校验 + 可注入 provider 的 MIL 构建；真实转换与 T36 字节哈希一致）、`src/gemma_audio.{h,mm}`（双层内容寻址缓存 + 失效/恢复 + 诊断）、`src/coreml_cache.{h,cpp}`（可选 converter_version/自定义 artifact 目录名，缺省保持旧行为）、`src/wemm_weights.{h,cpp}`（只读张量名枚举）、`tests/gemma_audio_tests.cpp`（T45b 纯单测）、`CMakeLists.txt`、`README.md`、本证据目录。未修改主 checkout、WeMM/GGUF/MLX 转换器或视觉路径。
- 缓存目录（`/Volumes/外挂/cache/t45b-evidence-work/...` ~7 GB）与纯文本测试夹具（`/Volumes/外挂/cache/t45b-fixtures/pure-text-official` 837 MB）在仓库外；不随代码入库，可按证据命令在独立目录重建。
- 限制：音频塔仍为静态 512 soft tokens（2048 frames）桶；8192 共享上下文/长音频、T45a 视觉自动转换与音图/video 混合保持后续工单范围；首次转换仍在首个音频请求时懒触发（启动仅文本塔，符合 T36/T45b 现状，未改变既有启动契约）；未做批量吞吐/分位延迟优化宣称；配置变体测试使用同一只读源的克隆文件，不改官方目录；外置缓存盘冷页加载耗时明显高于热页（见冷/热日志），未据此做性能优化宣称。
