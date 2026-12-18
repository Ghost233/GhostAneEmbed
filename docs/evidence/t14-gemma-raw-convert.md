# T14 EmbeddingGemma 2 原始权重原生转换证据（真实 Core ML / ANE 服务）

- 工单：GhostAneEmbed #17 [T14] Gemma 原始权重转换（父项 Home Repo #13；用户故事 10、11）
- 分支 / 派单基准：`issue/17-t14-gemma-raw-convert` / `b8ce31d02767fdabe572c9086c555959213b1cc385b85de67cf16881c5bd2e33`
- 采集时间：2026-12-18T18:30–18:35Z（`docs/evidence/t14-gemma-raw-convert.json` 记录 2026-12-18T18:32:06Z）
- 主机：arm64 / macOS 27.2.1 (Build 26B131) / 16 ANE cores（h17）/ binary sha256 `28599d1acbaf79286d146fbe4b120449b979cc36ec2aa774e283051e42e9a48d`
- 引擎：原生 C++20 / Objective-C++；`otool -L build/ghost-ane-embed` 仅列出 Accelerate、CoreFoundation、CoreML、Foundation、IOSurface、libicucore、libz、libc++、libSystem、libobjc（见 `t14-gemma-raw-convert.otool-L.txt`），**运行时无 Python / coremltools / protobuf 库依赖，也不起任何 Python 子进程**。
- Python 仅用于外部验收环境（`/Volumes/外挂/cache/t14-ref/venv` 中的 numpy + 官方参考向量比对、证据收集脚本）与开发期原型验证；未进入引擎源码或 CMake 构建/运行路径。

## 输入版本、配置与实际档位

- 只读官方源目录：`/Volumes/外挂/cache/gemma-official/google-embeddinggemma-2`（未写入；测试子进程 HOME/CFFIXED_USER_HOME/TMPDIR 重定向到 `/tmp/ghostane-t14-home`，编译/生成缓存通过 `--cache-dir` 显式指向 `/Volumes/外挂/cache/...`）。
- 参考来源：`google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e`（官方参考向量 manifest）；外部参考文件 sha256：`cases.json` `90775a092247503c9934110903d00e376bd512ac3347bbe23fcff9443c71a3b1`，`mrl_cases.json` `2a40805926f2d40b052bc58cbca00f7eed7ff523295b491046f51c212b36b5a9`。
- 输入源 SHA-256（只读，快照前后逐文件 diff 为空、inode/mtime/size 快照 diff 也为空，见 `*.source-sha256-{before,after}.txt`、`*.source-stat-{before,after}.txt`）：

| 输入文件 | 字节 | SHA-256 |
| --- | ---: | --- |
| `model.safetensors` | 1,488,915,288 | `197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79` |
| `config.json` | 4,455 | `b8f1e9931b57fbc054acdb445c41765d55b0074c58d145fa82839941ad1b5bb3` |
| `tokenizer.json` | 32,170,510 | `4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4` |
| `tokenizer_config.json` | 1,599 | `17bd5d6e9364ca49a534e1502076593317c298d4a663623091ed45388f004874` |

- 源目录完整指纹（9 个只读文件，按相对路径排序聚合）：`6a18f9073dc9aa5d1cb4ed57a55d292bb14c252617761bd688b79fd89b680a80`；写入缓存 manifest 的 `source.files` 与 `source.sha256`。
- 架构校验：`config.model_type=embedding_gemma2`、`architectures=[EmbeddingGemma2Model]`、`text_config.model_type=embedding_gemma2_text`、24 层、hidden 512、intermediate 2048、4 attention heads、2 KV heads、head_dim 256、embedding_dim 768、sliding_window 512、vocab 262144、hidden_activation `gelu_pytorch_tanh`、rms_norm_eps 1e-6、`layer_types` 中 full_attention 位于 5/11/17/23（per_layer_config head_dim 512、num_key_value_heads 1），rope_theta sliding=10000 / full=1000000。完整 config 副本见 `t14-gemma-raw-convert.conversion-report.json` 的 `config` 节。
- 实际档位：fp16 ML Program（compute_precision FLOAT16），`MLComputeUnitsCPUAndNeuralEngine`，功能 `embed_64`，64-token 短桶，默认 768 维，MRL `[128,256,512,768]`，图内均值池化+投影+L2 归一化，输出 float32；宿主对 MRL 仅截断前 d 维并 FP64 重新 L2 归一化。
- 转换统计（`conversion_report.json`）：412 个 BF16 权重张量、136,784,920 个元素转换为 FP16；源 dtype 全部 BF16（F32 张量 0）；最大有限幅值 `87.5`；**FP16 溢出 0，非有限值 0**；外置 `embeddings.bf16` 134,217,728 个 BF16 元素（268,435,456 字节，sha256 `56ebbdbfd706c827f3fae1d97aa39135c7ddc0f1e6d9b12f8565f84bbfbda877`，与 `language_model.embed_tokens.weight` 原始小端 BF16 字节一致），最大幅值 0.5234375，非有限 0。

## 原生生成产物与内容寻址缓存

- 生成入口：`ghost-ane-embed -m <google-embeddinggemma-2-safetensors-dir> --cache-dir <cache>` 自动识别原始 safetensors 目录（不新增 CLI 必需参数），在 `<cache>/coreml/<cache_key>/` 内生成并发布。本次证据缓存 entry：`/Volumes/外挂/cache/t14-evidence-cache/coreml/643f8070a2712e9e4671e79286c8fdb5951005c62c076ffaea8b52bea7169f3d`。
- 转换实现：`src/mlprogram_writer.{h,cpp}` 直接写 Core ML ML Program protobuf（`model.mlmodel`，specificationVersion 9，`mlProgram` field 502，MIL opset `CoreML8`）和 MIL blob v2 `weight.bin`（64 字节文件头: count=401, version=2；每个 blob 64 字节头 magic `0xdeadbeef`, version 1, size, data offset + 64 字节对齐数据）；`src/gemma_safetensors_converter.{h,cpp}` 复用 `wemm_weights.{h,cpp}` 的只读 mmap `SafetensorsFile` 解析（新增只读 `raw_view` 访问器），实现 BF16/F32→FP16 RNE、溢出/非有限检测、RoPE 表、24 层 embed_64 图、外部 BF16 表、tokenizer 副本与转换报告。
- 缓存复用 `src/coreml_cache.{h,cpp}`：`--cache-dir > GHOST_ANE_EMBED_CACHE_DIR > $HOME/Library/Caches/GhostAneEmbed > passwd home > /tmp/GhostAneEmbed` 优先级不变；manifest 格式 `ghostane-embed-coreml-cache-manifest/1` 新增可选 `generated_files` 清单（6 个生成资产，逐文件大小+SHA-256 校验），编译产物 `.mlmodelc` 仍按 4 个文件校验；缓存键绑定源指纹、model/function/bucket/compute_units/profile/OS 版本。
- 热命中验证：启动时验证 source fingerprint、生成资产（package/embeddings/tokenizer/report）和编译产物全部哈希，命中后直接 `MLModel load`，不重新转换、不调用 `compileModelAtURL`；warm 运行后 manifest 字节/mtime 不变（`warm_manifest_unchanged=true`）。

生成及输出文件（完整副本 `t14-gemma-raw-convert.manifest.json`、`t14-gemma-raw-convert.conversion-report.json`）：

| 文件（相对 entry） | 字节 | SHA-256 |
| --- | ---: | --- |
| `EmbeddingGemma2Text.mlpackage/Manifest.json` | 617 | `d1e7de8b974456250e398a86cdb62b9c2bfc6fd41bc63da63c311a3a386d1dc3` |
| `EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel` | 585,647 | `a546ba1724b0b5e95d7ef51603814dbc7701f98399391c2f68157219e29638ee` |
| `EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights/weight.bin` | 273,791,616 | `149527b68910b5ff9787f3ece3cf7979f95333849ff235274b49eded7daec592` |
| `embeddings.bf16` | 268,435,456 | `56ebbdbfd706c827f3fae1d97aa39135c7ddc0f1e6d9b12f8565f84bbfbda877` |
| `tokenizer.json` | 32,170,510 | `4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4` |
| `conversion_report.json` | 8,452 | `cfc7673b46fe1143d1d382dec4d56bb0db81f56285e3d85087c235d679144c68` |
| `EmbeddingGemma2Text.mlmodelc/model.mil` | 573,307 | 由 manifest `artifact.files` 记录 |
| `EmbeddingGemma2Text.mlmodelc/weights/weight.bin` | 273,791,616 | 由 manifest `artifact.files` 记录 |

- 生成包：`model.mlmodel` 含 4,784 个 MIL 操作、401 个 weight blob（去重后的 412 个权重张量 + 4 个按输出宽度共享的全零 bias + 2 个 RoPE cos/sin 表，按表值去重）；`Manifest.json` 为合法 MLPackage 清单；生成后由现有 `MLModel.compileModelAtURL` 编译，未用 coremlcompiler CLI 或任何 Python 工具。
- 生成目录/缓存中不写入模型源目录；源目录只读性由冷/热运行前后 SHA-256、inode、mtime、size 逐文件比对确认（黑盒测试与证据脚本均验证），`source_directory_is_read_only=true`。

## 冷转换+编译 vs 热缓存命中（真实进程实测）

专用证据采集（`collect.py`，共享机当时有其他工单进程占用 ANE/CoreML，冷启动绝对值受争用影响；同一缓存热启动对照如下）：

| 阶段 | 就绪耗时 | /health loading 采样 | 日志关键字段 |
| --- | ---: | ---: | --- |
| 冷启动：转换+编译+加载 | 105,479.3 ms | 1,909 次 503 loading，随后 200 ok | `coreml cache decision=miss action=compile ... compile_ms=931.441 load_ms=39794.120 total_ms=105039.829 compile_calls=1`；`gemma raw conversion decision=generated calls=1 conversion_ms=7408.195` |
| 热缓存命中 | 3,411.1 ms | 63 次 503 loading，随后 200 ok | `coreml cache decision=hit action=load ... compile_ms=0.000 load_ms=170.756 total_ms=3394.151 compile_calls=0`；`gemma raw conversion decision=cache-hit calls=0 conversion_ms=0.000` |

- 最终代码黑盒复测（`t14-gemma-raw-convert.blackbox-tests.txt`，主机重启后重跑，binary sha256 `28599d1acbaf79286d146fbe4b120449b979cc36ec2aa774e283051e42e9a48d`）同样记录冷/热加载期 `/health` 503 → 200：冷启动就绪 35,086.8 ms、热命中 2,344.3 ms；此前同代码运行记录为冷 47.1–94.0 s、热 3.2–3.7 s，随共享主机 Core ML/ANE 争用波动；两者均未出现无声截断或错误状态。
- 冷启动日志明确记录转换时间 `conversion_ms=7408.195`（原生 C++ 写出 585 KB model + 273.8 MB weights + 268.4 MB embeddings + tokenizer + report）、Core ML 编译时间 `compile_ms=931.441`、模型加载 `load_ms=39794.120`，以及启动总耗时；热命中时转换和编译计数均为 0。
- 原生转换统计/输入/配置/设备目标/输出哈希记录在 `conversion_report.json`；`manifest.json` 记录实际 profile=fp16、compute_units=cpuAndNeuralEngine、function=embed_64、bucket=64、OS 版本 `Version 27.2.1 (Build 26B131)`、源文件清单、生成资产清单和编译产物清单。
- 日志原文：`t14-gemma-raw-convert.cold.log`、`t14-gemma-raw-convert.warm.log`；实测缓存 entry 的 `manifest.json`、`conversion_report.json` 副本也在 evidence 目录。

## ANE compute plan 与运行期 IOKit 实证

- 真实服务启动日志 compute plan：`compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000`（Neural Engine 权重 1.000000；460+ 未分配 op 为常量/非计算类 op）。
- 真实推理负载：冷启动 `collect.py` 连续 50 次真实 `/v1/embeddings` 请求（128/256/512/768 维轮转），50/50 HTTP 200，总耗时 222.1 ms。负载期间执行 `ioreg -l -w0 -r -c H1xANELoadBalancer`，原始快照 `t14-gemma-raw-convert.ane-ioreg-during.txt` 中观察到：

```
+ -o H1xANELoadBalancerDirectPathClient  <class H1xANELoadBalancerDirectPathClient, ...>
  |     "IOUserClientCreator" = "pid 91107, ghost-ane-embed"
```

  其中 `pid 91107` 即本次证据采集的真实 T14 服务进程（脚本记录 `server_pid=91107`）。说明：共享 macOS 主机上同时存在其他工单 worktree 的 ghost-ane-embed 进程（IOKit 快照中另有其他 pid），证据按 `IOUserClientCreator` 的 pid 精确归属本次服务，未将其他进程的 ANE 客户端误算为本工单。
- ANE 硬件节点 `ioreg -l -w0 -r -c H11ANEIn`（`t14-gemma-raw-convert.ane-ioreg-H11ANEIn.txt`）：ANEDevicePropertyNumANECores=16，ANEDevicePropertyANEHWBoardType=544，ANEArchitectureTypeStr=h17，ANEVersion=256/Minor=17。
- `conversion_report.json` 的 `target_compute_units=cpuAndNeuralEngine` 与日志 `embedding engine ready: compute_units=cpuAndNeuralEngine profile=fp16 bucket=64 tokens` 对应；compute plan 仅预检，运行期 IOKit 客户端与真实请求结果共同构成 ANE 使用证据。

## 精度与向量误差（逐 case / 逐 MRL 维度）

- 对照参考：`tools/gemma_embedding_reference/references/google-embeddinggemma-2/`（官方 PyTorch FP32 compute over official BF16 checkpoint；`official-pytorch-fp32-cpu`）。验收门限：有限值、L2 归一化、cosine ≥ 0.999（Gemma 用 BF16/FP32 参考），MRL 128/256/512/768 逐维重新归一化后同门限。
- 冷/热两轮结果完全一致（所有 case 余弦在 15 位小数一致；黑盒测试额外直接比较首条向量 max abs diff = 0.000000）。

### 原生 768 维（9/9 PASS；冷/热最小余弦 `0.999984093537`）

| case | 输入（raw） | token 预期/实际 | L2 范数 | 对官方参考 cosine | 最大绝对差 | 有限值 | 结果 |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| text-en-short | `hello world` | 4/4 | 0.999999995 | 0.999995605115 | 0.000344 | True | PASS |
| text-en-sentence | `The quick brown fox jumps over the lazy dog.` | 12/12 | 1.000000000 | 0.999984093537 | 0.000656 | True | PASS |
| text-zh-basic | `北京今天的天气怎么样？` | 8/8 | 0.999999997 | 0.999997235884 | 0.000286 | True | PASS |
| text-code | `def add(a, b):\n    return a + b\n` | 16/16 | 1.000000001 | 0.999991984831 | 0.000538 | True | PASS |
| text-multilingual | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 22/22 | 1.000000005 | 0.999993889630 | 0.000449 | True | PASS |
| text-raw-literal | `task: search result \| query: What is the capital of France?` | 16/16 | 0.999999998 | 0.999997156520 | 0.000266 | True | PASS |
| text-punctuation-whitespace | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 18/18 | 1.000000000 | 0.999994433434 | 0.000356 | True | PASS |
| text-near-bucket | (53-token 长句，完整输入见题录 JSON) | 53/53 | 1.000000003 | 0.999995499240 | 0.000393 | True | PASS |
| text-at-bucket-64 | (64-token 整桶句，完整输入见题录 JSON) | 64/64 | 1.000000000 | 0.999995401067 | 0.000365 | True | PASS |

### MRL 128 / 256 / 512 / 768（9 cases × 4 维 = 36 项，冷/热全部 PASS）

| 请求 dimensions | 响应回显/长度 | 最小 L2 范数偏差范围 | 最小余弦（冷/热同值） | 有限值 |
| ---: | --- | --- | ---: | --- |
| 128 | 128/128 | [0.9999999825, 1.0000000202]（max |L2-1| 2.02e-8） | 0.999989869674 | True |
| 256 | 256/256 | [0.9999999979, 1.0000000185]（max |L2-1| 1.85e-8） | 0.999986831188 | True |
| 512 | 512/512 | [0.9999999929, 1.0000000043]（max |L2-1| 7.07e-9） | 0.999985529454 | True |
| 768 | 768/768 | [0.9999999948, 1.0000000047]（max |L2-1| 5.22e-9） | 0.999984093537 | True |

- 逐项 36 行的 HTTP 状态、回显维度、L2 范数、cosine、max_abs_diff 与输入文本保存在 `t14-gemma-raw-convert.json` 的 `cold_vectors.mrl` / `warm_vectors.mrl`；黑盒测试逐项断言 `dimensions` 回显、向量长度、有限值、L2 归一化与 cosine ≥ 0.999。
- 超长输入（官方 overflow case：77 tokens）：HTTP 400 `{"error":"input is too long: 77 tokens exceeds the 64-token short bucket supported by this build"}`；明确拒绝且不静默截断。
- **分工边界**：本次只实现并验证最短桶 `embed_64`（64 tokens）；T07 长桶（128/256/512/768/1280/winp/winl 等）不在本工单内，长输入按现有 400 诊断处理；未提前实现 T07/T15–T18b。

## HTTP 契约与就绪状态（真实服务）

| 检查 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- |
| 加载期 GET /health | 503 `{"status":"loading"}` | 503 `{"status":"loading"}`（cold 1909 次 / warm 63 次采样） | PASS |
| 加载期 POST /v1/embeddings | 503 model is loading | 503 `{"error":"model is loading"}` | PASS |
| 就绪 GET /health | 200 `{"status":"ok"}` | 200 `{"status":"ok"}` | PASS |
| GET /props | id=embeddinggemma-2, function=embed_64, bucket_tokens=64, output_dimensions=768, mrl_dimensions=[128,256,512,768], normalization=l2, profile=fp16, compute_units=cpuAndNeuralEngine | 全部一致；另含 weight_source_sha256（64 hex）与 weight_source_files（5 个生成产物哈希） | PASS |
| GET /v1/models | object=list, data[0]=同一能力文档 | 一致 | PASS |
| POST /v1/embeddings 原生/MRL | 200，usage.prompt_tokens/total_tokens 与 tokenizer 实际 token 数一致，model 回显 | 9 原生 + 36 MRL 全部 200；token 计数逐 case 精确一致 | PASS |
- `/props` 完整响应副本见 `t14-gemma-raw-convert.json` 的 `cold_props`，`/v1/models` 见 `cold_models`。

## 拒绝诊断（真实 CLI；缺/坏 safetensors、架构不符、FP16 溢出/非有限）

| 场景 | 实际诊断（摘要） | 退出码 / HTTP | 结果 |
| --- | --- | --- | --- |
| 缺 `model.safetensors` | `EmbeddingGemma 2 safetensors source is missing 'model.safetensors'` | exit 1（启动前校验） | PASS |
| 缺 `tokenizer.json` | `... is missing 'tokenizer.json'` | exit 1 | PASS |
| 坏 safetensors 头 | `model.safetensors: ... weights file is truncated: ...` | exit 1 | PASS |
| 架构不符（`num_hidden_layers=12`） | `unsupported EmbeddingGemma 2 architecture: num_hidden_layers=12 (expected 24)` | exit 1 | PASS |
| 非法 `model_type=other_model` | `unsupported architecture: config.model_type='other_model' (expected 'embedding_gemma2')` | exit 1 | PASS |
| BF16 源值 FP16 上溢（派生副本：`language_model.layers.0.input_layernorm.weight` 首元素改写为 BF16 0x4788=69632） | `tensor 'language_model.layers.0.input_layernorm.weight' failed FP16 conversion: 1 value(s) overflow FP16 (max finite 65504) (max finite magnitude 69632)`，缓存 entry 不发布 | exit 1 | PASS |
| BF16 源 NaN（派生副本 BF16 0x7fc0） | `tensor 'language_model.layers.0.input_layernorm.weight' failed FP16 conversion: 1 non-finite value(s) (max finite magnitude 52.75)` | exit 1 | PASS |

- 拒绝日志：`t14-gemma-raw-convert.reject-overflow.log`、`t14-gemma-raw-convert.reject-nonfinite.log`；缺/坏/架构不符详细日志断言在 `t14-gemma-raw-convert.blackbox-tests.txt`。派生检查点仅放在 `/Volumes/外挂/cache/t14-evidence-overflow-model-*`，官方源目录未改动，派生数据未进入仓库或交付。
- 溢出/F16 统计会累计 `overflow_count`、`nonfinite_count`、`max_abs` 与 `first_problem_tensor`；任一非零即拒绝发布缓存并给出张量名诊断，不会静默写 inf/NaN 权重。

## 自动化测试与证据文件清单

| 验证命令（workdir 为本 worktree） | 退出码 | 结果摘要 | 证据 |
| --- | ---: | --- | --- |
| `./build/gemma_converter_tests` | 0 | 41 checks, 0 failures（FP32/BF16 RNE、溢出/NaN/缺张量/错 dtype/错 shape 拒绝、原始目录检测、源指纹、manifest generated_files 清单、生成资产篡改使缓存 entry 失效） | `t14-gemma-raw-convert.unit-tests.txt` |
| `GHOSTANE_GEMMA_SAFETENSORS_DIR=<raw> ./build/gemma_safetensors_blackbox_tests ./build/ghost-ane-embed <raw> tools/gemma_embedding_reference/references/google-embeddinggemma-2` | 0 | 65 checks, 0 failures（真实服务冷/热、HTTP、9 原生 + 36 MRL、拒绝、源只读、ANE plan） | `t14-gemma-raw-convert.blackbox-tests.txt` |
| `ctest --test-dir build -R '^(gemma_converter|gemma_cache|gemma_tokenizer_json|embedding_http|model_metadata|wemm_unit)$'` | 0 | 6/6 passed | `t14-gemma-raw-convert.ctest-quick.txt` |
| `ctest --test-dir build -R '^(gemma_safetensors_blackbox|gemma_cache_blackbox|embedding_blackbox)$'`（主机重启前运行） | 见备注 | 已通过 `embedding_blackbox`（88.57 s）与 `gemma_safetensors_blackbox`（72.99 s）；随后主机服务重启中断，未产出整批最终退出码 | `t14-gemma-raw-convert.ctest.txt` |
| `ctest --test-dir build -R '^gemma_cache_blackbox$' --output-on-failure`（中断后续跑） | 0 | `gemma_cache_blackbox` Passed 425.67 s，1/1 passed，`CTEST_EXIT:0`（既有兼容包模式 T03/T06/T13a 缓存与恢复回归） | `t14-gemma-raw-convert.gemma-cache-blackbox.txt` |

其他证据文件：`t14-gemma-raw-convert.json`（完整结构化结果，含逐向量行）、`*.cold.log`、`*.warm.log`、`*.manifest.json`、`*.conversion-report.json`、`*.ane-ioreg-during.txt`、`*.ane-ioreg-H11ANEIn.txt`、`*.otool-L.txt`、`*.source-sha256-{before,after}.txt`、`*.source-stat-{before,after}.txt`、`*.reject-{overflow,nonfinite}.log`。

## 范围与未决说明

- 仅新增 Gemma 原始 safetensors → Core ML embed_64 转换链路；未实现 T07 长桶、T15–T18b GGUF/MLX 导入、动态 MoE、生成、MM 图像/音频或宿主集成。
- 现有兼容包模式（junmo 包）继续走 T13a 原路径；原始目录模式复用同一缓存根优先级、manifest 校验与编译缓存机制，新增 `generated_files` 仅对原始模式填充。
- 单进程仍只服务一个模型；原始模式实际只支持经校验的 EmbeddingGemma 2 BF16/F32 safetensors 架构，其他架构/张量布局按上述诊断拒绝。
- 冷启动绝对值随共享主机 Core ML/ANE 编译加载争用而波动（47.1 s–105.5 s）；转换与编译分项计时、热缓存命中（约 3.4–3.7 s，转换/编译调用为 0）以及运行期 ANE 使用均由日志与 IOKit 记录佐证，不做无依据的加速比宣称。