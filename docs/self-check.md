# 离线自检命令语义（T12 / T20 共用）

`ghost-ane-embed --self-check` 对已有只读模型目录执行独立黄金向量校验，报告结果后退出，不监听任何端口，不冒充正式服务。T20 由本入口接入 WeMM-Embedding-Omni-0.9B 的 CPU FP32 参考路径；T12 在同一入口接入 EmbeddingGemma 2 Core ML（`embed_64`，`cpuAndNeuralEngine`）离线自检，并复用同一组参数、退出码和报告字段。

入口按只读模型目录自动分流：含 `EmbeddingGemma2Text.mlpackage`（或 EmbeddingGemma 2 safetensors 源）的目录走 Gemma Core ML 路径；WeMM 的 `config.json` + `model.safetensors` 目录继续走 WeMM CPU 参考路径。`--ane-segment` 与 `--chunk-size` 仅属于 WeMM；对 Gemma 目录使用会以退出码 2 明确拒绝。

## 命令

```bash
ghost-ane-embed -m <model-dir> --self-check \
  [--reference-dir <golden-dir>] [--self-check-output <report.json>]
# Gemma Core ML 自检可另指定编译缓存根（优先级 --cache-dir > env > 默认用户缓存）
ghost-ane-embed -m <gemma-coreml-dir> --self-check --cache-dir <cache-dir> \
  [--reference-dir <golden-dir>] [--self-check-output <report.json>]
```

- `-m`, `--model <dir>`：只读模型源目录；`--self-check` 时必需。
- `--self-check`：运行黄金向量自检并退出；不启动 HTTP 服务、不绑定端口。
- `--reference-dir <dir>`：黄金参考目录；省略时在当前目录及可执行文件所在目录的祖先中查找 `tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B`（WeMM）或 `tools/gemma_embedding_reference/references/google-embeddinggemma-2`（Gemma）。显式指定 Gemma 参考目录时也接受其上一级（自动进入 `google-embeddinggemma-2/`）。
- `--cache-dir <dir>`：Gemma Core ML 自检的可选编译缓存根，与正式服务共用 `CoreMlCache` 解析与内容寻址条目；默认沿用 `GHOST_ANE_EMBED_CACHE_DIR` / `$HOME/Library/Caches/GhostAneEmbed` 优先级。WeMM CPU `--self-check` 与 `--chunk-state-check` 不使用编译缓存，传入时以退出码 2 拒绝。
- `--self-check-output <path>`：把机器可读 JSON 报告写入文件，同时向 stdout 打印逐项摘要；省略时 JSON 报告直接输出到 stdout，摘要输出到 stderr。
- `--help` 列出实际支持的参数；不支持的选项仍按原有 CLI 语义报错。

## 退出码

| 退出码 | 含义 |
| --- | --- |
| 0 | 黄金向量校验全部通过（仅代表参考路径校验通过，不代表正式 ANE 加速成功） |
| 1 | 校验失败：余弦/范数/有限值/分词/分层参考不匹配，报告列出模型、桶、档位和偏差 |
| 2 | 用法错误、缺少 `-m`、模型/权重/参考目录缺失或配置/参考格式错误 |

## 报告字段

JSON 报告包含：

- `results: [{case, dimension, embedding}]`：可直接作为 `wemm_reference compare --profile fp32 --candidate <report.json>` 的候选文件。
- `device: "cpu"`、`profile: "cpu-fp32-reference"`、`ane_used: false`、`formal_ane_success: false`、`reference_only: true`：纯 CPU 参考路径不等于正式 ANE 加速结果。
- `model`：模型 id、revision、源目录、架构、源/计算 dtype、逐文件 SHA-256 及字节数。
- `reference`：参考目录、manifest SHA-256、模型 id/revision 与 profile。
- `execution`：实际执行分布（线性投影 CPU FP32 sgemm、GDN FP32 递推、全注意力 CPU FP32、CPU bf16_prefix 池化、原生 BPE 分词；ANE/GPU 层数为 0）。
- `checks` / `failures`：每项包含 `model`、`case`、`bucket`、`profile`、`passed`、`deviation`（`cosine_gap`、`max_abs_diff`、`norm_abs_error` 或 `reason`）。失败项同样进入 `failures` 并写入摘要的 `FAIL model=... case=... bucket=... profile=...` 行。
- `cases` / `summary` / `timings_ms` / `thresholds`：逐样例词元、24 层分层余弦与偏差、MRL 桶指标与耗时。

## 口径

- CPU FP32 对官方 PyTorch 的余弦门限为 `0.9999`（`thresholds.cosine_min`）；词元化需精确一致；末位有效 token 必须是 `<embedding>`（248077）。
- `bf16_prefix` 池化：先按 `embedding_dimension` 截断并转 bfloat16，再切到 MRL 维度 `[:dimension]`，在 bfloat16 精度下做 L2 归一化后转 float32；L2 范数容差 `0.005`。
- 自检逻辑（校验、报告、失败归因）与 WeMM 的 CPU 参考实现分离；T12 可复用同一自检入口与报告结构，把 Gemma 的黄金向量与档位证据接入同一套退出码语义。

## T12 EmbeddingGemma 2 Core ML 离线自检（`--self-check`）

对已有只读 EmbeddingGemma 2 Core ML 包目录（`EmbeddingGemma2Text.mlpackage` + `embeddings.bf16` + `tokenizer.json`）执行独立黄金向量校验后退出：通过正式服务同一个 `GemmaEmbeddingEngine::load` 加载 fp16 ML Program，以 `MLComputeUnitsCPUAndNeuralEngine` 调用 `embed_64`（64-token 桶），不监听端口、不启动 HTTP 服务、不修改只读模型源。离线自检以 `--ane-quant original` 的默认路径运行（`requested_quant=original`、实际 `profile=fp16`），不引入额外量化。

```bash
ghost-ane-embed -m <gemma-coreml-dir> --self-check \
  --reference-dir tools/gemma_embedding_reference/references/google-embeddinggemma-2 \
  --cache-dir <compiled-cache-root> \
  --self-check-output <report.json>
# exit 0 = 全部通过；1 = 数值/词元/参考校验失败；2 = 用法/缺输入/参考或模型加载错误
```

- **模型路径与执行**：实际执行分布为 Core ML fp16 ML Program `embed_64`（64-token 桶）在 `cpuAndNeuralEngine` 计算单元上运行；宿主侧做原生 BPE 分词、外部 BF16 嵌入表查表、`embed_64` 输出提取以及官方 MRL 规则（截取前 d 维后 FP64 L2 归一化）。Core ML compute plan 记录 `function=embed_64 ops=7551; neural_engine ops=4321 weight=1.000000; unassigned ops=3230 weight=0.000000`（以实际模型报告为准）。
- **档位与设备字段**：`device=coreml-cpuAndNeuralEngine`、`profile=fp16`、`requested_quant=original`、`effective_profile=fp16`、`source_dtype=fp16-mlprogram+bf16-embedding-table`、`weight_conversion=source-fp16-passthrough-no-requantization`。仅当计算单元包含 NeuralEngine 且 compute plan 的 `neural_engine ops > 0` 时报告 `ane_used=true`；`formal_ane_success=false`、`reference_only=false`、`offline_self_check=true`、`execution.runtime_ane_trace_collected=false`。离线自检不采集外部 IOKit 硬件跟踪，因此不宣称正式服务就绪或运行期 ANE 占用；也不把纯 CPU 参考自检冒充 ANE 结果（WeMM CPU 路径保持 `device=cpu`、`profile=cpu-fp32-reference`、`ane_used=false`、`reference_only=true`）。
- **黄金参考**：默认参考目录 `tools/gemma_embedding_reference/references/google-embeddinggemma-2/`，要求四个文件齐备：`manifest.json`、`cases.json`（官方 PyTorch FP32 对 BF16 checkpoint 的 9 条 raw 文本原生 768 维向量与官方 token ids）、`mrl_manifest.json`、`mrl_cases.json`（128/256/512/768 维 MRL 官方向量）。模型 id 必须是 `google/embeddinggemma-2`；参考 MRL 维度集合必须与引擎声明的 `mrl_dimensions` 一致。缺失/格式错误/模型不匹配以退出码 2 报告。
- **检查项（9 cases × 11 checks = 99）**：
  - `embed_64/tokenization/input_ids`：原生 Gemma 分词逐 id 与官方 `token_ids` 精确一致。
  - `embed_64/raw/finite_unit_norm`：`embed_64` 原始输出 768 维、全部有限、L2 范数 `|v|=1 ± 0.005`。
  - `embed_64/mrl/{128,256,512,768}/finite_unit_norm`：按官方 MRL 规则重新归一化后的 d 维向量、全部有限、`|L2-1| ≤ 1e-5`。
  - `embed_64/mrl/{128,256,512,768}/cosine_vs_official`：对官方 MRL 参考的余弦 ≥ 0.999。
  - `embed_64/native/cosine_vs_official`：对 `cases.json` 原生 768 维官方参考的余弦 ≥ 0.999。
- **报告**：`mode=self-check`、`status=passed|failed`、`device/profile/requested_quant/effective_profile/source_dtype/ane_used/formal_ane_success/reference_only/offline_self_check/scope_note`、`model`（官方 id/revision、引擎模型名、只读源目录、权重量化与计算档位、tokenizer 规模、5 个只读源文件 SHA-256 与字节数、`source_fingerprint_sha256`）、`reference`（目录与四个黄金文件 SHA-256、模型 id/revision、官方 profile/precision）、`execution`（backend=coreml、函数与桶、MRL 维度、compute plan 数值、`runtime_ane_trace_collected=false`）、`cache`（根与来源、cache key、manifest 路径、decision/action/reason、compile/conversion 调用数、validate/compile/load/total ms）、`thresholds`、`cases`（逐样例输入文本、实际/预期 token ids、token 桶 `embed_64`、raw L2 范数、逐维 vectors 摘要）、`checks`、`failures`、`results: [{case, dimension, embedding}]`、`summary`、`timings_ms`。每项 check 均含 `model/case/bucket/profile/kind/expected/actual/finite/size_match/threshold/deviation/passed`；失败摘要行格式为 `FAIL model=... case=... bucket=... profile=... cosine_gap=... max_abs_diff=... norm_abs_error=... reason="..."`；非有限值以 JSON `null` 表示实际指标并在 deviation 写明非有限原因。
- **缓存**：`--cache-dir` 可指定编译缓存根，优先级与正式服务一致：`--cache-dir` > `GHOST_ANE_EMBED_CACHE_DIR` > `$HOME/Library/Caches/GhostAneEmbed`。热缓存命中时 `cache.decision=hit`、`action=load`、`compile_calls=0`；只读模型源与黄金参考目录在前后保持不变。

## T22 WeMM 首个 ANE 计算段（`--self-check --ane-segment`）

在原有 `--self-check` 上显式增加 `--ane-segment`；不带该参数时保持 T20 纯 CPU 语义、报告字段和退出码不变。

```bash
ghost-ane-embed -m <model-dir> --self-check --ane-segment \
  [--reference-dir <golden-dir>] [--self-check-output <report.json>]
```

执行内容（离线单层段自检，不监听端口，不冒充正式服务）：

- 从只读 WeMM 0.9B safetensors 读取第 0 层（`linear_attention` / GDN）权重；使用 T20 完整 CPU FP32 前向的真实
  第 0 层输入与 `recurrence/layer_00.mixer` 作为 CPU 参考，并核对 T19 官方 PyTorch 参考检查点。
- `in_proj_qkv`（1024→6144）与 `out_proj`（2048→1024）在私有 `AppleNeuralEngine.framework` 上执行：
  Objective-C++ 动态 `dlopen(RTLD_NOW|RTLD_LOCAL)`，运行时解析并校验 `_ANEClient` / `_ANEInMemoryModelDescriptor` /
  `_ANEInMemoryModel` / `_ANERequest` / `_ANEIOSurfaceObject` 的类与 selector，MIL 1×1 conv + FP16 权重 /
  计算 / IOSurface FP32 通道优先 I/O（空间维按 16 对齐填充）。权重由源 BF16 解宽到 FP32 后按 FP16 档位打包。
- 中间 `in_proj_z`/`in_proj_b`/`in_proj_a` 与 causal conv1d、SiLU、GDN FP32 状态递推、gated RMSNorm、输出门控
  直接复用 T20 的 `wemm_gdn` / `wemm_tensor` 实现（CPU FP32，状态不落到 ANE）。
- 逐样例检查投影与段输出：有限值、尺寸、L2 范数一致性和 cosine ≥ 0.999（FP16 相对 CPU FP32 与官方参考）；
  报告记录 `mode=ane-segment-self-check`、`device=ane+cpu`、`profile=wemm-ane-fp16-segment-l0-gdn`、
  `ane_used=true`、`formal_ane_success=false`、模型/参考哈希、实际设备信息（ANE 核数/架构）、逐 kernel 编译/加载/
  `eval_min/median/p95/max` 计时，以及逐样例 `results[].values` 原始段输出（可独立与官方 NPZ 复算余弦）。
- 私有接口不可用时按阶段明确诊断并非零退出：`stage=dlopen`、`resolve_classes`、`resolve_selectors`、`connection`、
  `compile`、`load`、`io_surface`、`evaluate` 等；stderr 同时注明只影响离线 ANE 段自检，Core ML 与 T01/T02/T20
  路径不受影响。未链接 `AppleNeuralEngine`；Gemma Core ML 服务、`--help`、`--self-check`（T20）不加载该框架
  （T23 的 WeMM 正式文本服务会按需动态加载同一私有后端执行 24 层主干）。
- 诊断/负例测试可用环境变量 `GHOSTANE_ANE_LIBRARY_PATH` 覆盖动态加载路径（默认系统私有框架路径）；
  真实设备侧硬件计数由独立工具 `tools/ane_trace/ane_trace` 通过 IOReport 在外部采集，不依赖引擎自报。
- 退出码沿用：0 = 段自检全部通过（仅离线单层段，不代表正式全模型服务）；1 = 参考篡改/数值校验失败；
  2 = 用法/缺输入/私有后端不可用或加载失败。T22 只覆盖官方短文本黄金样例的第 0 层 mixer 段，
  长序列/MRL 桶和正式服务加速不在本模式内宣称。
