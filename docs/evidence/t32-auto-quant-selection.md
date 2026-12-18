# T32 自动档位选择证据（--ane-quant auto）

工单：Ghost233/GhostAneEmbed#44（关联 Home Repo 总 issue #13，用户故事 14、20）。

- 分支 / 基准 HEAD：`issue/44-t32-auto-quant-selection` / `33abb8e750de7f7b18e0a98a181f35072756ae001d01327a0ac4ecc3baa046a8`
- 机器 / 系统：arm64 Apple M5 Pro / macOS 27.2.1 (26B131)，Darwin 27.2.0 arm64
- 引擎二进制：`build/ghost-ane-embed` sha256 `9d8e1a1f42acb246206161ca3a3c76963b2a4771846e35b7cafa11e97359bd69`（运行时零 Python 依赖；采集期间外部脚本仅用于读 JSON 汇总）
- 只读模型：Gemma `/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane`；WeMM 真实多档留 T53d。预热 Core ML 缓存克隆自 `/Volumes/外挂/cache/ghostane-wave5-main-cache` 到 `/tmp/ghostane-t32-cache`。
- 测试 HOME/TMP：`HOME=CFFIXED_USER_HOME=/tmp/ghostane-t32-home`、`TMPDIR=/tmp/ghostane-t32-tmp`；子进程均按精确 `$PID` 回收。
- 结论：显式 `--ane-quant auto` 的纯单元、相关回归、CTest 子集与真实 EmbeddingGemma 2 Core ML 进程黑盒全部通过；不宣称低精度真实后端多档（归 T53c/T53d）。

## 语义与选择规则

- `requested_quant="auto"` 是显式自动请求；`effective_profile`/`profile` 是实际执行档位。当前构建已实现的实际档位集合：Gemma `fp16`；WeMM `ane-fp16+cpu-fp32`。
- 记录格式 `GhostAneEmbed|quant-selection-records-v1`，每条记录含 `backend`、`model`、64-hex `input_version`、可选来源 `requested_quant`、唯一候选身份 `effective_profile`、`device`、`accuracy`（`min_cosine`/`reference`/`finite`/`l2_normalized`/`per_bucket_dimension_checked`）与 `performance`（`p50_latency_ms`/`throughput_vectors_per_second`）。Gemma 的 `input_version` 是只读源指纹 `source.sha256`（本次 `010b870911c64c0debc1e7532e181ce1755956923cd531707ebe49f8ca94a8ec`，由无记录 auto 的 `/props.quant_selection.input_version` 公开）；WeMM 为 `/props.weight_source_sha256`。
- 先按 backend+model+input_version 过滤，再按实际 `effective_profile` 分组；`original` 与 `fp16` 同指实际 `fp16` 时只算一个候选。组内任一记录精度/门限/性能不通过即剔除整个档位；重复记录性能取保守最差（p50 最大、吞吐最小），请求名仅保留为来源。
- 精度门槛：FP16/高精度源对官方 PyTorch ≥ 0.999（或对同源 CPU FP32 反量化 ≥ 0.995）；W8A16/W8A8 对官方 ≥ 0.995；W4A16 对同源 CPU FP32 反量化 ≥ 0.995；并要求 finite、L2 归一化、逐桶逐维检查为 true。当前未实现档位以 `profile-not-implemented` 排除。合格且已实现候选按最高实测吞吐选取，平局取较低 p50，再平局按 `effective_profile` 字典序。
- 无 records 源/空记录/无匹配/全部不合格/合格但未实现时回落保真路径（`original` 的实际档位），仍以 `requested_quant=auto` 报告，原因分别为 `no-records-source`、`no-records`、`no-matching-records`、`no-qualified-profiles`、`no-implemented-profiles`。
- 显式 `original`/`fp16` 始终优先并忽略 records；未知 `--ane-quant` 值退出码 2，`w8a16`/`w8a8`/`w4a16` 仍保留未实现退出码 1；已提供 records 文件缺失/畸形/缺字段在监听前退出码 1。

## 可重放记录 fixture（合成回放输入，不冒充新的硬件性能测量）

文件位于 `docs/evidence/t32-records/`，均以 `GhostAneEmbed|quant-selection-records-v1` 保存，可直接传给 `--ane-quant auto --ane-quant-records <path>`。

| fixture | 记录覆盖 | 预期 | 实际（纯单测 / 真实服务） |
| --- | --- | --- | --- |
| `zero-qualified-accuracy-fail.json` | fp16 0.998 <0.999；w8a8 0.9949 <0.995 | 剔除两项，回落保真 `no-qualified-profiles` | 单测 `fallback-original/no-qualified-profiles`，rejected fp16/w8a8 均 `accuracy-below-threshold`；真实服务同（日志 `t32-gemma-auto_accuracy_fail.log`） |
| `zero-qualified-unimplemented.json` | w8a16 0.999、1ms、900 vectors/s，但当前构建未实现 | 当前构建回落 `no-implemented-profiles`；若构建实现 w8a16 则选中 | 单测当前实现集合仅 fp16：`fallback-original/no-implemented-profiles`，`rejected=w8a16:profile-not-implemented`；同一文件在 `implemented={fp16,w8a16}` 下 `selected w8a16`；真实服务同 |
| `zero-unrelated-backend-version.json` | 一条 WeMM 后端记录 + 一条其他 input_version 的 Gemma 记录 | 跨后端/输入版本不借用 → `no-matching-records` | 单测与真实服务均 `fallback-original/no-matching-records`，total=2 matching=0 unique=0 rejected=[] |
| `one-qualified-selected-duplicate.json` | original 与 fp16 两条记录都指向实际 fp16（p50 4.1/4.2ms、吞吐 240.1/230） | 归并为一个实际候选；选 fp16；保守 p50=4.2ms、吞吐=230 vectors/s；request_names=[fp16,original] | 单测与真实服务均 `selected/fastest-qualified-profile/selected_profile=fp16`，unique_profiles=1 matching=2 qualified=1 record_count=2，无反例 |
| `multiple-qualified-mixed-accuracy.json` | fp16(0.9999,240.1)；w8a16(0.996,320)；w8a8(0.9949,410，精度失败)；w4a16(同源反量化 0.9955,540) | 全实现时剔除 w8a8，合格三者按吞吐选 w4a16；当前仅 fp16 实现时选中 fp16，w8a16/w4a16 未实现排除、w8a8 精度剔除 | 单测全实现：`selected w4a16`，qualified 顺序 [w4a16,w8a16,fp16]，rejected w8a8；当前实现：`selected fp16`，qualified=[fp16]，rejected=[w8a16:profile-not-implemented,w8a8:accuracy-below-threshold,w4a16:profile-not-implemented]；真实服务后者一致（`t32-gemma-auto_multiple_mixed_accuracy.log`） |
| `precision-gates-fail.json` | w8a16 finite=false/l2_normalized=false；fp16 p50=0/吞吐=0 | 分别以精度门失败/无效性能剔除，回落保真 | 单测 `fallback-original/no-qualified-profiles`，w8a16 `accuracy-gates-failed` 列 finite,l2_normalized，fp16 `invalid-performance` |

## 纯单元与相关回归

命令（均退出码 0）：

```bash
HOME=/tmp/ghostane-t32-home CFFIXED_USER_HOME=/tmp/ghostane-t32-home TMPDIR=/tmp/ghostane-t32-tmp ./build/ane_quant_auto_tests
HOME=/tmp/ghostane-t32-home CFFIXED_USER_HOME=/tmp/ghostane-t32-home TMPDIR=/tmp/ghostane-t32-tmp ./build/ane_quant_tests
```

| 测试 | checks | failures | 退出码 | 覆盖 |
| --- | ---: | ---: | ---: | --- |
| `ane_quant_auto_tests` | 104 | 0 | 0 | 记录解析/错误拒绝、零个候选回落、一个/多个合格排序、精度门槛与失败剔除、实际档位去重与保守性能、显式优先、CLI、选择日志、`/props`/`/v1/models`/`/v1/embeddings` 报告、签名与 Core ML 缓存隔离、记录文件回放 |
| `ane_quant_tests`（T28 更新 auto 新契约） | 100 | 0 | 0 | 模式解析 original/fp16/auto、reserved w8a16/w8a8/w4a16 退出码 1、unknown 退出码 2、help、原 original/fp16 隔离 |
| `model_metadata_tests` | 147 | 0 | 0 | 既有元数据/签名回归 |
| `embedding_http_tests` | 268 | 0 | 0 | 既有嵌入 HTTP 解析/响应回归 |
| `cli_long_text_tests` | 43 | 0 | 0 | 既有 CLI 回归 |
| `pooling_tests` | 97 | 0 | 0 | 既有 pooling 回归 |
| `selfcheck_cli_tests` | 28 | 0 | 0 | 既有离线自检 CLI 回归 |
| `metrics_tests` | 136 | 0 | 0 | 既有指标单测回归 |
| `instance_alias_tests` | 57 | 0 | 0 | 既有别名/签名回归 |

原始输出见 [t32-auto-quant-selection.unit-tests.txt](t32-auto-quant-selection.unit-tests.txt)；`--help` 原文见 [t32-auto-quant-selection.help.txt](t32-auto-quant-selection.help.txt)。

## CTest 子集

```bash
cmake -S . -B build -DGHOSTANE_T32_TEST_CACHE_DIR=/tmp/ghostane-t32-cache
HOME=/tmp/ghostane-t32-home CFFIXED_USER_HOME=/tmp/ghostane-t32-home TMPDIR=/tmp/ghostane-t32-tmp \
  ctest --test-dir build -R '^(ane_quant_auto|ane_quant|model_metadata|embedding_http|cli_long_text|pooling|selfcheck_cli|metrics|instance_alias|ane_quant_auto_blackbox)$' --output-on-failure
```

实际：10/10 Passed，`CTEST_EXIT=0`，总耗时 120.63 s（其中 `ane_quant_auto_blackbox` 120.58 s，其余 9 项均 ≤0.01 s）。完整输出 [t32-auto-quant-selection.ctest.txt](t32-auto-quant-selection.ctest.txt)。

## 真实进程黑盒（EmbeddingGemma 2 Core ML，热缓存克隆）

命令：

```bash
rm -rf /tmp/ghostane-t32-cache && cp -R /Volumes/外挂/cache/ghostane-wave5-main-cache /tmp/ghostane-t32-cache
HOME=/tmp/ghostane-t32-home CFFIXED_USER_HOME=/tmp/ghostane-t32-home TMPDIR=/tmp/ghostane-t32-tmp \
  ./build/ane_quant_auto_blackbox_tests "$PWD/build/ghost-ane-embed" \
  /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane \
  "$PWD/tools/gemma_embedding_reference/references/google-embeddinggemma-2" /tmp/ghostane-t32-cache
```

实际：114 checks / 0 failures，退出码 0，完整原始输出 [t32-auto-quant-selection.blackbox-tests.txt](t32-auto-quant-selection.blackbox-tests.txt)。

| 场景（真实 CLI 参数） | 预期 | 实际 |
| --- | --- | --- |
| 默认省略 `--ane-quant` | requested_quant=original、实际 fp16；默认 v1 签名无 requested_quant 后缀；官方向量 ≥0.999；热缓存命中 | 就绪 43677.5 ms（共享主机负载下），cache decision=hit key `e6bd1a8d...` compile_calls=0；9 条官方向量有限、768 维、L2 误差 ≤1e-8、最小余弦 0.999984094；签名 `0eef29ab...`；无 `quant_selection` |
| `--ane-quant original --ane-quant-records one-qualified-selected-duplicate.json` | 显式原始优先，忽略 records；同 original 缓存与签名 | requested_quant=original；无 quant_selection；同 key hit/load/compile_calls=0；各维签名与默认 original 一致；向量与默认 original 最大差 0 |
| `--ane-quant auto`（无 records 文件） | 回落原保真 `fallback-original/no-records-source`；requested_quant=auto、effective_profile=fp16；auto 独立缓存与签名；向量同默认 original | `/props`、`/v1/models`、`/v1/embeddings` 均 requested_quant=auto、effective_profile/profile=fp16 且带 quant_selection：decision=fallback-original、reason=no-records-source、selected_profile=null、records_source=null、input_version=`010b8709...`、records_total=0；启动日志同样命名回落；首次 auto 新键 `b776694d...` miss compile_calls=1（克隆缓存当时只有 original/vision 条目），manifest config.requested_quant=auto、profile=fp16、source.sha256==input_version；auto 签名 `9f381d53...` 与 original 不同且 4 个维度全不同；9 条官方向量最小余弦 0.999984094、与默认 original 最大差 0 |
| `--ane-quant auto --ane-quant-records zero-qualified-accuracy-fail.json` | 剔除精度失败，回落 original 保真，报告无合格 | `fallback-original/no-qualified-profiles`；records_total=2 matching=2 unique=2 qualified=0 rejected=[fp16:accuracy-below-threshold, w8a8:accuracy-below-threshold]；auto 缓存 `b776...` hit/load/compile_calls=0；向量与默认 original 最大差 0 |
| `--ane-quant auto --ane-quant-records zero-qualified-unimplemented.json` | 合格但低精度档位未接入，稳定回落保真 | `fallback-original/no-implemented-profiles`；matching=1 unique=1 qualified=0 rejected=[w8a16:profile-not-implemented]；auto 缓存 hit；向量同默认 original |
| `--ane-quant auto --ane-quant-records zero-unrelated-backend-version.json` | 不借用另一后端或另一输入版本记录 | `fallback-original/no-matching-records`；records_total=2 matching=0 unique=0 qualified=0 rejected=[]；auto 缓存 hit；向量同默认 original |
| `--ane-quant auto --ane-quant-records one-qualified-selected-duplicate.json` | original/fp16 同实际档位只算一个候选，选中 fp16 | `selected/fastest-qualified-profile/selected_profile=fp16`；records_total=2 matching=2 unique_profiles=1 qualified_candidates=[fp16{p50=4.2ms, throughput=230 vectors/s, record_count=2, request_names=[fp16,original]}] rejected=[]；auto 缓存 hit/load/compile_calls=0；向量与默认 original 最大差 0，官方向量最小余弦 0.999984094；签名仍为 auto 签名 `9f381d53...` |
| `--ane-quant auto --ane-quant-records multiple-qualified-mixed-accuracy.json` | 剔除精度失败与当前未实现档位，在当前实现候选中选最快 | `selected/fastest-qualified-profile/selected_profile=fp16`；records_total=4 matching=4 unique=4 qualified=[fp16] rejected=[w8a16:profile-not-implemented, w8a8:accuracy-below-threshold, w4a16:profile-not-implemented]；auto 缓存 hit；向量同默认 original |
| malformed/missing records 文件（4 例） | 监听前失败退出码 1 并点名错误 | missing → `cannot read quant records file` exit 1；非法 JSON → `invalid quant records JSON` exit 1；错误 format → `format` exit 1；缺 effective_profile → `effective_profile` exit 1；均无 `listening on` |
| 真实可执行 CLI 拒绝 | 保留/非法值稳定退出码 | `--ane-quant auto2 --version` exit 2；重复 `--ane-quant-records` exit 2；`--ane-quant-records x --self-check -m <model>` exit 2；`--ane-quant w8a8 --version` exit 1 reserved but unsupported |
| 只读源 | 前后文件清单/大小/mtime 不变 | 通过（Gemma 源目录前后快照相等） |

### 缓存键、清单与签名（黑盒观测）

| 模式 | requested_quant | 实际 effective_profile | Core ML cache key | 签名 768d / preimage |
| --- | --- | --- | --- | --- |
| 默认 original | `original` | `fp16` | `e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e` | `0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403`；`GhostAneEmbed|index-signature-v1|model=embeddinggemma-2|dimensions=768|normalization=l2|weight_source_sha256=e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8|profile=fp16|compute_units=cpuAndNeuralEngine` |
| 显式 original（带 records） | `original` | `fp16` | 同 original `e6bd1a8d...`（hit/load/compile_calls=0） | 同 original |
| auto（回落或选中） | `auto` | `fp16` | `b776694da6e865c6a4e043af4b548faac6d1021eabbf177b359584900d6ee0a2`（首次 miss compile_calls=1，其后 hit/load/compile_calls=0） | `9f381d534c2183f90ae50e48efbcd204585731871e1a1b7a60af6b65d6aa4bfa`；等于 original preimage + `|requested_quant=auto`；4 个 MRL 维度签名均与 original 不同 |

自动回落与自动选中实际档位同为 fp16、requested_quant 同为 auto，因此共享同一条 auto 缓存与同一 auto IndexSignature；它们与默认 original、显式 fp16 的缓存键/清单/签名保持隔离。auto selected（`one-qualified-selected-duplicate.json`）的 `p50_latency_ms`/`throughput_vectors_per_second` 是 fixture 中重放值（4.2/230），不是本次运行测得的新硬件性能。

## 真实服务抓取（附加公开入口证据）

以下运行以 `/tmp/ghostane-t32-cache` 热缓存启动真实 `ghost-ane-embed`（每案独立进程、独立端口、按精确 PID 结束），保存 stderr、`/props`、`/v1/models`、`POST /v1/embeddings`（输入 `hello world`）。全部 HTTP 200 且响应字段一致：

| 运行 | 日志 / 响应前缀 | 实际选择摘要 | cache（二次热启动） |
| --- | --- | --- | --- |
| 默认 original | `docs/evidence/t32-gemma-default_original_warm.*` | requested_quant=original，effective_profile=fp16，无 quant_selection | hit `e6bd...` compile_calls=0 |
| auto 无记录 | `docs/evidence/t32-gemma-auto_no_records.*` | fallback-original / no-records-source | hit `b776...` compile_calls=0 |
| auto 双名同实际档位 | `docs/evidence/t32-gemma-auto_selected_duplicate.*` | selected / fastest-qualified-profile / selected_profile=fp16（unique=1，record_count=2，p50=4.2，吞吐=230） | hit `b776...` compile_calls=0 |
| auto 多记录混合精度 | `docs/evidence/t32-gemma-auto_multiple_mixed_accuracy.*` | selected fp16；w8a8 精度剔除；w8a16/w4a16 当前未实现 | hit `b776...` compile_calls=0 |
| auto 精度失败 | `docs/evidence/t32-gemma-auto_accuracy_fail.*` | fallback-original / no-qualified-profiles（rejected fp16/w8a8） | hit `b776...` compile_calls=0 |
| auto 未实现低精度 | `docs/evidence/t32-gemma-auto_unimplemented.*` | fallback-original / no-implemented-profiles（rejected w8a16） | hit `b776...` compile_calls=0 |
| auto 跨后端/版本 | `docs/evidence/t32-gemma-auto_unrelated.*` | fallback-original / no-matching-records | hit `b776...` compile_calls=0 |

每案 `/props`、`/v1/models data[0]`、`/v1/embeddings` 的 `requested_quant`、`effective_profile`、`profile`、`quant_selection` 与 `index_signature` 一致；默认 original 无 `quant_selection`。示例：`t32-gemma-auto_selected_duplicate.props.json` 中 `quant_selection.reason=fastest-qualified-profile`、`unique_profiles=1`、`record_count=2`、`request_names=["fp16","original"]`，`index_signature_preimage` 末尾为 `|profile=fp16|compute_units=cpuAndNeuralEngine|requested_quant=auto`。

## 范围与未决项

- 本单只实现显式 `auto` 的通用记录/选择/回落/报告/隔离规则与真实 Gemma 路径验证；记录 fixture 为合成回放数据，不伪造真实低精度精度/性能。
- 真实后端多档表现按工单验收口径分别由 T53c（Core ML 自动选档联验）与 T53d（私有 ANE 自动选档联验，不借用另一后端性能）补齐；本单已为两者提供共享规则、`--ane-quant-records` 入口、WeMM 后端绑定/输入版本预哈希/缓存键隔离的纯单测，以及 T53c/T53d 可更新 `ane_quant_implemented_profiles` 的扩展点。
- 既有 T28 真实进程黑盒 `ane_quant_blackbox_tests` 已按新 CLI 契约更新并重新编译，但本单未重跑其完整 146-check 冷/热双后端矩阵（T28 单元 `ane_quant_tests` 100 checks 已通过，T32 黑盒已实测默认/explicit original 与 auto 真实 Gemma 路径）；后续全量 CTest 回归由 lead/CI 执行。
- 编译仅通过 worktree 内 `build/`；未执行任何 git add/commit/push 或切分支，主 checkout 与其他 worktree 未写入；临时缓存/家目录位于 `/tmp/ghostane-t32-*`。
