# T12 离线自检证据（Gemma Core ML / ANE 与 WeMM 兼容）

- 工单：GhostAneEmbed #14 [T12] 离线自检（父项 Home Repo #13；用户故事 12、20）
- 分支 / 基准：`issue/14-t12-offline-self-check`，基线 `f7feff947be1b471ac05e8565a5fa070b29881c012a05210cb51f4f015b50adf`（`git rev-parse HEAD`）
- 采集日期：2026-12-19（Asia/Shanghai）
- 主机：Apple M5 Pro（arm64），macOS 27.2.1（build 26B131）
- 原生二进制：`build/ghost-ane-embed` sha256 `5ca79f9643d0891a72d357550b5f6e2215811785545580b07d1e804b3acb103e`；运行时零 Python 依赖（Python 仅用于本证据中外部篡改临时参考副本与读取 JSON；引擎不调用 Python）
- 隔离环境：`HOME=/tmp/ghostane-t12-home`、`CFFIXED_USER_HOME=/tmp/ghostane-t12-home`、`TMPDIR=/tmp/ghostane-t12-tmp`；预热 Core ML 缓存从 `/Volumes/外挂/cache/ghostane-wave5-main-cache/coreml` **克隆**到独立临时根 `/tmp/ghostane-t12-cache`（只读复用，原缓存目录不写）
- 只读模型源：`/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane`（运行前后目录条目/大小/mtime 未变化）
- 只读黄金参考：`tools/gemma_embedding_reference/references/google-embeddinggemma-2/`（运行前后目录条目/大小/mtime 未变化）

## 范围与实际执行链路

`--self-check` 按模型目录分流，统一不监听端口、不启动 HTTP 服务、输出结构化 JSON 报告并以 0/1/2 退出：

- **EmbeddingGemma 2 Core ML/ANE 离线自检（本单新增）**：通过正式服务同一个 `GemmaEmbeddingEngine::load` 加载只读 fp16 ML Program 包，`requested_quant=original`、实际 `profile=fp16`、`compute_units=cpuAndNeuralEngine`，在真实 Core ML 上执行 `embed_64`（64-token 桶）9 条官方 raw 文本；宿主侧执行原生 Gemma BPE 分词、外部 BF16 嵌入表查表、Core ML 输出提取和官方 MRL 规则（取前 d 维后 FP64 L2 归一化）。检查有限值、L2 归一化、分词逐 id 精确一致、原生 768 与 MRL 128/256/512/768 逐桶余弦。
- **不冒充正式服务 / ANE 证据边界**：报告 `mode=self-check`、`device=coreml-cpuAndNeuralEngine`、`profile=fp16`、`requested_quant=original`、`effective_profile=fp16`、`source_dtype=fp16-mlprogram+bf16-embedding-table`、`weight_conversion=source-fp16-passthrough-no-requantization`、`ane_used=true`（仅当计算单元包含 NeuralEngine 且 compute plan 的 `neural_engine ops > 0`）、`formal_ane_success=false`、`reference_only=false`、`offline_self_check=true`、`execution.runtime_ane_trace_collected=false`。离线自检不采集外部 IOKit 硬件跟踪，不宣称正式服务就绪或运行期 ANE 占用；未把纯 CPU 参考自检冒充 ANE 成功。
- **WeMM 兼容**：WeMM `--self-check` 仍走 CPU FP32 参考路径（`device=cpu`、`profile=cpu-fp32-reference`、`ane_used=false`、`formal_ane_success=false`、`reference_only=true`）；`--ane-segment` 仍走 T22 私有 ANE 单层段（`mode=ane-segment-self-check`、`device=ane+cpu`、`profile=wemm-ane-fp16-segment-l0-gdn`、`ane_used=true`、`formal_ane_success=false`）；`--chunk-state-check` 契约不变。对 WeMM CPU 自检与 `--chunk-state-check` 传 `--cache-dir` 仍以退出码 2 拒绝；`--ane-quant`、`--api-key*` 等 serving-only 选项仍被拒绝。
- **CLI 变更**：`--cache-dir` 在 `--self-check` 下放行并接入 `SelfCheckOptions.cache_dir`，供 Gemma Core ML 自检选择编译缓存根（优先级 `--cache-dir` > `GHOST_ANE_EMBED_CACHE_DIR` > `$HOME/Library/Caches/GhostAneEmbed`）；Gemma 目录使用 `--ane-segment` 或 `--chunk-size` 以退出码 2 明确拒绝（WeMM-only）。`--help` 与 `docs/self-check.md` 同步。

## 输入版本、配置、实际档位与设备

- 官方模型：`google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e`；引擎模型名 `embeddinggemma-2`；本地只读 Core ML 包 `WeightSource=coreml-mlpackage`。
- 实际档位：`requested_quant=original`、`profile/effective_profile=fp16`、`source_dtype=fp16-mlprogram+bf16-embedding-table`、`weight_conversion=source-fp16-passthrough-no-requantization`；`compute_units=cpuAndNeuralEngine`；`function=embed_64`；token 桶 `embed_64`（64 tokens）；输出默认 768 维；MRL 桶 `[128,256,512,768]`；归一化 `l2`；声明模态 `[text,image]`，本次自检实际覆盖模态 `self_check_modalities=[text]`（仅文本主干）。
- Core ML compute plan（报告 `execution`）：`function=embed_64 ops=7551; neural_engine ops=4321 weight=1.000000; unassigned ops=3230 weight=0.000000`；`ane_used=true` 由 `compute_units` 含 NeuralEngine 且 `neural_engine ops=4321 > 0` 得出。
- 分词器：`vocab_size=262144`、`merges=514906`、`added_tokens=24`；5 个只读源文件 SHA-256/字节数由报告 `model.files` 记录（下表）；源聚合指纹 `source_fingerprint_sha256=010b870911c64c0debc1e7532e181ce1755956923cd531707ebe49f8ca94a8ec`，权重源聚合 `weight_source_sha256=e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8`。

| 只读模型源文件 | 字节数 | 实际 SHA-256（报告与独立 `shasum` 一致） |
| --- | ---: | --- |
| `EmbeddingGemma2Text.mlpackage/Manifest.json` | 617 | `d1e7de8b974456250e398a86cdb62b9c2bfc6fd41bc63da63c311a3a386d1dc3` |
| `EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel` | 25433206 | `2f6f3333c9c6e6ac6d5fc15c7c8cb0c866c463cf34ad75b1cf0fd44355d6d430` |
| `EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights/weight.bin` | 363060416 | `44cdb8da93ec8c128e4a00972179a9551773a3c14b7db06374fa79deca01583d` |
| `embeddings.bf16` | 268435456 | `56ebbdbfd706c827f3fae1d97aa39135c7ddc0f1e6d9b12f8565f84bbfbda877` |
| `tokenizer.json` | 32170510 | `4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4` |

黄金参考目录 `tools/gemma_embedding_reference/references/google-embeddinggemma-2/`（官方 PyTorch FP32 对 BF16 checkpoint，`profile=official-pytorch-fp32-cpu`；独立外部采集）：

| 黄金文件 | 实际 SHA-256（报告与独立 `shasum` 一致） |
| --- | --- |
| `manifest.json` | `16b6d2fe3c3b5946d91df30e3df1f510c6fd0718fef2757750db20a1248707e4` |
| `cases.json`（9 条原生 768 维 + 官方 token ids） | `90775a092247503c9934110903d00e376bd512ac3347bbe23fcff9443c71a3b1` |
| `mrl_manifest.json` | `0d7f88cf4093a7155555280dea2e267e596158211c17d654c1774427e3d705ff` |
| `mrl_cases.json`（9 × 128/256/512/768 MRL） | `2a40805926f2d40b052bc58cbca00f7eed7ff523295b491046f51c212b36b5a9` |

门限（报告 `thresholds`）：Gemma 为高精度源 FP16，`cosine_min=0.999`（对官方 PyTorch BF16/FP32 参考）；`normalized_l2_norm_atol=1e-5`；`raw_l2_norm_atol=0.005`；分词 token ids 需精确一致；全部值必须有限。

## 正例：真实 Core ML / ANE 路径 + 官方黄金向量

命令与实际退出码：

```bash
HOME=/tmp/ghostane-t12-home CFFIXED_USER_HOME=/tmp/ghostane-t12-home TMPDIR=/tmp/ghostane-t12-tmp \
  ./build/ghost-ane-embed -m /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane \
  --self-check --reference-dir tools/gemma_embedding_reference/references/google-embeddinggemma-2 \
  --cache-dir /tmp/ghostane-t12-cache --self-check-output docs/evidence/t12-gemma-selfcheck.json
# exit 0
```

- 报告：`docs/evidence/t12-gemma-selfcheck.json`（354,658 字节，含 36 条结果向量）；stdout 摘要：`t12-gemma-selfcheck.stdout.txt`；stderr：`t12-gemma-selfcheck.stderr.txt`。
- 结果：`status=passed`、`summary={cases_total:9, cases_passed:9, checks_total:99, checks_passed:99, checks_failed:0, all_passed:true}`；`failures=[]`；99 项 checks 均含 `model=google/embeddinggemma-2`、`case`、`embed_64/...` 桶、`profile=fp16`、`kind`、`expected`、`actual`、`deviation`、`passed=true`；9 条分词逐 id 与官方 `token_ids` 精确一致（末位 1 = `<eos>`，首位 2 = `<bos>`）。
- 缓存：`root=/tmp/ghostane-t12-cache`、`source=cli:--cache-dir`、`key=e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e`、`decision=hit`、`action=load`、`compile_calls=0`、`conversion_calls=0`、`cache_validate_ms=198.278`、`cache_load_ms=2075.691`、`cache_total_ms=7670.092`、`model_load_ms=7671.016`、`total_ms=8097.707`（单次现场记录，含并行回归负载，不作性能结论）。
- 独立复核：测试内从 `results` 重新计算 36 条向量（`cosine_of`/`norm_of`，不调用引擎校验代码），全部余弦 ≥ 0.999、L2 范数误差 ≤ 1e-5；测试同时以 `ghostane::sha256_file` 复核参考与模型文件哈希。

逐项输入 / 预期 / 实际（门限：每维余弦 ≥ 0.999；归一化 L2 误差 ≤ 1e-5；原始输出 L2 误差 ≤ 0.005；token 数预期=实际）：

| case | 输入（raw，截断显示；完整文本见 JSON `cases[].input`） | tokens 预期/实际 | raw L2 范数 | raw L2 误差 | cos 128 | cos 256 | cos 512 | cos 768 | 归一化最大 L2 误差 | 结果 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| text-en-short | `hello world` | 4/4 | 0.999913155 | 8.685e-05 | 0.999997430 | 0.999996614 | 0.999995854 | 0.999995605 | 9.138e-09 | PASS |
| text-en-sentence | `The quick brown fox jumps over the lazy dog.` | 12/12 | 0.999730765 | 2.692e-04 | 0.999989870 | 0.999986831 | 0.999985529 | 0.999984094 | 1.070e-08 | PASS |
| text-zh-basic | `北京今天的天气怎么样？` | 8/8 | 0.999817618 | 1.824e-04 | 0.999998494 | 0.999997813 | 0.999997449 | 0.999997236 | 1.314e-08 | PASS |
| text-code | `def add(a, b):\n    return a + b\n` | 16/16 | 1.000344160 | 3.442e-04 | 0.999995375 | 0.999992927 | 0.999992033 | 0.999991985 | 1.809e-08 | PASS |
| text-multilingual | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 22/22 | 1.000140115 | 1.401e-04 | 0.999995638 | 0.999994510 | 0.999994091 | 0.999993890 | 1.740e-08 | PASS |
| text-raw-literal | `task: search result \| query: What is the capital of France?` | 16/16 | 0.999975922 | 2.408e-05 | 0.999998088 | 0.999997465 | 0.999997158 | 0.999997157 | 8.450e-09 | PASS |
| text-punctuation-whitespace | `  Leading and trailing spaces, commas, semicolons; tabs\tok! `（首尾及 tab 原样） | 18/18 | 0.999617031 | 3.830e-04 | 0.999997180 | 0.999995628 | 0.999994916 | 0.999994433 | 7.319e-09 | PASS |
| text-near-bucket | `A local embedding service should be predictable. ... Reproducible checks make those claims verifiable.` | 53/53 | 0.999905649 | 9.435e-05 | 0.999997355 | 0.999996260 | 0.999995740 | 0.999995499 | 2.019e-08 | PASS |
| text-at-bucket-64 | `EmbeddingGemma 2 maps text into a shared vector space. ... This note adds`（恰好 64 token 桶满） | 64/64 | 0.999658759 | 3.412e-04 | 0.999997231 | 0.999996398 | 0.999995691 | 0.999995401 | 1.072e-08 | PASS |

实测汇总：最小余弦 `0.999984093537`（门限 `0.999`）；归一化后最大 L2 范数误差 `2.01896215e-08`（门限 `1e-5`）；原始输出范数范围 `[0.999617031, 1.000344160]`、最大误差 `3.82968821e-04`（门限 `0.005`）；输出模态仅文本。

stdout-report / 自动发现 / 不监听端口由黑盒测试覆盖：在已绑定 loopback 端口的进程存在时，不传 `--reference-dir`、`--self-check-output`，从仓库根目录运行，退出码 0，stdout 为完整 JSON 报告（`status=passed`、`mode=self-check`、`results=36`、`all_passed=true`），摘要写入 stderr 且不出现 `listening`。

## 负例：故意偏移与非有限黄金结果（退出码 1，报告模型/桶/档位/偏差）

对每个负例复制完整黄金目录到临时目录，只篡改副本的一个 JSON 数值后运行相同真实模型自检（`--cache-dir /tmp/ghostane-t12-cache`、`--self-check-output docs/evidence/t12-gemma-tampered-<name>.json`）；模型源与仓库黄金目录不变。

| 负例 | 输入篡改（预期触发失败） | 实际退出码 | 报告摘要 | 失败项 model / case / bucket / profile | 实际指标与偏差 |
| --- | --- | ---: | --- | --- | --- |
| `native-offset` | 临时 `cases.json` 中 `text-en-short` 的 `embedding[0]` 加 `2.0` | 1 | `status=failed`、98/99 checks、8/9 cases、1 failure | `google/embeddinggemma-2` / `text-en-short` / `embed_64/native/cosine_vs_official` / `fp16` | 实际余弦 `0.426185996271`（< 0.999）；`deviation.cosine_gap=0.573814003729`，`max_abs_diff=1.99986090884`；`finite=true`、`reference_finite=true`、`actual` 为数值 |
| `mrl-offset` | 临时 `mrl_cases.json` 中 `text-code` 的 `mrl_embeddings["512"][0]` 加 `2.0` | 1 | `status=failed`、98/99 checks、8/9 cases、1 failure | `google/embeddinggemma-2` / `text-code` / `embed_64/mrl/512/cosine_vs_official` / `fp16` | 实际余弦 `0.416534449482`（< 0.999）；`deviation.cosine_gap=0.583465550518`，`max_abs_diff=1.99984812737`；`finite=true`、`reference_finite=true`、`actual` 为数值 |
| `nonfinite-reference` | 临时 `cases.json` 中 `text-zh-basic` 的 `embedding[0]` 改为 JSON `1e999`（解析为 `+inf`） | 1 | `status=failed`、98/99 checks、8/9 cases、1 failure | `google/embeddinggemma-2` / `text-zh-basic` / `embed_64/native/cosine_vs_official` / `fp16` | `actual=null`（不输出非法 JSON）；`finite=true`、`reference_finite=false`、`size_match=true`；`deviation.reason="reference contains non-finite values"`，`cosine_gap=null`、`max_abs_diff=null` |

实际 stdout 失败摘要行（完整见对应 `.stdout.txt`）：

```text
native-offset:        FAIL model=google/embeddinggemma-2 case=text-en-short bucket=embed_64/native/cosine_vs_official profile=fp16 cosine_gap=0.573814004 max_abs_diff=1.99986091
mrl-offset:           FAIL model=google/embeddinggemma-2 case=text-code bucket=embed_64/mrl/512/cosine_vs_official profile=fp16 cosine_gap=0.583465551 max_abs_diff=1.99984813
nonfinite-reference:  FAIL model=google/embeddinggemma-2 case=text-zh-basic bucket=embed_64/native/cosine_vs_official profile=fp16 reason="reference contains non-finite values"
```

三份完整负例报告与原始输出：`docs/evidence/t12-gemma-tampered-{native-offset,mrl-offset,nonfinite-reference}.{json,stdout.txt,stderr.txt}`；每份报告保留 `device=coreml-cpuAndNeuralEngine`、`profile=fp16`、`ane_used=true`、`formal_ane_success=false`、`reference_only=false`、`offline_self_check=true`，且 `failures` 恰为 1 项。

## 拒绝行为（退出码 2）与恢复

黑盒测试 `offline_selfcheck_tests` 的 `[cli rejections]` 逐项实际退出码均为 2（无监听、无报告伪造）：

| 输入 | 预期 | 实际 |
| --- | --- | --- |
| `--self-check`（缺 `-m`） | 退出码 2，诊断点名 model | exit 2，stderr 含 `model` |
| `-m /tmp/.../does-not-exist --self-check` | 退出码 2，诊断点名路径 | exit 2，stderr 含 `does-not-exist` |
| Gemma 模型目录 + `--self-check --ane-segment` | 退出码 2，说明 WeMM-only | exit 2，诊断含 `--ane-segment` 与 `WeMM` |
| Gemma 模型目录 + `--self-check --chunk-size 8` | 退出码 2，说明 WeMM-only | exit 2，诊断含 `--chunk-size` 与 `WeMM` |
| Gemma 模型目录 + `--self-check --reference-dir <不存在>` | 退出码 2，诊断点名 reference directory | exit 2，stderr 含 `reference directory` |
| 临时参考副本 `manifest.json` 模型 id 改为 `other/model` | 退出码 2，显式模型不匹配 | exit 2，stderr 含 `belongs to model` |
| 临时参考副本删除 `mrl_manifest.json` | 退出码 2，点名缺失文件 | exit 2，stderr 含 `mrl_manifest.json` |
| `--cache-dir` 缺值（`selfcheck_cli_tests`） | 退出码 2，点名选项 | exit 2，错误含 `--cache-dir` 与 `value` |
| `--ane-quant fp16` 与 `--self-check`（快测与历史回归） | 仍为 serving-only，退出码 2 | exit 2，`only valid in serving mode` |
| `--cache-dir` 与 `--chunk-state-check`（快测） | 仍拒绝，退出码 2 | exit 2，`cache-dir` / `serving mode` |
| `--cache-dir` 与 WeMM CPU `--self-check`（真实 WeMM 模型目录） | 拒绝，退出码 2（WeMM 不读取编译缓存） | exit 2，stderr 明确 `--cache-dir is only supported for the Gemma Core ML self-check; the WeMM CPU reference self-check does not use a compiled cache`（`docs/evidence/t12-wemm-selfcheck-cache-dir-reject.stderr.txt`）；WeMM `wemm_selfcheck_tests` 回归全绿 |

拒绝后无残留状态；同一真实模型正例与负例均在每次独立进程中重新加载并得到上表结果（正例 exit 0、负例 exit 1）。

## 测试与可复现记录

均在隔离环境 `HOME=/tmp/ghostane-t12-home CFFIXED_USER_HOME=/tmp/ghostane-t12-home TMPDIR=/tmp/ghostane-t12-tmp` 下运行：

| 命令 | 实际退出码 | 实际结果 | 原始输出 |
| --- | ---: | --- | --- |
| `./build/selfcheck_cli_tests` | 0 | 28 checks / 0 failures：CLI 接受 `--cache-dir` + `--self-check`、保留 WeMM/chunk-state/`--ane-quant` 拒绝、`--help` 同步 Gemma Core ML/ANE 语义 | `docs/evidence/t12-selfcheck-cli-tests.txt` |
| `./build/offline_selfcheck_tests ./build/ghost-ane-embed <gemma-model-dir> tools/gemma_embedding_reference/references/google-embeddinggemma-2 /tmp/ghostane-t12-cache` | 0 | **733 checks / 0 failures / 0 skipped groups**：帮助、CLI 拒绝 7 项、正例报告 99 checks 与 36 向量独立复核、stdout 自动发现不监听、三类篡改负例各恰 1 failure、模型与参考只读快照不变 | `docs/evidence/t12-offline-selfcheck-tests.txt` |
| `./build/wemm_selfcheck_tests ./build/ghost-ane-embed /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B` | 0 | 304 checks / 0 failures：T20 WeMM CPU FP32 `--self-check` 全契约、黄金/篡改/自动发现/只读快照回归 | `docs/evidence/t12-wemm-selfcheck-regression.txt` |
| `./build/wemm_ane_segment_tests ./build/ghost-ane-embed /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B` | 0 | 229 checks / 0 failures：T22 `--self-check --ane-segment` 正例、负例与 T20 独立路径回归 | `docs/evidence/t12-wemm-ane-segment-regression.txt` |
| `./build/wemm_chunk_state_tests ./build/ghost-ane-embed /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B` | 0 | 272 checks / 0 failures：T20/T21 `--chunk-size` 与 `--chunk-state-check` 回归 | `docs/evidence/t12-wemm-chunk-state-regression.txt` |
| `./build/ane_quant_tests` / `./build/instance_alias_tests` / `./build/metrics_tests` / `./build/http_auth_tests` | 0 / 0 / 0 / 0 | 97 / 57 / 136 / 182 checks，0 failures：serving-only 选项与既有 CLI/鉴权/指标快测未回归 | `docs/evidence/t12-unit-regression-*.txt` |
| `HOME=... TMPDIR=... ctest --test-dir build -R '^(selfcheck_cli|offline_selfcheck)$' --output-on-failure` | 0 | 2/2 tests passed：`selfcheck_cli` 0.01 s、`offline_selfcheck` 43.76 s（真实 Core ML 进程黑盒） | `docs/evidence/t12-offline-selfcheck.ctest.txt` |
| `./build/ghost-ane-embed --help` | 0 | 254 行帮助同步两条自检路径、`--cache-dir` 允许范围与 0/1/2 退出码 | `docs/evidence/t12-offline-selfcheck.help.txt` |

构建与配置（CMake 不含本机默认路径，模型/缓存均经参数注入）：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DGHOSTANE_GEMMA_COREML_DIR=/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane \
  -DWEMM_MODEL_DIR=/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  -DGHOSTANE_OFFLINE_SELFCHECK_TEST_CACHE_DIR=/tmp/ghostane-t12-cache
cmake --build build --target ghost-ane-embed selfcheck_cli_tests offline_selfcheck_tests -j 8
```

## 结论与边界

- 验收满足：正例 99/99 通过（真实 Core ML/ANE + 官方 golden）；故意偏移原生/MRL 参考与非有限参考均以退出码 1 失败，报告逐项给出模型、case、桶、实际档位与偏差；缺输入/配置/格式错误以退出码 2 拒绝。
- 离线自检报告只证明对应路径的黄金向量与数值契约；Gemma 报告声明 `formal_ane_success=false`、`runtime_ane_trace_collected=false`，不替代正式服务就绪、外部硬件跟踪或性能优化结论。WeMM CPU 参考路径保持 `ane_used=false` 与 `reference_only=true`。
- 本次自检覆盖 Gemma 文本主干 64-token 短桶、原生 768 与 MRL 128/256/512/768；视觉/音频/视频、长文本分块、其他长度桶、动态 MoE、生成、远程媒体下载与宿主集成不在本单范围内（沿用各实施工单）。
