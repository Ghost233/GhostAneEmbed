# T24 WeMM 长上下文服务证据（真实引擎进程 CLI/HTTP）

- 工单：GhostAneEmbed #30 [T24] WeMM 长上下文服务（父项 Ghost233/Ghost233HomeRepo#13，用户故事 17、20）
- 工作树 / 分支 / 基线：`GhostAneEmbed-t24-wemm-long-context` / `issue/30-t24-wemm-long-context` / `7ca0b6370c7bd473fcda0c799790d81214b181390915e9735309e3818e389c61`
- 主机：Apple M5 Pro（macOS 27.2.1 arm64）；原生二进制 `build/ghost-ane-embed`（C++20/ObjC++，运行时零 Python 依赖，不链接 AppleNeuralEngine.framework，动态 dlopen 私有框架）
- 只读模型源：`/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official`（tencent/WeMM-Embedding-Omni-0.9B @ 027287f57de3d701f73361bfd35a141c997ebd81）；运行只读 mmap，不写源目录。
- 预热缓存：`/Volumes/外挂/cache/ghostane-t24-cache`（从 t23-cache 克隆的 96 个 prepared FP16 weight blob，约 949 MB，未改源）。
- 外部参考：`tools/t24_reference/references/WeMM-Embedding-Omni-0.9B-long-text`（官方 PyTorch 2.14.1 / transformers 5.11.0 / numpy 2.5.3，CPU FP32，SDPA，use_cache=False，10 cases / 50 vectors）；仅验收侧使用 Python。
- 机器可读主结果：`docs/evidence/t24-wemm-long-context.json`；外部独立复核表：`docs/evidence/t24-wemm-long-context.external-verification.md`；完整黑盒输出：`docs/evidence/t24-wemm-long-context.blackbox-tests.txt`；原始 HTTP 响应、records.jsonl 与四服务日志归档于 `docs/evidence/t24-wemm-long-context.raw/`（并由外部复核直接读取该归档；运行时采集目录为 `/Volumes/外挂/cache/ghostane-t24-evidence/`）。

## 1. 范围、实现与契约

- **长上下文正式路径**：WeMM-Embedding-Omni-0.9B 默认 `-c 0` 解析为 config `embedding_inference.max_tokens=32768`；显式 `-c/--ctx-size` 接受 5..32768（原生模板最小保护 5 tokens），超过模型上限在加载期拒绝。文本 token 数 ≤64 保持既有 64-token 短桶 `forward_short`；>64 使用既有 `WemmSequenceInput` / `WemmAneModel::forward_sequence` 的 64-token 状态分块：每块 24 层 96 个真实私有 ANE kernel，跨块传递 18 层 GDN causal-conv 历史与 FP32 递推矩阵、绝对 RoPE 位置偏移、6 层 full-attention GQA KV cache；每个请求新建全零状态，连续请求互不污染；末尾仍取最后有效 `<embedding>`(248077) 的 final RMSNorm hidden 做原生 `bf16_prefix` MRL 池化。
- **超限与显式截断**：默认 `reject-overlong`，真实 token 数（原生模板 + 任务前缀 + 内容 + `<embedding>`）超过有效上下文返回 HTTP 400，报真实 token 数、有效上限与 `--allow-truncate`，不静默截断；`--allow-truncate` 只从尾部丢弃普通内容 token，保留原生 3-token user-turn 前缀与末尾 `<|im_end|>` + `<embedding>`；输入已在上下文内不变（`truncated=false`）；`-c 4` 等低于 5 的配置在加载期拒绝。
- **可观测字段**：`/props`、`/v1/models` 对所有模型暴露 `context_length`（有效上限）、`max_context_length`（真实模型最大）、`allow_truncate`、`truncation_policy`；WeMM 保持 `function=wemm_ane_24l_64`、`bucket_tokens=64`、`normalization=bf16_prefix`，不伪造 Gemma `length_buckets`。`/v1/embeddings` 顶层暴露 `context_length`/`max_context_length`/`allow_truncate`/`truncation_policy`，单条含 `function`/`bucket_tokens`/`truncated`/`original_tokens`，每个 `data[i]` 含 `truncated`/`original_tokens`/`evaluated_tokens`/`chunks`；`usage.prompt_tokens=total_tokens` 为实际评估 token 数（批量时为各项之和）。
- **改动文件**：新增 `src/wemm_long_context.{h,cpp}`（纯 C++ 上下文规划/截断策略与边界单测）、`tests/wemm_long_context_tests.cpp`、`tests/wemm_long_context_blackbox_tests.cpp`、`tools/t24_reference/`；修改 `src/wemm_embedding.{h,cpp}`、`src/wemm_ane_model.cpp`（仅短桶 stats 记录 1 chunk）、`src/embedding_http.{h,cpp}`、`src/model_metadata.cpp`、`src/cli.{h,cpp}`、`src/main.cpp`、`CMakeLists.txt`、既有固定 64 上限的 WeMM 回归黑盒（显式 `-c 64` 固定其历史口径）。未改 `wemm_model.cpp`/`wemm_attention.cpp`/`wemm_gdn.cpp` 的计算逻辑。

## 2. 输入版本、参考包与精度口径

- 官方参考包 10 cases：`text-64`、`text-65`、`text-512`、`text-2048`、`text-8192`、`text-32768` 以及显式截断用例 `text-65-truncated-64`、`text-2048-truncated-512`、`text-8192-truncated-2048`、`text-32769-truncated-32768`（后者默认策略拒绝；其截断评估 token 序列与 `text-32768` 逐 token 相同，外部采集按评估输入哈希 alias 复用向量不重复前向）。每个 case 生成 64/128/256/512/1024 五个 MRL 维度向量，共 50 向量。
- 长文本由确定性重复单元 + 精确 token 数填充构成（`generate_cases.py` 用官方 processor 校验原始模板 tokenization 与长度；`text-32769 = text-32768 + " delta"` 新增恰好 1 个内容 token，官方 processor 对 >32768 拒绝，单独记录）。
- 模型源指纹：`config.json` `10311c0ed6d37e1f48528f5b16bcf23166bd9b26bbb0c1797747948bdf696939`；`tokenizer.json` `40e444c744512f423da4c8443c47c21e22ff76056ba4e9796a81c04c13a9daf0`；`model.safetensors` `31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34`。
- 精度口径：高精度 BF16 源 FP16 ANE 执行（`profile/effective_profile=ane-fp16+cpu-fp32`，`compute_units=privateANE+CPU`）对官方 PyTorch FP32 逐维余弦 ≥ **0.999**；逐项检查有限值、bf16 可表示、L2 范数误差 ≤ **0.005**。六个长度 64/65/512/2048/8192/32768 均覆盖全部五个 MRL 维度（64/128/256/512/1024），共 6×5=30 个正例向量组；外部官方参考包保留完整 10 cases×5 维=50 向量。

## 3. 外部官方 PyTorch 长文本参考（原始 report.md）

# T24 WeMM long raw-text official reference (float32, cpu)

- Model: `tencent/WeMM-Embedding-Omni-0.9B` @ `027287f57de3d701f73361bfd35a141c997ebd81`
- Model directory: `/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official`
- Cases: `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t24-wemm-long-context/tools/t24_reference/cases/long-text.json` sha256 `e76d6b2bb9f3f64f1b0f85a14fd1d2c68b843f78683461bea921eca70c0b83eb`
- Runtime: {'python': '3.12.15', 'torch': '2.14.1', 'transformers': '5.11.0', 'numpy': '2.5.3', 'platform': 'macOS-27.2.1-arm64-arm-64bit', 'machine': 'arm64'}
- Native dimension: 1024; MRL: [64, 128, 256, 512, 1024]; pooling: bf16_prefix
- Forward: official full unpadded sequence, SDPA, use_cache=False, CPU FP32

| case | original tokens | evaluated tokens | truncated | forward s | vector alias |
| --- | ---: | ---: | --- | ---: | --- |
| text-64 | 64 | 64 | False | 7.669 | - |
| text-65 | 65 | 65 | False | 6.636 | - |
| text-512 | 512 | 512 | False | 7.482 | - |
| text-2048 | 2048 | 2048 | False | 9.178 | - |
| text-8192 | 8192 | 8192 | False | 23.256 | - |
| text-32768 | 32768 | 32768 | False | 142.210 | - |
| text-65-truncated-64 | 65 | 64 | True | 8.179 | - |
| text-2048-truncated-512 | 2048 | 512 | True | 9.676 | - |
| text-8192-truncated-2048 | 8192 | 2048 | True | 12.493 | - |
| text-32769-truncated-32768 | 32769 | 32768 | True | 0.000 | text-32768 |

All pooled vectors passed independent finite + bf16_prefix unit-norm checks.
Total wall time: 240.87s (model load 10.76s).

## 4. 正例：真实服务逐项输入/预期/实际（外部独立复核）

独立复核汇总：records=62，对官方参考比较的向量组=39，HTTP 400 拒绝=2，恢复检查=10，failures=0，all_passed=True；最小官方余弦 0.9997164934557635（门限 0.999），最大范数误差 0.0009849422769006022（门限 0.005），最大绝对差 0.006103515674999997。

下表由 `tools/t24_reference/build_evidence.py` 独立读取 raw .response.json 重算（输入由 records 的 request body 指纹对应；预期值由官方参考 manifest 的 evaluated_tokens 与外部 cases 原始 token 数推导；`n/a` 为短基线/批次项不逐项对官方向量）：

| id | input case | dim | HTTP | orig/eval | truncated | chunks | context | cosine | norm err | 结果 |
| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| A-baseline-before | text | 1024 | 200 | 7/7 | False | 1 | 32768 | n/a | 0.000031 | PASS |
| A-text-64-d1024 | text-64 | 1024 | 200 | 64/64 | False | 1 | 32768 | 0.999901261 | 0.000230 | PASS |
| A-text-64-d64 | text-64 | 64 | 200 | 64/64 | False | 1 | 32768 | 0.999918727 | 0.000062 | PASS |
| A-text-64-d128 | text-64 | 128 | 200 | 64/64 | False | 1 | 32768 | 0.999924709 | 0.000620 | PASS |
| A-text-64-d256 | text-64 | 256 | 200 | 64/64 | False | 1 | 32768 | 0.999906134 | 0.000216 | PASS |
| A-text-64-d512 | text-64 | 512 | 200 | 64/64 | False | 1 | 32768 | 0.999902171 | 0.000015 | PASS |
| A-baseline-after-text-64 | text | 1024 | 200 | 7/7 | False | 1 | 32768 | n/a | 0.000031 | PASS |
| A-text-65-d1024 | text-65 | 1024 | 200 | 65/65 | False | 2 | 32768 | 0.999906682 | 0.000253 | PASS |
| A-text-65-d64 | text-65 | 64 | 200 | 65/65 | False | 2 | 32768 | 0.999939600 | 0.000570 | PASS |
| A-text-65-d128 | text-65 | 128 | 200 | 65/65 | False | 2 | 32768 | 0.999936544 | 0.000030 | PASS |
| A-text-65-d256 | text-65 | 256 | 200 | 65/65 | False | 2 | 32768 | 0.999923786 | 0.000300 | PASS |
| A-text-65-d512 | text-65 | 512 | 200 | 65/65 | False | 2 | 32768 | 0.999914298 | 0.000023 | PASS |
| A-baseline-after-text-65 | text | 1024 | 200 | 7/7 | False | 1 | 32768 | n/a | 0.000031 | PASS |
| A-text-512-d1024 | text-512 | 1024 | 200 | 512/512 | False | 8 | 32768 | 0.999862582 | 0.000060 | PASS |
| A-text-512-d64 | text-512 | 64 | 200 | 512/512 | False | 8 | 32768 | 0.999913249 | 0.000674 | PASS |
| A-text-512-d128 | text-512 | 128 | 200 | 512/512 | False | 8 | 32768 | 0.999884772 | 0.000522 | PASS |
| A-text-512-d256 | text-512 | 256 | 200 | 512/512 | False | 8 | 32768 | 0.999877511 | 0.000124 | PASS |
| A-text-512-d512 | text-512 | 512 | 200 | 512/512 | False | 8 | 32768 | 0.999859890 | 0.000038 | PASS |
| A-baseline-after-text-512 | text | 1024 | 200 | 7/7 | False | 1 | 32768 | n/a | 0.000031 | PASS |
| A-text-2048-d1024 | text-2048 | 1024 | 200 | 2048/2048 | False | 32 | 32768 | 0.999869551 | 0.000091 | PASS |
| A-text-2048-d64 | text-2048 | 64 | 200 | 2048/2048 | False | 32 | 32768 | 0.999919487 | 0.000985 | PASS |
| A-text-2048-d128 | text-2048 | 128 | 200 | 2048/2048 | False | 32 | 32768 | 0.999906499 | 0.000647 | PASS |
| A-text-2048-d256 | text-2048 | 256 | 200 | 2048/2048 | False | 32 | 32768 | 0.999887300 | 0.000242 | PASS |
| A-text-2048-d512 | text-2048 | 512 | 200 | 2048/2048 | False | 32 | 32768 | 0.999868808 | 0.000096 | PASS |
| A-baseline-after-text-2048 | text | 1024 | 200 | 7/7 | False | 1 | 32768 | n/a | 0.000031 | PASS |
| A-text-8192-d1024 | text-8192 | 1024 | 200 | 8192/8192 | False | 128 | 32768 | 0.999764442 | 0.000246 | PASS |
| A-text-8192-d64 | text-8192 | 64 | 200 | 8192/8192 | False | 128 | 32768 | 0.999872194 | 0.000374 | PASS |
| A-text-8192-d128 | text-8192 | 128 | 200 | 8192/8192 | False | 128 | 32768 | 0.999841464 | 0.000365 | PASS |
| A-text-8192-d256 | text-8192 | 256 | 200 | 8192/8192 | False | 128 | 32768 | 0.999809227 | 0.000144 | PASS |
| A-text-8192-d512 | text-8192 | 512 | 200 | 8192/8192 | False | 128 | 32768 | 0.999767992 | 0.000133 | PASS |
| A-baseline-after-text-8192 | text | 1024 | 200 | 7/7 | False | 1 | 32768 | n/a | 0.000031 | PASS |
| A-text-32768-d1024 | text-32768 | 1024 | 200 | 32768/32768 | False | 512 | 32768 | 0.999716493 | 0.000081 | PASS |
| A-text-32768-d64 | text-32768 | 64 | 200 | 32768/32768 | False | 512 | 32768 | 0.999804766 | 0.000133 | PASS |
| A-text-32768-d128 | text-32768 | 128 | 200 | 32768/32768 | False | 512 | 32768 | 0.999796697 | 0.000678 | PASS |
| A-text-32768-d256 | text-32768 | 256 | 200 | 32768/32768 | False | 512 | 32768 | 0.999758415 | 0.000219 | PASS |
| A-text-32768-d512 | text-32768 | 512 | 200 | 32768/32768 | False | 512 | 32768 | 0.999722722 | 0.000153 | PASS |
| A-baseline-after-text-32768 | text | 1024 | 200 | 7/7 | False | 1 | 32768 | n/a | 0.000031 | PASS |
| A-batch-mixed-mrl64 | batch | 64 | 200 | 64/64 | False | 1 | 32768 | n/a | 0.000062 | PASS |
| A-batch-mixed-mrl64 | batch | 64 | 200 | 65/65 | False | 2 | 32768 | n/a | 0.000570 | PASS |
| A-batch-mixed-mrl64 | batch | 64 | 200 | 2048/2048 | False | 32 | 32768 | n/a | 0.000985 | PASS |
| A-batch-mixed-mrl64 | batch | 64 | 200 | 65/65 | False | 2 | 32768 | n/a | 0.000570 | PASS |
| A-batch-mixed-mrl64 | batch | 64 | 200 | 512/512 | False | 8 | 32768 | n/a | 0.000674 | PASS |
| A-baseline-after-batch | text | 1024 | 200 | 7/7 | False | 1 | 32768 | n/a | 0.000031 | PASS |
| A-overlong-32769-single | rejection | - | 400 | - | - | - | - | - | - | PASS |
| A-overlong-32769-batch | rejection | - | 400 | - | - | - | - | - | - | PASS |
| A-baseline-after-rejections | text | 1024 | 200 | 7/7 | False | 1 | 32768 | n/a | 0.000031 | PASS |
| B-baseline-before | text | 1024 | 200 | 7/7 | False | 1 | 512 | n/a | 0.000031 | PASS |
| B-text-512-d1024 | text-512 | 1024 | 200 | 512/512 | False | 8 | 512 | 0.999862582 | 0.000060 | PASS |
| B-text-2048-truncated-512-d1024 | text-2048-truncated-512 | 1024 | 200 | 2048/512 | True | 8 | 512 | 0.999895905 | 0.000185 | PASS |
| B-text-2048-truncated-512-d64 | text-2048-truncated-512 | 64 | 200 | 2048/512 | True | 8 | 512 | 0.999922519 | 0.000214 | PASS |
| B-text-8192-truncated-512 | text-2048-truncated-512 | 1024 | 200 | 8192/512 | True | 8 | 512 | 0.999895905 | 0.000185 | PASS |
| B-text-32768-truncated-512 | text-2048-truncated-512 | 1024 | 200 | 32768/512 | True | 8 | 512 | 0.999895905 | 0.000185 | PASS |
| B-batch-mixed-truncation | batch | 1024 | 200 | 65/65 | False | 2 | 512 | n/a | 0.000253 | PASS |
| B-batch-mixed-truncation | batch | 1024 | 200 | 2048/512 | True | 8 | 512 | n/a | 0.000185 | PASS |
| B-batch-mixed-truncation | batch | 1024 | 200 | 512/512 | False | 8 | 512 | n/a | 0.000060 | PASS |
| B-batch-mixed-truncation | batch | 1024 | 200 | 32768/512 | True | 8 | 512 | n/a | 0.000185 | PASS |
| B-baseline-after-batch | text | 1024 | 200 | 7/7 | False | 1 | 512 | n/a | 0.000031 | PASS |
| C-baseline-before | text | 1024 | 200 | 7/7 | False | 1 | 32768 | n/a | 0.000031 | PASS |
| C-text-32769-truncated-32768-d1024 | text-32769-truncated-32768 | 1024 | 200 | 32769/32768 | True | 512 | 32768 | 0.999716493 | 0.000081 | PASS |
| C-text-65-d1024 | text-65 | 1024 | 200 | 65/65 | False | 2 | 32768 | 0.999906682 | 0.000253 | PASS |
| C-baseline-after | text | 1024 | 200 | 7/7 | False | 1 | 32768 | n/a | 0.000031 | PASS |
| D-text-65-truncated-64-d1024 | text-65-truncated-64 | 1024 | 200 | 65/64 | True | 1 | 64 | 0.999913843 | 0.000043 | PASS |
| D-text-64-exact-d1024 | text-64 | 1024 | 200 | 64/64 | False | 1 | 64 | 0.999901261 | 0.000230 | PASS |
| D-batch-64-boundary | batch | 1024 | 200 | 65/64 | True | 1 | 64 | n/a | 0.000043 | PASS |
| D-batch-64-boundary | batch | 1024 | 200 | 64/64 | False | 1 | 64 | n/a | 0.000230 | PASS |

## 5. 拒绝、显式截断与恢复行为（逐项）

| id | HTTP | 预期 | 实际 error | 结果 |
| --- | ---: | --- | --- | --- |
| A-overlong-32769-single | 400 | HTTP 400 error naming tokens 32769, limit 32768, --allow-truncate; no data | `input is too long: 32769 tokens (native WeMM user-turn template plus trailing <embedding> marker, including any configured task prompt) exceeds the configured 32768-token context limit; start the service with --allow-truncate to explicitly truncate overlong inputs (no silent truncation)` | PASS |
| A-overlong-32769-batch | 400 | HTTP 400 batch element at index 1 naming 32769/32768/--allow-truncate; no partial data | `batch element at index 1: input is too long: 32769 tokens (native WeMM user-turn template plus trailing <embedding> marker, including any configured task prompt) exceeds the configured 32768-token context limit; start the service with --allow-truncate to explicitly truncate overlong inputs (no silent truncation)` | PASS |

恢复检查（长请求/拒绝后立即重发 `hello world`，与同服务首个基线响应逐字节比较）：

- `A-baseline-after-text-64`：byte_identical_to_service_baseline=True（响应文件 `A-baseline-after-text-64.response.json`）
- `A-baseline-after-text-65`：byte_identical_to_service_baseline=True（响应文件 `A-baseline-after-text-65.response.json`）
- `A-baseline-after-text-512`：byte_identical_to_service_baseline=True（响应文件 `A-baseline-after-text-512.response.json`）
- `A-baseline-after-text-2048`：byte_identical_to_service_baseline=True（响应文件 `A-baseline-after-text-2048.response.json`）
- `A-baseline-after-text-8192`：byte_identical_to_service_baseline=True（响应文件 `A-baseline-after-text-8192.response.json`）
- `A-baseline-after-text-32768`：byte_identical_to_service_baseline=True（响应文件 `A-baseline-after-text-32768.response.json`）
- `A-baseline-after-batch`：byte_identical_to_service_baseline=True（响应文件 `A-baseline-after-batch.response.json`）
- `A-baseline-after-rejections`：byte_identical_to_service_baseline=True（响应文件 `A-baseline-after-rejections.response.json`）
- `B-baseline-after-batch`：byte_identical_to_service_baseline=True（响应文件 `B-baseline-after-batch.response.json`）
- `C-baseline-after`：byte_identical_to_service_baseline=True（响应文件 `C-baseline-after.response.json`）

## 6. /props、/v1/models 与 /v1/embeddings 实际可观测字段

| 服务/id | 路径 | context_length | max_context_length | allow_truncate | truncation_policy | 结果 |
| --- | --- | ---: | ---: | --- | --- | --- |
| A-props | /props | 32768 | 32768 | False | reject-overlong | PASS |
| A-models | /v1/models | 32768 | 32768 | False | reject-overlong | PASS |
| B-props | /props | 512 | 32768 | True | explicit-truncate-to-context-limit | PASS |
| C-props | /props | 32768 | 32768 | True | explicit-truncate-to-context-limit | PASS |
| D-props | /props | 64 | 32768 | True | explicit-truncate-to-context-limit | PASS |

- /v1/embeddings 顶层暴露 context_length/max_context_length/allow_truncate/truncation_policy；单条含 function=wemm_ane_24l_64、bucket_tokens=64、truncated、original_tokens；每个 data[i] 含 truncated/original_tokens/evaluated_tokens/chunks；usage.prompt_tokens/total_tokens 为实际评估 token 数（批量为和）。以上均由外部复核逐项断言 actual_ok 并与原始 raw 响应留存（`docs/evidence/t24-wemm-long-context.raw/`）。

## 7. 真实进程日志摘要（准备/缓存/分块执行分布与耗时）

完整日志归档：`docs/evidence/t24-wemm-long-context.service-{A,B,C,D}.log`；每个请求的原始 server 字段由日志保留。

### 服务 A

- 准备/缓存：cache_hit=false cache_status=miss_prepared total_prepare_ms=22582.3 ane_compile_ms=14146.0 ane_load_ms=946.7 kernels=96 peak_rss_mb=1959.2
- 上下文：{"context_length": "32768", "max_context_length": "32768", "chunk_tokens": "64", "allow_truncate": "false", "truncation_policy": "reject-overlong"}
- 成功请求日志条数：44；全部含 ane_layers=24 与 chunks/truncated/original_tokens/context_limit/chunk_tokens

| evaluated tokens | original | truncated | chunks | 次数 | server forward_ms 最小/中位/最大 | ane_eval_ms 中位 | pack+unpack_ms 中位 | cpu_aux_ms 中位 | peak_rss_mb 最大 |
| ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 7 | 7 | false | 1 | 9 | 49.034 / 55.421 / 250.649 | 23.629 | 15.465 | 13.767 | 1959.200 |
| 64 | 64 | false | 1 | 6 | 208.165 / 248.751 / 285.757 | 28.011 | 58.446 | 159.466 | 1959.200 |
| 65 | 65 | false | 2 | 7 | 229.939 / 233.818 / 267.148 | 46.776 | 67.857 | 116.954 | 1959.200 |
| 512 | 512 | false | 8 | 6 | 1608.560 / 1995.149 / 2107.634 | 245.643 | 497.557 | 1236.309 | 1959.200 |
| 2048 | 2048 | false | 32 | 6 | 7284.991 / 9184.211 / 10676.594 | 1067.052 | 2033.669 | 6029.316 | 1959.200 |
| 8192 | 8192 | false | 128 | 5 | 34979.425 / 38464.157 / 44200.373 | 3739.778 | 7581.821 | 26541.234 | 1959.200 |
| 32768 | 32768 | false | 512 | 5 | 256448.618 / 288992.280 / 354309.919 | 18219.931 | 39567.740 | 229415.633 | 1959.200 |

### 服务 B

- 准备/缓存：cache_hit=true cache_status=hit total_prepare_ms=13322.2 ane_compile_ms=9959.1 ane_load_ms=559.8 kernels=96 peak_rss_mb=1116.9
- 上下文：{"context_length": "512", "max_context_length": "32768", "chunk_tokens": "64", "allow_truncate": "true", "truncation_policy": "explicit-truncate-to-context-limit"}
- 成功请求日志条数：11；全部含 ane_layers=24 与 chunks/truncated/original_tokens/context_limit/chunk_tokens

| evaluated tokens | original | truncated | chunks | 次数 | server forward_ms 最小/中位/最大 | ane_eval_ms 中位 | pack+unpack_ms 中位 | cpu_aux_ms 中位 | peak_rss_mb 最大 |
| ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 7 | 7 | false | 1 | 2 | 49.978 / 98.022 / 146.066 | 51.942 | 32.147 | 13.162 | 1205.700 |
| 65 | 65 | false | 2 | 1 | 243.741 / 243.741 / 243.741 | 49.157 | 65.879 | 127.665 | 1205.700 |
| 512 | 512 | false | 8 | 2 | 1660.716 / 1888.232 / 2115.749 | 227.238 | 495.800 | 1158.373 | 1205.700 |
| 512 | 2048 | true | 8 | 3 | 1588.082 / 1588.526 / 1694.274 | 203.705 | 462.019 | 920.091 | 1205.700 |
| 512 | 8192 | true | 8 | 1 | 1644.359 / 1644.359 / 1644.359 | 212.320 | 466.694 | 961.324 | 1205.700 |
| 512 | 32768 | true | 8 | 2 | 1646.732 / 1648.456 / 1650.179 | 218.707 | 457.114 | 967.805 | 1205.700 |

### 服务 C

- 准备/缓存：cache_hit=true cache_status=hit total_prepare_ms=10549.6 ane_compile_ms=6945.7 ane_load_ms=836.7 kernels=96 peak_rss_mb=1041.7
- 上下文：{"context_length": "32768", "max_context_length": "32768", "chunk_tokens": "64", "allow_truncate": "true", "truncation_policy": "explicit-truncate-to-context-limit"}
- 成功请求日志条数：4；全部含 ane_layers=24 与 chunks/truncated/original_tokens/context_limit/chunk_tokens

| evaluated tokens | original | truncated | chunks | 次数 | server forward_ms 最小/中位/最大 | ane_eval_ms 中位 | pack+unpack_ms 中位 | cpu_aux_ms 中位 | peak_rss_mb 最大 |
| ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 7 | 7 | false | 1 | 2 | 45.834 / 229.003 / 412.172 | 71.344 | 138.027 | 18.663 | 1293.000 |
| 65 | 65 | false | 2 | 1 | 235.933 / 235.933 / 235.933 | 45.989 | 70.201 | 116.670 | 1293.000 |
| 32768 | 32769 | true | 512 | 1 | 248652.256 / 248652.256 / 248652.256 | 14396.398 | 34472.362 | 198936.843 | 1293.000 |

### 服务 D

- 准备/缓存：cache_hit=true cache_status=hit total_prepare_ms=12868.3 ane_compile_ms=8788.5 ane_load_ms=708.4 kernels=96 peak_rss_mb=1064.8
- 上下文：{"context_length": "64", "max_context_length": "32768", "chunk_tokens": "64", "allow_truncate": "true", "truncation_policy": "explicit-truncate-to-context-limit"}
- 成功请求日志条数：4；全部含 ane_layers=24 与 chunks/truncated/original_tokens/context_limit/chunk_tokens

| evaluated tokens | original | truncated | chunks | 次数 | server forward_ms 最小/中位/最大 | ane_eval_ms 中位 | pack+unpack_ms 中位 | cpu_aux_ms 中位 | peak_rss_mb 最大 |
| ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 64 | 64 | false | 1 | 2 | 198.354 / 207.238 / 216.121 | 24.867 | 63.606 | 118.046 | 1115.200 |
| 64 | 65 | true | 1 | 2 | 239.536 / 269.260 / 298.985 | 55.412 | 73.039 | 140.273 | 1115.200 |

### 客户端观测延迟（records.jsonl 分组，含全部正例/基线）

| 服务 | original | truncated | evaluated | chunks | 次数 | client_ms 最小/中位/最大 |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| A | 7 | False | 7 | 1 | 9 | 49.848 / 59.528 / 252.732 |
| A | 64 | False | 64 | 1 | 6 | 231.050 / 273.348 / 9617.068 |
| A | 65 | False | 65 | 2 | 7 | 230.736 / 239.751 / 9617.068 |
| A | 512 | False | 512 | 8 | 6 | 1898.117 / 2047.057 / 9617.068 |
| A | 2048 | False | 2048 | 32 | 6 | 7450.227 / 9570.522 / 10685.941 |
| A | 8192 | False | 8192 | 128 | 5 | 34989.211 / 38473.394 / 44212.845 |
| A | 32768 | False | 32768 | 512 | 5 | 256516.285 / 289072.619 / 354364.342 |
| B | 7 | False | 7 | 1 | 2 | 51.202 / 99.240 / 147.278 |
| B | 65 | False | 65 | 2 | 1 | 5736.893 / 5736.893 / 5736.893 |
| B | 512 | False | 512 | 8 | 2 | 1662.566 / 3699.729 / 5736.893 |
| B | 2048 | True | 512 | 8 | 3 | 1590.974 / 1592.979 / 5736.893 |
| B | 8192 | True | 512 | 8 | 1 | 1651.850 / 1651.850 / 1651.850 |
| B | 32768 | True | 512 | 8 | 2 | 1676.173 / 3706.533 / 5736.893 |
| C | 7 | False | 7 | 1 | 2 | 46.725 / 234.199 / 421.673 |
| C | 65 | False | 65 | 2 | 1 | 238.696 / 238.696 / 238.696 |
| C | 32769 | True | 32768 | 512 | 1 | 248708.293 / 248708.293 / 248708.293 |
| D | 64 | False | 64 | 1 | 2 | 220.504 / 329.913 / 439.322 |
| D | 65 | True | 64 | 1 | 2 | 300.956 / 370.139 / 439.322 |

## 8. 私有 ANE 归属验证（运行期 IORegistry 外部独立采集）

- 独立 warm 进程 PID 97044（二进制 SHA-256 `3735b52c85e4f6f87b8a78c394f88214a21834039af0fdf21eba0f43a0a8deef`，ready_ms=8402.988）先完成 text-64（HTTP 200，chunks=1），再完成 text-512（HTTP 200，chunks=8，prompt_tokens=512），随后在进程存活期间采集 ioreg -l -w0 -r -c H1xANELoadBalancer 与 -c H11ANEIn。
- H1xANELoadBalancer 快照命中 IOUserClientCreator = "pid 97044, ghost-ane-embed" 共 96 条（24 层主干每层 4 个 WeMM 常驻 kernel 的整组客户端）；整机快照总 IOUserClientCreator 行数 100；归档 `docs/evidence/t24-wemm-long-context.ane-ioreg-loadbalancer.txt`（44958 bytes）。
- H11ANEIn 硬件节点快照 23 行，存在=True；归档 `docs/evidence/t24-wemm-long-context.ane-ioreg-H11ANEIn.txt`。
- 服务日志 `docs/evidence/t24-wemm-long-context.ioreg-service.log` 记录两条 wemm request ok（ane_layers=24，ane_kernels=96/768）；SIGTERM 后 exit_status=0。
- 说明：IORegistry 只用于证明该真实进程拥有 96 条私有 ANE 客户端归属；不把整机快照中其他常驻进程（aned/QQ 等）计入本服务。

## 9. 双缓冲前后成本实测（同条件真实服务 A/B）

- 实验定义：在私有 ANE 持久 LinearKernel 中为每个常驻 kernel 增加第二组 IOSurface 输入/输出与 _ANERequest，并按评估序号两组交替；同步 evaluateWithQoS 无异步重叠。基线保持单组。两者同一模型/只读源/prepared 缓存/CLI 参数/输入 case，预热一次后连续重复请求；外部采集脚本归档于 `tools/t24_reference/bench_ab.py`（原始结果见 `docs/evidence/t24-wemm-long-context.bench-baseline.*` 与 `.bench-double-buffer.*`；实验 patch 归档 `docs/evidence/t24-wemm-long-context.double-buffer.patch`）。
- 主对照 5 次重复（text-2048，32 chunks，MRL 1024）：

- 基线单缓冲：binary SHA-256 `3735b52c85e4f6f87b8a78c394f88214a21834039af0fdf21eba0f43a0a8deef`；ready_s=8.395；client_ms 最小/中位/最大 = 8095.9/8489.7/9710.9；server forward_ms 中位=8484.242，ane_eval_ms 中位=987.944，pack+unpack_ms 中位=1953.448，cpu_aux_ms 中位=5752.945，请求后 peak_rss_mb=1293.300，wait4 ru_maxrss=1356087296 bytes。
- 双缓冲交替：binary SHA-256 `e40287a52478303d3e43e03867182953974cf9f06b09b8b7aecfae3f9f7ef3f4`；ready_s=8.584；client_ms 最小/中位/最大 = 7065.0/7441.6/11029.4；server forward_ms 中位=7438.240，ane_eval_ms 中位=925.954，pack+unpack_ms 中位=1822.427，cpu_aux_ms 中位=4818.101，请求后 peak_rss_mb=1323.800，wait4 ru_maxrss=1388085248 bytes。
- 首轮 3 次重复补充：基线 client_ms [6.73,7.40,6.86] s，中位 6.86 s，peak_rss 966.9 MB，ru_maxrss 1,013,891,072 B；双缓冲 client_ms [9.98,7.30,6.40] s，中位 7.30 s，peak_rss 906.0 MB，ru_maxrss 950,026,240 B。
- 结论：双缓冲将每 kernel 的 IOSurface/request 驱动侧资源翻倍，但 evaluateWithQoS 同步返回、单请求串行且无异步队列可重叠。主对照 r5 中位 client 基线 8.49 s vs 双缓冲 7.44 s，但两组范围大幅重叠（基线 8.10–9.71 s，双缓冲 7.06–11.03 s，含 11.03 s 离群）；首轮 r3 方向相反（基线中位 6.86 s 快于双缓冲 7.30 s，双缓冲含 9.98 s 离群）。两轮合计不能建立稳定收益，且 r5 请求后 peak RSS 1293.3→1323.8 MB、wait4 ru_maxrss 1.356→1.388 GB 略增。按「优化以同条件实测收益为据」不启用双缓冲，最终源码与交付二进制保持单缓冲；实验 patch 归档于 `docs/evidence/t24-wemm-long-context.double-buffer.patch`，实验二进制 SHA-256 与原始 JSON 保留在证据中，不进入交付源码。

## 10. 真实服务黑盒命令与结果

- 命令：GHOSTANE_T24_EVIDENCE_DIR=/Volumes/外挂/cache/ghostane-t24-evidence ./build/wemm_long_context_blackbox_tests ./build/ghost-ane-embed /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official tools/t24_reference/references/WeMM-Embedding-Omni-0.9B-long-text /Volumes/外挂/cache/ghostane-t24-cache
- 完整 stdout 归档：docs/evidence/t24-wemm-long-context.blackbox-tests.txt；517 checks / 0 failures，EXIT=0；四个真实服务 A/B/C/D 均 SIGTERM exit 0；证据采集后所有子进程按精确 PID 核验 GONE（53472/93339/93498/96194/97044）。

## 11. 离线 C++ 单测、构建与复现命令

| 命令 | 退出码 | 结果摘要 |
| --- | ---: | --- |
| cmake --build build -j 8 | 0 | 全部目标（含 ghost-ane-embed、T24 unit/blackbox）构建通过 |
| ./build/wemm_long_context_tests | 0 | 35 checks / 0 failures |
| ./build/cli_long_text_tests | 0 | 47 checks / 0 failures |
| ./build/model_metadata_tests | 0 | 154 checks / 0 failures |
| ./build/embedding_http_tests | 0 | 557 checks / 0 failures |
| ./build/wemm_tests | 0 | 54 checks / 0 failures |
| ./build/wemm_task_prompt_tests tests/fixtures/wemm_task_prompt_cases.json <model>/tokenizer.json | 0 | 74 checks / 0 failures |
| PYTHONPATH=tools/wemm_reference <venv-python> tools/t24_reference/collect_official.py --model-dir <official> --cases tools/t24_reference/cases/long-text.json --out tools/t24_reference/references/WeMM-Embedding-Omni-0.9B-long-text --dtype float32 --device cpu | 0 | 10 cases / 50 vectors，240.87 s |
| GHOSTANE_T24_EVIDENCE_DIR=... ./build/wemm_long_context_blackbox_tests ... | 0 | 517 checks / 0 failures |
| <venv-python> tools/t24_reference/build_evidence.py --evidence-dir docs/evidence/t24-wemm-long-context.raw --reference-dir tools/t24_reference/references/WeMM-Embedding-Omni-0.9B-long-text --cases tools/t24_reference/cases/long-text.json --out-json docs/evidence/t24-wemm-long-context.json --out-md docs/evidence/t24-wemm-long-context.external-verification.md | 0 | records=62, vectors=39, rejections=2, recovery=10, failures=0 |
| tools/t24_reference/capture_ioreg.py ... (外部 IORegistry 采集) | 0 | 96 条本进程 ANE 客户端；service exit 0 |
| tools/t24_reference/bench_ab.py baseline/double-buffer r5 | 0/0 | 均 exit_status 0；见 §9 |

## 12. 未决/范围说明

- T24 接入的是长上下文文本向量服务；图像/音频/视频多模态长序列继续由既有 T40/T41 的状态分块路径负责，本单未重跑多模态 ANE 回归（未改 forward_sequence 的计算逻辑）。
- 既有 WeMM 回归黑盒 wemm_serving_tests / wemm_task_blackbox_tests 已显式固定 -c 64 以保留历史 64-token 边界断言并编译通过；因独占窗口只覆盖 T24 黑盒与证据，未在本窗口重跑这两个历史 ANE 套件（纯 C++ 单测与所有目标编译通过）。
- 32768 最大边界覆盖原生 1024 与 MRL 64/128/256/512 全部五维（外部官方参考包同样保留五维）；长度 64/65/512/2048/8192 覆盖全五维。
- 双缓冲仅做过本次同条件 A/B 实测，无稳定延迟收益且增加驱动侧缓冲资源，未启用；正式源码保持单缓冲。
- 延迟与峰值内存为独占窗口内真实观测，不作绝对性能上限承诺。
