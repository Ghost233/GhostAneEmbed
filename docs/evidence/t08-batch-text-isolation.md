# T08 批量文本与隔离证据（真实 EmbeddingGemma 2 引擎）

- 工单：GhostAneEmbed #9 [T08] 批量文本与隔离（父项 Home Repo #13，对应用户故事 3、20）
- 分支：`issue/9-t08-batch-text-isolation`
- 派单基准 / 当前 HEAD：`caf32ef43b7605a8a58e269c4bd5c2ed0bd8a08b86354ee57ff61288331a0e59`（仅作为核对基线，本 worktree 未执行任何 Git 写操作）
- 采集时间：`2026-12-18T20:47:10Z`（UTC）
- 主机：Apple M5 Pro（Mac17,8，16 个 ANE core，h17），macOS 27.2.1（26B131），arm64
- 被测原生二进制：`/tmp/ghostane-t08-build/ghost-ane-embed`，1,916,400 bytes，SHA-256 `33bafc2bcebb98f5cd30fd7de5cdd3ac5f721bf0763a99216d936b458a01b7b5`（构建目录在仓库外，不入库）
- 运行时零 Python 依赖：测试与引擎均为原生 C++20 / Objective-C++；未链接私有 `AppleNeuralEngine.framework`。官方 PyTorch 参考向量来自已固定的 `cases.json`，采集脚本为仓库内独立参考工具；本证据不运行 Python。

## 结论

- 真实服务进程黑盒 `batch_text_blackbox_tests`：**53 checks，0 failures，退出码 0**。
- 官方 9 条混合长度样本（每项 4–64 tokens，合计 213 tokens）的字符串数组批量返回 HTTP 200：`data` 恰 9 项，`data[i].index == i`，`usage.prompt_tokens == usage.total_tokens == 213`；每一项与对应单条请求向量逐值相等（`max_abs_diff = 0`），与官方 PyTorch FP32 参考余弦最小 `0.999984093537`（门限 `0.999`）。
- 重复项、逆序、单元素数组、128 维 MRL 与“替换/移动/插入同批其他样本”均保持目标向量与单条请求逐值相等（所有目标 `max_abs_diff = 0`）。
- 10 组拒绝（空数组、数字/`null`/对象元素、超长元素位于中间或末尾、非法维度/输入类型/编码）全部 HTTP 400 整体错误，无部分 `data`；每次拒绝后紧接的合法批次恢复 HTTP 200 与逐值相等。
- 原始工作负载下外部硬件观测：`/props` 报告 `fp16 / cpuAndNeuralEngine / embed_64 / 64 tokens`，启动 compute plan 加权算子全部首选 `neural_engine`；批量请求期间 `ioreg` 记录本进程为 `H1xANELoadBalancerDirectPathClient`，独立 `ane_trace` 记录到 ANE 硬件计数器活动（见下文）。
- 性能（同进程、热缓存、顺序 HTTP 客户端；描述性单机观测）：短单条 p50 `4.100 ms` / p95 `4.495 ms` / p99 `4.781 ms`，`240.10 vectors/s`；9 条官方批量 p50 `34.782 ms` / p95 `36.222 ms` / p99 `40.331 ms`，`257.70 vectors/s`、`6098.95 tokens/s`；同负载 9 次独立单条轮次 `234.16 vectors/s`。计时窗口 Prometheus 增量精确对上 `480` 个 HTTP 200 嵌入请求、`26360` 个 prompt/total token。

## 输入版本、配置与隔离环境

| 项 | 值 |
| --- | --- |
| 官方参考模型 | `google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e`，profile `official-pytorch-fp32-cpu`（torch 2.14.1 / transformers 5.22.2，BF16 权重上 FP32 计算） |
| 参考文件 | `tools/gemma_embedding_reference/references/google-embeddinggemma-2/cases.json` SHA-256 `90775a092247503c9934110903d00e376bd512ac3347bbe23fcff9443c71a3b1`；9 条正例，token 数 `[4,12,8,16,22,16,18,53,64]`，总和 213；`overflow.input` 为官方 77-token 超长输入 |
| 兼容 Core ML 源 | `/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane`（只读；`EmbeddingGemma2Text.mlpackage`、`embeddings.bf16`、`tokenizer.json`，目录同时含视觉资源但启动保持 `vision tower state=lazy-unloaded`） |
| 编译缓存 | 由 `/Volumes/外挂/cache/ghostane-wave5-main-cache` 只读源 `cp -cR` 克隆到独立临时目录 `/tmp/ghostane-t08-cache`；实际命中 key `e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e`，`decision=hit action=load compile_calls=0` |
| 隔离环境 | `HOME=/tmp/ghostane-t08-home`、`CFFIXED_USER_HOME=/tmp/ghostane-t08-home`、`TMPDIR=/tmp/ghostane-t08-tmp`；`GHOSTANE_TEST_HOME=/tmp/ghostane-t08-home`、`GHOSTANE_TEST_CACHE_DIR=/tmp/ghostane-t08-cache` |
| 实际启动参数 | `ghost-ane-embed -m <model-dir> --host 127.0.0.1 --port <动态空闲端口> --cache-dir /tmp/ghostane-t08-cache --metrics` |
| 实际档位（`/props` 与启动日志） | `model=embeddinggemma-2`、`requested_quant=original`、`profile=fp16`、`effective_profile=fp16`、`source_dtype=fp16-mlprogram+bf16-embedding-table`、`weight_conversion=source-fp16-passthrough-no-requantization`、`compute_units=cpuAndNeuralEngine`、`function=embed_64`、`bucket_tokens=64`、`normalization=l2` |
| 权重源指纹 | `weight_source_sha256=e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8`；768 维默认签名 `0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403` |
| 启动缓存与就绪 | 日志 `validate_ms=256.227 compile_ms=0.000 load_ms=2098.994 total_ms=7504.829 compile_calls=0`；从启动到 `/health` 200 的客户端观测 `ready_after_ms=7539.80`（7.54 s） |
| 加载期行为 | 观测到 `/health` 503 loading；加载期间发送合法批量 `POST /v1/embeddings` 实际 HTTP 503 `{"error":"model is loading"}` |
| 服务退出 | 正常 SIGTERM，退出码 0 |

实现口径：`POST /v1/embeddings` 将字符串数组通过 `EmbeddingBackend::embed_raw_text_batch` 交给后端；EmbeddingGemma 2 显式声明支持文本批量，默认逐项调用既有 `embed_raw_text`（每次独立分配 Core ML 输入数组并独立推理），HTTP 层只做整批解析、逐项输出校验/归一化/格式化与 usage 求和。WeMM 仍声明不支持字符串数组批量，继续按旧契约 400 拒绝。

## 单条基线：官方参考逐项核对（768 维）

每条样本先单独发送 `{"input": <raw text>}`，作为后续批量对照与“替换同批其他样本”的基线。输入为 raw 原始文本：不添加任务前缀、不截断。

| case id | 预期 tokens | 实际 prompt/total | 官方余弦（门限 0.999） | L2 范数 | 有限值 | 结果 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `text-en-short` | 4 | 4/4 | 0.999995605115 | 0.99999999478 | True | PASS |
| `text-en-sentence` | 12 | 12/12 | 0.999984093537 | 0.99999999991 | True | PASS |
| `text-zh-basic` | 8 | 8/8 | 0.999997235884 | 0.999999996971 | True | PASS |
| `text-code` | 16 | 16/16 | 0.999991984831 | 1.00000000122 | True | PASS |
| `text-multilingual` | 22 | 22/22 | 0.999993889630 | 1.00000000473 | True | PASS |
| `text-raw-literal` | 16 | 16/16 | 0.999997156520 | 0.999999998394 | True | PASS |
| `text-punctuation-whitespace` | 18 | 18/18 | 0.999994433434 | 1.00000000032 | True | PASS |
| `text-near-bucket` | 53 | 53/53 | 0.999995499240 | 1.00000000343 | True | PASS |
| `text-at-bucket-64` | 64 | 64/64 | 0.999995401067 | 1.00000000044 | True | PASS |

以上单条响应均为 HTTP 200、`object=list`、`model=embeddinggemma-2`、`dimensions=768`、`normalization=l2`、`index_signature` 为 768 维默认签名；`data[0].index=0`、`data[0].object=embedding`，无 `encoding_format` 字段；每条向量 768 个有限值且 L2 范数误差 ≤ `0.005`；每条 `usage.prompt_tokens == usage.total_tokens == 官方 token 数`。另外单独采集了 `text-en-short` 与 `text-at-bucket-64` 的 128 维单条基线（均 200、128 维有限、单位范数、usage 4/64、128 维签名 `93a595e10a0ba34e6344c224b94ba49ba4147af820e54d54bee076ebbc04c283`）。

### 官方输入样本（逐项）

```text
[0] text-en-short   (4 tokens)  "hello world"
[1] text-en-sentence (12 tokens) "The quick brown fox jumps over the lazy dog."
[2] text-zh-basic    (8 tokens)  "北京今天的天气怎么样？"
[3] text-code        (16 tokens) "def add(a, b):\n    return a + b\n"
[4] text-multilingual (22 tokens) "GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。"
[5] text-raw-literal (16 tokens) "task: search result | query: What is the capital of France?"
[6] text-punctuation-whitespace (18 tokens) "  Leading and trailing spaces, commas, semicolons; tabs\tok!  "
[7] text-near-bucket (53 tokens) "A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable."
[8] text-at-bucket-64 (64 tokens) "EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds"
```

## 正例 1：官方 9 条样本一次批量（保序、index、混合长度、usage 求和）

- 输入：`{"input":[<上述 0..8 的 9 个 raw 字符串，官方顺序>]}`
- 预期：HTTP 200；`data` 9 项，`data[i].index == i` 且顺序映射到输入 0..8；`usage.prompt_tokens == usage.total_tokens == 4+12+8+16+22+16+18+53+64 = 213`；每项 768 维有限、单位 L2 范数、与对应单条基线逐值相等，且与官方参考余弦 ≥ 0.999。
- 实际：HTTP 200，9 项，prompt/total = 213/213，所有 `index/object` 正确，全部 `max_abs_diff_vs_single = 0`、`cosine_vs_single = 1`、`all_exact_single_match = true`、`all_finite_unit_vectors = true`；最小官方余弦 `0.999984093537`。

| index | case id | tokens | L2 范数 | max_abs_diff vs 单条 | 余弦 vs 单条 | 余弦 vs 官方参考 | 结果 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | `text-en-short` | 4 | 0.999999994780 | 0 | 1 | 0.999995605115 | PASS |
| 1 | `text-en-sentence` | 12 | 0.999999999910 | 0 | 1 | 0.999984093537 | PASS |
| 2 | `text-zh-basic` | 8 | 0.999999996971 | 0 | 1 | 0.999997235884 | PASS |
| 3 | `text-code` | 16 | 1.000000001220 | 0 | 1 | 0.999991984831 | PASS |
| 4 | `text-multilingual` | 22 | 1.000000004730 | 0 | 1 | 0.999993889630 | PASS |
| 5 | `text-raw-literal` | 16 | 0.999999998394 | 0 | 1 | 0.999997156520 | PASS |
| 6 | `text-punctuation-whitespace` | 18 | 1.000000000320 | 0 | 1 | 0.999994433434 | PASS |
| 7 | `text-near-bucket` | 53 | 1.000000003430 | 0 | 1 | 0.999995499240 | PASS |
| 8 | `text-at-bucket-64` | 64 | 1.000000000440 | 0 | 1 | 0.999995401067 | PASS |

## 正例 2：重复项、倒序、单元素、MRL 128 与伴随样本隔离

| 用例 | 输入（case id 顺序） | 预期 | 实际 | 结果 |
| --- | --- | --- | --- | --- |
| 单元素数组 | `["text-en-short"]` | 与单条响应等价：1 项、index 0、usage 4/4、向量逐值相等 | HTTP 200，1 项，prompt/total=4/4，max_abs_diff=0，余弦官方 0.999995605115；单元测试另证实响应 body 与单条完全相同 | PASS |
| 重复 + 混合长度 | `[text-en-short, text-zh-basic, text-en-short, text-multilingual, text-en-short]`（tokens 4/8/4/22/4） | 5 项保序，index 0..4；重复项分别评测且向量相同；usage=42/42；每项等于对应单条 | HTTP 200，5 项，index/object 全对，prompt/total=42/42，max_abs_diff=0，all_exact_single_match=true；重复位置 0/2/4 均等于同一单条基线 | PASS |
| 官方 9 条倒序 | `[text-at-bucket-64, …, text-en-short]`（官方 9 条逆序） | 9 项 index 0..8 映射到逆序输入；usage 213；每项等于对应单条 | HTTP 200，9 项，prompt/total=213/213，max_abs_diff=0，最小官方余弦 0.999984093537 | PASS |
| MRL `dimensions=128` + 重复/64 边界 | `[text-at-bucket-64, text-en-short, text-at-bucket-64]`，`dimensions=128` | 3 项各 128 维有限单位向量，index 0..2，usage=64+4+64=132/132，128 维签名，每项等于对应 128 维单条基线 | HTTP 200，3 项，prompt/total=132/132，max_abs_diff=0，全部有限/单位化/精确匹配，签名正确 | PASS |

### 隔离：替换、插入或移动同批其他样本不污染目标

目标 `text-en-sentence`（12 tokens）的单条基线与以下每个批次的对应位置逐值比较，所有目标偏移均为 `max_abs_diff_target_vs_single = 0`：

| 变体 | 输入顺序 | 目标 index | 预期 usage | 实际 prompt/total | 目标等于单条基线 | 结果 |
| --- | --- | ---: | ---: | ---: | --- | --- |
| 基线组合 | `[text-en-short, text-en-sentence, text-zh-basic]` | 1 | 4+12+8=24 | 24/24 | True（diff=0） | PASS |
| 替换右侧伴随为 64-token 样本 | `[text-en-short, text-en-sentence, text-at-bucket-64]` | 1 | 4+12+64=80 | 80/80 | True（diff=0） | PASS |
| 目标移动到末尾，左侧换成 64+16 tokens | `[text-at-bucket-64, text-code, text-en-sentence]` | 2 | 64+16+12=92 | 92/92 | True（diff=0） | PASS |
| 相邻重复目标 | `[text-en-sentence, text-en-sentence]` | 0, 1 | 12+12=24 | 24/24 | 两项均 True（diff=0） | PASS |

## 拒绝与恢复：400 整体拒绝，无部分结果，下一次合法批次恢复

每个拒绝用例之后立即发送合法恢复批次 `{"input":["hello world","北京今天的天气怎么样？"]}`。该批次预期 HTTP 200、2 项、usage 12/12、两项分别与单条基线逐值相等；实际 10/10 全部满足（`recovery_exact_single_match=true`）。

| 用例 | 输入摘要 | 预期 | 实际 HTTP 与错误 | 随后恢复 | 结果 |
| --- | --- | --- | --- | --- | --- |
| 空数组 | `{"input":[]}` | 400；明确 empty/input；无 `data` | 400 `'input' must not be an empty array` | 200，12/12，逐值相等 | PASS |
| 数字位于 index 1 | `{"input":["hello world",42]}` | 400；整体拒绝并指出 index 1 必须为字符串；不调用后端 | 400 `'input' string batch element at index 1 must be a string` | 200，12/12，逐值相等 | PASS |
| `null` 位于 index 1 | `{"input":["hello world",null]}` | 同上 | 400 `'input' string batch element at index 1 must be a string` | 200，12/12，逐值相等 | PASS |
| 对象元素位于 index 1 | `{"input":["hello world",{"text":"beta"}]}` | 同上 | 400 `'input' string batch element at index 1 must be a string` | 200，12/12，逐值相等 | PASS |
| 单元素非字符串 | `{"input":[42]}` | 400 整体拒绝，无 `data` | 400 `'input' array entries must be flat objects with 'text' and/or 'image' fields in this build` | 200，12/12，逐值相等 | PASS |
| 超长元素位于中间 index 1 | `{"input":["hello world",<官方 77-token overflow.input>,"北京今天的天气怎么样？"]}`（完整请求体逐字见 JSON `cases[].input.request_body`） | 400；错误含 `batch element at index 1`、`too long`、真实 `77`、桶上限 `64`；不截断、无部分 `data` | 400 `batch element at index 1: input is too long: 77 tokens exceeds the 64-token short bucket supported by this build` | 200，12/12，逐值相等 | PASS |
| 超长元素位于末尾 index 2 | `{"input":["hello world","北京今天的天气怎么样？",<官方 77-token overflow.input>]}` | 400；同上前缀 index 2、77、64；无部分 `data` | 400 `batch element at index 2: input is too long: 77 tokens exceeds the 64-token short bucket supported by this build` | 200，12/12，逐值相等 | PASS |
| 批量携带非法维度 | `{"input":["hello world"],"dimensions":384}` | 400；维度诊断；评估前拒绝 | 400 `'dimensions' value 384 is not supported; supported dimensions are [128, 256, 512, 768]` | 200，12/12，逐值相等 | PASS |
| 批量携带非 raw 输入类型 | `{"input":["hello world"],"input_type":"query"}` | 400；仅 raw 诊断；评估前拒绝 | 400 `'input_type' 'query' is not supported in this build; only 'raw' is supported (task prefixes are not implemented)` | 200，12/12，逐值相等 | PASS |
| 批量携带 base64 编码 | `{"input":["hello world"],"encoding_format":"base64"}` | 400；仅 float 诊断；评估前拒绝 | 400 `encoding_format 'base64' is not supported; only 'float' is supported` | 200，12/12，逐值相等 | PASS |

说明：超长元素在当前独立顺序实现中由后端在该项返回 `kRejected` 时终止整批并返回 400，前面已完成的项不进入响应、响应仅含 `{"error":...}`；因此对外是整体拒绝、绝不返回部分向量。空数组与元素类型错误由 HTTP 在调用后端之前整体拒绝。

## 性能实测：分位延迟与批量有效吞吐

**条件**：单个真实 `ghost-ane-embed` 进程，热缓存启动（`cache hit`），`--metrics` 开启；测试与引擎在同一主机（Apple M5 Pro / macOS 27.2.1），顺序 HTTP/1.1 客户端，每个请求新建连接、无流水线，延迟为一次完整 HTTP 往返（连接 + 发送 + 接收完整响应体，不含客户端 JSON 解析）。先做 10 次单条 `hello world` 与 5 次 9 条官方批量预热且不计时，再抓取 Prometheus 基准，然后依次执行三个计时场景；分位数采用排序样本线性插值 `position = p*(n-1)`。以下为单机单轮描述性观测（测试期间主机可能并发其他任务），不作为绝对性能上限或跨机器比较常数。

| 场景 | 请求构成 | 请求数 / 输出 | p50 ms | p95 ms | p99 ms | mean ms | 有效向量吞吐 | 有效 token 吞吐 | 全部 HTTP 200 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 单条短文本（`hello world`，4 tokens） | 每请求 1 个字符串 | 200 请求 / 200 向量 / 800 tokens | 4.100 | 4.495 | 4.781 | 4.165（min 3.740, max 9.111） | 240.10 vectors/s | 960.40 tokens/s | 200/200 |
| 官方 9 条批量（4–64 tokens，213 tokens/批） | 每请求 9 个字符串 | 100 请求 / 900 向量 / 21300 tokens | 34.782 | 36.222 | 40.331 | 34.924（min 33.432, max 41.244） | 257.70 vectors/s | 6098.95 tokens/s | 100/100 |
| 同负载独立单条序列（每轮 9 次单条） | 每轮 9 个单条请求，共 20 轮 | 180 请求 / 180 向量 / 4260 tokens | 单请求 4.177；9-单条轮次 38.313 | 单请求 4.709；轮次 41.544 | 单请求 5.551；轮次 42.375 | 单请求 4.270；轮次 38.436 | 234.16 vectors/s | 5541.71 tokens/s | 180/180 |

- 时间窗口：单条场景 832.98 ms；批量 9 条场景 3492.40 ms；独立单条等价序列 768.72 ms。
- 同条件顺序客户端下，批量 API 有效向量吞吐 `257.70 / 234.16 = 1.1006×` 独立单条等价序列；没有宣称跨样本模型图拼批或更低逐向量模型计算时间。
- **Prometheus 对账**：基准（计时前）`ghostane_http_requests_total{endpoint="/v1/embeddings",method="POST",status="200"}=45`、prompt tokens `2330`、total tokens `2330`；计时后分别为 `525`、`28690`、`28690`。增量精确等于预期：HTTP 200 嵌入请求 `480 = 200 + 100 + 180`，prompt tokens `26360 = 200×4 + 100×213 + 20×213`，total tokens `26360`。原始抓取见 [metrics-before](t08-batch-text-isolation.metrics-before.prom) 与 [metrics-after](t08-batch-text-isolation.metrics-after.prom)。
- **外部内存观测**：测试线程以独立 `libproc proc_pid_rusage(RUSAGE_INFO_V0)` 每 10 ms 采样被测子进程，计时工作负载窗口共 383 个样本：峰值 RSS `959,528,960` bytes（`915.08 MiB`），峰值物理足迹 `254,117,376` bytes（`242.35 MiB`）。这是采样到的观测峰值，不声称是硬性上界。

## 实际 ANE 使用与外部硬件跟踪

- `/props` 与原始服务日志：`profile=fp16`、`effective_profile=fp16`、`requested_quant=original`、`compute_units=cpuAndNeuralEngine`、`function=embed_64`、`bucket_tokens=64`；vision tower 保持 `lazy-unloaded`（仅加载文本塔）。
- Core ML compute plan（原始启动日志）：`ghost-ane-embed: compute plan: function=embed_64 ops=7551; neural_engine ops=4321 weight=1.000000; unassigned ops=3230 weight=0.000000`——全部加权算子首选 `neural_engine`。
- **独立 IOKit 观测（批量负载期间）**：外部临时脚本启动真实引擎 PID `17473`，经 `/health` 就绪后先 1 次批量预热，再顺序发送 `50` 次官方 9 条批量请求（`50×9=450` 个向量、`50×213=10650` 个 token，实际 `50/50` HTTP 200）；在第 10 次请求后（进程存活）执行 `ioreg -l -w0 -r -c H1xANELoadBalancer` 与 `ioreg -l -w0 -r -c H11ANEIn` 保存原始快照；服务 SIGTERM 退出码 0。快照中 `H1xANELoadBalancerDirectPathClient` 含 `"IOUserClientCreator" = "pid 17473, ghost-ane-embed"`，将本次真实进程直接归属到 ANE 驱动客户端。`H11ANEIn` 节点显示 `ANEDevicePropertyNumANECores=16`、`ANEDevicePropertyTypeANEArchitectureTypeStr="h17"`。原始抓取见 [H1xANELoadBalancer](t08-batch-text-isolation.ane-ioreg-H1xANELoadBalancer.txt) 与 [H11ANEIn](t08-batch-text-isolation.ane-ioreg-H11ANEIn.txt)。
- **独立 IOReport 硬件计数观测**：仓库 `tools/ane_trace`（v1.0，`dlopen` `/usr/lib/libIOReport.dylib`，非引擎内部统计）包裹同一批量工作负载脚本；`--interval 50 --idle-ms 1200`，实际空闲窗口 1248.14 ms（1 样本），命令窗口 11422.1 ms（110 样本，包含约 7–9 s 引擎启动加载与 50 次批量请求），子进程退出码 0。原始计数差（未换算、未推断）：`PMP0/SOC-NI Util BW/SOC-NI8 ANE UP` 空闲 25 → 工作窗口 7133；`SOC-NI9 ANEXL U` 空闲 15 → 工作窗口 7058；`PMP0/AF BW/ANE L0 RD` 空闲 5494 → 工作窗口 49991；`PMP0/DCS BW/ANE L0 RD` 空闲 5494 → 工作窗口 49992。完整通道、频段驻留与区间见 [ane-trace.json](t08-batch-text-isolation.ane-trace.json)，工作负载摘要见 [ane-trace-workload.txt](t08-batch-text-isolation.ane-trace-workload.txt)，原始工具输出见 [ane-trace-tool.txt](t08-batch-text-isolation.ane-trace-tool.txt)。
- 硬件计数口径说明：`ane_trace` 是本机系统级 IOReport 通道，测试主机与并行 worktree 可能同时存在其他 ANE/系统活动，空闲窗口也不是完全静止的系统；因此不把系统级计数差额单独当作本进程独占算力证明。进程归属以 IOKit `IOUserClientCreator=pid 17473, ghost-ane-embed`、Core ML compute plan 与实际请求结果共同佐证。

## 复现命令与测试结果

```bash
# 1) 仓库外构建目录（不污染 worktree），路径与缓存按实际环境替换
cmake -S . -B /tmp/ghostane-t08-build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DGHOSTANE_GEMMA_COREML_DIR=/path/to/junmo-k-embeddinggemma-2-ane
cmake --build /tmp/ghostane-t08-build --target ghost-ane-embed batch_text_blackbox_tests embedding_http_tests embedding_blackbox_tests -j8
mkdir -p /tmp/ghostane-t08-home/Library/Caches /tmp/ghostane-t08-tmp
# 预热缓存可只读复用或克隆到独立临时目录（本证据使用 cp -cR 克隆到 /tmp/ghostane-t08-cache）
# 2) 本工单纯单元测试
/tmp/ghostane-t08-build/embedding_http_tests
# 3) 本工单真实进程批量黑盒 + 逐项证据输出
env HOME=/tmp/ghostane-t08-home CFFIXED_USER_HOME=/tmp/ghostane-t08-home TMPDIR=/tmp/ghostane-t08-tmp \
  GHOSTANE_TEST_HOME=/tmp/ghostane-t08-home GHOSTANE_TEST_CACHE_DIR=/tmp/ghostane-t08-cache \
  /tmp/ghostane-t08-build/batch_text_blackbox_tests /tmp/ghostane-t08-build/ghost-ane-embed \
  /path/to/junmo-k-embeddinggemma-2-ane \
  tools/gemma_embedding_reference/references/google-embeddinggemma-2 \
  --evidence docs/evidence/t08-batch-text-isolation.json \
  --service-log docs/evidence/t08-batch-text-isolation.service.log \
  --metrics-before docs/evidence/t08-batch-text-isolation.metrics-before.prom \
  --metrics-after docs/evidence/t08-batch-text-isolation.metrics-after.prom \
  > docs/evidence/t08-batch-text-isolation.blackbox-tests.txt
# 4) 关注单元的回归与快速核心测试
env HOME=/tmp/ghostane-t08-home CFFIXED_USER_HOME=/tmp/ghostane-t08-home TMPDIR=/tmp/ghostane-t08-tmp \
  ctest --test-dir /tmp/ghostane-t08-build --output-on-failure \
  -R '^(embedding_http|gemma_vision|model_metadata|ane_quant|metrics|http_auth|http_timeout|gemma_cache|gemma_tokenizer_json|gemma_converter|blackbox)$'
# 5) 既有 EmbeddingGemma 2 真实进程回归（T03/T06/T34 等）
env HOME=/tmp/ghostane-t08-home CFFIXED_USER_HOME=/tmp/ghostane-t08-home TMPDIR=/tmp/ghostane-t08-tmp \
  GHOSTANE_TEST_HOME=/tmp/ghostane-t08-home GHOSTANE_TEST_CACHE_DIR=/tmp/ghostane-t08-cache \
  /tmp/ghostane-t08-build/embedding_blackbox_tests /tmp/ghostane-t08-build/ghost-ane-embed \
  /path/to/junmo-k-embeddinggemma-2-ane tools/gemma_embedding_reference/references/google-embeddinggemma-2
# 6) 外部硬件观测见上文；ane_trace 用法：
# /tmp/ghostane-t08-build/ane_trace --interval 50 --idle-ms 1200 \
#   --output docs/evidence/t08-batch-text-isolation.ane-trace.json -- <批量工作负载脚本>
```

实际运行结果（全部在本 worktree 最终代码上执行，退出码 0）：

| 命令/套件 | 结果 | 原始输出 |
| --- | --- | --- |
| `embedding_http_tests` | 158 checks，0 failures | [t08-batch-text-isolation.unit-tests.txt](t08-batch-text-isolation.unit-tests.txt) |
| `batch_text_blackbox_tests`（真实进程） | 53 checks，0 failures；服务 SIGTERM 退出码 0 | [t08-batch-text-isolation.blackbox-tests.txt](t08-batch-text-isolation.blackbox-tests.txt) |
| `ctest` 11 个快速单元/核心套件（blackbox、embedding_http、http_timeout、model_metadata、metrics、gemma_tokenizer_json、gemma_converter、gemma_vision、gemma_cache、http_auth、ane_quant） | 11/11 passed，5.58 s | [t08-batch-text-isolation.ctest.txt](t08-batch-text-isolation.ctest.txt) |
| `embedding_blackbox_tests`（既有真实进程回归） | 459 checks，0 failures；3 次服务启动/SIGTERM 退出码 0（通过日志采集于 `2026-12-18T20:44:24Z`，T08 核心/测试改动之后） | [t08-batch-text-isolation.embedding-blackbox-regression.txt](t08-batch-text-isolation.embedding-blackbox-regression.txt) |

复测注意（未由 T08 引入、未在本工单修复）：在 `2026-12-18T20:53Z` 左右重复执行上述既有回归时，主机上其他 worktree 正并行运行 `gemma_long_text_blackbox_tests` 与 `pooling_blackbox_tests`；`MLComputePlan` 在多次启动中返回 `compute plan: function=embed_64 ops=7551; unassigned ops=7551 weight=0.000000`（没有 `neural_engine` 条目），触发现有 `embedding_blackbox_tests.cpp` 的 `startup log records the Core ML compute plan with neural_engine preference` 断言失败（459 checks, 1 failure）。该检查与本工单改动无关，T08 批量黑盒自身在同期仍 51–53 checks、0 failures；原始现场保存在 [unassigned-plan 观测日志](t08-batch-text-isolation.embedding-blackbox-regression.unassigned-plan-observation.txt)。全量回归时如仍在并发负载下观察到该现象，需由 lead 按既有 Core ML compute plan 观测口径处理。

## 产物索引

- 机器可读逐项证据：[t08-batch-text-isolation.json](t08-batch-text-isolation.json)（SHA-256 `e67947eca24926facc0b5b797470e0833b8b80251169c0ad9ee335a7d369fe97`；含 environment、reference、service/props、single_baselines_768、每个 case 的 input/expected/actual/verdict、performance、memory_observation）。
- 原始服务日志：[t08-batch-text-isolation.service.log](t08-batch-text-isolation.service.log)。
- Metrics 原始抓取：[before](t08-batch-text-isolation.metrics-before.prom)、[after](t08-batch-text-isolation.metrics-after.prom)。
- 额外复测现场：[unassigned-plan 观测日志](t08-batch-text-isolation.embedding-blackbox-regression.unassigned-plan-observation.txt)（说明见上）。
- 硬件观测：[ane-trace.json](t08-batch-text-isolation.ane-trace.json)（SHA-256 `fcd31e1f33630f8650d2fbff5775d28ab3db7da41d232e352c214994d95e863b`）、[ane-ioreg-H1xANELoadBalancer.txt](t08-batch-text-isolation.ane-ioreg-H1xANELoadBalancer.txt)、[ane-ioreg-H11ANEIn.txt](t08-batch-text-isolation.ane-ioreg-H11ANEIn.txt)、[ane-trace-workload.txt](t08-batch-text-isolation.ane-trace-workload.txt)。
- 测试原始输出：[blackbox](t08-batch-text-isolation.blackbox-tests.txt)、[unit](t08-batch-text-isolation.unit-tests.txt)、[ctest](t08-batch-text-isolation.ctest.txt)、[embedding regression](t08-batch-text-isolation.embedding-blackbox-regression.txt)。

## 范围与未决边界

- 本工单仅开放 EmbeddingGemma 2 的字符串数组文本批量；WeMM 字符串数组批量仍由能力开关拒绝（留给 T25c）；`messages`、交错多媒体、超长桶、截断开关等原有边界未改动。
- 实现为请求级批量：每个样本独立调用既有 `embed_raw_text`，保序、无跨项状态污染，不修改 Core ML 模型图或把多样本拼入同一 attention 序列；因此实测提升来自 HTTP 请求合并与逐项调用路径，不宣称模型内拼批算力加速。
- 性能/内存数据是当前 M5 Pro 主机单轮顺序客户端观测（含并发主机噪声），用于同条件基线记录；不宣称绝对上限、不替代后续 T55 汇总或跨型号验收。
- 源模型目录、只读缓存模板与其他 worktree 未修改；本 worktree 未执行 `git add/commit/push` 或切分支。
