# T09a 并发隔离与 `-np/--parallel` 真实服务证据

- **工单**：Ghost233/GhostAneEmbed#10 · [T09a] 并发隔离（父项 Home Repo #13；对应用户故事 18、20）。
- **工作树 / 分支 / 基准 HEAD**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t09a-concurrency-isolation` · `issue/10-t09a-concurrency-isolation` · 基准 `cc7cb653a318784c1cf47a90b8b6eb104b0918c35c414a24e8832cd72a715e99`（cc7cb65）。
- **结论**：真实引擎进程黑盒 **76 checks / 0 failures（PASS）**；新增并发单元测试 **81 checks / 0 failures**；T09a 相关快速 CTest **7/7 通过**（8.59 s）；T09b 真实服务超时回归 **24 checks / 0 failures**；T11 指标黑盒回归 **33 checks / 0 failures**。所有并发响应与串行基线逐项比对一致，无串线、无状态串扰。
- **生成时间（UTC） / 运行时**：2026-12-18T21:09:55Z · Darwin 27.2.0 arm64 · ghost-ane-embed 0.1.0。
- **被测二进制**：`build/ghost-ane-embed`，SHA-256 `62dbf5b0423629ed31cd1d95a9d29e1423708353cc60874e5b1269bbf6beab4a`（见 [binary-sha256](t09a-concurrency-isolation.binary-sha256.txt)、[env](t09a-concurrency-isolation.env.txt)、[otool-L](t09a-concurrency-isolation.otool-L.txt)）；仅链接系统框架/库，无 Python 运行时依赖。
- **机器可读证据**：[t09a-concurrency-isolation.json](t09a-concurrency-isolation.json)（`format=ghostane-t09a-concurrency-isolation-evidence/1`，58 条结构化记录 + 阶段/指标摘要；76 checks 含 18 条逐项断言）。原始 stdout 与日志见「产物与证据文件」。

## 输入、配置、实际档位与输出

| 项目 | 实际值 |
| --- | --- |
| 只读模型源目录 | `/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane` |
| 只读预热编译缓存（`--cache-dir`，源与缓存只读复用） | `/Volumes/外挂/cache/ghostane-wave5-main-cache` |
| 图像夹具 | `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t09a-concurrency-isolation/tools/gemma_vision_reference/images/vision_gradient_96x96.png`（96×96 PNG；单图/图文用例） |
| 隔离 HOME / CFFIXED_USER_HOME / TMPDIR | `/tmp/ghostane-t09a-home` / `/tmp/ghostane-t09a-tmp`（子进程环境继承重定向） |
| 并行服务启动参数 | `-np 2 --metrics -to 1`（另含 `-m`、`--host 127.0.0.1`、临时 `--port`、`--cache-dir`）；串行基线仅省略 `-np 2`，其余相同 |
| 就绪轨迹 | 串行 ready_ms=8525，观测 loading 503=true；并行 ready_ms=8281，观测 loading 503=true；启动日志均含 `parallelism=1/2` |
| 实际模型 / 模态 | `embeddinggemma-2` / `["text","image"]`（真实加载文本塔；视觉塔首个图片请求懒加载） |
| requested_quant / profile / effective_profile | `original` / `fp16` / `fp16` |
| compute_units | `cpuAndNeuralEngine` |
| source_dtype / weight_conversion | `fp16-mlprogram+bf16-embedding-table` / `source-fp16-passthrough-no-requantization` |
| normalization / context_length / output_dimensions / MRL | `l2` / `64` / `768` / `[128,256,512,768]` |
| weight_source_sha256 | `e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8` |
| 默认 IndexSignature（768 维） | `0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403` |
| 只读源文件 SHA-256 | 见 [model-source-sha256](t09a-concurrency-isolation.model-source-sha256.txt)（与 T09b 记录的源版本一致，未被修改） |
| 缓存决策 | 服务日志 `coreml cache decision=hit action=load ... compile_calls=0`（文本塔、视觉塔与 embed_512 均命中预热缓存；完整日志见 [串行服务日志](t09a-concurrency-isolation.serial-service.log) 与 [并行服务日志](t09a-concurrency-isolation.parallel-service.log)） |

**口径说明**：本单以真实 `ghost-ane-embed` 进程 CLI/HTTP 为统一入口；并发向量一致性采用「同一只读模型源、同一缓存、同一二进制，串行服务（默认 `-np 1`）逐条基线 vs 并行服务（`-np 2`）并发响应」逐字节与数值对照。独立官方 PyTorch 参考向量与 ANE 硬件跟踪不是 T09a 新增结论：沿用 T03/T06/T34 既有工单（官方参考余弦 ≥0.999、主图实际 `cpuAndNeuralEngine` 与 IOKit/硬件跟踪证据）；本单未改动计算图、权重解码、量化档位、输出维度或媒体格式。

## 设计摘要（行为如何实现）

- **CLI**：`-np` / `--parallel` 等价，接受整数 `1-64`，默认 `1`；仅服务模式可用。`0`、负数、非整数、越界、溢出、缺值、空值、重复传参及 `--self-check` / `--chunk-state-check` 下使用均以退出码 2 报用法错误；`--help` 同步列明语义。
- **HTTP I/O 与分发**（src/http_server.{h,cpp}）：每个已接受连接由有界 I/O 连接线程（内部上限 256）读取并解析，沿用 T09b 非阻塞 socket + `poll()` 绝对截止时间（读头/体共享 accept 起算截止；写响应单独起算）；超过上限的新连接直接关闭并记日志。完整解析的 `POST /v1/embeddings` 推入进程内请求队列，由 `-np` 个分发工作线程之一取出、执行处理器并写出响应；`HttpServerHooks::request_enqueued/request_dequeued` 在真实 push/pop 路径上触发（队列锁内有序调用），直接接入 T11 `MetricsRegistry`。默认 `-np 1` 只有一个分发工作线程，保持 T09b 的串行处理器与慢写后恢复行为。
- **控制面直通**：`/health`、`/props`、`/v1/models`、`/tokenize`、`/detokenize`、`/metrics` 与未知路由不进入推理队列，直接在连接的 I/O 线程执行并写出。因此慢读连接不占分发工作线程，推理 lane 饱和时健康/属性/指标仍即时响应，且这些请求不会虚增 `queue_depth`。`/metrics` 抓取自身不计入请求计数与 in-flight。
- **线程安全保护**：Gemma `embed_512` 首次图片请求的懒加载由 `embed512_mutex` 保护（并发首个图片请求只加载一次，共享模型但每请求使用独立 MLMultiArray/输入输出缓冲）；视觉塔 `encode_image` 由既有互斥串行保护；WeMM 共享状态 ANE kernels 在 `embed_raw_text` 入口由 `inference_mutex` 串行保护，防跨 lane 激活/计时串扰。tokenizer、metadata、readiness、metrics 与鉴权中间件均为只读/互斥安全访问。
- **隔离指标语义**：`ghostane_requests_in_flight` 统计当前在任一 HTTP 处理器中执行的已分发请求（阻塞 embeddings 在分发 worker；轻量控制端点在连接线程直接执行）；`ghostane_request_queue_depth` 只统计已完整解析、进入队列等待 `-np` 分发 worker 的 `POST /v1/embeddings`（不包含仍在发送头/体的连接、OS listen backlog、直通控制端点或 /metrics 抓取）。

## CLI 逐项输入 / 预期 / 实际

| 用例 | 输入参数 | 预期 | 实际（退出码 / 诊断） | 结果 |
| --- | --- | --- | --- | --- |
| cli-help | `--help` | exit 0；help 含 -np/--parallel、default: 1、1-64、exit code 2 | exit 0；help_bytes=19786 | PASS |
| cli-np-zero | `-np 0` | exit 2；输出含 invalid value for '--parallel'、1-64 | exit 2；ghost-ane-embed: invalid value for '--parallel': '0' (expected integer 1-64) | PASS |
| cli-parallel-above-range | `--parallel 65` | exit 2；输出含 invalid value for '--parallel'、1-64 | exit 2；ghost-ane-embed: invalid value for '--parallel': '65' (expected integer 1-64) | PASS |
| cli-parallel-text | `--parallel abc` | exit 2；输出含 invalid value for '--parallel'、1-64 | exit 2；ghost-ane-embed: invalid value for '--parallel': 'abc' (expected integer 1-64) | PASS |
| cli-parallel-fractional | `--parallel 1.5` | exit 2；输出含 invalid value for '--parallel'、1-64 | exit 2；ghost-ane-embed: invalid value for '--parallel': '1.5' (expected integer 1-64) | PASS |
| cli-np-missing-value | `-np` | exit 2；输出含 requires a value | exit 2；ghost-ane-embed: option '-np' requires a value | PASS |
| cli-parallel-duplicate | `-np 2 --parallel 3` | exit 2；输出含 cannot be given more than once | exit 2；ghost-ane-embed: option '--parallel' cannot be given more than once | PASS |

`--help` 全文见 [t09a-concurrency-isolation.help.txt](t09a-concurrency-isolation.help.txt)；单元测试另覆盖边界 1/64、空值、`--parallel 1.5`、`1x`、`2x`、溢出、`--parallel`/`-np` 两种拼写、与 `-to`/`--port`/`--metrics` 组合、服务模式外拒绝等，共 81 checks。

## 串行基线（默认并行度 1）

| 用例 | 请求 JSON | 预期 | 实际 | 结果 |
| --- | --- | --- | --- | --- |
| serial-text-hello-world | `{"input":"hello world"}` | 200；768 维有限；L2≈1；prompt=total>0 | status=200；dim=768；finite=true；L2=0.99999999478；tokens=4/4；elapsed_ms=9 | PASS |
| serial-text-fox | `{"input":"The quick brown fox jumps over the lazy dog."}` | 200；768 维有限；L2≈1；prompt=total>0 | status=200；dim=768；finite=true；L2=0.99999999991；tokens=12/12；elapsed_ms=5 | PASS |
| serial-text-unicode | `{"input":"并发隔离 · 嵌入向量"}` | 200；768 维有限；L2≈1；prompt=total>0 | status=200；dim=768；finite=true；L2=0.999999999407；tokens=8/8；elapsed_ms=5 | PASS |
| serial-mrl-128 | `{"input":"hello world","dimensions":128}` | 200；128 维有限；L2≈1；prompt=total>0 | status=200；dim=128；finite=true；L2=0.99999999156；tokens=4/4；elapsed_ms=4 | PASS |
| serial-mrl-256 | `{"input":"retrieval dimension isolation","dimensions":256}` | 200；256 维有限；L2≈1；prompt=total>0 | status=200；dim=256；finite=true；L2=1.00000000338；tokens=7/7；elapsed_ms=4 | PASS |
| serial-mrl-512 | `{"input":"alpha beta gamma delta","dimensions":512}` | 200；512 维有限；L2≈1；prompt=total>0 | status=200；dim=512；finite=true；L2=1.00000000484；tokens=6/6；elapsed_ms=4 | PASS |
| serial-image-gradient-a | `{"input":{"image":"/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t09a-concurrency-isolation/tools/gemma_vision_reference/images/vision_gradient_96x96.png","text":"a small gradient"}}` | 200；768 维有限；L2≈1；prompt=total>0 | status=200；dim=768；finite=true；L2=1.00000000095；tokens=264/264；elapsed_ms=7189 | PASS |
| serial-image-gradient-b | `{"input":{"image":"/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t09a-concurrency-isolation/tools/gemma_vision_reference/images/vision_gradient_96x96.png","text":"a bright color gradient"}}` | 200；768 维有限；L2≈1；prompt=total>0 | status=200；dim=768；finite=true；L2=0.999999999549；tokens=265/265；elapsed_ms=435 | PASS |

串行基线控制端点均 200；响应原文保存在 JSON `baseline_health` / `baseline_props` / `baseline_models` / `baseline_tokenize` / `baseline_detokenize`，并分别写入 [props](t09a-concurrency-isolation.props.json)、[health](t09a-concurrency-isolation.health.json)。`/props` 记录实际档位与设备分工：`profile=fp16`、`effective_profile=fp16`、`compute_units=cpuAndNeuralEngine`；本例主图沿用 T03/T34 的 ANE/IOKit 跟踪，不在本单新增硬件采集。

串行拒绝基线（逐项应保留同一 400 诊断，后续无静默回退）：

| 用例 | 请求 JSON | 预期 | 实际响应体 | 结果 |
| --- | --- | --- | --- | --- |
| serial-reject-unknown-field | `{"input":"hello world","bogus":true}` | 400；含 `unknown field 'bogus'` | status=400；`{"error":"unknown field 'bogus'"}` | PASS |
| serial-reject-model-mismatch | `{"input":"hello world","model":"another-model"}` | 400；含 `only serves model` | status=400；`{"error":"model 'another-model' is not served by this instance; this instance only serves model 'embeddinggemma-2'; each process binds one model at startup and never hot-switches models"}` | PASS |
| serial-reject-remote-image | `{"input":{"image":"https://example.invalid/never-downloaded.png","text":"remote"}}` | 400；含 `remote image URL is not supported` | status=400；`{"error":"remote image URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local image file path or data:image/...;base64,... URI"}` | PASS |

## 并行服务（`-np 2 --metrics -to 1`）逐项与串行对照

启动日志确认 `parallelism=2`；就绪基线 `/metrics` 返回 `in_flight=0`、`queue_depth=0`。以下并发成功响应全部与对应串行基线**响应体逐字节相等**，数值最大绝对差 `max_abs_diff=0`（含 768 维默认、128/256/512 MRL 与 264/265 token 的图文输入）。

### 并发嵌入响应（22 个成功响应：18 混合文本/MRL + 2 峰值图片 + 1 排队文本 + 1 超时恢复）

| 用例 ID | 基线用例 | 输入请求 JSON | 预期 | 实际 | 结果 |
| --- | --- | --- | --- | --- | --- |
| text-hello-world-concurrent-1 | text-hello-world | `{"input":"hello world"}` | 200；响应体与串行基线逐字节相等；768 维 | status=200；body_equal=true；max_abs_diff=0；elapsed_ms=951 | PASS |
| text-hello-world-concurrent-2 | text-hello-world | `{"input":"hello world"}` | 200；响应体与串行基线逐字节相等；768 维 | status=200；body_equal=true；max_abs_diff=0；elapsed_ms=948 | PASS |
| text-hello-world-concurrent-3 | text-hello-world | `{"input":"hello world"}` | 200；响应体与串行基线逐字节相等；768 维 | status=200；body_equal=true；max_abs_diff=0；elapsed_ms=1386 | PASS |
| text-fox-concurrent-1 | text-fox | `{"input":"The quick brown fox jumps over the lazy dog."}` | 200；响应体与串行基线逐字节相等；768 维 | status=200；body_equal=true；max_abs_diff=0；elapsed_ms=64 | PASS |
| text-fox-concurrent-2 | text-fox | `{"input":"The quick brown fox jumps over the lazy dog."}` | 200；响应体与串行基线逐字节相等；768 维 | status=200；body_equal=true；max_abs_diff=0；elapsed_ms=75 | PASS |
| text-fox-concurrent-3 | text-fox | `{"input":"The quick brown fox jumps over the lazy dog."}` | 200；响应体与串行基线逐字节相等；768 维 | status=200；body_equal=true；max_abs_diff=0；elapsed_ms=514 | PASS |
| text-unicode-concurrent-1 | text-unicode | `{"input":"并发隔离 · 嵌入向量"}` | 200；响应体与串行基线逐字节相等；768 维 | status=200；body_equal=true；max_abs_diff=0；elapsed_ms=68 | PASS |
| text-unicode-concurrent-2 | text-unicode | `{"input":"并发隔离 · 嵌入向量"}` | 200；响应体与串行基线逐字节相等；768 维 | status=200；body_equal=true；max_abs_diff=0；elapsed_ms=2137 | PASS |
| text-unicode-concurrent-3 | text-unicode | `{"input":"并发隔离 · 嵌入向量"}` | 200；响应体与串行基线逐字节相等；768 维 | status=200；body_equal=true；max_abs_diff=0；elapsed_ms=71 | PASS |
| mrl-128-concurrent-1 | mrl-128 | `{"input":"hello world","dimensions":128}` | 200；响应体与串行基线逐字节相等；128 维 | status=200；body_equal=true；max_abs_diff=0；elapsed_ms=517 | PASS |
| mrl-128-concurrent-2 | mrl-128 | `{"input":"hello world","dimensions":128}` | 200；响应体与串行基线逐字节相等；128 维 | status=200；body_equal=true；max_abs_diff=0；elapsed_ms=1393 | PASS |
| mrl-128-concurrent-3 | mrl-128 | `{"input":"hello world","dimensions":128}` | 200；响应体与串行基线逐字节相等；128 维 | status=200；body_equal=true；max_abs_diff=0；elapsed_ms=2133 | PASS |
| mrl-256-concurrent-1 | mrl-256 | `{"input":"retrieval dimension isolation","dimensions":256}` | 200；响应体与串行基线逐字节相等；256 维 | status=200；body_equal=true；max_abs_diff=0；elapsed_ms=2863 | PASS |
| mrl-256-concurrent-2 | mrl-256 | `{"input":"retrieval dimension isolation","dimensions":256}` | 200；响应体与串行基线逐字节相等；256 维 | status=200；body_equal=true；max_abs_diff=0；elapsed_ms=78 | PASS |
| mrl-256-concurrent-3 | mrl-256 | `{"input":"retrieval dimension isolation","dimensions":256}` | 200；响应体与串行基线逐字节相等；256 维 | status=200；body_equal=true；max_abs_diff=0；elapsed_ms=60 | PASS |
| mrl-512-concurrent-1 | mrl-512 | `{"input":"alpha beta gamma delta","dimensions":512}` | 200；响应体与串行基线逐字节相等；512 维 | status=200；body_equal=true；max_abs_diff=0；elapsed_ms=1389 | PASS |
| mrl-512-concurrent-2 | mrl-512 | `{"input":"alpha beta gamma delta","dimensions":512}` | 200；响应体与串行基线逐字节相等；512 维 | status=200；body_equal=true；max_abs_diff=0；elapsed_ms=1383 | PASS |
| mrl-512-concurrent-3 | mrl-512 | `{"input":"alpha beta gamma delta","dimensions":512}` | 200；响应体与串行基线逐字节相等；512 维 | status=200；body_equal=true；max_abs_diff=0；elapsed_ms=1396 | PASS |
| peak-image-a | image-gradient-a | `{"input":{"image":"/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t09a-concurrency-isolation/tools/gemma_vision_reference/images/vision_gradient_96x96.png","text":"a small gradient"}}` | 200；响应体与串行基线逐字节相等；768 维 | status=200；body_equal=true；max_abs_diff=0；elapsed_ms=5164 | PASS |
| peak-image-b | image-gradient-b | `{"input":{"image":"/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t09a-concurrency-isolation/tools/gemma_vision_reference/images/vision_gradient_96x96.png","text":"a bright color gradient"}}` | 200；响应体与串行基线逐字节相等；768 维 | status=200；body_equal=true；max_abs_diff=0；elapsed_ms=5191 | PASS |
| peak-queued-text | text-hello-world | `{"input":"hello world"}` | 200；响应体与串行基线逐字节相等；768 维 | status=200；body_equal=true；max_abs_diff=0；elapsed_ms=5068 | PASS |
| timeout-recovery-embedding |  | `{"input":"hello world"}` | 200；响应体与串行基线逐字节相等；undefined 维 | status=200；body_equal=true；elapsed_ms=4 | PASS |

说明：混合阶段 34 个请求由同一时刻 go 信号同时发出：18 个文本/MRL 嵌入（6 用例 × 3 轮）、6 个嵌入 400 拒绝（3 类 × 2 轮）、10 个控制端点（各 2 次）；峰值阶段另发 2 个图片嵌入使两个 lane 同时阻塞、再发 1 个文本嵌入排队；超时阶段在 2 个慢读连接挂起时先测 health/props，待其按 1s 截止关闭后再发 1 个恢复嵌入。全部 22 个成功响应与串行基线逐字节相同；无任一响应匹配到别的输入基线。

### 并发控制端点与拒绝响应

| 用例 ID | 输入 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- | --- |
| control-health-1 | GET `/health` | 200；响应体与串行基线逐字节相等 | status=200；body_equal=true；elapsed_ms=1 | PASS |
| control-health-2 | GET `/health` | 200；响应体与串行基线逐字节相等 | status=200；body_equal=true；elapsed_ms=1 | PASS |
| control-props-1 | GET `/props` | 200；响应体与串行基线逐字节相等 | status=200；body_equal=true；elapsed_ms=1 | PASS |
| control-props-2 | GET `/props` | 200；响应体与串行基线逐字节相等 | status=200；body_equal=true；elapsed_ms=1 | PASS |
| control-models-1 | GET `/v1/models` | 200；响应体与串行基线逐字节相等 | status=200；body_equal=true；elapsed_ms=1 | PASS |
| control-models-2 | GET `/v1/models` | 200；响应体与串行基线逐字节相等 | status=200；body_equal=true；elapsed_ms=1 | PASS |
| control-tokenize-1 | POST `/tokenize`；body=`{"content":"hello world","add_special":true,"parse_special":true}` | 200；响应体与串行基线逐字节相等 | status=200；body_equal=true；elapsed_ms=1 | PASS |
| control-tokenize-2 | POST `/tokenize`；body=`{"content":"hello world","add_special":true,"parse_special":true}` | 200；响应体与串行基线逐字节相等 | status=200；body_equal=true；elapsed_ms=1 | PASS |
| control-detokenize-1 | POST `/detokenize`；body=`{"tokens":[2,23391,1902,1],"skip_special_tokens":true}` | 200；响应体与串行基线逐字节相等 | status=200；body_equal=true；elapsed_ms=1 | PASS |
| control-detokenize-2 | POST `/detokenize`；body=`{"tokens":[2,23391,1902,1],"skip_special_tokens":true}` | 200；响应体与串行基线逐字节相等 | status=200；body_equal=true；elapsed_ms=1 | PASS |
| reject-unknown-field-concurrent-1 | `{"input":"hello world","bogus":true}` | 400；响应体与串行拒绝基线逐字节相等 | status=400；body_equal=true；{"error":"unknown field 'bogus'"} | PASS |
| reject-unknown-field-concurrent-2 | `{"input":"hello world","bogus":true}` | 400；响应体与串行拒绝基线逐字节相等 | status=400；body_equal=true；{"error":"unknown field 'bogus'"} | PASS |
| reject-model-mismatch-concurrent-1 | `{"input":"hello world","model":"another-model"}` | 400；响应体与串行拒绝基线逐字节相等 | status=400；body_equal=true；{"error":"model 'another-model' is not served by this instance; this instance only serves model 'embeddinggemma-2'; each process binds one model at startup and never hot-switches models"} | PASS |
| reject-model-mismatch-concurrent-2 | `{"input":"hello world","model":"another-model"}` | 400；响应体与串行拒绝基线逐字节相等 | status=400；body_equal=true；{"error":"model 'another-model' is not served by this instance; this instance only serves model 'embeddinggemma-2'; each process binds one model at startup and never hot-switches models"} | PASS |
| reject-remote-image-concurrent-1 | `{"input":{"image":"https://example.invalid/never-downloaded.png","text":"remote"}}` | 400；响应体与串行拒绝基线逐字节相等 | status=400；body_equal=true；{"error":"remote image URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local image file path or data:image/...;base64,... URI"} | PASS |
| reject-remote-image-concurrent-2 | `{"input":{"image":"https://example.invalid/never-downloaded.png","text":"remote"}}` | 400；响应体与串行拒绝基线逐字节相等 | status=400；body_equal=true；{"error":"remote image URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local image file path or data:image/...;base64,... URI"} | PASS |

### 超时协同、慢连接与恢复（与 T09b 协同）

| 用例 | 输入 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- | --- |
| timeout-slow-readers-closed | 2 个慢读连接（A 半截请求头；B 完整头 + `Content-Length: 128` 仅发 14 字节 body），`-to 1` | 均在约 1s 截止主动关闭、无响应字节、不调用业务处理 | a_closed=true，a_elapsed_ms=870，a_received_data=false；b_closed=true，b_elapsed_ms=870，b_received_data=false；日志 closure 计数 request_headers=1、request_body=1 | PASS |
| timeout-health-during-slow | 2 个慢读挂起时 `GET /health` | 200，body 与串行基线相等，不等待 1s 超时 | elapsed_ms=0；body_equal=true；status=200（见原始 stdout） | PASS |
| timeout-props-during-slow | 2 个慢读挂起时 `GET /props` | 200，body 与串行基线相等，不等待 1s 超时 | elapsed_ms=0；body_equal=true；status=200（见原始 stdout） | PASS |
| timeout-recovery-embedding | 慢读关闭后 `POST /v1/embeddings {"input":"hello world"}` | 200，向量/响应体与串行基线相等 | status=200；body_equal=true；elapsed_ms=4 | PASS |

慢读连接位于各自 I/O 连接线程，不占分发 worker；健康与属性直通在推理 lane 未空闲时仍即时完成。慢写仍占用当前分发 worker，并受同一 `-to` 写截止时间约束（T09b 单元/黑盒回归见下）。

### 指标与队列/在途对账（T11 协同）

- 混合阶段：1573 次 `/metrics` 抓取（每 ≈1 ms 轮询），全部 status=200；真实观测 `max_in_flight=2`、`max_queue_depth=20`；非空闲样本 1573 条；首条样本 `in_flight=2, queue_depth=19`。24 个 `POST /v1/embeddings` 请求入队（18 成功 + 6 拒绝），2 个 lane 同时执行，最多观察 20 个等待。
- 峰值阶段（2 个图片嵌入同时执行，1 个文本嵌入等待）：376 次抓取，`max_in_flight=2`、`max_queue_depth=1`，真实捕获 `in_flight=2 且 queue_depth=1` 的样本（`samples=200` 条写入证据 JSON，输出中展示前 6 条命中样本）。两个图片 handler 分别耗时 5164 ms 与 5191 ms，等待文本耗时 5068 ms，说明队列样本来自真实的阻塞 handler 而不是伪造延迟。
- 最终对账（M0 就绪基线 → 全部并发/拒绝/超时/恢复流量后 Mfinal，抓取原文见 [baseline.prom](t09a-concurrency-isolation.metrics-baseline.prom) 与 [final.prom](t09a-concurrency-isolation.metrics-final.prom)）：

| 指标项 | 预期 | 实际 | 结论 |
| --- | --- | --- | --- |
| 就绪基线 M0 in-flight / queue-depth | 0 / 0 | 0 / 0 | 一致；嵌入计数系列尚未创建按 0 计 |
| 混合阶段 34 并发请求（18 嵌入成功 + 6 嵌入拒绝 + 10 控制） | 真实并发；队列非空 | 1573 次抓取；max in_flight=2；max queue_depth=20；非空闲样本 1573 | 与 2 lane 饱和一致（24 个 embeddings 请求入队，2 个活动，最多观察 20 等待） |
| 峰值阶段：2 个图片嵌入占满 2 lane，1 个文本嵌入等待 | 出现 in_flight=2 且 queue_depth=1；不超过 2/1 | 376 次抓取；max in_flight=2；max queue_depth=1；saw(2,1)=true；记录样本 20 条 | 精确命中并保持上界 |
| 慢读期间 /health、/props | 请求立即成功，不等待 1s 超时 | health/props 均 status=200、body 与串行基线相等、elapsed_ms=0（stdout 原始记录） | 慢读连接不占分发工作线程 |
| 最终 in-flight / queue-depth | 0 / 0 | 0 / 0 | 排空后归零 |
| 嵌入 200 / 400 计数增量 | 200 +=22；400 +=6 | delta 200=22；delta 400=6 | 与请求账本一致 |
| 实际编码 prompt/total token 增量 | 660 / 660 | 660 / 660 | 与账本及所有 200 响应 usage 之和一致；400 不增加 |
| 嵌入耗时 histogram _count / +Inf / _sum 增量 | 28 / 28 / >0 | 28 / 28 / 15.3869597 | 22 次 200 + 6 次 400 = 28；sum>0 |

最终账本预期 HTTP 计数：`/detokenize\|POST\|200`=2；`/health\|GET\|200`=3；`/props\|GET\|200`=3；`/tokenize\|POST\|200`=2；`/v1/embeddings\|POST\|200`=22；`/v1/embeddings\|POST\|400`=6；`/v1/models\|GET\|200`=2；与真实响应逐项相加一致。耗时 histogram 覆盖 22 个 200 与 6 个 400（共 28），`/metrics` 抓取不出现于 endpoint 标签；最终 in-flight/queue-depth 为 0。所有成功响应 usage 之和（660/660）与 token counter 增量相等，400 拒绝不增加 prompt/total token。

### 并发首用懒加载隔离

- 并行服务冷启动后，峰值阶段两个图片请求同时首次使用视觉塔与 `embed_512`：并行服务日志中 `gemma vision tower ready: state=lazy-loaded` 出现 **1** 次，`gemma text bucket lazy-loaded: state=loaded` 出现 **1** 次（均只加载一次）；两个图片响应与各自串行基线逐字节相同。对应实现为既有视觉塔互斥 + 新增 `embed512_mutex`。

## 协同回归（同一最终二进制）

- **T09b 超时回归**：`http_timeout_blackbox_tests` **24 checks / 0 failures**（退出码 0），覆盖 CLI `-to`、慢读头/体/滴流、800 KB 慢写截断与每次恢复；默认 `-np 1` 保持原语义。原始输出见 [t09b-regression](t09a-concurrency-isolation.t09b-regression.txt)。T09b 单元测试 `http_timeout_tests` **48 checks / 0 failures**（见 [ctest-quick](t09a-concurrency-isolation.ctest-quick.txt)）。
- **T11 指标回归**：`metrics_blackbox_tests` **33 checks / 0 failures**（退出码 0），覆盖启用/禁用 metrics、真实文本/图文请求计数/token 增量、RSS/footprint 外部对照与 in-flight/queue 最终归零；原始输出见 [t11-regression](t09a-concurrency-isolation.t11-regression.txt)。T11 单元测试 `metrics_tests` **136 checks / 0 failures**（见 [ctest-quick](t09a-concurrency-isolation.ctest-quick.txt)）。

## 复现命令与实际退出码

    cd /Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t09a-concurrency-isolation
    cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_OBJCXX_COMPILER_LAUNCHER=ccache \
      -DGHOSTANE_GEMMA_COREML_DIR=/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane \
      -DGHOSTANE_TIMEOUT_TEST_CACHE_DIR=/Volumes/外挂/cache/ghostane-wave5-main-cache
    cmake --build build -j 8 --target ghost-ane-embed concurrency_tests concurrency_blackbox_tests \
      http_timeout_tests http_timeout_blackbox_tests metrics_tests metrics_blackbox_tests embedding_http_tests \
      http_auth_tests model_metadata_tests blackbox_tests health_fixture

    # 1) 纯单元：并发契约 + loopback 线程池 + 既有 HTTP/CLI 回归
    HOME=/tmp/ghostane-t09a-home CFFIXED_USER_HOME=/tmp/ghostane-t09a-home TMPDIR=/tmp/ghostane-t09a-tmp \
      ./build/concurrency_tests > docs/evidence/t09a-concurrency-isolation.unit-tests.txt 2>&1   # exit 0; 81 checks, 0 failures
    ctest --test-dir build -R '^(concurrency|http_timeout|metrics|embedding_http|http_auth|model_metadata|blackbox)$' \
      --output-on-failure > docs/evidence/t09a-concurrency-isolation.ctest-quick.txt 2>&1      # exit 0; 7/7 passed

    # 2) 真实进程并发黑盒（模型/缓存/隔离目录均由参数或环境注入，源码与 CMake 不含本机默认路径）
    HOME=/tmp/ghostane-t09a-home CFFIXED_USER_HOME=/tmp/ghostane-t09a-home TMPDIR=/tmp/ghostane-t09a-tmp \
    GHOSTANE_TEST_HOME=/tmp/ghostane-t09a-home GHOSTANE_TEST_READY_TIMEOUT_MS=600000 \
      ./build/concurrency_blackbox_tests ./build/ghost-ane-embed \
        /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane \
        /Volumes/外挂/cache/ghostane-wave5-main-cache \
        "$PWD/tools/gemma_vision_reference/images" \
        --evidence "$PWD/docs/evidence/t09a-concurrency-isolation.json" \
        --evidence-dir "$PWD/docs/evidence" \
        > docs/evidence/t09a-concurrency-isolation.blackbox-tests.txt 2>&1               # exit 0; 76 checks, 0 failures

    # 3) 相关历史回归（同一最终二进制）
    HOME=/tmp/ghostane-t09a-home CFFIXED_USER_HOME=/tmp/ghostane-t09a-home TMPDIR=/tmp/ghostane-t09a-tmp \
    GHOSTANE_TEST_CACHE_DIR=/Volumes/外挂/cache/ghostane-wave5-main-cache GHOSTANE_TEST_HOME=/tmp/ghostane-t09a-home \
      ./build/http_timeout_blackbox_tests ./build/ghost-ane-embed \
        /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane \
        /Volumes/外挂/cache/ghostane-wave5-main-cache \
        > docs/evidence/t09a-concurrency-isolation.t09b-regression.txt 2>&1             # exit 0; 24 checks, 0 failures
    HOME=/tmp/ghostane-t09a-home CFFIXED_USER_HOME=/tmp/ghostane-t09a-home TMPDIR=/tmp/ghostane-t09a-tmp \
    GHOSTANE_TEST_CACHE_DIR=/Volumes/外挂/cache/ghostane-wave5-main-cache GHOSTANE_TEST_HOME=/tmp/ghostane-t09a-home \
      ./build/metrics_blackbox_tests ./build/ghost-ane-embed \
        /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane \
        "$PWD/tools/gemma_vision_reference/images" \
        > docs/evidence/t09a-concurrency-isolation.t11-regression.txt 2>&1              # exit 0; 33 checks, 0 failures

说明：模型源目录只读，预热缓存按命中只读复用（未改写）；HOME/CFFIXED_USER_HOME/TMPDIR 均指向 `/tmp/ghostane-t09a-*` 隔离临时目录；未写入主 checkout 或其他 worktree。

## 产物与证据文件

- 源码：`src/cli.h`、`src/cli.cpp`（`-np/--parallel` 解析/校验/帮助）；`src/http_server.h`、`src/http_server.cpp`（I/O 连接线程、有界连接数、真实分发队列/worker、直通控制路径、超时保持）；`src/main.cpp`（hooks、直通谓词、启动日志 parallelism）；`src/metrics.h`、`src/metrics.cpp`（队列/在途真实语义与 HELP）；`src/gemma_embedding.mm`（`embed512_mutex` 懒加载保护）；`src/wemm_embedding.cpp`（`inference_mutex` 串行保护）；`CMakeLists.txt`（concurrency/concurrency_blackbox 测试目标）。
- 测试：`tests/concurrency_tests.cpp`（81 checks：CLI、并行 handler 真重叠、默认并行度 1 串行、真实队列/在途对账、控制直通不虚增队列、慢读不阻塞 health、慢写只占一 lane、24 并发响应不串线、并行退出）；`tests/concurrency_blackbox_tests.cpp`（真实进程 76 checks / 0 failures，含 58 条结构化记录与阶段/指标摘要）。
- 证据：[t09a-concurrency-isolation.json](t09a-concurrency-isolation.json)、[blackbox stdout](t09a-concurrency-isolation.blackbox-tests.txt)、[unit tests](t09a-concurrency-isolation.unit-tests.txt)、[ctest quick](t09a-concurrency-isolation.ctest-quick.txt)、[help](t09a-concurrency-isolation.help.txt)、[version](t09a-concurrency-isolation.version.txt)、[env](t09a-concurrency-isolation.env.txt)、[binary sha256](t09a-concurrency-isolation.binary-sha256.txt)、[otool-L](t09a-concurrency-isolation.otool-L.txt)、[model source sha256](t09a-concurrency-isolation.model-source-sha256.txt)、[serial log](t09a-concurrency-isolation.serial-service.log)、[parallel log](t09a-concurrency-isolation.parallel-service.log)、[M0 prom](t09a-concurrency-isolation.metrics-baseline.prom)、[Mfinal prom](t09a-concurrency-isolation.metrics-final.prom)、[props](t09a-concurrency-isolation.props.json)、[health](t09a-concurrency-isolation.health.json)、[T09b regression](t09a-concurrency-isolation.t09b-regression.txt)、[T11 regression](t09a-concurrency-isolation.t11-regression.txt)。

## 未决与边界

- **真实并发与内核调度**：`-np 2` 下两个图片 handler 同时处于执行态并分别完成（峰值观测 in_flight=2、queue_depth=1），文本/MRL 并发响应逐字节一致；Core ML 内部可能对部分预测调用做串行调度，本单不宣称线性加速比或新的性能档位。本单覆盖请求/状态隔离、队列/在途准确上报与超时协同，优化前后吞吐/分位延迟对比不在验收范围。
- **WeMM 引擎**：WeMM 共享有状态 ANE kernels/scratch 在当前实现中通过 `inference_mutex` 串行保护；`-np > 1` 仍可同时读取连接与直通控制端点，但 WeMM 计算段一次只执行一个嵌入请求，结果不串线。若后续将 WeMM kernel scratch 改为每请求独立，可另行放开并行度并补同条件性能/精度证据。
- **硬件与官方精度跟踪**：本单未新增 IOKit/ANE 跟踪或官方 PyTorch 对照采集；沿用只读源与会话前既有 T03/T06/T34 的 ANE 设备、精度与索引签名证据；本单新增的是并发隔离与真实进程 HTTP/队列证据。
- **资源边界**：并发附加连接内部上限 256（超出直接关闭并记日志）；`-np` 上限 64；排队请求数受已解析连接数约束。慢写连接仍占用当前分发 worker 直到 `-to` 写截止时间；慢读连接只占用其 I/O 线程，不占分发 worker。
