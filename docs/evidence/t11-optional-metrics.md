# T11 可选运行指标（--metrics）证据

- **工单**：Ghost233/GhostAneEmbed#13 · [T11] 可选运行指标（用户故事 18、20）。
- **工作树 / 分支 / 派单基准**：/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t11-optional-metrics · issue/13-t11-optional-metrics · 基准 HEAD 1e2b11e（1e2b11ea9c07352e4fd7e5ef369613ecd14ba34370fcf5427edbd04bff190be8）。
- **结论**：真实服务黑盒验收 33 项检查全部通过（0 失败）；独立指标单元测试 136 项全部通过（0 失败）；本工单新增单测 + 真实服务黑盒 + 指定秒级快速单元测试共 8 个 CTest 目标全部通过。
- **生成时间（UTC） / 运行时 / 主机**： 2026-12-18T20:09:14Z · ghost-ane-embed 0.1.0 · Darwin 27.2.0 arm64（macOS 27.2.1 build 26B131，Darwin 27.2.0 arm64）。

## 输入、配置、实际档位与输出

以下内容来自真实服务进程启动日志、就绪后的 GET /props 与黑盒测试输入（机器可读值见 [t11-optional-metrics.json](t11-optional-metrics.json)）。

| 项目 | 实际值 |
| --- | --- |
| 只读模型源目录 | /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane |
| --cache-dir（复用预热缓存，源目录只读） | /Volumes/外挂/cache/ghostane-wave5-main-cache |
| 隔离 HOME / CFFIXED_USER_HOME | /tmp/ghostane-t11-home |
| 隔离 TMPDIR | /tmp/ghostane-t11-home/tmp |
| 图文用例图片夹具 | tools/gemma_vision_reference/images/vision_gradient_96x96.png |
| 实际模型 / 模态 | embeddinggemma-2 / ['text', 'image'] |
| requested_quant / profile / effective_profile | original / fp16 / fp16 |
| compute_units | cpuAndNeuralEngine |
| source_dtype / weight_conversion | fp16-mlprogram+bf16-embedding-table / source-fp16-passthrough-no-requantization（见服务日志） |
| normalization / context_length / output_dimensions | l2 / 64 / 768 |
| weight_source_sha256 | e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8 |
| 服务启动日志（模型加载） | embed_64 cache decision=hit action=load，compile_calls=0；/health 200 ok；视觉塔启动时 lazy-unloaded，首张图片请求时 vision_280 cache hit 并懒加载 embed_512（见 [服务日志](t11-optional-metrics.service-enabled.log)） |

说明：T11 的证据只覆盖可选运行指标与真实请求观测。ANE 承担主干的设备跟踪与精度证据沿用 T03/T06/T34 等既有工单；本工单不新增、不冒充设备跟踪结论。

## 复现命令

    cd /Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t11-optional-metrics
    cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
    cmake --build build --target ghost-ane-embed metrics_tests metrics_blackbox_tests -j
    ./build/metrics_tests
    # 真实服务黑盒（模型目录、缓存目录、HOME 均由环境/参数注入，仓库不含本机绝对路径默认值）
    GHOSTANE_TEST_CACHE_DIR=/Volumes/外挂/cache/ghostane-wave5-main-cache \
    GHOSTANE_TEST_HOME=/tmp/ghostane-t11-home \
    GHOSTANE_TEST_EVIDENCE_DIR=$PWD/docs/evidence \
    GHOSTANE_TEST_EVIDENCE_JSON=$PWD/docs/evidence/t11-optional-metrics.json \
    ./build/metrics_blackbox_tests ./build/ghost-ane-embed \
      /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane tools/gemma_vision_reference/images \
      > docs/evidence/t11-optional-metrics.blackbox-tests.txt 2>&1
    # 指定快速测试集合（配置时通过 GHOSTANE_GEMMA_COREML_DIR 注入模型目录）
    GHOSTANE_TEST_CACHE_DIR=/Volumes/外挂/cache/ghostane-wave5-main-cache GHOSTANE_TEST_HOME=/tmp/ghostane-t11-home \
      ctest --test-dir build -R '^(metrics|metrics_blackbox|blackbox|embedding_http|model_metadata|gemma_cache|ane_quant|wemm_unit)$' --output-on-failure

## 真实服务观测结果

### 基线 → 真实请求 → 最终对账

| 观测项 | 基线（就绪后、流量前） | 最终（全部真实请求后） | 预期/核对 |
| --- | --- | --- | --- |
| POST /v1/embeddings 200 请求计数 | 0 | 3 | 3 次成功（hello world、第二句、图文）；实际 3 |
| POST /v1/embeddings 400 请求计数 | 0 | 2 | 2 次拒绝（未知字段、远程图片 URL）；不计 token |
| 实际编码 prompt_tokens 累计 | 0 | 280 | 4 + 12 + 264 = 280；实际 280 |
| 实际编码 total_tokens 累计 | 0 | 280 | 与每条成功响应 usage.total_tokens 对齐 = 280；实际 280 |
| 请求耗时 histogram _count（/v1/embeddings） | 0 | 5 | 5 次请求（3×200 + 2×400）全部计入 |
| 请求耗时 histogram _sum（秒） | 0 | 7.53684054 | > 0；累计真实处理器耗时 |
| in-flight gauge | 0 | 0 | 请求结束后回到 0 |
| queue depth gauge | 0 | 0 | 请求结束后回到 0（单线程同步分发，见下） |

实际逐条请求消耗与耗时分布（从 [基线抓取](t11-optional-metrics.metrics-baseline.prom) 到 [最终抓取](t11-optional-metrics.metrics-final.prom) 的原始样本核对）：

- 纯文本 hello world：一次真实 POST /v1/embeddings 200，响应 usage = **4 / 4 tokens**，抓取增量 ghostane_embedding_prompt_tokens_total 与 ghostane_embedding_total_tokens_total 均为 4；请求计数 +1、直方图 _count +1、_sum 增量 > 0。
- 第二句 The quick brown fox jumps over the lazy dog.：200，响应 usage = **12 / 12 tokens**，与第一条不同，证明指标累计的是实际编码 token 而非固定常量；增量与响应逐项相等。
- 两条 400 拒绝（未知字段 bogus；远程图片 URL 被拒且不下载）：ghostane_http_requests_total{endpoint="/v1/embeddings",method="POST",status="400"} +2；status="200"、prompt/total token 增量均为 0；直方图 _count +2、_sum > 0；拒绝后 in-flight/queue 仍为 0。拒绝后后续图文请求恢复正常 200。
- 可选图文正例（本地 PNG vision_gradient_96x96.png + 文本）：200，响应 usage = **264 / 264 tokens**（含图文实际评估行数）；对应计数/直方图/token 增量逐项相等。视觉塔懒加载与 embed_512 加载发生在该首次图文请求内，最终抓取耗时直方图显示 1 次落入 (5, 10] 秒桶（其余 4 次纯文本/拒绝请求均 < 0.01 秒），_sum = 7.53684054 秒。
- 各直方图累计桶单调且有限：le=0.01..5 为 4，le=10..60 与 +Inf 为 5；+Inf = _count = 5 = 嵌入状态计数之和（200×3 + 400×2）。
- /metrics 抓取自身不计入应用流量：连续两次抓取（期间无其他请求）除实时进程内存 gauge 外逐行一致，且没有 endpoint="/metrics" 序列；基线中出现的 /health（503×569 加载轮询 + 200×1 就绪探测）与 /props（200×1）均来自真实请求。

### RSS / 物理足迹与外部 OS 观测对照

| 阶段 | 指标 RSS（mach_task_basic_info） | 外部 RSS（独立 OS 观测） | RSS 比值 | 物理足迹 指标 / 外部（task_vm_info vs libproc ri_phys_footprint） | 判定 |
| --- | --- | --- | --- | --- | --- |
| baseline (ready, before inference) | 870219776 B | 870252544 B（849856 KiB） | 1.0000 | 273352000 B / 273368384 B（比值 0.9999） | 通过 |
| after first real text embedding | 871006208 B | 871006208 B（850592 KiB） | 1.0000 | 273679704 B / 273679704 B（比值 1.0000） | 通过 |
| final (after all real requests) | 826163200 B | 826163200 B（806800 KiB） | 1.0000 | 612517424 B / 612517424 B（比值 1.0000） | 通过 |

- 通过门限：指标与外部观测均 > 0，且差值 ≤ max(外部值 25%, 64 MiB)，同一数量级；三次采样 RSS 比值 0.99996–1.0000，物理足迹比值 1.0000。
- **外部观测来源说明（环境限制，如实记录）**：本机 DSH 沙箱拒绝执行 setuid 的 /bin/ps（/bin/ps: Operation not permitted，shell 退出码 126），因此本次运行由测试自动回退到对真实服务子进程 pid 的 libproc proc_pid_rusage(RUSAGE_INFO_V0)（ri_resident_size / ri_phys_footprint，内核返回，独立于服务自身 mach_task_basic_info / task_vm_info 读取）；比值 1.0000 表明两侧读取的是同一常驻/足迹量。测试仍优先执行 ps -o rss= -p <pid> 并直接采用其输出，在允许 ps 的宿主上无需修改即走 ps 路径；回退来源逐条写入证据 JSON 的 memory_cross_checks[].external_source。未观察到强制终止/伪造读数。
- 进程内存随真实负载变化：基线 RSS ≈ 870.2 MB、物理足迹 ≈ 273.4 MB；图文首次请求（懒加载视觉塔 vision_280 与 embed_512）后最终物理足迹 ≈ 612.5 MB，而 RSS 为 826.2 MB（此后外部观测与指标一致）。模态塔 process_rss_bytes 字段是“最近一次塔状态上报时刻”的整进程 RSS 采样（text 塔加载就绪时 ≈ 870.2 MB），不是当前 RSS，也不是塔独立内存；塔级内存统计字段 ghostane_modality_tower_memory_bytes 因当前后端未提供独立统计而不输出样本。

### 模态塔字段与 T39a/T39b 边界

- 基线/最终抓取包含 ghostane_modality_tower_loaded{tower="text"} 1、ghostane_modality_tower_info{tower="text",state="loaded",available="yes"} 1、ghostane_modality_tower_process_rss_bytes{tower="text"} 870203392。
- 当前主线只在模型加载就绪后由 loader 线程上报真实 text 塔 loaded 状态；未根据请求路径推断视觉/音频塔状态，故本次图文请求虽在服务日志中真实记录 vision_280 lazy-loaded + embed_512 loaded 且物理足迹上升，tower 指标不声称视觉塔已加载或已释放。set_modality_tower(tower, state, available, optional memory_bytes) 支持 unavailable/unloaded/loading/loaded/unloading 五态与可选塔级内存，由 T39a（加载观测）与 T39b（释放与恢复观测）在真实生命周期回调中接入；T11 不依赖、不阻塞 T39a/T39b，也不以本证据代替其复核。
- 队列口径：当前 HttpServer 单线程逐连接同步处理（accept 后立即读取并调用处理器），进程内没有待分发队列，因此真实进程 ghostane_request_queue_depth 结构性地为 0（基线与最终抓取均为 0）；内核 listen backlog 不被声称。注册表的 enqueue_request()/dequeue_request() 与并发线程单测验证了队列 gauge 可被真实更新并在排空后归零，供未来多线程/工作队列实现直接复用。

## 逐项输入、预期与实际结果

下表由黑盒测试本次运行的机器可读报告直接生成（共 33 项，全部通过；原始输出见 [t11-optional-metrics.blackbox-tests.txt](t11-optional-metrics.blackbox-tests.txt)）。

| ID | 检查项 | 输入 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- | --- | --- |
| T11-CLI-01 | --help documents --metrics, disabled default and Prometheus format | ghost-ane-embed --help | exit 0; contains --metrics, Prometheus, GET /metrics, default: disabled, version=0.0.4 | exit=0; mentions --metrics=yes; Prometheus=yes; version=0.0.4=yes | 通过 |
| T11-CLI-02 | --metrics rejected outside serving mode | --metrics --self-check -m <model-dir> | exit code 2; stderr names --metrics and serving mode | exit=2; output=ghost-ane-embed: option '--metrics' is only valid in serving mode<br>Try 'ghost-ane-embed --help' for more information.<br> | 通过 |
| T11-OFF-01 | service starts and becomes ready without --metrics | ghost-ane-embed -m <dir> --cache-dir <dir> (no --metrics) | GET /health returns 200 ok | GET /health 200 ok | 通过 |
| T11-OFF-02 | GET /metrics is 404 and explains --metrics is disabled | GET /metrics on service started WITHOUT --metrics | HTTP 404, JSON error explicitly mentioning --metrics and disabled state; no metric samples | status=404; content-type=application/json; body={"error":"metrics are disabled; start the service with --metrics to enable GET /metrics"} | 通过 |
| T11-OFF-03 | embedding inference remains available with metrics disabled | POST /v1/embeddings {"input":"hello world"} on service without --metrics | HTTP 200, 768 finite dimensions, positive equal prompt/total usage | status=200; dimensions=768; finite=yes; prompt_tokens=4; total_tokens=4 | 通过 |
| T11-OFF-04 | /metrics stays disabled after an embedding request | GET /metrics after one real POST /v1/embeddings on service without --metrics | HTTP 404 with --metrics diagnostic; never enabled implicitly by traffic | status=404; body={"error":"metrics are disabled; start the service with --metrics to enable GET /metrics"} | 通过 |
| T11-OFF-05 | disabled-metrics service shuts down cleanly on SIGTERM | SIGTERM to service without --metrics | exit code 0 and service log saved | exit 0 | 通过 |
| T11-ON-01 | service starts and becomes ready with --metrics | ghost-ane-embed -m <dir> --cache-dir <dir> --metrics | GET /health returns 200 ok | GET /health 200 ok | 通过 |
| T11-ON-02 | enabled GET /metrics returns Prometheus 0.0.4 text format | GET /metrics on ready service started WITH --metrics | HTTP 200; Content-Type exactly text/plain; version=0.0.4; charset=utf-8; non-empty body ending in newline | status=200; content-type=text/plain; version=0.0.4; charset=utf-8; bytes=7022; trailing-newline=yes | 通过 |
| T11-ON-03 | baseline exposition declares every required metric family | GET /metrics baseline text | HELP and TYPE lines present for 12 families (HTTP requests, duration histogram, prompt/total tokens, in-flight, queue depth, RSS, footprint, across 4 modality tower families) | all 12 families present with HELP and TYPE | 通过 |
| T11-ON-04 | baseline runtime counters, histogram and queue gauges are zero before real traffic | GET /metrics immediately after readiness, before any /v1/embeddings request | embedding 200 count=0, 400 count=0, prompt tokens=0, total tokens=0, histogram count/sum/+Inf=0, in_flight=0, queue_depth=0 | 200=0; 400=0; prompt=0; total=0; hist_count=0; hist_sum=0.000000000; hist_inf=0; in_flight=0; queue_depth=0 | 通过 |
| T11-ON-05 | modality tower observation reports the loaded text tower and its process RSS sample | GET /metrics baseline; startup log reports text tower loaded | ghostane_modality_tower_loaded{tower="text"}=1, info{tower="text",state="loaded",available="yes"}=1, ghostane_modality_tower_process_rss_bytes{tower="text"}>0 | loaded=1; info=1; tower_process_rss_bytes=870203392 | 通过 |
| T11-RSS-01 | process RSS and footprint gauges match independent external OS observation (baseline (ready, before inference)) | real service pid 51835 at baseline (ready, before inference); GET /metrics gauges vs external ps -o rss= (when permitted) and libproc proc_pid_rusage | both > 0 and within max(25%, 64 MiB); same order of magnitude | metric ghostane_process_resident_memory_bytes=870219776 bytes; physical_footprint=273352000 bytes; external source=libproc proc_pid_rusage(RUSAGE_INFO_V0).ri_resident_size (ps unavailable) rss=849856 KiB (870252544 bytes), external_footprint=273368384 bytes; rss_ratio=1.0000; footprint_ratio=0.9999 | 通过 |
| T11-ON-06 | /metrics scraping is not counted as application traffic and counters are stable | two consecutive GET /metrics scrapes with no application request between them | identical exposition apart from live process memory gauges; no endpoint="/metrics" series | status=200; stable=yes; endpoint_metrics_absent=yes | 通过 |
| T11-TEXT-01 | real text embedding succeeds and reports actual encoded tokens | POST /v1/embeddings {"input":"hello world"} against ready service WITH --metrics | HTTP 200; 768 finite dimensions with L2 norm ~1; usage.prompt_tokens == usage.total_tokens > 0 | status=200; dimensions=768; finite=yes; l2_norm=1.000000; usage.prompt_tokens=4; usage.total_tokens=4 | 通过 |
| T11-TEXT-02 | request counter and duration histogram advance by exactly one real request | GET /metrics baseline M0 -> 1 real text POST -> scrape M1 | delta embedding POST status=200 = 1; delta histogram count = 1; delta +Inf = 1; delta sum > 0 | delta200=1; delta_count=1; delta_inf=1; delta_sum=0.009493000 | 通过 |
| T11-TEXT-03 | actual encoded prompt/total token counters advance by response usage | usage.prompt_tokens=4, usage.total_tokens=4; M0 prompt/total=0/0 | delta prompt = 4; delta total = 4 | delta_prompt=4; delta_total=4 | 通过 |
| T11-TEXT-04 | in-flight and queue gauges are zero after request completion | M1 GET /metrics | ghostane_requests_in_flight=0 and ghostane_request_queue_depth=0 | in_flight=0; queue_depth=0 | 通过 |
| T11-RSS-02 | process RSS and footprint gauges match independent external OS observation (after first real text embedding) | real service pid 51835 at after first real text embedding; GET /metrics gauges vs external ps -o rss= (when permitted) and libproc proc_pid_rusage | both > 0 and within max(25%, 64 MiB); same order of magnitude | metric ghostane_process_resident_memory_bytes=871006208 bytes; physical_footprint=273679704 bytes; external source=libproc proc_pid_rusage(RUSAGE_INFO_V0).ri_resident_size (ps unavailable) rss=850592 KiB (871006208 bytes), external_footprint=273679704 bytes; rss_ratio=1.0000; footprint_ratio=1.0000 | 通过 |
| T11-TEXT-05 | second real text embedding succeeds with its own encoded token count | POST /v1/embeddings {"input":"The quick brown fox jumps over the lazy dog."} | HTTP 200; 768 finite dimensions; usage.prompt_tokens == usage.total_tokens > 0 | status=200; dimensions=768; finite=yes; usage.prompt_tokens=12; usage.total_tokens=12 | 通过 |
| T11-TEXT-06 | second request's token count differs from the first and matches usage exactly | response1 usage.prompt_tokens=4; response2 usage.prompt_tokens=12; M1->M2 delta | delta prompt = response2 usage.prompt_tokens = delta total; different input length yields different actual token count; delta status=200 = 1; delta histogram count = 1; delta sum > 0 | delta_prompt=12; delta_total=12; delta200=1; delta_count=1; delta_sum=0.004508833 | 通过 |
| T11-TEXT-07 | in-flight and queue gauges remain zero after second request | M1->M2 delta | in_flight=0 and queue_depth=0 | in_flight=0; queue_depth=0 | 通过 |
| T11-REJ-01 | unknown request field is rejected with HTTP 400 | POST /v1/embeddings {"input":"hello world","bogus":true} | HTTP 400 JSON error; request never reaches backend encoding | status=400; body={"error":"unknown field 'bogus'"} | 通过 |
| T11-REJ-02 | remote image URL is rejected with HTTP 400 and no media download | POST /v1/embeddings {"input":{"image":"https://example.invalid/never-downloaded.png","text":"remote"}} | HTTP 400 JSON error naming the rejected remote/local media source constraint | status=400; body={"error":"remote image URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local image file path or data:image/...;base64,... URI"} | 通过 |
| T11-REJ-03 | rejections increment status=400 counters but never token counters | M2 -> two rejected POST /v1/embeddings (unknown field, remote image) -> M3 | delta status=400 = 2; delta status=200 = 0; delta prompt = 0; delta total = 0; histogram count delta = 2; sum delta > 0; in_flight=0; queue_depth=0 | delta400=2; delta200=0; delta_prompt=0; delta_total=0; delta_count=2; delta_sum=0.000021292; in_flight=0; queue_depth=0 | 通过 |
| T11-RSS-03 | process RSS and footprint gauges match independent external OS observation (after text and rejected requests) | real service pid 51835 at after text and rejected requests; GET /metrics gauges vs external ps -o rss= (when permitted) and libproc proc_pid_rusage | both > 0 and within max(25%, 64 MiB); same order of magnitude | metric ghostane_process_resident_memory_bytes=872005632 bytes; physical_footprint=273728880 bytes; external source=libproc proc_pid_rusage(RUSAGE_INFO_V0).ri_resident_size (ps unavailable) rss=851568 KiB (872005632 bytes), external_footprint=273728880 bytes; rss_ratio=1.0000; footprint_ratio=1.0000 | 通过 |
| T11-MM-01 | real image+text embedding succeeds against the vision-capable model | POST /v1/embeddings {"input":{"image":"tools/gemma_vision_reference/images/vision_gradient_96x96.png","text":"a small gradient"}} | HTTP 200; 768 finite dimensions with L2 norm ~1; usage.prompt_tokens == usage.total_tokens > 0 | status=200; dimensions=768; finite=yes; l2_norm=1.000000; usage.prompt_tokens=264; usage.total_tokens=264 | 通过 |
| T11-MM-02 | multimodal request counter, histogram and actual token deltas match its usage | M3 -> image+text POST /v1/embeddings -> M4; usage.prompt_tokens=264, usage.total_tokens=264 | delta status=200 = 1; delta histogram count = 1; delta sum > 0; delta prompt/total = usage tokens; in_flight=0; queue_depth=0 | delta200=1; delta_count=1; delta_sum=7.522817415; delta_prompt=264; delta_total=264; in_flight=0; queue_depth=0 | 通过 |
| T11-FINAL-01 | final counters reconcile exactly with all real responses and gauges drain to zero | all real /v1/embeddings responses observed in this run; final GET /metrics | status=200 count = 3; status=400 count = 2; prompt_tokens = 280; total_tokens = 280; histogram count = +Inf bucket = sum of embedding status counters = 5; histogram sum > 0; in_flight=0; queue_depth=0 | 200=3; 400=2; prompt=280; total=280; hist_count=5; hist_inf=5; status_sum=5; hist_sum=7.536840540; in_flight=0; queue_depth=0 | 通过 |
| T11-FINAL-02 | duration histogram cumulative buckets are present, monotonic and finite | final /metrics histogram for endpoint /v1/embeddings | 12 finite cumulative buckets nondecreasing and <= +Inf bucket | monotonic_and_present=yes; last_bucket=5; +Inf=5 | 通过 |
| T11-FINAL-03 | final modality tower observation still reports loaded text tower with RSS | final /metrics after all real requests | ghostane_modality_tower_loaded{tower="text"}=1; ghostane_modality_tower_process_rss_bytes{tower="text"}>0 | loaded=1; tower_process_rss_bytes=870203392 | 通过 |
| T11-RSS-04 | process RSS and footprint gauges match independent external OS observation (final (after all real requests)) | real service pid 51835 at final (after all real requests); GET /metrics gauges vs external ps -o rss= (when permitted) and libproc proc_pid_rusage | both > 0 and within max(25%, 64 MiB); same order of magnitude | metric ghostane_process_resident_memory_bytes=826163200 bytes; physical_footprint=612517424 bytes; external source=libproc proc_pid_rusage(RUSAGE_INFO_V0).ri_resident_size (ps unavailable) rss=806800 KiB (826163200 bytes), external_footprint=612517424 bytes; rss_ratio=1.0000; footprint_ratio=1.0000 | 通过 |
| T11-ON-07 | --metrics service shuts down cleanly on SIGTERM | SIGTERM to service with --metrics | exit code 0 and service log saved | exit 0 | 通过 |

## 产物与证据文件

- 源码：src/metrics.h、src/metrics.cpp；最小接入：src/cli.h、src/cli.cpp、src/main.cpp、CMakeLists.txt；文档：README.md。
- 测试：tests/metrics_tests.cpp（136 项单元检查）、tests/metrics_blackbox_tests.cpp（33 项真实服务检查，缺失模型目录时 SKIP 77）。
- 证据文件：
  - [t11-optional-metrics.md](t11-optional-metrics.md)：本文件：逐项输入/预期/实际与重放方法
  - [t11-optional-metrics.json](t11-optional-metrics.json)：黑盒测试生成的机器可读报告（records / metrics_totals / memory_cross_checks / 输入与实际档位）
  - [t11-optional-metrics.blackbox-tests.txt](t11-optional-metrics.blackbox-tests.txt)：真实服务黑盒测试完整 stdout/stderr
  - [t11-optional-metrics.unit-tests.txt](t11-optional-metrics.unit-tests.txt)：metrics 单元测试完整输出（136 checks, 0 failures）
  - [t11-optional-metrics.ctest-quick.txt](t11-optional-metrics.ctest-quick.txt)：指定快速 CTest 集合输出（8/8 通过）
  - [t11-optional-metrics.help.txt](t11-optional-metrics.help.txt)：ghost-ane-embed --help 实际输出（含 --metrics 说明）
  - [t11-optional-metrics.metrics-disabled-404.txt](t11-optional-metrics.metrics-disabled-404.txt)：未启用 --metrics 时 GET /metrics 的实际 404 响应
  - [t11-optional-metrics.metrics-baseline.prom](t11-optional-metrics.metrics-baseline.prom)：启用 --metrics 后、真实流量前的原始 Prometheus 抓取
  - [t11-optional-metrics.metrics-after-text1.prom](t11-optional-metrics.metrics-after-text1.prom)：第一条纯文本嵌入后的原始抓取
  - [t11-optional-metrics.metrics-after-text2.prom](t11-optional-metrics.metrics-after-text2.prom)：第二条纯文本嵌入后的原始抓取
  - [t11-optional-metrics.metrics-after-reject.prom](t11-optional-metrics.metrics-after-reject.prom)：两条 400 拒绝后的原始抓取
  - [t11-optional-metrics.metrics-after-multimodal.prom](t11-optional-metrics.metrics-after-multimodal.prom)：本地 PNG 图文正例后的原始抓取
  - [t11-optional-metrics.metrics-final.prom](t11-optional-metrics.metrics-final.prom)：全部真实请求后的最终原始抓取
  - [t11-optional-metrics.service-disabled.log](t11-optional-metrics.service-disabled.log)：未启用 --metrics 的真实服务完整 stderr 日志
  - [t11-optional-metrics.service-enabled.log](t11-optional-metrics.service-enabled.log)：启用 --metrics 的真实服务完整 stderr 日志（含 Core ML cache hit、视觉塔懒加载与 quant/profile 记录）
  - [t11-optional-metrics.version.txt](t11-optional-metrics.version.txt)：ghost-ane-embed --version 输出

## 未决与风险

- 本沙箱禁止 setuid /bin/ps，因此本次外部 RSS 对照使用测试自动回退的 libproc proc_pid_rusage；允许运行 ps 的宿主上同一测试会直接输出并比较 ps -o rss=。这是环境限制，不是实现缺陷；指标与外部值的 1.0000 比值与物理足迹一致性给出了等价的可核对证据。
- 真实进程 queue depth 当前恒为 0（单线程同步分发），属于当前架构的真实观测；未来若引入工作线程队列，需要把 enqueue/dequeue 接到实际 accept→dispatch 路径，才能声称非零排队。
- 模态塔运行时加载/释放状态字段已就绪但当前仅如实上报启动后的 text 塔；视觉/音频塔与空闲释放（T39a/T39b）接入后需补齐对应 loaded/info/memory 观察与对照证据。

