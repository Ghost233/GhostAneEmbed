# T09b 读写超时与恢复证据（真实引擎进程 CLI / HTTP）

- 工单：GhostAneEmbed #11 `[T09b] 读写超时与恢复`（父项 Home Repo #13；用户故事 18）
- 分支 / 派单基准：`issue/11-t09b-rw-timeout` / `1e2b11ea9c07352e4fd7e5ef369613ecd14ba34370fcf5427edbd04bff190be8`（`1e2b11e`）
- 采集时间：`2026-12-18T20:07:55Z`–`2026-12-18T20:10Z`（证据 JSON 记录 `generated_at_utc=2026-12-18T20:08:03Z`）
- 工作目录：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t09b-rw-timeout`；仅写本 worktree，主 checkout 与模型源只读
- 主机 / 系统：arm64 macOS 27.2.1（Build 26B131），Darwin 27.2.0 `RELEASE_ARM64_T6050`；`otool -L build/ghost-ane-embed` 仅列系统框架/库，无 Python 运行时依赖（见 `t09b-rw-timeout.env.txt`、`t09b-rw-timeout.otool-L.txt`）
- 被测二进制：`build/ghost-ane-embed`，sha256 `c7ee380a61d5d4a3debcdcf973fc8b5e91f492f8710112bc670d9bc1bc0b2a57`
- 机器可读逐项记录：[t09b-rw-timeout.json](t09b-rw-timeout.json)（`format=ghostane-t09b-rw-timeout-evidence/1`，`verdict=PASS`，25 checks / 0 failed）
- 原始输出：[t09b-rw-timeout.unit-tests.txt](t09b-rw-timeout.unit-tests.txt)、[t09b-rw-timeout.unit-server.log](t09b-rw-timeout.unit-server.log)、[t09b-rw-timeout.blackbox-tests.txt](t09b-rw-timeout.blackbox-tests.txt)、[t09b-rw-timeout.help.txt](t09b-rw-timeout.help.txt)、[t09b-rw-timeout.ctest.txt](t09b-rw-timeout.ctest.txt)

## 输入版本、配置、实际档位与输出

- 模型源（只读）：`/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane`；`/props` 聚合 `weight_source_sha256=e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8`。

| 只读源文件 | SHA-256 |
| --- | --- |
| `EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel` | `2f6f3333c9c6e6ac6d5fc15c7c8cb0c866c463cf34ad75b1cf0fd44355d6d430` |
| `EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights/weight.bin` | `44cdb8da93ec8c128e4a00972179a9551773a3c14b7db06374fa79deca01583d` |
| `EmbeddingGemma2Text.mlpackage/Manifest.json` | `d1e7de8b974456250e398a86cdb62b9c2bfc6fd41bc63da63c311a3a386d1dc3` |
| `embeddings.bf16` | `56ebbdbfd706c827f3fae1d97aa39135c7ddc0f1e6d9b12f8565f84bbfbda877` |
| `tokenizer.json` | `4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4` |

- 缓存配置：只读复用预热编译缓存 `--cache-dir /Volumes/外挂/cache/ghostane-wave5-main-cache`；最终运行日志 `coreml cache decision=hit action=load key=e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e ... compile_ms=0.000 compile_calls=0 ... validate_ms=217.376 load_ms=37059.322 total_ms=80364.400`。未从头冷编译模型。
- 启动参数：`ghost-ane-embed -m <model-dir> --host 127.0.0.1 --port <ephemeral> -to 1 --cache-dir <warm-cache>`；子进程 `HOME` / `CFFIXED_USER_HOME` / `TMPDIR` 重定向到临时目录 `/tmp/ghostane-t09b-home-*`。
- 就绪轨迹：启动日志 `loading EmbeddingGemma 2 Core ML model; /health returns 503; read/write timeout=1s` → 观测到 `/health` 503 loading → 200 ok；最终采集热缓存就绪耗时 `80467 ms`（共享主机加载外部卷缓存有波动，仅记录实测，不用于性能比较）。
- `/props` 实际档位与设备分工：`model=embeddinggemma-2`、`function=embed_64`、`bucket_tokens=64`、`context_length=64`、`output_dimensions=768`、`modalities=["text","image"]`、`profile=fp16`、`effective_profile=fp16`、`compute_units=cpuAndNeuralEngine`、`requested_quant=original`、`source_dtype=fp16-mlprogram+bf16-embedding-table`、`weight_conversion=source-fp16-passthrough-no-requantization`、`index_signature=0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403`。完整 `/props` 见 JSON `props` 字段。本单不新增 IOKit 硬件跟踪采集；ANE 运行证据沿用 T03/T34 工单记录。
- 编码配置固定：`POST /v1/embeddings` 请求体 `{"input":"t09b timeout recovery probe","encoding_format":"float"}`，`-to 1` 连接超时；所有恢复用例复用同一输入与同一服务进程（单进程单模型，无重启）。

## CLI 契约（真实二进制，逐项输入/预期/实际）

| 用例 | 输入参数 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- | --- |
| `help` | `--help` | 退出 0；输出含 `-to, --timeout`、`default: 600`、`1-86400`、`exit code 2` | 退出 0；全部命中（全文见 `t09b-rw-timeout.help.txt` 第 56–64 行） | PASS |
| `timeout-zero` | `-to 0` | 退出 2；`invalid value for '--timeout'` + `1-86400` | 退出 2；命中诊断 | PASS |
| `timeout-negative` | `--timeout -1` | 退出 2；同上 | 退出 2；命中诊断 | PASS |
| `timeout-text` | `--timeout abc` | 退出 2；同上 | 退出 2；命中诊断 | PASS |
| `timeout-fractional` | `-to 1.5` | 退出 2；同上 | 退出 2；命中诊断 | PASS |
| `timeout-above-range` | `--timeout 86401` | 退出 2；同上 | 退出 2；命中诊断 | PASS |
| `timeout-missing-value` | `--timeout` | 退出 2；`requires a value` | 退出 2；命中诊断 | PASS |
| `timeout-duplicate` | `-to 1 --timeout 2` | 退出 2；`cannot be given more than once` | 退出 2；命中诊断 | PASS |

单元测试另覆盖默认 `600`、`-to 1` / `--timeout 30` 别名、边界 `1` / `86400`、`-to 0`、缺值（`--timeout`、`-to`、空字符串）与两种重复形式，并在 `http_timeout_tests` 中计入 48 checks。

## 真实服务 HTTP 逐项输入/预期/实际

| 用例 | 输入 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- | --- |
| `baseline-normal-embedding` | `POST /v1/embeddings`，输入 `t09b timeout recovery probe`，`-to 1` | HTTP 200；768 维有限值、L2≈1、`model=embeddinggemma-2`、`prompt_tokens>0`；耗时正常 | 200；`dimension=768`、`all_finite=true`、`l2_norm=1.00000000465`、`prompt_tokens=9`、`body_bytes=10966`、`elapsed_ms=12`；范围 `[-1,1]` 向量（JSON 不内嵌全向量，见响应日志） | PASS |
| `slow-read-header` | 连接后只发送 `POST /v1/embeddings HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 64\r\n`（半截头，无终止空行），之后不发数据；`-to 1` | 服务端在配置约 1 s 截止时间主动关闭连接；不返回响应体、不调用编码；日志 `phase=request_headers timeout_s=1` | 对端观测 `peer_closed=true`、`elapsed_ms=1000`、`bytes_received=0`、`received_data=false`；日志 `http_server: connection timeout phase=request_headers timeout_s=1 elapsed_ms=1000; closing connection` | PASS |
| `recover-after-slow-read-header` | 紧接超时后同输入 `POST /v1/embeddings` | 立即 HTTP 200、有效向量、与基线余弦≈1 | 200；`dimension=768`、`all_finite=true`、`l2_norm=1.00000000465`、`elapsed_ms=4`、`cosine_vs_baseline=1.0` | PASS |
| `slow-read-body` | 完整请求头声明 `Content-Length: 128`，只发送 `{"input":"half`（10 字节 body）后停住；`-to 1` | 服务端约 1 s 主动关闭；不调用编码；日志 `phase=request_body timeout_s=1` | `peer_closed=true`、`elapsed_ms=1000`、`bytes_received=0`、`received_data=false`；日志 `phase=request_body timeout_s=1 elapsed_ms=1000; closing connection` | PASS |
| `recover-after-slow-read-body` | 紧接超时后同输入 `POST /v1/embeddings` | 立即 200、有效向量、余弦≈1 | 200；`l2_norm=1.00000000465`、`elapsed_ms=4`、`cosine_vs_baseline=1.0` | PASS |
| `slow-read-trickle` | 每 100 ms 追加 1 字节到未完成请求头（X-Pad 值），从不形成空行、也没有 1 s 空闲间隔；`-to 1` | 仍受从 accept 起算的绝对读取截止时间约束，约 1 s 关闭；总发送字节 < 55 | 对端约每 100 ms 滴流并在 `elapsed_ms=1016` 观测关闭，`bytes_sent=47`；日志 `phase=request_headers timeout_s=1 elapsed_ms=1000; closing connection` | PASS |
| `recover-after-slow-read-trickle` | 紧接超时后同输入 `POST /v1/embeddings` | 立即 200、有效向量、余弦≈1 | 200；`l2_norm=1.00000000465`、`elapsed_ms=4`、`cosine_vs_baseline=1.0` | PASS |
| `slow-write-large-response` | `SO_RCVBUF=1024` 的客户端发送 `POST /tokenize`（`content` 为 400000 字符 `a ` 重复串，请求体约 400 KB，响应为 800120 字节 JSON token 数组），发送完整请求后完全不读取响应；`-to 1` | 生成阶段不受读写超时影响；响应写出阻塞后约 1 s 中止写出、关闭连接、回收资源，只送出截断前缀；日志 `phase=response_write timeout_s=1` 带 `bytes_sent < bytes_total` | 服务端日志 `write_elapsed_ms=1000`、`timeout_s=1`、`bytes_sent=678428`、`bytes_total=800120`；客户端在服务端超时并关闭后只读到 `678428` 字节前缀（响应头 `Content-Length=800026`），`client_observed_close=true`；从请求发出到超时日志共 `1046 ms`（含 tokenize 计算，约 46 ms） | PASS |
| `recover-after-slow-write` | 紧接写超时日志后同输入 `POST /v1/embeddings` | 服务主循环已释放；立即 200、有效向量、余弦≈1 | 200；`l2_norm=1.00000000465`、`elapsed_ms=4`、`cosine_vs_baseline=1.0` | PASS |

说明（慢写触发方式）：macOS 回环 TCP 会自动放大接收窗口，黑盒中即使客户端在 connect 前设置 `SO_RCVBUF=1024`，实测内核仍将接收缓冲提升到约 262 KB，约 11 KB 的 `/v1/embeddings` 响应会整体写入内核缓冲而不会让 `send` 阻塞。因此真实服务黑盒采用公开 `/tokenize` 端点产生 800 KB 大响应（同一真实进程、同一 HTTP 服务器读写实现、同一 `-to 1`），客户端完全不读；单元测试则用进程内真实 loopback `HttpServer` + 4 MiB 响应独立验证写截止时间。两者都不是模拟成功状态或伪造计时。

## 进程内单元测试（独立于真实模型）

`http_timeout_tests` 共 48 checks / 0 failures（stdout 见 `t09b-rw-timeout.unit-tests.txt`，服务端 stdout 旁证的截止日志见 `t09b-rw-timeout.unit-server.log`）：

- CLI：默认 600、`-to` / `--timeout` 别名、边界 1/86400、零/负/文本/小数/单位后缀/越界/溢出/缺值/重复退出码 2、`--help` 契约。
- 真实 loopback `HttpServer`（`-to 1` 语义）慢读半截头 `closed=1 elapsed_ms=1000`、半截 body `closed=1 elapsed_ms=1000`、滴流 `closed=1 elapsed_ms=1035` 且每次后紧接正常请求 200。
- 真实 loopback 慢写：不读取 4 MiB 响应的连接被中止，排在其后的正常请求在 `1001 ms`（写截止 1000 ms + 调度）得到 200；慢客户端仅收到 `490168`–`694812` 字节截断前缀（视内核缓冲波动）并被关闭。
- 关闭响应性：60 s 超时的服务器挂有半截头慢客户端时触发停止，`stop latency_ms≈97 ms`，不会等待 60 s 超时；对应 SIGTERM 时 `poll()` 被信号中断并观察停止标志。

## 复现命令与真实退出码

```bash
# 配置（缓存与模型路径仅作为本次命令行参数/CMake 测试参数，不硬编码进源码或默认值）
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_OBJCXX_COMPILER_LAUNCHER=ccache \
  -DGHOSTANE_GEMMA_COREML_DIR=/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane \
  -DGHOSTANE_TIMEOUT_TEST_CACHE_DIR=/Volumes/外挂/cache/ghostane-wave5-main-cache
cmake --build build -j 18 --target ghost-ane-embed health_fixture http_timeout_tests http_timeout_blackbox_tests \
  blackbox_tests embedding_http_tests model_metadata_tests gemma_cache_tests ane_quant_tests wemm_tests

# 1) CLI 帮助与独立单元测试
./build/ghost-ane-embed --help > docs/evidence/t09b-rw-timeout.help.txt            # exit 0
./build/http_timeout_tests > docs/evidence/t09b-rw-timeout.unit-tests.txt 2> docs/evidence/t09b-rw-timeout.unit-server.log  # exit 0, 48 checks, 0 failures

# 2) 真实 ghost-ane-embed 进程黑盒 + 机器可读证据
./build/http_timeout_blackbox_tests ./build/ghost-ane-embed \
  /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane \
  /Volumes/外挂/cache/ghostane-wave5-main-cache \
  --evidence docs/evidence/t09b-rw-timeout.json \
  > docs/evidence/t09b-rw-timeout.blackbox-tests.txt 2>&1                     # exit 0, 25 checks, 0 failures

# 3) CTest 注册与本单 + 秒级回归子集
ctest --test-dir build -R '^(http_timeout|http_timeout_blackbox|blackbox|embedding_http|model_metadata|gemma_cache|ane_quant|wemm_unit)$' \
  --output-on-failure | tee docs/evidence/t09b-rw-timeout.ctest.txt             # exit 0, 8/8 passed, 75.21 s
```

实际退出码：`HELP_RC=0`、`UNIT_RC=0`、`BLACKBOX_RC=0`、`CTEST_RC=0`；CTest 8 项：`blackbox` 1.51 s、`wemm_unit` 0.32 s、`embedding_http` 0.32 s、`http_timeout` 4.49 s、`http_timeout_blackbox` 67.54 s（第二次热缓存 CTest 复跑）、`model_metadata` 0.31 s、`gemma_cache` 0.34 s、`ane_quant` 0.38 s，全部 Passed。

## 未决与边界

- 本单只实现连接级请求读取/响应写出超时，不引入多线程并发；单个慢连接最多占用服务主循环到配置的截止时间，之后必须关闭并立即服务下一条请求（已由超时后恢复与队列恢复验证）。默认 `600 s` 是单个连接从 accept 起算的请求读取上限与从响应开始起算的写出上限，不限制正常大请求的业务计算时间（超时只覆盖 socket 读写，不在推理计算期间计时）。
- 慢写黑盒以大响应 `/tokenize` 触发，未修改模型推理代码、未降低推理精度或输出格式；慢读直接关闭连接并记日志（不返回 408 响应体，符合工单“408 或直接关闭连接并记日志”）。
- 其它并行工单（如鉴权/指标）可能同样修改 `src/http_server.{h,cpp}`、`src/cli.{h,cpp}`、`src/main.cpp`，本单改动仅限 `-to/--timeout` 与超时读写路径，合入时由 lead 处理冲突。
