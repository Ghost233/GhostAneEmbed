# T07 长文本与截断可复现证据（EmbeddingGemma 2 / Core ML / ANE）

- 工单：GhostAneEmbed #8 [T07] 长文本与截断（父项 Home Repo #13，用户故事 17）
- 采集时间：2026-12-19T05:07:33+08:00；基准提交：`905a6417f4847ba875d6991486f402864d3aa113b4b9dfdb1ed9e28c25594e22`
- 主机：arm64 / ProductName: macOS; ProductVersion: 27.2.1; BuildVersion: 26B131；二进制 sha256：`77c18bc415e4742bd332cc183ef493d9f39f5016d57a486dc19d37cdbe28be59`
- 入口：真实 `ghost-ane-embed` 进程的公开 CLI 与 HTTP；参考向量由仓库外官方 PyTorch FP32 CPU 独立采集；证据脚本只用 Python 标准库，引擎运行时零 Python 依赖。

## 输入版本、配置与只读性

- 官方参考：`google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e`；`Apache-2.0`；精度 `FP32 compute over the official BF16 checkpoint weights`；设备 `cpu`；cosine 门限 `0.999`。
- 长文本参考文件：`tools/gemma_embedding_reference/references/google-embeddinggemma-2/long_cases.json`，sha256 `a52bf745ffe963f5ecd3e1f5a44f669a1a6bfe239467adcdf7a6104156ebcf67`，manifest sha256 `068e064c912caef881c9e41d3c31ca3379ea295535c11ba6622d78a761443de9`，26 个边界用例 / 13 个长度桶。
- 官方输入哈希独立复核：`[True, True, True, True, True, True, True]`（7 个官方文件，按 long_cases.input_hashes 逐字节复核）。
- 只读权重源目录：`/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane`，15 个文件采集前后 SHA-256/字节数完全一致：`True`。
- 缓存与运行环境：编译缓存 `/private/tmp/ghostane-t07-cache`（预热编译产物复用，整个多函数包只编译一次）；子进程 `HOME=CFFIXED_USER_HOME=/tmp/ghostane-t07-home`、`TMPDIR=/tmp/ghostane-t07-work`。
- 实际档位：`profile=fp16`、`effective_profile=fp16`、`requested_quant=original`、`source_dtype=fp16-mlprogram+bf16-embedding-table`、`compute_units=cpuAndNeuralEngine`、输出 768 维 L2 归一化；MRL 128/256/512/768。

## 能力与启动（默认 -c 0 -> 模型默认 8192）

`/props` 实测：

```json
{
  "model": "embeddinggemma-2",
  "context_length": 8192,
  "max_context_length": 8192,
  "function": "embed_64",
  "bucket_tokens": 64,
  "length_buckets": [
    {
      "function": "embed_64",
      "tokens": 64,
      "slots": 8,
      "schedule": "packed_square"
    },
    {
      "function": "embed_128",
      "tokens": 128,
      "slots": 8,
      "schedule": "packed_square"
    },
    {
      "function": "embed_256",
      "tokens": 256,
      "slots": 8,
      "schedule": "packed_square"
    },
    {
      "function": "embed_512",
      "tokens": 512,
      "slots": 16,
      "schedule": "packed_square"
    },
    {
      "function": "embed_768",
      "tokens": 768,
      "slots": 24,
      "schedule": "packed_square"
    },
    {
      "function": "embed_1024",
      "tokens": 1024,
      "slots": 32,
      "schedule": "packed_square"
    },
    {
      "function": "embed_1280",
      "tokens": 1280,
      "slots": 40,
      "schedule": "packed_square"
    },
    {
      "function": "winp1536_b512",
      "tokens": 1536,
      "slots": 48,
      "schedule": "packed_window"
    },
    {
      "function": "winp2048_b512",
      "tokens": 2048,
      "slots": 64,
      "schedule": "packed_window"
    },
    {
      "function": "winl3072_b512",
      "tokens": 3072,
      "slots": 1,
      "schedule": "long_window"
    },
    {
      "function": "winl4096_b512",
      "tokens": 4096,
      "slots": 1,
      "schedule": "long_window"
    },
    {
      "function": "winl6144_b512",
      "tokens": 6144,
      "slots": 1,
      "schedule": "long_window"
    },
    {
      "function": "winl8192_b512",
      "tokens": 8192,
      "slots": 1,
      "schedule": "long_window"
    }
  ],
  "allow_truncate": false,
  "truncation_policy": "reject-overlong",
  "output_dimensions": 768,
  "mrl_dimensions": [
    128,
    256,
    512,
    768
  ],
  "normalization": "l2",
  "modalities": [
    "text",
    "image"
  ],
  "profile": "fp16",
  "effective_profile": "fp16",
  "requested_quant": "original",
  "source_dtype": "fp16-mlprogram+bf16-embedding-table",
  "weight_conversion": "source-fp16-passthrough-no-requantization",
  "compute_units": "cpuAndNeuralEngine",
  "index_signature": "0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403",
  "weight_source_sha256": "e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8"
}
```

- 启动：`cache_decision=hit`、`cache_action=load`、`compile_calls=0`、`validate_ms=208.488`、`load_ms=2184.149`、`total_ms=7574.045`；进程启动到 `/health` 200 墙钟 `7593.88` ms，期间观察到 `/health` 503 loading：`True`。
- 启动只加载主函数 `embed_64`（日志：`ghost-ane-embed: compute plan: function=embed_64 ops=7551; neural_engine ops=4321 weight=1.000000; unassigned ops=3230 weight=0.000000`）；请求前懒加载日志条数：`0`。
- 上下文日志：`ghost-ane-embed: gemma text context: context_length=8192 tokens max_context_length=8192 tokens buckets=[embed_64:64,embed_128:128,embed_256:256,embed_512:512,embed_768:768,embed_1024:1024,embed_1280:1280,winp1536_b512:1536,winp2048_b512:2048,winl3072_b512:3072,winl4096_b512:4096,winl6144_b512:6144,winl8192_b512:8192] allow_truncate=false truncation_policy=reject-overlong`

## 逐桶上下边界（输入 / 预期 / 实际）

输入构造：raw 文本 `" cat" * (N-2)`，官方与原生 tokenizer 对每个 `" cat"` 恰产生 1 个内容 token（id 5866），加 `<bos>`(2)/`<eos>`(1) 后实际评估 token 数恰为 N；`embed_64-lower-2` 为空文本（仅 bos+eos）。每个桶覆盖上一桶 tokens+1 .. 本桶 tokens；选桶规则为覆盖实际评估数的最小可用桶。

| 用例 | 输入 | 预期 function/桶 | 预期评估 tokens | 实际 HTTP | 实际 function/桶 | 实际 usage | 实际 truncated | 官方余弦 | L2 范数 | 有限值 | 首请求耗时 ms | 结果 |
| --- | --- | --- | ---: | ---: | --- | ---: | --- | ---: | ---: | --- | ---: | --- |
| `embed_64-lower-2` | `" cat" * 0 (empty text; bos+eos only)`（0 chars，sha256 `e3b0c44298fc…`） | `embed_64` / 64 | 2 | 200 | `embed_64` / 64 | 2 | False | 0.999999559 | 0.999999991 | True | 7.873 | PASS |
| `embed_64-upper-64` | `" cat" * 62`（248 chars，sha256 `c759322057d8…`） | `embed_64` / 64 | 64 | 200 | `embed_64` / 64 | 64 | False | 0.999992633 | 1.000000001 | True | 4.141 | PASS |
| `embed_128-lower-65` | `" cat" * 63`（252 chars，sha256 `16f155de4175…`） | `embed_128` / 128 | 65 | 200 | `embed_128` / 128 | 65 | False | 0.999993105 | 1.000000001 | True | 19747.103 | PASS |
| `embed_128-upper-128` | `" cat" * 126`（504 chars，sha256 `5b72c6a2ed3f…`） | `embed_128` / 128 | 128 | 200 | `embed_128` / 128 | 128 | False | 0.999993843 | 1.000000000 | True | 6.925 | PASS |
| `embed_256-lower-129` | `" cat" * 127`（508 chars，sha256 `40d49bdc93ee…`） | `embed_256` / 256 | 129 | 200 | `embed_256` / 256 | 129 | False | 0.999979657 | 0.999999991 | True | 47953.023 | PASS |
| `embed_256-upper-256` | `" cat" * 254`（1016 chars，sha256 `2c545794086f…`） | `embed_256` / 256 | 256 | 200 | `embed_256` / 256 | 256 | False | 0.999976210 | 1.000000005 | True | 11.932 | PASS |
| `embed_512-lower-257` | `" cat" * 255`（1020 chars，sha256 `f237d9206e5f…`） | `embed_512` / 512 | 257 | 200 | `embed_512` / 512 | 257 | False | 0.999975979 | 1.000000005 | True | 1874.428 | PASS |
| `embed_512-upper-512` | `" cat" * 510`（2040 chars，sha256 `fbada6a0e456…`） | `embed_512` / 512 | 512 | 200 | `embed_512` / 512 | 512 | False | 0.999968714 | 0.999999993 | True | 27.761 | PASS |
| `embed_768-lower-513` | `" cat" * 511`（2044 chars，sha256 `8d14bccb6d0f…`） | `embed_768` / 768 | 513 | 200 | `embed_768` / 768 | 513 | False | 0.999965071 | 0.999999992 | True | 2312.001 | PASS |
| `embed_768-upper-768` | `" cat" * 766`（3064 chars，sha256 `323ada56b630…`） | `embed_768` / 768 | 768 | 200 | `embed_768` / 768 | 768 | False | 0.999968991 | 0.999999996 | True | 47.356 | PASS |
| `embed_1024-lower-769` | `" cat" * 767`（3068 chars，sha256 `eeb27b18f4c8…`） | `embed_1024` / 1024 | 769 | 200 | `embed_1024` / 1024 | 769 | False | 0.999971183 | 1.000000005 | True | 60436.148 | PASS |
| `embed_1024-upper-1024` | `" cat" * 1022`（4088 chars，sha256 `479c8e82b8bc…`） | `embed_1024` / 1024 | 1024 | 200 | `embed_1024` / 1024 | 1024 | False | 0.999968237 | 0.999999999 | True | 73.358 | PASS |
| `embed_1280-lower-1025` | `" cat" * 1023`（4092 chars，sha256 `cd03fc022995…`） | `embed_1280` / 1280 | 1025 | 200 | `embed_1280` / 1280 | 1025 | False | 0.999958667 | 0.999999998 | True | 1906.438 | PASS |
| `embed_1280-upper-1280` | `" cat" * 1278`（5112 chars，sha256 `52ba835eebed…`） | `embed_1280` / 1280 | 1280 | 200 | `embed_1280` / 1280 | 1280 | False | 0.999966225 | 1.000000002 | True | 96.314 | PASS |
| `winp1536_b512-lower-1281` | `" cat" * 1279`（5116 chars，sha256 `f335123f3c0c…`） | `winp1536_b512` / 1536 | 1281 | 200 | `winp1536_b512` / 1536 | 1281 | False | 0.999967521 | 0.999999991 | True | 2368.934 | PASS |
| `winp1536_b512-upper-1536` | `" cat" * 1534`（6136 chars，sha256 `f829606c3e2c…`） | `winp1536_b512` / 1536 | 1536 | 200 | `winp1536_b512` / 1536 | 1536 | False | 0.999954380 | 0.999999996 | True | 118.750 | PASS |
| `winp2048_b512-lower-1537` | `" cat" * 1535`（6140 chars，sha256 `62cded5f5f91…`） | `winp2048_b512` / 2048 | 1537 | 200 | `winp2048_b512` / 2048 | 1537 | False | 0.999954628 | 1.000000001 | True | 2056.836 | PASS |
| `winp2048_b512-upper-2048` | `" cat" * 2046`（8184 chars，sha256 `3bf692860865…`） | `winp2048_b512` / 2048 | 2048 | 200 | `winp2048_b512` / 2048 | 2048 | False | 0.999939835 | 1.000000002 | True | 176.151 | PASS |
| `winl3072_b512-lower-2049` | `" cat" * 2047`（8188 chars，sha256 `b0d5287b9419…`） | `winl3072_b512` / 3072 | 2049 | 200 | `winl3072_b512` / 3072 | 2049 | False | 0.999987302 | 1.000000005 | True | 2432.915 | PASS |
| `winl3072_b512-upper-3072` | `" cat" * 3070`（12280 chars，sha256 `e1543b22af82…`） | `winl3072_b512` / 3072 | 3072 | 200 | `winl3072_b512` / 3072 | 3072 | False | 0.999975108 | 1.000000010 | True | 304.586 | PASS |
| `winl4096_b512-lower-3073` | `" cat" * 3071`（12284 chars，sha256 `d1fa1e30936d…`） | `winl4096_b512` / 4096 | 3073 | 200 | `winl4096_b512` / 4096 | 3073 | False | 0.999974218 | 1.000000007 | True | 3899.743 | PASS |
| `winl4096_b512-upper-4096` | `" cat" * 4094`（16376 chars，sha256 `a0aea201591b…`） | `winl4096_b512` / 4096 | 4096 | 200 | `winl4096_b512` / 4096 | 4096 | False | 0.999967819 | 0.999999998 | True | 450.299 | PASS |
| `winl6144_b512-lower-4097` | `" cat" * 4095`（16380 chars，sha256 `d83c79e4cee5…`） | `winl6144_b512` / 6144 | 4097 | 200 | `winl6144_b512` / 6144 | 4097 | False | 0.999968704 | 1.000000007 | True | 4281.551 | PASS |
| `winl6144_b512-upper-6144` | `" cat" * 6142`（24568 chars，sha256 `58c396111998…`） | `winl6144_b512` / 6144 | 6144 | 200 | `winl6144_b512` / 6144 | 6144 | False | 0.999948519 | 0.999999992 | True | 733.675 | PASS |
| `winl8192_b512-lower-6145` | `" cat" * 6143`（24572 chars，sha256 `2fd0aba27046…`） | `winl8192_b512` / 8192 | 6145 | 200 | `winl8192_b512` / 8192 | 6145 | False | 0.999947871 | 0.999999994 | True | 3626.215 | PASS |
| `winl8192_b512-upper-8192` | `" cat" * 8190`（32760 chars，sha256 `cd68ea14c6d5…`） | `winl8192_b512` / 8192 | 8192 | 200 | `winl8192_b512` / 8192 | 8192 | False | 0.999926665 | 0.999999997 | True | 1086.862 | PASS |

全部 26 条边界正例通过：`True`；逐用例最小官方余弦 `0.999926665` ≥ 0.999；最大 L2 范数误差 `9.762e-09`。

### 逐桶汇总（余弦、懒加载与耗时）

| 函数 | 桶 tokens | 上下边界用例 | 最小官方余弦 | 最大范数误差 | 懒加载 load_ms | 首请求墙钟 ms | 热请求 min / median / p95 / max ms |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `embed_64` | 64 | embed_64-lower-2 .. embed_64-upper-64 | 0.999992633 | 8.756e-09 | - | 7.873 | 4.312 / 4.459 / 32.761 / 39.793 |
| `embed_128` | 128 | embed_128-lower-65 .. embed_128-upper-128 | 0.999993105 | 1.241e-09 | 19737.447 | 19747.103 | 6.86 / 7.088 / 27.992 / 33.178 |
| `embed_256` | 256 | embed_256-lower-129 .. embed_256-upper-256 | 0.999976210 | 9.147e-09 | 47938.498 | 47953.023 | 12.352 / 12.407 / 46.589 / 55.126 |
| `embed_512` | 512 | embed_512-lower-257 .. embed_512-upper-512 | 0.999968714 | 6.728e-09 | 1843.643 | 1874.428 | 29.099 / 29.404 / 84.823 / 98.586 |
| `embed_768` | 768 | embed_768-lower-513 .. embed_768-upper-768 | 0.999965071 | 8.031e-09 | 2260.163 | 2312.001 | 48.704 / 48.905 / 94.81 / 106.255 |
| `embed_1024` | 1024 | embed_1024-lower-769 .. embed_1024-upper-1024 | 0.999968237 | 5.406e-09 | 60359.496 | 60436.148 | 74.656 / 75.287 / 91.121 / 95.0 |
| `embed_1280` | 1280 | embed_1280-lower-1025 .. embed_1280-upper-1280 | 0.999958667 | 2.404e-09 | 1805.800 | 1906.438 | 96.366 / 97.922 / 112.764 / 114.729 |
| `winp1536_b512` | 1536 | winp1536_b512-lower-1281 .. winp1536_b512-upper-1536 | 0.999954380 | 8.591e-09 | 2237.500 | 2368.934 | 121.324 / 122.615 / 138.728 / 142.599 |
| `winp2048_b512` | 2048 | winp2048_b512-lower-1537 .. winp2048_b512-upper-2048 | 0.999939835 | 1.853e-09 | 1874.185 | 2056.836 | 178.165 / 178.839 / 212.858 / 221.199 |
| `winl3072_b512` | 3072 | winl3072_b512-lower-2049 .. winl3072_b512-upper-3072 | 0.999975108 | 9.762e-09 | 2123.401 | 2432.915 | 304.603 / 308.586 / 326.291 / 328.258 |
| `winl4096_b512` | 4096 | winl4096_b512-lower-3073 .. winl4096_b512-upper-4096 | 0.999967819 | 7.380e-09 | 3448.866 | 3899.743 | 434.015 / 434.083 / 451.625 / 453.574 |
| `winl6144_b512` | 6144 | winl6144_b512-lower-4097 .. winl6144_b512-upper-6144 | 0.999948519 | 7.531e-09 | 3467.867 | 4281.551 | 732.3 / 741.231 / 749.091 / 749.964 |
| `winl8192_b512` | 8192 | winl8192_b512-lower-6145 .. winl8192_b512-upper-8192 | 0.999926665 | 6.051e-09 | 2528.653 | 3626.215 | 1073.151 / 1075.13 / 1373.773 / 1406.955 |

- 懒加载：除启动主函数 `embed_64` 外，其余 12 个更长桶函数在每个服务进程中各懒加载 1 次（日志计数 `{"embed_64": 0, "embed_128": 1, "embed_256": 1, "embed_512": 1, "embed_768": 1, "embed_1024": 1, "embed_1280": 1, "winp1536_b512": 1, "winp2048_b512": 1, "winl3072_b512": 1, "winl4096_b512": 1, "winl6144_b512": 1, "winl8192_b512": 1}`）；所有懒加载行记录 `profile=fp16 compute_units=cpuAndNeuralEngine` 并复用同一个已编译 `.mlmodelc` 产物，不重复编译。
- 峰值常驻内存（服务 A 退出后父进程用标准库 `resource.getrusage(RUSAGE_CHILDREN).ru_maxrss` 读取，macOS 字节换算 KiB）：`1712880` KiB（约 `1672.7` MiB）；Core ML/ANE 运行时自有 wired 内存不在 `phys_footprint`，见包 README 说明。

### 执行设备与外部硬件观测

- Core ML 配置与全部懒加载日志：`MLComputeUnitsCPUAndNeuralEngine` / `compute_units=cpuAndNeuralEngine`、fp16 档位；启动 `embed_64` 计算计划：`ghost-ane-embed: compute plan: function=embed_64 ops=7551; neural_engine ops=4321 weight=1.000000; unassigned ops=3230 weight=0.000000`。
- 运行期外部观测：进程存活并完成全部 26 条边界、热请求、超长拒绝后执行 `ioreg -l -w0 -r -c H1xANELoadBalancer`，标记 `pid 58877, ghost-ane-embed` 命中 `True`（snippets=13），原始快照见 `t07-long-text-truncation.ane-ioreg-during.txt`。
- 硬件节点 `ioreg -l -w0 -r -c H11ANEIn`：`{"IOClass": "H11ANEIn", "CFBundleIdentifier": "com.apple.driver.AppleH16ANEInterface", "IOProviderClass": "AppleARMIODevice", "FirmwareLoaded": "Yes", "IONameMatch": "ane,t8132exclave", "ANEDevicePropertyNumANECores": "16", "ANEDevicePropertyTypeANEArchitectureTypeStr": "h17", "ANEDevicePropertyANEVersion": "256", "ANEDevicePropertyANEMinorVersion": "17", "ANEDevicePropertyBondedModeSupported": "0"}`，原始快照见 `t07-long-text-truncation.ane-ioreg-H11ANEIn.txt`。

## 超长默认拒绝（不静默截断）

- 输入：`" cat" * 8300`（33200 chars，sha256 `c435d498db5fc3e938f8f41e2586c269e51787fd3161a47b1ce0263af9a70151`）。
- 预期：`/tokenize` 报告真实 `8302` tokens；`/v1/embeddings` 返回 HTTP 400，错误含真实 token 数、`8192-token` 上下文上限与 `--allow-truncate` 提示，不返回向量。
- 实际：`/tokenize` HTTP 200，tokens=8302（首尾 ids [2, 5866, 5866, 5866, 5866, 5866, 5866, 1]）；`/v1/embeddings` HTTP 400，耗时 4.365 ms，响应：`{"error":"input is too long: 8302 tokens exceeds the configured 8192-token context limit; start the service with --allow-truncate to explicitly truncate the input"}`；含 embedding 字段 `False`（预期 False，no_embedding 检查 `True`）。
- 逐项检查：`{"tokenize_200": true, "tokenize_count_matches": true, "status_400": true, "error_real_count": true, "error_limit": true, "error_hint": true, "no_embedding": true}`；随后合法请求恢复：{"input": "hello world", "status": 200, "observed": {"model": "embeddinggemma-2", "function": "embed_64", "bucket_tokens": 64, "truncated": false, "original_tokens": 4, "prompt_tokens": 4, "total_tokens": 4, "dimension": 768, "all_finite": true, "l2_norm": 0.9999999947803728, "error": null}, "elapsed_ms": 359.504, "passed": true}。

## 显式截断（--allow-truncate）与实际用量

截断策略：保留 `<bos>` 与 `<eos>`，保留前 C-2 个正文 token，使模型实际评估 token 数恰为上限 C（`C>=2`）；`usage.prompt_tokens/total_tokens` 报告实际评估数 C，响应显式给出 `truncated=true` 与 `original_tokens`。`--allow-truncate` 对未超限输入不标记截断。

| 服务配置 | 输入 | 预期（状态/实际评估 usage/原 tokens/function/truncated） | 实际 HTTP | 实际 usage prompt/total | 实际 original_tokens | 实际 function/桶 | 实际 truncated | 官方截断参考余弦 | 最大绝对差 | 结果 |
| --- | --- | --- | ---: | --- | ---: | --- | --- | ---: | ---: | --- |
| 默认 `-c 0`(8192) + `--allow-truncate` | `" cat" * 8300`（8302 tokens） | 200 / 8192 / 8302 / winl8192_b512 / true；官方参考=截断后 `[bos]+8190 正文+[eos]` | 200 | 8192 / 8192 | 8302 | `winl8192_b512`/8192 | True | 0.999926665 | 1.350e-03 | PASS |
| `-c 128 --allow-truncate` | `" cat" * 198`（200 tokens） | 200 / 128 / 200 / embed_128 / true；官方参考=截断后 `[bos]+126 正文+[eos]` 即 embed_128 upper-128 | 200 | 128 / 128 | 200 | `embed_128`/128 | True | 0.999993843 | 4.569e-04 | PASS |

- 默认 8192 截断服务 `/props`：context_length=8192、allow_truncate=true、truncation_policy=explicit-truncate-to-context-limit；检查 `{"context_8192": true, "allow_truncate_true": true, "policy": true}`；服务 B 内未超限请求 `Hello world. `：实际 `{"model": "embeddinggemma-2", "function": "embed_64", "bucket_tokens": 64, "truncated": false, "original_tokens": 6, "prompt_tokens": 6, "total_tokens": 6, "dimension": 768, "all_finite": true, "l2_norm": 1.000000008745381, "error": null}`，检查 `{"status_200": true, "not_truncated": true, "original_equals_usage": true, "function_embed_64": true}`。
- 服务 B 日志懒加载行：`['ghost-ane-embed: gemma text bucket lazy-loaded: state=loaded function=winl8192_b512 profile=fp16 compute_units=cpuAndNeuralEngine bucket_tokens=8192 slots=1 artifact=/private/tmp/ghostane-t07-cache/coreml/e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e/EmbeddingGemma2Text.mlmodelc load_ms=1864.697']`；服务 D 退出码 `0`。

## 显式 -c/--ctx-size 边界（128）

- 服务 C `--ctx-size 128`（无截断）：`/props` HTTP 200，检查 `{"context_128": true, "max_8192": true, "allow_truncate_false": true}`。
- 正例：`embed_128-upper-128`（128 tokens）预期 200/embed_128/usage 128/truncated=false/cosine≥0.999；实际 HTTP 200、`{"model": "embeddinggemma-2", "function": "embed_128", "bucket_tokens": 128, "truncated": false, "original_tokens": 128, "prompt_tokens": 128, "total_tokens": 128, "dimension": 768, "all_finite": true, "l2_norm": 0.999999999744276, "error": null}`、官方余弦 `0.999993843`、耗时 2403.973 ms，检查 `{"status_200": true, "function_bucket": true, "usage_128": true, "not_truncated": true, "cosine_ge_min": true}`。
- 拒绝：`embed_256-lower-129`（129 tokens）预期 400 且含真实 `129 tokens`、`128-token`、`--allow-truncate`；实际 HTTP 400，响应 `{"error":"input is too long: 129 tokens exceeds the configured 128-token context limit; start the service with --allow-truncate to explicitly truncate the input"}`，检查 `{"status_400": true, "too_long": true, "real_count_129": true, "limit_128_token": true, "hint_allow_truncate": true, "no_embedding": true}`。
- 恢复：随后 `hello world` 实际 `{"model": "embeddinggemma-2", "function": "embed_64", "bucket_tokens": 64, "truncated": false, "original_tokens": 4, "prompt_tokens": 4, "total_tokens": 4, "dimension": 768, "all_finite": true, "l2_norm": 0.9999999947803728, "error": null}`，通过：`True`。

## CLI 验证

- `--help` 退出码 0，含 `-c/--ctx-size`、`--allow-truncate`、`8192`：True/True/True；完整输出见 `t07-long-text-truncation.help.txt`。

| 参数 | 预期退出码 | 实际退出码 | 实际诊断 |
| --- | ---: | ---: | --- |
| `-c 8193` | 2 | 2 | ghost-ane-embed: invalid value for '-c' / '--ctx-size': '8193' (expected integer 0-8192; 0 selects the model default) / Try 'ghost-ane-embed --help' for more information. |
| `-c -1` | 2 | 2 | ghost-ane-embed: invalid value for '-c' / '--ctx-size': '-1' (expected integer 0-8192; 0 selects the model default) / Try 'ghost-ane-embed --help' for more information. |
| `-c abc` | 2 | 2 | ghost-ane-embed: invalid value for '-c' / '--ctx-size': 'abc' (expected integer 0-8192; 0 selects the model default) / Try 'ghost-ane-embed --help' for more information. |
| `-c 1.5` | 2 | 2 | ghost-ane-embed: invalid value for '-c' / '--ctx-size': '1.5' (expected integer 0-8192; 0 selects the model default) / Try 'ghost-ane-embed --help' for more information. |
| `--ctx-size` | 2 | 2 | ghost-ane-embed: option '--ctx-size' requires a value / Try 'ghost-ane-embed --help' for more information. |
| `-c 64 -c 128` | 2 | 2 | ghost-ane-embed: option '-c' / '--ctx-size' cannot be given more than once / Try 'ghost-ane-embed --help' for more information. |
| `--allow-truncate --self-check -m /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane` | 2 | 2 | ghost-ane-embed: options '-c' / '--ctx-size' and '--allow-truncate' are only valid in serving mode / Try 'ghost-ane-embed --help' for more information. |

## 汇总与复现

- `summary.all_passed=True`；26/26 边界用例通过 `True`；13/13 桶函数全部实测；最小官方余弦 `0.999926665` ≥ 0.999。
- 超长默认 400 `True`；默认显式截断 `True`；`-c 128` 拒绝/恢复 `True`；`-c 128 --allow-truncate` `True`；源只读不变 `True`；CLI 非法参数全退出 2 `True`。
- 机器可读完整结果（含逐项输入、预期、实际向量与全部日志路径）：`docs/evidence/t07-long-text-truncation.json`；服务日志见同名 `.service-*.log`；硬件快照见 `.ane-ioreg-*.txt`。

```bash
# 1) 外部验收 venv 重新生成官方长文本参考（非引擎运行时依赖）
# /path/to/gemma-ref-venv/bin/python tools/gemma_embedding_reference/generate_long_reference.py \
#   --model-dir /path/to/google-embeddinggemma-2 --out-dir tools/gemma_embedding_reference/references/google-embeddinggemma-2
# 2) 真实引擎进程证据（缓存目录为可写目录，建议复用预热编译缓存副本；HOME 必须在 /tmp 可写本地卷）
# HOME=/tmp/ghostane-t07-home CFFIXED_USER_HOME=/tmp/ghostane-t07-home TMPDIR=/tmp/ghostane-t07-tmp \
# python3 tools/gemma_embedding_reference/collect_long_evidence.py --binary build/ghost-ane-embed \
#   --model-dir /path/to/junmo-k-embeddinggemma-2-ane --official-model-dir /path/to/google-embeddinggemma-2 \
#   --reference-dir tools/gemma_embedding_reference/references/google-embeddinggemma-2 \
#   --out-dir docs/evidence --prefix t07-long-text-truncation --cache-dir /path/to/warm-cache \
#   --home-dir /tmp/ghostane-t07-home --work-dir /tmp/ghostane-t07-work --baseline <base-commit>
```

范围：EmbeddingGemma 2 文本单条 raw 字符串，0/显式 -c 上下文与 --allow-truncate；不包含批量（T08）、messages、媒体、自检或 WeMM 长桶。
