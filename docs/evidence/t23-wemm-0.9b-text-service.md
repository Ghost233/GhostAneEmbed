# T23 WeMM 0.9B 正式文本服务证据

- 工单：GhostAneEmbed #29 [T23] WeMM 0.9B 正式文本服务（父项 Home Repo #13，用户故事 3、9、20）
- 分支 / 派单基准：issue/29-t23-wemm-text-serving，基线 97853b6
- 日期：2026-12-18 至 2026-12-19
- 主机：Apple M5 Pro（hw.model=Mac17,8），64 GiB 内存，macOS 27.2.1（build 26B131，arm64）
- 只读模型源：/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official（tencent/WeMM-Embedding-Omni-0.9B @ 027287f57de3d701f73361bfd35a141c997ebd81）；测试/服务运行前后目录条目、大小、mtime 完全一致，未写入源目录
- T19 官方参考：tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B（外部 PyTorch 2.14.1 / transformers 5.11.0 / numpy 2.5.3，manifest SHA-256 a75caca2…dac）
- T20 CPU FP32 参考：本次重新运行 --self-check 产出 t23-wemm-0.9b-text-service.t20-cpu-report.json（status=passed，profile=cpu-fp32-reference，device=cpu，ane_used=false）
- 验收环境：仅外部采集/复核脚本使用 /Volumes/外挂/cache/wemm-ref-venv/bin/python；ghost-ane-embed 运行时零 Python 依赖
- 机器可读主结果：docs/evidence/t23-wemm-0.9b-text-service.json；原始 HTTP 响应：docs/evidence/t23-wemm-0.9b-text-service.responses.json；服务日志：.service-cold.log、.service-warm.log、.trace-workload.log

## 1. 交付内容与范围

新增 src/wemm_ane_model.{h,cpp}（24 层混合主干 ANE+CPU 执行与 FP16 prepared 权重缓存）和 src/wemm_embedding.{h,cpp}（WeMM 模型目录识别/校验、EmbeddingBackend 引擎），扩展 src/ane_private.{h,mm}（常驻 LinearKernel：编译/加载一次、复用 IOSurface 与 _ANERequest、FP16 权重编码与 load_fp16），最小改动 src/main.cpp、src/embedding_http.{h,cpp}、src/cli.cpp、CMakeLists.txt。既有 src/wemm_weights.*、wemm_tokenizer.*、wemm_gdn.*、wemm_attention.*、embedding_http.*、私有 _ANEClient 动态加载路径全部复用；未引入第三套 JSON 解析器。

ghost-ane-embed -m <WeMM-0.9B-dir> 自动识别 WeMM 目录（config.json + model.safetensors + tokenizer.json，优先保留含 EmbeddingGemma2Text.mlpackage 的 Core ML 包），单进程单模型。--embedding、--embeddings 与省略开关走同一路径。

**范围边界（未提前实现）**：仅交付 64-token 短桶（含 WeMM 用户轮模板与末尾 <embedding>）的单条 raw 字符串 POST /v1/embeddings，以及 /health。T24 长上下文分块服务、T25a 任务前缀、T25b WeMM MRL 签名/维度、T25c 批量、T26/T27 GGUF/MLX 包、媒体输入均不在本单；相应请求显式拒绝或未实现。WeMM 服务下 /tokenize、/detokenize 显式返回 HTTP 501 与明确诊断（未冒充兼容）。

## 2. 输入版本、配置、实际档位与设备

- 源模型：BF16 safetensors（只读 mmap），24 层（18 linear_attention GDN + 6 full_attention 输出门控注意力），hidden 1024，intermediate 3584，GDN 16 heads × (128 key, 128 value)，卷积 kernel 4，全注意力 8 query / 2 KV heads × 256，rotary_dim 64，vocab 248078，embedding_token_id=248077，pooling_normalization=bf16_prefix，embedding_dimension=1024。
- 输入版本（manifest 与本次冷启动服务日志 source_weights_sha256 一致）：config.json SHA-256 10311c0e…6939（6280 bytes），tokenizer.json SHA-256 40e444c7…daf0（19990378 bytes），model.safetensors SHA-256 31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34（1921263018 bytes）；9 个源文件逐一 SHA-256/字节数与只读 manifest 核对。
- **实际执行档位**：profile=ane-fp16+cpu-fp32（报告/日志 ane-fp16，CPU 辅助 FP32）。ANE 权重 blob 与计算为 FP16，IOSurface I/O 为 FP32；权重源 BF16 经 FP32 精确解宽后按 FP16 舍入打包；GDN 状态、注意力 softmax 与所有轻量辅助保持 CPU FP32。
- **设备**：私有 AppleNeuralEngine.framework 通过 dlopen(RTLD_NOW|RTLD_LOCAL) 动态加载，_ANEClient sharedConnection、_ANEInMemoryModelDescriptor、_ANEInMemoryModel、_ANERequest、_ANEIOSurfaceObject 运行时解析；本机同型号/同系统 T22 证据中 _ANEDeviceInfo 为 has_ane=true, num_anes=1, num_ane_cores=16, architecture_type=h17g, product_name=macOS。otool -L build/ghost-ane-embed 无 AppleNeuralEngine 链接，nm -u 无其符号（.otool-L.txt）。
- 原生池化：取最后一 token final RMSNorm 的 hidden，按 bf16_prefix 先保留前 1024 维并转 bfloat16，再在 bf16 精度下 L2 归一化后输出 float32；未替换为 CPU FP32 归一化或外置池化。

## 3. 实际执行分布与同步/搬运开销

每次真实请求 POST /v1/embeddings 恰好执行 24 个 ANE 主干层、96 次常驻 kernel 评估（日志 ane_layers=24 ane_kernels=96）：

| 层型 | 数量 | ANE FP16 kernel（每层 4 个） | CPU FP32 辅助 |
| --- | ---: | --- | --- |
| GDN linear_attention | 18 | 融合输入投影 [qkv,z,b,a] 1024→8224；out_proj 2048→1024；mlp [gate,up] 1024→7168；mlp_down 3584→1024 | causal conv1d+SiLU、beta/g 衰减、16-head gated delta recurrence、gated RMSNorm+SiLU 门控、层间 RMSNorm/残差 |
| 全注意力 full_attention | 6 | 融合 [q,k,v] 1024→5120；o_proj 2048→1024；mlp [gate,up] 1024→7168；mlp_down 3584→1024 | q/k RMSNorm、partial RoPE、GQA 输出门控 softmax、层间 RMSNorm/残差 |

CPU 还负责原生 BPE 分词/模板渲染、只读 mmap 的 BF16→FP32 token embedding 查表、MLP SiLU(gate)*up、最终 RMSNorm 与原生 bf16_prefix 池化。没有 CPU 冒充 ANE 的静默回退路径：私有接口不可用时服务直接非零退出（见 §8）。

**同步与 I/O 测量口径**：每个 kernel 的 evaluateWithQoS 调用被单独计时（ane_eval_ms，同步等待返回，包含调度与同步开销）；调用前后 IOSurface 锁定、通道优先排布（pack）与结果解排（unpack）分别计时 ane_pack_ms、ane_unpack_ms；CPU 数学块单独计时 cpu_aux_ms；剩余为 other_ms；分词在 forward 外计时。未使用私有 perfStats 分离硬件内部时钟，故不把 ane_eval_ms 再拆成“纯硬件执行”与“驱动同步”。请求级均值分解与 token 长度相关（31 次样本）：

| case | tokens | forward 均值 ms | ANE eval 均值 | pack 均值 | unpack 均值 | CPU aux 均值 | lookup/final/other | ANE 主干部占比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| text-en-basic | 7 | 44.46 | 18.53 | 3.77 | 8.19 | 13.15 | 0.01 / 0.01 / 0.81 | 68.6% |
| text-zh-basic | 11 | 58.57 | 19.83 | 5.39 | 11.32 | 21.02 | 0.01 / 0.02 / 0.98 | 62.4% |
| text-mixed-short | 24 | 94.79 | 21.38 | 9.16 | 18.13 | 44.79 | 0.02 / 0.02 / 1.29 | 51.3% |

（ANE 主干部占比 = (eval+pack+unpack)/forward；CPU aux 占其余大部分；分词均值 0.04/0.07/0.09 ms。序列长度增大时 CPU 递推/注意力与 IOSurface 排布开销上升，ANE 评估仍保持 96 次/请求。）

## 4. 正例：真实短文本 HTTP / 官方与 CPU 对照（逐项输入/预期/实际）

启动命令（省略开关，真实服务）：

    ./build/ghost-ane-embed -m /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official --host 127.0.0.1 --port <free> --cache-dir /Volumes/外挂/cache/ghostane-t23-cache

预期：输入为 raw 字符串，原生 WeMM 用户轮模板加末尾 <embedding>（248077）；HTTP 200；model=wemm-embedding-omni-0.9b、object=list、usage.prompt_tokens==total_tokens==真实评估 tokens；data 恰 1 项、index=0、object=embedding、1024 个有限 float、无额外 encoding_format；bf16_prefix L2 范数误差 ≤ 0.005；对 T19 官方 PyTorch FP32 与 T20 CPU FP32 余弦均 ≥ 0.999（高精度源 FP16 门限）。

| case | 输入 raw | 预期 tokens | 实际 usage | 字段/维度/有限值 | 预期门限 | 实测余弦 T19 官方 | max_abs T19 | 实测余弦 T20 CPU FP32 | max_abs T20 | L2 范数 | 结果 |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| text-en-basic | hello world | 7 | 7/7 | 200，1 项，1024 有限 | 0.999 | **0.999880200351** | 0.001953125 | **0.999881693769** | 0.002197266 | 0.999968836 | PASS |
| text-zh-basic | 微信多模态嵌入模型 | 11 | 11/11 | 200，1 项，1024 有限 | 0.999 | **0.999906088653** | 0.001586914 | **0.999907636469** | 0.001586914 | 1.000102553 | PASS |
| text-mixed-short | GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。 | 24 | 24/24 | 200，1 项，1024 有限 | 0.999 | **0.999889235511** | 0.001708984 | **0.999888146774** | 0.001708984 | 1.000040831 | PASS |

- 三项均通过有限值、1024 维、L2 范数误差（最大 1.03e-4 ≤ 0.005）、usage 与字段检查；最小余弦对 T19 为 0.999880，对 T20 为 0.999882，均高于 0.999 门限。
- 原生 token 序列：tests/wemm_serving_tests 用引擎原生 WemmTokenizer 对三条输入渲染模板，逐 token 等于官方 <case>.npz 的 tokenization/input_ids，末位均为 248077。
- 请求选项：{"input":"hello world","model":"my-wemm-index","encoding_format":"float","input_type":"raw"} 实际 HTTP 200、model 回显 my-wemm-index、向量与默认响应逐值相同（vector_identical_to_default=true）。
- 外部独立复核（compare_serving_vectors.py，不经过引擎代码，读取保存的 HTTP 响应 + 官方 NPZ + T20 报告）退出码 0，输出 .external-compare.txt：summary cases=3 failures=0 min_cosine_official_t19=0.999880200351 min_cosine_t20_cpu=0.999881693769 threshold=0.999。

## 5. 加载期 503 → 就绪 200、请求拒绝与恢复

冷启动期间实际观测：首次 GET /health 为 HTTP 503 {"status":"loading"}，加载期共采样到 332 次 503 loading；加载期向 POST /v1/embeddings 发真实请求得到 HTTP 503 {"error":"model is loading"}；准备完成后 GET /health 为 HTTP 200 {"status":"ok"}（从进程启动到首个 200 实测 8638.6 ms，冷缓存运行）。热缓存启动首个 /health 同样为 503 loading，随后 200 ok（7145.1 ms）。

| 拒绝用例 | 请求摘要 | 预期 | 实际 HTTP / 错误 | 结果 |
| --- | --- | --- | --- | --- |
| batch-string-array | {"input":["hello","world"]} | 400，不支持批量，不截断/不静默丢弃 | 400 'input' must be a single string; batch input arrays are rejected in this build | PASS |
| empty-array | {"input":[]} | 400 | 400 同上 | PASS |
| messages | {"messages":[...]} | 400，不支持 messages | 400 'messages' is not supported in this build (use a single raw text input) | PASS |
| dimensions-mrl | {"input":"hi","dimensions":256} | 400，MRL 不在本单 | 400 'dimensions' is not supported in this build (MRL truncation is not implemented) | PASS |
| encoding-base64 | {"input":"hi","encoding_format":"base64"} | 400，仅 float | 400 encoding_format 'base64' is not supported; only 'float' is supported | PASS |
| input-type-query/document | input_type=query/document | 400，仅 raw/不自动任务前缀 | 400 ... only 'raw' is supported (task prefixes are not implemented) | PASS |
| unknown-field/malformed-json | 未知字段 nope / {not json | 400 | 400 unknown field 'nope' / invalid JSON: ... | PASS |
| missing-input/numeric-input | 缺 input / input:42 | 400 | 400 'input' is required and must be a string / 'input' must be a string | PASS |
| overlong-64-token-bucket | 80 个 word（原生模板后） | 400，报告真实 token 数 85 与 64 上限，不静默截断 | 400 input is too long: 85 tokens (native WeMM user-turn template plus trailing <embedding> marker) exceeds the 64-token short-text bucket; ... (no silent truncation) | PASS |
| GET /v1/embeddings | GET | 405 | 405 {"error":"method not allowed: use POST /v1/embeddings"} | PASS |
| /tokenize、/detokenize（WeMM） | POST | 明确未实现，不冒充兼容 | 501 tokenizer endpoints are not implemented for WeMM serving in this build; POST /v1/embeddings is available | PASS |

- 超长输入真实 token 数由外部 tokenizers 对同一原生模板独立计算为 85，与错误中的实际数字一致。
- 拒绝后恢复：全部拒绝之后再次发送 hello world 得 HTTP 200，向量与拒绝前基线逐值相同（vector_identical_to_baseline=true）；服务日志记录 rejected 行 tokens=85 limit=64，未触发跨请求状态泄漏（每请求在 CPU 上新建零状态）。

## 6. 准备、冷/热缓存启动、峰值内存与分位延迟

### 6.1 首次准备 vs prepared 权重缓存启动

--cache-dir 下 wemm-ane-fp16/<cache_key>/ 存放 96 个融合 FP16 权重 blob + manifest，并由 index-<model-realpath-hash>.json 索引；缓存键包含 wemm-ane-fp16-repack-v1、配置 SHA-256、只读 model.safetensors 完整 SHA-256、ane-fp16 档位与短桶长度 64。冷启动计算完整权重 SHA-256 并写 96 个 blob（本次 98 个缓存文件、995,243,587 bytes，约 949 MiB）；热启动检查源文件 size/mtime、索引/配置哈希以及 manifest 中全部 96 个 blob 尺寸后复用，不重新读取/融合 1.9 GB 源权重。私有 ANE in-memory model 编译/加载仍在每个进程内执行，不持久化编译产物。

| 指标 | 冷启动（cache miss） | 热启动（cache hit） |
| --- | ---: | ---: |
| cache 状态 | cache_hit=false, miss_prepared | cache_hit=true, hit |
| 进程启动 → /health 200 | 8638.6 ms | 7145.1 ms |
| total_prepare_ms（含分词器） | 8608.0 | 7111.6 |
| tokenizer_load_ms | 188.7 | 185.0 |
| weight_prepare_ms（源读取/融合/编码/staging 余量） | 2225.1 | 1575.8 |
| weights_hash_ms（1.9 GB 全量 SHA-256） | 1168.9 | 0.0 |
| cache_lookup_ms | 0.2 | 1.0 |
| cache_write_ms / cache_read_ms | 387.5 / 0.0 | 0.0 / 254.3 |
| ane_compile_ms（96 kernel 累计） | 3881.1 | 4381.0 |
| ane_load_ms（96 kernel 累计） | 737.6 | 704.7 |
| 准备完成时进程峰值 RSS（ru_maxrss） | 1064.6 MB | 262.5 MB |
| 请求后进程峰值 RSS | 1270.9 MB | 315.1 MB |

说明：prepared 缓存使本次热启动省去 1.17 s 整文件哈希、约 0.65 s 源权重读取/融合/FP16 编码，并少写 387.5 ms 缓存（热读 254.3 ms），合计约 1.95 s 的准备工作量；实际 ready wall 差 1.49 s，因私有 ANE 编译本身存在数百毫秒波动（冷/热 96 kernel 累计编译 3881 vs 4381 ms）。热启动进程 RSS 显著更低，因为跳过大张量 FP32 解宽/融合暂存；ANE 模型权重由系统私有 ANE 服务/驱动管理，不计入进程 ru_maxrss。这里只记录同条件单次观测，不作优化收益或性能上限宣称。

### 6.2 kernel 编译/加载分项（冷启动日志，L=64）

| kernel 类型 | 数量 | 形状 | compile 均值 (最小/最大) ms | load 均值 ms |
| --- | ---: | --- | --- | ---: |
| gdn_in_proj | 18 | 1024→8224 | 53.8 (41.5/87.5) | 7.5 |
| gdn_out_proj | 18 | 2048→1024 | 31.8 (24.5/103.2) | 8.4 |
| attn_qkv_proj | 6 | 1024→5120 | 39.6 (33.2/45.8) | 10.4 |
| attn_o_proj | 6 | 2048→1024 | 30.2 (25.0/43.7) | 12.9 |
| mlp_gate_up | 24 | 1024→7168 | 45.9 (35.8/66.2) | 6.6 |
| mlp_down | 24 | 3584→1024 | 34.2 (29.8/48.2) | 6.5 |

逐 kernel 96 行明细见 .service-cold.log（wemm kernel 001/096 … 096/096），每行记录实际 compile/load 毫秒；总 compile/load 与 prepared 行一致。

### 6.3 短请求分位延迟与单流有效吞吐（31 样本/例，预热 1 次/例后）

| case | 客户端 p50 / p95 / p99 ms | 服务端 total p50 / p95 / p99 ms | 客户端均值 ms | 单流有效吞吐（1/客户端均值） |
| --- | --- | --- | ---: | ---: |
| text-en-basic (7 tok) | 44.38 / 49.08 / 51.59 | 43.78 / 48.33 / 50.38 | 45.26 | 22.1 req/s |
| text-zh-basic (11 tok) | 59.05 / 62.30 / 66.19 | 58.24 / 61.56 / 65.09 | 59.43 | 16.8 req/s |
| text-mixed-short (24 tok) | 94.14 / 106.69 / 106.94 | 93.43 / 105.91 / 106.13 | 95.64 | 10.5 req/s |

- 服务端与客户端延迟差约 0.5–0.9 ms（loopback HTTP/JSON 序列化与连接）。
- 就绪后首个冷启动请求：真实服务端 forward_ms=80.75, total_ms=81.82（tokens=7，首次 ANE eval 36.68 ms 相对热均值 18.53 ms 偏高，属首次调用/缓存冷态波动）；热启动服务的一个已就绪请求 forward_ms=115.47（视系统调度波动）。分位表基于预热后的 31 次样本，避免把首个冷请求混入稳态分位。
- 批量服务属 T25c 未实现，本表只给单进程单请求串行的有效吞吐；不宣称批量吞吐/长文本/媒体耗时。主机上同时存在其他 worktree 验收活动，延迟为本次单机观测，不作绝对性能上限。

## 7. 真实 ANE 硬件执行证据（独立进程外 IOReport）

工具：build/ane_trace（tools/ane_trace/ane_trace.cpp，dlopen("/usr/lib/libIOReport.dylib")，无 root、无 Python），间隔 50 ms、启动前 idle 基线 300 ms。三条命令实际退出码均 0，子进程退出码均 0：

    ./build/ane_trace --interval 50 --idle-ms 300 --output docs/evidence/t23-wemm-0.9b-text-service.trace-sleep-control.json -- /bin/sleep 1
    ./build/ane_trace --interval 50 --idle-ms 300 --output docs/evidence/t23-wemm-0.9b-text-service.trace-t20-cpu-control.json -- ./build/ghost-ane-embed -m /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official --self-check --reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B --self-check-output build/t23_trace_t20_cpu_control.json
    ./build/ane_trace --interval 50 --idle-ms 300 --output docs/evidence/t23-wemm-0.9b-text-service.trace-wemm-service.json -- /Volumes/外挂/cache/wemm-ref-venv/bin/python tools/wemm_serving_reference/service_trace_workload.py --exe ./build/ghost-ane-embed --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official --cache-dir /Volumes/外挂/cache/ghostane-t23-cache --log docs/evidence/t23-wemm-0.9b-text-service.trace-workload.log --requests-per-case 10 --ready-idle-ms 1500

| 采集 | 窗口 | ANE L0 RD/WR events | ANE L1 RD/WR events | SOC-NI8 ANE UP | SOC-NI9 ANEXL U | ANE-DCS-BW F1 | F2 / F3 / F5 / F6 / F7 | ANE-LNK VMAX |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| sleep 控制 | idle 333.9 ms | 0 | 0 | 0 | 0 | 8,049,856 | 0/0/0/0/0 | 0（仅 VMIN 8,049,857） |
| sleep 控制 | workload 1134.8 ms | 0 | 0 | 0 | 0 | 26,209,362 | 0/0/0/0/0 | 0（仅 VMIN 26,209,362） |
| T20 CPU 自检控制 | idle 340.6 ms | 0 | 0 | 0 | 0 | 8,181,166 | 0/0/0/0/0 | 0（仅 VMIN 8,181,163） |
| T20 CPU 自检控制 | workload 3935.3 ms | 0 | 0 | 0 | 0 | 93,399,080 | 0/0/0/0/0 | 0（仅 VMIN 93,399,076） |
| **WeMM 真实服务（冷缓存）** | idle 333.9 ms | 0 | 0 | 0 | 0 | 8,049,856 | 0/0/0/0/0 | 0（仅 VMIN 8,049,857） |
| **WeMM 真实服务（冷缓存）** | workload 12500.8 ms（122 samples） | **48,274** | **48,274** | **3,899** | **3,829** | 233,773,009 | **25,858,537 / 15,455,562 / 15,231,659 / 8,623,443 / 38,230** | **28,883,821**（LNK0；LNK1 27,644,143；VMIN 233,777,919；VOVD 36,126,705） |

- WeMM workload 共 17 个选中通道活动（AF BW 与 DCS BW 下的 ANE L0 RD/WR/RD+WR、L1 RD/WR/RD+WR 各 48,274；SOC-NI ANE UP/ANEXL U；ANE-DCS F2+；ANE-LNK VMAX/VOVD）。sleep 与 T20 CPU 控制及所有 idle 基线都只有 ANE 空闲态 F1/VMIN 三通道，L0/L1、SOC-NI、F2+ 全为 0。
- 真实服务窗口内 service_trace_workload.py 实测 ready_ms=8173.8，就绪后已加载空闲 1.5 s，再发送 30 次短文本真实向量请求（10 次 × 3 官方输入）全部成功、1 次超长拒绝 HTTP 400、服务 SIGTERM 退出码 0。interval 时间线（trace-wemm-service.json.workload_window.intervals）显示：t=1.60–9.7 s 是 96 个 ANE kernel 编译/加载活动簇（L0/L1 RD/WR 持续，SOC-NI ANE UP 偶发）；t=9.75–12.25 s 请求评估阶段出现持续 SOC-NI8 ANE UP / SOC-NI9 ANEXL U（每 250 ms 合计最高 575/584，总量 3,899/3,829）。独立整机计数与真实服务响应/日志交叉证明主干线性投影/MLP 确实经过 ANE 硬件，而非退回 CPU。
- 边界：IOReport 为全机计数，不是进程内断言；通过同窗口 idle 基线、sleep 与 T20 CPU 对照排除噪声。其他 worktree/系统后台可能贡献少量噪声，重放需保持主机相对空闲并检查基线通道。

## 8. 私有 ANE 不可用诊断与隔离

| 负例 | 命令环境与预期 | 实际结果 | 证据文件 |
| --- | --- | --- | --- |
| 缺失私有框架 | GHOSTANE_ANE_LIBRARY_PATH=<tmp>/missing/AppleNeuralEngine.framework/AppleNeuralEngine，真实服务 -m <WeMM>；预期非零退出，点名 stage=dlopen 与路径，不 ready、不回退 CPU | 实际退出码 1，未超时（429.6 ms）；stderr 含 failed to load embedding model ... WeMM 24-layer ANE trunk preparation failed: ANE private backend error [stage=dlopen]: ... (private AppleNeuralEngine backend unavailable or failed; WeMM ANE segment/serving never falls back to CPU; Core ML and T01/T02/T20 reference paths are unaffected)；无 embedding engine ready | .negative-dlopen.txt |
| 缺私有类库 | GHOSTANE_ANE_LIBRARY_PATH=/usr/lib/libSystem.B.dylib；预期非零退出，点名 stage=resolve_classes 与缺失类 | 实际退出码 1，未超时（432.4 ms）；stderr 含 stage=resolve_classes ... missing: _ANEClient _ANEInMemoryModelDescriptor _ANEInMemoryModel _ANERequest _ANEIOSurfaceObject ... never falls back to CPU；无 ready | .negative-resolve_classes.txt |

- 两者均无 CPU 冒充正式 ANE 成功的 ready/200 状态；服务退出码 1 由主循环 load_failed 路径返回。
- 不静态链接私有框架（otool -L / nm -u 已记录），Core ML Gemma 服务与 T20/T22 CPU 自检路径不受影响；全量 ctest 中 embedding_blackbox、wemm_selfcheck、wemm_ane_segment、wemm_chunk_state 均通过（见 §10）。
- 只读源：t23-wemm-0.9b-text-service.json 中 model.source_read_only_unchanged=true；wemm_serving_tests 亦对模型目录条目/大小/mtime 前后快照断言一致。

## 9. 自动化测试与重放记录

| 命令 | 真实退出码 | 结果 / 证据文件 |
| --- | ---: | --- |
| cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DWEMM_MODEL_DIR=<WeMM> -DGHOSTANE_GEMMA_COREML_DIR=<gemma-package> -DGHOSTANE_GEMMA_GGUF=<gguf> | 0 | 配置成功（模型路径仅来自命令行/环境，无源码硬编码；测试缓存目录均为空默认 CACHE + 环境变量回退） |
| cmake --build build -j 8 | 0 | 全部目标构建成功，无新增编译警告 |
| ctest --test-dir build --output-on-failure | 0 | **11/11 passed**（含既有 10 组与新 wemm_serving；gemma_tokenizer_blackbox 本机提供 GGUF 后通过，非 skip）；.ctest.txt |
| ./build/wemm_serving_tests ./build/ghost-ane-embed <WeMM> <ref> | 0 | **156 checks, 0 failures**；.tests.txt |
| ./build/embedding_http_tests | 0 | 50 checks, 0 failures（含 WeMM 1024 维/拒绝契约） |
| 外部采集 collect_evidence.py --exe ./build/ghost-ane-embed --model-dir <WeMM> --cache-dir /Volumes/外挂/cache/ghostane-t23-cache --prefix t23-wemm-0.9b-text-service --samples 31 | 0 | 冷/热真实服务、官方/T20 对照、拒绝/恢复、延迟、缓存、负例全部产出；.json 等 |
| 外部独立复核 compare_serving_vectors.py --responses ... --reference-dir ... --cpu-report ... --profile fp16 | 0 | 3/3 PASS；最小余弦 0.999880/0.999882；.external-compare.txt |
| ./build/ane_trace ... -- /bin/sleep 1 | 0 | child_exit=0，仅空闲 F1/VMIN；.trace-sleep-control.json |
| ./build/ane_trace ... -- <T20 --self-check> | 0 | child_exit=0，仅空闲 F1/VMIN；.trace-t20-cpu-control.json |
| ./build/ane_trace ... -- <service_trace_workload.py> | 0 | child_exit=0，17 个 ANE 活动通道/48,274 L0、L1 events/F2+、VMAX；.trace-wemm-service.json、.trace-wemm.stdout.txt、.trace-workload.log |
| GHOSTANE_ANE_LIBRARY_PATH=<missing> ghost-ane-embed -m <WeMM> / /usr/lib/libSystem.B.dylib | 1 / 1 | stage=dlopen / stage=resolve_classes，不 ready；.negative-*.txt |
| otool -L build/ghost-ane-embed | 0 | 无 AppleNeuralEngine；.otool-L.txt |
| ./build/ghost-ane-embed --help | 0 | 新 WeMM 服务/缓存/范围说明；.help.txt |

wemm_serving_tests 覆盖：--help；原生模板 token ids 与官方 tokenization/input_ids 逐 token 相等且末位 248077；T20 CPU 报告生成；真实服务加载期 /health 首次 503 loading、加载期 embeddings 503、就绪 200；三次官方输入对 T19/T20 余弦 ≥ 0.999、有限值、1024 维、bf16_prefix 范数误差、usage、字段；显式 model 回显/encoding_format float/input_type raw 向量相同；全部拒绝与拒绝后恢复向量逐值相同；冷启动 miss_prepared 与 flags 启动 cache_hit=true；--embedding、--embeddings 与省略开关行为/向量一致；两个私有 ANE 不可用负例退出码 1 与诊断字段；只读源快照。

复现全部证据的命令见 tools/wemm_serving_reference/README.md。重放前删除缓存目录仅用于得到冷启动 miss 证据（/Volumes/外挂/cache/ghostane-t23-cache 不属于仓库/源模型目录）。

## 10. 未决、边界与已知限制

- **范围**：仅 64-token 短桶单条 raw 文本，MRL 维度/每项维度未实现（T25b），批量未实现（T25c），长上下文/分块递推状态未实现（T24），任务前缀未实现（T25a），GGUF/MLX 打包未实现（T26/T27），媒体塔未接入；/tokenize 与 /detokenize 在 WeMM 服务下 501。
- **私有接口**：AppleNeuralEngine.framework 为未公开私有接口，可能随 macOS 更新变化；实现通过运行时探测与逐阶段 stage=... 非零诊断限定失败，不静默回退 CPU。
- **缓存**：prepared 缓存持久化 96 个 FP16 权重 blob（约 949 MiB），热启动依赖源 model.safetensors 的 size/mtime 门禁 + config.json SHA-256 + manifest/索引校验；若源内容被替换但保持相同 size/mtime，热启动可能复用旧 blob（官方源只读；强制重建可删除缓存目录）。私有 ANE in-memory model 编译/加载为进程内执行，无跨进程编译产物缓存，因此热启动仍耗时约 7 s 且受 ANE 编译抖动影响。缓存目录不可写时自动无缓存无损运行。
- **性能口径**：分位延迟/吞吐为单机单次观测，主机同时运行其他 worktree 验收任务，不是绝对性能基准；批量吞吐、长文本/媒体耗时留给对应工单；T23 仅以同条件测量记录 ANE 主干部占比与同步/打包/解包开销，不宣称已做优化收益。
- **IOReport**：整机计数器无按进程/root 归属，通过 idle 基线、sleep、T20 控制与真实服务响应对照支撑归因；后台 ANE 噪声可能影响短窗口，重放需检查基线。
