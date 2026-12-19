# GhostAneEmbed

以 ANE 为主的独立多模态嵌入原生服务（C++20 / Objective-C++，CMake）。
规格与决策见 [docs/specs/ane-embedding.md](docs/specs/ane-embedding.md)、[docs/adr/](docs/adr/) 与 [GLOSSARY.md](GLOSSARY.md)。

## 构建与运行

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build -j
```

当前阶段已实现 T01 服务壳、T02 原生 Gemma 分词器、T03 EmbeddingGemma 2 单条短文本 Core ML / ANE 向量服务、T04 实例绑定与 `-a/--alias` 别名、T05a EmbeddingGemma 2 官方任务前缀路由（raw / query / document 与官方 `prompt_name`）、T05b 原生池化约束（`--pooling` 仅接受模型原生策略、拒绝语义覆盖、`/props` 暴露真实池化信息）、T06 维度与索引签名、T07 EmbeddingGemma 2 长文本长度桶选择（至 8192 tokens、`-c/--ctx-size`、`--allow-truncate` 与默认超长拒绝）、T08 EmbeddingGemma 2 字符串数组批量文本（逐项独立评估、保序隔离与 usage 求和）、T33 有序文本消息与嵌套消息批次（`messages` 单组/嵌套组分别形成一个或按序多个独立样本、与 `input` 互斥、拒绝与恢复）、T35 EmbeddingGemma 2 交错多图文档（扁平有序多图/图文交错、`messages` 图文内容段单组/多组、扁平图文与纯文本混批、按总序列自动路由 `embed_512`…`winl8192_b512`、>8192/超上下文显式 400）、T09a `-np/--parallel` 并发请求隔离与工作线程池、T09b `-to/--timeout` 连接读写超时与恢复、T10 `--api-key` / `--api-key-file` 服务鉴权、T11 `--metrics` 可选 Prometheus 运行指标、T13a 自动编译与内容寻址缓存、T13b 独立离线预打包（`--pack-only` 不监听端口完成准备/完整性校验并以结构化 JSON 报告，完整包可被后续服务直接热缓存复用）、T14 Gemma 原始 safetensors 零 Python 原生转换、T15 EmbeddingGemma 2 高精度 GGUF（F16/BF16）只读导入与原生 Core ML 转换、T16a EmbeddingGemma 2 GGUF Q8_0（FP16 scale + int8 qs 块量化）只读 mmap 反量化与原生 Core ML 转换、T16b EmbeddingGemma 2 GGUF K 系列（Q2_K/Q3_K/Q4_K/Q5_K/Q6_K 超块及 Q8_0/F16/F32 混合源，含真实 Q4_K_M/Q5_K_M/Q6_K/Q3_K_M/Q2_K 与 Q4_K_M+Q8_0 混合布局）原生反量化与转换、T17 EmbeddingGemma 2 MLX affine（2/3/4/5/6/8 位、group 32/64/128、逐模块覆盖）只读导入与零 Python 原生反量化/转换、T18a EmbeddingGemma 2 MLX MXFP4/MXFP8（OCP E2M1/E4M3、group_size=32、UE8M0 共享尺度、无 biases、逐模块覆盖含混合 affine/false）只读导入与零 Python 原生反量化/转换、T27 WeMM-Embedding-Omni-0.9B MLX affine 文本包导入（复用 T17 连续位流反量化核、逐层/混合精度校验、source_dtype 隔离缓存与 IndexSignature、私有 ANE FP16 执行与 bf16_prefix MRL）、T23 WeMM-Embedding-Omni-0.9B 私有 ANE 二十四层混合主干短文本向量服务、T25a WeMM 数据驱动输入任务语义（config prompts、raw/query/document/prompt_name、官方 `_plain_text` 拆包幂等与真实 token 预算）、T25b WeMM MRL 维度与逐维 IndexSignature 输出、T25c WeMM-Embedding-Omni-0.9B 字符串数组批量文本（逐项全新零初始化 GDN/attention 状态、保序隔离、整批拒绝与立即恢复、MRL 维度协同）、T28 `--ane-quant original`（默认）与显式 `fp16` 档位隔离、T29a Core ML EmbeddingGemma 2 官方 safetensors 原生 `--ane-quant w8a16`（线性权重每输出通道对称 int8 MIL `constexpr_affine_dequantize`、fp16 激活、独立缓存/签名、真实服务精度/体积/延迟/内存/ANE 归属证据）、T29b WeMM 私有 ANE 原生 W8A16（按输出通道对称 int8 权重 + fp16 激活、MIL `constexpr_affine_dequantize` 原生解压、独立 `wemm-ane-w8a16` 缓存/签名）、T32 显式 `--ane-quant auto` 按可重放实测记录筛选精度合格的实际档位并在无验证数据时回落保真路径，以及 T34 EmbeddingGemma 2 单图与图文联合服务（懒加载视觉塔、本地图片路径 / data URI、禁止远程下载）、T45a Gemma 视觉包自动转换（官方只读 safetensors 零 Python 原生生成 `vision_140` + `vision_280` 多函数 ML Program、内容寻址缓存与失效重建、缺权 501 降级）、T37 Gemma 视频视觉编码（AVFoundation 原生离线解码本地 MP4/MOV、官方 fps=1/max_frames=32/uniform/140 soft tokens 规则、懒加载 `vision_140` 与按序列长度选择文本桶至 8192）。T39a 增加 `--preload-all`：默认仍按需懒加载媒体塔，显式开启时在 `/health` 就绪前预加载全部可用 EmbeddingGemma 2 视觉/音频塔与共享多模态 `embed_512` 文本桶；`/props`、`/v1/models` 的 `modality_towers` 与 `/metrics` 的 `ghostane_modality_tower_*` 字段由真实塔生命周期回调驱动，缺失塔明确标记 `unavailable`。

- `-m/--model <embeddinggemma-2-F16.gguf|embeddinggemma-2-BF16.gguf|embeddinggemma-2-Q8_0.gguf|embeddinggemma-2-{Q2_K,Q3_K_M,Q4_K_M,Q5_K_M,Q6_K,Q4_K_M-mix-Q8_0}.gguf>`：完整的 F16/BF16 高精度或 Q8_0/K 系列量化 GGUF（含张量）自动读取只读 GGUF 元数据/张量命名空间并原生转换为 Core ML `embed_64` 文本包（Q8_0 与 K 系列超块经只读 mmap 原生反量化），提供 `/tokenize`、`/detokenize` 与真实 `/v1/embeddings`（加载期 `/health` 503 loading，就绪 200 ok）；仅含元数据、`tensor_count=0` 的 GGUF 保持 T02 分词器模式（`/tokenize`、`/detokenize` 可用，`/health` 保持 `503 {"status":"not_loaded"}`，`/v1/embeddings` 返回 503）。
- `-m/--model <model-dir>`：加载兼容的 EmbeddingGemma 2 Core ML 包与外置词表，提供真实 `POST /v1/embeddings`（单条或字符串数组批量文本；多函数包按上下文/实际 token 数选择 `embed_64` … `winl8192_b512` 长度桶，默认上限 8192 tokens）。目录需包含：
  - `EmbeddingGemma2Text.mlpackage`：fp16 ML Program、多函数包（至少含 `embed_64`，输入签名 `inputs_embeds[1,64,512]`、`global_bias/local_bias[1,1,64,64]`、`pool[8,64]` 均为 float16，输出 `embedding[8,768]` float32）；
  - `embeddings.bf16`：262144 × 512 小端 BF16 外置嵌入表（268435456 字节）；
  - `tokenizer.json`：官方 EmbeddingGemma 2 tokenizer（BPE + byte fallback + `<bos>`/`<eos>` post-processor；vocab 262144、merges 514906、added 24）。
  可直接使用兼容的社区包 `junmo-k/embeddinggemma-2-ane` 的上述文件；源目录只读，不修改、不入库。
- `-m/--model <mlx-affine-dir>`：MLX affine 量化 EmbeddingGemma 2 目录（`config.json` 含 `quantization` 或等值 `quantization_config`，`bits` 为 2/3/4/5/6/8、`group_size` 为 32/64/128、`mode=affine`，`model.safetensors` 中量化模块为 `U32` 打包 `weight` + `F32`/`F16`/`BF16` `scales`/`biases`，`tokenizer.json` 官方分词器；自动检测）。原生 C++/ObjC++ 在 CPU 以 FP32 反量化后复用 T14/T15 共享 Core ML `embed_64` 构图与内容寻址缓存，生成 `EmbeddingGemma2Text.mlpackage`、`embeddings.bf16`、`tokenizer.json`、`conversion_report.json`；源目录保持只读，运行时不需要 MLX 或 Python。详见下方「T17 MLX affine 量化导入」。
- MLX MXFP4/MXFP8 目录同样按 `config.json` 的 `quantization`/`quantization_config` 自动识别：`mode=mxfp4`（`bits=4`、OCP E2M1）或 `mode=mxfp8`（`bits=8`、OCP E4M3FN），必须 `group_size=32`，`model.safetensors` 中量化模块为 `U32` 打包 `weight` + `U8` UE8M0 共享指数 `scales`（`[rows, cols/32]`）且无 `biases`；逐模块覆盖支持 `false` 保留 BF16 高精度、`true` 默认与对象（`mxfp4`/`mxfp8`/`affine` 混合）。`source_dtype` 为 `mlx-mxfp4-g32`、`mlx-mxfp8-g32` 或 `mlx-mxfp-mixed`；`nvfp4` 留给 T18b 并显式拒绝。详见下方「T18a MLX MXFP 导入」。
- `-m/--model <wemm-mlx-affine-dir>`：WeMM-Embedding-Omni-0.9B 的 MLX affine 量化**文本包**（`config.json` 同口径 `quantization`/`quantization_config` 与逐模块覆盖，`model.safetensors` 仅含 `model.language_model.*` 文本主干张量，`tokenizer.json`、可选 `config_sentence_transformers.json`；自动检测，无需新增参数）。原生 C++/ObjC++ 复用 T17 `gemma_mlx_decode_affine` LSB 连续位流反量化核，在 FP32 中反量化后直接融合/编码为 WeMM 私有 ANE 24 层 FP16 权重缓存（`wemm-ane-fp16-repack-v3`），保留 `ane-fp16+cpu-fp32` 实际档位与 `bf16_prefix` MRL `[64,128,256,512,1024]`；源目录只读，运行时不需要 MLX 或 Python。详见下方「T27 WeMM MLX affine 文本包导入」。
- `-mm, --mmproj <path>` 或模型目录内自动发现（`EmbeddingGemma2Vision.mlpackage` + `position_embeddings.f16`）：启用 EmbeddingGemma 2 图像/图文与视频视觉能力。视觉包为同一社区包的多函数 FP16 ML Program（`vision_70/140/280`；图片默认 `vision_280`，视频帧使用 `vision_140`，均为 `MLComputeUnitsCPUAndNeuralEngine`）。启动时只加载文本塔与校验视觉资源是否存在；视觉函数在首次需要时按内容寻址缓存各自懒编译/加载（图片 `vision_280`，视频帧 `vision_140`），图片序列使用同一文本多函数包的 `embed_512`（512-token bucket）并按需懒加载，视频按序列行数选择最小可用 fp16 文本函数（`embed_128..1280`、`winp1536/2048` 或 `winl3072..8192`）。没有视觉资源的模型目录仍以纯文本模式正常启动（`modalities=["text"]`），图片与视频请求返回明确 HTTP 501；视觉资源可用时 `/props` 与 `/v1/models` 准确声明 `modalities=["text","image","video"]`，启动日志保持 `state=lazy-unloaded`（`vision_280` 图片 / `vision_140` 视频帧），直到首次使用才出现对应 `gemma vision tower ready: state=lazy-loaded` 与 `compute plan: function=vision_140|vision_280`。
- 未传 `-m`：保持 T01 服务壳，`/health` 返回 503 `not_loaded`，`/tokenize`、`/detokenize` 与 `/v1/embeddings` 均返回 503。
- `-a, --alias <name>`：**仅服务模式**的实例级模型别名（T04）。别名只标识当前进程；一个进程始终只加载 `-m` 指定的一个模型，不支持进程内多模型或热切换。别名非空、不得包含控制字符/换行/Unicode 行分隔符或非法 UTF-8，重复 `-a/--alias` 以退出码 2 拒绝；详见下方「实例绑定与别名（T04）」。

T03 实际执行档位与设备：

- 权重/计算图：`junmo-k/embeddinggemma-2-ane` 的 fp16 ML Program（`compute_precision FLOAT16`），使用 `MLComputeUnitsCPUAndNeuralEngine`；`embed_64` 在 `cpuAndNeuralEngine` 计算计划下全部加权算子首选 `neural_engine`，并在运行时由 IOKit 记录 `ghost-ane-embed` 进程的 `H1xANELoadBalancerDirectPathClient` 客户端。
- 启动时自动准备编译缓存（T13a）：缓存根优先级严格为 `--cache-dir <dir>` > 环境变量 `GHOST_ANE_EMBED_CACHE_DIR` > 独立默认用户缓存 `$HOME/Library/Caches/GhostAneEmbed`（随后回退 passwd 主目录，最后 `/tmp/GhostAneEmbed`）；帮助文本与本节均列明该优先级，原始模型目录始终只读。
- `-np, --parallel <n>`：并发请求隔离开关（T09a，正整数 `1-64`，默认 `1`；`-np` 与 `--parallel` 等价）。最多 n 个已完整解析的 `POST /v1/embeddings` 同时在分发工作线程中执行；连接读取/解析与响应写出在有界 I/O 连接线程上并发运行。`/health`、`/props`、`/v1/models`、`/tokenize`、`/detokenize`、`/metrics` 与未知路由直接在连接线程执行，不进入推理队列，因此慢读连接与饱和 embedding lane 不会阻塞健康/指标/属性请求，也不会虚增队列深度。默认 `1` 保持 embedding 推理串行（兼容 T09b 的慢写后恢复行为）；`n>1` 时至多 n 个 embedding 处理器并发执行。Gemma 视觉塔与首个图片请求触发的 `embed_512` 懒加载由互斥保护并只加载一次；WeMM 共享状态 ANE kernel 在嵌入调用处串行保护。`0`、负数、小数、越界、非数字、缺值、空值或重复传参及非服务模式使用均以退出码 2 报用法错误。详见下方 T09a 章节。
- `-to, --timeout <seconds>`：每个已接受 HTTP 连接的读写超时秒数（正整数 `1-86400`，默认 `600`，与 llama-server 默认一致；`-to` 与 `--timeout` 等价）。请求读取（请求头与请求体共用从 accept 起算的一个绝对截止时间，覆盖只发送半截头/半截 body 以及持续滴流但不空闲的慢读）或响应写出（从开始写响应起算的绝对截止时间，覆盖不读取响应导致 socket 发送缓冲填满的慢写）到达截止时间时，服务端记录 `http_server: connection timeout phase=...` 日志并主动关闭该连接、回收资源，不调用业务处理（请求读取超时）也不占用分发工作线程；T09a 起连接读取与处理器分发解耦，慢读连接只占用其 I/O 线程。超时结束后下一条正常请求立即恢复编码；默认 `-np 1` 的 embedding 推理仍串行，慢写仍占用当前分发 worker 到写截止时间。`0`、负数、小数、越界、非数字、缺值或重复传参均以退出码 2 报用法错误。
- 首次启动（缓存缺失）调用 `MLModel.compileModelAtURL` 一次，将编译产物与 `manifest.json` 原子发布到 `<cache-root>/coreml/<cache-key>/`。缓存键是内容寻址 SHA-256：覆盖只读源目录所有常规文件（含包内 `Manifest.json`、`model.mlmodel`、`weight.bin`、`embeddings.bf16`、`tokenizer.json`）的逐文件大小与内容 SHA-256 聚合指纹、模型名、功能名 `embed_64`、桶 `64` tokens、compute units `cpuAndNeuralEngine`、实际档位 `fp16`、请求模式 `requested_quant`（T28：`original`/`fp16`）与 OS 版本。
- 再次启动先校验 `manifest.json` 的格式、cache key、源指纹与文件清单、配置/档位/OS 及 artifact 每个文件的字节数与 SHA-256；校验通过（cache hit）直接从缓存加载，不调用 `compileModelAtURL`，也不改写 manifest/artifact。源或配置变化会选中新条目或触发失效重编译；缺失/损坏的 manifest 或 artifact、以及“manifest 有效但 Core ML 加载失败”的情况会带明确诊断安全重建（临时 staging 目录编译，原子替换 artifact 并 fsync+rename 写 manifest）；不可写缓存路径以非零退出并报告缓存路径与原因。
- 离线预打包（T13b）：`--pack-only` 在不构造 HTTP 服务器、不绑定/监听任何端口的前提下完成转换/编译/缓存发布与完整性校验（源包必填文件、auto 发现的媒体资源完整性、manifest/artifact/generated 校验和、实际 Core ML 加载与特征/compute plan 校验），向 stdout 输出单个结构化 JSON 报告（`mode=pack-only`、`status=ok|error`、`valid`、`pack_complete`、`listened=false`、`cache_key`、`cache_decision`、`compile_calls`、`integrity_verified`、计算计划、耗时等）后退出。退出码 `0`=完整包准备/复用并通过校验；`1`=源残缺、转换/编译失败或缓存完整性失败（报告 `valid=false`，且不留下标记有效的 `manifest.json`/staging）；`2`=用法错误。完整包被再次 `--pack-only` 或正常服务直接复用为 `cache decision=hit action=load compile_calls=0 compile_ms=0` 且不改写条目；残缺/不可编译源与视觉媒体资源不完整的源包明确失败。缓存键仍覆盖源指纹、`--ane-quant`、实际档位、桶、设备与 OS；`--cache-dir` > `GHOST_ANE_EMBED_CACHE_DIR` > 默认用户缓存优先级不变。媒体塔在正常服务中仍按需懒加载，本模式只准备文本主干缓存（报告如实列出可用但懒加载的媒体塔）；WeMM 模型目录也接入同一 `--pack-only` 结构化路径（复用 `WemmEmbeddingEngine::load` 准备/校验 `wemm-ane-fp16` 权重缓存，失败时输出 `valid=false` 且不留有效标记）；WeMM 正向验收未包含在本单证据范围内。
- 启动加载期间 `GET /health` 返回 `503 {"status":"loading"}`，`POST /v1/embeddings` 返回 `503 {"error":"model is loading"}`；加载完成后 `/health` 返回 `200 {"status":"ok"}`。
- 分词：raw 文本不自动添加任务前缀，按 `[<bos>] + encode(text, add_special_tokens=False) + [<eos>]` 形成输入序列；外置词表行按 `bf16 -> fp32 × √512 -> fp16` 写入 `inputs_embeds`。
- 向量：图内原生均值池化 + 投影 + L2 归一化，返回 768 维有限 float32；测试与证据对官方 `google/embeddinggemma-2` FP32 PyTorch 参考余弦 ≥ 0.999（实测最小 0.999984）。
- 短桶 `embed_64`（最多 64 tokens，含 `<bos>/<eos>`）支持单条或字符串数组批量 raw 文本；超长输入（单条或批内任一元素）返回 400 并报告真实 token 数与桶上限，不静默截断。批量顺序、跨项隔离、usage 求和、拒绝恢复与实测见下文 T08 小节；MRL 见 T06、媒体输入见 T34、执行档位见 T28、原始权重转换见 T14。
- T03/T06 原始范围为短桶 `embed_64`（最多 64 tokens，含 `<bos>/<eos>`）；T07 已接入长文本长度桶至 8192 tokens、`-c/--ctx-size` 与 `--allow-truncate`（见下方 T07 小节）。超过有效上下文默认仍返回 400 并报告真实 token 数，绝不静默截断；仅在显式 `--allow-truncate` 时截断并把实际评估用量写入 `usage`。批量（T08）与有序文本消息（T33，`messages`）已实现；`messages` 内媒体 part 与 `--pack-only`（T13b）等仍在各自工单范围。

```bash
# T03 真实服务示例（模型目录与缓存可按实际路径替换）
# 缓存根优先级：--cache-dir > GHOST_ANE_EMBED_CACHE_DIR > $HOME/Library/Caches/GhostAneEmbed
./build/ghost-ane-embed -m /path/to/embeddinggemma-2-ane-dir \
  --host 127.0.0.1 --port 8080 --cache-dir /path/to/writable/cache
curl -s http://127.0.0.1:8080/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"input":"hello world","encoding_format":"float"}'
```

## HTTP 接口

### HTTP 连接读写超时与恢复（T09b）

- `-to/--timeout` 由 CLI 传入 `HttpServer`，默认 `600` 秒；`--help` 与上文同时列明范围、默认值和退出码。
- 连接采用非阻塞 socket + `poll()` 绝对截止时间（`steady_clock`）：请求读取从连接被接受起计时，请求头和请求体共享同一截止时间，慢速逐字节发送也不能通过每次 `recv` 有新进展来延长占用；响应写出从开始发送时重新计时，整个响应共用同一截止时间。
- 到达截止时间：慢读连接在请求头/体阶段直接关闭（不调用处理函数、无响应体）并记录 `phase=request_headers` 或 `phase=request_body`；慢写连接中止写出、关闭连接回收资源并记录 `phase=response_write` 及 `bytes_sent` / `bytes_total`。日志均带 `timeout_s=<配置值>` 与 `elapsed_ms`。
- 正常请求不受影响：短请求在当前 `-to 1` 实测下编码约 4–13 ms；每个超时用例后紧接的 `POST /v1/embeddings` 均立即返回 200、768 维有限且 L2 归一化，与基线向量余弦为 1.0。逐项证据见 [docs/evidence/t09b-rw-timeout.md](docs/evidence/t09b-rw-timeout.md)。

### POST /v1/embeddings（T03 / T06 / T07）

请求 JSON：

```json
{"input": "raw text", "model": "embeddinggemma-2", "encoding_format": "float"}
```

- `input`（与 `messages` 二选一）：纯文本为单个字符串或非空字符串数组（默认 raw，不自动加任务前缀；任务语义见下方 T05a）；字符串数组仅在支持文本批量的后端（EmbeddingGemma 2，T08）启用；`messages` 与 `input` 互斥，见下方 T33 扩展；扁平图文对象与有序对象数组见下方 T34 扩展。
- **T34 扁平图文扩展（T35 扩展多图）**：`input` 可为扁平对象 `{"image": <source>, "text": <可选字符串>}`，或有序扁平对象数组（例如 `[{"text":"before"},{"image":...},{"text":"after"}]`）。`<source>` 仅接受本地图片文件路径或 `data:image/{png,jpeg,webp};base64,...` URI；`http://` 与 `https://` 远程 URL 在 HTTP 层直接 400 拒绝（`never downloads remote media`），`file://` 等其他 scheme 同样 400，损坏/缺失本地文件返回 400，拒绝后后续正常请求恢复。文本含 `<|image|>` 占位符时保持其位置；否则占位符追加在文本之后（仅图时为 `<|image|>`）。T35 起有序扁平对象数组与 `messages` 图文内容段可含多张图（每图一个 `<|image|>`，保持顺序），按总序列长度自动路由 `embed_512`…`winl8192_b512`（原始短板/单图回归继续可用；超过有效上下文或 8192 显式 400，不静默截断）；单个扁平对象的 `image` 数组字段仍显式 400（多图须用有序 parts 或 messages 图文段）。`dimensions` MRL 与 `encoding_format=float` 继续适用，`usage.prompt_tokens` 为实际评估行数（文本 token、特殊 token 与 image soft tokens 之和）。音频（T36）与视频（T37）由对应扩展处理；图音文交错留 T43b。
- `model`：可选字符串。省略时正常编码并在响应 `model` 中返回本实例对外模型 ID（`embeddinggemma-2`，或指定 `-a/--alias` 时的别名）；显式提供时必须等于该对外 ID，否则返回 HTTP 400 并说明本实例只服务其绑定的模型/别名（绝不热切换或调用其他模型）。别名实例只接受其别名，不接受底层规范模型名或别的实例别名。
- `encoding_format`：可选；默认且仅支持 `float`，`base64` 返回 400。
- `input_type`（T05a）：可选，`raw`（默认，省略等同 `raw`）| `query` | `document`。`raw` 不添加也不删除任务模板或标记；`query` 前置 EmbeddingGemma 2 官方 `query` 模板 `task: search result | query: `；`document` 前置官方 `document` 模板 `title: none | text: `。若输入已以任意官方 query 模板（`task: <task> | query: `）或带真实标题的官方文档格式（`title: <title> | text: ...`，含 `title: none | text: ...`）开头，则原样保留，绝不重复添加。模板 token 与 `<bos>/<eos>` 一并计入 64-token 短桶；超长显式 400 并报告含前缀的真实 token 数。任务模板只适用于纯文本；图片/图文请求携带 non-raw `input_type` 或 `prompt_name` 显式 400（`text-only` 诊断，不解码媒体）。`query`/`document`/`prompt_name` 传入不支持任务语义的后端（当前 WeMM，T25a 尚未接入）返回 400 并说明仅支持 `raw`。
- `prompt_name`（T05a 扩展，可选）：非空字符串，直接选择官方 `config_sentence_transformers.json` 的 prompt key（`SearchQuery`、`Document`、`Clustering`、`Classification`、`STS`、`SentenceSimilarity`、`QuestionAnswering`、`FactChecking`、`CodeRetrieval` 等全部 20 项；支持官方大小写及 `clustering`/`classification`/`sts`/`search_query`/`search_document` 等大小写/下划线写法）；省略或 `input_type=raw` 时可与 `prompt_name` 并用，non-raw `input_type` 与 `prompt_name` 同时提供返回 400 冲突。未知、空或非字符串 `prompt_name` 返回 400 并点名该值。
- `dimensions`：可选整数 MRL 输出维度，按已加载模型实际支持的维度集合校验：EmbeddingGemma 2 支持 `128`、`256`、`512`、`768`（默认 `768`），按官方规则保留原生向量的前 `d` 维并重新 L2 归一化（FP64 计算范数后输出 float32）；WeMM-Embedding-Omni-0.9B 原生 `1024` 维，支持配置声明的 `64`、`128`、`256`、`512`、`1024`（默认 `1024`），按原生 `bf16_prefix` 规则先把 bf16 前缀截断到 `d` 维、再在 bf16 精度下对该前缀做 L2 归一化（先截断后归一化，输出 bf16 可精确表示的 float32 向量，范数误差 ≤ 0.005）并报告 `normalization=bf16_prefix`。省略 `dimensions` 时输出原生默认维度；`0`、负数、不在模型支持集合内的整数（含 Gemma `64`、`127`、`257`、`384`、`513`、`1024` 与 WeMM `1`、`32`、`63`、`65`、`768`、`2048` 等）、浮点（如 `128.0`、`256.5`）、字符串、布尔、`null`、数组/对象、非有限/溢出字面量均明确返回 400，错误提及 `dimensions` 并列出该模型支持的维度集合；拒绝后后续合法请求仍正常 200。
- `pooling`：可选（T05b）；仅接受省略或与模型原生池化策略相同的字符串（EmbeddingGemma 2 为 `mean`，WeMM 为 `last`）。匹配值与省略的结果和响应体逐字节一致；其他任何字符串（含大小写不符、`none`/`cls`/`rank`、另一模型家族策略、空串、未知值）返回 400 并点名 `pooling`、模型与 native 策略（WeMM 另含 `<embedding>` 与 248077），非字符串值返回 400 `'pooling' must be a string when present`；拒绝均发生在后端调用前，后续合法请求不受影响。
- 未知字段、非法 JSON/字段类型返回 400；超过有效上下文（`-c/--ctx-size`，默认 `0` → 模型默认最大长度桶 8192；仅 `embed_64` 的原始转换包为 64）默认返回 HTTP 400，错误中给出真实 token 数、上下文上限与 `--allow-truncate` 提示；仅显式 `--allow-truncate` 时按 T07 截断策略处理并在 `usage` 报告实际评估 token 数。Gemma 成功响应还携带 `function`、`bucket_tokens`、`truncated`、`original_tokens` 可观测字段。
- 加载中/未加载返回 503；加载完成后成功返回 200：

```json
{
  "model": "embeddinggemma-2",
  "dimensions": 128,
  "normalization": "l2",
  "index_signature": "93a595e1…04c283",
  "object": "list",
  "usage": {"prompt_tokens": 4, "total_tokens": 4},
  "data": [{"object": "embedding", "index": 0, "embedding": [/* 128 finite floats */]}]
}
```

`usage.prompt_tokens == usage.total_tokens` 为本次实际评估的 token 数（Gemma 含 `<bos>/<eos>`，WeMM 为原生用户轮模板与末尾 `<embedding>` 的实际 token 数）：单条为该项真实 token 数，字符串数组批量为各元素实际评估 token 数之和；`data` 按输入顺序返回，单条恰 1 项、批量恰 N 项且 `data[i].index = i`；`encoding_format=float` 响应对象不附加非标准 `encoding_format` 字段。响应顶层 `dimensions`、`normalization` 与 `index_signature` 标明本次输出维度与索引签名，客户端必须按 `index_signature` 判断索引能否混用。

### 字符串数组批量文本与隔离（T08）

EmbeddingGemma 2 的 `POST /v1/embeddings` 接受非空字符串数组 `input`，一次返回所有带 `index` 的向量；每个元素与单条请求使用同一 raw 文本编码路径、同一输出维度与归一化规则。

```json
{"input":["hello world","北京今天的天气怎么样？"],"dimensions":128}
```

- **保序与隔离**：`data[i].index == i`，顺序与输入完全一致；`embed_raw_text_batch` 按顺序把每个样本交给既有 `embed_raw_text` 执行（每项独立创建 Core ML 输入数组、独立推理），不共享 token 缓冲、模型图状态或跨样本注意力。重复项逐项评估且结果一致；替换、插入或移动同批其他样本不改变目标向量；与单条请求逐值相等（本次 9 条官方样本的 `max_abs_diff = 0`）。本实现是请求级批量而非把多个样本拼进同一模型序列。
- **usage**：`usage.prompt_tokens == usage.total_tokens` 为批内各元素实际评估 token 数之和（含每条 `<bos>/<eos>`），不是单条值乘数量；批内元素可混合 4–64 token 不同长度。`dimensions`、`model`、`encoding_format=float`、`input_type=raw` 对整批一致生效；`dimensions=128` 时每项均按 128 维 MRL 规则截断并重新 L2 归一化。
- **整体拒绝**：空数组返回 400 `empty`；批内任一项不是字符串（数字、`null`、对象或与字符串混排）在进入后端前返回 400，并给出 `string batch element at index i`；任一元素超过 64 tokens 返回 400，错误前缀 `batch element at index i:` 并保留实际 token 数与 64 上限（不截断、不返回部分 `data`）；非法 `dimensions`/`input_type`/`encoding_format` 同样在评估前 400。每次拒绝后立即发送合法批次均恢复 200，且向量与单条基线逐值相等。WeMM 的字符串数组批量由 T25c 接入同一批量 seam（整批预校验、逐项全新状态、MRL 维度协同），见下方 T25c 章节。
- **实测（热缓存、Apple M5 Pro、macOS 27.2.1、fp16 / `cpuAndNeuralEngine` / `embed_64`）**：顺序 HTTP/1.1 客户端，10 次单条 + 5 次批量预热后计时；延迟为整个 HTTP 往返（连接 + 发送 + 收完响应），分位数为排序样本线性插值（`p*(n-1)`）。单条 `hello world` 200 次：p50 `4.100 ms`、p95 `4.495 ms`、p99 `4.781 ms`，有效吞吐 `240.10 vectors/s`、`960.40 tokens/s`；9 条官方混合长度样本（213 tokens/批）100 批共 900 向量：批请求延迟 p50 `34.782 ms`、p95 `36.222 ms`、p99 `40.331 ms`，有效吞吐 `257.70 vectors/s`、`6098.95 tokens/s`；同等 9 条×20 轮的 180 次独立单条请求有效吞吐 `234.16 vectors/s`、`5541.71 tokens/s`（上述批 API 为同条件该轮顺序客户端的 `1.10×`，仅为本机描述性观测，不是绝对性能上限）。计时窗口内 Prometheus 增量精确对上 480 个 HTTP 200 嵌入请求与 `26360` 个 prompt/total token；外部 10 ms 采样峰值 RSS `915.08 MiB`、物理足迹 `242.35 MiB`。
- **ANE 与证据**：`/props` 报告实际 `profile=fp16`、`requested_quant=original`、`effective_profile=fp16`、`source_dtype=fp16-mlprogram+bf16-embedding-table`、`compute_units=cpuAndNeuralEngine`、`function=embed_64`、`bucket_tokens=64`；启动日志 compute plan 为 `neural_engine ops=4321 weight=1.000000`，热缓存 `decision=hit`、`compile_calls=0`，就绪耗时 `7.54 s`。批量工作负载期间外部 `ioreg` 将真实进程记录为 `H1xANELoadBalancerDirectPathClient`（`IOUserClientCreator = "pid 17473, ghost-ane-embed"`），独立 `ane_trace` IOReport 窗口记录到 ANE 硬件活动（原始计数与并发主机注意事项见证据）。逐项输入、预期、实际结果、原始服务日志、拒绝/恢复、单条与批量逐项对照、隔离/重复/逆序/MRL 128、性能分位、`/metrics` 快照与硬件跟踪见 [docs/evidence/t08-batch-text-isolation.md](docs/evidence/t08-batch-text-isolation.md) 与机器可读 [t08-batch-text-isolation.json](docs/evidence/t08-batch-text-isolation.json)。
CLI 兼容 `--embedding`、`--embeddings` 与省略该开关，三者行为一致；`--cache-dir <dir>` 指定编译缓存根，优先级严格为 `--cache-dir` > `GHOST_ANE_EMBED_CACHE_DIR` > 默认 `$HOME/Library/Caches/GhostAneEmbed`；`--metrics` 默认关闭，开启后暴露 `GET /metrics`（见下方 T11 章节）。帮助文本列明实际支持范围、缓存键绑定与 manifest/重建/诊断语义。

### 有序消息与嵌套批次（T33）

`POST /v1/embeddings` 支持用 `messages` 表达有序消息，与 `input` 互斥：同一请求同时带或同时不带两者均返回 HTTP 400（错误同时点名 `input` 与 `messages`）；未知顶层字段与非法 `model`/`dimensions`/`encoding_format`/`pooling`/`input_type`/`prompt_name` 继续按既有规则 400。既有 `input` 字符串、字符串数组与扁平对象/对象数组契约保持不变。

- **格式**：单组为消息列表 `[{"role":"system|developer|user|assistant|tool","content":...}, ...]`，整组形成一个嵌入样本；嵌套批次为消息列表的数组 `[[{...}], [{...}]]`，每个内层消息列表是独立样本，按组顺序编码，`data[i].index == i`，与把每组单独作为 `messages` 请求的向量逐值一致。消息对象仅接受 `role` 与 `content`，缺失/非法/不支持的 role、缺失/非法 content 或缺字段均 400。
- **content 与文本/图像段**：`content` 可为字符串，或非空的有序 part 数组 `[{"type":"text","text":"..."}, ...]`。T33 文本段把各消息及 part 的文本按出现顺序用单空格拼接成一个样本文本（与扁平多模态对象 `append_piece` 规则相同：空文本不产生段；前一段已以空格结尾时不重复插入空格），再走既有 `embed_text` 路径（raw / 顶层 `input_type` / `prompt_name` / `dimensions` 仍适用）；T35 起 content 还可含图像 part（`{"type":"image","image":<source>}` 或 OpenAI 风格 `{"type":"image_url","image_url":{"url":<source>}}`/字符串），按 content 精确顺序生成每图一个 `<|image|>` 占位符（文本含显式占位符时保持文本位置并校验数量等于图像数），同一组所有图文 part 合成一个嵌入样本，每图按自身原生 soft tokens 插入。`role` 仅做合法性校验，不合成官方聊天模板标记；每个样本的用量是整段实际评估 token 数（含 `<bos>/<eos>`、文本 token、特殊 token、任务前缀与所有 image soft tokens），不把消息数或 part 数相加成样本数或 token 数。嵌套批 `usage.prompt_tokens == usage.total_tokens` 为各独立样本实际评估 token 数之和。
- **示例**：单组多段 `{"messages":[{"role":"user","content":[{"type":"text","text":"hello"},{"type":"text","text":"world"}]}]}` 只返回 1 个向量，等价于 `{"input":"hello world"}`；嵌套批 `{"messages":[[{"role":"user","content":"hello world"}],[{"role":"user","content":[{"type":"text","text":"hello"},{"type":"text","text":"world"}]}],[{"role":"user","content":"北京今天的天气怎么样？"}]],"dimensions":128}` 按序返回 3 个 128 维向量（usage `4+4+8=16`）。
- **媒体与不支持组合**：T35 起 `messages` 的 `content` 支持 `text`、`image`、`image_url` 图文交替（本地路径或 data URI；远程 URL 在 HTTP 层 400 且 `never downloads`，不触发下载）；`audio`、`input_audio`、`video`、`file` 等仍不支持，在调用后端前明确 400（错误点名 `unsupported content part type '<type>'` 并说明当前 messages 仅支持 text 与 image parts）；图音文融合留 T43b。空消息组、空 content 数组、全空文本、对象/嵌套混排、三层嵌套、未知 part/消息字段、缺失/非法图像源、占位符数目不符等非法结构均整体 400、无部分 `data`，随后合法请求立即恢复。
- **评估与错误分类**：单组复用既有单样本评估；嵌套批每组按顺序形成一个独立样本（纯文本组走 `embed_text`/raw 文本推理，Gemma 图文组走 `embed_multimodal` 且顺序与图像/占位符一一对应；WeMM 纯文本组逐组独立用户轮模板编码）；不依赖 raw 字符串数组批量能力开关。任一组被后端拒绝（如超过有效上下文）即整体 400，错误前缀 `batch element at index i:`，不返回已评估的前项，后续合法请求恢复；后端内部错误/非有限向量对应 500 并同样带批索引，不返回部分 `data`。图文组使用 non-raw `input_type` 或 `prompt_name` 整请求 400（text-only 选项）。
- **证据**：真实 EmbeddingGemma 2 进程（热缓存、`-c 64`、`fp16 / cpuAndNeuralEngine / embed_64`）逐项输入/预期/实际结果、官方参考余弦、单组=原始 `input` 响应逐字节一致、嵌套批逐项等于单独请求（`max_abs_diff=0`）、隔离/重复/逆序/MRL/任务前缀、28 项拒绝与逐次恢复、分位延迟/吞吐/内存/Prometheus 对账及硬件跟踪见 [docs/evidence/t33-ordered-messages-batch.md](docs/evidence/t33-ordered-messages-batch.md) 与 [t33-ordered-messages-batch.json](docs/evidence/t33-ordered-messages-batch.json)。

### 长文本长度桶、`-c/--ctx-size` 与 `--allow-truncate`（T07）

- **CLI 参数**：`-c, --ctx-size <n>` 设置 EmbeddingGemma 2 服务有效上下文上限（tokens）。`0` 为默认，取模型默认 = 包内实际可用的最大长度桶（社区多函数包为 `8192`；仅生成 `embed_64` 的 T14 原始转换包为 `64`）。显式值范围 `0-8192`，并不得大于包内最大可用桶，否则服务加载失败并给出清晰诊断。支持 `-c 64`、`-c=64`、`-c64`、`--ctx-size 64`、`--ctx-size=64`；缺值、负数、小数、非数字、超过 `8192` 或重复传参均为用法错误（退出码 2）。`--allow-truncate` 为无值开关，只在服务模式有效；与 `--self-check` / `--chunk-state-check` 组合时报错退出 2。WeMM 服务保持固定 64-token 短桶：只接受 `-c 0` / `-c 64`，明确拒绝 `--allow-truncate` 与其他 `-c` 值，不静默忽略。帮助文本列明范围、默认值、拒绝与截断口径。
- **长度桶契约**：启动只加载主函数 `embed_64`；同一 `EmbeddingGemma2Text.mlpackage` 内实际存在的其他受支持文本函数按需懒加载，并按精确函数名缓存各自 `MLModel` 句柄（首次加载记录 `gemma text bucket lazy-loaded: state=loaded function=… profile=fp16 compute_units=cpuAndNeuralEngine bucket_tokens=… slots=… artifact=… load_ms=…`）。它们共享同一个已编译 `.mlmodelc` 与缓存条目；缓存键/manifest 仍绑定启动主函数 `embed_64` / 桶 `64`（保持 T13a/T14/T28/T34 已有缓存兼容与档位隔离），不重复编译整个多函数包。

| 函数 | 桶 tokens | 槽数 `K` | 计划 | 输入契约（fp16 除输出；单条文本从 row 0 起放真实 token，其后行置零） |
| --- | ---: | ---: | --- | --- |
| `embed_64` | 64 | 8 | `packed_square` | `inputs_embeds[1,S,512]`、`global_bias[1,1,S,S]`、`local_bias[1,1,S,S]`（有效行对外 `-10000`，`local_bias` 另加 `|i-j|<=512`）、`pool[K,S]`（slot0 有效行为 `1/n`） |
| `embed_128` / `embed_256` / `embed_512` / `embed_768` / `embed_1024` / `embed_1280` | 128 / 256 / 512 / 768 / 1024 / 1280 | 8 / 8 / 16 / 24 / 32 / 40 | `packed_square` | 同上 |
| `winp1536_b512` / `winp2048_b512` | 1536 / 2048 | 48 / 64 | `packed_window` | `inputs_embeds[1,S,512]`、`global_bias[1,1,S,S]`、`band_bias[1,1,S,1536]`（row r 对应 key k=`floor(r/512)*512-512+c`；同序列且 `|r-k|<=512` 才允许）、`pool[K,S]` |
| `winl3072_b512` / `winl4096_b512` / `winl6144_b512` / `winl8192_b512` | 3072 / 4096 / 6144 / 8192 | 1 | `long_window` | `inputs_embeds[1,S,512]`、`band_bias[1,1,S,1536]`、`key_bias[1,1,1,S]`（k<n 为 0，否则 `-10000`）、`pool[1,S]`（有效行 `2^-10`，避免大 n 时 fp16 下溢，归一化中尺度抵消） |

- **选桶规则**：每个请求对 raw 文本分词得到真实模型 token 序列 `[<bos>] + encode(text) + [<eos>]`，选桶为覆盖实际评估 token 数的最小可用桶：`embed_64` 覆盖 1..64、`embed_128` 覆盖 65..128、`embed_256` 覆盖 129..256、`embed_512` 覆盖 257..512、`embed_768` 覆盖 513..768、`embed_1024` 覆盖 769..1024、`embed_1280` 覆盖 1025..1280、`winp1536_b512` 覆盖 1281..1536、`winp2048_b512` 覆盖 1537..2048、`winl3072_b512` 覆盖 2049..3072、`winl4096_b512` 覆盖 3073..4096、`winl6144_b512` 覆盖 4097..6144、`winl8192_b512` 覆盖 6145..8192。因 `<bos>/<eos>` 必在，实际最短可行输入为 2 tokens。`-c` 只限制实际评估 token 数；若上下文上限落在两桶之间（例如 `-c 100`、`-c 3000`），仍可使用大于上限但覆盖评估数的最小桶，超出评估数的模型行由 mask 屏蔽。
- **超长默认拒绝**：实际 token 数超过有效上下文（`-c`，默认 `0` → 模型最大桶 8192）时返回 HTTP 400，错误明确包含真实 token 数、有效上下文上限与 `--allow-truncate` 提示（例如 `input is too long: 8302 tokens exceeds the configured 8192-token context limit; start the service with --allow-truncate to explicitly truncate the input`），绝不静默截断、不返回向量；拒绝后后续合法请求正常恢复。
- **显式截断**：仅在服务启动带 `--allow-truncate` 时允许超长。截断策略保留 `<bos>` 与 `<eos>` 及前导正文前缀：上限 `C>=2` 时保留 `token_ids[0..C-2)` 再追加 `<eos>`，得到恰好 `C` 个模型实际评估 token（`C=1` 特例仅保留首个 `<bos>`）；截断后按评估数选桶并只对实际截断序列做一次模型推理。未超限输入保持原样且 `truncated=false`。
- **响应与用量**：Gemma 成功响应新增顶层可观测字段 `function`（实际执行的函数）、`bucket_tokens`（实际桶大小）、`truncated`（是否发生显式截断）、`original_tokens`（截断前真实 token 数）；`usage.prompt_tokens == usage.total_tokens ==` 实际评估 token 数（截断后为 `C`，而非截断前的原始数）。`/props` 与 `/v1/models` 新增 `max_context_length`、`length_buckets`（`[{function,tokens,slots,schedule}]` 按升序）、`allow_truncate`、`truncation_policy`（`reject-overlong` 或 `explicit-truncate-to-context-limit`）；`context_length` 为有效上下文；启动主函数 `function=embed_64` / `bucket_tokens=64` 保持兼容。`index_signature` 覆盖模型/维度/归一化/权重源指纹/档位，不变。
- **证据**：逐桶上下边界、官方参考余弦、真实进程拒绝/截断恢复、实际用量、设备与耗时见 [docs/evidence/t07-long-text-truncation.md](docs/evidence/t07-long-text-truncation.md)（机器可读 [t07-long-text-truncation.json](docs/evidence/t07-long-text-truncation.json)），官方长参考由 [generate_long_reference.py](tools/gemma_embedding_reference/generate_long_reference.py) 在仓库外 PyTorch FP32 CPU 采集，证据采集脚本 [collect_long_evidence.py](tools/gemma_embedding_reference/collect_long_evidence.py) 仅用标准库驱动真实服务。

### GET /props 与 GET /v1/models（T06）

就绪后返回实例唯一模型的能力描述；两个端点共享同一能力文档（`/v1/models` 包装为 `{"object":"list","data":[<能力文档>]}`，默认 `data[0].id = embeddinggemma-2`，指定 `-a/--alias` 时 `id`/`model` 绑定为该别名），重复请求逐字节一致：

| 字段 | 含义 |
| --- | --- |
| `model` / `id` | 本实例对外模型 ID：指定 `-a/--alias <name>` 时为 `<name>`，否则为底层规范 ID（Gemma `embeddinggemma-2`，WeMM `wemm-embedding-omni-0.9b`） |
| `alias` | 通过 `-a/--alias` 配置的别名；未指定时为空字符串 `""` |
| `underlying_model` | 始终保留的底层真实模型规范 ID（Gemma `embeddinggemma-2`，WeMM `wemm-embedding-omni-0.9b`），不随别名改变 |
| `context_length` | 有效服务上下文（`-c/--ctx-size`）：`0` 默认取模型默认 = 包内最大可用桶；社区完整包默认 `8192`，仅 `embed_64` 的转换包为 `64` |
| `modalities` | 无媒体资源时 `["text"]`；有视觉资源时含 `"image"`/`"video"`；有音频塔时含 `"audio"` |
| `modality_towers` | T39a/T39b 真实塔生命周期状态：按 `text`、`vision`、`audio` 给出 `{"available":bool,"loaded":bool,"state":"unavailable|unloaded|loaded"}`；缺失塔明确 `available=false,loaded=false,state=unavailable`，不虚报已加载；空闲释放后可用媒体塔报告 `loaded=false,state="unloaded"`，文本主干保持 `loaded=true`；未实测的塔级内存不写入虚构数字。仅观测字段，不参与 IndexSignature。 |
| `output_dimensions` | 原生默认输出维度：Gemma `768`；WeMM `1024` |
| `mrl_dimensions` | 模型实际支持的 MRL 维度集合：Gemma `[128, 256, 512, 768]`；WeMM `[64, 128, 256, 512, 1024]`（来自只读 `config.json` 的 `matryoshka_dimensions`，并始终含原生维度） |
| `normalization` | 输出归一化协议：Gemma `l2`；WeMM `bf16_prefix`（先截断后 bf16 L2 归一化） |
| `pooling` / `pooling_normalization` | 真实原生池化策略与归一化（T05b）：Gemma `mean` / `l2`；WeMM `last` / `bf16_prefix` |
| `pooling_marker` / `pooling_marker_token_id` | 仅 WeMM：`<embedding>` / `248077`（last-token 池化前校验的末尾专用标记） |
| `profile` / `compute_units` | 实际档位：Gemma fp16 ML Program 为 `fp16`，T29a Core ML W8A16 为 `w8a16`；WeMM 为 `ane-fp16+cpu-fp32`；`compute_units` 为 Core ML `cpuAndNeuralEngine` 或 WeMM `privateANE+CPU` |
| `function` / `bucket_tokens` | 启动主函数/桶（`embed_64` / `64`）；每次请求实际执行的函数与桶见 `/v1/embeddings` 响应同名字段 |
| `max_context_length` | 模型包内实际可用的最大长度桶 tokens（完整包 `8192`；仅 `embed_64` 包 `64`） |
| `length_buckets` | 包内实际可用文本长度桶升序列表 `[{function,tokens,slots,schedule}]`（T07；完整 13 桶见 T07 小节） |
| `allow_truncate` / `truncation_policy` | 服务是否显式允许截断；`reject-overlong`（默认）或 `explicit-truncate-to-context-limit`（`--allow-truncate`） |
| `requested_quant` | 用户请求的 `--ane-quant` 模式：`original`（默认）、`fp16`（T28）或 `w8a16`（T29a；仅 Core ML EmbeddingGemma 2 官方高精度 safetensors） |
| `source_dtype` | 只读源实际数据类型：Gemma 为 `fp16-mlprogram+bf16-embedding-table`；WeMM 原始 BF16 safetensors 为 `bf16-safetensors`，MLX affine 文本包为 `mlx-affine-<bits>bit-g<group_size>`（全模块同一方案）或 `mlx-affine-mixed`（逐模块混合） |
| `effective_profile` | 实际执行档位：Gemma fp16 为 `fp16`，W8A16 为 `w8a16`；WeMM 为 `ane-fp16+cpu-fp32`（与 `profile` 同义并列报告） |
| `weight_conversion` | 源到执行的转换路线：Gemma fp16 passthrough；W8A16 为只读官方 safetensors → Core ML int8 per-output-channel `constexpr_affine_dequantize` + fp16 activation；WeMM BF16 为必需 BF16→ANE FP16，WeMM MLX affine 为 `mlx-affine-dequant-to-cpu-fp32-then-ane-fp16` |
| `weight_precision` / `activation_precision` / `weight_quantization` | T29a 独立报告权重与激活精度：W8A16 为 `int8-per-output-channel-affine` / `fp16` / `constexpr_affine_dequantize-int8-symmetric-per-output-channel`；其他现有档位为 `fp16` / `fp16` / `none` |
| `weight_source_sha256` | 只读权重源聚合指纹（SHA-256，覆盖 Core ML 包 3 文件、`embeddings.bf16`、`tokenizer.json`） |
| `weight_source_files` | 上述 5 个只读源文件各自的 SHA-256 |
| `index_signature` | 原生默认维度的确定性 IndexSignature（SHA-256 hex）：Gemma 768 维；WeMM 1024 维 |
| `index_signature_preimage` | 默认维度的签名精确原文，便于独立复核 |
| `index_signatures` | 每个支持维度对应的 IndexSignature：Gemma `128/256/512/768`；WeMM `64/128/256/512/1024` |

签名口径（均以 `|` 连接，`SHA-256` 小写 hex）：

- 权重源聚合：`SHA256("GhostAneEmbed|weight-source-v1|" + 按相对路径字典序的 "label=sha256" 列表)` → `weight_source_sha256`。
- 单维度签名：默认 `original` 模式为 `SHA256("GhostAneEmbed|index-signature-v1|model=<model>|dimensions=<d>|normalization=<normalization>|weight_source_sha256=<aggregate>|profile=<profile>|compute_units=<compute_units>")`（v1 原文保持不变，兼容既有索引）；显式 `fp16` 模式追加 `|requested_quant=fp16` 后再取 SHA-256。模型、维度、归一化、权重源指纹、实际档位或请求模式任一变化都会改变签名；`/v1/embeddings` 响应携带本次请求维度的 `index_signature`。
- 就绪门控：未加载返回 HTTP 503 `{"status":"not_loaded","ready":false,...}`；加载中返回 HTTP 503 `{"status":"loading","ready":false,...}`；不会在未就绪时输出模型签名。非 GET 方法返回 405。

### 实例绑定与别名（T04）

- **一个进程一个模型**：每个 `ghost-ane-embed` 进程由 `-m/--model` 绑定一个模型目录（EmbeddingGemma 2 Core ML 包或 WeMM-Embedding-Omni-0.9B）；模型切换只能由调用方停止后重启或另起进程完成，服务内不存在热切换路径。
- **CLI 校验**：`-a <name>` 与 `--alias <name>` 等价，仅服务模式允许（与 `--self-check` / `--chunk-state-check` 同用返回退出码 2）。空值、纯空白、含 ASCII 控制字符（含 `\n`/`\r`/`\t`/DEL）、C1 控制字符、Unicode 行/段分隔符（U+2028/U+2029）、非法 UTF-8 或重复指定均返回退出码 2；`--help` 与本节同步。
- **对外绑定**：指定别名后，`GET /props` 与 `GET /v1/models` 的 `id`/`model` 为该别名，并同时报告 `alias=<别名>` 与 `underlying_model=<真实模型 ID>`；`POST /v1/embeddings` 成功响应（含省略 `model` 的请求）的 `model` 字段、以及请求 `model` 校验都绑定为该别名。未指定别名时对外 ID 为底层规范模型名。
- **请求拒绝**：`POST /v1/embeddings` 的 `model` 若与对外 ID 不一致（如交叉传入另一实例别名、别名实例传入底层规范名、未知名称、空串/null），返回 HTTP 400 JSON 错误，错误中说明本实例只服务其绑定的模型/别名且绝不热切换；不会调用嵌入后端、不会加载其他模型、不产生 `data`/向量。拒绝后本实例随后匹配别名/省略 `model` 的请求仍返回 200 且向量稳定。
- **索引签名**：`IndexSignature` / `index_signature_preimage` 仍只覆盖底层规范模型、维度、归一化、权重源指纹、实际档位与请求模式；别名只改变实例对外名称，不改变签名值，因此同一模型的两个别名实例可共用同一索引签名口径。
- **多实例示例**（两个独立进程、不同模型目录、端口与别名，可同时运行；停止任一端不影响另一端）：

```bash
# 实例 A：EmbeddingGemma 2，端口 8081，别名 gemma-a（用 -a）
./build/ghost-ane-embed -m /path/to/embeddinggemma-2-ane-dir -a gemma-a \
  --host 127.0.0.1 --port 8081 --cache-dir /path/to/cache-a &
# 实例 B：WeMM-Embedding-Omni-0.9B，端口 8082，别名 wemm-b（用 --alias）
./build/ghost-ane-embed -m /path/to/WeMM-Embedding-Omni-0.9B --alias wemm-b \
  --host 127.0.0.1 --port 8082 --cache-dir /path/to/cache-b &
curl -s http://127.0.0.1:8081/props                      # id/model/alias=gemma-a, underlying_model=embeddinggemma-2
curl -s http://127.0.0.1:8081/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"input":"hello world","model":"gemma-a"}'  # 200, model=gemma-a, 768-d
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8081/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"input":"hello world","model":"wemm-b"}'  # 400: only serves gemma-a
curl -s http://127.0.0.1:8082/props                      # id/model/alias=wemm-b, underlying_model=wemm-embedding-omni-0.9b
curl -s http://127.0.0.1:8082/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"input":"hello world","model":"wemm-b"}'  # 200, model=wemm-b, 1024-d
```

- **证据**：真实双进程黑盒逐项输入/预期/实际见 [docs/evidence/t04-instance-alias.md](docs/evidence/t04-instance-alias.md)（机器可读 [t04-instance-alias.json](docs/evidence/t04-instance-alias.json)）。

### POST /tokenize

请求 JSON：

```json
{"content": "hello world", "add_special": true, "parse_special": true, "with_pieces": false}
```

- `content`：必填字符串。
- `add_special`：可选布尔，默认 `true`；为 `true` 时按官方 post-processor 在首尾加入 `<bos>`/`<eos>`。
- `parse_special`：可选布尔，默认 `true`；为 `true` 时识别文本中的 added/special token；为 `false` 时把它们按普通文本走 BPE
  （对应官方 tokenizers 的 `encode_special_tokens=true` 语义）。
- `with_pieces`：可选布尔，默认 `false`；为 `true` 时返回 `{"id":N,"piece":"原始词表片段"}` 对象（片段为词表原文，
  如 `▁world`、`<bos>`、`<0xE5>`，与官方 `decode_tokens(ids, skip_special_tokens=false)` 一致）。
- 未知字段与错误类型返回 400，错误 JSON 为 `{"error":"..."}`。

响应：`{"tokens":[2,23391,1902,1]}` 或 `with_pieces=true` 时 `{"tokens":[{"id":2,"piece":"<bos>"}, ...]}`。

### POST /detokenize

请求 JSON：

```json
{"tokens": [2, 23391, 1902, 1], "skip_special_tokens": true}
```

- `tokens`：必填非负整数数组，每个 id 必须在 `[0, 262144)`；非整数、负数或越界 id 返回 400 并指明位置与值。
- `skip_special_tokens`：可选布尔，默认 `true`；`false` 时保留特殊标记原文（如 `<bos>hello<eos>`）。

响应：`{"content":"hello world"}`（JSON 转义；无效字节回退序列按官方解码器输出 U+FFFD）。

### 与 llama-server 默认值的差异（T02 约定）

字段名沿用 llama-server（`content`、`add_special`、`parse_special`、`with_pieces`、`tokens`、
`skip_special_tokens`），默认值按官方 EmbeddingGemma 2 tokenizer 对齐：

1. `/tokenize` 的 `add_special` 默认 `true`（llama-server 默认 `false`）；显式传 `false` 可省略自动 `<bos>/<eos>`。
2. `/detokenize` 新增 `skip_special_tokens`，默认 `true`（llama-server 无此开关且默认保留特殊标记），
   因此默认 `/tokenize` → `/detokenize` 可还原原文；显式传 `false` 则输出 `<bos>...<eos>`。
3. T02 的 `content` 仅接受字符串（非字符串返回 400）；未知字段严格拒绝（400 并给出字段名）。

### HTTP 鉴权（T10）

`--api-key <key>`（可重复）与 `--api-key-file <path>`（可与前者组合）在服务模式启用 API key 鉴权；两者都未提供时鉴权关闭，所有接口保持原有行为。`--api-key=<key>` 与 `--api-key-file=<path>` 的等号写法同样接受；`--api-key` 的独立取值不得以 `-` 开头（以 `-` 开头的 key 请用等号写法或文件）。key 必须是非空单 token，不含 ASCII 空白或控制字符。CLI 缺值、空值、非法值、重复 `--api-key-file` 以及非服务模式（`--self-check` / `--chunk-state-check`）使用这两个选项均以退出码 2 报错；key 值永不出现在 stderr、日志或 HTTP 响应中（`--api-key` 会保留在进程参数列表中，生产部署优先使用 `--api-key-file`）。

- **key 文件**：按行读取；每行去掉首尾空格/Tab/CR/LF，空行与首个非空白字符为 `#` 的行为注释忽略；每行一个非空单 token key。文件不存在、不可读、非普通文件（如目录）、无可用 key（空文件或仅注释）或某行含内部空白/控制字符时，服务在加载模型和监听端口前以退出码 1 失败；诊断只含路径与行号（非法行），绝不回显该行 key 或其他 key。
- **鉴权口径（llama-server 兼容子集）**：启用后，`GET /health` 与 `HEAD /health` 保持公开（不带凭据仍返回 200 `{"status":"ok"}`，加载期为 503）；其余全部路由（`POST /v1/embeddings`、`GET /props`、`GET /v1/models`、`POST /tokenize`、`POST /detokenize`、`GET /metrics` 及未知路径等）必须携带恰好一个 `Authorization: Bearer <key>` 头（scheme 大小写不敏感，凭据精确匹配任一已配置 key）。缺失凭据、错误凭据、非 Bearer scheme、空 token、重复 Authorization 头、`x-api-key` 或 `POST /health` 均返回 HTTP 401，含 `WWW-Authenticate: Bearer` 与固定 JSON 错误体 `{"error":"missing or invalid API key"}`；不区分缺失与错误凭据，不回显提供的或配置的 key，也不支持 `x-api-key`。401 后携带正确凭据的下一次请求恢复正常 200 并完成嵌入编码。
- **常量时间比较**：`src/http_auth.{h,cpp}` 逐字节累积差异、不按内容提前返回，并对全部已配置 key 依次比较；多 key 通过重复 `--api-key` 或 key 文件多行配置。
- **日志**：启动时仅打印启用状态与 key 数量（例如 `HTTP API key authentication enabled (1 key; Authorization: Bearer; GET/HEAD /health remains public)`），不记录任何 key。

```bash
# 推荐：从仅当前用户可读的文件加载 key（文件内容示例：# comment / key1 / key2）
./build/ghost-ane-embed -m /path/to/embeddinggemma-2-ane-dir \
  --cache-dir /path/to/cache --api-key-file /path/to/api-keys.txt
curl -s http://127.0.0.1:8080/v1/embeddings -H 'Authorization: Bearer <key>' \
  -H 'Content-Type: application/json' -d '{"input":"hello world","encoding_format":"float"}'
```

## 分词对齐与可复现证据

官方参考固定为 `google/embeddinggemma-2` revision `f9972ac22e696a105c482202646979e33e4b5a1e` 的
`tokenizer.json`（sha256 `4d777ef5…8be4`），由外部 `tokenizers==1.0.0` 生成预期；原生运行时不需要 Python。
T02 证据与重放方法见 [tools/gemma_tokenizer_reference/README.md](tools/gemma_tokenizer_reference/README.md)，
逐项输入/预期/实际结果见
[tools/gemma_tokenizer_reference/references/google-embeddinggemma-2/report.md](tools/gemma_tokenizer_reference/references/google-embeddinggemma-2/report.md)。

## T03 Gemma 单条文本向量证据

- 官方 PyTorch FP32 参考与用例：`tools/gemma_embedding_reference/references/google-embeddinggemma-2/`（9 条 raw 文本，含中文、代码、多语言、近 64 token 与恰好 64 token；参考模型 revision 同上，`model.safetensors` sha256 `197a3296…`）；采集与复核方法见 [tools/gemma_embedding_reference/README.md](tools/gemma_embedding_reference/README.md)。
- 真实服务逐项输入/预期/实际结果、加载 503→200、`--embedding`/`--embeddings`/省略开关、拒绝/恢复、Core ML compute plan 与运行期 IOKit ANE 客户端观测见 [docs/evidence/t03-gemma-single-embedding.md](docs/evidence/t03-gemma-single-embedding.md)（机器可读结果 [t03-gemma-single-embedding.json](docs/evidence/t03-gemma-single-embedding.json)）。
- 运行时严格零 Python 依赖；Python 仅用于外部官方参考采集与独立证据脚本。

## T06 维度与索引签名证据

- 官方 PyTorch FP32 MRL 参考：`tools/gemma_embedding_reference/references/google-embeddinggemma-2/mrl_cases.json`（9 条 raw 文本 × 4 维 `128/256/512/768`；768 维与 T03 `cases.json` 逐值一致），由外部验收环境运行 `tools/gemma_embedding_reference/generate_mrl_reference.py` 生成。
- 逐项输入/预期/实际结果（`/props`、`/v1/models` 全字段、未加载/加载中/就绪门控、36 项 MRL 向量有限值/L2 范数/官方余弦/响应签名、非法维度拒绝与恢复、重启确定性、源目录变化后签名变化、只读源哈希复核、compute plan 与运行期 ANE 观测）见 [docs/evidence/t06-dimensions-signature.md](docs/evidence/t06-dimensions-signature.md)（机器可读 [t06-dimensions-signature.json](docs/evidence/t06-dimensions-signature.json)）。
- 实测最小余弦：128 维 `0.999989870`、256 维 `0.999986831`、512 维 `0.999985529`、768 维 `0.999984094`，全部 ≥ `0.999`；L2 范数误差与截断关系均在 `1e-5` 内。
- 复现：`tools/gemma_embedding_reference/collect_mrl_evidence.py`（仅标准库，驱动真实 `ghost-ane-embed` 进程；运行时严格零 Python 依赖），命令示例见 [tools/gemma_embedding_reference/README.md](tools/gemma_embedding_reference/README.md)。

## T07 长文本与截断证据

- 官方 PyTorch FP32 CPU 长文本参考：`tools/gemma_embedding_reference/references/google-embeddinggemma-2/long_cases.json`（sha256 `a52bf745…cf67`，由外部验收 venv 运行 `tools/gemma_embedding_reference/generate_long_reference.py` 生成；同一官方模型 revision），覆盖 13 个文本函数桶的 26 个上下边界用例与 8302-token 超长输入的显式截断参考向量。
- 真实 `ghost-ane-embed` 进程逐项输入/预期/实际结果、`/props` 能力、各桶懒加载与热请求耗时、峰值 RSS、运行期 `ioreg` ANE 客户端/硬件节点、超长默认 400、`--allow-truncate` 实际用量、`-c 128` 拒绝/恢复与 CLI 非法参数见 [docs/evidence/t07-long-text-truncation.md](docs/evidence/t07-long-text-truncation.md)（机器可读 [t07-long-text-truncation.json](docs/evidence/t07-long-text-truncation.json)；服务日志与硬件快照为同前缀 `.service-*.log` / `.ane-ioreg-*.txt`）。
- 实测：26/26 边界正例全部通过；逐用例官方余弦最小 `0.999926665` ≥ `0.999`，最大 L2 范数误差 `9.76e-9`；逐桶最小余弦：`embed_64 0.999992633`、`embed_128 0.999993105`、`embed_256 0.999976210`、`embed_512 0.999968714`、`embed_768 0.999965071`、`embed_1024 0.999968237`、`embed_1280 0.999958667`、`winp1536_b512 0.999954380`、`winp2048_b512 0.999939835`、`winl3072_b512 0.999975108`、`winl4096_b512 0.999967819`、`winl6144_b512 0.999948519`、`winl8192_b512 0.999926665`。
- 口径实测：`-c 0` `/props.context_length=max_context_length=8192`；`-c 128` 接受恰好 128 tokens（`embed_128`）并对 129 tokens 返回 400；8302-token raw 输入 `/tokenize` 确认 8302、默认 `/v1/embeddings` 返回 400（含真实 8302、`8192-token` 与 `--allow-truncate` 提示、无向量），随后合法请求恢复；默认上下文加 `--allow-truncate` 截到 8192 评估 tokens（`winl8192_b512`，`usage=8192`、`original_tokens=8302`、`truncated=true`，对官方截断参考余弦 `0.999926665`）；`-c 128 --allow-truncate` 将 200 tokens 截为 128（`embed_128`，`usage=128`、`original_tokens=200`、`truncated=true`，对官方 `embed_128` upper-128 余弦 `0.999993843`）。
- 耗时与设备：同缓存热启动 `cache_decision=hit` / `compile_calls=0`，`validate_ms=208.488`、`load_ms=2184.149`、`total_ms=7574.045`，进程启动到 `/health` 200 墙钟 `7593.88 ms`（期间 503 loading）；12 个更长桶函数首次按需懒加载并复用同一 `.mlmodelc`，首次懒加载 `load_ms` 实测约 `1.8 s`（`embed_1280`）至 `60.4 s`（`embed_1024`）随函数与系统编译缓存状态而异；全部加载后代表性上边界输入热请求中位延迟 `4.46 ms`（`embed_64`）… `1075.13 ms`（`winl8192_b512`，8192 tokens）；服务 A 峰值常驻内存 `1712880 KiB ≈ 1672.7 MiB`；启动 `embed_64` 计算计划 7551 ops（4321 首选 neural_engine、权重 1.0），全部懒加载日志 `compute_units=cpuAndNeuralEngine profile=fp16`，运行期 `ioreg -l -w0 -r -c H1xANELoadBalancer` 命中 `pid <N>, ghost-ane-embed`（13 snippets），`H11ANEIn` 记录 16 ANE cores / h17 / FirmwareLoaded=Yes。
- 复现：外部验收 venv 运行 `generate_long_reference.py`、真实服务证据由 `tools/gemma_embedding_reference/collect_long_evidence.py`（仅标准库）采集；原生复核 `gemma_text_buckets_tests`、`cli_long_text_tests` 与 `gemma_long_text_blackbox`。详细命令与缓存/HOME 说明见 [tools/gemma_embedding_reference/README.md](tools/gemma_embedding_reference/README.md)。

## T13a Gemma 自动编译与缓存证据

- 缓存实现独立抽为 `src/coreml_cache.{h,cpp}`（缓存根解析、只读源指纹、cache key、manifest 序列化/校验、artifact 盘点、临时 staging 与原子发布），`src/gemma_embedding.mm` 仅接入校验命中/编译发布/加载决策与计时，避免与其他工单的权重重打包改动冲突。
- 原生单元测试 `gemma_cache_tests` 覆盖优先级、源文件/配置字段到 key 的绑定、manifest 往返、artifact 校验、原子替换与不可写路径诊断；真实进程黑盒测试 `gemma_cache_blackbox_tests` 覆盖冷启动 miss/compile、热启动 hit/load（无编译调用、缓存文件 inode/mtime/SHA 不变、冷热向量逐值一致）、`--cache-dir` / `GHOST_ANE_EMBED_CACHE_DIR` / 默认缓存根优先级、只读源临时副本改动后的新 key 重编译（旧条目不动）、manifest 元数据不匹配、损坏 manifest/artifact 安全重建、不可写路径诊断与只读源前后 SHA-256 不变。
- 逐项输入/预期/实际证据见 [docs/evidence/t13a-gemma-compile-cache.md](docs/evidence/t13a-gemma-compile-cache.md)（机器可读结果 [t13a-gemma-compile-cache.json](docs/evidence/t13a-gemma-compile-cache.json)）；采集与重放方法见 [tools/gemma_embedding_reference/README.md](tools/gemma_embedding_reference/README.md)。

## T13b 独立离线预打包证据

- `--pack-only` 复用 `GemmaEmbeddingEngine::load` 完成与正常服务完全相同的缓存段（源指纹、内容寻址键、manifest/artifact 发布、Core ML 加载与 compute plan 检查），新增 `verify_cache_entry` 在完成后再次按 manifest 校验全部 artifact/generated 文件字节数与 SHA-256；`src/coreml_cache.{h,cpp}` 新增 `invalidate_coreml_cache_entry`（先删 `manifest.json` 再删 artifact，确保失败/残缺准备永不被标记有效）。源、转换、编译、发布、加载或校验任一步失败时明确返回非零并不留下有效 manifest；正常服务遇到无效缓存仍按 T13a 安全重建。`src/cli.{h,cpp}`/`src/main.cpp` 接入 `--pack-only`（拒绝 `--self-check`/`--chunk-state-check`/服务专用开关；接受 `-m`、`--cache-dir`、`--ane-quant`、`-mm/--mmproj`，忽略 `--host/--port`）与结构化 JSON 报告，不创建 HTTP server/socket。
- 真实进程黑盒测试 `pack_only_blackbox_tests` 驱动预打包子进程并轮询 `--port` 验证无任何连接/监听，随后以同一缓存和隔离 HOME 启动真实服务验证 `decision=hit action=load compile_calls=0 compile_ms=0`、缓存条目 inode/mtime/size/SHA-256 不变、9 条官方参考向量（有限值、L2 范数、余弦 ≥ 0.999）；负例覆盖缺 `embeddings.bf16`、缺 `weight.bin`、残缺视觉媒体包与不可编译源，断言退出码 1、JSON `valid=false`/`pack_complete=false` 且缓存中无任何 `manifest.json`/staging；只读源 15 文件前后逐文件/聚合指纹与 inode/mtime/size/SHA-256 不变。纯单元测试 `pack_only_tests` 覆盖 CLI 解析/冲突/服务专用开关拒绝与缓存失效 helper。
- 逐项输入/预期/实际证据见 [docs/evidence/t13b-offline-prepack.md](docs/evidence/t13b-offline-prepack.md)（机器可读结果 [t13b-offline-prepack.json](docs/evidence/t13b-offline-prepack.json)）；采集脚本 `tools/gemma_embedding_reference/collect_pack_only_evidence.py`（仅标准库，仅外部证据采集，运行时零 Python 依赖）。
- 实测摘要（隔离 HOME=`/tmp/ghostane-t13b-home`，证据缓存根位于仓库外）：
  - 冷 `--pack-only`（空缓存根、隔离 HOME、轮询 `--port`）：exit 0，无任何监听连接，耗时 245627.482 ms，`cache_decision=miss`/`cache_action=compile`/`compile_calls=1`/`compile_ms=7505.473`/`load_ms=130485.875`，结构化报告 `valid=true`、`pack_complete=true`、`integrity_verified=true`（manifest 校验 `4 compiled files, 0 generated assets`）；发布 cache key `e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e`、源指纹 `010b870911c64c0debc1e7532e181ce1755956923cd531707ebe49f8ca94a8ec`，条目 5 文件 / 388327331 字节；`GHOST_ANE_EMBED_CACHE_DIR` 指定目录保持未创建。
  - 完整包再次 `--pack-only`：exit 0，无监听连接，`cache_decision=hit`/`cache_action=load`/`compile_calls=0`/`compile_ms=0`/`reused=true`，选中同一 key/manifest/artifact，条目 inode/mtime/size/SHA-256 前后完全不变（耗时 8034.581 ms）。
  - 同缓存/隔离 HOME 启动真实服务：就绪 8248.666 ms（加载期 503 loading），日志 `decision=hit action=load compile_calls=0 compile_ms=0`、无编译调用，条目运行后仍未被改写；9/9 官方参考向量通过（全部有限、L2 范数误差 ≤ 5e-3，实测最小余弦 0.999984094 ≥ 0.999，最大绝对差 0.000655552），SIGTERM 退出码 0。
  - 四类残缺/不可编译源（缺 `embeddings.bf16`、缺包内 `weight.bin`、视觉包缺 `position_embeddings.f16`、有效包 Manifest + 损坏 model/weights 触发真实 Core ML 编译失败）：均 exit 1、JSON `status=error valid=false pack_complete=false`、缓存内 `manifest.json`=0 且 `.staging-`=0；诊断分别命中 `embeddings.bf16 is missing or has the wrong size`、`weights/weight.bin`、`incomplete vision resources`、`Core ML package compilation failed`。
  - 只读源 15 文件 / 998383802 字节逐文件 before/after SHA-256 与 inode/mtime_ns/size 状态完全一致，聚合指纹均为 `010b870911c64c0debc1e7532e181ce1755956923cd531707ebe49f8ca94a8ec`。
  - 原生测试：`pack_only_tests` exit 0（30 checks, 0 failures）；`pack_only_blackbox_tests` exit 0（66 checks, 0 failures）；`gemma_cache_tests` exit 0（85 checks, 0 failures）；T13a 真实进程回归 `gemma_cache_blackbox_tests` exit 0（88 checks, 0 failures；运行于最终防御性 Manifest 预校验加固前的分支构建）；定向 CTest 10/10 通过。性能数字为共享主机存在其他并发工作负载时的单次实测，仅用于证明准备与热复用阶段分离（`compile_calls=1` vs `0`、`compile_ms>0` vs `0`、条目不变），不作为绝对性能上限。

## T33 有序消息与批次证据

- 逐项输入/预期/实际结果（真实 EmbeddingGemma 2 进程，热缓存、显式 `-c 64`、`fp16 / cpuAndNeuralEngine / embed_64`）：[docs/evidence/t33-ordered-messages-batch.md](docs/evidence/t33-ordered-messages-batch.md) 与机器可读 [t33-ordered-messages-batch.json](docs/evidence/t33-ordered-messages-batch.json)（原始服务日志、metrics 前后快照、硬件跟踪与测试输出同前缀存放）。
- 实测结论：`embedding_http_tests` 463 checks / 0 failures；真实进程 `messages_blackbox_tests` 71 checks / 0 failures，57 个逐项用例全部 PASS；快速相关 `ctest` 18/18 passed（9.83 s）。9 条官方参考文本作为单条 user 消息均返回 1 个 768 维向量，与等价 `input` 字符串响应逐字节一致（`max_abs_diff=0`），对官方 PyTorch FP32 参考余弦最小 `0.999984093537`（门限 0.999）。
- 有序文本段（同一组多消息 / 多 text part / 混排）始终只产生 1 个样本，usage 为拼接整段一次评估的 token 数；嵌套批 4 组官方混合返回 4 项（`data[i].index == i`，usage 28/28），每项与单独 `messages` 请求 `max_abs_diff=0`；重复、逆序、6 组、隔离变体、MRL 128（签名 `93a595e1…04c283`，usage 16/16）与 `input_type=query/document` 全部逐值一致；28/28 非法/不支持/超长载荷整体 400（无 `data`）且随后合法请求逐字节恢复。
- 描述性性能（热缓存、顺序 HTTP/1.1 客户端）：单组 `hello world` p50 `3.945 ms` / p95 `4.108 ms` / p99 `4.329 ms`，`249.53 vectors/s`；4 组嵌套批（28 tokens）p50 `14.978 ms` / p95 `15.351 ms` / p99 `15.532 ms`，`264.01 vectors/s`、`1848.10 tokens/s`；同负载 4×50 独立单组序列 `248.56 vectors/s`、`1739.89 tokens/s`。Prometheus 增量精确对上 350 个 HTTP 200 嵌入请求与 3200 prompt/total tokens；外部 10 ms 采样峰值 RSS `950,288,384 bytes`（906.27 MiB）、物理足迹 `246,859,264 bytes`（235.42 MiB）。
- 实际 ANE 证据：启动 compute plan `function=embed_64 ops=7551; neural_engine ops=4321 weight=1.000000`、热缓存 `decision=hit compile_calls=0`；嵌套批负载期间外部 `ioreg` 将真实进程归属为 `"IOUserClientCreator" = "pid 2316, ghost-ane-embed"`（H11ANEIn 记录 16 ANE cores / h17）；独立 `ane_trace` 工作窗口（60/60 嵌套批、240 向量、1680 tokens）记录 `PMP0/AF BW/ANE L0 RD` 5479→47625、`SOC-NI8 ANE UP` 7→5602（系统级计数，主机并发活动见证据说明）。
- 范围边界：T33 仅开放文本段 messages（字符串或 `[{type:"text",text}]`）；媒体 part 在 messages 内明确 400，留待 T35/T43b；role 仅校验为 `system/developer/user/assistant/tool`，不合成官方聊天模板标记。WeMM `messages` 文本路径仅由单测 fake backend 覆盖，本工单未重跑 `wemm_serving` 重型套件。

## T34 Gemma 图文联合（单图 / 图文）

- 官方多模态参考：`tools/gemma_vision_reference/references/google-embeddinggemma-2/vision_cases.json`（7 条用例：PNG/JPEG/WebP 单图与图+文、显式 `<|image|>` 占位符位置；每条含 128/256/512/768 MRL 参考向量），由外部验收环境运行 `tools/gemma_vision_reference/generate_reference.py` 对 `google/embeddinggemma-2 @ f9972ac2…` FP32 CPU 官方 `AutoProcessor + AutoModel` 采集；引擎运行时零 Python 依赖。
- 图片解码与预处理：`src/image_decode.{h,mm}` 用 Apple ImageIO/CoreGraphics 解码本地 PNG/JPEG/WebP 与 `data:image/...;base64,...`，严格 base64/URI/路径校验，永不发起网络访问；`src/gemma_vision.{h,mm}` 独立承载预处理（官方等比 bicubic 缩放、16×16 patch、位置表向量、valid mask、9 宫格池化）、视觉塔懒加载与 `vision_280` 推理；`src/gemma_embedding.mm` 仅接入多模态序列装配（`<bos>` + 文本/占位展开 `<|image>` + image soft tokens + `<image|>` + `<eos>`）与 `embed_512` 懒加载调用。
- 逐项输入/预期/实际结果、懒加载前后日志、compute plan（`vision_280`：3801 ops，其中 2183 ops 首选 neural_engine，权重 1.0）、运行期 IOKit `H1xANELoadBalancerDirectPathClient` 观测、热缓存命中（`compile_calls=0`）、缺视觉资源时文本可用与 501 诊断、同图本地路径与 data URI 响应逐字节一致均见 [docs/evidence/t34-gemma-vision-text.md](docs/evidence/t34-gemma-vision-text.md) 与机器可读 [t34-gemma-vision-text.json](docs/evidence/t34-gemma-vision-text.json)，完整日志 `docs/evidence/t34-gemma-vision-text.service-*.log`。
- 实测最小余弦（对官方 FP32 参考，7 用例 × 768d 与 MRL 128/256/512）：`0.999854`（门限 `0.999`）；最大 L2 范数误差 `7.8e-9`；冷启动首次图片请求（含视觉 `vision_280` 懒编译/加载与 `embed_512` 懒加载）约 `76.2 s`，同缓存热启动首次图片请求（`vision_280` cache hit，仍懒加载）约 `2.77 s`。
- JPEG 说明：官方参考用 Pillow/torchvision 解码；ImageIO 对低质量/4:2:0 JPEG 的 IDCT/色度上采样细节与 libjpeg 不同，锐利边缘合成图上可能使余弦低于 0.999。正例 JPEG 夹具采用 4:4:4 高质量编码（quality=98），跨解码器官方模型余弦实测 `0.999898`；ImageIO 仍承担全部 JPEG 解码。边界：多图/交错（T35）、`messages` 内的媒体 part（T33 仅文本段；媒体 messages 留 T35/T43b）、音频（T36）、视频（T37）、预加载/空闲释放（T39a/T39b）、长文本桶（T07）不在本单。
## T35 交错多图文档证据（真实 EmbeddingGemma 2 引擎）

- 实现口径：`src/embedding_http.{h,cpp}` 扩展有序图像请求契约：扁平有序对象数组（如 `[{"text":"before"},{"image":A},{"text":"middle"},{"image":B},{"text":"after"}]`）整组形成一个嵌入样本；`messages` 的 `content` 支持 `{"type":"text"}`、`{"type":"image","image":<source>}` 与 `{"type":"image_url","image_url":{"url":...}|<source>}` 按 content 精确顺序图文交替（文本含显式 `<|image|>` 时保持位置并校验占位符数等于图像数），每组一个向量；嵌套消息组每组一个样本（纯文本组保持 T33 路径，图文组走多模态），仍与 `input` 互斥；扁平混批允许纯文本串与扁平图文对象同入 `input` 数组，每项一个独立样本按顺序返回 `data[i].index=i`/向量、usage 求和；纯文本扁平对象数组形成文本批。远程 URL（有序 parts、messages image、image_url、混批）在 HTTP 层 400 且 `never downloads`；图文请求带 non-raw `input_type`/`prompt_name` 整请求 400（text-only 选项）；多图单请求超过 `-c`/8192 显式 400，不静默截断。单图本地路径/data URI 继续支持；单个扁平对象的 `image` 数组字段仍显式 400（多图须用有序 parts 或 messages 图文段）。
- 视觉与序列：`src/gemma_embedding.mm` 新增 `embed_images` 逐图解码并复用 `vision_280` 懒加载塔，按 tokenizer 占位符顺序逐图展开 `<|image>` + 该图原生 soft tokens（96×96 PNG=256、320×180 JPEG=264、160×120 WebP=266、3840×48 宽条=149 等）+ `<image|>`；总行数 = 原 token 数 + Σ(soft_i+1)，随后复用统一 `run_token_rows` 按总行数自动选最小可用文本桶 `embed_512`…`winl8192_b512` 并复用桶加载器。`embed_multimodal` 拆为清晰 video/audio/image 分派；音频路径改用 `run_token_rows` 消除旧手工执行重复；WeMM 单图后端复用 `images` 向量并对多图显式 400。缺视觉塔时多图/messages 图像请求 HTTP 501，远程 URL 仍先 400，纯文本保持可用。
- 官方多图参考：`tools/gemma_multi_image_reference/`（`generate_reference.py`、`images/` 含三张 T34 夹具副本与两张宽条 PNG、`references/google-embeddinggemma-2/multi_image_cases.json`、`multi_image_manifest.json`、`collect_evidence.py`、`render_evidence_md.py`、`README.md`）：18 条正例 + 8302 行 overflow，覆盖扁平交错两图/交换/仅图/显式占位符/三图、宽条短文档、单图回归、纯文本组、10 个多模态长度桶精确上界（512/768/1024/1280/1536/2048/3072/4096/6144/8192）及 128/256/512/768 MRL；逐项记录 prompt、有序图像 SHA-256、soft_tokens、expanded 行布局、期望桶与四个 MRL 向量。官方探针由外部 venv 的 `AutoProcessor+AutoModel` CPU FP32 采集，运行时零 Python 依赖。
- 真实服务证据：[docs/evidence/t35-multi-image-interleaved.md](docs/evidence/t35-multi-image-interleaved.md) 与机器可读 [t35-multi-image-interleaved.json](docs/evidence/t35-multi-image-interleaved.json)（41 个逐项 input/expected/actual/verdict 全部 PASS），原始 [service.log](docs/evidence/t35-multi-image-interleaved.service.log)、[blackbox-tests.txt](docs/evidence/t35-multi-image-interleaved.blackbox-tests.txt)、[ioreg H1xANELoadBalancer](docs/evidence/t35-multi-image-interleaved.ane-ioreg-H1xANELoadBalancer.txt)、[ioreg H11ANEIn](docs/evidence/t35-multi-image-interleaved.ane-ioreg-H11ANEIn.txt)、[unit-tests.txt](docs/evidence/t35-multi-image-interleaved.unit-tests.txt) 与 T33 回归 [messages-regression.txt](docs/evidence/t35-multi-image-interleaved.messages-regression.txt)。
- 实测摘要（隔离 HOME/TMPDIR、只读兼容包 `/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane`、克隆热缓存 `/tmp/ghostane-t35-cache`、热缓存就绪 `58.16 s`、观测到加载期 503、SIGTERM 退出码 0；`/props` 实际 `fp16 / original / cpuAndNeuralEngine / embed_64 / context_length=8192`，视觉塔首图请求从克隆缓存懒加载 `vision_280`）：
  - 黑盒 `multi_image_blackbox_tests`：**exit 0，59 checks / 0 failure(s)**；JSON `checks_total=58`（内置断言，另 1 项为证据写入检查）+ `checks_failed=0` + `verdict=PASS`，41/41 cases PASS。18 条官方参考用例主维度 768 与短用例 128/256/512 共 **42 个请求维度组合最小余弦 `0.999794022605`**（门限 0.999），全部有限、L2 范数误差 ≤ 2.2e-8：
    - 扁平交错两图（531 行 → `embed_768`）余弦 `0.999916917`，交换图片顺序（531 行 → `embed_768`）`0.999907810`；仅图两图（529→`embed_768`）`0.999959377`、显式占位符两图（541→`embed_768`）`0.999910626`、三图交错（801→`embed_1024`）`0.999950397`、两条宽条短文档（313→`embed_512`）`0.999979993`、单图回归（271→`embed_512`）`0.999878948`、纯文本组（6→`embed_64`）`0.999996182`。
    - 长度桶上界 512/768/1024/1280/1536/2048/3072/4096/6144/8192 行分别命中 `embed_512`、`embed_768`、`embed_1024`、`embed_1280`、`winp1536_b512`、`winp2048_b512`、`winl3072_b512`、`winl4096_b512`、`winl6144_b512`、`winl8192_b512`（每例 `usage.prompt_tokens == total_tokens == token_count`、`truncated=false`，768d 余弦 `0.999794023–0.999968039`）；8302 行 overflow 显式 HTTP 400 且错误含真实行数、8192 与 too long、无 `data`。服务日志逐桶记录 `gemma text bucket lazy-loaded` 与 `gemma image encode: images=… soft_tokens=[…] token_rows=… text_function=…`。
  - messages 单组图文交替（`type:"image"` 与 OpenAI `image_url` 混用）每组仅 1 个向量，文本+图像顺序与扁平输入/官方参考一致，对路径扁平输入 `max_abs_diff=0`、余弦 `0.999916917`/`0.999907810`；messages 三组嵌套批（图文档、纯文本、交换图文档）返回 3 项、`index=0,1,2`、`usage=1068/1068`，各组余弦 `0.999916917`/`0.999996182`/`0.999907810` 且与单独请求 `max_abs_diff=0`。扁平混批（纯文本、图文对象、纯文本）返回 3 项 `usage=283/283`，余弦 `0.999996182`/`0.999878948`/`0.999996182`、`max_abs_diff=0`；全纯文本扁平对象批返回 2 项 `usage=12/12`。两张图同时以 `data:image/png/jpeg;base64` 传入与本地路径逐值一致（`max_abs_diff=0`）且过官方门限。
  - 拒绝与恢复：远程 URL（有序 parts、messages image、image_url、混批）、缺第二图、损坏第二 data URI、显式占位符数不符（扁平与 messages）、messages audio/video 不支持、messages 缺图像源、多图带 query input_type 或 messages 图像带 prompt_name、混批非法对象/任务前缀、8302 overflow 全部 HTTP 400、无 `data`、无远程下载；每次拒绝后基准请求响应与基线**逐字节一致**。缺视觉塔 text-only 服务启动日志 `vision unavailable` 且无 lazy load；多图扁平与 messages 图像请求 HTTP 501（vision resources/text-only 诊断），远程 URL 仍 400，纯文本保持可用并逐字节恢复。
  - 描述性性能（共享主机其他负载下、单热缓存进程、顺序 HTTP/1.1）：扁平两图 531 行短请求 20 次 p50 `811.953 ms` / p95 `814.432 ms` / p99 `814.654 ms`，有效 `1.231 vectors/s`、`653.63 tokens/s`；三组批（2 个图文组 + 文本组，1068 tokens）10 次 p50 `1633.601 ms` / p95 `1641.955 ms` / p99 `1645.580 ms`，`1.836 vectors/s`、`653.57 tokens/s`；外部 10 ms 采样峰值 RSS `1,015,332,864 bytes`（约 968.3 MiB）、物理足迹 `1,109,903,472 bytes`（约 1058.5 MiB）；Prometheus 增量精确对上 30 个 HTTP 200 嵌入请求与 21300 prompt/total tokens；负载期间外部 `ioreg -r -c H1xANELoadBalancer` 命中 `"IOUserClientCreator" = "pid 84252, ghost-ane-embed"`，`H11ANEIn` 含 `ANEDevicePropertyTypeANEArchitectureTypeStr`。长桶首次懒加载等待较长（共享主机负载下每桶约十秒至百余秒，详见 service.log），不计为稳态推理延迟。
  - 回归/单测：`embedding_http_tests` 469 checks/0 failures、`gemma_vision_tests` 130 checks/0 failures（含多图/占位符/混批/冲突对齐新单测）、`gemma_video_tests` 94 checks/0 failures、`gemma_audio_tests` PASS；真实服务 `messages_blackbox_tests` 67 checks/0 failure（T33 文本/多组契约更新媒体期望后保持）。受 ANE 排程约束，本单未重跑 T34/T37 重型真实服务黑盒；共享路径由定向单测与 T35 内置单图/文本参考用例覆盖。
- 范围边界：T35 仅实现 EmbeddingGemma 2 多图/图文交替与长度桶路由；WeMM 多图仍由后端显式 400；messages audio/input_audio/video/file 与图音文交错留 T43b/T57；T54a1 逐模型重放与 T55 清单核对留给后续验收工单。详细逐项表、输入/预期/实际全文与复现命令见 [t35-multi-image-interleaved.md](docs/evidence/t35-multi-image-interleaved.md)。
## T37 Gemma 视频（采样帧 / 视觉预算 / 单视频单向量）

- 官方规则（只读官方 `processor_config.json` 的 `video_processor`）：`fps=1`、`max_frames=32`、`max_soft_tokens=140`、`overflow_strategy="uniform"`、`add_timestamps=false`、`patch_size=16`、`pooling_kernel_size=3`。官方 `EmbeddingGemma2VideoProcessor.sample_frames`：按 `step=source_fps/1` 取 `max(1,int(duration*1))` 帧，索引 `min(total_frames-1,int(i*step))`；若超过 32 帧，再按 `np.linspace(0,len-1,32,dtype=int)` 均匀抽取，帧按源索引升序解码。
- 请求格式：`POST /v1/embeddings` 的 `input` 为扁平对象 `{"video": <source>, "text": <可选>}`，或有序扁平对象数组（如 `[{"text":"before"},{"video":...},{"text":"after"}]`）；每请求仅一个视频，单样本返回单向量（`data` 恰 1 项）。`<source>` 仅接受本地 MP4/MOV/M4V 文件路径或 `data:video/{mp4,mov,quicktime,m4v};base64,...` URI；远程 `http(s)` URL 在 HTTP 层 400 拒绝且永不下载，`file://`、空值、非法 base64 均 400。文本含 `<|video|>` 占位符时保持其位置，否则在文本之后追加（仅视频时为裸 `<|video|>`）。`use_audio_in_video=false` 或省略按纯视觉编码；`use_audio_in_video=true`、`audio` 字段、`image`+`video` 混用、多视频均明确 HTTP 400（音视频联合与音图混合留给 T38）。
- 原生解码（零 Python、零 ffmpeg 子进程）：`src/video_decode.{h,mm}` 使用 AVFoundation/CoreMedia/CoreVideo（`AVURLAsset`、`AVAssetReader`、`AVAssetReaderTrackOutput` 输出 32BGRA）离线读取本地视频，按官方规则选帧并转换为 RGB8；损坏/缺失/无视频轨文件返回明确 400 诊断，拒绝后正常请求恢复。`data:video/...` 写入 `TMPDIR` 临时文件（`mkstemp`，析构删除）后同样交给 AVFoundation 解码，无网络 I/O。
- 视觉与序列：每帧以官方视频预算 `max_soft_tokens=140`（`max_patches=1260`，48px 倍数、16×16 patch、9 宫格池化，真实 soft token 数 `valid_patches/9` 随长宽比变化）经懒加载/缓存的 `vision_140` 编码（FP16 ML Program，`MLComputeUnitsCPUAndNeuralEngine`）。序列按官方展开：`<bos>` + 文本（`<|video|>` 替换为每帧 `<|image>` + 该帧 soft tokens + `<image|>`，帧按采样顺序）+ `<eos>`，对全部有效行做原生均值池化与投影，返回 768 维 L2 向量；`usage.prompt_tokens` 为实际评估行数（文本 token、特殊 token 与视频 soft tokens 之和）。`dimensions` MRL 128/256/512/768 继续适用（保留前 d 维并重新 L2 归一化）。
- 长度桶：同一文本多函数包按总行数选择最小可用函数：≤1280 用 `embed_S`（`S` 最小 ≥ 行数，含 `local_bias` 512 窗口）；1281–1536 用 `winp1536_b512`、1537–2048 用 `winp2048_b512`（单序列槽 0、`band_bias` 滑窗掩码）；2049–8192 用 `winl3072/4096/6144/8192_b512`（`band_bias` + `key_bias` 掩码，`pool=2^-10`）。超过 8192 行明确 HTTP 400，不静默截断。实际档位全部为 FP16 Core ML、`cpuAndNeuralEngine`。
- 无视觉资源：模型目录缺视觉包/位置表时保持纯文本启动，`/props` 与 `/v1/models` 只声明 `["text"]`；视频请求返回 HTTP 501（`video input is not available ... vision resources`），远程 URL 仍在 HTTP 层 400，文本请求保持可用并可从拒绝恢复。
- 官方参考与夹具：`tools/gemma_video_reference/` 保存只读官方参考生成脚本、8 条用例的 FP32 CPU 参考向量（每条含 128/256/512/768 MRL）与只读本地夹具（ProRes 4444 MOV 160×96、H.264 High 4:4:4 MP4 320×180 与多段 64×64 桶边界视频，均由 ffmpeg 仅作夹具生成，运行时不调用）。参考流程：PyAV 解码（与官方 `read_video_pyav` 同路径）→ `AutoProcessor` 官方采样/展开 → `AutoModel` FP32 平均池化；脚本逐项校验模型/配置文件 SHA-256、采样索引、每帧 soft token 数、token 数与占位符计数。详见 [tools/gemma_video_reference/README.md](tools/gemma_video_reference/README.md)。
- 逐项输入/预期/实际证据见 [docs/evidence/t37-gemma-video.md](docs/evidence/t37-gemma-video.md)、机器可读 [t37-gemma-video.json](docs/evidence/t37-gemma-video.json) 与黑盒日志 [blackbox-tests.txt](docs/evidence/t37-gemma-video.blackbox-tests.txt)。实测证据采集 61/61 项通过：8 用例 × 768d 最小余弦 `0.999286`（其余 `0.99950–0.999945`），首用例 MRL 128/256/512/768 最小余弦 `0.999286`，MOV `data:video/quicktime` 对本地路径余弦 `1.000000`；实际桶为 `embed_512/768/1024/1280`、`winp1536/2048`、`winl4096`。本次共享宿主机负载下冷启动就绪 `149.4 s`、冷首次视频请求 `213.6 s`（含 `vision_140` 懒编译/加载与首次 `embed_512`），热缓存重启就绪 `48.7 s` 且首次视频 `38.8 s`（`vision_140 cache_decision=hit compile_calls=0`）；同进程热短请求 p50 `336.7 ms`、p95 `341.2 ms`，热长视频（3938 行）`4.38 s`；冷首次视频峰值 RSS `1480.6 MiB`、全部用例后 `711.6 MiB`；运行期 `ioreg` 命中 `H1xANELoadBalancerDirectPathClient`，`H11ANEIn FirmwareLoaded=Yes`、16 核、`h17`。无视觉资源时 `/props modalities=["text"]`，视频返回 501、远程 URL 仍 400、文本前后响应一致。

## WeMM 分块状态连续性（T21）

WeMM-Embedding-Omni-0.9B 的 CPU FP32 参考路径支持分块长序列执行：`--self-check`
可附加 `--chunk-size <tokens>` 用分块路径复跑黄金向量；`--chunk-state-check <cases.json>`
以每个请求全新的状态逐块跑显式 token 序列，跨块保持 18 层 GDN conv1d 状态缓冲/FP32
递推矩阵、RoPE 绝对位置偏移和 6 层全注意力 KV 缓存，并验证 64、512、2048、8192、
32768 token 长度边界、块边界对齐及连续请求之间状态彻底清空。示例：

```bash
./build/ghost-ane-embed -m /path/to/WeMM-Embedding-Omni-0.9B \
  --chunk-state-check tools/wemm_reference/cases/long-sequence.json \
  --chunk-sizes 512,3000 \
  --chunk-reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B-long-state \
  --self-check-output /tmp/t21-long.json
```

官方长序列参考由外部 `tools/wemm_reference` 的 `chunk-reference` / `chunk-compare`
采集和独立复核；原生引擎运行时零 Python 依赖。逐项证据见
[docs/evidence/t21-wemm-chunk-state.md](docs/evidence/t21-wemm-chunk-state.md)。

## WeMM-Embedding-Omni-0.9B 正式文本服务（T23）

`ghost-ane-embed -m <WeMM-0.9B-dir>` 自动识别 WeMM 模型目录（含 `config.json`、`model.safetensors`、`tokenizer.json`，且非 EmbeddingGemma 2 Core ML 包），单进程只服务这一个模型；`--embedding`、`--embeddings` 与省略开关行为一致；`-a/--alias` 同样适用（默认对外 ID 为 `wemm-embedding-omni-0.9b`，别名时绑定别名并以 `underlying_model` 保留该规范 ID）。启动期间 `GET /health` 返回 `503 {"status":"loading"}`、`POST /v1/embeddings` 返回 `503 {"error":"model is loading"}`；全部 24 层主干 ANE kernel 准备完成后 `GET /health` 返回 `200 {"status":"ok"}`。

```bash
./build/ghost-ane-embed -m /path/to/WeMM-Embedding-Omni-0.9B \
  --host 127.0.0.1 --port 8080 --cache-dir /path/to/writable/cache
curl -s http://127.0.0.1:8080/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"input":"hello world","encoding_format":"float"}'
```

- **执行分布**：24 层混合主干（18 层 GDN `linear_attention` + 6 层输出门控 `full_attention`）全部重型线性投影与 MLP 在真实私有 `AppleNeuralEngine.framework` 上执行：每层 4 个常驻 FP16 MIL 1×1 conv / IOSurface FP32 I/O kernel，共 96 个；同输入投影融合为 GDN `[qkv,z,b,a] 1024→8224`、全注意力 `[q,k,v] 1024→5120`、MLP `[gate,up] 1024→7168`，另有 GDN `out_proj 2048→1024`、全注意力 `o_proj 2048→1024` 与 MLP `down 3584→1024`。权重源为只读 BF16 safetensors，ANE 权重/计算档位为 FP16。
- **CPU FP32 辅助**：18 层 GDN 的状态递推（causal conv1d + SiLU、gated delta recurrence、gated RMSNorm/SiLU 门控）与 6 层全注意力核心（q/k RMSNorm、partial RoPE、GQA 输出门控 softmax）、层间 RMSNorm、残差、token embedding 只读 mmap 查表与最终 `bf16_prefix` 池化保持 CPU FP32；没有 CPU 冒充 ANE 的静默回退。
- **原生语义**：原生 `tokenizer.json` 分词器渲染 WeMM 用户轮模板并以 `<embedding>`（248077）结尾；默认 1024 维，按模型原生 `bf16_prefix` 做 bf16 精度 L2 归一化，并支持 T25b 接入的 MRL 维度 `64/128/256/512/1024`（先截断后 bf16 归一化，详见下方 T25b 章节）。
- **短文本契约**：本单仅实现 64 tokens 短桶（含模板与末尾 `<embedding>`）的文本，`input` 可为单条字符串或字符串数组批量（T25c，详见下节）。超过 64 tokens 返回 HTTP 400 并报告真实 token 数与上限，不静默截断；T23 初始拒绝的 `input_type`/`prompt_name` 已由 T25a 按官方数据驱动接入；文本段 `messages`（单组或嵌套组，T33）已支持，媒体 part、与 `input` 混传和非法结构显式 400；`base64` 编码、未知字段和非法 JSON 仍显式 400 且不影响后续请求；`dimensions` 由 T25b 支持模型声明的 MRL 维度并对非法维度 400 拒绝。`/tokenize`、`/detokenize` 在 WeMM 服务下显式返回 501（不冒充兼容）。
- **准备与缓存**：首次准备从只读源解宽/融合并写 `<cache-dir>/wemm-ane-fp16` 下的 96 个 FP16 权重 blob（约 949 MB）与 manifest；缓存键覆盖 `config.json` SHA-256、完整 `model.safetensors` SHA-256、fp16 实际档位、短桶长度与 `requested_quant`（`original`/`fp16`），索引文件名也按 `requested_quant` 区分，两种模式共享缓存根时各自独立、绝不串用；热启动按源文件 size/mtime 门禁核对 manifest（含 `requested_quant`）与全部 blob 大小后复用，跳过源权重读取、融合与整文件哈希；私有 ANE 内核仍在进程内动态加载/编译。`--cache-dir` 不可写时自动无损回退为无缓存准备。
- **数值**：官方三例 HTTP 向量均为有限 1024 维，L2 范数误差 ≤ 1.03e-4；对 T19 官方 PyTorch FP32 余弦最小 0.999880，对 T20 CPU FP32 余弦最小 0.999882（FP16 高精度源门限 0.999）。
- **私有接口不可用**：`GHOSTANE_ANE_LIBRARY_PATH` 指向缺失库或缺少 `_ANE*` 类的库时，真实服务进程以退出码 1 失败，stderr 点名 `stage=dlopen` / `stage=resolve_classes`、要求类与“never falls back to CPU”，不会记录 ready 或冒充正式 ANE 成功。`otool -L` 无 `AppleNeuralEngine` 链接，Core ML 与 T20/T22 路径不变。
- **证据与重放**：逐项输入/预期/实际、设备跟踪与命令见 [docs/evidence/t23-wemm-0.9b-text-service.md](docs/evidence/t23-wemm-0.9b-text-service.md)，机器可读结果见 [t23-wemm-0.9b-text-service.json](docs/evidence/t23-wemm-0.9b-text-service.json)；外部采集/独立复核工具见 [tools/wemm_serving_reference/README.md](tools/wemm_serving_reference/README.md)。
- **范围边界**：长上下文分块服务 T24、GGUF/MLX 打包 T26/T27 不在 T23 本单；WeMM MRL 维度与签名在 T25b 接入，字符串数组批量在 T25c 接入（见下节）。媒体输入、生成与动态 MoE 不在本服务内。

## T25b WeMM MRL 维度与签名

- **契约**：`POST /v1/embeddings` 对 WeMM-Embedding-Omni-0.9B 支持 `dimensions` ∈ `[64, 128, 256, 512, 1024]`（来自只读 `config.json` 的 `matryoshka_dimensions`，并始终包含原生 1024 维；省略默认 1024）。与 EmbeddingGemma 2 的“全维归一化后截断再 FP64 重归一化”不同，WeMM 原生协议是 `bf16_prefix`：先把最终 RMSNorm hidden 保留前 1024 维并转 bfloat16，再截断到请求维度 `d`，最后在 bfloat16 精度下对前 `d` 维做 L2 归一化（分母 `max(norm, 1e-12)`，商再舍入到 bfloat16 后以 float32 返回）——即先截断后归一化。响应 `normalization` 报告 `bf16_prefix`，全部数值 bf16 可精确表示，范数误差在 bf16 精度内（实测 ≤ 0.000805，门限 0.005）。
- **实现复用**：`src/wemm_model.cpp` 既有 `mrl_prefix_pool`（`src/wemm_tensor.cpp`）承载官方 `bf16_prefix` 池化；`src/wemm_ane_model.{h,cpp}` 的 `forward_short` / `forward_sequence` 增加可选 MRL 维度参数，按请求维度直接池化最终 hidden，而非截断已归一化的 1024 维向量；`src/wemm_embedding.{h,cpp}` 在加载时从 config 收集 `mrl_dimensions` 写入 `ModelMetadata`，覆写 `embed_text` 并让 `embed_multimodal` 同时按 `request.dimensions` 池化；`src/embedding_http.{h,cpp}` 将校验后的维度传给后端，对 `bf16_prefix` 后端校验返回宽度并原样返回（不做二次 FP64 归一化），Gemma `l2` 路径保持原有 `normalize_mrl` 不变。`/props` 与 `/v1/models` 复用既有共享能力文档输出 `output_dimensions`/`mrl_dimensions`/`normalization`/`index_signature`/`index_signatures`；`/v1/embeddings` 响应携带本次 `dimensions`/`normalization`/`index_signature`。
- **签名口径**：v1 口径不变：`SHA256("GhostAneEmbed|index-signature-v1|model=wemm-embedding-omni-0.9b|dimensions=<d>|normalization=bf16_prefix|weight_source_sha256=<aggregate>|profile=ane-fp16+cpu-fp32|compute_units=privateANE+CPU")`；原始权重源聚合 `047f7b43…b4557` 覆盖只读 `config.json`/`model.safetensors`/`tokenizer.json` 的独立 SHA-256。五维原始模式签名：64 `6576c169…d01`、128 `65074b7e…57e`、256 `c178b36d…fee`、512 `c677ad8e…74e`、1024 `efe0c60b…60e`；显式 `--ane-quant fp16` 追加 `|requested_quant=fp16`，五维签名均与 original 不同。
- **非法维度与恢复**：`0`、负数、不在支持集合内的整数（`1/16/32/63/65/127/129/255/257/511/513/768/2047/2048/4096`）及浮点（`1024.0`/`256.5`）、字符串、布尔、`null`、数组/对象、`1e20`/`18446744073709551616` 均在 HTTP 校验层返回 400，错误提及 `dimensions` 并列出 `[64, 128, 256, 512, 1024]`，后端成功请求计数增量为 0；连续拒绝后合法 `dimensions=64` 与默认/显式 1024 均恢复 200 且向量与拒绝前逐值相等。
- **实测数值**：真实 WeMM 进程三官方输入 × 五维（15 项）全部 200、有限、宽度正确、bf16 可精确表示；对 T19 官方 `bf16_prefix` MRL 参考最小余弦：64 维 `0.999927`、128 维 `0.999903`、256 维 `0.999906`、512 维 `0.999884`、1024 维 `0.999880`（门限 0.999），全部范数误差 ≤ 0.000805；每个 d<1024 向量与“对 native 1024 向量前 d 维做 FP64 重归一化”的最大绝对差在 `0.000527–0.001627`（非零，证明不是全维归一化后截断重归一化）；显式 `dimensions=1024` 与省略默认响应向量逐值相等。多模态补充（T40 首例 image+text）：五维全部 bf16 可精确表示、范数误差 ≤ 0.000336、对官方 1024 final 前 d 维方向余弦 ≥ `0.999951`、签名一致；非法维度 2048/字符串 256 均 400。
- **证据与重放**：逐项输入/预期/实际见 [docs/evidence/t25b-wemm-dim-signature.md](docs/evidence/t25b-wemm-dim-signature.md)（机器可读 [t25b-wemm-dim-signature.json](docs/evidence/t25b-wemm-dim-signature.json)），外部独立采集/复核工具见 [tools/t25b_reference/README.md](tools/t25b_reference/README.md)。原生单测 `wemm_tests`（54 checks）、`model_metadata_tests`（136 checks）、`embedding_http_tests`（191 checks）、`ane_quant_tests`（98 checks）、`instance_alias_tests`（57 checks）全部 0 failures；真实进程黑盒 `wemm_serving_tests`（365 checks, 0 failures）与 `wemm_vision_blackbox_tests`（88 checks, 0 failures）退出码 0。
- **范围边界**：长上下文分块服务 T24 不在本单；多模态 MRL 仅补充方向与池化不变量（官方 vision 参考只含 1024 维 final，文本 MRL 由 T19 官方逐维参考直接对照）。

## T25a WeMM 输入任务语义（数据驱动模板与官方幂等）

- **官方事实与口径**：官方 `tencent/WeMM-Embedding-Omni-0.9B` @ `027287f57de3d701f73361bfd35a141c997ebd81` 的 `config_sentence_transformers.json` 声明 `prompts={}`；官方 `processing_wemm_embedding.py` 只把任意 `instruction` 作为导出样本 user 内容前缀（`instruction + "\n" + content`），模型卡与 config 没有固定的 query/document 指令。因此官方目录的 `raw` / `query` / `document` 都走原生 `\n<|im_start|>user\n{stripped}<|im_end|>\n` + 末尾 `<embedding>`(248077)，三者与官方 FP32 参考一致且不编造前缀。
- **数据驱动路由**：WeMM 加载时只读解析模型目录的 `config_sentence_transformers.json` `prompts`（文件缺失或字段缺失/null 视为空映射；非对象/非字符串诊断失败；空模板忽略）。`input_type` 默认 `raw`，不注入任何模板；`query`/`document` 仅在该键有非空配置模板时注入，否则按官方空目录回退为纯原生模板；`prompt_name` 在 raw/省略时可选择任意已配置键，未知/未配置为空目录 400、有目录时 400 并列出已配置键；non-raw `input_type` + `prompt_name` 冲突 400。已以配置指令开头的内容不重复叠加；指令与文本以换行连接，所有模板 token、用户轮包装和 `<embedding>` 都计入真实 64-token 预算，超长 400 报真实计数，不截断。
- **已包装输入幂等**：对齐官方 `_plain_text()`：输入 lstrip `\n` 后以 `<|im_start|>user\n` 开头时，移除可选尾随 `<embedding>` 并要求以 `<|im_end|>\n` 或 `<|im_end|>` 闭合；缺失闭合返回 HTTP 400 并保留官方诊断 `Embedding chat requires one user turn without a generation prompt`。拆包后的内容重新按当前任务语义渲染一次，绝不产生双层 user 模板或重复末尾 `<embedding>`；非前缀文本保持普通 raw 文本处理。
- **实现**：[src/wemm_task_prompt.cpp](src/wemm_task_prompt.cpp) 负责 `prompts` 加载、共享官方空白 trim、`_plain_text` 拆包及数据驱动幂等路由；[src/wemm_embedding.cpp](src/wemm_embedding.cpp) 在加载时缓存配置并 override `embed_text`，复用既有 `WemmTokenizer::encode_prompt` 与 T23 24 层 ANE 短文本前向；[src/embedding_http.cpp](src/embedding_http.cpp) 复用统一请求校验/错误分类，`prompt_name` 空值诊断改为模型无关。
- **可复现证据**：真实进程双服务采集（未改动官方目录 `prompts={}` + 临时目录测试 prompts）逐项输入/预期/实际见 [docs/evidence/t25a-wemm-task-semantics.md](docs/evidence/t25a-wemm-task-semantics.md)（机器可读 [t25a-wemm-task-semantics.json](docs/evidence/t25a-wemm-task-semantics.json)）；独立官方 PyTorch FP32 配置模板参考见 [tools/t25a_reference/references/WeMM-Embedding-Omni-0.9B-t25a](tools/t25a_reference/references/WeMM-Embedding-Omni-0.9B-t25a/manifest.json)；采集/生成与重放命令见 [tools/t25a_reference/README.md](tools/t25a_reference/README.md)。实测采集 36/36 通过，独立 C++ 黑盒 `wemm_task_blackbox_tests` 69 checks / 0 failures：官方目录 raw/query/document/flat-object 均 7 tokens、向量与 T19 官方 FP32 余弦 0.999880、彼此 max_abs_diff=0；官方目录 57 tokens 正例 200，其余未知/冲突/畸形包装 400 后恢复向量逐值相等。临时配置目录 query/document/Classification 分别 16/14/14 tokens，对官方 `processor(instruction=...)` FP32 余弦 0.999821/0.999851/0.999841，与 raw 余弦 0.913953/0.969163/0.864193，彼此互异；prompt_name、已带前缀、已包装拆包、显式 raw 等同基线（maxdiff=0）；57/64 tokens 边界 200、query 66 tokens 显式 400 并恢复；两段真实服务 10/10 与 14/14 次成功请求日志各恰含同数 `wemm request ok` 与 `final_token_id=248077 final_token_matches=true`，SIGTERM 退出 0，官方只读源清单与 `config_sentence_transformers.json` SHA-256 不变。

## T25c WeMM 批量隔离

- **契约**：`ghost-ane-embed -m <WeMM-0.9B-dir>` 的 `POST /v1/embeddings` 接受非空字符串数组 `input`（单条 raw 字符串的原有契约不变），逐项独立求值并按输入顺序返回 `data[i]`，`data[i].index == i`；`usage.prompt_tokens == usage.total_tokens` 为批内各样本真实 WeMM token 数（含原生用户轮模板与末尾 `<embedding>`）之和。单元素数组与等价单条字符串响应逐字节一致；省略 `dimensions` 默认 1024，显式 `dimensions` 支持 T25b 的 `64/128/256/512/1024`，批内每项均按该维原生 `bf16_prefix` 池化（先截断后 bf16 L2 归一化）。
- **逐项隔离**：WeMM 后端的 `embed_raw_text_batch` 在一次推理互斥锁内完成整批：先分词并校验全部元素，再按输入顺序逐条调用既有 `forward_short`。每次前向只使用本次调用新分配的 hidden/query/gate/MLP 局部缓冲，18 层 GDN 的 causal-conv/recurrence 状态与 6 层全注意力的注意力计算全部从零状态开始，不跨样本或跨请求保留任何 24 层状态，也不存在把多样本拼入同一模型序列的路径。实测同批重复、删除/插入/替换/重排伴随文本时目标向量不变，且与单条请求逐值一致（`max_abs_diff = 0`）。
- **整批拒绝与恢复**：整批先校验再前向，任一元素超长（>64 tokens）即返回 HTTP 400，错误前缀 `batch element at index i:` 并保留真实 token 数与 64 上限，不进入任何 ANE 前向、不返回部分 `data` 或部分向量；非字符串元素（数字、`null`、对象）在 HTTP 解析层返回 400 并指明 `string batch element at index i`；空数组、非法 `dimensions`/`input_type`/`prompt_name`/`encoding_format`、坏 JSON 均为 400。批内拒绝后下一条合法批次或单条请求立即 200 且与单条基线逐值相等；非 raw `input_type`/`prompt_name` 的 WeMM 任务语义仍留给 T25d，不因批量而放开。
- **实现复用**：沿用 T08 的 `EmbeddingBackend::embed_raw_text_batch` HTTP 批量解析/保序/usage 求和/输出校验与 T25b 维度校验透传；仅为其增加已校验 `dimensions` 参数，默认实现转交 `embed_text` 以保持 Gemma `l2` 与 WeMM 原生 MRL 语义。`WemmEmbeddingEngine` 声明 `supports_text_batches() = true`，与单条路径共享 `tokenize_raw_text_locked` / `forward_short_locked` 两段私有 helper，批量路径多出整批预校验、单锁覆盖与批摘要日志；`src/wemm_ane_model.cpp` 的 `forward_short` 不新增持久状态（仅补隔离口径注释）。`--help` 同步列明数组批量、全新零初始化状态、失败下标与整批 400 契约。
- **实测与证据**：真实 WeMM 进程黑盒 `wemm_serving_tests`（499 checks, 0 failures, exit 0）覆盖混合长度（7/11/24 tokens 及短输入）、重复、替换/移除/重排邻居、单元素字节一致、五维 MRL 批次、整批 400 各位置失败下标/无部分数据/立即恢复与服务日志（每条前向 `ane_layers=24 ane_kernels=96`、批摘要 `isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6`）。真实进程外部采集器 `collect_evidence.py`（exit 0, `ok=true`）以只读源官方三例文本实测：18/18 单条基线与 26/26 批次（含 13 个拒绝后立即恢复批次）全部通过，所有正例 `max_abs_diff=0`、逐值相等、bf16 可表示、官方余弦 ≥ 0.999、范数误差 ≤ 0.005、usage 精确等于真实 token 总和；13/13 整批拒绝（超长 index 0/1/2 与 dims=64 index 2、非字符串 index 1/2/3、空数组、非法 dimensions/input_type/prompt_name/encoding_format、坏 JSON）均 HTTP 400 指明失败下标且无 `data`/部分向量，下一条合法批次全部恢复 200 且逐值等于单条基线。热 prepared 缓存命中 `cache_hit=true`、总准备 `5801.2 ms`、就绪墙钟 `5838.7 ms`、峰值 RSS `875.1 MB`；4 项 49 tokens 批次的实测 batch `total_ms` 约 `202–204 ms`、有效吞吐约 `241 tokens/s`/`19.7 samples/s`，单条逐项 forward p50/p95 `52.92/98.24 ms`、批量逐项 p50/p95 `40.64/79.91 ms`（同机本次观测，非绝对上限）。逐项输入/预期/实际、原始 HTTP 响应、服务日志、ioreg 硬件记录见 [docs/evidence/t25c-wemm-batch-isolation.md](docs/evidence/t25c-wemm-batch-isolation.md) 与机器可读 [t25c-wemm-batch-isolation.json](docs/evidence/t25c-wemm-batch-isolation.json)；外部独立采集/复核工具见 [tools/t25c_reference/README.md](tools/t25c_reference/README.md)。纯单测 `embedding_http_tests`（342 checks, 0 failures, exit 0）覆盖 WeMM `bf16_prefix` 批量 seam 的五维、重复/邻居/越界整批 400/恢复/非法选项；秒级回归 `wemm_tests` 54、`model_metadata_tests` 147、`ane_quant_tests` 98、`instance_alias_tests` 57 全部 0 failures，定向 CTest 5/5 通过。
- **范围边界**：长上下文分块服务 T24、WeMM 任务前缀/任务与维度组合 T25d、GGUF/MLX T26/T27 不在本单；批量为每项独立 64-token 短桶前向（有效吞吐按批内真实 tokens / batch total_ms 记录），不宣称把多样本拼成一次 ANE 批矩阵推理；显式 `--ane-quant fp16` 批次的档位/签名隔离引用 T25b/T28 证据，本单真实进程按默认 `original`（实际 `profile=ane-fp16+cpu-fp32`）实测并记录实际档位。

## T05a EmbeddingGemma 2 官方任务前缀

- **请求语义**：`POST /v1/embeddings` 的 `input_type` 省略等同 `raw`（不添加/删除模板与特殊标记）；`query` 对照官方 `config_sentence_transformers.json` 的 `query` 模板 `task: search result | query: `；`document` 对照官方 `document` 模板 `title: none | text: `。输入已带官方 query 模板或官方文档格式（`title: <title> | text: ...`）时原样保留，不重复添加。可选 `prompt_name` 覆盖 Clustering、Classification、STS 等全部 20 个官方 prompt key（与 non-raw `input_type` 互斥）；任务模板仅用于纯文本，媒体请求带任务前缀显式 400。完整请求契约见上文 HTTP 接口。
- **实现**：[src/gemma_task_prompt.cpp](src/gemma_task_prompt.cpp) 负责官方模板表与幂等路由（`raw` 原样、非 raw 未带模板时前置一次、已带官方模板不叠加），[src/gemma_embedding.mm](src/gemma_embedding.mm) 在路由后复用既有 raw 分词/Core ML 路径；[src/embedding_http.cpp](src/embedding_http.cpp) 统一校验 `input_type`/`prompt_name` 与扁平对象；WeMM 自身任务语义由 T25a 数据驱动接入，其他未实现任务语义的后端保持 400 拒绝。
- **可复现证据**：真实 `ghost-ane-embed` 进程通过 CLI/HTTP 采集 17 项官方参考正例与 49 项检查。官方 `google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e` FP32 PyTorch 参考（prompt 配置 `config_sentence_transformers.json` sha256 `031e56a4…a7c28f5`）覆盖 raw（省略/显式）、query、document、中文、字面模板保留、已带模板不重复、带标题文档、`prompt_name` Classification/Clustering/STS 与 search_query/search_document 别名、字面 `<bos>/<eos>` 标记；实测最小余弦 0.999984862（门限 0.999），原始/查询/文档同文本余弦分别 0.9065 / 0.8043 / 0.8708（互异），已带前缀与规范请求向量逐值相等。raw 64-token 边界 200，同样文本加 query/document 模板后为 71/70 tokens 显式 400 并报真实 token 数；非法类型/未知 prompt_name/冲突/媒体带前缀均 400 且后续合法请求恢复。实际档位 `requested_quant=original`、`profile=fp16`、`compute_units=cpuAndNeuralEngine`、`embed_64` 64-token；运行期 `ioreg` 观测 `H1xANELoadBalancerDirectPathClient` 匹配真实引擎 PID，源目录只读前后 SHA-256 不变。逐项输入/预期/实际见 [docs/evidence/t05a-gemma-task-prefix.md](docs/evidence/t05a-gemma-task-prefix.md)（机器可读 [t05a-gemma-task-prefix.json](docs/evidence/t05a-gemma-task-prefix.json)），重放方法见 [tools/gemma_embedding_reference/README.md](tools/gemma_embedding_reference/README.md)。

## T15 GGUF 高精度导入（F16 / BF16，零 Python 原生转换）



- **入口与兼容**：`ghost-ane-embed -m <embeddinggemma-2-F16.gguf|embeddinggemma-2-BF16.gguf> --cache-dir <cache>`，不新增必需参数。`gguf::read_metadata` 看到 `tensor_count>0` 时进入完整文本主干加载（后台转换/编译/加载，`/health` 先 503 loading 后就绪 200）；`tensor_count=0` 的元数据 GGUF 仍走 T02 分词器模式。单进程仍只服务一个模型，GGUF 高精度模式声明 `modalities=["text"]`、不加载视觉塔，`--mmproj` 明确拒绝。

- **只读 mmap 张量解析**：`src/gguf.{h,cpp}` 新增 `gguf::MappedModel`（`O_RDONLY` + `PROT_READ/MAP_PRIVATE`），解析 GGUF v2/v3 元数据与张量信息区（name、GGUF `ne` 维序、ggml_type F32/F16/BF16/Q8_0（T16b 起另支持 Q2_K/Q3_K/Q4_K/Q5_K/Q6_K）、相对/绝对 data offset、对齐与边界），校验重复名、零/溢维、越界、非 2 的幂 `general.alignment`，Q8_0 还校验 `ne[0]` 块对齐（32 元素/块、34 字节/块含 FP16 scale `d` + 32×int8 `qs`）、块数字节大小溢出与每个块 scale 有限性；T16b 起 K 系列校验 256 元素超块对齐、超块字节大小与 FP16 `d`/`dmin` 有限性（见 T16b 节）；Q8_1、Q8_K 等未知类型仍拒绝并诊断点名张量、类型与支持集合；原文件不写入。

- **命名空间与形状映射**：`src/gemma_gguf_converter.{h,cpp}` 将 llama.cpp `gemma-embedding2` 命名空间映射到 EmbeddingGemma 2 规范布局（`token_embd.weight` → `language_model.embed_tokens.weight`、`output.weight` → `embedding_projection.weight`、`output_norm.weight` → `norm.weight`、`per_layer_model_proj.weight`/`per_layer_proj_norm.weight` → PLE 全局投影/归一化、`blk.N.attn_norm/post_attention_norm/ffn_norm/post_ffw_norm/post_norm/layer_output_scale` → 对应 5 个 layernorm 与 `layer_scalar`、`attn_q/k/v/output`/`attn_q_norm/k_norm` → self_attn、`ffn_gate/up/down` → MLP、`inp_gate/proj` → PLE block）。GGUF 维序为规范 HF 形状的反序，行主序字节不变（实测层范数/GQA/MLP/PLE 映射逐值匹配官方 safetensors）。所有张量形状、类型（高精度源 F16 允许 F16/F32 图权重、源 BF16 允许 BF16/F32；块量化源 Q8_0 或 K 系列允许 Q8_0、Q2_K/Q3_K/Q4_K/Q5_K/Q6_K 与 F16/F32 混合图权重，嵌入表必须与源 dtype 一致；见 T16a/T16b）与缺失张量校验失败时给出含 GGUF 张量名、规范槽、实际/预期形状或类型的诊断并非零退出。

- **源类型与转换**：`token_embd.weight` 类型决定实际源档位字符串 `f16-gguf`、`bf16-gguf` 或 `q8_0-gguf`（T16b 另加 `q2_k-gguf`/`q3_k-gguf`/`q4_k-gguf`/`q5_k-gguf`/`q6_k-gguf`）；Q8_0 张量按 `x[i] = float(fp16(d)) * float(int8(qs[i]))` 原生反量化为 FP32 后进入共享转换路径（图权重经 IEEE RNE 写为 FP16 ML Program 权重，嵌入表经 BF16 RNE 编码），转换报告记录 `source_details.tensor_type_counts`、`q8_0_blocks`/`q8_0_elements` 与 `weights.q8_0_tensors`；`embeddings.bf16` 由 F16（FP16→BF16 RNE）、BF16（保留）、F32（RNE）或 Q8_0（反量化→BF16 RNE）编码为 262144×512 小端 BF16。复用 T14 的共享构图/重量写出逻辑（`src/gemma_safetensors_converter.{h,cpp}` 的 `generate_gemma_package_from_source` + `src/mlprogram_writer.{h,cpp}`），生成 `EmbeddingGemma2Text.mlpackage`（`embed_64`、4,784 MIL ops、401 weight blobs）、`embeddings.bf16` 与 `conversion_report.json`；分词器继续直接从只读 GGUF 元数据加载，不在缓存合成 `tokenizer.json`。原生引擎运行时零 Python/coremltools/protobuf 依赖。

- **缓存与档位**：复用 `src/coreml_cache.{h,cpp}` 内容寻址缓存（`--cache-dir > GHOST_ANE_EMBED_CACHE_DIR > $HOME/Library/Caches/GhostAneEmbed > passwd > /tmp/GhostAneEmbed`）。`compute_gemma_gguf_source_fingerprint` 以 basename/字节数/SHA-256 绑定单个只读 GGUF；`CoreMlCacheConfig.source_dtype`（`f16-gguf`/`bf16-gguf`/`q8_0-gguf`，T16b 另加 `q2_k-gguf`/`q3_k-gguf`/`q4_k-gguf`/`q5_k-gguf`/`q6_k-gguf`）与 `requested_quant`（T28 `original`/`fp16`）进入 cache key 与 manifest 校验，F16、BF16、Q8_0 与各 K 系列缓存条目共存且互不串用。冷启动 `decision=miss action=compile` 记录原生转换/编译/加载分项；热启动 `decision=hit action=load`、`compile_calls=0`、`conversion_decision=cache-hit calls=0`，manifest 字节不变并校验 4 个编译文件 + 5 个生成资产。

- **实测精度与性能**：F16（`general.file_type=1`，218 个 F16 + 194 个 F32 图权重张量）与 BF16（`general.file_type=32`，218 个 BF16 + 194 个 F32）两种源均与官方 FP32 PyTorch 参考逐项对照：9 条原生 768 维 + 9×4 MRL（128/256/512/768）全部有限值、L2 归一化（最大 |L2-1| ≤ 2.1e-8）、逐项余弦 ≥ 0.999（最小 0.999984093537，与 T14 参考结果一致）；`/tokenize` 43/43、`/detokenize` 101/101 官方用例逐项一致。外部采集器记录冷/热就绪耗时、转换/编译/加载耗时、60 次真实嵌入负载（全 200）与运行期 `H1xANELoadBalancerDirectPathClient` IOKit `pid <server_pid>, ghost-ane-embed` 归属；compute plan `embed_64 ops=4784; neural_engine ops=4322 weight=1.000000`。逐项输入/预期/实际见 [docs/evidence/t15-gguf-high-precision.md](docs/evidence/t15-gguf-high-precision.md)（机器可读 [t15-gguf-high-precision.json](docs/evidence/t15-gguf-high-precision.json)）；采集脚本见 [tools/t15_reference/collect_evidence.py](tools/t15_reference/collect_evidence.py)。



## T16a GGUF Q8_0 块反量化导入（零 Python 原生转换）

- **入口与源**：`ghost-ane-embed -m <embeddinggemma-2-Q8_0.gguf> --cache-dir <cache>`，不新增必需参数。`token_embd.weight` 为 Q8_0 时实际源档位报告为 `source_dtype=q8_0-gguf`、`weight_conversion=q8_0-gguf-to-coreml-fp16+bf16-embedding-table`；Q8_0 源张量布局为每 32 元素 34 字节（小端 FP16 scale `d` + 32×有符号 int8 `qs`），反量化值 `x[i] = float(fp16(d)) * float(int8(qs[i]))`。单进程单模型、文本-only（`modalities=["text"]`）、64-token 短桶、768 维与 MRL `[128,256,512,768]`，`--mmproj` 明确拒绝。

- **只读 mmap 解析与拒绝**：`src/gguf.{h,cpp}` 扩展 `gguf::MappedModel` 支持 Q8_0（type 8），全程 `O_RDONLY` + `PROT_READ/MAP_PRIVATE`，校验 `ne[0] % 32 == 0` 块对齐、`blocks*34` 溢出与越界、以及每个块 scale 有限（Inf/NaN 拒绝，零/次正规有限 scale 允许）；`q8_0_decode_block`/`q8_0_validate`/`q8_0_dequantize` 为原生公开接口。T16a 采集时 Q4_K 尚未支持；T16b 起 Q4_K 及 Q2_K/Q3_K/Q5_K/Q6_K 由独立 K 系列解码接口支持（见 T16b 节），Q8_1、Q8_K 等未知类型仍在解析阶段明确拒绝并点名张量、类型/编号与支持集合（F32、F16、BF16、Q8_0、K-quant Q2_K/Q3_K/Q4_K/Q5_K/Q6_K）。

- **共享 GemmaWeightSource 与转换**：`src/gemma_gguf_converter.{h,cpp}` 识别 Q8_0 源（嵌入表必须 Q8_0；T16a 的 Q8_0/F16/F32 图权重规则在 T16b 起扩展为所有块量化源允许 Q8_0、K 系列与 F16/F32 混合，真实 llama.cpp Q8_0 文件保留 `per_layer_model_proj.weight` 为 F16）；`read_raw` 返回只读映射中的打包 Q8_0 字节，由 `src/gemma_safetensors_converter.{h,cpp}` 共享转换路径原生反量化后写入 FP16 ML Program 权重与 BF16 外部嵌入表。`conversion_report.json` 记录源类型计数（Q8_0=218/F16=1/F32=194）、`q8_0_blocks`/`q8_0_elements`、图权重 `q8_0_tensors=217`/`f16_tensors=1`/`f32_tensors=194`，无 Python/coremltools 运行时依赖。

- **缓存与档位**：`CoreMlCacheConfig.source_dtype=q8_0-gguf` 进入内容寻址 cache key 与 manifest 校验，与 `f16-gguf`/`bf16-gguf` 及 `requested_quant=original/fp16` 互不串用；冷启动 `decision=miss action=compile compile_calls=1` 记录转换/编译/加载分项，热启动 `decision=hit action=load compile_calls=0`、`conversion_decision=cache-hit calls=0`、manifest 字节不变，冷/热输出最大绝对差 0.000000000。

- **实测精度**：外部独立脚本 `tools/t16a_reference/generate_q8_0_reference.py` 只读反量化同一 Q8_0 GGUF 并用官方 `EmbeddingGemma2TextModel` CPU FP32 计算同源参考：原生 9/9 PASS、最小余弦 **0.999975520950**（门限 0.995）、最大绝对差 0.000873204，MRL 36/36 PASS（逐维最小余弦 128=0.999984457、256=0.999978770、512=0.999977734、768=0.999975521）；全部有限、L2 归一化最大偏差 2.32e-8。对官方 BF16 checkpoint FP32 高精度参考对照：原生最小余弦 **0.999671631099**、MRL 最小 0.999671631099，均 ≥0.999。官方 `/tokenize` 43/43、`/detokenize` 101/101 逐项一致；77-token 超长输入显式 HTTP 400（含 `77 tokens`/`exceeds`/`64-token`）。

- **真实 ANE 服务与负载**：冷启动（转换+编译+加载）与热缓存均走真实 `ghost-ane-embed` 进程 CLI/HTTP；实测本次采集冷就绪 295,975.9 ms（转换 1,956.7 ms、编译 476.7 ms、加载 146,585.3 ms，受共享主机 Core ML/ANE 争用影响）、热就绪 2,571.0 ms（load 96.4 ms、compile_calls=0）；compute plan `embed_64 ops=4784; neural_engine ops=4322 weight=1.000000`，运行期 `ioreg` `H1xANELoadBalancerDirectPathClient` 命中服务 pid；60 次真实嵌入负载全 200、p50 4.552 ms / p95 4.874 ms（本次采集）、峰值 RSS 100,208 KiB / 物理足迹 142,465 KiB（外部 libproc 观测）；CPU 仅做嵌入表查表/输入准备，未以纯 CPU 冒充 ANE。

- **拒绝与只读**：T16a 采集时 13 个真实 CLI 派生拒绝场景全部 PASS、exit 1：缺失张量、形状错误、Q8_0 源不支持 BF16 图权重、未知类型 Q4_K/Q8_1（Q4_K 在 T16b 起已支持，当前自动化回归以 Q8_1/Q8_K 验证未知类型拒绝）、偏移未对齐、偏移越界、Q8_0 块对齐（`ne[0]=500`）、非有限块 scale（+Inf）、最后一个块截断、架构不符、截断头、非 GGUF。T16b 后重跑 T16a 真实进程回归 96 checks、0 failures（见 T16b 节）；T16a 原始日志保留为历史采集记录。源文件在冷/热/负载/13 次拒绝前后 inode/mtime_ns/size/SHA-256 完全不变（`inputs_unchanged=true`），派生态仅在 `/tmp` 稀疏副本构造并清理。

- **证据与复现**：逐项输入/预期/实际（9 原生 + 36 MRL 同源参考及官方对照逐行、冷/热日志、拒绝诊断原文、负载分时/内存、IOKit 归属）见 [docs/evidence/t16a-gguf-q8-0.md](docs/evidence/t16a-gguf-q8-0.md) 与机器可读 [t16a-gguf-q8-0.json](docs/evidence/t16a-gguf-q8-0.json)；独立参考位于 [tools/t16a_reference/references/q8_0](tools/t16a_reference/references/q8_0)，采集/报告脚本 [tools/t16a_reference/collect_evidence.py](tools/t16a_reference/collect_evidence.py)、[render_report.py](tools/t16a_reference/render_report.py)。Q8_0 测试源为外部只读工具从只读 F16 GGUF 量化生成的仓库外文件（`/Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q8_0.gguf`，309,855,520 字节，SHA-256 `4e1661d3d692f2780816bea26b8975b43c68c2f739e4d0369616ae09cc25d833`），不入库。T15 F16/BF16 真实进程回归 157 checks、0 failures（`.t15-regression.txt`），共享转换路径未回归。

## T17 MLX affine 量化导入（2/3/4/5/6/8 位、group 32/64/128、逐模块覆盖）


- **入口与范围**：`ghost-ane-embed -m <mlx-affine-dir> --cache-dir <cache>`，自动识别带 `quantization`/`quantization_config` 的 EmbeddingGemma 2 只读目录；不新增必需参数。只服务文本主干（`modalities=["text"]`，不加载视觉塔，`--mmproj` 对 MLX 模式明确拒绝），短桶 `embed_64`、默认 768 维、MRL `[128,256,512,768]`、L2 归一化、输出 FP32；`/tokenize`、`/detokenize`、`/v1/embeddings` 与真实 ANE 执行路径和 T03/T14 一致。

- **原生零 Python 反量化**：`src/gemma_mlx_converter.{h,cpp}` 新增 `MlxAffineWeightSource`（实现共享 `GemmaWeightSource`）与 `gemma_mlx_parse_quantization` / `gemma_mlx_decode_affine`。读取 `config.quantization` 默认 `{group_size, bits, mode}` 与逐模块覆盖（`false` 保留高精度原权重、`true` 使用默认、对象可分别指定 `group_size`/`bits`/`mode`）；仅接受 affine 模式，bits ∈ {2,3,4,5,6,8}、group_size ∈ {32,64,128}，T17 交付时配置 `bits=1`/`7`、`group_size=16`/`256`、`mode=mxfp4`/`nvfp4`、未知文本模块键、全模块禁用等均显式拒绝并点名字段；自 T18a 起 `mode=mxfp4`/`mxfp8`（`group_size=32`）由下方「T18a MLX MXFP 导入」支持，`nvfp4`、未知模式及非法位宽/分组仍显式拒绝并点名字段（T17 本节与历史证据保留当时口径）。每个量化模块必须存在 `U32` packed `weight`（形状 `[rows, cols*bits/32]`，行内小端连续位流，LSB-first，兼容 3/5/6-bit 跨字节打包）、`scales`（`F32`/`F16`/`BF16`，`[rows, cols/group_size]`）与 `biases`（同 dtype/形状）；缺 weight/scales/biases、形状或 dtype 不符、未量化模块残留 scales/biases、非有限 scales/biases 等全部拒绝并点名张量。解码公式 `w = q * scale + bias` 在 CPU FP32 中计算（BF16/F16 scales/biases 先精确扩展为 FP32），量化后的图权重复用 `convert_raw_tensor_to_fp16`（IEEE RNE + 有限性/溢出检查）写入统一 ML Program `embed_64`（4,784 MIL ops、401 weight blobs）。

- **源档位、缓存与隔离**：实际源类型 `source_dtype` 由量化配置得出：全模块同一方案为 `mlx-affine-<bits>bit-g<group_size>`（如 `mlx-affine-4bit-g64`），逐模块使用不同方案为 `mlx-affine-mixed`；`weight_conversion=<source_dtype>-to-coreml-fp16+bf16-embedding-table`。`CoreMlCacheConfig.source_dtype` 与 `requested_quant`（T28 `original`/`fp16`）分别绑定 cache key/manifest；`compute_gemma_mlx_source_fingerprint` 对只读目录 `config.json`/`model.safetensors`/`tokenizer.json` 及所有常规文件做排序聚合 SHA-256，任一文件变化即选中新条目。冷启动 `decision=miss action=compile` 记录 `gemma mlx conversion decision=generated calls=1 conversion_ms=... source_dtype=... quantized_modules=...` 与 compile/load 分项；热启动 `decision=hit action=load`、`compile_calls=0`、`gemma mlx conversion decision=cache-hit calls=0`、manifest 字节不变。`/props`、`/v1/models` 与 `/v1/embeddings` 回显 `requested_quant`、`source_dtype`、`effective_profile=fp16`、`profile=fp16`、`weight_conversion`。`conversion_report.json` 的 `source_details` 逐模块记录 `bits`/`group_size`、`mode=affine`、`weight_shape`/`scales_shape`/`biases_shape` 与 dtype，以及 `schemes` 分布、量化模块数、高精度保留模块清单与 `embedding_table` 来源。

- **量化源精度口径**：门槛为对**同源 CPU FP32 反量化参考**余弦 ≥ 0.995（有限值、L2 归一化、MRL 逐维重归一化同门限），同时记录对官方高精度 FP32 参考的对照（非门槛；2/3/4-bit 等低位宽相对原始官方模型存在源量化固有偏差，例如 mixed 对官方最小余弦约 0.958、4-bit 约 0.947，而全部源对同源 FP32 反量化参考 ≥ 0.9993）。独立参考由 `tools/t17_reference/generate_reference.py` 用 numpy CPU FP32 反量化同一 MLX 源并替换官方 PyTorch FP32 模型文本权重得到；真实引擎进程输出与参考逐项对照。

- **证据与复现**：逐项输入/预期/实际见 [docs/evidence/t17-mlx-affine-import.md](docs/evidence/t17-mlx-affine-import.md)（机器可读 [t17-mlx-affine-import.json](docs/evidence/t17-mlx-affine-import.json)、黑盒输出 [t17-mlx-affine-import.blackbox-tests.txt](docs/evidence/t17-mlx-affine-import.blackbox-tests.txt)、拒绝重放 [t17-mlx-affine-import.rejections-tests.txt](docs/evidence/t17-mlx-affine-import.rejections-tests.txt)）；外部参考与采集脚本说明见 [tools/t17_reference/README.md](tools/t17_reference/README.md)。采集期间共享主机其他工单同时占用 Core ML/ANE（load average 约 9–18），故冷/热就绪绝对耗时含争用波动，同时保留转换/编译/加载分项与 compile_calls=0、conversion_ms=0 证据，不作无争用性能承诺。


## T16b GGUF K 系列块反量化导入（Q2_K/Q3_K/Q4_K/Q5_K/Q6_K + 混合布局）

- **入口与源档位**：`ghost-ane-embed -m <embeddinggemma-2-{Q2_K,Q3_K_M,Q4_K_M,Q5_K_M,Q6_K,Q4_K_M-mix-Q8_0}.gguf> --cache-dir <cache>`，不新增必需参数。`token_embd.weight` 实际类型决定 `source_dtype=q2_k-gguf`/`q3_k-gguf`/`q4_k-gguf`/`q5_k-gguf`/`q6_k-gguf`（嵌入表为 Q8_0 的混合源仍为 `q8_0-gguf`），`weight_conversion=<source_dtype>-to-coreml-fp16+bf16-embedding-table`、`requested_quant=original`、`effective_profile=profile=fp16`、`compute_units=cpuAndNeuralEngine`、`embed_64` 64-token 短桶、768 维、MRL `[128,256,512,768]`、文本-only `modalities=["text"]`，仍为单进程单模型。

- **只读 mmap 与逐类超块**：`src/gguf.{h,cpp}` 在原有 F32/F16/BF16/Q8_0 之外新增 Q2_K(10)/Q3_K(11)/Q4_K(12)/Q5_K(13)/Q6_K(14)，全程 `O_RDONLY + PROT_READ/MAP_PRIVATE`。QK_K=256 元素/超块沿连续 ne[0] 维排列，超块字节数/元素/FP16 scale 字段/反量化公式逐类实现：
  - **Q2_K** 84 字节：`scales[16]` + `qs[64]` + 尾部 `d`(offset 80) + `dmin`(offset 82)；`dl=d*(sc&15)`、`ml=dmin*(sc>>4)`，2-bit 量化按 shift 0/2/4/6 从 `qs` 提取 `y=dl*q-ml`。
  - **Q3_K** 110 字节：`hmask[32]` + `qs[64]` + `scales[12]` + 尾部 `d`(offset 108)；受保护 12 字节 6-bit scale 位域解包为 16 个 int8 `scale-32`，`hmask` 位 `m=1<<bit` 决定高 bit 补 `0` 或减 `4`，`y=d*(scale-32)*(q-((hm&m)?0:4))`。
  - **Q4_K** 144 字节：头部 `d`(offset 0)+`dmin`(offset 2)+`scales[12]`+`qs[128]`；`get_scale_min_k4` 解 8 组 6-bit `sc/m`，低 nibble `y=d*sc*q-m`，高 nibble 同样按 32 元素子块。
  - **Q5_K** 176 字节：头部 `d`+`dmin`+`scales[12]`+`qh[32]`+`qs[128]`；同 Q4_K 的 `sc/m`，`qh` 以 `u1=1<<(2g)`/`u2=2<<(2g)` 形成第 5 bit，`y=d*sc*(nibble+16*highbit)-m`。
  - **Q6_K** 210 字节：`ql[128]`+`qh[64]`+int8 `scales[16]`+尾部 `d`(offset 208)；`ql` 低/高 nibble 与 `qh` 2-bit 高 2 位组成 6-bit `q-32`，按 `y[l+0/32/64/96]=d*sc[is+0/2/4/6]*q` 输出，scales 指针按 8 字节推进。
  - 公开原生接口：`is_k_quant_type`、`k_quant_block_bytes`、`k_quant_decode_block`、`k_quant_validate`、`k_quant_dequantize`、`ggml_type_from_name`；输出按 GGUF ne/行主序打包在 mmap 只读字节上解码，不写入源文件。

- **边界与异常布局校验**：元素数必须被 256 整除；每行 `ne[0] % 256 == 0` 超块对齐（Q8_0 仍为 32）；超块计数与字节大小溢出检查、payload 不足/末尾超块截断、数据偏移未对齐/越界在 `read_model` 即拒绝并点名张量、类型、ne[0]/block。每个超块 FP16 `d`（以及 Q2_K/Q4_K/Q5_K 的 `dmin`）必须有限：Inf/NaN 拒绝并点名 `non-finite <TYPE> scale d|dmin at block N (raw fp16 0x....)`，零与次正规有限 scale 接受，有限输出不得溢出。Q8_1、Q8_K、Q4_0/IQ 等未知或中间类型仍明确拒绝。

- **共享 GemmaWeightSource、张量映射与缓存隔离**：`src/gemma_gguf_converter.{h,cpp}` 复用 T15/T16a 的 23 条 canonical EmbeddingGemma 2 ↔ llama.cpp gemma-embedding2 命名映射与 reversed ne 维序；按 `token_embd.weight` 类型判定 `source_dtype`，嵌入表必须与源 dtype 一致，块量化源图权重接受 Q8_0、Q2_K/Q3_K/Q4_K/Q5_K/Q6_K 与 F16/F32 混合（真实 K 系列文件保留 `per_layer_model_proj.weight` 为 F16；BF16 图权重拒绝，高精度 F16/BF16 源规则不变）。`read_raw` 原样返回打包超块，由 `src/gemma_safetensors_converter.{h,cpp}` 共享转换路径原生解码为 FP32 再按 IEEE RNE 写 FP16 ML Program 权重与 BF16 外部嵌入表；`conversion_report.json` 的 `source_details.tensor_type_counts` 含全部类型计数，新增 `k_quant_blocks`/`k_quant_elements` 逐类型超块统计，`weights` 新增 `q2_k_tensors`…`q6_k_tensors`，图权重计数与独立参考解析逐键一致。`CoreMlCacheConfig.source_dtype` 与单文件源指纹隔离各档缓存；冷启动 `decision=miss action=compile compile_calls=1`、`conversion_decision=generated calls=1`，热启动 `decision=hit action=load compile_calls=0`、`conversion_decision=cache-hit calls=0`、manifest 字节不变，冷/热输出最大绝对差 0.000000000。

- **真实源清单（外部只读 llama-quantize 从只读 F16 GGUF 生成，不入库，chmod a-w）**：实测独立参考解析与转换报告逐键一致：

| 源 | source_dtype | 嵌入表 | 源张量类型计数 | K 超块计数 | Q8_0 超块 | 源 SHA-256 |
| --- | --- | --- | --- | --- | --- | --- |
| Q4_K_M | q4_k-gguf | Q4_K | Q4_K=193, Q6_K=25, F16=1, F32=194 | Q4_K=970752, Q6_K=62976 | 0 | da355e8aaa8c2765109607b6177cd12a82c0ea30e17aed9b3b829bf9a94567e3 |
| Q5_K_M | q5_k-gguf | Q5_K | Q5_K=193, Q6_K=25, F16=1, F32=194 | Q5_K=970752, Q6_K=62976 | 0 | 70f6be3048b9494740522e5214ba87ff5f44adc790514de495a103598c98ec12 |
| Q6_K | q6_k-gguf | Q6_K | Q6_K=218, F16=1, F32=194 | Q6_K=1033728 | 0 | 1f1aaf23cb3b5a9723ade5e2bf034dd33681729995f36c52b56e6b54c07f6fce |
| Q3_K_M | q3_k-gguf | Q3_K | Q3_K=145, Q4_K=69, Q5_K=3, Q6_K=1, F16=1, F32=194 | Q3_K=851968, Q4_K=174080, Q5_K=6144, Q6_K=1536 | 0 | 68654c7b12a2f62b87f7a5bda334172c8c29c3e4a1f9f21c63726a591d26e518 |
| Q2_K | q2_k-gguf | Q2_K | Q2_K=145, Q3_K=72, Q6_K=1, F16=1, F32=194 | Q2_K=851968, Q3_K=180224, Q6_K=1536 | 0 | 3ca6bcb655592ba93a237d501d1de7dbdbc0baeeb34eaa2607a4b3ddba70f764 |
| Q4_K_M-mix-Q8_0（`--tensor-type attn_v=q8_0`） | q4_k-gguf | Q4_K | Q4_K=181, Q6_K=13, Q8_0=24, F16=1, F32=194 | Q4_K=958464, Q6_K=50688 | 196608 | bb67008c80491fd939722ea5cf7c4709834308bcc110dd7d9dd43334170d7a72 |

- **实测精度（同源 CPU FP32 反量化参考，门限余弦 ≥0.995；官方高精度参考仅记录对照）**：外部独立脚本 `tools/t16b_reference/generate_k_quant_reference.py` 用 NumPy 逐类反量化同一 GGUF 并把权重装入官方 `EmbeddingGemma2TextModel` FP32 CPU 生成参考。每个源原生 9/9、MRL 36/36（128/256/512/768 逐维重归一化）全部 PASS，全部有限且 |L2-1|≤1.0e-8：

| 源 | 冷原生最小余弦 | MRL128 / 256 / 512 / 768 最小余弦 | 最大绝对差 | 官方高精度原生最小余弦（仅记录） |
| --- | --- | --- | --- | --- |
| Q4_K_M | 0.999977578341 | 0.999985077856 / 0.999981204398 / 0.999979264443 / 0.999977578341 | 0.000802235 | 0.977274241408 |
| Q5_K_M | 0.999979104290 | 0.999986805818 / 0.999983561317 / 0.999980005887 / 0.999979104290 | 0.000788590 | 0.992306332520 |
| Q6_K | 0.999985593217 | 0.999992694387 / 0.999988552285 / 0.999986808649 / 0.999985593217 | 0.000618512 | 0.997441791227 |
| Q3_K_M | 0.999974519940 | 0.999987815745 / 0.999977226430 / 0.999976219432 / 0.999974519940 | 0.000869978 | 0.945894660549 |
| Q2_K | 0.999969026413 | 0.999980886619 / 0.999971212359 / 0.999968829777 / 0.999969026413 | 0.001029749 | 0.872951970549 |
| Q4_K_M-mix-Q8_0 | 0.999987210950 | 0.999992846581 / 0.999988763820 / 0.999988376808 / 0.999987210950 | 0.000724584 | 0.978471393925 |

- **真实 ANE 服务、冷热缓存与负载**：六个源均为真实 `ghost-ane-embed` CLI/HTTP 进程，compute plan 均 `embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000`，运行期 `ioreg H1xANELoadBalancer` 均命中服务 PID（原始 `.ane-ioreg-during.txt` 与硬件节点 `.ane-ioreg-H11ANEIn.txt`）；冷就绪 26,272.3–37,099.8 ms（其中转换 1,331.7–1,504.3 ms、编译 443.5–510.1 ms、加载 9,872.1–13,469.7 ms，受共享主机 Core ML/ANE 编译加载争用影响）、热就绪 1,759.2–14,207.3 ms；60 次真实 `/v1/embeddings` 负载全 HTTP 200，p50 4.221–4.435 ms、p95 4.468–4.752 ms（每源 240 prompt tokens，按默认/128/256/512/768 轮转），峰值 RSS 624,064–644,768 KiB（Q3_K_M 采样 181,648 KiB / 物理足迹 210,961 KiB）与物理足迹逐源记录；CPU 仅承载嵌入表查表/输入准备，未以纯 CPU 冒充 ANE。官方 `/tokenize` 43/43、`/detokenize` 101/101 逐源一致；77-token 超长输入六源均 HTTP 400。

- **拒绝与只读**：32 个真实 CLI 派生拒绝场景全部 PASS、exit 1：Q4_K_M 另运行 10 个通用场景（缺失张量、形状错误、BF16 图权重、未知类型 Q8_1/Q8_K、偏移未对齐/越界、架构不符、截断头、非 GGUF）；每个 K 源按其实际 `blk.0.attn_q.weight` 类型（Q4_K/Q5_K/Q6_K/Q3_K/Q2_K 以及混合源 Q4_K）逐项运行超块对齐（`ne[0]=128`）、非有限 d（+Inf，block 0）、非有限 dmin（NaN，block 1，仅 Q2_K/Q4_K/Q5_K/混合源含 dmin）与末尾超块截断。六个源在冷/热/负载/全部拒绝运行前后 inode/mtime_ns/size/SHA-256 完全不变（`inputs_unchanged=true`；`.source-sha256-{before,after}.txt`、`.source-stat-{before,after}.txt`），派生副本仅在 `/tmp` 稀疏文件构造并清理。

- **自动化与证据**：`gemma_gguf_converter_tests` 158 checks / 0 failures（`tests/t16b_k_quant_golden.h` 提供独立参考生成的 Q2_K/Q3_K/Q4_K/Q5_K/Q6_K 每类双超块 512 元素精确字面值向量，逐类校验双块 scale 区分、零/次正规有限 scale、Inf/NaN 拒绝、非 256 对齐/截断/越界/非有限映射拒绝与全 source_dtype cache key 隔离）；`gemma_converter_tests` 41 checks；8 个核心 ctest 2.03 s 全通过；六个真实 K 源黑盒（各 96–99 checks，0 failures）+ T15 F16/BF16 回归 157 checks + T16a Q8_0 回归 96 checks 全通过。逐项输入/预期/实际（六个源 9 原生 + 36 MRL 同源参考及官方对照逐行、冷/热日志、转换报告与清单、负载分时/内存/IOKit 归属、32 个拒绝诊断原文）见 [docs/evidence/t16b-gguf-k-quant.md](docs/evidence/t16b-gguf-k-quant.md) 与机器可读 [t16b-gguf-k-quant.json](docs/evidence/t16b-gguf-k-quant.json)；独立参考位于 `tools/t16b_reference/references/{q2_k,q3_k_m,q4_k_m,q5_k_m,q6_k,q4_k_m_mix_q8_0}`，采集/报告脚本 [tools/t16b_reference/collect_evidence.py](tools/t16b_reference/collect_evidence.py)、[render_report.py](tools/t16b_reference/render_report.py)、[generate_k_quant_reference.py](tools/t16b_reference/generate_k_quant_reference.py)。

- **范围说明**：本单不实现 MLX/MXFP/NVFP、UD 特殊 IQ 张量、生成、动态 MoE、远程媒体下载或宿主集成；K 系列源仍为 64-token 短桶、768 维、MRL `[128,256,512,768]`，媒体请求明确拒绝。量化源对官方高精度参考的偏差（尤其 Q4_K_M/Q3_K_M/Q2_K）为量化本身损失，仅作记录；验收门限按共同口径为同源 CPU FP32 反量化参考 ≥0.995。

## T18a MLX MXFP 导入（MXFP4 / MXFP8，OCP E2M1 / E4M3，group_size=32，UE8M0 共享尺度，无 biases）

- **入口与范围**：`ghost-ane-embed -m <mlx-mxfp-dir> --cache-dir <cache>`，自动识别带 `quantization`/`quantization_config` 的 EmbeddingGemma 2 只读目录；不新增必需参数。只服务文本主干（`modalities=["text"]`，不加载视觉/听觉塔，`--mmproj` 对 MLX 模式明确拒绝），短桶 `embed_64`、默认 768 维、MRL `[128,256,512,768]`、L2 归一化、输出 FP32；`/tokenize`、`/detokenize`、`/v1/embeddings` 与真实 ANE 执行路径和 T03/T14/T17 一致。

- **原生零 Python 解析与解码**：`src/gemma_mlx_converter.{h,cpp}` 的 `gemma_mlx_parse_quantization` / `gemma_mlx_decode_mxfp` / `MlxQuantizedWeightSource`（实现共享 `GemmaWeightSource`）扩展 T17 框架：`mode=mxfp4` 要求 `bits=4`、`mode=mxfp8` 要求 `bits=8`、两者必须 `group_size=32`；默认与逐模块对象规则均严格校验，`false`/`true`/对象覆盖可混合 `mxfp4`、`mxfp8`、`affine` 与高精度保留。`mxfp4` 每 U32 小端解 8 个 E2M1 码、`mxfp8` 每 U32 小端解 4 个 E4M3 码；`scales` 必须为 `U8` 形状 `[rows, cols/32]`，`s∈[0,254]` 解释为 `2^(s-127)`（`s=0` 为 `2^-127`，对齐 OCP 与 MLX CPU/fp8.h），`0xFF` 为 NaN 拒绝；每 32 个连续输入列共享一个 scale，解码 `element * scale` 在 FP32 中完成并拒绝任何非有限结果。MXFP 模块必须无 `biases`（存在即拒绝并点名张量）；错误 `bits`/`group_size`/`mode`、缺 weight/scales、错形状/dtype、意外 biases、E4M3 NaN 码 `0x7F`/`0xFF`、E8M0 `0xFF`、溢出均给出点名模块/张量/行列或行组的诊断。`nvfp4` 明确以 `reserved for T18b` 拒绝；8/16-bit 任意码、未知模式与未知模块键均拒绝。

- **源档位、缓存与隔离**：`source_dtype` 由实际逐模块方案得出：全模块同一方案为 `mlx-affine-<bits>bit-g<group_size>`（T17 保持）、`mlx-mxfp4-g32`、`mlx-mxfp8-g32`；混合方案中只要涉及任一 MXFP 模块即为 `mlx-mxfp-mixed`（包括 mxfp4/mxfp8 混合以及 affine+mxfp），纯 affine 多方案仍为 `mlx-affine-mixed`；`false` 保留高精度不改变方案分类。`source_kind=mlx-mxfp-directory`（纯 T17 affine 仍为 `mlx-affine-directory`），`weight_conversion=<source_dtype>-to-coreml-fp16+bf16-embedding-table`。`CoreMlCacheConfig.source_dtype` 与 `requested_quant`（T28 `original`/`fp16`）分别进入 cache key/manifest；任一源文件变化即通过 `compute_gemma_mlx_source_fingerprint` 选中新条目。冷启动 `decision=miss action=compile compile_calls=1`，日志 `gemma mlx conversion decision=generated calls=1 ... source_dtype=... quantized_modules=...`；热启动 `decision=hit action=load compile_calls=0`、`gemma mlx conversion decision=cache-hit calls=0`、manifest 字节不变。`conversion_report.json` 的 `source_details` 记录 `format=mlx-mxfp`、逐模块 `mode`/`bits`/`group_size`/`weight_shape`/`scales_shape`/`scales_dtype=U8`/`scale_encoding=ue8m0`/`has_biases=false`（affine 覆盖记录 `biases_dtype`/`biases_shape`）、`affine_quantized_modules`、`mxfp_quantized_modules`、`model_tensors=413+2*affine+mxfp` 与 `schemes`。

- **量化源精度口径**：门槛为对**同源 CPU FP32 反量化参考**余弦 ≥ 0.995（有限值、L2 归一化 |norm-1| ≤ 0.005、精确 token 数、768 原生与 MRL 128/256/512/768 逐维取同源参考前 d 维重归一化），同时记录对官方高精度 FP32 参考的余弦作为对照（非门槛：MXFP 源量化自身对官方高精度存在偏差，例如 mxfp4 最小约 0.9445、mxfp8 约 0.9947、mixed 约 0.9665；真实引擎对各源同源参考实测最小余弦均 ≥ 0.99998）。参考由 `tools/t18a_reference/generate_reference.py` 独立用 numpy CPU FP32 反量化同一 MXFP 源并替换官方 PyTorch FP32 模型文本权重得到；真实引擎进程输出与参考逐项对照。

- **证据与复现**：逐项输入/预期/实际见 [docs/evidence/t18a-mlx-mxfp-import.md](docs/evidence/t18a-mlx-mxfp-import.md)（机器可读 [t18a-mlx-mxfp-import.json](docs/evidence/t18a-mlx-mxfp-import.json)、黑盒输出 [t18a-mlx-mxfp-import.blackbox-tests.txt](docs/evidence/t18a-mlx-mxfp-import.blackbox-tests.txt)、拒绝日志 `t18a-mlx-mxfp-import.reject-*.log`）；外部参考与采集脚本说明见 [tools/t18a_reference/README.md](tools/t18a_reference/README.md)。测试源为真实 MLX 0.33.0 `mx.quantize` 生成的 3 个只读目录（`uniform-mxfp4-g32`、`uniform-mxfp8-g32`、`mixed-overrides`，位于外部 `/Volumes/外挂/cache/gemma-mlx-mxfp/`，不入库）；大权重与 MLX/PyTorch 仅用于外部参考采集，不在运行时或构建路径。

## T27 WeMM MLX affine 文本包导入（分组量化、私有 ANE FP16 缓存、bf16_prefix MRL）

- **入口与范围**：`ghost-ane-embed -m <wemm-mlx-affine-dir> --cache-dir <cache>` 自动识别带 `quantization`/`quantization_config` 的只读 WeMM 文本包（`config.json` 同架构、`model.safetensors` 仅含 `model.language_model.*`、`tokenizer.json`、可选 `config_sentence_transformers.json`）。不新增必需参数；保留原生 24 层（18 GDN + 6 full attention）私有 ANE 主干、64-token 短文本桶与 `bf16_prefix` MRL `[64,128,256,512,1024]`；`/props`、`/v1/models`、`/v1/embeddings`、`--pack-only` 与显式 `--ane-quant original|fp16` 均沿用既有契约。MLX 包只导入文本主干；配置或文件中出现视觉/听觉塔模块/张量明确拒绝，不冒充媒体支持。
- **原生解析与反量化**：新增 `src/wemm_mlx_source.{h,cpp}`：`wemm_mlx_parse_quantization` 解析 `config.quantization`（与等值 `quantization_config`）默认 `{bits, group_size, mode=affine}` 与逐模块 `false`/`true`/对象覆盖；仅接受 affine、bits ∈ {2,3,4,5,6,8}、group_size ∈ {32,64,128}，按 `text_config.layer_types` 推导 187 个可量化文本模块（embed_tokens + 每层 GDN 5 或全注意力 4 个投影 + MLP gate/up/down）。`WemmWeightSource` 复用 T17 `gemma_mlx_decode_affine` LSB-first 连续位流核（含 3/5/6-bit 跨字节、F32/F16/BF16 scales/biases），对量化 2D 权重按 `q*scale+bias` 在 CPU FP32 逻辑读取；embedding 表按行反量化，1D norm/A_log/dt_bias 与 3D conv1d 保留 BF16/F32/F16 高精度。非法位宽/分组/非 affine 模式或 `quant_method`、别名冲突、未知模块键、全禁用、缺 weight/scales/biases、形状/dtype/字节数不符、非有限 scales/biases、未启用模块残留 U32/stats、非文本张量均给出点名诊断并在监听/缓存写入前退出 1。
- **私有 ANE FP16 缓存与隔离**：`WemmAneModel` 把逻辑 FP32 权重在两后端间共享解码后按既定融合投影直接编码为 FP16，复用原 96 个私有 ANE kernel/24 层执行与 CPU FP32 辅助（GDN 递推/卷积、注意力、RMSNorm/RoPE、查表、池化）；`source_dtype` 进入缓存键（`wemm-ane-fp16-repack-v3`）、index 身份（模型路径 + requested_quant + source_dtype）与 manifest 校验，并与 `requested_quant` 正交隔离。MLX manifest 额外记录 `quantization`（默认规则、全部逐模块 bits/group_size、量化/高精度模块清单），便于逐层核对布局；`source_dtype` 非旧默认源时 `IndexSignature` preimage 追加 `|source_dtype=<...>`（BF16 原始源与旧 Gemma 签名保持原 v1 preimage）；显式 fp16 仍追加 `|requested_quant=fp16`。冷启动观测 cache miss/生成 96 个 FP16 blob，热启动 cache hit 且 manifest/index 字节不变；`weight_conversion=mlx-affine-dequant-to-cpu-fp32-then-ane-fp16`，`effective_profile=profile=ane-fp16+cpu-fp32`。
- **精度与证据**：同源 CPU FP32 反量化参考（独立 numpy 反量化同一 MLX 源后替换官方 PyTorch CPU FP32 权重）逐输入逐维余弦门槛 ≥ 0.995，同时记录官方高精度对照。真实进程正式源（uniform 3/4/5/6/8-bit g64 与 mixed-overrides 共 6 个，外部只读源 `/Volumes/外挂/cache/wemm-mlx-affine/`，不入库）冷/热全部通过（正式源最小同源余弦约 0.99979–0.99987 的实测见证据）；逐项输入/预期/实际、逐层布局、缓存 manifest/index、IOReg 归属、拒绝日志与只读源快照见 [docs/evidence/t27-wemm-mlx-text-pack.md](docs/evidence/t27-wemm-mlx-text-pack.md)（机器可读 [t27-wemm-mlx-text-pack.json](docs/evidence/t27-wemm-mlx-text-pack.json)）。T17 解码夹具另覆盖 2-bit；额外 2-bit 极端诊断源实测 ANE FP16 数值精度使 `text-zh-basic` 1024 维同源余弦 0.994880 < 0.995（CPU FP32 同源约 0.999996），该源不列入正式验收 manifest `sources`，作为已知边界记录。
- **复现**：`tools/t27_reference/` 提供外部 MLX 源生成、独立参考生成、采集与报告脚本；原生测试 `wemm_mlx_source_tests`（51 checks，合成输入+T17 21 夹具，不依赖模型）与 `wemm_mlx_blackbox_tests`（真实进程，manifest 通过 `-DGHOSTANE_WEMM_MLX_SOURCES_MANIFEST` 或环境变量提供，缺失 SKIP 77）。

## T28 原始权重与显式 FP16（`--ane-quant original` / `fp16`）

- **CLI 约定**：T28 新增 `--ane-quant <mode>`，默认 `original`，支持显式 `fp16`；两者在服务启动、`GET /props`、`GET /v1/models` 与 `POST /v1/embeddings` 中均可区分查询。T28 当时的候选尚未实现 `auto`、`w8a16`、`w8a8`、`w4a16`（退出码 1）；T32 起 `auto` 已实现（见下节 T32），T29a 起 Core ML EmbeddingGemma 2 已实现 `w8a16`（见下节），当前构建仅 `w8a8`、`w4a16` 仍以退出码 1 报保留未实现；未知值、缺少值、重复选项与非服务模式（`--self-check` / `--chunk-state-check`）用法以退出码 2 报错；`--help` 与本节同步说明。
- **档位语义**：`original` 尽量保留源数值，只允许必需的反量化、布局转换与编译，不主动二次量化。Gemma 源本身是 fp16 ML Program + bf16 外部嵌入表，`original` 与显式 `fp16` 均直通源 fp16 图（实际档位 `fp16`，不二次量化）；WeMM 源是 bf16 safetensors，而私有 ANE kernel 权重为 FP16，因此两种模式都执行必需的 BF16→FP16 编码（`original` 不冒充未转换，不进一步做 W8A16/W8A8/W4A16）。请求模式由 `requested_quant` 明确区分，实际执行档位由 `effective_profile`/`profile` 报告，源类型由 `source_dtype` 报告，转换路线由 `weight_conversion` 报告。
- **缓存与签名隔离**：Core ML `CoreMlCacheConfig.requested_quant` 进入 cache key 与 manifest 校验；WeMM 的 `requested_quant` 进入缓存键、每模式独立 index 文件名与 manifest 校验。original 与 fp16 的缓存键、清单路径、blob 目录互不相同，热启动各命中自己的条目；把 original 清单的 `requested_quant` 改为 fp16 后，original 启动会判定清单不匹配并重建恢复，绝不串用。`IndexSignature` 对显式 fp16 追加 `|requested_quant=fp16`，original 保持原 v1 签名，二者 `/props`、`/v1/models`、`/v1/embeddings` 签名均不同。
- **数值与证据**：外部验收采集器逐项记录原始权重值域、BF16→FP16 最大绝对误差/均方根误差/溢出计数（Gemma 外部 `embeddings.bf16` 原始与 ×√512 输入路径；WeMM 文本主干 BF16 safetensors 及全 checkpoint 对照），Gemma 9 条与 WeMM 3 条官方参考向量余弦（均 ≥ 0.999）、original vs fp16 实测输出对照、缓存键/清单独立性、跨档位篡改恢复、非法档位退出码与只读源前后 SHA-256 不变。逐项输入/预期/实际见 [docs/evidence/t28-original-fp16.md](docs/evidence/t28-original-fp16.md)（机器可读 [t28-original-fp16.json](docs/evidence/t28-original-fp16.json)）；采集与重放方法见 [tools/t28_reference/README.md](tools/t28_reference/README.md)。

## T32 自动档位选择（`--ane-quant auto`）

T32 把 `--ane-quant auto` 从 T28 的保留值落地为显式自动选择。auto 只依据**可重放实测记录**中当前后端、当前模型、当前只读输入版本（`input_version`）的**实际执行档位**（`effective_profile`）择优；不按文件位宽猜测档位，不把另一后端或另一输入版本的性能借给当前实例。没有记录、记录为空、无匹配、全部精度失败、或合格档位尚未被当前构建实现时，都稳定回落保真路径（`original` 的实际执行档位），并公开报告回落原因。记录的 `input_version`：Gemma Core ML 是只读源指纹（启动日志 `coreml cache decision=... source_fingerprint=...`、缓存 manifest `source.sha256`，并在无记录 auto 的 `quant_selection.input_version` 直接公开）；WeMM 是 `compute_weight_source_sha256(config.json, model.safetensors, tokenizer.json)`，即 `/props.weight_source_sha256`。

- **CLI**：`--ane-quant auto` 仅服务模式有效；新增 `--ane-quant-records <path>`（仅服务模式，缺值/空值/重复退出码 2）只在 `auto` 下读取。显式 `original`/`fp16` 始终优先并忽略 records（即使传入 records 文件）；`w8a16`、`w8a8`、`w4a16` 仍为保留未实现（退出码 1），未知值仍退出码 2。auto 指定了 records 文件但文件不可读、JSON 非法、格式不是 `GhostAneEmbed|quant-selection-records-v1`、缺必需身份字段或结构错误时，在监听前以退出码 1 失败并点名错误字段；未指定 records 或合法空/无关记录则正常启动并回落。
- **可重放记录格式**：UTF-8 JSON 对象 `{"format":"GhostAneEmbed|quant-selection-records-v1","records":[...]}`；每条记录必需 `backend`（`gemma-coreml` 或 `wemm-private-ane`）、`model`、64 位小写十六进制 `input_version`、`effective_profile`（实际执行档位、唯一候选身份）、`device`（设备/来源证据）；可选 `requested_quant` 只作来源记录（绝不用于候选计数）。`accuracy` 块存在时必需 `min_cosine`、`reference`（`official-pytorch-fp32` / `official-pytorch-bf16` / `same-source-cpu-fp32-dequantized`）、`finite`、`l2_normalized`、`per_bucket_dimension_checked`；`performance` 块存在时必需 `p50_latency_ms`、`throughput_vectors_per_second`。缺少 `accuracy`/`performance` 块不伪造数据，而是分别以 `missing-accuracy`/`missing-performance` 剔除候选；未知额外字段忽略以便记录附带完整审计信息。
- **候选归并与精度门槛**：先按 `backend + model + input_version` 过滤，再按 `effective_profile` 分组（同一实际档位不得因 `original` 与 `fp16` 两个请求名重复计数）；同一组内**任何**记录精度失败/门限不足/缺性能都会剔除整个实际档位；同组多条记录的性能采用保守最差值（`p50_latency_ms` 取最大、`throughput_vectors_per_second` 取最小），请求名只保留为排序后的 `request_names` 来源。共同精度门槛按实际档位类别与参考类型执行：FP16/高精度源对官方 PyTorch ≥ 0.999，或对同源 CPU FP32 反量化参考 ≥ 0.995；W8A16/W8A8 对官方 PyTorch ≥ 0.995；W4A16 只接受同源 CPU FP32 反量化参考且 ≥ 0.995；三类都要求 `finite`、`l2_normalized`、`per_bucket_dimension_checked` 为 true。未知档位类别或错误参考类型直接剔除。当前构建已实现的实际档位集合：Gemma 为 `fp16`、WeMM 为 `ane-fp16+cpu-fp32`；记录中合格但当前未实现的低精度档位以 `profile-not-implemented` 剔除，后续量化工单扩展实际档位集合后同一记录即可参与择优。在合格且已实现的候选中按最高实测吞吐量选择；吞吐相同取较低 `p50_latency_ms`，再相同按 `effective_profile` 字典序，保证确定性。
- **选择依据与公开报告**：启动日志输出 `ane quant: requested_quant=... effective_profile=...` 与 `ane quant selection: requested_quant=auto effective_profile=... decision=... reason=... input_version=... ...`。`GET /props`、`GET /v1/models` 与 `POST /v1/embeddings` 对 auto 都携带 `requested_quant="auto"`、实际 `effective_profile`/`profile` 及 `quant_selection` 对象：`decision`（`selected` 或 `fallback-original`）、`reason`、`detail`、`input_version`、`records_source`（未提供为 null）、`records_provided`、`records_total`、`matching_records`、`unique_profiles`、`selected_profile`（回落为 null）、`qualified_candidates`（`effective_profile`/`p50_latency_ms`/`throughput_vectors_per_second`/`record_count`/`request_names`，按选择顺序）与 `rejected`（档位、原因、明细）。`reason` 取值：`fastest-qualified-profile`、`no-records-source`、`no-records`、`no-matching-records`、`no-qualified-profiles`、`no-implemented-profiles`；剔除原因：`missing-accuracy`、`invalid-accuracy-reference`、`invalid-accuracy-value`、`accuracy-gates-failed`、`accuracy-below-threshold`、`missing-performance`、`invalid-performance`、`unsupported-profile-class`、`profile-not-implemented`。显式 `original`/`fp16` 不输出 `quant_selection`。
- **缓存与 IndexSignature 隔离**：auto 的 `requested_quant="auto"` 绑定进 Core ML cache key 与 manifest（实际 profile 仍报告为选中的 `fp16`，与 original/fp16 的缓存条目互不串用；auto 首次命中新键需编译一次，后续回退/选中只要实际档位相同就复用同一条 auto 缓存）；WeMM 的 `requested_quant=auto` 进入缓存键、独立 index 文件名与 manifest（auto 先一次计算输入版本哈希并把预哈希身份交给模型，避免重复读取多 GB safetensors）。`IndexSignature` 对 auto 追加 `|requested_quant=auto`，与默认 original（无后缀）及显式 fp16（`|requested_quant=fp16`）在全部 MRL 维度均不同；即使 auto 回落 original，其签名与缓存仍保持 auto 身份，绝不冒充 original。
- **验证与证据**：纯单元 `ane_quant_auto_tests` 104 checks（记录解析/缺失数据/精度门槛/多合格候选排序/去重/显式优先/CLI/报告/签名与缓存隔离以及加载 [docs/evidence/t32-records/](docs/evidence/t32-records/) 下可重放记录文件覆盖零个、一个、多个合格候选与精度失败剔除）；`ane_quant_tests` 同步更新为 100 checks；相关回归单测 `model_metadata`、`embedding_http`、`cli_long_text`、`pooling`、`selfcheck_cli`、`metrics`、`instance_alias` 全部 0 failures。真实热缓存克隆进程黑盒 `ane_quant_auto_blackbox_tests` 114 checks / 0 failures：默认 original 热命中 `compile_calls=0`，auto 无记录回落、记录精度失败、低精度未实现、跨后端/跨输入版本无匹配、以及 `original`+`fp16` 双记录归并为一个实际 `fp16` 候选并选中；核对官方向量余弦 ≥ 0.999（最小 0.999984）、输出与默认 original 逐值一致、auto 键 `b776...` 与 original 键 `e6bd...` 独立及 manifest/签名隔离、非法/缺失 records 文件监听前退出码 1、源目录只读不变。记录 fixture 是**合成回放输入**，用于验证选择规则，不冒充新的真实性能或低精度精度测量；真实后端多档表现与实测记录由 T53c（Core ML）和 T53d（私有 ANE，不借用另一后端性能）分别联验。逐项输入/预期/实际见 [docs/evidence/t32-auto-quant-selection.md](docs/evidence/t32-auto-quant-selection.md)（机器可读 [t32-auto-quant-selection.json](docs/evidence/t32-auto-quant-selection.json)）、[单元输出](docs/evidence/t32-auto-quant-selection.unit-tests.txt)、[黑盒输出](docs/evidence/t32-auto-quant-selection.blackbox-tests.txt)、[help](docs/evidence/t32-auto-quant-selection.help.txt) 与真实服务日志/响应 `docs/evidence/t32-gemma-*.{log,props.json,models.json,embedding.json}`。

## T29a Core ML · W8A16（`--ane-quant w8a16`）

- **支持范围与 CLI 约定**：`ghost-ane-embed -m <官方 EmbeddingGemma 2 safetensors 目录> --ane-quant w8a16 [--cache-dir <dir>]` 在 Core ML 路径显式选择 W8A16，从只读官方高精度 safetensors 原生转换、编译、缓存到 HTTP 编码端到端可用；`--pack-only` 同样支持。w8a16 仅适用于官方高精度 safetensors 文本主干：预构建 `.mlpackage`、GGUF（含 Q8_0 已量化）或 MLX/已量化源、WeMM 后端、媒体塔与 `--mmproj` 在加载/准备前明确拒绝（退出码 1，诊断点名组合，不静默冒充 w8a16）；`auto`/`w8a8`/`w4a16` 仍为保留未实现退出 1，未知值/缺值/重复/非服务模式退出 2。当前 T29a 证据覆盖文本 64-token 短桶、768 维与 MRL 128/256/512/768；W8A16 更长长度桶及媒体塔不在本单范围，后续接入时按共同口径补测。
- **实际压缩口径与激活精度**：转换器复用 T14 共享图，只压缩线性/投影权重（`linear`/`matmul` 的权重张量），非线性的 RMSNorm/标量/RoPE 等保持 fp16，外部 `embeddings.bf16` 保持原始 BF16 表。218 个线性/投影源 BF16 张量（136,708,096 元素）按输出通道（axis 0）做 `LINEAR_SYMMETRIC` int8 仿射：每个输出通道 `scale_fp16 = max_abs / 127`、`zero_point = 0`、`q = clamp(round_to_nearest_even(w / scale), -127, 127)`，共发射 241 个 MIL `constexpr_affine_dequantize` 属性算子（含 24 个 PLE slab），原生 C++ 直接写 protobuf 与 `weight.bin`，零 Python/coremltools 运行时依赖。权重压缩数据写入 `weight.bin`：int8 payload 136,708,096 B、fp16 scale 427,520 B、逻辑 int8 zero_point 213,760 B；INT8 quantized/zero_point blob 条目版本为 4、FP16 scale 为 1（Core ML 执行计划加载器要求；版本不匹配会被运行时拒绝）。激活始终为 fp16（图输入/中间/输出 fp16，最终 cast fp32 做 L2），与压缩权重分开报告。
- **档位、精度与签名**：`/props`、`/v1/models`、`/v1/embeddings` 与 `conversion_report.json` 报告 `requested_quant=w8a16`、`effective_profile=profile=w8a16`、`weight_precision=int8-per-output-channel-affine`、`activation_precision=fp16`、`weight_quantization=constexpr_affine_dequantize-int8-symmetric-per-output-channel`、`weight_conversion=read-only-official-safetensors-to-coreml-w8a16-int8-per-output-channel-constexpr_affine_dequantize-fp16-activation`；非 W8A16 模式的 `weight_precision/activation_precision/weight_quantization` 为 `fp16/fp16/none`，既有 original 签名保持原 v1 不变。W8A16 `IndexSignature` preimage 含 `|profile=w8a16|...|requested_quant=w8a16`；768 维签名 `9446b3a55c7f41c8df55c221de06e4d9b47b28fb43d8be75e16a5936693d1ac9`，与同源 fp16 `4bcff2cc86a378c366768691a72d6d0ce171cf523e1db2400240403b8de80f6b` 及每维 MRL 签名均不同。缓存键彼此独立：W8A16 `ecb63b132e07d0950202a59ba93718b219668404d3e2c6445d95374ddd912a4c`，同源 fp16 `2cb5dfdb00b35dd0025c49e62e45c1fac1501b8b6d28596d47393b9334b1ba2c`；manifest 各自记录 `profile/requested_quant`。
- **真实进程实测（官方参考门限 cosine ≥ 0.995）**：外部独立 numpy 审计同源 218 张量（136,708,096 元素）逐输出通道重做 int8 量化/反量化，字节数、零行、截断计数与引擎转换报告完全一致；最大绝对反量化误差 0.0425415039062，RMS 0.000553471259329，无溢出/非有限值。真实服务 `/health` loading 503→ready 200；9 条官方 PyTorch FP32 参考向量全部 HTTP 200、768 维有限、L2 归一化（最大 |L2-1| ≤ 7.2e-9），最小官方余弦 **0.999654203116**，最大 max_abs_diff 0.0039527155；36 条 MRL（128/256/512/768）逐桶全部有限、L2 归一化、逐维签名匹配，逐维最小余弦分别为 0.999797228626 / 0.999711368037 / 0.999657255113 / 0.999654203116；对同源 fp16 的最小余弦 0.999632161198（9 原生与 36 MRL）。77-token 输入明确 HTTP 400（诊断含 `77 tokens`/`64-token`/`--allow-truncate`），随后合法请求恢复 200。
- **体积、准备、延迟、内存与 ANE 归属（同机同输入 W8A16 vs 同源 fp16）**：只读源保持只读（9 个文件大小/mtime/SHA-256 前后一致）。W8A16 `.mlpackage/weight.bin` 137,755,648 B vs fp16 273,791,616 B（50.31%，编译后同为 137,755,648/273,791,616 B）；`.mlpackage` 总量 138,388,398 vs 274,377,880 B（50.44%）；包含未变的外部嵌入表 268,435,456 B 与 tokenizer 的缓存生成资源总量 439,003,867 vs 574,992,526 B（76.35%）。`--pack-only` 冷准备实测 conversion 1467.580 vs 1811.149 ms、compile 348.057 vs 489.077 ms、load 12685.082 vs 23169.724 ms、total 36901.010 vs 54258.007 ms；热缓存启动到 `/health` ready 2282.248 vs 2148.192 ms。90 次单条短请求端到端回环 HTTP 延迟 p50/p95：4.046/4.829 ms vs 4.094/5.329 ms；8 条批量有效吞吐中位 267.627 vs 268.143 条/s（4984.6 vs 4994.2 prompt tokens/s）；约 40ms 采样峰值 RSS 320,816 vs 321,584 KiB（phys_footprint 309,648 vs 310,416 KiB）。Core ML `MLComputePlan` 真实加载：W8A16 `ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000`（与 fp16 相同）；运行期外部 `ioreg` `H1xANELoadBalancer` 观测到 `IOUserClientCreator = "pid 66864, ghost-ane-embed"`（fp16 同观测 1 条），并保存 `H11ANEIn` 硬件节点快照。延迟/吞吐/内存为当前主机单次观测值，不作跨机性能承诺。
- **可重放证据**：逐项输入/预期/实际、完整向量与硬件/日志证据见 [docs/evidence/t29a-coreml-w8a16.md](docs/evidence/t29a-coreml-w8a16.md)、机器可读 [t29a-coreml-w8a16.json](docs/evidence/t29a-coreml-w8a16.json)、完整 HTTP 响应 [t29a-coreml-w8a16.responses.json](docs/evidence/t29a-coreml-w8a16.responses.json)、真实 `--help` 原文 [t29a-coreml-w8a16.help.txt](docs/evidence/t29a-coreml-w8a16.help.txt)、冷准备 stdout/日志 `t29a-coreml-w8a16.{w8a16,fp16}.pack-only.{json,log}`、服务日志 `t29a-coreml-w8a16.{w8a16,fp16}.service.log`、IOKit 快照 `t29a-coreml-w8a16.ane-ioreg-{during.w8a16,during.fp16,H11ANEIn}.txt`；外部采集与独立参考说明见 [tools/t29a_reference/README.md](tools/t29a_reference/README.md)，采集脚本 [tools/t29a_reference/collect_evidence.py](tools/t29a_reference/collect_evidence.py)（Python/numpy 仅外部验收，运行时零 Python）。
- **单元与回归**：`coreml_w8a16_tests`（22 checks）覆盖对称 int8 量化/误差统计/零行/舍入/溢出拒绝、INT8+FP16 blob 条目版本与 `constexpr_affine_dequantize` 原生 MIL 属性序列化；`ane_quant_tests`（125 checks）扩展解析、后端支持矩阵、策略精度字段、/props//v1/models//v1/embeddings 与独立 w8a16 cache key/manifest/IndexSignature；既有 `gemma_converter_tests`、`gemma_cache_tests`、`pack_only_tests`、`model_metadata_tests` 回归通过。

## T29b 私有 ANE · W8A16（WeMM-Embedding-Omni-0.9B `--ane-quant w8a16`）

- **CLI 约定与错误组合**：`--ane-quant w8a16` 仅在 WeMM 私有 ANE 后端启用；`--help` 同步说明 implemented modes `original`, `fp16`, `w8a16`、w8a16 的 int8 权重/fp16 激活与独立缓存，以及保留未实现档位 `auto`/`w8a8`/`w4a16` 的退出码 1 拒绝、未知/缺值/重复/非服务模式的退出码 2 拒绝。EmbeddingGemma 2 Core ML 与 w8a16 的非法组合在准备/编译/监听前以退出码 1 明确拒绝并点名 "not supported by the EmbeddingGemma 2 Core ML backend; w8a16 is implemented only on the WeMM private ANE backend"，且不创建 Core ML 缓存目录；`--pack-only -m <Gemma> --ane-quant w8a16` 同样失败退出（不以拒绝代替实现 WeMM 正例）。
- **权重与激活精度（真正的原生 W8A16）**：`src/ane_w8a16.{h,cpp}` 对只读 BF16 源解宽后的每个融合投影按**输出通道**做对称 int8 量化：`scale = fp16(max_abs(row)/127)`、`q = clamp(round_even(w/scale), -127, 127)`（零行 scale=0/q=0；NaN/Inf/尺寸不符拒绝），随后把每内核 ANE weight file 写成三个带类型 64 字节头的 BLOBFILE：int8 qweight（type=4，[out,in,1,1]）、fp16 per-output-channel scale（type=1，[out]）、int8 zero_point（type=4，[out] 全 0）。`src/ane_private.mm` 的 `LinearKernel::load_w8a16` 生成 MIL `constexpr_affine_dequantize(axis=0)`（quantized_data/scale/zero_point 均引用同一 `@model_path/weights/weight.bin` 的对应 blob 头偏移），由私有 ANE 编译器原生解压为 FP16 1x1 conv 权重；激活输入仍为 FP32 IOSurface → MIL cast FP16（A16）→ FP16 conv → FP32 输出。24 层 96 个私有 ANE kernel 全部为 W8A16（无 CPU 冒充；CPU 仍仅做 GDN/attention 辅助 FP32、嵌入查表与归约）。`src/ane_private.h` / `src/wemm_ane_model.{h,cpp}` 缓存只存 int8 qweight + fp16 scale（`.w8a16`，16 字节头），热启动 decode 后重建同一带类型 blob 并继续通过原生 MIL 解压。
- **档位与元数据**：WeMM w8a16 的 `requested_quant=w8a16`、`source_dtype=bf16-safetensors`、`weight_conversion=bf16-source-to-ane-w8a16-per-output-channel-int8-weights-fp16-activations`、`effective_profile=profile=ane-w8a16+cpu-fp32`，并在 `/props`、`/v1/models`、`/v1/embeddings` 同时报告 `weight_precision=int8-per-output-channel-symmetric`、`activation_precision=fp16` 与 `weight_storage=int8-qweight+fp16-per-output-channel-scale+int8-zero-point-ane-weight-file-constexpr-affine-dequantize`。适用模态为 WeMM 文本主干，W8A16 只替换同一 24 层主干权重、媒体塔仍为 CPU FP32（不虚报 ANE）；真实服务 smoke 验证 image+text HTTP 200（tokens=74/chunks=2/ane_kernels=192、日志 text_profile=ane-w8a16+cpu-fp32 vision_device=cpu）与 audio+text HTTP 200（tokens=167/chunks=3/ane_kernels=288、日志 text_profile=ane-w8a16+cpu-fp32 audio_device=cpu），随后文本恢复 200、退出 0（见 [media-smoke.json](docs/evidence/t29b-wemm-w8a16.media-smoke.json)）；MRL 五维 `[64,128,256,512,1024]`、固定短桶 64 tokens（含模板与末尾 `<embedding>`），请求格式为 WeMM 文本 `POST /v1/embeddings` JSON `input`（后端只接受单字符串，不接受批量数组）；超长输入 HTTP 400 后合法请求恢复。original/fp16 原有字段保持不变。
- **缓存与签名严格隔离**：`src/wemm_ane_cache.{h,cpp}` 为 w8a16 提供独立根目录 `<cache_dir>/wemm-ane-w8a16`、格式版本 `wemm-ane-w8a16-repack-v1`、manifest profile `ane-w8a16`、`index` 身份（含 `cache_format`）、内容寻址缓存键与 `.w8a16` blob；original/fp16 保持 `<cache_dir>/wemm-ane-fp16`、`wemm-ane-fp16-repack-v2`、`ane-fp16`、`.fp16` 与 T28 原缓存键公式（历史缓存兼容）。实测同缓存根三档位 key 互异：w8a16 `7ecdf227…baf1`、fp16 `51ddf56d…3f36`、original `99ab552e…1c03`；w8a16 manifest 记录 96 个内核逐条 `weight_precision`、`cached_weight_bytes` 与 `fp16_equivalent_bytes`，`/props` 五维签名全部与 original/fp16 不同：w8a16 默认 1024 维签名 `c6260ca9…679b`，fp16 `5f752279…790d`，original `efe0c60b…b60e`。
- **内存与权重体积（同条件实测）**：w8a16 96 个 `.w8a16` 缓存文件共 **498,416,256 字节**（每内核 16 字节头 + out*in int8 + out fp16 scale），同款 96 个 fp16 权重 payload 为 **995,229,696 字节**，缩小 **49.9195%**；ANE weight file 还含 3 个 64 字节类型头与 int8 zero point（合计约 499.2 MB），全部仅存储压缩权重表示。准备分项（同机同日 clean window）：w8a16 冷启动 `total_prepare_ms=11175.2`（`weight_prepare_ms=2093.3`、`ane_compile_ms=4105.6`、`ane_load_ms=726.6`），进程就绪墙钟 ready_ms=11.19 s，准备峰值 RSS 2271.9 MiB；fp16 冷启动 `total_prepare_ms=6613.0`（weight 1291.0 / compile 3352.9 / load 467.2），ready 6.67 s，峰值 RSS 2295.8 MiB；original 冷启动 `total_prepare_ms=7501.9`、ready 7.55 s、峰值 2324.0 MiB。w8a16 热缓存命中 `cache_hit=true cache_status=hit`：`total_prepare_ms=5029.2`（weight 854.8 / compile 3155.4 / load 616.8），ready 5.07 s，峰值 RSS 1285.6 MiB；fp16 热启动 `total_prepare_ms=5344.6`（weight 1129.4 / compile 3381.3 / load 492.0），ready 5.39 s，峰值 1302.7 MiB；w8a16 热/冷向量 max_abs_diff=0。原生 int8 `constexpr_affine_dequantize` 编译准备成本实测高于 FP16，本报告按实测记录，不预设未经测量的提速。
- **延迟分项与吞吐（热启动同条件，w8a16 vs fp16）**：单条短文本 60 次 HTTP 往返：w8a16 p50/p95/p99 = **36.617/38.297/39.185 ms**，fp16 = 38.184/38.875/41.256 ms；服务日志分项中位 `ane_eval_ms` 14.814 vs 17.252、`forward_ms` 对应见证据表。批量负载：WeMM 后端只接受单字符串 input，故以 3 条独立官方文本并发 HTTP 请求为一轮、20 轮，有效吞吐 w8a16 **18.858 vectors/s、264.02 tokens/s** vs fp16 17.071 vectors/s、238.99 tokens/s（每轮 3 向量共 60 向量）。长文本代表（32 词、远低于 64-token 桶）：15 次往返 p50 111.239 vs 121.822 ms，服务 `ane_eval_ms` p50 16.773 vs 21.551；超长 80 词 HTTP 400 拒绝后合法请求 200 恢复。请求期间引擎 `peak_rss_mb`（getrusage）w8a16 1285.6 MiB vs fp16 1302.7 MiB。上述为 Apple M5 Pro / macOS 27.2.1 本机同条件描述性测量，不是绝对性能上限。
- **精度与官方参考（外部独立参考，逐项输入/预期/实际）**：`tools/t29b_reference/collect_evidence.py` 驱动真实 `ghost-ane-embed` CLI/HTTP，参考来自 `tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B`（T19 官方 PyTorch 独立采集，不经过引擎）。3 条官方文本 × MRL 5 维共 15 项：w8a16 全部 HTTP 200、有限值、L2 范数误差 ≤0.005，官方余弦最小 **0.999451447**（门限 ≥0.995）；fp16 与 original 同 15 项最小官方余弦 **0.999880200**（门限 ≥0.999）。w8a16 输出对 fp16/original 同条件实测最差余弦 **0.999335185**、对 fp16 最大绝对差 0.007995605（15 项均记录在案，非仅汇总）；w8a16 冷/热向量逐值一致。
- **ANE 实际使用与硬件跟踪**：真实服务启动日志记录 `wemm ANE kernels: device=ane+cpu profile=ane-w8a16+cpu-fp32 trunk_ane=24_layers_all_linear_mlp ... weight_precision=int8-per-output-channel-symmetric activation_precision=fp16`，96/96 个 `wemm kernel …` 记录均带 int8 精度与 blob 字节计账，每次请求日志 `wemm request ok: ane_layers=24 ane_kernels=96 profile=ane-w8a16+cpu-fp32 weight_precision=int8-per-output-channel-symmetric activation_precision=fp16`。外部 IOKit 快照 `ioreg -l -w0 -r -c H1xANELoadBalancer` 中实际引擎 PID 对应 **96 处** `"IOUserClientCreator" = "pid 9294, ghost-ane-embed"`（H1xANELoadBalancerDirectPathClient）；`H11ANEIn` 显示 16 ANE cores / h17 / FirmwareLoaded=Yes。独立进程外 `ane_trace`（IOReport，50 ms 采样，真实 W8A16 服务 workload，child_exit_code=0）：workload_window 7.99981 s / 80 samples，`PMP0/AF BW/ANE L0 RD` delta 33,493、`ANE L0 WR` 33,493、`ANE L1 RD` 33,493、`ANE L1 RD+WR` 33,495、`ANE L1 WR` 33,495、`SOC-NI8 ANE UP` 3,143、`SOC-NI9 ANEXL U` 3,069；idle 基线仅 ANE-DCS-BW F1 等低位计数、无 ANE L0/L1 活动通道，workload 的 `ANE-DCS-BW` 出现 F2=13,007,500 / F3=30,758,223 / F5=1,064,965，`ANE-LNK0/1-AF-BW` 出现 VMAX/VOVD 高电压驻留。原始追踪与 IOKit 快照见证据文件。
- **缓存误标恢复、暖 pack-only 与只读源**：把 w8a16 manifest 的 `requested_quant` 篡改为 `fp16` 后以 `--ane-quant w8a16` 重启：缓存被判无效（`cache_hit=false`）并重建，缓存键仍为 w8a16 key，manifest 恢复 `requested_quant=w8a16`，恢复后向量与冷启动逐值一致（max_abs_diff≤1e-6），绝不串用 fp16/original 条目；`--pack-only -m <WeMM> --ane-quant w8a16 --cache-dir <同缓存根>` 暖复用退出 0，报告 `requested_quant=w8a16`、`effective_profile=ane-w8a16+cpu-fp32`、`weight_precision=int8-per-output-channel-symmetric`、`cache_hit=true`、同 w8a16 key。只读 WeMM 源目录前后 27 个文件清单/大小/mtime/小文件 SHA-256 完全一致；所有真实服务进程由精确 PID SIGTERM 停止并回收（退出码 0）。
- **证据与复现**：逐项输入/预期/实际、原始日志、响应、ioreg 与 ane_trace 摘要见 [docs/evidence/t29b-wemm-w8a16.md](docs/evidence/t29b-wemm-w8a16.md)（机器可读 [t29b-wemm-w8a16.json](docs/evidence/t29b-wemm-w8a16.json)；原始响应 [responses.json](docs/evidence/t29b-wemm-w8a16.responses.json)）；采集/重放命令见 [tools/t29b_reference/README.md](tools/t29b_reference/README.md)。纯单测 `ane_w8a16_tests` 76 checks / 0 failures（量化/反量化、ANE blob 头与 MIL 文本、缓存 blob、压缩统计、缓存根/键/index/格式隔离）；`ane_quant_tests` 107/0、`pack_only_tests` 31/0；真实服务黑盒 `ane_quant_blackbox` 全量回归见 [docs/evidence/t29b-wemm-w8a16.blackbox-tests.txt](docs/evidence/t29b-wemm-w8a16.blackbox-tests.txt)。

## T05b 原生池化约束（`--pooling` 与原生池化元数据）

启动时校验 pooling 并保持每条输入恰一个向量。模型池化语义固定为模型自身原生策略，省略与匹配值等价，任何会改变语义的覆盖或配置均在加载/准备/监听前或调用后端前明确拒绝。

- **原生策略**：
  - **EmbeddingGemma 2（Core ML）**：`mean`。对全部真实序列 token（`[<bos>] + raw tokens + [<eos>]`）做均值池化：`pool` 输入 slot 0 按 `1/n` 赋权、其余 slot 为 0，随后图内投影 + L2 归一化；没有专用末尾标记。官方 `1_Pooling/config.json` 声明 `pooling_mode=mean`，兼容包 `manifest.json` 的 `bucket_contract.pool` 亦规定每序列 `1/n_k`。
  - **WeMM-Embedding-Omni-0.9B（私有 ANE）**：`last`。仅取最后有效 token（必须为末尾 `<embedding>` 标记，id `248077`）的最终归一化隐藏状态，再按 `embedding_inference.pooling_normalization=bf16_prefix` 做 bf16 精度 L2 归一化；`config.json` 的 `pooling_type` 必须为 `LAST`。
- **CLI `--pooling <mode>` / `--pooling=<mode>`**：接受 llama-server 兼容词表 `none, mean, cls, last, rank`（大小写敏感）。省略等价于原生策略；显式值等于模型原生策略时结果与省略完全一致（启动日志 `requested=<mode> action=accepted-explicit-native`）。已知但非原生策略（另一家族策略、`none`/`cls`/`rank` 等）会改变池化语义，在模型准备、缓存写入与端口绑定前以**退出码 1** 拒绝，诊断点名请求值、模型、真实原生策略、语义变化；WeMM 另点名末尾 `<embedding>` token 与 248077。未知值、大小写不符、空值、缺值、重复、与 `--self-check`/`--chunk-state-check` 组合均以**退出码 2** 报错；显式 `--pooling` 未配嵌入模型目录（无 `-m` 或仅 GGUF tokenizer）以退出码 1 报错。`--help` 同步列明词表、各模型原生约束、标记与退出码。
- **启动配置校验**：WeMM `config.json` 必须声明 `pooling_type == "LAST"` 且 `embedding_inference.pooling_normalization == "bf16_prefix"`；缺失/其它类型（如 `MEAN`、小写 `last`）或其它 normalization 在监听前以退出码 1 报 `invalid WeMM model configuration: ...`。tokenizer 的 `<embedding>` id 必须与 config `embedding_token_id` 一致；每个成功 WeMM 请求在 last-token 池化前校验 tokenized ids 末尾等于该 id，并在日志记录 `wemm native pooling: strategy=last marker=<embedding> marker_token_id=248077 final_token_id=248077 final_token_matches=true normalization=bf16_prefix`。
- **`/props` 与 `/v1/models` 真实池化信息**：能力文档新增 `pooling` 与 `pooling_normalization`：Gemma 为 `mean` / `l2`（无 marker 字段）；WeMM 为 `last` / `bf16_prefix`，并含 `pooling_marker="<embedding>"` 与整数 `pooling_marker_token_id=248077`。原有 `normalization` 字段与 IndexSignature 原文/口径保持不变（原生池化由模型身份固定，不因显式 restate 改变签名）。
- **HTTP 请求级 `pooling`**：`POST /v1/embeddings` 可省略或传与后端原生策略相同的 `pooling` 字符串；两条路径行为与 HTTP 200 响应体逐字节一致，每条输入仍恰返回一个向量（`data` 长度 1、`data[0].index=0`）。其它字符串（含 `none`/`cls`/`rank`、另一家族策略、bogus、空串、大小写不符）返回 HTTP 400 明确 `{"error":...}` 错误，点名 `pooling`、拒绝值、模型、native 策略与语义变化（WeMM 另含 `<embedding>`/248077）；非字符串返回 400 `'pooling' must be a string when present`。全部拒绝发生在调用后端前，随后合法请求恢复为与基线逐字节一致的 200。
- **证据（真实进程 CLI/HTTP）**：逐项输入/预期/实际结果见 [docs/evidence/t05b-pooling-constraints.md](docs/evidence/t05b-pooling-constraints.md) 与 [t05b-pooling-constraints.json](docs/evidence/t05b-pooling-constraints.json)。`pooling_blackbox` 112 checks / 0 failures：真实 Gemma 与 WeMM 服务省略 vs `--pooling` 原生值及 HTTP 匹配值全部响应体逐字节一致；Gemma 9 官方用例最差余弦 0.999984094（≥0.999）、WeMM 3 官方用例最差余弦 0.999880200（≥0.999）；WeMM 末尾标记日志 7/7 与 3/3 对应成功请求；CLI 拒绝（Gemma 4 类、WeMM 4 类）与 WeMM config 4 类变异均退出码 1 且不监听；未知/缺值/重复/非服务模式退出码 2；只读源前后清单/大小/mtime 不变。定向 CTest 10/10 通过（`pooling`、`pooling_blackbox`、`embedding_http`、`model_metadata`、`http_auth`、`ane_quant`、`blackbox`、`gemma_cache`、`wemm_unit`、`wemm_tokenizer`）。
- **复现**：`GHOSTANE_TEST_CACHE_DIR=<isolated-warm-cache> GHOSTANE_TEST_HOME=<writable-home> GHOSTANE_T05B_EVIDENCE_DIR="$PWD/docs/evidence" ./build/pooling_blackbox_tests ./build/ghost-ane-embed <gemma-dir> <wemm-dir> tools/gemma_embedding_reference/references/google-embeddinggemma-2 tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B`；完整命令、环境变量、输入指纹与设备档位见证据文档。

## T12 离线自检（Gemma Core ML 与 WeMM）

- **统一入口**：`ghost-ane-embed -m <model-dir> --self-check [--reference-dir <golden-dir>] [--self-check-output <report.json>] [--cache-dir <dir>]` 不监听端口、不启动 HTTP 服务，按只读模型目录自动分流：含 `EmbeddingGemma2Text.mlpackage`（或 EmbeddingGemma 2 safetensors 源）走 EmbeddingGemma 2 Core ML 路径；WeMM `config.json` + `model.safetensors` 目录继续走 WeMM-Embedding-Omni-0.9B CPU FP32 参考路径。`--ane-segment` / `--chunk-size` 仅属于 WeMM，对 Gemma 目录以退出码 2 明确拒绝。命令与报告字段完整语义见 [docs/self-check.md](docs/self-check.md)。
- **Gemma Core ML 路径**：通过正式服务同一个 `GemmaEmbeddingEngine::load` 加载只读 fp16 ML Program，以 `MLComputeUnitsCPUAndNeuralEngine` 执行 `embed_64`（64-token 桶）和原生 Gemma 分词、外部 BF16 嵌入表查表及官方 MRL 归一化；默认 `requested_quant=original`、实际 `profile=fp16`。报告 `device=coreml-cpuAndNeuralEngine`、`profile=fp16`、`ane_used=true`（计算单元含 NeuralEngine 且 compute plan 的 `neural_engine ops=4321 weight=1.0` > 0）、`formal_ane_success=false`、`reference_only=false`、`offline_self_check=true`、`execution.runtime_ane_trace_collected=false`，并记录模型 id/revision、只读源目录与 5 个源文件 SHA-256、golden 四文件 SHA-256、compute plan、cache key/决策/耗时、逐项 checks/failures 与 `results:[{case,dimension,embedding}]`。离线自检不采集外部硬件跟踪，不宣称正式服务或运行期 ANE 占用；WeMM CPU 参考路径保持 `device=cpu`、`profile=cpu-fp32-reference`、`ane_used=false`、`reference_only=true`，不冒充 ANE 成功。`--cache-dir` 在 Gemma Core ML 自检中可选，优先级与服务一致（`--cache-dir` > `GHOST_ANE_EMBED_CACHE_DIR` > 默认用户缓存）。
- **门限与实测**：Gemma 为高精度源 FP16，对官方 PyTorch BF16/FP32 参考余弦门限 `0.999`（`thresholds.cosine_min`）；逐桶检查原生 768 与 MRL 128/256/512/768，归一化输出 `|L2-1| ≤ 1e-5`，`embed_64` 原始输出 `|L2-1| ≤ 0.005`，分词 token ids 精确一致。真实模型 + 官方 9 样例实测 99/99 checks 通过（9/9 cases，36 条向量输出）：最小余弦 `0.999984094`（门限 0.999），归一化后最大 L2 范数误差 `2.02e-8`，原始输出最大 L2 范数误差 `3.83e-4`；克隆预热缓存命中 `decision=hit action=load compile_calls=0`，模型源与 golden 参考目录前后只读快照不变。
- **拒绝与恢复行为**：故意偏移原生 768 或 MRL 512 黄金向量 → 退出码 1，报告 `status=failed`、8/9 cases 通过、恰 1 项失败，失败项与摘要行均给出 `model/case/bucket/profile` 及 `cosine_gap`/`max_abs_diff`；黄金值为非有限数（JSON `1e999` → `+inf`）→ 退出码 1，`actual=null`、`reference_finite=false`、`deviation.reason` 指出非有限值。缺失 `-m`、模型/参考目录、参考模型不匹配、缺 `mrl_manifest.json`、Gemma 上使用 `--ane-segment`/`--chunk-size` 均为退出码 2 并给出明确诊断。
- **复现与证据**：`selfcheck_cli_tests`（28 项快测）与 `offline_selfcheck_tests`（733 项真实进程黑盒，含正例、stdout/自动发现/不监听、三类篡改负例与只读快照）全部通过；逐项输入/预期/实际、机器可读正负报告与原始日志见 [docs/evidence/t12-offline-self-check.md](docs/evidence/t12-offline-self-check.md)。现有 WeMM `wemm_selfcheck_tests` 304 checks 与 `wemm_ane_segment_tests` 回归见同页。
## T09b 读写超时与恢复证据

- 原生实现：`src/http_server.{h,cpp}` 以非阻塞 socket + `poll()` 绝对截止时间约束已接受连接的请求读取（头/体共享 accept 起算截止时间）与响应写出（响应开始起写算截止时间）；超时直接关闭并记录 `http_server: connection timeout phase=...`，下一条请求恢复。T09a 引入 I/O 连接线程与 `-np` 分发工作线程后，默认 `-np 1` 与 `-to` 语义保持兼容，既有 T09b 单测与真实服务黑盒在 T09a 候选上复跑通过。`src/cli.{h,cpp}` / `src/main.cpp` 接入 `-to/--timeout <seconds>`（默认 600，正整数 1–86400，非法/缺值/重复退出码 2）。
- 独立单元测试 `http_timeout_tests`（48 checks）覆盖 CLI 契约、进程内真实 loopback `HttpServer` 的半截头/半截 body/滴流慢读与 4 MiB 响应慢写截断恢复、以及挂有慢客户端时停止响应性（约 97 ms，不等待 60 s 超时）。
- 真实进程黑盒 `http_timeout_blackbox_tests`（25 checks，`-to 1`，只读模型源 + 预热缓存 `coreml cache decision=hit action=load compile_calls=0`）逐项记录基线编码、半截头/半截 body/滴流慢读、`/tokenize` 800 KB 大响应慢写与每次超时后紧接 `/v1/embeddings` 的恢复；实测各超时 `elapsed_ms=1000`，慢写 `bytes_sent=678428 < bytes_total=800120`，4 次恢复请求均 200、768 维有限、L2≈1、与基线余弦 1.0，耗时 4 ms。
- 逐项输入/预期/实际与复现命令见 [docs/evidence/t09b-rw-timeout.md](docs/evidence/t09b-rw-timeout.md)，机器可读记录 [t09b-rw-timeout.json](docs/evidence/t09b-rw-timeout.json)，原始输出见 [unit-tests](docs/evidence/t09b-rw-timeout.unit-tests.txt)、[blackbox](docs/evidence/t09b-rw-timeout.blackbox-tests.txt)、[ctest](docs/evidence/t09b-rw-timeout.ctest.txt)、[help](docs/evidence/t09b-rw-timeout.help.txt)、[env](docs/evidence/t09b-rw-timeout.env.txt)。

## T09a 并发隔离与 `-np/--parallel` 证据

- **原生实现**：`src/cli.{h,cpp}` / `src/main.cpp` 接入 `-np/--parallel <n>`（默认 1，整数 1–64，仅服务模式；非法/缺值/重复/非服务模式退出码 2）。`src/http_server.{h,cpp}` 让每个已接受连接由有界 I/O 连接线程（内部上限 256）独立读取/解析并写响应；完整解析的 `POST /v1/embeddings` 进入进程内队列，由 `-np` 个分发工作线程执行处理器并写出响应；`HttpServerHooks::request_enqueued/request_dequeued` 在真实 push/pop 处接入 T11 队列/在途指标。`/health`、`/props`、`/v1/models`、`/tokenize`、`/detokenize`、`/metrics` 与未知路由在连接线程直通执行，不占推理 lane、不虚增 `queue_depth`；慢读连接仍在 `-to` 绝对截止时间关闭，慢写仍受写截止时间约束。`src/gemma_embedding.mm` 以 `embed512_mutex` 保护并发首个图片请求的 `embed_512` 懒加载（视觉塔沿用既有互斥），`src/wemm_embedding.cpp` 以 `inference_mutex` 串行保护共享状态 ANE kernels。
- **实测结果**：真实 `ghost-ane-embed` 进程并发黑盒 **76 checks / 0 failures**（串行基线 `-np 1` vs 并行 `-np 2 --metrics -to 1`）：8 个串行基线（文本、Unicode、MRL 128/256/512/768、两张本地图文）与 22 个并发成功响应**响应体逐字节相等、max_abs_diff=0**；10 个并发控制端点（health/props/models/tokenize/detokenize 各 2）与 6 个并发 400 拒绝（未知字段、模型不匹配、远程图片）分别与串行基线逐字节相同且后续恢复成功。混合阶段 34 并发请求（1573 次 `/metrics` 抓取）真实观测 `max_in_flight=2`、`max_queue_depth=20`；峰值阶段 2 个图片嵌入占满 2 lane、1 个文本等待，376 次抓取精确捕获 `in_flight=2`、`queue_depth=1`；2 个慢读连接（半截头/半截 body）约 1s 关闭（`request_headers=1`、`request_body=1`），期间 health/props 即时 200，恢复嵌入与基线一致。最终指标账本精确对账：嵌入 200=22、400=6、histogram count/+Inf=28、prompt/total token=660/660、in_flight=0、queue_depth=0，`/metrics` 抓取不计入请求系列；并发首用视觉塔与 `embed_512` 各只懒加载 1 次。
- **单元与协同回归**：`concurrency_tests` **81 checks / 0 failures**（CLI、真并发 handler 重叠、默认并行度 1 串行、真实队列/在途对账、控制直通、慢读/慢写隔离、24 并发响应不串线、并行关闭）；T09a 相关 CTest 快速集 7/7（8.59 s）；T09b 超时黑盒回归 **24 checks / 0 failures**（单元 48 checks 通过）；T11 指标黑盒回归 **33 checks / 0 failures**（单元 136 checks 通过）。
- **逐项证据与复现**：见 [docs/evidence/t09a-concurrency-isolation.md](docs/evidence/t09a-concurrency-isolation.md)、机器可读 [t09a-concurrency-isolation.json](docs/evidence/t09a-concurrency-isolation.json)、[blackbox stdout](docs/evidence/t09a-concurrency-isolation.blackbox-tests.txt)、[串行服务日志](docs/evidence/t09a-concurrency-isolation.serial-service.log)、[并行服务日志](docs/evidence/t09a-concurrency-isolation.parallel-service.log)、[M0](docs/evidence/t09a-concurrency-isolation.metrics-baseline.prom)/[Mfinal](docs/evidence/t09a-concurrency-isolation.metrics-final.prom) 与 [T09b](docs/evidence/t09a-concurrency-isolation.t09b-regression.txt)/[T11](docs/evidence/t09a-concurrency-isolation.t11-regression.txt) 回归输出。

## T10 服务鉴权证据

- **逐项证据**：真实引擎进程 CLI/HTTP 的 68 项黑盒检查与 182 项纯单元检查全部通过（0 failures）。逐项输入、预期、实际结果、启动拒绝与 401 响应原文、服务日志见 [docs/evidence/t10-service-auth.md](docs/evidence/t10-service-auth.md)，机器可读结果见 [docs/evidence/t10-service-auth.json](docs/evidence/t10-service-auth.json)；原始 stdout 见 [unit-tests](docs/evidence/t10-service-auth.unit-tests.txt)、[blackbox-tests](docs/evidence/t10-service-auth.blackbox-tests.txt)、[ctest](docs/evidence/t10-service-auth.ctest.txt) 与 [help](docs/evidence/t10-service-auth.help.txt)。
- **实测要点**：未启用鉴权时 `/v1/embeddings` 无凭据返回 200，`/props`、`/v1/models`、`/tokenize` 均原样可用；`--api-key` 单 key 与 `--api-key-file`（注释、空行、CRLF、首尾空白、两行 key）启动下，缺失/错误/畸形凭据一律 HTTP 401（`WWW-Authenticate: Bearer` + 固定 JSON 错误体），401 后正确凭据恢复 200 完成编码；两把文件 key 均有效；`GET/HEAD /health` 公开 200。所有正例 768 维有限向量，L2 范数 0.999999995，对官方参考余弦 0.999995605，且启用鉴权后的响应与未启用基线逐字节一致。缺少/0 字节/仅注释/非法行 key 文件以退出码 1 启动失败，非法/缺值/空值 `--api-key` 与未知 `--api-key*` 选项以退出码 2 失败，错误输出与日志均无明文 key。
- **运行档位与缓存**：只读模型 `/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane`，预热缓存克隆到工单隔离目录（`compile_calls=0`、`decision=hit action=load`），实际 `requested_quant=original`、`profile=fp16`、`compute_units=cpuAndNeuralEngine`、`embed_64` 64-token 桶；T10 未改动计算路径或新增硬件档位，沿用既有 T03/T28/T34 ANE 证据。
- **复现**：`cmake -S . -B build -DGHOSTANE_GEMMA_COREML_DIR=<dir> && cmake --build build -j`；`./build/http_auth_tests`；`GHOSTANE_TEST_CACHE_DIR=<isolated-warm-cache> GHOSTANE_TEST_HOME=<writable-home> GHOSTANE_T10_EVIDENCE_DIR=<dir> ./build/http_auth_blackbox_tests ./build/ghost-ane-embed <gemma-dir> tools/gemma_embedding_reference/references/google-embeddinggemma-2`；完整命令、环境变量与退出码见证据文档。

## T11 可选运行指标（`--metrics`）

`--metrics` 是服务模式开关，默认关闭（与省略开关完全一致，推理端点行为不变）；未启用时 `GET /metrics` 返回 HTTP 404 `application/json`，错误信息明确提示 `metrics are disabled; start the service with --metrics to enable GET /metrics`。启用后 `GET /metrics` 返回 HTTP 200、`Content-Type: text/plain; version=0.0.4; charset=utf-8` 的标准 Prometheus 文本格式（HELP/TYPE/样本，末尾换行），`--help` 与本节同步说明。实现完全独立在 `src/metrics.{h,cpp}`（`MetricsRegistry` 互斥保护、`RequestTimer` RAII 归类请求、`handle_metrics_request` 处理开关与格式），`src/cli.{h,cpp}`、`src/main.cpp`、`CMakeLists.txt` 仅接入开关、分发包装、加载完成后的文本塔观测与构建目标；不引入新依赖、运行时零 Python。

```bash
# 关闭：GET /metrics 404（推理仍正常）
./build/ghost-ane-embed -m /path/to/embeddinggemma-2-ane-dir --cache-dir /path/to/cache
# 开启：GET /metrics 返回 Prometheus 文本
./build/ghost-ane-embed -m /path/to/embeddinggemma-2-ane-dir --cache-dir /path/to/cache --metrics
curl -i http://127.0.0.1:8080/metrics
```

指标语义（全部来自真实请求/进程观测，不伪造）：

| 指标 | 类型 | 标签 / 口径 |
| --- | --- | --- |
| `ghostane_http_requests_total` | counter | `endpoint`（`/v1/embeddings`、`/health`、`/props`、`/v1/models`、`/tokenize`、`/detokenize`；其他路径归并为 `other` 以限制基数）、`method`、`status`。统计实际分发到应用处理器的请求；`/metrics` 抓取自身不计入。 |
| `ghostane_http_request_duration_seconds` | histogram | `endpoint`；用单调时钟测量处理器处理耗时，含 `_bucket{le="0.01,0.025,0.05,0.1,0.25,0.5,1,2.5,5,10,30,60,+Inf"}`（累计）、`_sum`、`_count`。负值/非有限值按 0 归零，不会输出 NaN。 |
| `ghostane_embedding_prompt_tokens_total` / `ghostane_embedding_total_tokens_total` | counter | 只对 HTTP 200 的 `POST /v1/embeddings` 响应解析真实 `usage.prompt_tokens` / `usage.total_tokens` 后累加（来自后端实际编码的 token 数，含多模态实际评估行数）；400/405/501/503、缺字段、非整数或负值均不增加。 |
| `ghostane_requests_in_flight` | gauge | 当前正在任一 HTTP 处理器中执行的已分发应用请求数。阻塞的 `POST /v1/embeddings` 在 `-np` 分发工作线程执行，轻量控制端点在连接线程直接执行；`/metrics` 抓取自身不计。T09a 饱和实测见下方章节。 |
| `ghostane_request_queue_depth` | gauge | 已完整解析并进入进程内队列、等待 `-np/--parallel` 个分发工作线程之一的 `POST /v1/embeddings` 请求数，由 `HttpServerHooks` 接到真实的队列 push/pop（不是模拟计数）。连接仍在发送头/体、OS listen backlog 以及直接执行的控制端点不计入。默认 `-np 1` 时仅在单 worker 忙碌且并发 embedding 到达时非零；`-np 2` 饱和时真实观测到 `in_flight=2`、`queue_depth=1`，全部完成后均回到 0。 |
| `ghostane_process_resident_memory_bytes` | gauge | 抓取时通过 `mach_task_basic_info.resident_size` 实时读取的常驻集字节数（与 `ps -o rss=` 的 KiB 同量）；读取失败不输出该样本。 |
| `ghostane_process_physical_footprint_bytes` | gauge | 抓取时通过 `task_vm_info.phys_footprint` 实时读取的物理足迹字节数。 |
| `ghostane_modality_tower_loaded{tower="..."}` | gauge | 该模态塔当前是否已加载（1/0），由塔生命周期负责方报告；未报告的塔名不出现（表示未知，而非 0）。 |
| `ghostane_modality_tower_info{tower,state,available}` | gauge | 恒为 1 的 info 型指标；`state` 取 `unavailable/unloaded/loading/loaded/unloading`，供 T39a 核对加载、T39b 核对释放与恢复。 |
| `ghostane_modality_tower_memory_bytes{tower="..."}` | gauge | 可选的后端/塔级内存统计字段；无实测时不输出样本，绝不伪造 0。 |
| `ghostane_modality_tower_process_rss_bytes{tower="..."}` | gauge | 该塔最近一次状态上报时刻采样的真实进程 RSS（`mach_task_basic_info`）；是整进程粗粒度关联观测，不冒充塔独立内存。 |

- **T39a/T39b 边界**：T11 定义并导出字段与 `MetricsRegistry::set_modality_tower(tower, state, available, optional memory_bytes)` 接入点；T39a 把 EmbeddingGemma 2 的 `text`、`vision`、`audio` 真实加载生命周期接入该接口：启动就绪前上报文本塔 `loaded`，默认媒体塔 `unloaded/available=yes`，缺失塔 `unavailable/available=no`，显式 `--preload-all` 依次上报可用塔 `loading`→`loaded`（失败回到 `unloaded` 并失败启动）；T39b 在显式 `--idle-unload-seconds` 空闲释放时依次上报媒体塔 `unloading`→`unloaded`，按需重载时再次上报 `loading`→`loaded`，文本塔在释放期间保持 `loaded`。WeMM 由现有 T40 引擎加载期准备可用的 `vision` 塔，因此如实上报 `vision loaded` 或 `unavailable`，音频 `unavailable`，不根据请求路径推断塔状态；空闲释放不改变 WeMM 的常驻行为。T11 不反向依赖 T39a/T39b。
- **真实服务证据**：`tests/metrics_blackbox_tests.cpp` 驱动真实 `ghost-ane-embed` 进程：默认关闭时 `/metrics` 404 且推理正常；开启后先抓基线（嵌入计数/直方图/令牌/在飞/队列为 0，文本塔 loaded=1），再发送真实纯文本 `/v1/embeddings`（`hello world` 实际 4 tokens、第二句 12 tokens）、两个 400 拒绝（未知字段、远程图片 URL 拒绝且不下载）与可选的本地 PNG 图文联合请求（264 tokens，含视觉塔懒加载与 `embed_512`），核对计数增量、实际 token 增量、耗时 count/sum/桶、在飞/队列回到 0，并将 RSS/物理足迹与外部 OS 观测对照（沙箱禁止 setuid `/bin/ps` 时自动回退到对子进程 pid 的 `libproc proc_pid_rusage`，仍独立于服务自身读取；允许时直接使用 `ps -o rss=`）。逐项输入/预期/实际见 [docs/evidence/t11-optional-metrics.md](docs/evidence/t11-optional-metrics.md)（机器可读 [t11-optional-metrics.json](docs/evidence/t11-optional-metrics.json)，原始抓取 `*.prom`、服务日志 `*.service-*.log` 与测试输出同目录）。
- **复现**（模型目录与缓存目录均由环境变量/参数注入，CMake 与源码不含本机绝对路径默认值）：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build --target ghost-ane-embed metrics_tests metrics_blackbox_tests -j
./build/metrics_tests
GHOSTANE_TEST_CACHE_DIR=/path/to/warm-cache GHOSTANE_TEST_HOME=/tmp/ghostane-t11-home \
  GHOSTANE_TEST_EVIDENCE_DIR="$PWD/docs/evidence" \
  GHOSTANE_TEST_EVIDENCE_JSON="$PWD/docs/evidence/t11-optional-metrics.json" \
  ./build/metrics_blackbox_tests ./build/ghost-ane-embed /path/to/embeddinggemma-2-ane-dir \
  tools/gemma_vision_reference/images
```

## T39a 模态塔预加载（`--preload-all`）与默认懒加载

- **默认保持懒加载**：未传 `--preload-all` 时启动只加载文本主干（EmbeddingGemma 2 `embed_64`）；视觉 `vision_280`、音频 `audio_512` 与共享多模态文本桶 `embed_512` 保持未加载，首次对应媒体请求才按内容寻址 CoreML 缓存编译/加载。`/props` 与 `/v1/models` 在就绪基线报告 `modality_towers.vision/audio={available:true,loaded:false,state:"unloaded"}`；`/metrics` 对应 `ghostane_modality_tower_loaded{tower="vision"}=0`、`info{state="unloaded",available="yes"}=1`。首次图片请求后视觉塔（及 `embed_512`）才转为 `loaded`，首次音频请求后音频塔转为 `loaded`。
- **显式 `--preload-all`（仅服务模式）**：启动加载线程在 `/health` 从 `503 loading` 转为 `200 ok` 之前，依次预加载所有**可用**媒体塔（EmbeddingGemma 2 视觉塔→音频塔），并在存在任一可用媒体塔时预加载共享多模态文本桶 `embed_512`；任一可用塔或文本桶准备失败则启动失败（`/health` 不就绪），不会在失败后仍宣告准备完成。预加载期间 `/metrics` 可观测 `loading`→`loaded`；就绪后 `/props`、`/v1/models` 与 `/metrics` 在首次媒体请求之前即报告真实 `loaded` 状态；首个图片/音频请求日志不再出现塔或文本桶的懒加载/冷编译。`--self-check` 与 `--chunk-state-check` 组合时退出码 2 并在 stderr 说明仅服务模式可用；`--help` 同步说明默认懒加载、预加载时机及缺失塔语义。
- **缺失/无媒体塔语义（不虚报）**：纯文本或缺少配套资源的模型目录在 `--preload-all` 下仍可正常就绪；`/props`、`/v1/models` 显式报告 `vision/audio={available:false,loaded:false,state:"unavailable"}`，`/metrics` 报告 `loaded=0`、`info{state="unavailable",available="no"}=1`，日志给出 `preloaded_towers=[]` 与 `unavailable_towers=[vision,audio]`；对应图片/音频请求仍返回明确 HTTP 501，拒绝不会把缺失塔翻成 `loaded`，文本请求继续可用。WeMM 现有 T40 引擎加载期即准备可用视觉塔，`--preload-all` 不改变其行为；其 `/props`/metrics 如实报告 `vision` 已加载或缺失、`audio` 不可用。
- **共享观测字段**：`modality_towers` 与 `ghostane_modality_tower_loaded/info/process_rss_bytes` 均来自塔真实加载路径的状态回调（`MetricsRegistry::set_modality_tower`），样本中的 `process_rss_bytes` 是整进程 RSS 粗粒度观测；当前后端不提供塔独立内存统计，因此不输出 `ghostane_modality_tower_memory_bytes`，不写虚构 0，`/props` 也不含该字段。塔运行态只作观测，不进入 IndexSignature。
- **对照证据与复现**：真实引擎进程黑盒同时覆盖 (1) 热缓存下默认懒加载与 `--preload-all`；(2) 媒体冷缓存（仅文本缓存预热）下 `--preload-all` 将视觉/音频塔与文本桶编译移到启动就绪前、首请求无塔/桶 `compile_calls=1`；(3) 文本-only + `--preload-all` 的不可用语义与 501 恢复；(4) 两模式首请求、内存（独立 `libproc proc_pid_rusage` 对照 `/metrics`）、官方参考向量及跨模式向量等价的逐项输入/预期/实际。详见 [docs/evidence/t39a-preload-modality-towers.md](docs/evidence/t39a-preload-modality-towers.md)（机器可读 [t39a-preload-modality-towers.json](docs/evidence/t39a-preload-modality-towers.json)、原始日志/抓取/结果同目录）：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DGHOSTANE_GEMMA_COREML_DIR=/path/to/embeddinggemma-2-ane-dir \
  -DGHOSTANE_GEMMA_AUDIO_MODEL_DIR=/path/to/audio-package-model-dir
cmake --build build --target ghost-ane-embed modality_preload_tests preload_blackbox_tests -j
./build/modality_preload_tests
GHOSTANE_TEST_CACHE_DIR=/path/to/warm-text-vision-cache \
  GHOSTANE_TEST_AUDIO_CACHE_DIR=/path/to/warm-audio-cache \
  GHOSTANE_TEST_HOME=/tmp/ghostane-t39a-home \
  GHOSTANE_TEST_EVIDENCE_DIR="$PWD/docs/evidence" \
  GHOSTANE_TEST_EVIDENCE_JSON="$PWD/docs/evidence/t39a-preload-modality-towers.json" \
  ./build/preload_blackbox_tests ./build/ghost-ane-embed /path/to/embeddinggemma-2-ane-dir \
    /path/to/audio-package-model-dir \
    tools/gemma_vision_reference/references/google-embeddinggemma-2 \
    tools/gemma_vision_reference/images \
    tools/gemma_audio_reference/references/google-embeddinggemma-2 \
    tools/gemma_audio_reference/audio
```

测试把只读权重/参考目录与提供的预热缓存克隆/硬链接到独立 `$TMPDIR` 工作目录，不写入只读源；模型缓存键覆盖的临时拼合模型目录由测试从预热已编译文本产物播种，仅用于隔离验收（源目录不变）。

## T39b 空闲媒体塔释放与按需重载（`--idle-unload-seconds`）

- **显式开启，默认关闭**：`--idle-unload-seconds <seconds>` 仅服务模式可用（`--self-check`、`--chunk-state-check`、`--pack-only` 均以退出码 2 拒绝并说明 serving mode）；`--modality-idle-timeout` 为兼容别名，两者不可同时/重复传入。正整数秒（1–86400）开启，`0`、`off`、`disabled`、`none` 或省略（默认，值 0）禁用自动释放；负数、小数、非数字、空值、缺失或越界值均退出码 2。开启时服务日志报告 `modality idle unload: timeout_seconds=<n> enabled=yes default=disabled towers=[vision,audio] shared_text_bucket=embed_512 text_trunk=always-online`；WeMM 常驻塔不被释放，日志明确 `applied=no`。
- **空闲计时与取消**：空闲时钟在媒体塔/共享 `embed_512` 成功加载、每次媒体请求开始与完成（媒体操作 lease 获取与释放）时刷新；纯文本请求不重置媒体空闲窗口，因此文本持续可用不阻止媒体塔在完整空闲窗口后释放。视觉与音频按各自空闲窗口到点释放；共享多模态文本桶 `embed_512` 仅在不再有仍加载的媒体塔且自身空闲窗口到达时释放。任一在途媒体请求持有互斥 lease 时释放定时器等待，新请求在释放前到达会刷新计时并取消本次释放；在释放回调执行期间到达的媒体请求等待互斥锁，随后观察到已释放状态并按需重载。
- **释放范围与状态**：到点后在持有媒体互斥锁且无在途媒体请求时，依次将 `vision`（含 `vision_280` 与 `vision_140` Core ML 句柄及位置表）、`audio`（`audio_512` 句柄）、共享 `embed_512` 句柄标记 `unloading`、释放句柄并同步为 `unloaded`；`/props` 与 `/v1/models` 的 `modality_towers` 更新为 `available=true,loaded=false,state="unloaded"`，`/metrics` 更新 `loaded=0` 与 `info{state="unloaded",available="yes"}=1`，仍不虚构塔级 `memory_bytes`。`embed_64` 文本主干与其他已加载文本长度桶不释放，文本塔保持 `loaded=1`，文本请求在释放前、释放进行中与释放后均连续返回 200 且向量一致。
- **按需重载**：释放后的下一次图片/音频/视频请求先获取媒体 lease，再经原懒加载路径从已验证的内容寻址编译缓存加载（日志 `gemma vision/audio tower lazy load requested: state=unloaded -> loading` → `ready: state=lazy-loaded ... cache_decision=hit cache_action=load ... compile_calls=0`，共享桶 `gemma text bucket lazy-loaded ... compile_calls=0`），不重新编译；`/props`/`/metrics` 随真实加载回调恢复 `loaded`。重载后的图片/音频向量与释放前逐值一致（余弦 `1.000000`）。
- **并发互斥与快照**：媒体请求与空闲释放共用 `ModalityIdleController` 的媒体操作锁（`src/modality_idle.{h,cpp}` 纯 C++ 状态机）；桶句柄表增删均受 `bucket_mutex` 保护，`/props`/`/v1/models` 与请求路径通过 `EmbeddingBackend::metadata_copy()` 读取受锁的元数据快照，避免与释放/加载状态更新竞态或悬空引用。
- **证据与复现**：纯单测 `modality_idle_tests` 覆盖 CLI 校验、`/props` 与 `/metrics` 状态切换、空闲计时/取消/重载/共享桶依赖，以及真实线程下的在途请求阻止释放、释放期间新请求等待后重载、无重叠/悬空引用。真实进程黑盒 `idle_unload_blackbox_tests` 使用热缓存克隆与只读模型源，在 `--preload-all --idle-unload-seconds 2 --metrics -np 4` 下观察内存（独立 `libproc proc_pid_rusage` 对照 `/metrics`）与激活状态变化、释放前后图片/音频向量一致、重载 `compile_calls=0`、文本请求在释放窗口内连续可用及并发图片/音频请求与定时器竞态恢复。逐项输入/预期/实际见 [docs/evidence/t39b-idle-unload.md](docs/evidence/t39b-idle-unload.md)（机器可读 [t39b-idle-unload.json](docs/evidence/t39b-idle-unload.json) 与原始日志/抓取/向量同目录）：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DGHOSTANE_GEMMA_COREML_DIR=/path/to/embeddinggemma-2-ane-dir \
  -DGHOSTANE_GEMMA_AUDIO_MODEL_DIR=/path/to/audio-package-model-dir
cmake --build build --target ghost-ane-embed modality_idle_tests idle_unload_blackbox_tests -j
./build/modality_idle_tests
export HOME=/tmp/ghostane-t39b-home CFFIXED_USER_HOME=/tmp/ghostane-t39b-home TMPDIR=/tmp/ghostane-t39b-tmp
export GHOSTANE_TEST_CACHE_DIR=/path/to/warm-text-vision-cache
export GHOSTANE_TEST_AUDIO_CACHE_DIR=/path/to/warm-audio-cache
export GHOSTANE_TEST_HOME=/tmp/ghostane-t39b-home
export GHOSTANE_TEST_EVIDENCE_DIR="$PWD/docs/evidence"
export GHOSTANE_TEST_EVIDENCE_JSON="$PWD/docs/evidence/t39b-idle-unload.json"
./build/idle_unload_blackbox_tests ./build/ghost-ane-embed \
  /path/to/embeddinggemma-2-ane-dir /path/to/audio-package-model-dir \
  tools/gemma_vision_reference/references/google-embeddinggemma-2 \
  tools/gemma_vision_reference/images \
  tools/gemma_audio_reference/references/google-embeddinggemma-2 \
  tools/gemma_audio_reference/audio
```

黑盒测试把只读模型复制/硬链接到隔离临时目录，从只读预热缓存克隆到独立 `$TMPDIR`（不写共享缓存），结束时按精确子 PID `SIGTERM` 回收服务进程并清理临时目录。

## T36 Gemma 首份真实音频塔与编码（EmbeddingGemma2Audio.mlpackage）

- **原生转换**：src/gemma_audio_converter.cpp 复用 mlprogram_writer + SafetensorsFile，从官方只读 BF16 model.safetensors 直接生成真实 Core ML ML Program 音频塔 audio_512（12 层 Gemma4Audio、chunk local attention、LightConv、逐层 relative_k_proj/per_dim_scale、FP16 248 张量/293M 元素、3069 MIL ops、277 weight blobs）。不依赖 Python、coremltools 或外部现成音频塔。输出附带可复现 conversion_report.json（源/模型/权重 SHA-256、权重统计、bucket、目标设备）。
- **原生离线解码/梅尔**：src/audio_decode.mm 使用 AudioToolbox 离线解码本地路径或 data:audio/...;base64,... 到 16 kHz mono float32（WAV/FLAC/M4A 等 AudioToolbox 支持格式，含重采样）；按官方 Gemma4AudioFeatureExtractor 实现 128-bin HTK log-mel（320 periodic Hann、160 hop、512 RFFT、左补 160、右补到 128 样本倍数、无效帧 mask 清零、log floor 1e-3）。远程 http(s)/file URL 及非法媒体明确 HTTP 400，绝不下载网络音频；原生 mel 对官方参考 max_abs ≤ 5.64e-4、cosine > 0.9999999。
- **服务接入**：POST /v1/embeddings 支持 {"input":{"audio":...}} 与扁平音+文（含显式 <|audio|> 或自动追加）。音频塔支持 -m 目录内自动发现 EmbeddingGemma2Audio.mlpackage、显式 -mm/--mmproj 音频包目录，以及 raw 官方 safetensors 目录首次请求时原生转换+缓存；启动仅加载文本塔，音频塔懒编译/加载并缓存（<cache-dir>/coreml_audio/...）。缺塔时 /props 与 /v1/models 仅声明 ["text"]（或既有 image），音频请求返回明确 **HTTP 501**，不虚报模态；拒绝后其他请求恢复可用。raw 模式额外参数化 T14 文本转换器，在首个 multimodal 请求原生生成/编译 512-token 文本桶（embed_512，16 slots），不假定外部预构建包。
- **数值与证据**：官方 PyTorch FP32 CPU 参考 6 条（纯音 0.8s/0.5s chirp/1kHz+文/真实语音 2.67s 纯音/音+文/显式占位符）真实 HTTP 输出全部有限、768d、L2 范数误差 <1e-8；最小余弦 **0.999905487**（门限 0.999）。同音频本地路径与 data URI 响应逐字节一致；远程/缺失/损坏媒体/音频+图像/多音频 400 后恢复字节一致。raw 模式响应对官方余弦 0.999980210。运行期 compute plan：audio_512 3069 ops，ANE 2414 ops 权重 0.972448，CPU 26 ops 权重 0.027487；真实请求期间 ioreg H1xANELoadBalancer 命中服务 PID，H11ANEIn 16 核 h17 FirmwareLoaded=Yes。
- **证据与限制**：逐项输入/预期/实际、源版本/SHA-256/转换条件/预处理、冷热缓存与 raw/-mm/缺塔证据见 [docs/evidence/t36-gemma-audio-tower.md](docs/evidence/t36-gemma-audio-tower.md)（机器可读 [t36-gemma-audio-tower.json](docs/evidence/t36-gemma-audio-tower.json)）。首份音频塔为静态 **audio_512** 桶（≤512 soft tokens ≈20.48 s，含文本总行数 ≤512），因此 8192 共享上下文边界/更长音频与性能分位优化不在本单完成证据内，留待长上下文工单；本单不提前实现视频 T37、音图混合 T38 或 T45b 统一自动转换。

## T45a Gemma 视觉包自动转换（官方 safetensors 零 Python）

- **原生检测与转换**：当 -m 直接指向官方只读 EmbeddingGemma 2 safetensors 目录（config.json 含官方 vision_config、model.safetensors 含完整 vision_tower/embed_vision 张量）且目录内没有预置 EmbeddingGemma2Vision.mlpackage + position_embeddings.f16 时，src/gemma_vision_converter.{h,cpp} 在首个图片或视频请求触发一次原生转换（不调用 Python/coremltools/子进程，不改写只读源）：校验并读取 210 个视觉/投影权重张量（BF16/F32→FP16 IEEE RNE，溢出/非有限值拒绝），生成单个多函数 FP16 ML Program EmbeddingGemma2Vision.mlpackage（vision_280 图片 2520 patches / vision_140 视频帧 1260 patches；16 层 Gemma4 视觉编码器、768 hidden、12×64 heads、axial 2-D RoPE theta=100、q/k/v RMSNorm、GeGLU MLP、3×3 池化 + RMSNorm + 512 维文本投影）、position_embeddings.f16（官方位置表每轴前 1024 行，3,145,728 bytes）与 conversion_report.json（源/模型/权重/位置表 SHA-256、权重统计、函数与操作/weight blob 计数、目标档位）。mlprogram_writer 扩展多函数序列化：两函数共享 weight.bin 中同一 weight blob offset，并在各自函数体发射自己的 const 操作。
- **内容寻址缓存与失效**：生成包写入 <cache-dir>/vision_generated/<raw-source-fingerprint>/（所有常规源文件 SHA-256 聚合指纹；先在 .staging-<fp>-<pid> 完整转换并校验报告绑定字节/SHA-256，再原子替换发布）；编译产物沿用 coreml/<cache-key>/ 内容寻址缓存（键覆盖生成包+位置表源指纹、model_name=embeddinggemma-2-vision、function_name=vision_280|vision_140、bucket 280|140、fp16、requested_quant 与 OS）。冷启动首次媒体请求转换一次（conversion_decision=generated conversion_calls=1），图片 vision_280 与视频帧 vision_140 各编译一次（cache_decision=miss action=compile compile_calls=1）；重复启动命中生成包与编译缓存（conversion_decision=cache-hit conversion_calls=0；cache_decision=hit action=load compile_calls=0）；视觉源变更后 raw 指纹变化，新条目重新转换/编译且旧条目保持不变。缺视觉权重的纯文本目录（无 vision_config/视觉张量，或兼容纯文本包）保持 modalities=["text"]、vision state=unavailable，图片/视频返回明确 HTTP 501 不崩溃，文本继续正常 200。
- **实测与证据**：真实进程黑盒（官方只读源直接 `-m`，隔离 HOME=`/tmp/ghostane-t45a-home`，独立外部缓存 `/Volumes/外挂/cache/t45a-evidence-work/cache-t45a-20261219T003816Z`，只读源前后 9 个常规文件大小/mtime/SHA-256 完全一致）：官方 `model.safetensors` 1,488,915,288 bytes SHA-256 `197a3296…3d79`、`config.json` 4,455 bytes SHA-256 `b8f1e993…5bb3`、`tokenizer.json` 32,170,510 bytes SHA-256 `4d777ef5…8be4`；转换 210 张量/152,029,184 元素（overflow=0、nonfinite=0、max_abs=85.5）输出 `model.mlmodel` 629,135 bytes SHA-256 `6481b8ca…cff8`、`weight.bin` 304,078,272 bytes SHA-256 `cd41dd7b…ef3e`、`position_embeddings.f16` 3,145,728 bytes SHA-256 `17de9480…9124`（与社区包位置表逐字节一致），`vision_140`+`vision_280` 各 2514 MIL ops 共 5028 ops、200 个 weight blobs。冷启动就绪 28.1 s，首次图片请求原生转换一次（`conversion_decision=generated conversion_calls=1 conversion_ms=1800.826`）并为 `vision_280` 编译一次（`cache_decision=miss cache_action=compile compile_calls=1 compile_ms≈515`，首次图片端到端 63.6 s），首次视频请求为 `vision_140` 编译一次（`cache_decision=miss compile_calls=1 compile_ms≈465`，端到端 29.6 s）；两者 compute plan 均 ops=2514、neural_engine ops=2283 weight=1.000000、unassigned ops=231 weight=0.000000。同缓存重启就绪 24.9 s，首次图片/视频均 `conversion_decision=cache-hit conversion_calls=0` 与 `cache_decision=hit cache_action=load compile_calls=0`，无 conversion requested 日志，响应余弦与冷启动一致。官方 PyTorch FP32 参考逐项通过：图片 7 用例×768d + 首用例 MRL 128/256/512 余弦 `0.999860–0.999994`，视频 2 个 token_count≤512 用例×768d + 首用例 MRL 128/256/512 余弦 `0.999247–0.999562`，总最小 **0.999246566**（门限 0.999）；全部有限、L2 范数误差 ≤7.3e-9、prompt_tokens 与参考逐项相等。源变更（CoW 克隆翻转 `vision_tower.patch_embedder.input_proj.weight` 首个 BF16 低位）后新 raw 指纹 `139e0094…b015`，同缓存再次 `generated/miss/compile_calls=1`（转换 1.75 s、编译 0.53 s、端到端 40.8 s），新 `weight.bin` SHA-256 `0c151c7b…dc1a` 改变而旧生成包/报告保持不变。纯文本 CoW 克隆（移除 `vision_config`/`audio_config`）启动只声明 `modalities=["text"]`、vision `available=false state=unavailable`（日志说明无可转换视觉权重），图片/视频请求均 HTTP 501 明确诊断，文本请求继续 200，拒绝后图片仍 501。raw 官方源沿用既有 T14/T36 共享 `embed_512` 多模态文本桶，token_count>512 的官方视频用例属于更长 raw 文本桶范围，不在本单 vision_140 证据内。逐项输入、预期、实际结果、原始服务日志、转换报告、官方参考余弦、L2、prompt_tokens、缓存键与只读源快照见 [docs/evidence/t45a-gemma-vision-auto-convert.md](docs/evidence/t45a-gemma-vision-auto-convert.md)（机器可读 [t45a-gemma-vision-auto-convert.json](docs/evidence/t45a-gemma-vision-auto-convert.json)；转换报告 [cold](docs/evidence/t45a-gemma-vision-auto-convert.conversion-report.6a18f9073dc9.json)、[mutated](docs/evidence/t45a-gemma-vision-auto-convert.conversion-report.mutated.json)；单元测试 [unit](docs/evidence/t45a-gemma-vision-auto-convert.unit-tests.txt)/[ctest](docs/evidence/t45a-gemma-vision-auto-convert.ctest.txt)）。外部采集器与重放命令见 [tools/gemma_vision_reference/README.md](tools/gemma_vision_reference/README.md)。原生纯单元测试 `gemma_vision_converter_tests`（30 checks, 0 failures）覆盖源检测/拒绝、合成张量源 MIL 构建、逐函数 const 发射、确定性 digest 与缓存键/源指纹隔离；定向 CTest `gemma_vision`、`gemma_video`、`gemma_converter`、`gemma_cache`、`gemma_vision_converter` 5/5 通过（2.88 s）。
- **范围边界**：本单只覆盖 EmbeddingGemma 2 视觉塔 raw safetensors 自动转换（vision_280 / vision_140）；音频塔自动转换（T45b）、交错多图（T35）、聊天 messages 媒体段及宿主集成不在本单证据范围。运行时零 Python；外部采集脚本仅标准库驱动真实 CLI/HTTP，不参与引擎进程。

## T45b Gemma 音频包自动转换与双层内容寻址缓存

- **自动转换（无需 `-mm` / Python）**：真实引擎以官方只读 safetensors 目录 `-m <raw-dir>` 启动时，在首个音频请求懒触发原生转换并编译 `EmbeddingGemma2Audio.mlpackage`（`audio_512`，FP16 ML Program，`cpuAndNeuralEngine`，512 soft tokens/2048 frames），不要求用户准备外部音频包。`src/gemma_audio_converter.{h,cpp}` 新增只读权重清单校验 `inspect_gemma_audio_safetensors_weights`（config `audio_config` + 752 个规范张量/形状/dtype，不读取 payload）与可注入权重 provider 的 MIL 构图接口；真实转换输出与原 T36 报告逐字节一致（`model.mlmodel` `a9474fc0…f0c393`、`weight.bin` `ca72661f…aea2e`、248 张量/293,026,592 元素/3069 ops/277 blobs/overflow=0/nonfinite=0）。
- **双层内容寻址缓存与失效恢复**：`src/gemma_audio_cache.{h,cpp}` 为生成包层 `audio_generated/<generation_key>`（manifest 绑定 raw 源全文件指纹 + config/函数/桶/档位/converter_version）与编译层 `coreml_audio/<compile_key>`（绑定生成包 3 文件 + 原始源清单 + OS/运行配置）提供纯 C++ 缓存键、manifest、暂存/原子发布与失效辅助；`src/gemma_audio.mm` 命中时重算校验 manifest 与所有包/产物大小/SHA-256，损坏或半成品 invalid 后重建，manifest 最后原子写出。冷转换+编译一次；热重启生成层 `decision=cache-hit`、编译层 `cache_decision=hit cache_action=load compile_calls=0`；config.json 或 model.safetensors 任一变化选择全新两层键（即使重建包字节相同也不复用旧编译产物）；只读官方源目录 inode/mtime/size/SHA-256 全程不变。`src/coreml_cache.{h,cpp}` 增加可选 `converter_version`/自定义 artifact 目录名，缺省保持既有文本缓存键与行为。
- **缺音频权重诚实降级**：纯文本 raw safetensors 目录（config 仍声明 `audio_config` 但零 `audio_tower.*`/`embed_audio.*` 张量）或包模式纯文本目录，`resolve_gemma_audio_resources` 返回 `available=false source=unavailable`，`/props` 与 `/v1/models` 仅声明 `text`，音频请求返回明确 **HTTP 501**，文本请求保持 200 并在拒绝后恢复；部分缺失/错 dtype/错形状/损坏文件不谎报可用。
- **数值与硬件实证**：真实引擎进程（CLI + HTTP，无 `-mm`）对官方 6 例 FP32 CPU 参考全部 PASS：输出有限、768d、L2 范数误差 ≤ 1.1e-8、prompt_tokens 逐项一致，最小余弦 **0.999916949**（门限 0.999）；冷/热缓存命中向量最大绝对差 **0.000000**。实际 compute plan `audio_512 ops=3069; neural_engine ops=2414 weight=0.972448; cpu ops=26 weight=0.027487; unassigned ops=629 weight=0.000000`；运行期请求期间 68/68 次 `ioreg H1xANELoadBalancer` 采样命中目标 `ghost-ane-embed` PID，H11ANEIn h17 16 核 FirmwareLoaded=Yes。热缓存已加载音频塔重复请求 20 次延迟 min 89.247 / p50 90.402 / p95 92.679 ms（仅实测记录，不宣称优化或批量吞吐）。
- **验证与证据**：纯单测 `gemma_audio`（63 checks，含 T45b 权重校验/MIL 构建/缓存键隔离/降级）、`gemma_converter`（41）、`gemma_audio_blackbox`（6）、`gemma_cache`（85）全部 0 failures；真实服务黑盒 `gemma_audio_auto_blackbox` **60 checks, 0 failures**（冷/热/配置与源失效/纯文本 501/只读源不变）。逐项输入、预期、实际、日志、manifest、转换报告与硬件跟踪见 [docs/evidence/t45b-gemma-audio-auto-convert.md](docs/evidence/t45b-gemma-audio-auto-convert.md) 与机器可读 [t45b-gemma-audio-auto-convert.json](docs/evidence/t45b-gemma-audio-auto-convert.json)。
- **限制与范围**：仍为静态 `audio_512` 桶（≤512 soft tokens ≈20.48 s）；8192 共享上下文、视觉 T45a、音图/视频混合不在本单范围；首次转换仍在首个音频请求懒触发（保持 T36 既有启动/懒塔契约）；配置/权重变体使用官方只读源的外部克隆夹具（不改官方目录），缓存与夹具位于仓库外 `/Volumes/外挂/cache/t45b-*`。

## T41 WeMM-Embedding-Omni-0.9B 音频与音文联合服务

- **接入范围**：WeMM-Embedding-Omni-0.9B 的 Whisper 音频编码器（12 层、80-bin log-mel、30 s 输入/1500 帧）→ 2 层 Q-Former（每个 10 帧窗口 1 个 query）→ `audio_proj 768→1024`，再以 `<|audio_pad|>` 掩码散射进入既有 24 层私有 ANE 有状态 64-token 分块文本主干。文本主干仍为 `ane-fp16+cpu-fp32`（96 个常驻私有 ANE kernel）；音频塔/特征如实记录为 **CPU FP32**（Accelerate `cblas_sgemm` + 标量 FP32），不虚报 ANE/GPU。只读源 BF16 权重在进程内无损升位 FP32，不写源目录、不链接私有框架、运行时零 Python。
- **请求格式**：`POST /v1/embeddings` 的扁平 `input` 支持 `{"audio": <source>}`、`{"audio": <source>, "text": "..."}` 或有序扁平对象数组（例如 `[{"audio": ...},{"text": "..."}]`）。`<source>` 只接受本地音频文件路径或 `data:audio/...;base64,...` URI，由 `src/audio_decode.mm` 经 AudioToolbox 离线解码并转为 16 kHz mono FP32；`http://`/`https://` 远程 URL 在 HTTP 层 400 拒绝且绝不下载，`file://`/其他 scheme、缺失/损坏文件、多音频、音频+图像混合、视频字段及超过官方 `max_audio_seconds=360` 的输入均显式拒绝并可恢复。文本含 `<|audio|>` 时保持其位置，否则单个音频占位符按扁平对象顺序追加在文本之后（仅音频时为 `<|audio|>`）。
- **原生音频特征**：`src/wemm_audio.cpp` 复现官方 `WhisperFeatureExtractor` Torch 路径：16 kHz mono、30 s（480000 样本）零填充分块、`n_fft=400`、`hop=160`、periodic Hann、`center=True` 反射填充、`80` 个 Slaney mel 滤波器、`log10(max(mel,1e-10))` 后 `max-8` 下限与 `(x+4)/4`，输出 `[chunks,80,3000]`。短于 1 s 的音频先补到 16000 样本再分块；30 s 以上按 30 s 块分批，每块产生 150 个音频 soft token。
- **独立音频分组与模板**：standalone 音频按官方 `second_per_window=0.2`、`sample_fps=0.2` 分组：每组 25 个 `<|audio_pad|>`（5 s），在组边界插入 `<0.0 seconds>`/`<5.0 seconds>`/… 时间戳 token，填充 token 计入最后一组；例如 0.8 s 与精确 5.0 s 为单组 `[150]`（时间戳 0.0），5.2 s 为 `[25,125]`（0.0/5.0），10.2 s 为 `[25,25,100]`（0.0/5.0/10.0），30.2 s 为 2 块共 300 pads、分组 `[25,25,25,25,25,25,150]`（0.0…30.0）。原生模板 `\n<|im_start|>user\n` + 左侧 strip 文本 + `<|audio_start|>` + 各组时间戳/pads + `<|audio_end|>` + 右侧 strip 文本 + `<|im_end|>\n`，末尾 `<embedding>`(248077)；音频位置与官方 `get_rope_index_qwen3_5` 一致为三轴顺序 `0..L-1`。
- **模态与数值**：`config.json`/只读 safetensors 含 `model.audio.*` 时加载音频塔，`/props` 与 `/v1/models` 声明 `modalities=["text","image","audio"]`；缺少音频权重时不虚报 audio 并对音频请求返回明确 501。CPU FP32 音频塔对官方 PyTorch FP32 参考逐窗余弦 ≥ 0.99999（实测 1.000000，`audio_embeds` max_abs ≤ 4.8e-5）；真实服务最终嵌入经 ANE FP16 文本主干后仍须 ≥ 0.999。
- **证据与重放**：9 个确定性夹具用例（短音、真实语音、音+文追加/数组前置/显式中间占位符、5.0/5.2/10.2 s 分组边界、30.2 s 两块 300 tokens）的外部官方参考与逐项输入/预期/实际、冷/热启动与缓存、延迟分位/吞吐、拒绝/恢复、IOReport 与 IORegistry 证据见 [docs/evidence/t41-wemm-audio-omni.md](docs/evidence/t41-wemm-audio-omni.md)（机器可读 [t41-wemm-audio-omni.json](docs/evidence/t41-wemm-audio-omni.json)）；夹具与外部采集/独立复核工具见 [tools/wemm_audio_reference/README.md](tools/wemm_audio_reference/README.md)。

## 测试

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DGHOSTANE_GEMMA_GGUF=/path/to/embeddinggemma-2-F16.gguf \
  -DGHOSTANE_GEMMA_GGUF_F16=/path/to/embeddinggemma-2-F16.gguf \
  -DGHOSTANE_GEMMA_GGUF_BF16=/path/to/embeddinggemma-2-BF16.gguf \
  -DGHOSTANE_GEMMA_GGUF_Q8_0=/path/to/embeddinggemma-2-Q8_0.gguf \
  -DGHOSTANE_GEMMA_GGUF_Q4_K_M=/path/to/embeddinggemma-2-Q4_K_M.gguf \
  -DGHOSTANE_GEMMA_GGUF_Q5_K_M=/path/to/embeddinggemma-2-Q5_K_M.gguf \
  -DGHOSTANE_GEMMA_GGUF_Q6_K=/path/to/embeddinggemma-2-Q6_K.gguf \
  -DGHOSTANE_GEMMA_GGUF_Q3_K_M=/path/to/embeddinggemma-2-Q3_K_M.gguf \
  -DGHOSTANE_GEMMA_GGUF_Q2_K=/path/to/embeddinggemma-2-Q2_K.gguf \
  -DGHOSTANE_GEMMA_GGUF_Q4_K_M_MIX_Q8_0=/path/to/embeddinggemma-2-Q4_K_M-mix-Q8_0.gguf \
  -DGHOSTANE_GEMMA_MLX_SOURCES_MANIFEST=/path/to/gemma-mlx-affine/manifest.json \
  -DGHOSTANE_GEMMA_MLX_MXFP_SOURCES_MANIFEST=/path/to/gemma-mlx-mxfp/manifest.json \
  -DGHOSTANE_GEMMA_COREML_DIR=/path/to/embeddinggemma-2-ane-dir
cmake --build build -j
ctest --test-dir build --output-on-failure
```

- `blackbox`：T01 CLI/就绪探针测试。
- `concurrency`：T09a `-np/--parallel` 并发契约与 loopback 工作线程池单元测试（81 checks；真实慢读/慢写、队列/在途、控制直通与并发响应隔离）。
- `concurrency_blackbox`：真实服务串行基线 vs `-np 2` 并发逐字节对照、峰值队列/在途、慢读超时协同与懒加载隔离；需 `GHOSTANE_GEMMA_COREML_DIR`（未提供时 SKIP 77）。
- `gemma_tokenizer_blackbox`：驱动真实服务进程，逐项比对官方 43 条 `/tokenize`、101 条 `/detokenize` 用例；完整 F16/BF16 GGUF 进入 T15 完整模型模式（`/health` 503 loading→200 ok，日志含分词器加载/native conversion/ready），另用合成的元数据-only GGUF（`tensor_count=0`）验证 T02 旧契约（`/health` 503 not_loaded、`/tokenize`、`/detokenize` 可用、`/v1/embeddings` 503）；未提供或找不到 GGUF 时显式报告 SKIP（返回码 77）。
- `embedding_http`：`/v1/embeddings` 请求校验、响应字段、usage、拒绝与错误分类的纯单元测试（不依赖模型），含 T05a `input_type`/`prompt_name` 路由、扁平对象冲突与无任务语义后端拒绝。
- `gemma_task_prompt`：T05a 纯单元测试（不依赖模型）：官方 `config_sentence_transformers.json` 全部 20 个 prompt key 与模板字面值、raw/query/document 路由、已带官方 query/文档模板不重复添加、别名、冲突与未知名称拒绝。
- `instance_alias` / `instance_alias_blackbox`：T04 `-a/--alias` 实例绑定、禁止热切换与双进程隔离的单测与真实双进程黑盒验收。
- `http_timeout` / `http_timeout_blackbox`：T09b `-to/--timeout` 慢读/滴流/慢写截止时间关闭与恢复的单测与真实进程黑盒验收。
- `http_auth` / `http_auth_blackbox`：T10 `--api-key` / `--api-key-file` 常量时间 Bearer 鉴权、`/health` 公开与防泄露的单测与真实进程黑盒验收。
- `metrics` / `metrics_blackbox`：T11 `--metrics` Prometheus 0.0.4 运行指标、真实 token/耗时/Mach RSS 与模态塔字段的单测与真实进程黑盒验收。
- `modality_preload` / `preload_blackbox`：T39a `--preload-all` 默认懒加载/显式预加载单测与真实进程对照黑盒（文本-only 不可用断言、冷热缓存首请求、`/metrics`/`/props` 塔状态、内存/首请求/参考与跨模式向量）；缺少视觉或音频模型目录时 SKIP 77，`GHOSTANE_TEST_CACHE_DIR`/`GHOSTANE_TEST_AUDIO_CACHE_DIR` 提供隔离预热缓存。
- `model_metadata`：权重源指纹与 IndexSignature 独立 SHA-256 夹具、维度校验、MRL 截断重归一化、`/props`/`/v1/models` 能力文档与就绪门控的纯单元测试（不依赖模型）。
- `pooling`：T05b 纯单元测试（不依赖模型）：`--pooling` 词表解析与模型原生策略解析（Gemma `mean`、WeMM `last` 末尾 `<embedding>` 248077）、WeMM config pooling 字段校验、CLI 缺值/重复/未知/非服务模式/无模型约束、`/props`/`/v1/models` 的 `pooling`/`pooling_normalization`/WeMM marker 字段与签名不变。
- `pooling_blackbox`：T05b 真实服务进程黑盒验收，驱动 EmbeddingGemma 2 与 WeMM 两条正式路径：省略 vs 原生 `--pooling` 与 HTTP `pooling` 匹配值响应逐字节一致且每条输入一个向量、官方参考余弦、非原生 CLI 值退出码 1、未知/缺值/重复/非服务模式退出码 2、WeMM `config.json` `pooling_type`/`pooling_normalization` 不兼容变异退出码 1、HTTP 非原生/非字符串 `pooling` 400 拒绝与恢复、WeMM 末尾 `<embedding>` 248077 日志校验与只读源不变；模型目录通过 `-DGHOSTANE_GEMMA_COREML_DIR`/`-DWEMM_MODEL_DIR` 或环境变量提供，二者都缺失时 SKIP（返回码 77）；`GHOSTANE_TEST_CACHE_DIR` 指向隔离预热缓存，`GHOSTANE_T05B_EVIDENCE_DIR` 可选刷新 JSON/日志证据。
- `gemma_tokenizer_json`：原生 Gemma `tokenizer.json` 加载/BPE/诊断单元测试（合成夹具，不依赖模型）。
- `embedding_blackbox`：以真实服务进程驱动兼容 Core ML 包，逐项比对官方 T03/T06 参考向量（含 128/256/512/768 维官方 MRL 参考）、`/props`/`/v1/models` 能力与每维签名、非法维度拒绝与恢复、`/tokenize`、usage、`encoding_format=float`、实例模型校验、`--embedding`/`--embeddings`/省略开关、加载期元数据 503、就绪 200、超长/字段拒绝与恢复；未提供模型目录时 SKIP（返回码 77）。
- `batch_text_blackbox`：T08 真实 `ghost-ane-embed` 进程批量文本黑盒验收（9 条官方样本保序/重复/混合长度/隔离/MRL/整批 400 拒绝与恢复/p50-p99 吞吐与 Prometheus 对账）。
- `gemma_cache` / `gemma_cache_blackbox`：T13a 缓存纯单元测试与真实服务进程黑盒验收。
- `pack_only` / `pack_only_blackbox`：T13b 独立离线预打包 CLI/缓存失效纯单元测试与真实进程黑盒验收（无监听、完整包复用与残缺/不可编译源拒绝）。
- `gemma_converter` / `gemma_safetensors_blackbox`：T14 Gemma 原始 safetensors 零 Python 原生转换单测与真实服务黑盒验收。
- `gemma_gguf_converter`：T15/T16a/T16b GGUF 张量信息区只读 mmap 解析/对齐/越界/类型拒绝、Q8_0 合成 34 字节块（FP16 `d` + 32×int8 `qs`）精确反量化/零 scale/次正规/非有限 scale/块对齐/截断/溢出、Q2_K/Q3_K/Q4_K/Q5_K/Q6_K 每类双超块独立 golden 512 元素逐值精确反量化（含 `tests/t16b_k_quant_golden.h` 字面期望、双块 scale 区分、零/次正规 scale、每类 d 与 dmin Inf/NaN、256 超块对齐、非 256 元素数、payload 截断、映射内非有限 scale block 索引、越界与未知 Q8_1/Q8_K 类型拒绝）、gemma-embedding2→HF 命名空间映射、单文件源指纹与 `source_dtype`（f16/bf16/q8_0/q2_k/q3_k/q4_k/q5_k/q6_k）/`requested_quant` cache key 隔离的纯单元测试（合成 GGUF，不依赖模型；158 checks）。
- `gemma_gguf_blackbox`：T15 真实进程黑盒验收，F16 与 BF16 两种源分别验证冷转换+Core ML 编译+ANE 加载、`/health` 503 loading→200 ok、官方嵌入 9 原生 + 36 MRL 向量（冷/热）、官方 43 `/tokenize` + 101 `/detokenize`、热缓存命中无重新转换/编译且 manifest 不变、缓存键/清单 `source_dtype` 隔离、形状/类型/缺失/偏移/架构拒绝诊断与只读源 inode/mtime/size/SHA-256 前后不变；`gemma_q8_0_blackbox` 复用同一真实进程黑盒程序，仅配置 Q8_0 源，逐项验证同源 CPU FP32 反量化参考 9 原生 + 36 MRL（门限 0.995）与官方高精度对照（门限 0.999）、`/health` 503→200、冷/热缓存与 manifest 不变、转换报告 Q8_0 统计、Q8_1/Q8_K 未知类型与 Q8_0 块对齐/非有限 scale/末块截断等拒绝与只读源不变；`gemma_k_quant_blackbox` 复用同一黑盒程序，配置 `-DGHOSTANE_GEMMA_GGUF_Q4_K_M` / `-DGHOSTANE_GEMMA_GGUF_Q5_K_M` / `-DGHOSTANE_GEMMA_GGUF_Q6_K` / `-DGHOSTANE_GEMMA_GGUF_Q3_K_M` / `-DGHOSTANE_GEMMA_GGUF_Q2_K` / `-DGHOSTANE_GEMMA_GGUF_Q4_K_M_MIX_Q8_0`（或环境变量），逐源配对 `tools/t16b_reference/references/*` 的同源 CPU FP32 参考，验证真实 K 系列冷/热转换、ANE 权重 1.0、9 原生 + 36 MRL 门限 0.995、官方高精度对照记录、manifest/转换报告逐类型计数与独立源解析一致、cache key 唯一、cache 命中无重转换/编译、各源实际 K 类型的超块对齐/非有限 d/dmin/末尾超块截断拒绝与只读源不变；T15/T16a 源缺失或未配置时 SKIP（返回码 77）。
- `gemma_vision` / `gemma_vision_blackbox`：T34 EmbeddingGemma 2 单图与图文联合纯单测与真实服务黑盒验收（单图、data URI、显式占位符、缺视觉 501；T35 增量契约另见 `gemma_vision_tests` 与下条）。
- `multi_image_blackbox`：T35 真实服务黑盒验收（热缓存克隆懒加载 `vision_280` 与文本桶、18 条官方参考用例×MRL 逐项对照、交替两图/交换/三图/显式占位符/宽条短文档、`embed_512`…`winl8192_b512` 十个长度桶、messages 单组图文交替与三组批、扁平图文/文本混批、data URI、远程 URL/缺图/占位符不符/非 raw 选项/8302 行 overflow 与逐次恢复、缺视觉塔 501、性能/内存/Prometheus/ioreg）；模型目录缺视觉资源时 SKIP 77。
- `gemma_audio` / `gemma_audio_blackbox`：T36/T45b 原生音频解码/128-bin log-mel 特征/请求校验单测及对照官方 6 例参考验证（max_abs < 0.01、cosine > 0.9999）；`gemma_audio` 同时包含 T45b 纯单测：规范 752 音频张量清单与只读权重校验、合成 provider 的 `audio_512` MIL 构建（3239 synthetic ops / 29 derived blobs，全部 752 张量恰用一次）、生成/编译双层内容寻址缓存键隔离与 manifest 篡改失效恢复、缺音频权重/部分缺失/错 dtype/错 shape 的诚实降级诊断。
  - `gemma_audio_auto_blackbox`：T45b 真实引擎进程（CLI + HTTP）黑盒验收：官方只读 raw safetensors 无 `-mm` 自动生成 `EmbeddingGemma2Audio.mlpackage` 并编译，6 例官方音频参考余弦 ≥ 0.999/L2/有限/prompt_tokens 逐项核对；冷转换生成+编译一次，热重启生成层 `decision=cache-hit` + 编译层 `compile_calls=0` 且向量逐元素一致；config.json/model.safetensors 外部变体触发新两层键与重新生成/编译，只读源快照不变；缺音频权重纯文本 raw 夹具保持 `unavailable`/仅 text 模态，音频 HTTP 501、文本 200 恢复。需要 `-DGHOSTANE_GEMMA_SAFETENSORS_DIR`/`GHOSTANE_GEMMA_SAFETENSORS_DIR` 指向官方 raw 目录（缺失 SKIP 77）；可选 `GHOSTANE_T45B_WORK_DIR`（需与 raw 源同文件系统以创建重量克隆变体；不同文件系统时跳过变体段）与 `GHOSTANE_T45B_PURE_TEXT_RAW_DIR`（外部纯文本夹具，缺失时跳过 501 段）。
- `gemma_video` / `gemma_video_blackbox`：T37 Gemma 视频纯单测（源校验、官方采样索引、`vision_140` 预处理/预算、扁平视频 HTTP 契约）与真实服务黑盒验收（`vision_140` 懒加载、8 条官方参考余弦 ≥ 0.999、MRL、data URI、远程 URL/损坏文件 400 与恢复、无视觉资源 501、桶选择日志）；未提供模型目录或视觉资源时 SKIP（返回码 77）。
- `gemma_mlx_converter`：T17 MLX affine + T18a MLX MXFP 纯单元测试（合成输入、不依赖模型）：以 MLX 参考夹具核对 2/3/4/5/6/8-bit × group 32/64/128 及 BF16/F16 scales 的原始字节解码（1e-5），以及 T18a `tests/fixtures/gemma_mlx_mxfp_reference.json` 10 例 MXFP4/MXFP8（E2M1 全 16 码、E4M3 全 254 有限码、UE8M0 字节 0/1/2/126/127/253/254、F32/BF16 源与零组）逐值解码（1e-6）；核对 quantize 配置接受/拒绝（affine/MXFP4/MXFP8、非法位宽/group_size/模式、nvfp4 保留 T18b、冲突别名、未知/非法逐模块覆盖、混合 affine/false 覆盖、全禁用）、MXFP 解码拒绝（错模式/位宽/分组、截断 weight/scales、E8M0 0xFF、E4M3 0x7F/0xFF、溢出并定位行列/行组）以及 MLX 源指纹和 `source_dtype`/`requested_quant` cache key 隔离。
- `gemma_mlx_mxfp_blackbox`：T18a 真实进程黑盒验收（3 个只读 MLX MXFP 源：uniform mxfp4-g32、uniform mxfp8-g32、mixed-overrides 默认 mxfp4 + mxfp8/affine/false 覆盖）：逐源独立核对源 safetensors header 与生成 manifest 每一模块的 U32 weight/U8 scales 形状、共享 scale 每 32 列推导与无 biases（affine 覆盖核对 BF16 scales/biases）；冷转换+Core ML 编译+ANE 加载、`/health` 503 loading→200 ok、`/props`/`/v1/models` 实际 `source_dtype`/`requested_quant`/`weight_conversion`、9 原生 + 36 MRL 同源 CPU FP32 反量化参考（≥0.995）与官方高精度对照记录、超长 77-token 显式 400、热缓存命中无重转换/编译且 manifest 不变、冷热输出一致、`conversion_report.json` 逐模块 mode/bits/group_size/scales U8/no biases 与 `model_tensors`/schemes、只读源 inode/mtime/size/SHA-256 前后不变、同源 `--ane-quant fp16` 独立缓存条目/清单隔离；另在派生副本上用真实 CLI 验证 MXFP bits/group_mode 错配、逐模块覆盖错误、nvfp4 保留 T18b、缺 weight/scales、按 group_size=64 错造 scales 形状 [512,32]（应 [512,64]）可定位、U8→F32 scales dtype、U32 weight dtype/shape、意外 `.biases`、E8M0 0xFF、E4M3 0x7F、溢出、缺 tokenizer/model/quantization 诊断并保存日志。MLX MXFP 源 manifest 通过 `-DGHOSTANE_GEMMA_MLX_MXFP_SOURCES_MANIFEST`（或环境变量）提供；缺失时 SKIP（返回码 77）。
- `gemma_mlx_blackbox`：T17 真实进程黑盒验收，对 7 个只读 MLX affine 源（2/3/4/5/6/8-bit 均匀 g64 与逐模块覆盖 mixed）逐源核对：独立读取源头与 manifest 的每模块 U32 weight/scales/biases 形状；冷转换+Core ML 编译+ANE 加载、`/health` 503 loading→200 ok、`/props`/`/v1/models`、9 原生 + 36 MRL（128/256/512/768）同源 CPU FP32 反量化参考余弦 ≥ 0.995 与官方高精度对照记录、超长 77-token 显式 400、热缓存命中无重转换/编译且 manifest 不变、冷热输出一致、`conversion_report.json` 逐模块 bits/group_size/dtype/形状及 schemes、只读源 inode/mtime/size/SHA-256 前后不变、同源 `--ane-quant fp16` 独立缓存条目/清单；另在派生副本上用真实 CLI 验证非法位宽/分组/模式/逐模块覆盖、缺 scales/biases/weight、错 scales 形状、错 weight dtype、缺 tokenizer/model/quantization 诊断并保存日志。MLX 源 manifest 通过 `-DGHOSTANE_GEMMA_MLX_SOURCES_MANIFEST`（或环境变量）提供；缺失时 SKIP（返回码 77）。
- `wemm_mlx_source`：T27 纯单元测试（合成输入/Safetensors 头 + T17 21 个 MLX 夹具）：`quantization`/`quantization_config` 解析、187 模块清单、逐模块 false/true/对象覆盖、bits/group/mode/quant_method/未知/别名冲突/缺字段拒绝、全部 21 夹具经 `WemmWeightSource` 整矩阵与单行反量化（容差 1e-5）、缺/错位/非有限 scales/biases、禁用模块 U32/残留 stats 拒绝、F16 高精度解宽、`source_dtype` IndexSignature 隔离。
- `wemm_mlx_blackbox`：T27 真实 `ghost-ane-embed` 黑盒验收（正式 6 源：uniform 3/4/5/6/8-bit g64 + mixed-overrides；最终实测 177 checks / 0 failures，其中 `--rejections-only` 39 checks / 0 failures）：逐源冷启动（24 层/96 ANE kernel、cache miss）、`/props`/`/v1/models` 字段与 5 维 source_dtype IndexSignature、清单逐模块 bits/group_size 对 config 独立核对、96 FP16 blob 尺寸、3 输入 × 5 维同源参考余弦 ≥ 0.995/有限值/L2/token/字段、热缓存 hit 与 manifest/index 不变、冷热向量一致、源目录 inode/mtime/size/SHA-256 前后不变、`uniform-4bit-g64` 显式 fp16 独立 cache key/IndexSignature/输出一致，以及派生副本真实 CLI 拒绝诊断（非法位宽/分组/模式/quant_method/未知覆盖/别名冲突/缺量化设置/U32 未启用/残留 stats/缺 scales/biases/weight/错形状/dtype/缺高精度张量/非文本张量/缺 tokenizer/model）。manifest 通过 `-DGHOSTANE_WEMM_MLX_SOURCES_MANIFEST` 或环境变量提供，缺失 SKIP 77。
- `coreml_w8a16`：T29a 纯 C++ 单元测试（无模型依赖）：W8A16 每输出通道对称 int8 量化（literal fp16-scale 对照、ties-to-even、零行、误差/RMS 统计、NaN/溢出/形状拒绝）、MIL `constexpr_affine_dequantize` 属性与 INT8(entry version 4)/FP16(version 1) blob 原生序列化；真实进程与外部独立参考/IOKit 证据由 `tools/t29a_reference/collect_evidence.py` 采集。
- `ane_w8a16`：T29b 纯单元测试（不依赖模型/ANE）：按输出通道 int8 W8A16 量化/精确反量化、fp16 边界与拒绝、ANE weight file 类型头/BLOBFILE 偏移、MIL `constexpr_affine_dequantize` 生成、`.w8a16` 缓存 blob 序列化/损坏拒绝、权重压缩统计、WeMM 缓存目录/格式/键/index/精度元数据隔离（76 checks）。
- `ane_quant` / `ane_quant_blackbox`：T28/T29a `--ane-quant original` / `fp16` / `w8a16` 解析、后端支持矩阵、精度字段、缓存/IndexSignature 隔离单测与真实服务黑盒验收。
- `ane_quant_auto` / `ane_quant_auto_blackbox`：T32 `--ane-quant auto` 可重放记录解析/选择/精度剔除/实际档位去重/回落保真/显式优先/报告与签名缓存隔离纯单测（104 checks）与 EmbeddingGemma 2 真实进程热缓存黑盒（114 checks）；黑盒可选 `GHOSTANE_T32_TEST_CACHE_DIR` 或 `-DGHOSTANE_T32_TEST_CACHE_DIR=` 指定预热 Core ML 缓存克隆（默认 original 条目命中，auto 新键首次编译后复用），缺模型时 SKIP 77。WeMM auto 的共享规则由纯单测覆盖，真实多档联验归 T53d。
- `wemm_unit`、`wemm_tokenizer`、`wemm_selfcheck`、`wemm_chunk_state`、`wemm_ane_segment`、`wemm_serving`：T20–T23 WeMM CPU FP32、分块状态、私有 ANE 段与 24 层正式短文本服务测试；`wemm_serving` 同时覆盖 T25b 五维 MRL、逐维签名、非法维度拒绝与恢复，以及 T25c 字符串数组批量的混合长度/重复/替换邻居逐值对照、五维 MRL 协同、整批 400 失败下标与立即恢复。
- `wemm_audio` / `wemm_audio_blackbox`：T41 原生音频分组/模板/3-D 位置/log-mel 单测（41 checks）与真实 WeMM 音频黑盒验收（离线特征/分组/模板/token/位置/CPU FP32 音频塔对照官方 9 例参考 + 真实服务路径/data URI、拒绝/恢复、模态声明；模型目录缺失时 SKIP 77）。
- `wemm_task_prompt`：T25a 纯单元测试：`config_sentence_transformers.json` prompts 缺失/空/非空/非法解析、官方 `prompts={}` 的 raw/query/document 同用原生模板不编造前缀、数据驱动 query/document/prompt_name 注入、已带前缀及已包装用户轮幂等拆包、冲突/未配置/畸形包装 400 诊断；并用官方 processor fixture 核对 raw/query/document/Classification 与 57/64/66 token 边界的精确输入 ID、单用户轮包装和末尾恰一个 `<embedding>`(248077)。
- `wemm_task_blackbox`：T25a 真实 `ghost-ane-embed` 黑盒验收：第一段只读官方目录验证 `prompts={}` 下 raw/query/document 与官方 PyTorch FP32 参考余弦≥0.999、已包装拆包、非法 input_type/prompt_name/冲突/畸形包装 400 与恢复；第二段临时配置目录（官方权重符号链接 + 测试 prompts）验证配置模板注入后与官方 processor(instruction=...) FP32 参考余弦≥0.999 且 raw/query/document/Classification 向量明确互异、前缀不重复、57/64 token 边界通过、66 token 显式 400 与恢复、日志末尾标记/只读源不变；未提供 WeMM 模型目录时 SKIP（返回码 77）。
- `selfcheck_cli` / `offline_selfcheck`：T12 共享离线自检 CLI 契约快测（`--cache-dir` 仅对 Gemma Core ML 自检开放、帮助与退出码）与真实 Core ML 进程黑盒验收（官方 golden 正例、stdout/自动发现/不监听、偏移与非有限参考退出码 1、缺输入退出码 2、只读源快照）；未提供 `GHOSTANE_GEMMA_COREML_DIR` 或模型包时显式 SKIP（返回码 77）。

T03 全量 CTest 输出示例见 [docs/evidence/t03-gemma-single-embedding.ctest.txt](docs/evidence/t03-gemma-single-embedding.ctest.txt)。
