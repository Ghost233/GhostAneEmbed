# T16b EmbeddingGemma 2 GGUF K 系列编码证据（真实 Core ML / ANE 服务）

- 工单：GhostAneEmbed #20 [T16b] GGUF K 系列编码（父项 Home Repo #13；用户故事 10、13）
- 分支：issue/20-t16b-gguf-k-quant
- 采集时间：2026-12-18T22:58:03.340990+00:00
- 主机：Darwin 192.168.5.124 27.2.0 Darwin Kernel Version 27.2.0: Wed Oct 14 23:47:58 PDT 2026; root:xnu-13432.41.4~25/RELEASE_ARM64_T6050 arm64；sw_vers: ProductName:		macOS / ProductVersion:		27.2.1 / BuildVersion:		26B131
- 引擎 binary sha256：f61b9a340f7e4c5ec6c362dee5ae26f9c8c7f2e7f7300fe4c032ad5a692e503e；otool -L contains Python = False（t16b-gguf-k-quant.otool-L.txt）。原生引擎运行时零 Python 依赖；Python 仅在仓库外参考/证据采集阶段使用。
- 汇总校验：212/212 PASS，失败 0；all_pass=True；inputs_unchanged=True。

## 输入版本与只读性

K 系列测试源不入库：使用本机既有外部只读工具 llama-quantize（仅外部量化，不进入引擎构建/运行路径）从只读 F16 源量化生成：

    F16=/Volumes/外挂/lmstudio/models/unsloth/embeddinggemma-2-GGUF/embeddinggemma-2-F16.gguf
    Q=/Users/ghost233/Library/Application Support/GhostModelDeck/engines/llama.cpp/v1.1.1/llama-quantize
    $Q $F16 /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q4_K_M.gguf Q4_K_M 4
    $Q $F16 /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q5_K_M.gguf Q5_K_M 4
    $Q $F16 /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q6_K.gguf Q6_K 4
    $Q $F16 /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q3_K_M.gguf Q3_K_M 4
    $Q $F16 /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q2_K.gguf Q2_K 4
    $Q --tensor-type attn_v=q8_0 $F16 /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q4_K_M-mix-Q8_0.gguf Q4_K_M 4
    chmod a-w /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-{Q2_K,Q3_K_M,Q4_K_M,Q5_K_M,Q6_K,Q4_K_M-mix-Q8_0}.gguf

以下表格的源文件大小、inode、mtime_ns、SHA-256、张量类型计数、嵌入表 dtype 和超块计数均来自源快照与独立 Python 参考解析清单（reference manifest）；冷/热服务、60 次真实负载与全部派生拒绝仅写入 /tmp 稀疏副本和独立缓存目录。

| 源标签 | 文件 | 字节 | inode | mtime_ns | SHA-256 | source_dtype | 嵌入表 dtype | K 超块数 | Q8_0 超块数 | 前后状态 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q4_K_M | embeddinggemma-2-Q4_K_M.gguf | 181,694,752 | 30076379 | 1797632631539852471 | da355e8aaa8c2765109607b6177cd12a82c0ea30e17aed9b3b829bf9a94567e3 | q4_k-gguf | Q4_K | {"Q2_K":0,"Q3_K":0,"Q4_K":970752,"Q5_K":0,"Q6_K":62976} | 0 | unchanged |
| Q5_K_M | embeddinggemma-2-Q5_K_M.gguf | 212,758,816 | 30076412 | 1797632646194068090 | 70f6be3048b9494740522e5214ba87ff5f44adc790514de495a103598c98ec12 | q5_k-gguf | Q5_K | {"Q2_K":0,"Q3_K":0,"Q4_K":0,"Q5_K":970752,"Q6_K":62976} | 0 | unchanged |
| Q6_K | embeddinggemma-2-Q6_K.gguf | 245,764,384 | 30076413 | 1797632652164593592 | 1f1aaf23cb3b5a9723ade5e2bf034dd33681729995f36c52b56e6b54c07f6fce | q6_k-gguf | Q6_K | {"Q2_K":0,"Q3_K":0,"Q4_K":0,"Q5_K":0,"Q6_K":1033728} | 0 | unchanged |
| Q3_K_M | embeddinggemma-2-Q3_K_M.gguf | 148,869,408 | 30076414 | 1797632658030468477 | 68654c7b12a2f62b87f7a5bda334172c8c29c3e4a1f9f21c63726a591d26e518 | q3_k-gguf | Q3_K | {"Q2_K":0,"Q3_K":851968,"Q4_K":174080,"Q5_K":6144,"Q6_K":1536} | 0 | unchanged |
| Q2_K | embeddinggemma-2-Q2_K.gguf | 120,394,016 | 30076415 | 1797632664397927104 | 3ca6bcb655592ba93a237d501d1de7dbdbc0baeeb34eaa2607a4b3ddba70f764 | q2_k-gguf | Q2_K | {"Q2_K":851968,"Q3_K":180224,"Q4_K":0,"Q5_K":0,"Q6_K":1536} | 0 | unchanged |
| Q4_K_M-mix-Q8_0 | embeddinggemma-2-Q4_K_M-mix-Q8_0.gguf | 184,029,472 | 30078648 | 1797632898030801167 | bb67008c80491fd939722ea5cf7c4709834308bcc110dd7d9dd43334170d7a72 | q4_k-gguf | Q4_K | {"Q2_K":0,"Q3_K":0,"Q4_K":958464,"Q5_K":0,"Q6_K":50688} | 196608 | unchanged |

- 源快照前后一致 inputs_unchanged=True（.source-sha256-{before,after}.txt、.source-stat-{before,after}.txt）：六个源在冷转换+编译+加载、热命中、真实负载与全部派生拒绝运行后 inode/mtime_ns/size/SHA-256 均未变化。

## 原生只读实现、分块尺度与张量映射

- 原始 mmap：`gguf::MappedModel` 使用 `O_RDONLY + PROT_READ/MAP_PRIVATE`，解析 F32/F16/BF16/Q8_0 与 K 系列 Q2_K(10)/Q3_K(11)/Q4_K(12)/Q5_K(13)/Q6_K(14)；未知类型（Q8_1、Q8_K、Q4_0/IQ 等）仍拒绝并点名张量、ggml type 名称/编号和支持集合。
- 超块尺度：QK_K=256 元素/超块，沿连续 ne[0] 维排列；每行 ne[0] 必须是 256 的倍数（Q8_0 仍是 32 的倍数）。每类超块字节数、FP16 scale 字段与反量化公式逐类原生实现：

| 类型 | ggml code | 超块字节 | 元素 | FP16 尺度字段 | 每类反量化公式（逐 16/32 元素子块） |
| --- | --- | --- | --- | --- | --- |
| Q2_K | 10 | 84 | 256 | d + dmin（尾部 offset 80/82） | dl=d*(sc&15), ml=dmin*(sc>>4); y=dl*(2-bit q)-ml; 2-bit q 按 shift 0/2/4/6 从 qs 低位提取 |
| Q3_K | 11 | 110 | 256 | d（尾部 offset 108） | 6-bit int8 scale-32；高 bit 来自 hmask 位 m=1<<bit，y=d*(scale-32)*(2-bit q - (hmask bit?0:4))；受保护 12 字节 scale 位域解包 |
| Q4_K | 12 | 144 | 256 | d + dmin（头部 offset 0/2） | get_scale_min_k4 6-bit sc/m 低位/高位解码；低 nibble y=d*sc*q-m，高 nibble 同样按 32 元素子块 |
| Q5_K | 13 | 176 | 256 | d + dmin（头部 offset 0/2） | 同 Q4_K 的 sc/m，加上 qh 的高位 bit u1=1<<(2g), u2=2<<(2g) 形成 5-bit q，y=d*sc*q-m |
| Q6_K | 14 | 210 | 256 | d（尾部 offset 208） | ql 低/高 nibble + qh 2-bit 高 2 位组成 6-bit q-32；int8 scales[16] 与 d 相乘，按 y[l+0/32/64/96] 映射 |

- 校验：元素数必须被 256 整除；payload 不足 blocks×超块字节（截断）或越界/未对齐数据偏移在解析阶段拒绝；每个超块的 FP16 d（及 Q2_K/Q4_K/Q5_K 的 dmin）必须有限，Inf/NaN 拒绝并点名源类型、字段与 block 索引；零与次正规有限 scale 接受；所有输出值有限。
- 共享源与缓存隔离：`gemma_gguf_converter` 依据 `token_embd.weight` 实际类型判定 `source_dtype` 为 q2_k/q3_k/q4_k/q5_k/q6_k-gguf（以及原有 f16/bf16/q8_0-gguf）；嵌入表必须与源 dtype 一致，图权重接受 F32/F16/Q8_0 与 K 系列混合类型（真实 Q4_K_M 等保留 1 个 F16 `per_layer_model_proj.weight`），BF16 图权重仍明确拒绝。`GgufWeightSource::read_raw` 原样返回打包超块，由共享 `gemma_safetensors_converter` 原生解码为 FP32 后写入 FP16 ML Program 图权重和 BF16 外部嵌入表；`conversion_report.json` 记录逐类型张量数、K 超块/元素数与图权重计数，`CoreMlCacheConfig.source_dtype` 与源 SHA-256 指纹隔离缓存键。
- 映射：沿用 T15/T16a 的 23 条 canonical EmbeddingGemma 2 ↔ llama.cpp gemma-embedding2 张量名映射及 reversed GGUF 维序；每源 413 个源张量映射为 412 个图权重 + 1 个外部嵌入表，逐源实际转换报告计数与独立参考解析完全一致（见下表）。

### 逐源张量类型与转换报告对账

| 源 | 实际 source_dtype | 实际/预期源 tensor_type_counts 逐键一致 | 类型 | 实际/预期 K 超块计数一致 | K 块 | 实际 Q8_0 块 | 预期 Q8_0 块 | 嵌入表 dtype | 图权重张量 | 图权重元素 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Q4_K_M | q4_k-gguf | {"BF16":0,"F16":1,"F32":194,"Q2_K":0,"Q3_K":0,"Q4_K":193,"Q5_K":0,"Q6_K":25,"Q8_0":0} | MATCH | {"Q2_K":0,"Q3_K":0,"Q4_K":970752,"Q5_K":0,"Q6_K":62976} | MATCH | 0 | 0 | Q4_K | 412 | 136784920 |
| Q5_K_M | q5_k-gguf | {"BF16":0,"F16":1,"F32":194,"Q2_K":0,"Q3_K":0,"Q4_K":0,"Q5_K":193,"Q6_K":25,"Q8_0":0} | MATCH | {"Q2_K":0,"Q3_K":0,"Q4_K":0,"Q5_K":970752,"Q6_K":62976} | MATCH | 0 | 0 | Q5_K | 412 | 136784920 |
| Q6_K | q6_k-gguf | {"BF16":0,"F16":1,"F32":194,"Q2_K":0,"Q3_K":0,"Q4_K":0,"Q5_K":0,"Q6_K":218,"Q8_0":0} | MATCH | {"Q2_K":0,"Q3_K":0,"Q4_K":0,"Q5_K":0,"Q6_K":1033728} | MATCH | 0 | 0 | Q6_K | 412 | 136784920 |
| Q3_K_M | q3_k-gguf | {"BF16":0,"F16":1,"F32":194,"Q2_K":0,"Q3_K":145,"Q4_K":69,"Q5_K":3,"Q6_K":1,"Q8_0":0} | MATCH | {"Q2_K":0,"Q3_K":851968,"Q4_K":174080,"Q5_K":6144,"Q6_K":1536} | MATCH | 0 | 0 | Q3_K | 412 | 136784920 |
| Q2_K | q2_k-gguf | {"BF16":0,"F16":1,"F32":194,"Q2_K":145,"Q3_K":72,"Q4_K":0,"Q5_K":0,"Q6_K":1,"Q8_0":0} | MATCH | {"Q2_K":851968,"Q3_K":180224,"Q4_K":0,"Q5_K":0,"Q6_K":1536} | MATCH | 0 | 0 | Q2_K | 412 | 136784920 |
| Q4_K_M-mix-Q8_0 | q4_k-gguf | {"BF16":0,"F16":1,"F32":194,"Q2_K":0,"Q3_K":0,"Q4_K":181,"Q5_K":0,"Q6_K":13,"Q8_0":24} | MATCH | {"Q2_K":0,"Q3_K":0,"Q4_K":958464,"Q5_K":0,"Q6_K":50688} | MATCH | 196608 | 196608 | Q4_K | 412 | 136784920 |

---

## 分源真实进程结果（冷转换+编译加载、热缓存命中、同源向量与官方对照）

### Q4_K_M（q4_k-gguf）

- 源：/Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q4_K_M.gguf；实际档位：source_dtype=q4_k-gguf、requested_quant=original、effective_profile=fp16、profile=fp16、compute_units=cpuAndNeuralEngine、function=embed_64、bucket=64 tokens、output_dimensions=768、MRL=[128, 256, 512, 768]、modalities=["text"]。
- 权重转换路线：weight_conversion=q4_k-gguf-to-coreml-fp16+bf16-embedding-table；report=t16b-gguf-k-quant.q4_k_m.conversion-report.json，缓存条目 /Volumes/外挂/cache/t16b-evidence-cache/q4_k_m/coreml/ed96a8fd14e6eacec1e806a2b46b614182f2abd89ca074d5ac0c558cde100fb1，manifest=t16b-gguf-k-quant.q4_k_m.manifest.json，cache_key=ed96a8fd14e6eacec1e806a2b46b614182f2abd89ca074d5ac0c558cde100fb1。
- 转换报告图权重：weights={tensors:412, elements:136784920, f32:194, f16:1, bf16:0, q8_0:0, q2_k:0, q3_k:0, q4_k:192, q5_k:0, q6_k:25, overflow:0, nonfinite:0, max_abs:87.5}；嵌入表源 dtype=Q4_K -> bfloat16（268435456 字节，非有限 0）。

| 阶段 | 就绪耗时 ms | /health 503 loading 采样 | 缓存决策 | compile_calls | compile_ms | load_ms | cache total_ms | 转换决策 | conversion_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 冷启动（转换+编译+加载） | 26272.3 | 978 | miss / compile | 1 | 510.054 | 9954.162 | 25638.947 | generated / calls=1 | 1363.833 |
| 热缓存命中 | 1832.4 | 54 | hit / load | 0 | 0.000 | 83.703 | 1229.109 | cache-hit / calls=0 | 0.000 |

- 冷/热日志原文：t16b-gguf-k-quant.q4_k_m.cold.log / t16b-gguf-k-quant.q4_k_m.warm.log；冷启动日志转换行：`ghost-ane-embed: gemma gguf conversion decision=generated calls=1 conversion_ms=1363.833 report=/Volumes/外挂/cache/t16b-evidence-cache/q4_k_m/coreml/ed96a8fd14e6eacec1e806a2b46b614182f2abd89ca074d5ac0c558cde100fb1/conversion_report.json source_dtype=q4_k-gguf source_gguf_sha256=da355e8aaa8c2765109607b6177cd12a82c0ea30e17aed9b3b829bf9a94567e3 weight_tensors=412 weight_elements=136784920 overflow=0 nonfinite=0 max_abs=87.5 ops=4784 blobs=401 model_bytes=585647 weight_bytes=273791616`；热启动 manifest 字节未变（True），冷/热首个向量最大绝对差 0.000000000。
- 同源 CPU FP32 反量化参考（门限 0.995）：冷 9/9 原生 + 36/36 MRL PASS（native_min_cosine=0.999977578341，MRL 逐维最小 {"128": 0.9999850778556919, "256": 0.9999812043981375, "512": 0.9999792644426644, "768": 0.9999775783405092}）；热 9/9 + 36/36 PASS（native_min_cosine=0.999977578341）。
- 官方高精度参考对照（仅记录，不作为量化源门限）：冷原生最小余弦 0.977274241408、MRL 逐维 {"128": 0.9859061099792477, "256": 0.9793419367468507, "512": 0.9779941931727087, "768": 0.9772742414082003}；热原生最小余弦 0.977274241408。
- /tokenize 43/43、/detokenize 101/101 逐项一致；77-token 超长拒绝：HTTP 400，结果 PASS。

#### 原生 768 维（同源 CPU FP32 反量化参考，冷启动）

| case | 输入 | 预期（门限/tokens/维） | 实际 HTTP | 实际 tokens | 实际维 | 有限 | L2 范数 | 余弦 | 最大绝对差 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | cos>=0.995, tokens=4, dim=768 | 200 | 4 | 768 | True | 1.000000006 | 0.999995034020 | 0.000412328 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | cos>=0.995, tokens=12, dim=768 | 200 | 12 | 768 | True | 0.999999996 | 0.999977578341 | 0.000802235 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | cos>=0.995, tokens=8, dim=768 | 200 | 8 | 768 | True | 1.000000004 | 0.999996521860 | 0.000291586 | PASS |
| text-code | def add(a, b):\n    return a + b\n | cos>=0.995, tokens=16, dim=768 | 200 | 16 | 768 | True | 1.000000007 | 0.999992017303 | 0.000523677 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | cos>=0.995, tokens=22, dim=768 | 200 | 22 | 768 | True | 0.999999999 | 0.999994493278 | 0.000387443 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | cos>=0.995, tokens=16, dim=768 | 200 | 16 | 768 | True | 0.999999999 | 0.999996692973 | 0.000316080 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | cos>=0.995, tokens=18, dim=768 | 200 | 18 | 768 | True | 1.000000002 | 0.999993628872 | 0.000406051 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | cos>=0.995, tokens=53, dim=768 | 200 | 53 | 768 | True | 0.999999998 | 0.999996164214 | 0.000340658 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | cos>=0.995, tokens=64, dim=768 | 200 | 64 | 768 | True | 1.000000004 | 0.999996196310 | 0.000361628 | PASS |

#### MRL 128/256/512/768（同源 CPU FP32 反量化参考，冷启动，36 项）

| case | 输入 | dim | 预期 cos 门限 | 实际 HTTP | 实际维 | 有限 | L2 范数 | 余弦 | 最大绝对差 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | 128 | 0.995 | 200 | 128 | True | 1.000000002 | 0.999997299869 | 0.000553183 | PASS |
| text-en-short | hello world | 256 | 0.995 | 200 | 256 | True | 1.000000006 | 0.999995982300 | 0.000565911 | PASS |
| text-en-short | hello world | 512 | 0.995 | 200 | 512 | True | 1.000000007 | 0.999995192854 | 0.000463249 | PASS |
| text-en-short | hello world | 768 | 0.995 | 200 | 768 | True | 1.000000006 | 0.999995034020 | 0.000412328 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 128 | 0.995 | 200 | 128 | True | 1.000000006 | 0.999985077856 | 0.001287840 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 256 | 0.995 | 200 | 256 | True | 0.999999984 | 0.999981204398 | 0.001099666 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 512 | 0.995 | 200 | 512 | True | 1.000000006 | 0.999979264443 | 0.000908193 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 768 | 0.995 | 200 | 768 | True | 0.999999996 | 0.999977578341 | 0.000802235 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 128 | 0.995 | 200 | 128 | True | 1.000000009 | 0.999997836715 | 0.000442222 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 256 | 0.995 | 200 | 256 | True | 1.000000008 | 0.999997081860 | 0.000395636 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 512 | 0.995 | 200 | 512 | True | 1.000000009 | 0.999996656071 | 0.000321835 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 768 | 0.995 | 200 | 768 | True | 1.000000004 | 0.999996521860 | 0.000291586 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 128 | 0.995 | 200 | 128 | True | 0.999999982 | 0.999995058329 | 0.000732951 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 256 | 0.995 | 200 | 256 | True | 0.999999985 | 0.999992986038 | 0.000753369 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 512 | 0.995 | 200 | 512 | True | 1.000000004 | 0.999992320127 | 0.000594523 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 768 | 0.995 | 200 | 768 | True | 1.000000007 | 0.999992017303 | 0.000523677 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 128 | 0.995 | 200 | 128 | True | 1.000000001 | 0.999995784777 | 0.000622362 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 256 | 0.995 | 200 | 256 | True | 0.999999992 | 0.999995081628 | 0.000557086 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 512 | 0.995 | 200 | 512 | True | 0.999999999 | 0.999994857334 | 0.000438672 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 768 | 0.995 | 200 | 768 | True | 0.999999999 | 0.999994493278 | 0.000387443 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 128 | 0.995 | 200 | 128 | True | 1.000000007 | 0.999997690067 | 0.000525601 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 256 | 0.995 | 200 | 256 | True | 1.000000000 | 0.999996941458 | 0.000458749 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 512 | 0.995 | 200 | 512 | True | 1.000000009 | 0.999996723120 | 0.000366192 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 768 | 0.995 | 200 | 768 | True | 0.999999999 | 0.999996692973 | 0.000316080 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 128 | 0.995 | 200 | 128 | True | 0.999999985 | 0.999996386013 | 0.000618178 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 256 | 0.995 | 200 | 256 | True | 1.000000000 | 0.999994660716 | 0.000576531 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 512 | 0.995 | 200 | 512 | True | 1.000000008 | 0.999994282225 | 0.000460559 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 768 | 0.995 | 200 | 768 | True | 1.000000002 | 0.999993628872 | 0.000406051 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 128 | 0.995 | 200 | 128 | True | 0.999999985 | 0.999997830394 | 0.000452902 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 256 | 0.995 | 200 | 256 | True | 1.000000003 | 0.999996711801 | 0.000442319 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 512 | 0.995 | 200 | 512 | True | 1.000000005 | 0.999996209137 | 0.000386670 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 768 | 0.995 | 200 | 768 | True | 0.999999998 | 0.999996164214 | 0.000340658 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 128 | 0.995 | 200 | 128 | True | 0.999999982 | 0.999997907152 | 0.000614852 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 256 | 0.995 | 200 | 256 | True | 1.000000011 | 0.999997024876 | 0.000514805 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 512 | 0.995 | 200 | 512 | True | 1.000000004 | 0.999996596230 | 0.000404090 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 768 | 0.995 | 200 | 768 | True | 1.000000004 | 0.999996196310 | 0.000361628 | PASS |

#### 官方高精度参考对照记录（冷启动，量化源仅记录实际偏差，不要求官方 >=0.999）

| case | 输入 | 官方原生余弦 | 官方原生最大绝对差 | 官方 MRL128 | 官方 MRL256 | 官方 MRL512 | 官方 MRL768 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | 0.992618477791 | 0.016296483 | 0.995682779209 | 0.993291424153 | 0.992995106797 | 0.992618477791 |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 0.977274241408 | 0.024845934 | 0.985906109979 | 0.979341936747 | 0.977994193173 | 0.977274241408 |
| text-zh-basic | 北京今天的天气怎么样？ | 0.996049466844 | 0.011498822 | 0.997878840737 | 0.996505617930 | 0.996125651373 | 0.996049466844 |
| text-code | def add(a, b):\n    return a + b\n | 0.979242189546 | 0.022148415 | 0.986123099347 | 0.982813536307 | 0.979940157469 | 0.979242189546 |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 0.992909333462 | 0.018285092 | 0.995398578836 | 0.993895571233 | 0.993243874367 | 0.992909333462 |
| text-raw-literal | task: search result \| query: What is the capital of France? | 0.995530701323 | 0.011567397 | 0.997047827314 | 0.996008589582 | 0.995388752705 | 0.995530701323 |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 0.991743707660 | 0.017461274 | 0.995166353488 | 0.992377777489 | 0.992190938620 | 0.991743707660 |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 0.992942960925 | 0.015335912 | 0.996094776646 | 0.993795535631 | 0.993064281610 | 0.992942960925 |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 0.992966684534 | 0.015525976 | 0.995386233787 | 0.993808290273 | 0.993203478006 | 0.992966684534 |

#### 执行分布、负载、内存与 ANE 归属

- 执行分布：`ghost-ane-embed: compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000`（主干 Neural Engine 权重 1.000000，CPU 承载嵌入表查表/输入准备，不冒充纯 CPU 为 ANE）。
- 60 次真实 /v1/embeddings 负载（128/256/512/768 与默认维轮转）：all_http_200=True，总耗时 258.5 ms，均值 4.309 ms，p50 4.272 ms，p95 4.539 ms，max 4.918 ms；240 tokens，墙钟 0.429 s，有效吞吐 139.72 req/s / 558.89 prompt-tokens/s；峰值 RSS 638736 KiB、峰值物理足迹 115905 KiB（libproc proc_pid_rusage(RUSAGE_INFO_V0).ri_resident_size (ps unavailable)）。
- 运行期 H1xANELoadBalancer 原始快照：t16b-gguf-k-quant.q4_k_m.ane-ioreg-during.txt；service pid 25927 归属命中 True："IOUserClientCreator" = "pid 25927, ghost-ane-embed"。硬件节点：t16b-gguf-k-quant.ane-ioreg-H11ANEIn.txt。
- 服务收尾：冷退出码 0（clean=True）；热退出码 0（clean=True）。

---

### Q5_K_M（q5_k-gguf）

- 源：/Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q5_K_M.gguf；实际档位：source_dtype=q5_k-gguf、requested_quant=original、effective_profile=fp16、profile=fp16、compute_units=cpuAndNeuralEngine、function=embed_64、bucket=64 tokens、output_dimensions=768、MRL=[128, 256, 512, 768]、modalities=["text"]。
- 权重转换路线：weight_conversion=q5_k-gguf-to-coreml-fp16+bf16-embedding-table；report=t16b-gguf-k-quant.q5_k_m.conversion-report.json，缓存条目 /Volumes/外挂/cache/t16b-evidence-cache/q5_k_m/coreml/6bfc0d73973c32e3ccc60e3ef30164f39cb0ac6a8440cb9c9a07d39579925c78，manifest=t16b-gguf-k-quant.q5_k_m.manifest.json，cache_key=6bfc0d73973c32e3ccc60e3ef30164f39cb0ac6a8440cb9c9a07d39579925c78。
- 转换报告图权重：weights={tensors:412, elements:136784920, f32:194, f16:1, bf16:0, q8_0:0, q2_k:0, q3_k:0, q4_k:0, q5_k:192, q6_k:25, overflow:0, nonfinite:0, max_abs:87.5}；嵌入表源 dtype=Q5_K -> bfloat16（268435456 字节，非有限 0）。

| 阶段 | 就绪耗时 ms | /health 503 loading 采样 | 缓存决策 | compile_calls | compile_ms | load_ms | cache total_ms | 转换决策 | conversion_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 冷启动（转换+编译+加载） | 32816.7 | 1198 | miss / compile | 1 | 482.201 | 13469.656 | 32115.372 | generated / calls=1 | 1331.704 |
| 热缓存命中 | 1872.0 | 55 | hit / load | 0 | 0.000 | 77.775 | 1288.751 | cache-hit / calls=0 | 0.000 |

- 冷/热日志原文：t16b-gguf-k-quant.q5_k_m.cold.log / t16b-gguf-k-quant.q5_k_m.warm.log；冷启动日志转换行：`ghost-ane-embed: gemma gguf conversion decision=generated calls=1 conversion_ms=1331.704 report=/Volumes/外挂/cache/t16b-evidence-cache/q5_k_m/coreml/6bfc0d73973c32e3ccc60e3ef30164f39cb0ac6a8440cb9c9a07d39579925c78/conversion_report.json source_dtype=q5_k-gguf source_gguf_sha256=70f6be3048b9494740522e5214ba87ff5f44adc790514de495a103598c98ec12 weight_tensors=412 weight_elements=136784920 overflow=0 nonfinite=0 max_abs=87.5 ops=4784 blobs=401 model_bytes=585647 weight_bytes=273791616`；热启动 manifest 字节未变（True），冷/热首个向量最大绝对差 0.000000000。
- 同源 CPU FP32 反量化参考（门限 0.995）：冷 9/9 原生 + 36/36 MRL PASS（native_min_cosine=0.999979104290，MRL 逐维最小 {"128": 0.9999868058179472, "256": 0.999983561316825, "512": 0.9999800058873827, "768": 0.9999791042901472}）；热 9/9 + 36/36 PASS（native_min_cosine=0.999979104290）。
- 官方高精度参考对照（仅记录，不作为量化源门限）：冷原生最小余弦 0.992306332520、MRL 逐维 {"128": 0.9956252381457041, "256": 0.9934795389671183, "512": 0.992573819938612, "768": 0.9923063325201056}；热原生最小余弦 0.992306332520。
- /tokenize 43/43、/detokenize 101/101 逐项一致；77-token 超长拒绝：HTTP 400，结果 PASS。

#### 原生 768 维（同源 CPU FP32 反量化参考，冷启动）

| case | 输入 | 预期（门限/tokens/维） | 实际 HTTP | 实际 tokens | 实际维 | 有限 | L2 范数 | 余弦 | 最大绝对差 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | cos>=0.995, tokens=4, dim=768 | 200 | 4 | 768 | True | 1.000000001 | 0.999994840621 | 0.000433771 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | cos>=0.995, tokens=12, dim=768 | 200 | 12 | 768 | True | 0.999999999 | 0.999979104290 | 0.000788590 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | cos>=0.995, tokens=8, dim=768 | 200 | 8 | 768 | True | 1.000000002 | 0.999996177252 | 0.000330938 | PASS |
| text-code | def add(a, b):\n    return a + b\n | cos>=0.995, tokens=16, dim=768 | 200 | 16 | 768 | True | 1.000000002 | 0.999991498852 | 0.000457434 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | cos>=0.995, tokens=22, dim=768 | 200 | 22 | 768 | True | 1.000000003 | 0.999994020088 | 0.000369828 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | cos>=0.995, tokens=16, dim=768 | 200 | 16 | 768 | True | 1.000000000 | 0.999996921407 | 0.000310104 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | cos>=0.995, tokens=18, dim=768 | 200 | 18 | 768 | True | 0.999999992 | 0.999993339279 | 0.000418939 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | cos>=0.995, tokens=53, dim=768 | 200 | 53 | 768 | True | 0.999999990 | 0.999994631822 | 0.000530988 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | cos>=0.995, tokens=64, dim=768 | 200 | 64 | 768 | True | 1.000000004 | 0.999992757067 | 0.000459922 | PASS |

#### MRL 128/256/512/768（同源 CPU FP32 反量化参考，冷启动，36 项）

| case | 输入 | dim | 预期 cos 门限 | 实际 HTTP | 实际维 | 有限 | L2 范数 | 余弦 | 最大绝对差 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | 128 | 0.995 | 200 | 128 | True | 1.000000013 | 0.999997235179 | 0.000552945 | PASS |
| text-en-short | hello world | 256 | 0.995 | 200 | 256 | True | 0.999999997 | 0.999995952899 | 0.000602566 | PASS |
| text-en-short | hello world | 512 | 0.995 | 200 | 512 | True | 1.000000004 | 0.999995199664 | 0.000490138 | PASS |
| text-en-short | hello world | 768 | 0.995 | 200 | 768 | True | 1.000000001 | 0.999994840621 | 0.000433771 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 128 | 0.995 | 200 | 128 | True | 0.999999991 | 0.999986805818 | 0.001302332 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 256 | 0.995 | 200 | 256 | True | 1.000000011 | 0.999983561317 | 0.001115106 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 512 | 0.995 | 200 | 512 | True | 1.000000002 | 0.999980005887 | 0.000892276 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 768 | 0.995 | 200 | 768 | True | 0.999999999 | 0.999979104290 | 0.000788590 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 128 | 0.995 | 200 | 128 | True | 1.000000001 | 0.999998224069 | 0.000447610 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 256 | 0.995 | 200 | 256 | True | 1.000000006 | 0.999997247522 | 0.000464956 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 512 | 0.995 | 200 | 512 | True | 0.999999995 | 0.999996515087 | 0.000374883 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 768 | 0.995 | 200 | 768 | True | 1.000000002 | 0.999996177252 | 0.000330938 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 128 | 0.995 | 200 | 128 | True | 0.999999991 | 0.999994919082 | 0.000761569 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 256 | 0.995 | 200 | 256 | True | 0.999999992 | 0.999992626909 | 0.000622865 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 512 | 0.995 | 200 | 512 | True | 0.999999999 | 0.999991999493 | 0.000519384 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 768 | 0.995 | 200 | 768 | True | 1.000000002 | 0.999991498852 | 0.000457434 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 128 | 0.995 | 200 | 128 | True | 0.999999988 | 0.999995654653 | 0.000616893 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 256 | 0.995 | 200 | 256 | True | 0.999999989 | 0.999994990958 | 0.000591487 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 512 | 0.995 | 200 | 512 | True | 1.000000010 | 0.999994222264 | 0.000434667 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 768 | 0.995 | 200 | 768 | True | 1.000000003 | 0.999994020088 | 0.000369828 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 128 | 0.995 | 200 | 128 | True | 1.000000011 | 0.999998036420 | 0.000547715 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 256 | 0.995 | 200 | 256 | True | 0.999999999 | 0.999997147739 | 0.000457721 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 512 | 0.995 | 200 | 512 | True | 0.999999993 | 0.999996831519 | 0.000360234 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 768 | 0.995 | 200 | 768 | True | 1.000000000 | 0.999996921407 | 0.000310104 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 128 | 0.995 | 200 | 128 | True | 0.999999982 | 0.999996817357 | 0.000590473 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 256 | 0.995 | 200 | 256 | True | 1.000000001 | 0.999994889794 | 0.000594266 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 512 | 0.995 | 200 | 512 | True | 0.999999998 | 0.999993813946 | 0.000475328 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 768 | 0.995 | 200 | 768 | True | 0.999999992 | 0.999993339279 | 0.000418939 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 128 | 0.995 | 200 | 128 | True | 0.999999989 | 0.999997349525 | 0.000545592 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 256 | 0.995 | 200 | 256 | True | 0.999999999 | 0.999995383207 | 0.000750005 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 512 | 0.995 | 200 | 512 | True | 0.999999999 | 0.999995031835 | 0.000601388 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 768 | 0.995 | 200 | 768 | True | 0.999999990 | 0.999994631822 | 0.000530988 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 128 | 0.995 | 200 | 128 | True | 1.000000019 | 0.999995606906 | 0.000768747 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 256 | 0.995 | 200 | 256 | True | 0.999999987 | 0.999993354900 | 0.000647077 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 512 | 0.995 | 200 | 512 | True | 0.999999989 | 0.999992987024 | 0.000519816 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 768 | 0.995 | 200 | 768 | True | 1.000000004 | 0.999992757067 | 0.000459922 | PASS |

#### 官方高精度参考对照记录（冷启动，量化源仅记录实际偏差，不要求官方 >=0.999）

| case | 输入 | 官方原生余弦 | 官方原生最大绝对差 | 官方 MRL128 | 官方 MRL256 | 官方 MRL512 | 官方 MRL768 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | 0.998626283697 | 0.008896567 | 0.999135726757 | 0.998805606446 | 0.998688660123 | 0.998626283697 |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 0.992306332520 | 0.014459457 | 0.995625238146 | 0.993479538967 | 0.992573819939 | 0.992306332520 |
| text-zh-basic | 北京今天的天气怎么样？ | 0.999010572409 | 0.005521994 | 0.999465062212 | 0.999231347643 | 0.999026293263 | 0.999010572409 |
| text-code | def add(a, b):\n    return a + b\n | 0.993809759303 | 0.012723461 | 0.996333851544 | 0.994500968337 | 0.993921655432 | 0.993809759303 |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 0.998449391230 | 0.006316147 | 0.998913559608 | 0.998670401201 | 0.998524955988 | 0.998449391230 |
| text-raw-literal | task: search result \| query: What is the capital of France? | 0.998769286172 | 0.006355576 | 0.999287530695 | 0.998822442899 | 0.998751489237 | 0.998769286172 |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 0.997499638510 | 0.008964225 | 0.998476164294 | 0.997867650588 | 0.997633768036 | 0.997499638510 |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 0.998211160903 | 0.006177095 | 0.998933988498 | 0.998667448551 | 0.998316697163 | 0.998211160903 |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 0.997107619577 | 0.008787896 | 0.998058080213 | 0.997543526315 | 0.997297813103 | 0.997107619577 |

#### 执行分布、负载、内存与 ANE 归属

- 执行分布：`ghost-ane-embed: compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000`（主干 Neural Engine 权重 1.000000，CPU 承载嵌入表查表/输入准备，不冒充纯 CPU 为 ANE）。
- 60 次真实 /v1/embeddings 负载（128/256/512/768 与默认维轮转）：all_http_200=True，总耗时 257.4 ms，均值 4.290 ms，p50 4.256 ms，p95 4.581 ms，max 4.672 ms；240 tokens，墙钟 0.431 s，有效吞吐 139.05 req/s / 556.21 prompt-tokens/s；峰值 RSS 625504 KiB、峰值物理足迹 85169 KiB（libproc proc_pid_rusage(RUSAGE_INFO_V0).ri_resident_size (ps unavailable)）。
- 运行期 H1xANELoadBalancer 原始快照：t16b-gguf-k-quant.q5_k_m.ane-ioreg-during.txt；service pid 26811 归属命中 True："IOUserClientCreator" = "pid 26811, ghost-ane-embed"。硬件节点：t16b-gguf-k-quant.ane-ioreg-H11ANEIn.txt。
- 服务收尾：冷退出码 0（clean=True）；热退出码 0（clean=True）。

---

### Q6_K（q6_k-gguf）

- 源：/Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q6_K.gguf；实际档位：source_dtype=q6_k-gguf、requested_quant=original、effective_profile=fp16、profile=fp16、compute_units=cpuAndNeuralEngine、function=embed_64、bucket=64 tokens、output_dimensions=768、MRL=[128, 256, 512, 768]、modalities=["text"]。
- 权重转换路线：weight_conversion=q6_k-gguf-to-coreml-fp16+bf16-embedding-table；report=t16b-gguf-k-quant.q6_k.conversion-report.json，缓存条目 /Volumes/外挂/cache/t16b-evidence-cache/q6_k/coreml/b76378d697165403365154233b39bb854e4ec3f78e6ab76ad6347f8615d5ee88，manifest=t16b-gguf-k-quant.q6_k.manifest.json，cache_key=b76378d697165403365154233b39bb854e4ec3f78e6ab76ad6347f8615d5ee88。
- 转换报告图权重：weights={tensors:412, elements:136784920, f32:194, f16:1, bf16:0, q8_0:0, q2_k:0, q3_k:0, q4_k:0, q5_k:0, q6_k:217, overflow:0, nonfinite:0, max_abs:87.5}；嵌入表源 dtype=Q6_K -> bfloat16（268435456 字节，非有限 0）。

| 阶段 | 就绪耗时 ms | /health 503 loading 采样 | 缓存决策 | compile_calls | compile_ms | load_ms | cache total_ms | 转换决策 | conversion_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 冷启动（转换+编译+加载） | 26718.3 | 988 | miss / compile | 1 | 443.460 | 10117.502 | 26009.336 | generated / calls=1 | 1437.236 |
| 热缓存命中 | 14207.3 | 513 | hit / load | 0 | 0.000 | 85.463 | 13567.046 | cache-hit / calls=0 | 0.000 |

- 冷/热日志原文：t16b-gguf-k-quant.q6_k.cold.log / t16b-gguf-k-quant.q6_k.warm.log；冷启动日志转换行：`ghost-ane-embed: gemma gguf conversion decision=generated calls=1 conversion_ms=1437.236 report=/Volumes/外挂/cache/t16b-evidence-cache/q6_k/coreml/b76378d697165403365154233b39bb854e4ec3f78e6ab76ad6347f8615d5ee88/conversion_report.json source_dtype=q6_k-gguf source_gguf_sha256=1f1aaf23cb3b5a9723ade5e2bf034dd33681729995f36c52b56e6b54c07f6fce weight_tensors=412 weight_elements=136784920 overflow=0 nonfinite=0 max_abs=87.5 ops=4784 blobs=401 model_bytes=585647 weight_bytes=273791616`；热启动 manifest 字节未变（True），冷/热首个向量最大绝对差 0.000000000。
- 同源 CPU FP32 反量化参考（门限 0.995）：冷 9/9 原生 + 36/36 MRL PASS（native_min_cosine=0.999985593217，MRL 逐维最小 {"128": 0.9999926943870958, "256": 0.9999885522851508, "512": 0.9999868086485857, "768": 0.9999855932168948}）；热 9/9 + 36/36 PASS（native_min_cosine=0.999985593217）。
- 官方高精度参考对照（仅记录，不作为量化源门限）：冷原生最小余弦 0.997441791227、MRL 逐维 {"128": 0.9982267787827159, "256": 0.997603602220403, "512": 0.9974870589606704, "768": 0.9974417912265856}；热原生最小余弦 0.997441791227。
- /tokenize 43/43、/detokenize 101/101 逐项一致；77-token 超长拒绝：HTTP 400，结果 PASS。

#### 原生 768 维（同源 CPU FP32 反量化参考，冷启动）

| case | 输入 | 预期（门限/tokens/维） | 实际 HTTP | 实际 tokens | 实际维 | 有限 | L2 范数 | 余弦 | 最大绝对差 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | cos>=0.995, tokens=4, dim=768 | 200 | 4 | 768 | True | 0.999999998 | 0.999994871195 | 0.000395997 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | cos>=0.995, tokens=12, dim=768 | 200 | 12 | 768 | True | 0.999999999 | 0.999985593217 | 0.000618512 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | cos>=0.995, tokens=8, dim=768 | 200 | 8 | 768 | True | 1.000000006 | 0.999996280684 | 0.000326589 | PASS |
| text-code | def add(a, b):\n    return a + b\n | cos>=0.995, tokens=16, dim=768 | 200 | 16 | 768 | True | 1.000000000 | 0.999991386659 | 0.000508968 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | cos>=0.995, tokens=22, dim=768 | 200 | 22 | 768 | True | 1.000000003 | 0.999993588339 | 0.000476530 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | cos>=0.995, tokens=16, dim=768 | 200 | 16 | 768 | True | 0.999999996 | 0.999997040402 | 0.000291852 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | cos>=0.995, tokens=18, dim=768 | 200 | 18 | 768 | True | 1.000000004 | 0.999992710749 | 0.000510506 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | cos>=0.995, tokens=53, dim=768 | 200 | 53 | 768 | True | 0.999999996 | 0.999994309100 | 0.000397533 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | cos>=0.995, tokens=64, dim=768 | 200 | 64 | 768 | True | 0.999999997 | 0.999995809123 | 0.000334075 | PASS |

#### MRL 128/256/512/768（同源 CPU FP32 反量化参考，冷启动，36 项）

| case | 输入 | dim | 预期 cos 门限 | 实际 HTTP | 实际维 | 有限 | L2 范数 | 余弦 | 最大绝对差 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | 128 | 0.995 | 200 | 128 | True | 1.000000003 | 0.999996799921 | 0.000634790 | PASS |
| text-en-short | hello world | 256 | 0.995 | 200 | 256 | True | 0.999999979 | 0.999995896963 | 0.000549223 | PASS |
| text-en-short | hello world | 512 | 0.995 | 200 | 512 | True | 1.000000002 | 0.999995236267 | 0.000446565 | PASS |
| text-en-short | hello world | 768 | 0.995 | 200 | 768 | True | 0.999999998 | 0.999994871195 | 0.000395997 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 128 | 0.995 | 200 | 128 | True | 0.999999999 | 0.999992694387 | 0.000879593 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 256 | 0.995 | 200 | 256 | True | 1.000000009 | 0.999988552285 | 0.000857033 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 512 | 0.995 | 200 | 512 | True | 1.000000007 | 0.999986808649 | 0.000697836 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 768 | 0.995 | 200 | 768 | True | 0.999999999 | 0.999985593217 | 0.000618512 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 128 | 0.995 | 200 | 128 | True | 1.000000016 | 0.999997821580 | 0.000524696 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 256 | 0.995 | 200 | 256 | True | 0.999999995 | 0.999997039451 | 0.000456586 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 512 | 0.995 | 200 | 512 | True | 0.999999996 | 0.999996421416 | 0.000370450 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 768 | 0.995 | 200 | 768 | True | 1.000000006 | 0.999996280684 | 0.000326589 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 128 | 0.995 | 200 | 128 | True | 0.999999995 | 0.999994987570 | 0.000855774 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 256 | 0.995 | 200 | 256 | True | 0.999999990 | 0.999992996655 | 0.000732787 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 512 | 0.995 | 200 | 512 | True | 0.999999996 | 0.999992011863 | 0.000580456 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 768 | 0.995 | 200 | 768 | True | 1.000000000 | 0.999991386659 | 0.000508968 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 128 | 0.995 | 200 | 128 | True | 0.999999984 | 0.999995663004 | 0.000736058 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 256 | 0.995 | 200 | 256 | True | 0.999999992 | 0.999994567771 | 0.000583820 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 512 | 0.995 | 200 | 512 | True | 0.999999994 | 0.999993977890 | 0.000538955 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 768 | 0.995 | 200 | 768 | True | 1.000000003 | 0.999993588339 | 0.000476530 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 128 | 0.995 | 200 | 128 | True | 0.999999987 | 0.999998185853 | 0.000480570 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 256 | 0.995 | 200 | 256 | True | 1.000000002 | 0.999997451891 | 0.000410236 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 512 | 0.995 | 200 | 512 | True | 0.999999997 | 0.999997329843 | 0.000317745 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 768 | 0.995 | 200 | 768 | True | 0.999999996 | 0.999997040402 | 0.000291852 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 128 | 0.995 | 200 | 128 | True | 0.999999984 | 0.999996041094 | 0.000847094 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 256 | 0.995 | 200 | 256 | True | 1.000000012 | 0.999994221282 | 0.000726864 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 512 | 0.995 | 200 | 512 | True | 0.999999997 | 0.999992924885 | 0.000580141 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 768 | 0.995 | 200 | 768 | True | 1.000000004 | 0.999992710749 | 0.000510506 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 128 | 0.995 | 200 | 128 | True | 0.999999993 | 0.999996184801 | 0.000675775 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 256 | 0.995 | 200 | 256 | True | 0.999999999 | 0.999995140384 | 0.000555024 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 512 | 0.995 | 200 | 512 | True | 1.000000005 | 0.999994620578 | 0.000445433 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 768 | 0.995 | 200 | 768 | True | 0.999999996 | 0.999994309100 | 0.000397533 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 128 | 0.995 | 200 | 128 | True | 0.999999992 | 0.999997787958 | 0.000497121 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 256 | 0.995 | 200 | 256 | True | 1.000000006 | 0.999996357563 | 0.000470918 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 512 | 0.995 | 200 | 512 | True | 1.000000008 | 0.999995897636 | 0.000376832 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 768 | 0.995 | 200 | 768 | True | 0.999999997 | 0.999995809123 | 0.000334075 | PASS |

#### 官方高精度参考对照记录（冷启动，量化源仅记录实际偏差，不要求官方 >=0.999）

| case | 输入 | 官方原生余弦 | 官方原生最大绝对差 | 官方 MRL128 | 官方 MRL256 | 官方 MRL512 | 官方 MRL768 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | 0.999585511955 | 0.003484542 | 0.999764679582 | 0.999654321482 | 0.999587294028 | 0.999585511955 |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 0.997441791227 | 0.009468600 | 0.998226778783 | 0.997603602220 | 0.997487058961 | 0.997441791227 |
| text-zh-basic | 北京今天的天气怎么样？ | 0.999587000242 | 0.003411343 | 0.999765079252 | 0.999654475498 | 0.999606915867 | 0.999587000242 |
| text-code | def add(a, b):\n    return a + b\n | 0.998141967388 | 0.006702119 | 0.999113007382 | 0.998609505913 | 0.998254214835 | 0.998141967388 |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 0.999414643241 | 0.003975958 | 0.999531195272 | 0.999434337102 | 0.999420631269 | 0.999414643241 |
| text-raw-literal | task: search result \| query: What is the capital of France? | 0.999536074938 | 0.004417479 | 0.999666326762 | 0.999565417928 | 0.999510691961 | 0.999536074938 |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 0.999207846878 | 0.004755619 | 0.999520373355 | 0.999273748676 | 0.999258483610 | 0.999207846878 |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 0.999387233895 | 0.004005419 | 0.999669913611 | 0.999536289981 | 0.999435923114 | 0.999387233895 |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 0.999159269719 | 0.005438831 | 0.999475855814 | 0.999296799322 | 0.999181205668 | 0.999159269719 |

#### 执行分布、负载、内存与 ANE 归属

- 执行分布：`ghost-ane-embed: compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000`（主干 Neural Engine 权重 1.000000，CPU 承载嵌入表查表/输入准备，不冒充纯 CPU 为 ANE）。
- 60 次真实 /v1/embeddings 负载（128/256/512/768 与默认维轮转）：all_http_200=True，总耗时 263.1 ms，均值 4.385 ms，p50 4.323 ms，p95 4.752 ms，max 5.284 ms；240 tokens，墙钟 0.459 s，有效吞吐 130.59 req/s / 522.34 prompt-tokens/s；峰值 RSS 644768 KiB、峰值物理足迹 113985 KiB（libproc proc_pid_rusage(RUSAGE_INFO_V0).ri_resident_size (ps unavailable)）。
- 运行期 H1xANELoadBalancer 原始快照：t16b-gguf-k-quant.q6_k.ane-ioreg-during.txt；service pid 28169 归属命中 True："IOUserClientCreator" = "pid 28169, ghost-ane-embed"。硬件节点：t16b-gguf-k-quant.ane-ioreg-H11ANEIn.txt。
- 服务收尾：冷退出码 0（clean=True）；热退出码 0（clean=True）。

---

### Q3_K_M（q3_k-gguf）

- 源：/Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q3_K_M.gguf；实际档位：source_dtype=q3_k-gguf、requested_quant=original、effective_profile=fp16、profile=fp16、compute_units=cpuAndNeuralEngine、function=embed_64、bucket=64 tokens、output_dimensions=768、MRL=[128, 256, 512, 768]、modalities=["text"]。
- 权重转换路线：weight_conversion=q3_k-gguf-to-coreml-fp16+bf16-embedding-table；report=t16b-gguf-k-quant.q3_k_m.conversion-report.json，缓存条目 /Volumes/外挂/cache/t16b-evidence-cache/q3_k_m/coreml/06ce8ae6d642419e28ff9e5f74ba1460a77bef443e5ba95db3fea1a9fcc77485，manifest=t16b-gguf-k-quant.q3_k_m.manifest.json，cache_key=06ce8ae6d642419e28ff9e5f74ba1460a77bef443e5ba95db3fea1a9fcc77485。
- 转换报告图权重：weights={tensors:412, elements:136784920, f32:194, f16:1, bf16:0, q8_0:0, q2_k:0, q3_k:144, q4_k:69, q5_k:3, q6_k:1, overflow:0, nonfinite:0, max_abs:87.5}；嵌入表源 dtype=Q3_K -> bfloat16（268435456 字节，非有限 0）。

| 阶段 | 就绪耗时 ms | /health 503 loading 采样 | 缓存决策 | compile_calls | compile_ms | load_ms | cache total_ms | 转换决策 | conversion_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 冷启动（转换+编译+加载） | 37099.8 | 1344 | miss / compile | 1 | 459.060 | 13117.717 | 36430.376 | generated / calls=1 | 1504.279 |
| 热缓存命中 | 1909.9 | 53 | hit / load | 0 | 0.000 | 80.577 | 1203.935 | cache-hit / calls=0 | 0.000 |

- 冷/热日志原文：t16b-gguf-k-quant.q3_k_m.cold.log / t16b-gguf-k-quant.q3_k_m.warm.log；冷启动日志转换行：`ghost-ane-embed: gemma gguf conversion decision=generated calls=1 conversion_ms=1504.279 report=/Volumes/外挂/cache/t16b-evidence-cache/q3_k_m/coreml/06ce8ae6d642419e28ff9e5f74ba1460a77bef443e5ba95db3fea1a9fcc77485/conversion_report.json source_dtype=q3_k-gguf source_gguf_sha256=68654c7b12a2f62b87f7a5bda334172c8c29c3e4a1f9f21c63726a591d26e518 weight_tensors=412 weight_elements=136784920 overflow=0 nonfinite=0 max_abs=87.5 ops=4784 blobs=401 model_bytes=585647 weight_bytes=273791616`；热启动 manifest 字节未变（True），冷/热首个向量最大绝对差 0.000000000。
- 同源 CPU FP32 反量化参考（门限 0.995）：冷 9/9 原生 + 36/36 MRL PASS（native_min_cosine=0.999974519940，MRL 逐维最小 {"128": 0.9999878157452886, "256": 0.9999772264295926, "512": 0.9999762194319913, "768": 0.9999745199403721}）；热 9/9 + 36/36 PASS（native_min_cosine=0.999974519940）。
- 官方高精度参考对照（仅记录，不作为量化源门限）：冷原生最小余弦 0.945894660549、MRL 逐维 {"128": 0.9693544934081573, "256": 0.948410544548923, "512": 0.948255676041609, "768": 0.9458946605486982}；热原生最小余弦 0.945894660549。
- /tokenize 43/43、/detokenize 101/101 逐项一致；77-token 超长拒绝：HTTP 400，结果 PASS。

#### 原生 768 维（同源 CPU FP32 反量化参考，冷启动）

| case | 输入 | 预期（门限/tokens/维） | 实际 HTTP | 实际 tokens | 实际维 | 有限 | L2 范数 | 余弦 | 最大绝对差 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | cos>=0.995, tokens=4, dim=768 | 200 | 4 | 768 | True | 1.000000003 | 0.999992427788 | 0.000622153 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | cos>=0.995, tokens=12, dim=768 | 200 | 12 | 768 | True | 1.000000010 | 0.999974519940 | 0.000869978 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | cos>=0.995, tokens=8, dim=768 | 200 | 8 | 768 | True | 0.999999991 | 0.999996348847 | 0.000333406 | PASS |
| text-code | def add(a, b):\n    return a + b\n | cos>=0.995, tokens=16, dim=768 | 200 | 16 | 768 | True | 0.999999993 | 0.999990204174 | 0.000594184 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | cos>=0.995, tokens=22, dim=768 | 200 | 22 | 768 | True | 1.000000003 | 0.999993129764 | 0.000403781 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | cos>=0.995, tokens=16, dim=768 | 200 | 16 | 768 | True | 0.999999994 | 0.999997171869 | 0.000349544 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | cos>=0.995, tokens=18, dim=768 | 200 | 18 | 768 | True | 1.000000004 | 0.999993171772 | 0.000478677 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | cos>=0.995, tokens=53, dim=768 | 200 | 53 | 768 | True | 1.000000003 | 0.999995785071 | 0.000377350 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | cos>=0.995, tokens=64, dim=768 | 200 | 64 | 768 | True | 1.000000002 | 0.999995224565 | 0.000379032 | PASS |

#### MRL 128/256/512/768（同源 CPU FP32 反量化参考，冷启动，36 项）

| case | 输入 | dim | 预期 cos 门限 | 实际 HTTP | 实际维 | 有限 | L2 范数 | 余弦 | 最大绝对差 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | 128 | 0.995 | 200 | 128 | True | 0.999999981 | 0.999996008357 | 0.000905067 | PASS |
| text-en-short | hello world | 256 | 0.995 | 200 | 256 | True | 1.000000015 | 0.999993689931 | 0.000840809 | PASS |
| text-en-short | hello world | 512 | 0.995 | 200 | 512 | True | 1.000000005 | 0.999992728274 | 0.000698272 | PASS |
| text-en-short | hello world | 768 | 0.995 | 200 | 768 | True | 1.000000003 | 0.999992427788 | 0.000622153 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 128 | 0.995 | 200 | 128 | True | 1.000000014 | 0.999987815745 | 0.001472108 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 256 | 0.995 | 200 | 256 | True | 1.000000010 | 0.999977226430 | 0.001242802 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 512 | 0.995 | 200 | 512 | True | 0.999999997 | 0.999976219432 | 0.000992239 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 768 | 0.995 | 200 | 768 | True | 1.000000010 | 0.999974519940 | 0.000869978 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 128 | 0.995 | 200 | 128 | True | 0.999999993 | 0.999998103956 | 0.000459291 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 256 | 0.995 | 200 | 256 | True | 1.000000006 | 0.999997169494 | 0.000405133 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 512 | 0.995 | 200 | 512 | True | 0.999999995 | 0.999996509151 | 0.000376377 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 768 | 0.995 | 200 | 768 | True | 0.999999991 | 0.999996348847 | 0.000333406 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 128 | 0.995 | 200 | 128 | True | 0.999999994 | 0.999993299007 | 0.001003929 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 256 | 0.995 | 200 | 256 | True | 1.000000008 | 0.999990843737 | 0.000843079 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 512 | 0.995 | 200 | 512 | True | 1.000000005 | 0.999990503763 | 0.000673687 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 768 | 0.995 | 200 | 768 | True | 0.999999993 | 0.999990204174 | 0.000594184 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 128 | 0.995 | 200 | 128 | True | 1.000000013 | 0.999995843679 | 0.000600520 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 256 | 0.995 | 200 | 256 | True | 1.000000005 | 0.999994152354 | 0.000553303 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 512 | 0.995 | 200 | 512 | True | 0.999999994 | 0.999993693990 | 0.000456307 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 768 | 0.995 | 200 | 768 | True | 1.000000003 | 0.999993129764 | 0.000403781 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 128 | 0.995 | 200 | 128 | True | 0.999999993 | 0.999998375690 | 0.000615142 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 256 | 0.995 | 200 | 256 | True | 0.999999992 | 0.999997655702 | 0.000511922 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 512 | 0.995 | 200 | 512 | True | 0.999999997 | 0.999997352562 | 0.000401337 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 768 | 0.995 | 200 | 768 | True | 0.999999994 | 0.999997171869 | 0.000349544 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 128 | 0.995 | 200 | 128 | True | 0.999999988 | 0.999996326667 | 0.000781169 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 256 | 0.995 | 200 | 256 | True | 0.999999988 | 0.999994926641 | 0.000680631 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 512 | 0.995 | 200 | 512 | True | 1.000000000 | 0.999993638065 | 0.000541437 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 768 | 0.995 | 200 | 768 | True | 1.000000004 | 0.999993171772 | 0.000478677 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 128 | 0.995 | 200 | 128 | True | 1.000000009 | 0.999996858931 | 0.000622563 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 256 | 0.995 | 200 | 256 | True | 1.000000008 | 0.999996071391 | 0.000536546 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 512 | 0.995 | 200 | 512 | True | 1.000000013 | 0.999995871043 | 0.000425678 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 768 | 0.995 | 200 | 768 | True | 1.000000003 | 0.999995785071 | 0.000377350 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 128 | 0.995 | 200 | 128 | True | 1.000000005 | 0.999997265230 | 0.000497416 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 256 | 0.995 | 200 | 256 | True | 0.999999983 | 0.999995786279 | 0.000524938 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 512 | 0.995 | 200 | 512 | True | 0.999999991 | 0.999995423340 | 0.000429707 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 768 | 0.995 | 200 | 768 | True | 1.000000002 | 0.999995224565 | 0.000379032 | PASS |

#### 官方高精度参考对照记录（冷启动，量化源仅记录实际偏差，不要求官方 >=0.999）

| case | 输入 | 官方原生余弦 | 官方原生最大绝对差 | 官方 MRL128 | 官方 MRL256 | 官方 MRL512 | 官方 MRL768 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | 0.984692645916 | 0.021476224 | 0.991437058696 | 0.987370772830 | 0.985829615453 | 0.984692645916 |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 0.945894660549 | 0.048506449 | 0.969354493408 | 0.948410544549 | 0.948255676042 | 0.945894660549 |
| text-zh-basic | 北京今天的天气怎么样？ | 0.987741779822 | 0.021517223 | 0.993482172067 | 0.990310346862 | 0.988125255034 | 0.987741779822 |
| text-code | def add(a, b):\n    return a + b\n | 0.950756917820 | 0.044083264 | 0.969702551906 | 0.959205269445 | 0.952210322779 | 0.950756917820 |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 0.979908506573 | 0.022680702 | 0.987120553884 | 0.981079865739 | 0.981252191459 | 0.979908506573 |
| text-raw-literal | task: search result \| query: What is the capital of France? | 0.989548630032 | 0.020814086 | 0.993298154339 | 0.990511180541 | 0.989815249668 | 0.989548630032 |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 0.978354051147 | 0.026527699 | 0.986610668550 | 0.982340520188 | 0.979687339336 | 0.978354051147 |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 0.982810837336 | 0.023470132 | 0.988275471355 | 0.985374438369 | 0.983385839830 | 0.982810837336 |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 0.978305219274 | 0.027316581 | 0.985817909270 | 0.983438292257 | 0.979654239518 | 0.978305219274 |

#### 执行分布、负载、内存与 ANE 归属

- 执行分布：`ghost-ane-embed: compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000`（主干 Neural Engine 权重 1.000000，CPU 承载嵌入表查表/输入准备，不冒充纯 CPU 为 ANE）。
- 60 次真实 /v1/embeddings 负载（128/256/512/768 与默认维轮转）：all_http_200=True，总耗时 255.6 ms，均值 4.260 ms，p50 4.242 ms，p95 4.476 ms，max 4.579 ms；240 tokens，墙钟 0.420 s，有效吞吐 142.69 req/s / 570.78 prompt-tokens/s；峰值 RSS 181648 KiB、峰值物理足迹 210961 KiB（libproc proc_pid_rusage(RUSAGE_INFO_V0).ri_resident_size (ps unavailable)）。
- 运行期 H1xANELoadBalancer 原始快照：t16b-gguf-k-quant.q3_k_m.ane-ioreg-during.txt；service pid 28902 归属命中 True："IOUserClientCreator" = "pid 28902, ghost-ane-embed"。硬件节点：t16b-gguf-k-quant.ane-ioreg-H11ANEIn.txt。
- 服务收尾：冷退出码 0（clean=True）；热退出码 0（clean=True）。

---

### Q2_K（q2_k-gguf）

- 源：/Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q2_K.gguf；实际档位：source_dtype=q2_k-gguf、requested_quant=original、effective_profile=fp16、profile=fp16、compute_units=cpuAndNeuralEngine、function=embed_64、bucket=64 tokens、output_dimensions=768、MRL=[128, 256, 512, 768]、modalities=["text"]。
- 权重转换路线：weight_conversion=q2_k-gguf-to-coreml-fp16+bf16-embedding-table；report=t16b-gguf-k-quant.q2_k.conversion-report.json，缓存条目 /Volumes/外挂/cache/t16b-evidence-cache/q2_k/coreml/a00e8317bfd3049afc48231951e59b028145c87332c7146f1457ac3a780d4134，manifest=t16b-gguf-k-quant.q2_k.manifest.json，cache_key=a00e8317bfd3049afc48231951e59b028145c87332c7146f1457ac3a780d4134。
- 转换报告图权重：weights={tensors:412, elements:136784920, f32:194, f16:1, bf16:0, q8_0:0, q2_k:144, q3_k:72, q4_k:0, q5_k:0, q6_k:1, overflow:0, nonfinite:0, max_abs:87.5}；嵌入表源 dtype=Q2_K -> bfloat16（268435456 字节，非有限 0）。

| 阶段 | 就绪耗时 ms | /health 503 loading 采样 | 缓存决策 | compile_calls | compile_ms | load_ms | cache total_ms | 转换决策 | conversion_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 冷启动（转换+编译+加载） | 26896.2 | 996 | miss / compile | 1 | 505.272 | 10658.428 | 26298.517 | generated / calls=1 | 1414.663 |
| 热缓存命中 | 1759.2 | 51 | hit / load | 0 | 0.000 | 73.180 | 1163.261 | cache-hit / calls=0 | 0.000 |

- 冷/热日志原文：t16b-gguf-k-quant.q2_k.cold.log / t16b-gguf-k-quant.q2_k.warm.log；冷启动日志转换行：`ghost-ane-embed: gemma gguf conversion decision=generated calls=1 conversion_ms=1414.663 report=/Volumes/外挂/cache/t16b-evidence-cache/q2_k/coreml/a00e8317bfd3049afc48231951e59b028145c87332c7146f1457ac3a780d4134/conversion_report.json source_dtype=q2_k-gguf source_gguf_sha256=3ca6bcb655592ba93a237d501d1de7dbdbc0baeeb34eaa2607a4b3ddba70f764 weight_tensors=412 weight_elements=136784920 overflow=0 nonfinite=0 max_abs=87.5 ops=4784 blobs=401 model_bytes=585647 weight_bytes=273791616`；热启动 manifest 字节未变（True），冷/热首个向量最大绝对差 0.000000000。
- 同源 CPU FP32 反量化参考（门限 0.995）：冷 9/9 原生 + 36/36 MRL PASS（native_min_cosine=0.999969026413，MRL 逐维最小 {"128": 0.999980886619014, "256": 0.9999712123586725, "512": 0.9999688297770173, "768": 0.9999690264133302}）；热 9/9 + 36/36 PASS（native_min_cosine=0.999969026413）。
- 官方高精度参考对照（仅记录，不作为量化源门限）：冷原生最小余弦 0.872951970549、MRL 逐维 {"128": 0.9015750658223262, "256": 0.8797354144387847, "512": 0.8756432449058145, "768": 0.8729519705494981}；热原生最小余弦 0.872951970549。
- /tokenize 43/43、/detokenize 101/101 逐项一致；77-token 超长拒绝：HTTP 400，结果 PASS。

#### 原生 768 维（同源 CPU FP32 反量化参考，冷启动）

| case | 输入 | 预期（门限/tokens/维） | 实际 HTTP | 实际 tokens | 实际维 | 有限 | L2 范数 | 余弦 | 最大绝对差 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | cos>=0.995, tokens=4, dim=768 | 200 | 4 | 768 | True | 1.000000006 | 0.999995519544 | 0.000426514 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | cos>=0.995, tokens=12, dim=768 | 200 | 12 | 768 | True | 0.999999999 | 0.999987117108 | 0.000838394 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | cos>=0.995, tokens=8, dim=768 | 200 | 8 | 768 | True | 1.000000003 | 0.999994236168 | 0.000443323 | PASS |
| text-code | def add(a, b):\n    return a + b\n | cos>=0.995, tokens=16, dim=768 | 200 | 16 | 768 | True | 1.000000006 | 0.999969026413 | 0.001029749 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | cos>=0.995, tokens=22, dim=768 | 200 | 22 | 768 | True | 1.000000003 | 0.999993057080 | 0.000401388 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | cos>=0.995, tokens=16, dim=768 | 200 | 16 | 768 | True | 1.000000005 | 0.999996447468 | 0.000299273 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | cos>=0.995, tokens=18, dim=768 | 200 | 18 | 768 | True | 0.999999996 | 0.999991549569 | 0.000457037 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | cos>=0.995, tokens=53, dim=768 | 200 | 53 | 768 | True | 1.000000000 | 0.999993487944 | 0.000395886 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | cos>=0.995, tokens=64, dim=768 | 200 | 64 | 768 | True | 1.000000001 | 0.999992396065 | 0.000540915 | PASS |

#### MRL 128/256/512/768（同源 CPU FP32 反量化参考，冷启动，36 项）

| case | 输入 | dim | 预期 cos 门限 | 实际 HTTP | 实际维 | 有限 | L2 范数 | 余弦 | 最大绝对差 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | 128 | 0.995 | 200 | 128 | True | 0.999999982 | 0.999997600435 | 0.000462148 | PASS |
| text-en-short | hello world | 256 | 0.995 | 200 | 256 | True | 1.000000011 | 0.999996324211 | 0.000583116 | PASS |
| text-en-short | hello world | 512 | 0.995 | 200 | 512 | True | 1.000000001 | 0.999995838844 | 0.000479665 | PASS |
| text-en-short | hello world | 768 | 0.995 | 200 | 768 | True | 1.000000006 | 0.999995519544 | 0.000426514 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 128 | 0.995 | 200 | 128 | True | 1.000000017 | 0.999991436851 | 0.001428245 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 256 | 0.995 | 200 | 256 | True | 0.999999998 | 0.999987881782 | 0.001200165 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 512 | 0.995 | 200 | 512 | True | 1.000000005 | 0.999987494519 | 0.000958375 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 768 | 0.995 | 200 | 768 | True | 0.999999999 | 0.999987117108 | 0.000838394 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 128 | 0.995 | 200 | 128 | True | 0.999999984 | 0.999996654697 | 0.000657298 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 256 | 0.995 | 200 | 256 | True | 1.000000002 | 0.999994577028 | 0.000623170 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 512 | 0.995 | 200 | 512 | True | 1.000000002 | 0.999994205612 | 0.000504326 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 768 | 0.995 | 200 | 768 | True | 1.000000003 | 0.999994236168 | 0.000443323 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 128 | 0.995 | 200 | 128 | True | 1.000000007 | 0.999980886619 | 0.001579308 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 256 | 0.995 | 200 | 256 | True | 1.000000004 | 0.999971212359 | 0.001380151 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 512 | 0.995 | 200 | 512 | True | 1.000000006 | 0.999968829777 | 0.001176931 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 768 | 0.995 | 200 | 768 | True | 1.000000006 | 0.999969026413 | 0.001029749 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 128 | 0.995 | 200 | 128 | True | 1.000000001 | 0.999996246770 | 0.000631398 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 256 | 0.995 | 200 | 256 | True | 0.999999995 | 0.999994588638 | 0.000531591 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 512 | 0.995 | 200 | 512 | True | 1.000000004 | 0.999993472418 | 0.000456622 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 768 | 0.995 | 200 | 768 | True | 1.000000003 | 0.999993057080 | 0.000401388 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 128 | 0.995 | 200 | 128 | True | 0.999999999 | 0.999997573385 | 0.000518022 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 256 | 0.995 | 200 | 256 | True | 1.000000003 | 0.999996807750 | 0.000437656 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 512 | 0.995 | 200 | 512 | True | 1.000000002 | 0.999996529699 | 0.000343459 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 768 | 0.995 | 200 | 768 | True | 1.000000005 | 0.999996447468 | 0.000299273 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 128 | 0.995 | 200 | 128 | True | 0.999999993 | 0.999995801154 | 0.000632472 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 256 | 0.995 | 200 | 256 | True | 1.000000004 | 0.999993753670 | 0.000551254 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 512 | 0.995 | 200 | 512 | True | 0.999999995 | 0.999992455170 | 0.000517406 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 768 | 0.995 | 200 | 768 | True | 0.999999996 | 0.999991549569 | 0.000457037 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 128 | 0.995 | 200 | 128 | True | 1.000000016 | 0.999995850220 | 0.000645937 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 256 | 0.995 | 200 | 256 | True | 0.999999984 | 0.999994600842 | 0.000564116 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 512 | 0.995 | 200 | 512 | True | 1.000000001 | 0.999993850724 | 0.000449067 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 768 | 0.995 | 200 | 768 | True | 1.000000000 | 0.999993487944 | 0.000395886 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 128 | 0.995 | 200 | 128 | True | 0.999999986 | 0.999995274196 | 0.000837291 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 256 | 0.995 | 200 | 256 | True | 1.000000003 | 0.999992571202 | 0.000773023 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 512 | 0.995 | 200 | 512 | True | 1.000000003 | 0.999992502428 | 0.000611073 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 768 | 0.995 | 200 | 768 | True | 1.000000001 | 0.999992396065 | 0.000540915 | PASS |

#### 官方高精度参考对照记录（冷启动，量化源仅记录实际偏差，不要求官方 >=0.999）

| case | 输入 | 官方原生余弦 | 官方原生最大绝对差 | 官方 MRL128 | 官方 MRL256 | 官方 MRL512 | 官方 MRL768 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | 0.943749158086 | 0.038902191 | 0.969567032068 | 0.954706831694 | 0.946570645252 | 0.943749158086 |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 0.915601318682 | 0.056224100 | 0.952393878101 | 0.926762294675 | 0.919530497528 | 0.915601318682 |
| text-zh-basic | 北京今天的天气怎么样？ | 0.942484208694 | 0.042661159 | 0.961898056513 | 0.954855902287 | 0.944703257517 | 0.942484208694 |
| text-code | def add(a, b):\n    return a + b\n | 0.872951970549 | 0.071314156 | 0.901575065822 | 0.879735414439 | 0.875643244906 | 0.872951970549 |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 0.928393453243 | 0.044982302 | 0.949018107952 | 0.937306964495 | 0.931751550951 | 0.928393453243 |
| text-raw-literal | task: search result \| query: What is the capital of France? | 0.953529261521 | 0.041558213 | 0.973551027464 | 0.962523525554 | 0.956527524729 | 0.953529261521 |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 0.904874835849 | 0.062379034 | 0.938882394211 | 0.915613023559 | 0.909411557867 | 0.904874835849 |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 0.925353368545 | 0.044385562 | 0.953894006500 | 0.931649476552 | 0.927091548836 | 0.925353368545 |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 0.920405029158 | 0.051081805 | 0.961020570159 | 0.931012172989 | 0.924391458844 | 0.920405029158 |

#### 执行分布、负载、内存与 ANE 归属

- 执行分布：`ghost-ane-embed: compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000`（主干 Neural Engine 权重 1.000000，CPU 承载嵌入表查表/输入准备，不冒充纯 CPU 为 ANE）。
- 60 次真实 /v1/embeddings 负载（128/256/512/768 与默认维轮转）：all_http_200=True，总耗时 253.8 ms，均值 4.230 ms，p50 4.221 ms，p95 4.468 ms，max 4.519 ms；240 tokens，墙钟 0.423 s，有效吞吐 141.93 req/s / 567.72 prompt-tokens/s；峰值 RSS 624064 KiB、峰值物理足迹 87009 KiB（libproc proc_pid_rusage(RUSAGE_INFO_V0).ri_resident_size (ps unavailable)）。
- 运行期 H1xANELoadBalancer 原始快照：t16b-gguf-k-quant.q2_k.ane-ioreg-during.txt；service pid 30367 归属命中 True："IOUserClientCreator" = "pid 30367, ghost-ane-embed"。硬件节点：t16b-gguf-k-quant.ane-ioreg-H11ANEIn.txt。
- 服务收尾：冷退出码 0（clean=True）；热退出码 0（clean=True）。

---

### Q4_K_M-mix-Q8_0（q4_k-gguf）

- 源：/Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q4_K_M-mix-Q8_0.gguf；实际档位：source_dtype=q4_k-gguf、requested_quant=original、effective_profile=fp16、profile=fp16、compute_units=cpuAndNeuralEngine、function=embed_64、bucket=64 tokens、output_dimensions=768、MRL=[128, 256, 512, 768]、modalities=["text"]。
- 权重转换路线：weight_conversion=q4_k-gguf-to-coreml-fp16+bf16-embedding-table；report=t16b-gguf-k-quant.q4_k_m_mix_q8_0.conversion-report.json，缓存条目 /Volumes/外挂/cache/t16b-evidence-cache/q4_k_m_mix_q8_0/coreml/4577ea6b012c4f5a8b33899ee17423fab8f7dc46de60791ada90e0095d7a0e83，manifest=t16b-gguf-k-quant.q4_k_m_mix_q8_0.manifest.json，cache_key=4577ea6b012c4f5a8b33899ee17423fab8f7dc46de60791ada90e0095d7a0e83。
- 转换报告图权重：weights={tensors:412, elements:136784920, f32:194, f16:1, bf16:0, q8_0:24, q2_k:0, q3_k:0, q4_k:180, q5_k:0, q6_k:13, overflow:0, nonfinite:0, max_abs:87.5}；嵌入表源 dtype=Q4_K -> bfloat16（268435456 字节，非有限 0）。

| 阶段 | 就绪耗时 ms | /health 503 loading 采样 | 缓存决策 | compile_calls | compile_ms | load_ms | cache total_ms | 转换决策 | conversion_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 冷启动（转换+编译+加载） | 26343.4 | 971 | miss / compile | 1 | 460.282 | 9872.131 | 25669.497 | generated / calls=1 | 1368.940 |
| 热缓存命中 | 13460.3 | 481 | hit / load | 0 | 0.000 | 11517.505 | 12677.641 | cache-hit / calls=0 | 0.000 |

- 冷/热日志原文：t16b-gguf-k-quant.q4_k_m_mix_q8_0.cold.log / t16b-gguf-k-quant.q4_k_m_mix_q8_0.warm.log；冷启动日志转换行：`ghost-ane-embed: gemma gguf conversion decision=generated calls=1 conversion_ms=1368.940 report=/Volumes/外挂/cache/t16b-evidence-cache/q4_k_m_mix_q8_0/coreml/4577ea6b012c4f5a8b33899ee17423fab8f7dc46de60791ada90e0095d7a0e83/conversion_report.json source_dtype=q4_k-gguf source_gguf_sha256=bb67008c80491fd939722ea5cf7c4709834308bcc110dd7d9dd43334170d7a72 weight_tensors=412 weight_elements=136784920 overflow=0 nonfinite=0 max_abs=87.5 ops=4784 blobs=401 model_bytes=585647 weight_bytes=273791616`；热启动 manifest 字节未变（True），冷/热首个向量最大绝对差 0.000000000。
- 同源 CPU FP32 反量化参考（门限 0.995）：冷 9/9 原生 + 36/36 MRL PASS（native_min_cosine=0.999987210950，MRL 逐维最小 {"128": 0.9999928465805795, "256": 0.9999887638199444, "512": 0.9999883768082382, "768": 0.9999872109501048}）；热 9/9 + 36/36 PASS（native_min_cosine=0.999987210950）。
- 官方高精度参考对照（仅记录，不作为量化源门限）：冷原生最小余弦 0.978471393925、MRL 逐维 {"128": 0.9867066940089799, "256": 0.98060528339012, "512": 0.9792994514569241, "768": 0.9784713939247369}；热原生最小余弦 0.978471393925。
- /tokenize 43/43、/detokenize 101/101 逐项一致；77-token 超长拒绝：HTTP 400，结果 PASS。

#### 原生 768 维（同源 CPU FP32 反量化参考，冷启动）

| case | 输入 | 预期（门限/tokens/维） | 实际 HTTP | 实际 tokens | 实际维 | 有限 | L2 范数 | 余弦 | 最大绝对差 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | cos>=0.995, tokens=4, dim=768 | 200 | 4 | 768 | True | 0.999999997 | 0.999995962038 | 0.000335139 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | cos>=0.995, tokens=12, dim=768 | 200 | 12 | 768 | True | 1.000000004 | 0.999987210950 | 0.000724584 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | cos>=0.995, tokens=8, dim=768 | 200 | 8 | 768 | True | 0.999999994 | 0.999996254514 | 0.000353554 | PASS |
| text-code | def add(a, b):\n    return a + b\n | cos>=0.995, tokens=16, dim=768 | 200 | 16 | 768 | True | 0.999999993 | 0.999991983162 | 0.000525113 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | cos>=0.995, tokens=22, dim=768 | 200 | 22 | 768 | True | 0.999999998 | 0.999995103450 | 0.000424349 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | cos>=0.995, tokens=16, dim=768 | 200 | 16 | 768 | True | 0.999999995 | 0.999997534167 | 0.000325939 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | cos>=0.995, tokens=18, dim=768 | 200 | 18 | 768 | True | 1.000000001 | 0.999991888000 | 0.000501232 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | cos>=0.995, tokens=53, dim=768 | 200 | 53 | 768 | True | 1.000000000 | 0.999995612216 | 0.000338387 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | cos>=0.995, tokens=64, dim=768 | 200 | 64 | 768 | True | 0.999999998 | 0.999995930629 | 0.000384793 | PASS |

#### MRL 128/256/512/768（同源 CPU FP32 反量化参考，冷启动，36 项）

| case | 输入 | dim | 预期 cos 门限 | 实际 HTTP | 实际维 | 有限 | L2 范数 | 余弦 | 最大绝对差 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | 128 | 0.995 | 200 | 128 | True | 1.000000007 | 0.999997732525 | 0.000499905 | PASS |
| text-en-short | hello world | 256 | 0.995 | 200 | 256 | True | 0.999999998 | 0.999996904715 | 0.000446834 | PASS |
| text-en-short | hello world | 512 | 0.995 | 200 | 512 | True | 0.999999992 | 0.999996125377 | 0.000377796 | PASS |
| text-en-short | hello world | 768 | 0.995 | 200 | 768 | True | 0.999999997 | 0.999995962038 | 0.000335139 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 128 | 0.995 | 200 | 128 | True | 0.999999989 | 0.999992846581 | 0.000907503 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 256 | 0.995 | 200 | 256 | True | 0.999999990 | 0.999988763820 | 0.001021355 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 512 | 0.995 | 200 | 512 | True | 1.000000001 | 0.999988376808 | 0.000818156 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 768 | 0.995 | 200 | 768 | True | 1.000000004 | 0.999987210950 | 0.000724584 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 128 | 0.995 | 200 | 128 | True | 0.999999992 | 0.999997791797 | 0.000525393 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 256 | 0.995 | 200 | 256 | True | 0.999999998 | 0.999997065077 | 0.000492737 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 512 | 0.995 | 200 | 512 | True | 1.000000003 | 0.999996483150 | 0.000400627 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 768 | 0.995 | 200 | 768 | True | 0.999999994 | 0.999996254514 | 0.000353554 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 128 | 0.995 | 200 | 128 | True | 1.000000001 | 0.999995565535 | 0.000855520 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 256 | 0.995 | 200 | 256 | True | 0.999999994 | 0.999993644965 | 0.000732355 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 512 | 0.995 | 200 | 512 | True | 1.000000002 | 0.999992438016 | 0.000592247 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 768 | 0.995 | 200 | 768 | True | 0.999999993 | 0.999991983162 | 0.000525113 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 128 | 0.995 | 200 | 128 | True | 0.999999998 | 0.999996714933 | 0.000757860 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 256 | 0.995 | 200 | 256 | True | 1.000000001 | 0.999995788097 | 0.000610773 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 512 | 0.995 | 200 | 512 | True | 1.000000005 | 0.999995260821 | 0.000480576 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 768 | 0.995 | 200 | 768 | True | 0.999999998 | 0.999995103450 | 0.000424349 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 128 | 0.995 | 200 | 128 | True | 1.000000002 | 0.999998607054 | 0.000445515 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 256 | 0.995 | 200 | 256 | True | 1.000000005 | 0.999997903692 | 0.000475369 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 512 | 0.995 | 200 | 512 | True | 1.000000007 | 0.999997555385 | 0.000378154 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 768 | 0.995 | 200 | 768 | True | 0.999999995 | 0.999997534167 | 0.000325939 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 128 | 0.995 | 200 | 128 | True | 0.999999985 | 0.999995119434 | 0.000778591 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 256 | 0.995 | 200 | 256 | True | 1.000000005 | 0.999993170109 | 0.000684485 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 512 | 0.995 | 200 | 512 | True | 1.000000002 | 0.999992010585 | 0.000567842 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 768 | 0.995 | 200 | 768 | True | 1.000000001 | 0.999991888000 | 0.000501232 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 128 | 0.995 | 200 | 128 | True | 1.000000006 | 0.999997702194 | 0.000562859 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 256 | 0.995 | 200 | 256 | True | 1.000000001 | 0.999996365324 | 0.000480481 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 512 | 0.995 | 200 | 512 | True | 0.999999999 | 0.999995760890 | 0.000383829 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 768 | 0.995 | 200 | 768 | True | 1.000000000 | 0.999995612216 | 0.000338387 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 128 | 0.995 | 200 | 128 | True | 1.000000009 | 0.999997468630 | 0.000681639 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 256 | 0.995 | 200 | 256 | True | 1.000000007 | 0.999996267266 | 0.000562086 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 512 | 0.995 | 200 | 512 | True | 1.000000001 | 0.999996091702 | 0.000434280 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 768 | 0.995 | 200 | 768 | True | 0.999999998 | 0.999995930629 | 0.000384793 | PASS |

#### 官方高精度参考对照记录（冷启动，量化源仅记录实际偏差，不要求官方 >=0.999）

| case | 输入 | 官方原生余弦 | 官方原生最大绝对差 | 官方 MRL128 | 官方 MRL256 | 官方 MRL512 | 官方 MRL768 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | 0.993262833425 | 0.015053678 | 0.996029899665 | 0.993884689563 | 0.993658601368 | 0.993262833425 |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 0.978471393925 | 0.026190222 | 0.986706694009 | 0.980605283390 | 0.979299451457 | 0.978471393925 |
| text-zh-basic | 北京今天的天气怎么样？ | 0.996554101472 | 0.010777535 | 0.998176560231 | 0.996968595226 | 0.996609211883 | 0.996554101472 |
| text-code | def add(a, b):\n    return a + b\n | 0.981148839221 | 0.022060886 | 0.987574216906 | 0.984075056744 | 0.981589506313 | 0.981148839221 |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 0.992659885395 | 0.019128457 | 0.995290080093 | 0.993732840894 | 0.992987338177 | 0.992659885395 |
| text-raw-literal | task: search result \| query: What is the capital of France? | 0.995701039491 | 0.011208573 | 0.997319827416 | 0.996207305143 | 0.995563544998 | 0.995701039491 |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 0.992688380538 | 0.017620373 | 0.995826464045 | 0.993289920587 | 0.993121135184 | 0.992688380538 |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 0.994123679589 | 0.016013445 | 0.996774332526 | 0.994806424879 | 0.994202029675 | 0.994123679589 |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 0.993112097370 | 0.015658570 | 0.995253663431 | 0.993722282908 | 0.993166584577 | 0.993112097370 |

#### 执行分布、负载、内存与 ANE 归属

- 执行分布：`ghost-ane-embed: compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000`（主干 Neural Engine 权重 1.000000，CPU 承载嵌入表查表/输入准备，不冒充纯 CPU 为 ANE）。
- 60 次真实 /v1/embeddings 负载（128/256/512/768 与默认维轮转）：all_http_200=True，总耗时 266.2 ms，均值 4.437 ms，p50 4.435 ms，p95 4.617 ms，max 4.806 ms；240 tokens，墙钟 0.453 s，有效吞吐 132.54 req/s / 530.15 prompt-tokens/s；峰值 RSS 639344 KiB、峰值物理足迹 110257 KiB（libproc proc_pid_rusage(RUSAGE_INFO_V0).ri_resident_size (ps unavailable)）。
- 运行期 H1xANELoadBalancer 原始快照：t16b-gguf-k-quant.q4_k_m_mix_q8_0.ane-ioreg-during.txt；service pid 30856 归属命中 True："IOUserClientCreator" = "pid 30856, ghost-ane-embed"。硬件节点：t16b-gguf-k-quant.ane-ioreg-H11ANEIn.txt。
- 服务收尾：冷退出码 0（clean=True）；热退出码 0（clean=True）。

---

## 拒绝诊断（真实 CLI；派生副本仅写 /tmp 稀疏文件并在结束时清理）

- 总拒绝场景 32 项，PASS 32，FAIL 0。Q4_K_M 运行通用布局/类型拒绝；每个 K 源逐一运行其实际张量类型的超块对齐、非有限 d、非有限 dmin（若有）、末尾超块截断拒绝。

| 源 | 场景 | 输入变异 | 预期诊断定位 | 实际退出码 | 实际诊断 | 日志 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Q4_K_M | missing-tensor | rename blk.0.proj.weight -> blk.0.pr0j.weight | missing tensor named with GGUF name and canonical slot; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q4_k_m/missing.gguf': GGUF file is missing tensor 'blk.0.proj.weight' (required for canonical 'language_model.layers.0.ple_block.per_layer_projection.weight') | t16b-gguf-k-quant.q4_k_m.reject-missing-tensor.log | PASS |
| Q4_K_M | wrong-shape | blk.0.ffn_down.weight ne[0] 2048 -> 1024 | wrong tensor shape named with actual [1024, 512] and expected [2048, 512]; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q4_k_m/shape.gguf': GGUF tensor 'blk.0.ffn_down.weight' (canonical 'language_model.layers.0.mlp.down_proj.weight') has shape [1024, 512] (canonical [512, 1024]), expected [2048, 512] (canonical [512, 2048]) in GGUF ne order | t16b-gguf-k-quant.q4_k_m.reject-wrong-shape.log | PASS |
| Q4_K_M | incompatible-type | blk.0.attn_v.weight type Q6_K(14) -> BF16(30) | unsupported graph tensor type named with actual BF16 and allowed block-quantized graph types; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q4_k_m/type.gguf': GGUF tensor 'blk.0.attn_v.weight' (canonical 'language_model.layers.0.self_attn.v_proj.weight') has type BF16; q4_k-gguf source expects Q8_0, K-quant (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K), F16 or F32 graph weights | t16b-gguf-k-quant.q4_k_m.reject-incompatible-type.log | PASS |
| Q4_K_M | unsupported-q8-1 | blk.0.attn_k.weight type Q4_K(12) -> Q8_1(9) | unsupported quantized type Q8_1 explicitly rejected naming tensor/code and supported types; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q4_k_m/q81.gguf': GGUF tensor 'blk.0.attn_k.weight' has unsupported ggml type Q8_1 (code 9); GGUF import supports F32, F16, BF16, Q8_0 and K-quant Q2_K, Q3_K, Q4_K, Q5_K, Q6_K | t16b-gguf-k-quant.q4_k_m.reject-unsupported-q8-1.log | PASS |
| Q4_K_M | unsupported-q8-k | blk.0.attn_k.weight type Q4_K(12) -> Q8_K(15) | unsupported intermediate Q8_K weight type explicitly rejected naming tensor/code and supported types; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q4_k_m/q8k.gguf': GGUF tensor 'blk.0.attn_k.weight' has unsupported ggml type Q8_K (code 15); GGUF import supports F32, F16, BF16, Q8_0 and K-quant Q2_K, Q3_K, Q4_K, Q5_K, Q6_K | t16b-gguf-k-quant.q4_k_m.reject-unsupported-q8-k.log | PASS |
| Q4_K_M | misaligned-offset | blk.0.attn_k.weight data offset + 1 | misaligned tensor data offset named with tensor and alignment rule; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q4_k_m/misaligned.gguf': GGUF tensor 'blk.0.attn_k.weight' data offset 88407041 is not aligned to 32 bytes | t16b-gguf-k-quant.q4_k_m.reject-misaligned-offset.log | PASS |
| Q4_K_M | out-of-bounds-offset | blk.0.attn_k.weight offset beyond file size | out-of-bounds tensor data offset named with tensor and file size; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q4_k_m/oob.gguf': GGUF tensor 'blk.0.attn_k.weight' data offset 181695264 is out of bounds for file size 181694752 | t16b-gguf-k-quant.q4_k_m.reject-out-of-bounds-offset.log | PASS |
| Q4_K_M | architecture-mismatch | general.architecture -> gemma-embeddingX | architecture metadata mismatch named with actual and expected architecture; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q4_k_m/arch.gguf': unsupported GGUF architecture: general.architecture='gemma-embeddingX' (expected 'gemma-embedding2') | t16b-gguf-k-quant.q4_k_m.reject-architecture-mismatch.log | PASS |
| Q4_K_M | truncated-header | first 32 bytes only | truncated GGUF header rejected; exit non-zero | 1 | failed to load tokenizer from '/tmp/ghostane-t16b-rejects-25920/q4_k_m/truncated.gguf': '/tmp/ghostane-t16b-rejects-25920/q4_k_m/truncated.gguf': unexpected end of file while reading GGUF metadata | t16b-gguf-k-quant.q4_k_m.reject-truncated-header.log | PASS |
| Q4_K_M | non-gguf | plain text file | non-GGUF file rejected with bad magic; exit non-zero | 1 | failed to load tokenizer from '/tmp/ghostane-t16b-rejects-25920/q4_k_m/not-gguf.bin': '/tmp/ghostane-t16b-rejects-25920/q4_k_m/not-gguf.bin' is not a GGUF file (bad magic) | t16b-gguf-k-quant.q4_k_m.reject-non-gguf.log | PASS |
| Q4_K_M | k-super-block-alignment | blk.0.attn_q.weight ne[0] 512 -> 128 (not multiple of 256) | Q4_K super-block alignment violation named with tensor, type and ne[0]; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q4_k_m/k-block-align.gguf': GGUF tensor 'blk.0.attn_q.weight' has Q4_K super-block alignment violation: ne[0]=128 is not a multiple of 256 | t16b-gguf-k-quant.q4_k_m.reject-k-super-block-alignment.log | PASS |
| Q4_K_M | k-nonfinite-d | sparse derived copy with blk.0.attn_q.weight block-0 d bytes at file offset 104643104 set to 0x7c00 (+inf) | non-finite Q4_K FP16 d super-scale (+inf) rejected naming tensor, type, field and block 0; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q4_k_m/k-nonfinite-d.gguf': GGUF tensor 'blk.0.attn_q.weight' non-finite Q4_K scale d at block 0 (raw fp16 0x7c00) | t16b-gguf-k-quant.q4_k_m.reject-k-nonfinite-d.log | PASS |
| Q4_K_M | k-nonfinite-dmin | sparse derived copy with blk.0.attn_q.weight block-1 dmin bytes at file offset 104643250 set to 0x7e01 (NaN) | non-finite Q4_K FP16 dmin super-scale (NaN) rejected naming tensor, type, field and block 1; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q4_k_m/k-nonfinite-dmin.gguf': GGUF tensor 'blk.0.attn_q.weight' non-finite Q4_K scale dmin at block 1 (raw fp16 0x7e01) | t16b-gguf-k-quant.q4_k_m.reject-k-nonfinite-dmin.log | PASS |
| Q4_K_M | truncated-final-super-block | sparse derived copy truncated to 181694751 bytes (final tensor blk.23.proj.weight) | tensor whose final super-block byte is truncated rejected with file bounds diagnostic; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q4_k_m/truncated-final-super-block.gguf': GGUF tensor 'blk.23.proj.weight' data range [181547296, 181694752) exceeds file size 181694751 | t16b-gguf-k-quant.q4_k_m.reject-truncated-final-super-block.log | PASS |
| Q5_K_M | k-super-block-alignment | blk.0.attn_q.weight ne[0] 512 -> 128 (not multiple of 256) | Q5_K super-block alignment violation named with tensor, type and ne[0]; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q5_k_m/k-block-align.gguf': GGUF tensor 'blk.0.attn_q.weight' has Q5_K super-block alignment violation: ne[0]=128 is not a multiple of 256 | t16b-gguf-k-quant.q5_k_m.reject-k-super-block-alignment.log | PASS |
| Q5_K_M | k-nonfinite-d | sparse derived copy with blk.0.attn_q.weight block-0 d bytes at file offset 121518624 set to 0x7c00 (+inf) | non-finite Q5_K FP16 d super-scale (+inf) rejected naming tensor, type, field and block 0; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q5_k_m/k-nonfinite-d.gguf': GGUF tensor 'blk.0.attn_q.weight' non-finite Q5_K scale d at block 0 (raw fp16 0x7c00) | t16b-gguf-k-quant.q5_k_m.reject-k-nonfinite-d.log | PASS |
| Q5_K_M | k-nonfinite-dmin | sparse derived copy with blk.0.attn_q.weight block-1 dmin bytes at file offset 121518802 set to 0x7e01 (NaN) | non-finite Q5_K FP16 dmin super-scale (NaN) rejected naming tensor, type, field and block 1; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q5_k_m/k-nonfinite-dmin.gguf': GGUF tensor 'blk.0.attn_q.weight' non-finite Q5_K scale dmin at block 1 (raw fp16 0x7e01) | t16b-gguf-k-quant.q5_k_m.reject-k-nonfinite-dmin.log | PASS |
| Q5_K_M | truncated-final-super-block | sparse derived copy truncated to 212758815 bytes (final tensor blk.23.proj.weight) | tensor whose final super-block byte is truncated rejected with file bounds diagnostic; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q5_k_m/truncated-final-super-block.gguf': GGUF tensor 'blk.23.proj.weight' data range [212578592, 212758816) exceeds file size 212758815 | t16b-gguf-k-quant.q5_k_m.reject-truncated-final-super-block.log | PASS |
| Q6_K | k-super-block-alignment | blk.0.attn_q.weight ne[0] 512 -> 128 (not multiple of 256) | Q6_K super-block alignment violation named with tensor, type and ne[0]; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q6_k/k-block-align.gguf': GGUF tensor 'blk.0.attn_q.weight' has Q6_K super-block alignment violation: ne[0]=128 is not a multiple of 256 | t16b-gguf-k-quant.q6_k.reject-k-super-block-alignment.log | PASS |
| Q6_K | k-nonfinite-d | sparse derived copy with blk.0.attn_q.weight block-0 d bytes at file offset 139449072 set to 0x7c00 (+inf) | non-finite Q6_K FP16 d super-scale (+inf) rejected naming tensor, type, field and block 0; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q6_k/k-nonfinite-d.gguf': GGUF tensor 'blk.0.attn_q.weight' non-finite Q6_K scale d at block 0 (raw fp16 0x7c00) | t16b-gguf-k-quant.q6_k.reject-k-nonfinite-d.log | PASS |
| Q6_K | truncated-final-super-block | sparse derived copy truncated to 245764383 bytes (final tensor blk.23.proj.weight) | tensor whose final super-block byte is truncated rejected with file bounds diagnostic; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q6_k/truncated-final-super-block.gguf': GGUF tensor 'blk.23.proj.weight' data range [245549344, 245764384) exceeds file size 245764383 | t16b-gguf-k-quant.q6_k.reject-truncated-final-super-block.log | PASS |
| Q3_K_M | k-super-block-alignment | blk.0.attn_q.weight ne[0] 512 -> 128 (not multiple of 256) | Q3_K super-block alignment violation named with tensor, type and ne[0]; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q3_k_m/k-block-align.gguf': GGUF tensor 'blk.0.attn_q.weight' has Q3_K super-block alignment violation: ne[0]=128 is not a multiple of 256 | t16b-gguf-k-quant.q3_k_m.reject-k-super-block-alignment.log | PASS |
| Q3_K_M | k-nonfinite-d | sparse derived copy with blk.0.attn_q.weight block-0 d bytes at file offset 86782604 set to 0x7c00 (+inf) | non-finite Q3_K FP16 d super-scale (+inf) rejected naming tensor, type, field and block 0; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q3_k_m/k-nonfinite-d.gguf': GGUF tensor 'blk.0.attn_q.weight' non-finite Q3_K scale d at block 0 (raw fp16 0x7c00) | t16b-gguf-k-quant.q3_k_m.reject-k-nonfinite-d.log | PASS |
| Q3_K_M | truncated-final-super-block | sparse derived copy truncated to 148869407 bytes (final tensor blk.23.proj.weight) | tensor whose final super-block byte is truncated rejected with file bounds diagnostic; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q3_k_m/truncated-final-super-block.gguf': GGUF tensor 'blk.23.proj.weight' data range [148756768, 148869408) exceeds file size 148869407 | t16b-gguf-k-quant.q3_k_m.reject-truncated-final-super-block.log | PASS |
| Q2_K | k-super-block-alignment | blk.0.attn_q.weight ne[0] 512 -> 128 (not multiple of 256) | Q2_K super-block alignment violation named with tensor, type and ne[0]; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q2_k/k-block-align.gguf': GGUF tensor 'blk.0.attn_q.weight' has Q2_K super-block alignment violation: ne[0]=128 is not a multiple of 256 | t16b-gguf-k-quant.q2_k.reject-k-super-block-alignment.log | PASS |
| Q2_K | k-nonfinite-d | sparse derived copy with blk.0.attn_q.weight block-0 d bytes at file offset 73054832 set to 0x7c00 (+inf) | non-finite Q2_K FP16 d super-scale (+inf) rejected naming tensor, type, field and block 0; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q2_k/k-nonfinite-d.gguf': GGUF tensor 'blk.0.attn_q.weight' non-finite Q2_K scale d at block 0 (raw fp16 0x7c00) | t16b-gguf-k-quant.q2_k.reject-k-nonfinite-d.log | PASS |
| Q2_K | k-nonfinite-dmin | sparse derived copy with blk.0.attn_q.weight block-1 dmin bytes at file offset 73054918 set to 0x7e01 (NaN) | non-finite Q2_K FP16 dmin super-scale (NaN) rejected naming tensor, type, field and block 1; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q2_k/k-nonfinite-dmin.gguf': GGUF tensor 'blk.0.attn_q.weight' non-finite Q2_K scale dmin at block 1 (raw fp16 0x7e01) | t16b-gguf-k-quant.q2_k.reject-k-nonfinite-dmin.log | PASS |
| Q2_K | truncated-final-super-block | sparse derived copy truncated to 120394015 bytes (final tensor blk.23.proj.weight) | tensor whose final super-block byte is truncated rejected with file bounds diagnostic; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q2_k/truncated-final-super-block.gguf': GGUF tensor 'blk.23.proj.weight' data range [120308000, 120394016) exceeds file size 120394015 | t16b-gguf-k-quant.q2_k.reject-truncated-final-super-block.log | PASS |
| Q4_K_M-mix-Q8_0 | k-super-block-alignment | blk.0.attn_q.weight ne[0] 512 -> 128 (not multiple of 256) | Q4_K super-block alignment violation named with tensor, type and ne[0]; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q4_k_m_mix_q8_0/k-block-align.gguf': GGUF tensor 'blk.0.attn_q.weight' has Q4_K super-block alignment violation: ne[0]=128 is not a multiple of 256 | t16b-gguf-k-quant.q4_k_m_mix_q8_0.reject-k-super-block-alignment.log | PASS |
| Q4_K_M-mix-Q8_0 | k-nonfinite-d | sparse derived copy with blk.0.attn_q.weight block-0 d bytes at file offset 104643104 set to 0x7c00 (+inf) | non-finite Q4_K FP16 d super-scale (+inf) rejected naming tensor, type, field and block 0; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q4_k_m_mix_q8_0/k-nonfinite-d.gguf': GGUF tensor 'blk.0.attn_q.weight' non-finite Q4_K scale d at block 0 (raw fp16 0x7c00) | t16b-gguf-k-quant.q4_k_m_mix_q8_0.reject-k-nonfinite-d.log | PASS |
| Q4_K_M-mix-Q8_0 | k-nonfinite-dmin | sparse derived copy with blk.0.attn_q.weight block-1 dmin bytes at file offset 104643250 set to 0x7e01 (NaN) | non-finite Q4_K FP16 dmin super-scale (NaN) rejected naming tensor, type, field and block 1; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q4_k_m_mix_q8_0/k-nonfinite-dmin.gguf': GGUF tensor 'blk.0.attn_q.weight' non-finite Q4_K scale dmin at block 1 (raw fp16 0x7e01) | t16b-gguf-k-quant.q4_k_m_mix_q8_0.reject-k-nonfinite-dmin.log | PASS |
| Q4_K_M-mix-Q8_0 | truncated-final-super-block | sparse derived copy truncated to 184029471 bytes (final tensor blk.23.proj.weight) | tensor whose final super-block byte is truncated rejected with file bounds diagnostic; exit non-zero | 1 | '/tmp/ghostane-t16b-rejects-25920/q4_k_m_mix_q8_0/truncated-final-super-block.gguf': GGUF tensor 'blk.23.proj.weight' data range [183882016, 184029472) exceeds file size 184029471 | t16b-gguf-k-quant.q4_k_m_mix_q8_0.reject-truncated-final-super-block.log | PASS |

## 自动化验证与证据文件

| 验证命令（workdir = 本 worktree） | 退出码 | 结果摘要 | 证据文件 |
| --- | --- | --- | --- |
| ./build/gemma_gguf_converter_tests | 0 | 158 checks, 0 failures (Q2_K/Q3_K/Q4_K/Q5_K/Q6_K golden exact decode, scales, layout rejection, cache isolation) | t16b-gguf-k-quant.unit-tests.txt |
| ./build/gemma_converter_tests | 0 | 41 checks, 0 failures (T14 shared converter regression) | t16b-gguf-k-quant.gemma-converter-tests.txt |
| ctest --test-dir build -R '^(gemma_converter\|gemma_gguf_converter\|gemma_tokenizer_json\|embedding_http\|model_metadata\|ane_quant\|gemma_task_prompt\|gemma_cache)$' --output-on-failure | 0 | 8/8 passed (2.03 s) | t16b-gguf-k-quant.ctest-unit.txt |
| HOME=/tmp/ghostane-t16b-home CFFIXED_USER_HOME=/tmp/ghostane-t16b-home TMPDIR=/tmp/ghostane-t16b-tmp ./build/gemma_gguf_blackbox_tests ./build/ghost-ane-embed /Volumes/外挂/lmstudio/models/unsloth/embeddinggemma-2-GGUF/embeddinggemma-2-F16.gguf /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-BF16.gguf tools/gemma_embedding_reference/references/google-embeddinggemma-2 tools/gemma_tokenizer_reference/references/google-embeddinggemma-2/cases.json | 0 | 157 checks, 0 failures (T15 F16/BF16 real-process regression) | t16b-gguf-k-quant.t15-regression.txt |
| HOME=/tmp/ghostane-t16b-home CFFIXED_USER_HOME=/tmp/ghostane-t16b-home TMPDIR=/tmp/ghostane-t16b-tmp ./build/gemma_gguf_blackbox_tests ./build/ghost-ane-embed "" "" tools/gemma_embedding_reference/references/google-embeddinggemma-2 tools/gemma_tokenizer_reference/references/google-embeddinggemma-2/cases.json /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q8_0.gguf tools/t16a_reference/references/q8_0 | 0 | 96 checks, 0 failures (T16a Q8_0 real-process regression) | t16b-gguf-k-quant.t16a-regression.txt |
| HOME=/tmp/ghostane-t16b-home CFFIXED_USER_HOME=/tmp/ghostane-t16b-home TMPDIR=/tmp/ghostane-t16b-tmp ./build/gemma_gguf_blackbox_tests ./build/ghost-ane-embed "" "" tools/gemma_embedding_reference/references/google-embeddinggemma-2 tools/gemma_tokenizer_reference/references/google-embeddinggemma-2/cases.json "" "" /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q4_K_M.gguf tools/t16b_reference/references/q4_k_m | 0 | Q4_K_M: 99 checks, 0 failures (cold/warm ANE real process, same-source vectors, MRL, official record, report counts, rejections, read-only) | t16b-gguf-k-quant.blackbox-q4_k_m.txt |
| HOME=/tmp/ghostane-t16b-home CFFIXED_USER_HOME=/tmp/ghostane-t16b-home TMPDIR=/tmp/ghostane-t16b-tmp ./build/gemma_gguf_blackbox_tests ./build/ghost-ane-embed "" "" tools/gemma_embedding_reference/references/google-embeddinggemma-2 tools/gemma_tokenizer_reference/references/google-embeddinggemma-2/cases.json "" "" /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q5_K_M.gguf tools/t16b_reference/references/q5_k_m | 0 | Q5_K_M: 99 checks, 0 failures (cold/warm ANE real process, same-source vectors, MRL, official record, report counts, rejections, read-only) | t16b-gguf-k-quant.blackbox-q5_k_m.txt |
| HOME=/tmp/ghostane-t16b-home CFFIXED_USER_HOME=/tmp/ghostane-t16b-home TMPDIR=/tmp/ghostane-t16b-tmp ./build/gemma_gguf_blackbox_tests ./build/ghost-ane-embed "" "" tools/gemma_embedding_reference/references/google-embeddinggemma-2 tools/gemma_tokenizer_reference/references/google-embeddinggemma-2/cases.json "" "" /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q6_K.gguf tools/t16b_reference/references/q6_k | 0 | Q6_K: 96 checks, 0 failures (cold/warm ANE real process, same-source vectors, MRL, official record, report counts, rejections, read-only) | t16b-gguf-k-quant.blackbox-q6_k.txt |
| HOME=/tmp/ghostane-t16b-home CFFIXED_USER_HOME=/tmp/ghostane-t16b-home TMPDIR=/tmp/ghostane-t16b-tmp ./build/gemma_gguf_blackbox_tests ./build/ghost-ane-embed "" "" tools/gemma_embedding_reference/references/google-embeddinggemma-2 tools/gemma_tokenizer_reference/references/google-embeddinggemma-2/cases.json "" "" /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q3_K_M.gguf tools/t16b_reference/references/q3_k_m | 0 | Q3_K_M: 96 checks, 0 failures (cold/warm ANE real process, same-source vectors, MRL, official record, report counts, rejections, read-only) | t16b-gguf-k-quant.blackbox-q3_k_m.txt |
| HOME=/tmp/ghostane-t16b-home CFFIXED_USER_HOME=/tmp/ghostane-t16b-home TMPDIR=/tmp/ghostane-t16b-tmp ./build/gemma_gguf_blackbox_tests ./build/ghost-ane-embed "" "" tools/gemma_embedding_reference/references/google-embeddinggemma-2 tools/gemma_tokenizer_reference/references/google-embeddinggemma-2/cases.json "" "" /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q2_K.gguf tools/t16b_reference/references/q2_k | 0 | Q2_K: 99 checks, 0 failures (cold/warm ANE real process, same-source vectors, MRL, official record, report counts, rejections, read-only) | t16b-gguf-k-quant.blackbox-q2_k.txt |
| HOME=/tmp/ghostane-t16b-home CFFIXED_USER_HOME=/tmp/ghostane-t16b-home TMPDIR=/tmp/ghostane-t16b-tmp ./build/gemma_gguf_blackbox_tests ./build/ghost-ane-embed "" "" tools/gemma_embedding_reference/references/google-embeddinggemma-2 tools/gemma_tokenizer_reference/references/google-embeddinggemma-2/cases.json "" "" /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q4_K_M-mix-Q8_0.gguf tools/t16b_reference/references/q4_k_m_mix_q8_0 | 0 | Q4_K_M-mix-Q8_0: 99 checks, 0 failures (cold/warm ANE real process, same-source vectors, MRL, official record, report counts, rejections, read-only) | t16b-gguf-k-quant.blackbox-q4_k_m_mix_q8_0.txt |
| HOME=/tmp/ghostane-t16b-home CFFIXED_USER_HOME=/tmp/ghostane-t16b-home TMPDIR=/tmp/ghostane-t16b-tmp ctest --test-dir build -R '^gemma_k_quant_blackbox$' --output-on-failure | 0 | 1/1 passed (245.52 s; registered CTest target drives all six real-process K sources) | t16b-gguf-k-quant.ctest-k.txt |
| HOME=/tmp/ghostane-t16b-home CFFIXED_USER_HOME=/tmp/ghostane-t16b-home TMPDIR=/tmp/ghostane-t16b-tmp python3 -B tools/t16b_reference/collect_evidence.py --exe build/ghost-ane-embed --source Q4_K_M q4_k_m /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q4_K_M.gguf tools/t16b_reference/references/q4_k_m --source Q5_K_M q5_k_m /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q5_K_M.gguf tools/t16b_reference/references/q5_k_m --source Q6_K q6_k /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q6_K.gguf tools/t16b_reference/references/q6_k --source Q3_K_M q3_k_m /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q3_K_M.gguf tools/t16b_reference/references/q3_k_m --source Q2_K q2_k /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q2_K.gguf tools/t16b_reference/references/q2_k --source Q4_K_M-mix-Q8_0 q4_k_m_mix_q8_0 /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q4_K_M-mix-Q8_0.gguf tools/t16b_reference/references/q4_k_m_mix_q8_0 --cache-root /Volumes/外挂/cache/t16b-evidence-cache --out-dir docs/evidence | 0 | 212/212 checks PASS; 32/32 real CLI rejections PASS; all_pass=true; inputs_unchanged=true | t16b-gguf-k-quant.json (+ per-source .cold.log/.warm.log/.manifest.json/.conversion-report.json/.ane-ioreg-during.txt/.reject-*.log) |

- 独立参考重放（仓库外验收 venv，只读官方模型目录与只读 GGUF）：

    /Volumes/外挂/cache/gemma-ref-venv/bin/python -B tools/t16b_reference/generate_k_quant_reference.py \
      --gguf /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q4_K_M.gguf \
      --model-dir /Volumes/外挂/cache/gemma-official/google-embeddinggemma-2 \
      --out-dir tools/t16b_reference/references/q4_k_m --label Q4_K_M
    # 其余五个变体使用 --out-dir/--label 对应 q5_k_m/Q5_K_M、q6_k/Q6_K、q3_k_m/Q3_K_M、q2_k/Q2_K、q4_k_m_mix_q8_0/Q4_K_M-mix-Q8_0，输入为上文六个只读 GGUF。

- 真实进程证据重放（独立 HOME/TMPDIR/缓存；Python 仅采集，不参与引擎运行）：

    mkdir -p /tmp/ghostane-t16b-home /tmp/ghostane-t16b-tmp
    HOME=/tmp/ghostane-t16b-home CFFIXED_USER_HOME=/tmp/ghostane-t16b-home TMPDIR=/tmp/ghostane-t16b-tmp \
      python3 -B tools/t16b_reference/collect_evidence.py --exe build/ghost-ane-embed \
      --source Q4_K_M q4_k_m /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q4_K_M.gguf tools/t16b_reference/references/q4_k_m \
      --source Q5_K_M q5_k_m /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q5_K_M.gguf tools/t16b_reference/references/q5_k_m \
      --source Q6_K q6_k /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q6_K.gguf tools/t16b_reference/references/q6_k \
      --source Q3_K_M q3_k_m /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q3_K_M.gguf tools/t16b_reference/references/q3_k_m \
      --source Q2_K q2_k /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q2_K.gguf tools/t16b_reference/references/q2_k \
      --source Q4_K_M-mix-Q8_0 q4_k_m_mix_q8_0 /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q4_K_M-mix-Q8_0.gguf tools/t16b_reference/references/q4_k_m_mix_q8_0 \
      --cache-root /Volumes/外挂/cache/t16b-evidence-cache --out-dir docs/evidence
    python3 -B tools/t16b_reference/render_report.py

- 证据文件：t16b-gguf-k-quant.json（逐源输入/预期/实际：源快照、逐项原生/MRL/官方对照向量、tokenizer、负载分时/内存/IOKit 归属、逐场景拒绝诊断、清单/转换报告引用与自动检查日志）；每个源 t16b-gguf-k-quant.<slug>.{cold,warm}.log、.manifest.json、.conversion-report.json、.ane-ioreg-during.txt、.reject-*.log；全局 .otool-L.txt、.ane-ioreg-H11ANEIn.txt、.source-sha256-{before,after}.txt、.source-stat-{before,after}.txt 与自动化输出 .txt。

## 范围与未决说明

- 本工单交付 GGUF K 系列张量（Q2_K/Q3_K/Q4_K/Q5_K/Q6_K）原生只读 mmap 解析、严格边界/256 超块对齐/非有限 FP16 scale 校验与原生 FP32 反量化，并经共享 GemmaWeightSource 生成 embed_64 Core ML 包与 BF16 嵌入表；覆盖真实 K 系列模型按张量混用的 Q2_K/Q3_K/Q8_0/F16/F32，以及 Q4_K_M 中混用 Q8_0 的布局。
- 本工单不实现 MLX/MXFP/NVFP、UD 特殊 IQ 张量、生成、动态 MoE、远程媒体下载或宿主集成；modalities=["text"]，媒体塔不可用。模型仍为 64-token 短桶、768 维、MRL 128/256/512/768。
- 真实 K 系列测试源为外部 llama-quantize 生成并保存在只读缓存目录，不入库、不改写；冷启动绝对耗时受共享主机 Core ML/ANE 编译加载争用影响，证据同时保留转换/编译/加载/就绪分项与负载分位，不把单次测速外推为无争用性能承诺。
- 独立参考由外部 Python/NumPy 按官方 GGML 布局公式实现并仅在仓库外验收阶段使用；运行时引擎零 Python 依赖（otool -L 不含 Python）。官方高精度参考对量化源只作误差记录，量化源验收门限为同源 CPU FP32 反量化参考余弦 >= 0.995。
