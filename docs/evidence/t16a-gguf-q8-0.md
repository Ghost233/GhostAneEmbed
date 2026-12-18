# T16a EmbeddingGemma 2 GGUF Q8_0 编码证据（真实 Core ML / ANE 服务）

- 工单：GhostAneEmbed #19 [T16a] GGUF Q8_0 编码（父项 Home Repo #13；用户故事 10、13）
- 分支：issue/19-t16a-gguf-q8-0
- 采集时间：2026-12-18T22:03:49.793980+00:00
- 主机：Darwin 192.168.5.124 27.2.0 Darwin Kernel Version 27.2.0: Wed Oct 14 23:47:58 PDT 2026; root:xnu-13432.41.4~25/RELEASE_ARM64_T6050 arm64；sw_vers: ProductName:		macOS / ProductVersion:		27.2.1 / BuildVersion:		26B131
- 引擎 binary sha256：ab040a90f4503ad9d9599ece59b31f11761325beec97dc1a50d7359168e15f43；otool -L contains Python = False（t16a-gguf-q8-0.otool-L.txt）。原生引擎运行时零 Python 依赖；Python 仅在仓库外参考/证据采集阶段使用。

## 输入版本与只读性

Q8_0 测试源不入库：使用本机既有外部只读工具 llama-quantize（仅外部量化，不进入引擎构建/运行路径）从只读 F16 源量化生成：

    llama-quantize --token-embedding-type q8_0 --output-tensor-type q8_0 \
      /Volumes/外挂/lmstudio/models/unsloth/embeddinggemma-2-GGUF/embeddinggemma-2-F16.gguf \
      /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q8_0.gguf Q8_0 8
    chmod a-w /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q8_0.gguf

- 源文件：/Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q8_0.gguf，309,855,520 字节，inode 29994353，mtime_ns 1797629235289527228，SHA-256 4e1661d3d692f2780816bea26b8975b43c68c2f739e4d0369616ae09cc25d833。
- 源文件快照前后一致（inputs_unchanged=true，见 .source-sha256-{before,after}.txt、.source-stat-{before,after}.txt）：冷启动转换+编译+加载、热命中、60 次真实推理负载与全部 13 次派生拒绝运行后，inode/mtime_ns/size/SHA-256 均未变化。拒绝派生副本仅写到 /tmp/ghostane-t16a-rejects-* 稀疏文件，结束前删除。
- 实际源张量类型（独立 Python 参考解析与引擎转换报告一致）：Q8_0=218、F16=1（llama.cpp 保留 per_layer_model_proj.weight 为 F16）、F32=194，共 413 张量；Q8_0 块数 8269824，元素数 264634368。
- 实际档位：source_dtype=q8_0-gguf、requested_quant=original、effective_profile=fp16、profile=fp16、compute_units=cpuAndNeuralEngine、function=embed_64、64-token 短桶、768 维、MRL [128,256,512,768]、L2 归一化、输出 FP32；modalities=["text"]。
- 权重转换路线：weight_conversion=q8_0-gguf-to-coreml-fp16+bf16-embedding-table；转换后图权重统计：Q8_0 源 217 张量、F16 1 张量、F32 194 张量，412 图权重 / 136,784,920 元素，FP16 溢出 0、非有限 0、max_abs=87.5；嵌入表源 dtype=Q8_0 -> 输出 bfloat16（268435456 字节，非有限 0）。

## Q8_0 块编码与原生只读实现

- 块布局：每 32 元素 34 字节 = 小端 FP16 scale d（2 字节）+ 32 个有符号 int8 qs；反量化值 x[i] = float(fp16(d)) * float(int8(qs[i]))，按 GGUF ne[0] 连续块布局在 mmap 上只读解码。
- src/gguf.{h,cpp}：gguf::MappedModel 的 O_RDONLY/PROT_READ,MAP_PRIVATE 解析新增 Q8_0(type 8)；校验 ne[0] % 32 == 0 块对齐、blocks*34 溢出/越界/截断、每个块 scale 有限（Inf/NaN 拒绝，零与次正规有限 scale 允许）；提供 q8_0_decode_block、q8_0_validate、q8_0_dequantize 原生接口；Q4_K、Q8_1 等未知类型仍明确拒绝并点名张量/类型/支持集合。
- src/gemma_gguf_converter.{h,cpp} + 共享 GemmaWeightSource：token_embd.weight 为 Q8_0 时判定 source_dtype=q8_0-gguf；嵌入表必须 Q8_0；图权重允许 Q8_0/F16/F32（真实 Q8_0 文件保留 1 个 F16 图权重）；read_raw 原样返回打包 Q8_0 字节，由 src/gemma_safetensors_converter.{h,cpp} 共享转换路径反量化 -> FP16 权重 / BF16 嵌入表；CoreMlCacheConfig.source_dtype 隔离 q8_0-gguf 缓存键与 manifest，与 f16/bf16、original/fp16 不串用。
- 缓存条目：/Volumes/外挂/cache/t16a-evidence-cache/coreml/a0bb416e17dc8be4b091add59e04ca5c02a45629a9bbdb07e7e3603ef087a1d8，key a0bb416e17dc8be4b091add59e04ca5c02a45629a9bbdb07e7e3603ef087a1d8，manifest 副本 .manifest.json、转换报告副本 .conversion-report.json；源指纹单文件 basename/size/SHA-256。

## 冷转换+编译 vs 热缓存命中（真实进程）

| 阶段 | 就绪耗时 ms | /health loading 采样 | 缓存决策 | compile_calls | compile_ms | load_ms | cache total_ms | 转换决策 | conversion_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 冷启动（转换+编译+加载） | 295975.9 | 11019 | miss / compile | 1 | 476.702 | 146585.286 | 295054.356 | generated / calls=1 | 1956.724 |
| 热缓存命中 | 2571.0 | 64 | hit / load | 0 | 0.000 | 96.361 | 1453.908 | cache-hit / calls=0 | 0.000 |

- 冷启动日志原文 .cold.log：ghost-ane-embed: gemma gguf conversion decision=generated calls=1 conversion_ms=1956.724 report=/Volumes/外挂/cache/t16a-evidence-cache/coreml/a0bb416e17dc8be4b091add59e04ca5c02a45629a9bbdb07e7e3603ef087a1d8/conversion_report.json source_dtype=q8_0-gguf source_gguf_sha256=4e1661d3d692f2780816bea26b8975b43c68c2f739e4d0369616ae09cc25d833 weight_tensors=412 weight_elements=136784920 overflow=0 nonfinite=0 max_abs=87.5 ops=4784 blobs=401 model_bytes=585647 weight_bytes=273791616；热启动日志 .warm.log：ghost-ane-embed: gemma gguf conversion decision=cache-hit calls=0 conversion_ms=0.000 report=/Volumes/外挂/cache/t16a-evidence-cache/coreml/a0bb416e17dc8be4b091add59e04ca5c02a45629a9bbdb07e7e3603ef087a1d8/conversion_report.json source_dtype=q8_0-gguf source_gguf_sha256=4e1661d3d692f2780816bea26b8975b43c68c2f739e4d0369616ae09cc25d833 weight_tensors=412 weight_elements=136784920 overflow=0 nonfinite=0 max_abs=87.5 ops=4784 blobs=401 model_bytes=585647 weight_bytes=273791616；manifest 字节在热命中后不变（True）。冷/热输出最大绝对差 0.000000000。
- 冷启动绝对耗时受共享主机 Core ML/ANE 编译加载争用影响，同时保留原始分项转换/编译/加载毫秒数，不外推为无争用性能承诺。

## 精度与向量误差（同源 CPU FP32 反量化参考 + 官方高精度对照）

- 外部独立参考 tools/t16a_reference/generate_q8_0_reference.py 只读解析 Q8_0 GGUF、独立按 d*qs 反量化为 FP32、装入官方 EmbeddingGemma2TextModel（FP32 CPU），对官方 9 个 raw 文本用例生成 tools/t16a_reference/references/q8_0/{cases.json,mrl_cases.json}；同一参考与官方 BF16 checkpoint FP32 参考比对最小余弦 0.999707787。
- 验收门限：同源 CPU FP32 反量化参考余弦 >= 0.995（原生 768 维与 MRL 128/256/512/768 逐维重归一化）；官方高精度参考余弦作对照记录（>= 0.999）。
- 同源参考：原生 9/9 PASS，最小余弦 0.999975520950，最大绝对差 0.000873204，有限值全 True，最大 |L2-1| 6.201e-09；MRL 36/36 PASS，逐维最小余弦 {"128": 0.9999844569746782, "256": 0.9999787698188525, "512": 0.9999777339574323, "768": 0.9999755209502658}。热命中与冷一致（最小原生余弦 0.999975520950）。
- 官方高精度对照：冷启动原生最小余弦 0.999671631099、最大绝对差 0.002946259；MRL 逐维最小余弦 {"128": 0.9997772507430325, "256": 0.9997028749728425, "512": 0.9996887378403504, "768": 0.9996716310986051}；热启动一致（0.999671631099）。

### 原生 768 维（同源反量化参考）

| case | 输入 | 预期（门限/tokens/维） | 实际 HTTP | 实际 tokens | 实际维 | 有限 | L2 范数 | 余弦 | 最大绝对差 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | cos>=0.995, tokens=4, dim=768 | 200 | 4 | 768 | True | 0.999999997 | 0.999996144177 | 0.000336519 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | cos>=0.995, tokens=12, dim=768 | 200 | 12 | 768 | True | 0.999999997 | 0.999975520950 | 0.000873204 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | cos>=0.995, tokens=8, dim=768 | 200 | 8 | 768 | True | 1.000000005 | 0.999996478217 | 0.000356376 | PASS |
| text-code | def add(a, b):\n    return a + b\n | cos>=0.995, tokens=16, dim=768 | 200 | 16 | 768 | True | 0.999999995 | 0.999992535684 | 0.000414461 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | cos>=0.995, tokens=22, dim=768 | 200 | 22 | 768 | True | 1.000000002 | 0.999993805320 | 0.000484257 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | cos>=0.995, tokens=16, dim=768 | 200 | 16 | 768 | True | 1.000000002 | 0.999996953590 | 0.000287415 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | cos>=0.995, tokens=18, dim=768 | 200 | 18 | 768 | True | 1.000000000 | 0.999993409708 | 0.000544786 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | cos>=0.995, tokens=53, dim=768 | 200 | 53 | 768 | True | 0.999999994 | 0.999995492030 | 0.000374820 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | cos>=0.995, tokens=64, dim=768 | 200 | 64 | 768 | True | 0.999999998 | 0.999993047696 | 0.000448419 | PASS |

### MRL 128/256/512/768（同源反量化参考，36 项）

| case | 输入 | dim | 预期 cos 门限 | 实际 HTTP | 实际维 | 有限 | L2 范数 | 余弦 | 最大绝对差 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | 128 | 0.995 | 200 | 128 | True | 0.999999985 | 0.999997965745 | 0.000465360 | PASS |
| text-en-short | hello world | 256 | 0.995 | 200 | 256 | True | 1.000000006 | 0.999996848585 | 0.000402585 | PASS |
| text-en-short | hello world | 512 | 0.995 | 200 | 512 | True | 1.000000005 | 0.999996335020 | 0.000379793 | PASS |
| text-en-short | hello world | 768 | 0.995 | 200 | 768 | True | 0.999999997 | 0.999996144177 | 0.000336519 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 128 | 0.995 | 200 | 128 | True | 0.999999993 | 0.999984456975 | 0.001117229 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 256 | 0.995 | 200 | 256 | True | 0.999999988 | 0.999978769819 | 0.001222210 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 512 | 0.995 | 200 | 512 | True | 0.999999995 | 0.999977733957 | 0.000987321 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 768 | 0.995 | 200 | 768 | True | 0.999999997 | 0.999975520950 | 0.000873204 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 128 | 0.995 | 200 | 128 | True | 0.999999999 | 0.999997589967 | 0.000583887 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 256 | 0.995 | 200 | 256 | True | 0.999999996 | 0.999997001195 | 0.000505120 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 512 | 0.995 | 200 | 512 | True | 1.000000008 | 0.999996575706 | 0.000420332 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 768 | 0.995 | 200 | 768 | True | 1.000000005 | 0.999996478217 | 0.000356376 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 128 | 0.995 | 200 | 128 | True | 0.999999977 | 0.999996545883 | 0.000704765 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 256 | 0.995 | 200 | 256 | True | 1.000000003 | 0.999994297187 | 0.000602312 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 512 | 0.995 | 200 | 512 | True | 0.999999998 | 0.999993035422 | 0.000471033 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 768 | 0.995 | 200 | 768 | True | 0.999999995 | 0.999992535684 | 0.000414461 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 128 | 0.995 | 200 | 128 | True | 0.999999995 | 0.999996102290 | 0.000773720 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 256 | 0.995 | 200 | 256 | True | 1.000000000 | 0.999995263363 | 0.000631317 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 512 | 0.995 | 200 | 512 | True | 1.000000000 | 0.999994249338 | 0.000539988 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 768 | 0.995 | 200 | 768 | True | 1.000000002 | 0.999993805320 | 0.000484257 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 128 | 0.995 | 200 | 128 | True | 0.999999997 | 0.999998061875 | 0.000464857 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 256 | 0.995 | 200 | 256 | True | 0.999999994 | 0.999997172624 | 0.000402847 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 512 | 0.995 | 200 | 512 | True | 1.000000013 | 0.999996965866 | 0.000321969 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 768 | 0.995 | 200 | 768 | True | 1.000000002 | 0.999996953590 | 0.000287415 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 128 | 0.995 | 200 | 128 | True | 0.999999999 | 0.999996486096 | 0.000914246 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 256 | 0.995 | 200 | 256 | True | 1.000000004 | 0.999994257418 | 0.000778709 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 512 | 0.995 | 200 | 512 | True | 0.999999998 | 0.999993672918 | 0.000618443 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 768 | 0.995 | 200 | 768 | True | 1.000000000 | 0.999993409708 | 0.000544786 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 128 | 0.995 | 200 | 128 | True | 1.000000009 | 0.999997363084 | 0.000484914 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 256 | 0.995 | 200 | 256 | True | 1.000000003 | 0.999996117376 | 0.000400687 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 512 | 0.995 | 200 | 512 | True | 1.000000009 | 0.999995641049 | 0.000426974 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 768 | 0.995 | 200 | 768 | True | 0.999999994 | 0.999995492030 | 0.000374820 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 128 | 0.995 | 200 | 128 | True | 0.999999999 | 0.999995590477 | 0.000754496 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 256 | 0.995 | 200 | 256 | True | 1.000000010 | 0.999993817164 | 0.000631703 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 512 | 0.995 | 200 | 512 | True | 1.000000003 | 0.999993242167 | 0.000506086 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 768 | 0.995 | 200 | 768 | True | 0.999999998 | 0.999993047696 | 0.000448419 | PASS |

### 官方高精度参考对照（同请求实际输出 vs 官方 FP32 参考）

| case | 输入 | 官方原生余弦 | 原生最大绝对差 | 官方 MRL128 | 官方 MRL256 | 官方 MRL512 | 官方 MRL768 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | 0.999949516429 | 0.001354152 | 0.999973341528 | 0.999958941330 | 0.999953854537 | 0.999949516429 |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 0.999671631099 | 0.002946259 | 0.999777250743 | 0.999702874973 | 0.999688737840 | 0.999671631099 |
| text-zh-basic | 北京今天的天气怎么样？ | 0.999957610632 | 0.001332860 | 0.999974680343 | 0.999961761277 | 0.999959695484 | 0.999957610632 |
| text-code | def add(a, b):\n    return a + b\n | 0.999852709593 | 0.002421607 | 0.999915699687 | 0.999871278913 | 0.999859512356 | 0.999852709593 |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 0.999935175979 | 0.001212444 | 0.999956458042 | 0.999944199303 | 0.999939156519 | 0.999935175979 |
| text-raw-literal | task: search result \| query: What is the capital of France? | 0.999960892442 | 0.000942495 | 0.999974328343 | 0.999966426585 | 0.999960801217 | 0.999960892442 |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 0.999931281924 | 0.001684949 | 0.999966567336 | 0.999946697257 | 0.999935906943 | 0.999931281924 |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 0.999940563830 | 0.001174469 | 0.999966310993 | 0.999947348863 | 0.999942439909 | 0.999940563830 |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 0.999879597564 | 0.001778931 | 0.999928584758 | 0.999903713528 | 0.999883808195 | 0.999879597564 |

## 分词器、超长拒绝、负载与 ANE 执行证据

- 官方 /tokenize 43/43、/detokenize 101/101 逐项一致（all_pass=True）。
- 超长输入（官方 77-token overflow）：预期 HTTP 400 且含 77 tokens/exceeds/64-token；实际 HTTP 400，{"error":"input is too long: 77 tokens exceeds the 64-token short bucket supported by this build"}，结果 PASS。
- 运行期 60 次真实 /v1/embeddings 负载（128/256/512/768 与默认维轮转）：all_http_200=True，总耗时 272.6 ms，均值 4.543 ms，p50 4.552 ms，p95 4.874 ms，max 5.638 ms；240 tokens，墙钟 0.474 s，有效吞吐 126.65 req/s / 506.60 prompt-tokens/s。
- 峰值内存观测（libproc proc_pid_rusage(RUSAGE_INFO_V0).ri_resident_size (ps unavailable)）：峰值 RSS 100208 KiB，峰值物理足迹 142465 KiB；采样覆盖服务进程真实负载期间。
- 执行分布：ghost-ane-embed: compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000（Neural Engine 权重 1.000000；主干实际使用 ANE，CPU 承载嵌入表查表/输入准备，未以纯 CPU 冒充 ANE）。
- 运行期 ioreg -l -w0 -r -c H1xANELoadBalancer 原始快照 .ane-ioreg-during.txt；服务 pid 54686 归属命中 True：|     "IOUserClientCreator" = "pid 54686, ghost-ane-embed"；硬件节点 .ane-ioreg-H11ANEIn.txt。

## 拒绝诊断（真实 CLI；13 个派生场景全部 PASS、exit 1）

| 场景 | 输入变异 | 预期诊断定位 | 实际退出码 | 实际诊断 | 日志 | 结果 |
| --- | --- | --- | --- | --- | --- | --- |
| missing-tensor | rename blk.0.proj.weight -> blk.0.pr0j.weight | missing tensor named with GGUF name and canonical slot; exit non-zero | 1 | '/tmp/ghostane-t16a-rejects-54680/missing.gguf': GGUF file is missing tensor 'blk.0.proj.weight' (required for canonical 'language_model.layers.0.ple_block.per_layer_projection.weight') | t16a-gguf-q8-0.reject-missing-tensor.log | PASS |
| wrong-shape | blk.0.ffn_down.weight ne[0] 2048 -> 1024 | wrong tensor shape named with actual [1024, 512] and expected [2048, 512]; exit non-zero | 1 | '/tmp/ghostane-t16a-rejects-54680/shape.gguf': GGUF tensor 'blk.0.ffn_down.weight' (canonical 'language_model.layers.0.mlp.down_proj.weight') has shape [1024, 512] (canonical [512, 1024]), expected [2048, 512] (canonical [512, 2048]) in GGUF ne order | t16a-gguf-q8-0.reject-wrong-shape.log | PASS |
| incompatible-type | blk.0.attn_v.weight type Q8_0(8) -> BF16(30) | unsupported graph tensor type named with actual BF16 and allowed q8_0 graph types; exit non-zero | 1 | '/tmp/ghostane-t16a-rejects-54680/type.gguf': GGUF tensor 'blk.0.attn_v.weight' (canonical 'language_model.layers.0.self_attn.v_proj.weight') has type BF16; q8_0-gguf source expects Q8_0, F16 or F32 graph weights | t16a-gguf-q8-0.reject-incompatible-type.log | PASS |
| unsupported-q4k | blk.0.attn_q.weight type Q8_0(8) -> Q4_K(12) | unknown/unsupported quantized type Q4_K explicitly rejected naming tensor and supported types; exit non-zero | 1 | '/tmp/ghostane-t16a-rejects-54680/q4k.gguf': GGUF tensor 'blk.0.attn_q.weight' has unsupported ggml type Q4_K (code 12); GGUF import supports F32, F16, BF16 and Q8_0 | t16a-gguf-q8-0.reject-unsupported-q4k.log | PASS |
| unsupported-q8-1 | blk.0.attn_k.weight type Q8_0(8) -> Q8_1(9) | unknown quantized type Q8_1 explicitly rejected naming type/code and supported types; exit non-zero | 1 | '/tmp/ghostane-t16a-rejects-54680/q81.gguf': GGUF tensor 'blk.0.attn_k.weight' has unsupported ggml type Q8_1 (code 9); GGUF import supports F32, F16, BF16 and Q8_0 | t16a-gguf-q8-0.reject-unsupported-q8-1.log | PASS |
| misaligned-offset | blk.0.attn_k.weight data offset + 1 | misaligned tensor data offset named with tensor and alignment rule; exit non-zero | 1 | '/tmp/ghostane-t16a-rejects-54680/misaligned.gguf': GGUF tensor 'blk.0.attn_k.weight' data offset 155611137 is not aligned to 32 bytes | t16a-gguf-q8-0.reject-misaligned-offset.log | PASS |
| out-of-bounds-offset | blk.0.attn_k.weight offset beyond file size | out-of-bounds tensor data offset named with tensor and file size; exit non-zero | 1 | '/tmp/ghostane-t16a-rejects-54680/oob.gguf': GGUF tensor 'blk.0.attn_k.weight' data offset 309856032 is out of bounds for file size 309855520 | t16a-gguf-q8-0.reject-out-of-bounds-offset.log | PASS |
| q8-block-alignment | blk.0.attn_q.weight ne[0] 512 -> 500 (not multiple of 32) | Q8_0 block alignment violation named with tensor and ne[0]; exit non-zero | 1 | '/tmp/ghostane-t16a-rejects-54680/block-align.gguf': GGUF tensor 'blk.0.attn_q.weight' has Q8_0 block alignment violation: ne[0]=500 is not a multiple of 32 | t16a-gguf-q8-0.reject-q8-block-alignment.log | PASS |
| nonfinite-q8-scale | sparse derived copy with blk.0.attn_q.weight block-0 scale bytes at file offset 172240416 set to 0x7c00 (+inf) | non-finite Q8_0 FP16 scale (+inf) rejected naming tensor and block index; exit non-zero | 1 | '/tmp/ghostane-t16a-rejects-54680/nonfinite-scale.gguf': GGUF tensor 'blk.0.attn_q.weight' non-finite Q8_0 scale at block 0 (raw fp16 0x7c00) | t16a-gguf-q8-0.reject-nonfinite-q8-scale.log | PASS |
| truncated-final-block | sparse derived copy truncated to 309855519 bytes (final tensor blk.23.proj.weight) | Q8_0 tensor whose final block is truncated by one byte rejected with file bounds diagnostic; exit non-zero | 1 | '/tmp/ghostane-t16a-rejects-54680/truncated-block.gguf': GGUF tensor 'blk.23.proj.weight' data range [309576992, 309855520) exceeds file size 309855519 | t16a-gguf-q8-0.reject-truncated-final-block.log | PASS |
| architecture-mismatch | general.architecture -> gemma-embeddingX | architecture metadata mismatch named with actual and expected architecture; exit non-zero | 1 | '/tmp/ghostane-t16a-rejects-54680/arch.gguf': unsupported GGUF architecture: general.architecture='gemma-embeddingX' (expected 'gemma-embedding2') | t16a-gguf-q8-0.reject-architecture-mismatch.log | PASS |
| truncated-header | first 32 bytes only | truncated GGUF header rejected; exit non-zero | 1 | failed to load tokenizer from '/tmp/ghostane-t16a-rejects-54680/truncated.gguf': '/tmp/ghostane-t16a-rejects-54680/truncated.gguf': unexpected end of file while reading GGUF metadata | t16a-gguf-q8-0.reject-truncated-header.log | PASS |
| non-gguf | plain text file | non-GGUF file rejected with bad magic; exit non-zero | 1 | failed to load tokenizer from '/tmp/ghostane-t16a-rejects-54680/not-gguf.bin': '/tmp/ghostane-t16a-rejects-54680/not-gguf.bin' is not a GGUF file (bad magic) | t16a-gguf-q8-0.reject-non-gguf.log | PASS |

## 自动化验证与证据文件

| 验证命令（workdir = 本 worktree） | 退出码 | 结果摘要 | 证据文件 |
| --- | --- | --- | --- |
| ./build/gemma_gguf_converter_tests | 0 | 44 checks, 0 failures（合成 Q8_0 块精度/块对齐/越界/非有限 scale/未知类型/缓存隔离） | t16a-gguf-q8-0.unit-tests.txt |
| ./build/gemma_converter_tests | 0 | 41 checks, 0 failures（T14 共享转换回归） | t16a-gguf-q8-0.gemma-converter-tests.txt |
| ./build/gemma_gguf_blackbox_tests ./build/ghost-ane-embed <F16.gguf> <BF16.gguf> <official-ref> <tokenizer-cases> | 0 | 157 checks, 0 failures（T15 F16/BF16 真实进程回归） | t16a-gguf-q8-0.t15-regression.txt |
| ./build/gemma_gguf_blackbox_tests ./build/ghost-ane-embed "" "" <official-ref> <tokenizer-cases> <Q8_0.gguf> tools/t16a_reference/references/q8_0 | 0 | 96 checks, 0 failures（真实 Q8_0 冷/热、向量、MRL、缓存隔离、ANE 归属、拒绝、源只读） | t16a-gguf-q8-0.blackbox-tests.txt |
| ctest --test-dir build -R '^(gemma_converter\|gemma_gguf_converter\|gemma_tokenizer_json\|embedding_http\|model_metadata\|ane_quant\|gemma_task_prompt\|gemma_cache)$' --output-on-failure | 0 | 8/8 passed（秒级核心单测） | t16a-gguf-q8-0.ctest-unit.txt |

- 重放外部参考（仓库外验收 venv，只读模型目录/GGUF）：
    /Volumes/外挂/cache/gemma-ref-venv/bin/python -B tools/t16a_reference/generate_q8_0_reference.py \
      --gguf /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q8_0.gguf \
      --model-dir /Volumes/外挂/cache/gemma-official/google-embeddinggemma-2 \
      --out-dir tools/t16a_reference/references/q8_0
- 重放真实进程证据（独立 HOME/TMPDIR/缓存；外部 Python 仅采集，不参与引擎运行）：
    HOME=/tmp/ghostane-t16a-home CFFIXED_USER_HOME=/tmp/ghostane-t16a-home TMPDIR=/tmp/ghostane-t16a-tmp \
    python3 -B tools/t16a_reference/collect_evidence.py --exe build/ghost-ane-embed \
      --q8-0 /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q8_0.gguf \
      --reference-dir tools/t16a_reference/references/q8_0 \
      --official-reference-dir tools/gemma_embedding_reference/references/google-embeddinggemma-2 \
      --tokenizer-cases tools/gemma_tokenizer_reference/references/google-embeddinggemma-2/cases.json \
      --cache-dir /Volumes/外挂/cache/t16a-evidence-cache --out-dir docs/evidence
    python3 -B tools/t16a_reference/render_report.py

- 证据文件：t16a-gguf-q8-0.json（完整逐项输入/预期/实际：源快照、每项原生/MRL 向量、官方对照、tokenizer、负载分时/内存/IOKit 归属、13 拒绝诊断、manifest/报告引用）；.manifest.json、.conversion-report.json、.cold.log、.warm.log、.ane-ioreg-during.txt、.ane-ioreg-H11ANEIn.txt、.otool-L.txt、.source-sha256-{before,after}.txt、.source-stat-{before,after}.txt、13 个 .reject-*.log、自动化输出 .unit-tests.txt、.gemma-converter-tests.txt、.blackbox-tests.txt、.ctest-unit.txt、.t15-regression.txt。

## 范围与未决说明

- 本工单只交付 GGUF Q8_0 量化张量的只读 mmap 反量化与文本主干导入（embed_64 最短 64 桶、768 维、MRL 128/256/512/768）；不实现 Q4_K 等其他量化类型、混合量化变体扩展、MLX、长桶、生成、动态 MoE、远程媒体下载或宿主集成；modalities=["text"]，媒体塔不可用（请求明确 501）。
- 真实 Q8_0 源由 llama.cpp 量化器保留 per_layer_model_proj.weight 为 F16，因此 Q8_0 源图权重接受 Q8_0/F16/F32；嵌入表必须为 Q8_0，避免把不同源编码混入同一 source_dtype 缓存。
- 冷启动绝对耗时受共享主机 Core ML/ANE 争用影响；证据同时保留原始转换/编译/加载/就绪分项与负载分时，不将单次测速外推为无争用性能承诺。
