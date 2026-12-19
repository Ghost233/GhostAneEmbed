# T16c EmbeddingGemma 2 UD 混合精度保真证据（真实 Core ML / ANE 服务）

- 工单：GhostAneEmbed #21 [T16c] UD 混合精度保真（父项 Home Repo #13；用户故事 10、13）
- 分支：issue/21-t16c-ud-mixed-precision
- 采集时间：2026-12-19T05:15:53.078408+00:00
- 主机：Darwin 192.168.5.124 27.2.0 Darwin Kernel Version 27.2.0: Wed Oct 14 23:47:58 PDT 2026; root:xnu-13432.41.4~25/RELEASE_ARM64_T6050 arm64；sw_vers: ProductName:		macOS / ProductVersion:		27.2.1 / BuildVersion:		26B131
- 引擎 binary sha256：ef71d21e6c24560633aeccda6fc71afd2c2f241d2bfa5da4faa5e17f2c94959a；otool -L contains Python = False（t16c-ud-mixed-precision.otool-L.txt）。原生引擎运行时零 Python 依赖；Python 仅在仓库外参考/证据采集阶段使用。
- 汇总校验：155/155 PASS，失败 0；all_pass=True；inputs_unchanged=True。

## 输入版本与只读性

UD 测试源不入库：Unsloth 官方只读发布 `unsloth/embeddinggemma-2-GGUF` 的 UD 混合精度 GGUF 从 Hugging Face 只读下载到外部缓存；另由本机外部只读 llama-quantize 从只读 F16 源生成一个含 IQ4_NL/IQ4_XS 的 UD 风格混合源（仅外部测试源构造，不进入引擎构建/运行路径）：

    # 三个官方 Unsloth Dynamic 样本（字节数/SHA-256 见下表）
    curl -fL -o /Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-Q4_K_XL.gguf https://huggingface.co/unsloth/embeddinggemma-2-GGUF/resolve/main/embeddinggemma-2-UD-Q4_K_XL.gguf
    curl -fL -o /Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-Q5_K_XL.gguf https://huggingface.co/unsloth/embeddinggemma-2-GGUF/resolve/main/embeddinggemma-2-UD-Q5_K_XL.gguf
    curl -fL -o /Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-Q6_K_XL.gguf https://huggingface.co/unsloth/embeddinggemma-2-GGUF/resolve/main/embeddinggemma-2-UD-Q6_K_XL.gguf
    Q=/Users/ghost233/Library/Application Support/GhostModelDeck/engines/llama.cpp/v1.1.1/llama-quantize
    F16=/Volumes/外挂/lmstudio/models/unsloth/embeddinggemma-2-GGUF/embeddinggemma-2-F16.gguf
    $Q --tensor-type attn_v=IQ4_XS --tensor-type attn_q=IQ4_NL --tensor-type attn_output=IQ4_NL \
       --override-kv 'quantize.imatrix.entries_count=int:216' --override-kv 'quantize.imatrix.chunks_count=int:230' \
       $F16 /Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-IQ4_K_XL.gguf Q4_K_M 4
    chmod a-w /Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-{Q4_K_XL,Q5_K_XL,Q6_K_XL,IQ4_K_XL}.gguf

以下表格的源文件大小、inode、mtime_ns、SHA-256、实际混用张量类型、recipe 标识、按类型张量清单与超块计数均来自源快照与独立 Python 参考解析清单（reference manifest）；冷/热服务、60 次真实负载与全部派生拒绝仅写入 /tmp 稀疏副本和独立缓存目录。

| 源标签 | 文件 | 字节 | inode | mtime_ns | SHA-256 | source_dtype | 嵌入表 dtype | UD imatrix recipe | K 超块数 | IQ4 超块数 | Q8_0 超块数 | 前后状态 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| UD-Q4_K_XL | embeddinggemma-2-UD-Q4_K_XL.gguf | 175,673,856 | 30686342 | 1797650700240773216 | ea905fd08e8061db77a0031cbb5096d459d7cfd2bdd0ad2ba66e483f16719493 | ud-mixed-f32+q4_k+q5_k+q6_k+q8_0-gguf | Q4_K | True | {"Q2_K":0,"Q3_K":0,"Q4_K":983040,"Q5_K":24576,"Q6_K":1536} | {"IQ4_NL":0,"IQ4_XS":0} | 393216 | unchanged |
| UD-Q5_K_XL | embeddinggemma-2-UD-Q5_K_XL.gguf | 210,055,680 | 30692526 | 1797650885127830128 | a9d7a3b7eb421113f05e964e10882676f10fff83811b7876d5bb983db7c7ac41 | ud-mixed-f32+q5_k+q6_k+q8_0-gguf | Q5_K | True | {"Q2_K":0,"Q3_K":0,"Q4_K":0,"Q5_K":921600,"Q6_K":87552} | {"IQ4_NL":0,"IQ4_XS":0} | 393216 | unchanged |
| UD-Q6_K_XL | embeddinggemma-2-UD-Q6_K_XL.gguf | 248,812,032 | 30703892 | 1797651105907376681 | dc84f042bc3ffbe6122b3b38b2fb299d66f5f37b276c9d458db85d4a4f1e6ba3 | ud-mixed-f32+bf16+q6_k+q8_0-gguf | Q6_K | True | {"Q2_K":0,"Q3_K":0,"Q4_K":0,"Q5_K":0,"Q6_K":984576} | {"IQ4_NL":0,"IQ4_XS":0} | 393216 | unchanged |
| UD-IQ4_K_XL | embeddinggemma-2-UD-IQ4_K_XL.gguf | 180,687,232 | 30715619 | 1797651909129249379 | 30463a41ade041790ef57b09b0c0d7c048515b5d2b960f990da47e925f87eb00 | ud-mixed-f32+f16+q4_k+q6_k+iq4_nl+iq4_xs-gguf | Q4_K | True | {"Q2_K":0,"Q3_K":0,"Q4_K":843776,"Q5_K":0,"Q6_K":50688} | {"IQ4_NL":917504,"IQ4_XS":24576} | 0 | unchanged |

- 源快照前后一致 inputs_unchanged=True（.source-sha256-{before,after}.txt、.source-stat-{before,after}.txt）：全部源在冷转换+编译+加载、热命中、真实负载与全部派生拒绝运行后 inode/mtime_ns/size/SHA-256 均未变化。

## 原生只读实现、分块尺度与张量映射

- 原始 mmap：`gguf::MappedModel` 使用 `O_RDONLY + PROT_READ/MAP_PRIVATE`，解析 F32/F16/BF16/Q8_0、K 系列 Q2_K(10)/Q3_K(11)/Q4_K(12)/Q5_K(13)/Q6_K(14) 以及 T16c 新增 IQ4_NL(20)/IQ4_XS(23)；未知/不支持类型（Q8_1、Q8_K、Q4_0、IQ2_XXS 等）显式拒绝并点名张量、ggml type 名称/编号和支持集合。
- 超块尺度：QK_K=256 元素/超块，沿连续 ne[0] 维排列；每行 ne[0] 必须是 256 的倍数（Q8_0 仍是 32 的倍数）。每类超块字节数、FP16 scale 字段与反量化公式逐类原生实现：

| 类型 | ggml code | 超块字节 | 元素 | FP16 尺度字段 | 每类反量化公式（逐 16/32 元素子块） |
| --- | --- | --- | --- | --- | --- |
| Q2_K | 10 | 84 | 256 | d + dmin（尾部 offset 80/82） | dl=d*(sc&15), ml=dmin*(sc>>4); y=dl*(2-bit q)-ml; 2-bit q 按 shift 0/2/4/6 从 qs 低位提取 |
| Q3_K | 11 | 110 | 256 | d（尾部 offset 108） | 6-bit int8 scale-32；高 bit 来自 hmask 位 m=1<<bit，y=d*(scale-32)*(2-bit q - (hmask bit?0:4))；受保护 12 字节 scale 位域解包 |
| Q4_K | 12 | 144 | 256 | d + dmin（头部 offset 0/2） | get_scale_min_k4 6-bit sc/m 低位/高位解码；低 nibble y=d*sc*q-m，高 nibble 同样按 32 元素子块 |
| Q5_K | 13 | 176 | 256 | d + dmin（头部 offset 0/2） | 同 Q4_K 的 sc/m，加上 qh 的高位 bit u1=1<<(2g), u2=2<<(2g) 形成 5-bit q，y=d*sc*q-m |
| Q6_K | 14 | 210 | 256 | d（尾部 offset 208） | ql 低/高 nibble + qh 2-bit 高 2 位组成 6-bit q-32；int8 scales[16] 与 d 相乘，按 y[l+0/32/64/96] 映射 |
| IQ4_NL | 20 | 18 | 32 | d（头部 offset 0） | 16 字节 packed nibble；低 nibble 映射前 16 元素、高 nibble 映射后 16 元素；查表 kvalues_iq4nl[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}，y=d*table[nibble] |
| IQ4_XS | 23 | 136 | 256 | d（头部 offset 0）+ u16 scales_h + 4B scales_l | 8 组 32 元素：ls=((scales_l[ib/2]>>(4*(ib%2)))&15)\|(((scales_h>>(2*ib))&3)<<4)，dl=d*(ls-32)，每 16 字节 packed nibble 低/高分别映射前/后 16 元素，查表 kvalues_iq4nl；y=dl*table[nibble] |

- 校验：元素数必须被 256 整除；payload 不足 blocks×超块字节（截断）或越界/未对齐数据偏移在解析阶段拒绝；每个超块的 FP16 d（及 Q2_K/Q4_K/Q5_K 的 dmin）必须有限，Inf/NaN 拒绝并点名源类型、字段与 block 索引；零与次正规有限 scale 接受；所有输出值有限。
- 共享源与缓存隔离：`gemma_gguf_converter` 依据 `token_embd.weight` 实际类型判定 `source_dtype` 为 q2_k/q3_k/q4_k/q5_k/q6_k-gguf（以及原有 f16/bf16/q8_0-gguf）；嵌入表必须与源 dtype 一致，图权重接受 F32/F16/Q8_0 与 K 系列混合类型（真实 Q4_K_M 等保留 1 个 F16 `per_layer_model_proj.weight`），BF16 图权重仍明确拒绝。`GgufWeightSource::read_raw` 原样返回打包超块，由共享 `gemma_safetensors_converter` 原生解码为 FP32 后写入 FP16 ML Program 图权重和 BF16 外部嵌入表；`conversion_report.json` 记录逐类型张量数、K 超块/元素数与图权重计数，`CoreMlCacheConfig.source_dtype` 与源 SHA-256 指纹隔离缓存键。
- 映射：沿用 T15/T16a 的 23 条 canonical EmbeddingGemma 2 ↔ llama.cpp gemma-embedding2 张量名映射及 reversed GGUF 维序；每源 413 个源张量映射为 412 个图权重 + 1 个外部嵌入表，逐源实际转换报告计数与独立参考解析完全一致（见下表）。

### 逐源张量类型与转换报告对账

| 源 | 实际 source_dtype | 实际/预期源 tensor_type_counts 逐键一致 | 类型 | 实际/预期 K 超块计数一致 | K 块 | 实际 Q8_0 块 | 预期 Q8_0 块 | 嵌入表 dtype | 图权重张量 | 图权重元素 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| UD-Q4_K_XL | ud-mixed-f32+q4_k+q5_k+q6_k+q8_0-gguf | {"BF16":0,"F16":0,"F32":194,"IQ4_NL":0,"IQ4_XS":0,"Q2_K":0,"Q3_K":0,"Q4_K":169,"Q5_K":1,"Q6_K":1,"Q8_0":48} | MATCH | {"Q2_K":0,"Q3_K":0,"Q4_K":983040,"Q5_K":24576,"Q6_K":1536} | MATCH | 393216 | 393216 | Q4_K | 412 | 136784920 |
| UD-Q5_K_XL | ud-mixed-f32+q5_k+q6_k+q8_0-gguf | {"BF16":0,"F16":0,"F32":194,"IQ4_NL":0,"IQ4_XS":0,"Q2_K":0,"Q3_K":0,"Q4_K":0,"Q5_K":145,"Q6_K":26,"Q8_0":48} | MATCH | {"Q2_K":0,"Q3_K":0,"Q4_K":0,"Q5_K":921600,"Q6_K":87552} | MATCH | 393216 | 393216 | Q5_K | 412 | 136784920 |
| UD-Q6_K_XL | ud-mixed-f32+bf16+q6_k+q8_0-gguf | {"BF16":1,"F16":0,"F32":194,"IQ4_NL":0,"IQ4_XS":0,"Q2_K":0,"Q3_K":0,"Q4_K":0,"Q5_K":0,"Q6_K":170,"Q8_0":48} | MATCH | {"Q2_K":0,"Q3_K":0,"Q4_K":0,"Q5_K":0,"Q6_K":984576} | MATCH | 393216 | 393216 | Q6_K | 412 | 136784920 |
| UD-IQ4_K_XL | ud-mixed-f32+f16+q4_k+q6_k+iq4_nl+iq4_xs-gguf | {"BF16":0,"F16":1,"F32":194,"IQ4_NL":48,"IQ4_XS":24,"Q2_K":0,"Q3_K":0,"Q4_K":133,"Q5_K":0,"Q6_K":13,"Q8_0":0} | MATCH | {"Q2_K":0,"Q3_K":0,"Q4_K":843776,"Q5_K":0,"Q6_K":50688} | MATCH | 0 | 0 | Q4_K | 412 | 136784920 |

### 按张量清单核对未量化部分、混合类型与转换报告

独立参考 manifest 的 `source.tensor_names_by_type` 逐张量列出 413 个 GGUF 张量的实际 dtype；转换报告的 `source_details.tensors` 逐项记录 name/dtype/elements/byte_size/dimensions。采集器逐项比对 413 条名称与 dtype 完全一致，并逐键核对 `tensor_type_counts`、`k_quant_blocks/elements`、`iq4_blocks/elements`、`q8_0_blocks/elements` 与 `weights` 图权重计数（减去 1 个外部嵌入表）。以下列出各源未量化/高精度以及 Q8_0/IQ4 张量清单（完整 413 条逐张量记录见 JSON 的 `references.<label>.source.tensor_names_by_type` 与 `sources[].conversion_report.source_details.tensors`）。

- **UD-Q4_K_XL**（ud-mixed-f32+q4_k+q5_k+q6_k+q8_0-gguf，imatrix_recipe=True）：F32=194, F16=0, BF16=0, Q8_0=48, IQ4_NL=0, IQ4_XS=0；未量化/高精度张量：F16=[]，BF16=[]，F32 为全部 194 个 norm/scale 张量（名称见 JSON）；Q8_0 前 8 项=['blk.0.inp_gate.weight', 'blk.0.proj.weight', 'blk.1.inp_gate.weight', 'blk.1.proj.weight', 'blk.10.inp_gate.weight', 'blk.10.proj.weight', 'blk.11.inp_gate.weight', 'blk.11.proj.weight']；IQ4_NL 前 8 项=[]；IQ4_XS 前 8 项=[]。
- **UD-Q5_K_XL**（ud-mixed-f32+q5_k+q6_k+q8_0-gguf，imatrix_recipe=True）：F32=194, F16=0, BF16=0, Q8_0=48, IQ4_NL=0, IQ4_XS=0；未量化/高精度张量：F16=[]，BF16=[]，F32 为全部 194 个 norm/scale 张量（名称见 JSON）；Q8_0 前 8 项=['blk.0.inp_gate.weight', 'blk.0.proj.weight', 'blk.1.inp_gate.weight', 'blk.1.proj.weight', 'blk.10.inp_gate.weight', 'blk.10.proj.weight', 'blk.11.inp_gate.weight', 'blk.11.proj.weight']；IQ4_NL 前 8 项=[]；IQ4_XS 前 8 项=[]。
- **UD-Q6_K_XL**（ud-mixed-f32+bf16+q6_k+q8_0-gguf，imatrix_recipe=True）：F32=194, F16=0, BF16=1, Q8_0=48, IQ4_NL=0, IQ4_XS=0；未量化/高精度张量：F16=[]，BF16=['per_layer_model_proj.weight']，F32 为全部 194 个 norm/scale 张量（名称见 JSON）；Q8_0 前 8 项=['blk.0.inp_gate.weight', 'blk.0.proj.weight', 'blk.1.inp_gate.weight', 'blk.1.proj.weight', 'blk.10.inp_gate.weight', 'blk.10.proj.weight', 'blk.11.inp_gate.weight', 'blk.11.proj.weight']；IQ4_NL 前 8 项=[]；IQ4_XS 前 8 项=[]。
- **UD-IQ4_K_XL**（ud-mixed-f32+f16+q4_k+q6_k+iq4_nl+iq4_xs-gguf，imatrix_recipe=True）：F32=194, F16=1, BF16=0, Q8_0=0, IQ4_NL=48, IQ4_XS=24；未量化/高精度张量：F16=['per_layer_model_proj.weight']，BF16=[]，F32 为全部 194 个 norm/scale 张量（名称见 JSON）；Q8_0 前 8 项=[]；IQ4_NL 前 8 项=['blk.0.attn_output.weight', 'blk.0.attn_q.weight', 'blk.1.attn_output.weight', 'blk.1.attn_q.weight', 'blk.10.attn_output.weight', 'blk.10.attn_q.weight', 'blk.11.attn_output.weight', 'blk.11.attn_q.weight']；IQ4_XS 前 8 项=['blk.0.attn_v.weight', 'blk.1.attn_v.weight', 'blk.10.attn_v.weight', 'blk.11.attn_v.weight', 'blk.12.attn_v.weight', 'blk.13.attn_v.weight', 'blk.14.attn_v.weight', 'blk.15.attn_v.weight']。

---

## 分源真实进程结果（冷转换+编译加载、热缓存命中、同源向量与官方对照）

### UD-Q4_K_XL（ud-mixed-f32+q4_k+q5_k+q6_k+q8_0-gguf）

- 源：/Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-Q4_K_XL.gguf；实际档位：source_dtype=ud-mixed-f32+q4_k+q5_k+q6_k+q8_0-gguf、requested_quant=original、effective_profile=fp16、profile=fp16、compute_units=cpuAndNeuralEngine、function=embed_64、bucket=64 tokens、output_dimensions=768、MRL=[128, 256, 512, 768]、modalities=["text"]。
- 权重转换路线：weight_conversion=ud-mixed-f32+q4_k+q5_k+q6_k+q8_0-gguf-to-coreml-fp16+bf16-embedding-table；report=t16c-ud-mixed-precision.ud_q4_k_xl.conversion-report.json，缓存条目 /Volumes/外挂/cache/ghostane-t16c-cache/ud_q4_k_xl/coreml/2a0953b53db4d0523ecb891344a3843ce977feb9171363754da81d8110e89682，manifest=t16c-ud-mixed-precision.ud_q4_k_xl.manifest.json，cache_key=2a0953b53db4d0523ecb891344a3843ce977feb9171363754da81d8110e89682。
- 转换报告图权重：weights={tensors:412, elements:136784920, f32:194, f16:0, bf16:0, q8_0:48, iq4_nl:0, iq4_xs:0, q2_k:0, q3_k:0, q4_k:168, q5_k:1, q6_k:1, overflow:0, nonfinite:0, max_abs:87.5}；嵌入表源 dtype=Q4_K -> bfloat16（268435456 字节，非有限 0）。

| 阶段 | 就绪耗时 ms | /health 503 loading 采样 | 缓存决策 | compile_calls | compile_ms | load_ms | cache total_ms | 转换决策 | conversion_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 冷启动（转换+编译+加载） | 67351.9 | 2683 | miss / compile | 1 | 1804.287 | 27823.686 | 64770.942 | generated / calls=1 | 6374.510 |
| 热缓存命中 | 5576.3 | 179 | hit / load | 0 | 0.000 | 222.589 | 3833.256 | cache-hit / calls=0 | 0.000 |

- 冷/热日志原文：t16c-ud-mixed-precision.ud_q4_k_xl.cold.log / t16c-ud-mixed-precision.ud_q4_k_xl.warm.log；冷启动日志转换行：`ghost-ane-embed: gemma gguf conversion decision=generated calls=1 conversion_ms=6374.510 report=/Volumes/外挂/cache/ghostane-t16c-cache/ud_q4_k_xl/coreml/2a0953b53db4d0523ecb891344a3843ce977feb9171363754da81d8110e89682/conversion_report.json source_dtype=ud-mixed-f32+q4_k+q5_k+q6_k+q8_0-gguf source_gguf_sha256=ea905fd08e8061db77a0031cbb5096d459d7cfd2bdd0ad2ba66e483f16719493 weight_tensors=412 weight_elements=136784920 overflow=0 nonfinite=0 max_abs=87.5 ops=4784 blobs=401 model_bytes=585647 weight_bytes=273791616`；热启动 manifest 字节未变（True），冷/热首个向量最大绝对差 0.000000000。
- 同源 CPU FP32 反量化参考（门限 0.995）：冷 9/9 原生 + 36/36 MRL PASS（native_min_cosine=0.999980577137，MRL 逐维最小 {"128": 0.9999892766616995, "256": 0.9999829194251556, "512": 0.9999811231255549, "768": 0.9999805771371533}）；热 9/9 + 36/36 PASS（native_min_cosine=0.999980577137）。
- 官方高精度参考对照（仅记录，不作为量化源门限）：冷原生最小余弦 0.981090090730、MRL 逐维 {"128": 0.9897839786114216, "256": 0.9846023032605595, "512": 0.9816891402486951, "768": 0.9810900907304331}；热原生最小余弦 0.981090090730。
- /tokenize 43/43、/detokenize 101/101 逐项一致；77-token 超长拒绝：HTTP 400，结果 PASS。

#### 原生 768 维（同源 CPU FP32 反量化参考，冷启动）

| case | 输入 | 预期（门限/tokens/维） | 实际 HTTP | 实际 tokens | 实际维 | 有限 | L2 范数 | 余弦 | 最大绝对差 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | cos>=0.995, tokens=4, dim=768 | 200 | 4 | 768 | True | 1.000000000 | 0.999995525409 | 0.000310839 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | cos>=0.995, tokens=12, dim=768 | 200 | 12 | 768 | True | 0.999999998 | 0.999980577137 | 0.000778718 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | cos>=0.995, tokens=8, dim=768 | 200 | 8 | 768 | True | 0.999999999 | 0.999995603534 | 0.000383995 | PASS |
| text-code | def add(a, b):\n    return a + b\n | cos>=0.995, tokens=16, dim=768 | 200 | 16 | 768 | True | 0.999999997 | 0.999991574765 | 0.000541521 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | cos>=0.995, tokens=22, dim=768 | 200 | 22 | 768 | True | 0.999999999 | 0.999994288214 | 0.000507615 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | cos>=0.995, tokens=16, dim=768 | 200 | 16 | 768 | True | 1.000000005 | 0.999997239294 | 0.000280855 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | cos>=0.995, tokens=18, dim=768 | 200 | 18 | 768 | True | 1.000000004 | 0.999993339330 | 0.000416029 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | cos>=0.995, tokens=53, dim=768 | 200 | 53 | 768 | True | 1.000000001 | 0.999995699566 | 0.000365822 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | cos>=0.995, tokens=64, dim=768 | 200 | 64 | 768 | True | 1.000000001 | 0.999995538157 | 0.000428107 | PASS |

#### MRL 128/256/512/768（同源 CPU FP32 反量化参考，冷启动，36 项）

| case | 输入 | dim | 预期 cos 门限 | 实际 HTTP | 实际维 | 有限 | L2 范数 | 余弦 | 最大绝对差 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | 128 | 0.995 | 200 | 128 | True | 1.000000006 | 0.999997973684 | 0.000459962 | PASS |
| text-en-short | hello world | 256 | 0.995 | 200 | 256 | True | 1.000000007 | 0.999996469177 | 0.000429856 | PASS |
| text-en-short | hello world | 512 | 0.995 | 200 | 512 | True | 0.999999999 | 0.999995674025 | 0.000350589 | PASS |
| text-en-short | hello world | 768 | 0.995 | 200 | 768 | True | 1.000000000 | 0.999995525409 | 0.000310839 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 128 | 0.995 | 200 | 128 | True | 0.999999996 | 0.999989276662 | 0.001083776 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 256 | 0.995 | 200 | 256 | True | 1.000000017 | 0.999982919425 | 0.001092575 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 512 | 0.995 | 200 | 512 | True | 0.999999998 | 0.999981123126 | 0.000880063 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 768 | 0.995 | 200 | 768 | True | 0.999999998 | 0.999980577137 | 0.000778718 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 128 | 0.995 | 200 | 128 | True | 0.999999997 | 0.999997458114 | 0.000682488 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 256 | 0.995 | 200 | 256 | True | 1.000000005 | 0.999996172192 | 0.000563718 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 512 | 0.995 | 200 | 512 | True | 1.000000002 | 0.999995674502 | 0.000438333 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 768 | 0.995 | 200 | 768 | True | 0.999999999 | 0.999995603534 | 0.000383995 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 128 | 0.995 | 200 | 128 | True | 0.999999992 | 0.999995570321 | 0.000679657 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 256 | 0.995 | 200 | 256 | True | 0.999999990 | 0.999993163973 | 0.000607844 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 512 | 0.995 | 200 | 512 | True | 1.000000007 | 0.999991699497 | 0.000616830 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 768 | 0.995 | 200 | 768 | True | 0.999999997 | 0.999991574765 | 0.000541521 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 128 | 0.995 | 200 | 128 | True | 0.999999992 | 0.999996078729 | 0.000716172 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 256 | 0.995 | 200 | 256 | True | 0.999999995 | 0.999994982517 | 0.000730261 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 512 | 0.995 | 200 | 512 | True | 0.999999996 | 0.999994653603 | 0.000577327 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 768 | 0.995 | 200 | 768 | True | 0.999999999 | 0.999994288214 | 0.000507615 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 128 | 0.995 | 200 | 128 | True | 0.999999982 | 0.999998560712 | 0.000429340 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 256 | 0.995 | 200 | 256 | True | 0.999999997 | 0.999997773999 | 0.000411425 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 512 | 0.995 | 200 | 512 | True | 1.000000010 | 0.999997300629 | 0.000325516 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 768 | 0.995 | 200 | 768 | True | 1.000000005 | 0.999997239294 | 0.000280855 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 128 | 0.995 | 200 | 128 | True | 0.999999993 | 0.999995927249 | 0.000630977 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 256 | 0.995 | 200 | 256 | True | 0.999999998 | 0.999994483922 | 0.000538392 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 512 | 0.995 | 200 | 512 | True | 0.999999995 | 0.999993543917 | 0.000472108 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 768 | 0.995 | 200 | 768 | True | 1.000000004 | 0.999993339330 | 0.000416029 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 128 | 0.995 | 200 | 128 | True | 0.999999996 | 0.999997583854 | 0.000558227 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 256 | 0.995 | 200 | 256 | True | 1.000000003 | 0.999996227861 | 0.000517681 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 512 | 0.995 | 200 | 512 | True | 1.000000000 | 0.999995912266 | 0.000415449 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 768 | 0.995 | 200 | 768 | True | 1.000000001 | 0.999995699566 | 0.000365822 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 128 | 0.995 | 200 | 128 | True | 0.999999997 | 0.999997058102 | 0.000712484 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 256 | 0.995 | 200 | 256 | True | 1.000000016 | 0.999996086376 | 0.000607908 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 512 | 0.995 | 200 | 512 | True | 1.000000002 | 0.999995719636 | 0.000483640 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 768 | 0.995 | 200 | 768 | True | 1.000000001 | 0.999995538157 | 0.000428107 | PASS |

#### 官方高精度参考对照记录（冷启动，量化源仅记录实际偏差，不要求官方 >=0.999）

| case | 输入 | 官方原生余弦 | 官方原生最大绝对差 | 官方 MRL128 | 官方 MRL256 | 官方 MRL512 | 官方 MRL768 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | 0.996216161343 | 0.010015318 | 0.997955829444 | 0.997018106667 | 0.996328582860 | 0.996216161343 |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 0.981090090730 | 0.020385547 | 0.989783978611 | 0.984602303261 | 0.981689140249 | 0.981090090730 |
| text-zh-basic | 北京今天的天气怎么样？ | 0.997534822829 | 0.008557183 | 0.998402673058 | 0.997828007995 | 0.997593549499 | 0.997534822829 |
| text-code | def add(a, b):\n    return a + b\n | 0.988556653117 | 0.021996584 | 0.993530572512 | 0.989897437683 | 0.988503590758 | 0.988556653117 |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 0.995317227681 | 0.011776213 | 0.996413748215 | 0.995574766037 | 0.995438283315 | 0.995317227681 |
| text-raw-literal | task: search result \| query: What is the capital of France? | 0.996794314991 | 0.008918125 | 0.998176815511 | 0.997288639033 | 0.996863238043 | 0.996794314991 |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 0.994665150599 | 0.013071696 | 0.997220913369 | 0.995510035899 | 0.995017832660 | 0.994665150599 |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 0.995928657963 | 0.011929612 | 0.997792788992 | 0.996514444107 | 0.996005240648 | 0.995928657963 |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 0.994562758922 | 0.012252377 | 0.996620212533 | 0.995732117407 | 0.995197418283 | 0.994562758922 |

#### 执行分布、负载、内存与 ANE 归属

- 执行分布：`ghost-ane-embed: compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000`（主干 Neural Engine 权重 1.000000，CPU 承载嵌入表查表/输入准备，不冒充纯 CPU 为 ANE）。
- 60 次真实 /v1/embeddings 负载（128/256/512/768 与默认维轮转）：all_http_200=True，总耗时 401.4 ms，均值 6.690 ms，p50 6.650 ms，p95 7.157 ms，max 7.963 ms；240 tokens，墙钟 0.745 s，有效吞吐 80.53 req/s / 322.11 prompt-tokens/s；峰值 RSS 98560 KiB、峰值物理足迹 128609 KiB（libproc proc_pid_rusage(RUSAGE_INFO_V0).ri_resident_size (ps unavailable)）。
- 运行期 H1xANELoadBalancer 原始快照：t16c-ud-mixed-precision.ud_q4_k_xl.ane-ioreg-during.txt；service pid 6575 归属命中 True："IOUserClientCreator" = "pid 6575, ghost-ane-embed"。硬件节点：t16c-ud-mixed-precision.ane-ioreg-H11ANEIn.txt。
- 服务收尾：冷退出码 0（clean=True）；热退出码 0（clean=True）。

---

### UD-Q5_K_XL（ud-mixed-f32+q5_k+q6_k+q8_0-gguf）

- 源：/Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-Q5_K_XL.gguf；实际档位：source_dtype=ud-mixed-f32+q5_k+q6_k+q8_0-gguf、requested_quant=original、effective_profile=fp16、profile=fp16、compute_units=cpuAndNeuralEngine、function=embed_64、bucket=64 tokens、output_dimensions=768、MRL=[128, 256, 512, 768]、modalities=["text"]。
- 权重转换路线：weight_conversion=ud-mixed-f32+q5_k+q6_k+q8_0-gguf-to-coreml-fp16+bf16-embedding-table；report=t16c-ud-mixed-precision.ud_q5_k_xl.conversion-report.json，缓存条目 /Volumes/外挂/cache/ghostane-t16c-cache/ud_q5_k_xl/coreml/f4d528378e50b18618f3fecc61df287ea3e52cc6cd8cd62aabade58ac06bf6bd，manifest=t16c-ud-mixed-precision.ud_q5_k_xl.manifest.json，cache_key=f4d528378e50b18618f3fecc61df287ea3e52cc6cd8cd62aabade58ac06bf6bd。
- 转换报告图权重：weights={tensors:412, elements:136784920, f32:194, f16:0, bf16:0, q8_0:48, iq4_nl:0, iq4_xs:0, q2_k:0, q3_k:0, q4_k:0, q5_k:144, q6_k:26, overflow:0, nonfinite:0, max_abs:87.5}；嵌入表源 dtype=Q5_K -> bfloat16（268435456 字节，非有限 0）。

| 阶段 | 就绪耗时 ms | /health 503 loading 采样 | 缓存决策 | compile_calls | compile_ms | load_ms | cache total_ms | 转换决策 | conversion_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 冷启动（转换+编译+加载） | 80355.7 | 3107 | miss / compile | 1 | 798.574 | 32592.637 | 77990.037 | generated / calls=1 | 4482.420 |
| 热缓存命中 | 7926.3 | 260 | hit / load | 0 | 0.000 | 468.487 | 5324.431 | cache-hit / calls=0 | 0.000 |

- 冷/热日志原文：t16c-ud-mixed-precision.ud_q5_k_xl.cold.log / t16c-ud-mixed-precision.ud_q5_k_xl.warm.log；冷启动日志转换行：`ghost-ane-embed: gemma gguf conversion decision=generated calls=1 conversion_ms=4482.420 report=/Volumes/外挂/cache/ghostane-t16c-cache/ud_q5_k_xl/coreml/f4d528378e50b18618f3fecc61df287ea3e52cc6cd8cd62aabade58ac06bf6bd/conversion_report.json source_dtype=ud-mixed-f32+q5_k+q6_k+q8_0-gguf source_gguf_sha256=a9d7a3b7eb421113f05e964e10882676f10fff83811b7876d5bb983db7c7ac41 weight_tensors=412 weight_elements=136784920 overflow=0 nonfinite=0 max_abs=87.5 ops=4784 blobs=401 model_bytes=585647 weight_bytes=273791616`；热启动 manifest 字节未变（True），冷/热首个向量最大绝对差 0.000000000。
- 同源 CPU FP32 反量化参考（门限 0.995）：冷 9/9 原生 + 36/36 MRL PASS（native_min_cosine=0.999981440913，MRL 逐维最小 {"128": 0.9999896859333971, "256": 0.9999860967887313, "512": 0.9999823986312265, "768": 0.9999814409129115}）；热 9/9 + 36/36 PASS（native_min_cosine=0.999981440913）。
- 官方高精度参考对照（仅记录，不作为量化源门限）：冷原生最小余弦 0.993248405106、MRL 逐维 {"128": 0.9959530555105749, "256": 0.9944520569008631, "512": 0.9933844198907354, "768": 0.9932484051059932}；热原生最小余弦 0.993248405106。
- /tokenize 43/43、/detokenize 101/101 逐项一致；77-token 超长拒绝：HTTP 400，结果 PASS。

#### 原生 768 维（同源 CPU FP32 反量化参考，冷启动）

| case | 输入 | 预期（门限/tokens/维） | 实际 HTTP | 实际 tokens | 实际维 | 有限 | L2 范数 | 余弦 | 最大绝对差 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | cos>=0.995, tokens=4, dim=768 | 200 | 4 | 768 | True | 1.000000000 | 0.999995586672 | 0.000365009 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | cos>=0.995, tokens=12, dim=768 | 200 | 12 | 768 | True | 1.000000000 | 0.999981440913 | 0.000749949 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | cos>=0.995, tokens=8, dim=768 | 200 | 8 | 768 | True | 1.000000003 | 0.999995822042 | 0.000393327 | PASS |
| text-code | def add(a, b):\n    return a + b\n | cos>=0.995, tokens=16, dim=768 | 200 | 16 | 768 | True | 1.000000003 | 0.999991643478 | 0.000439239 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | cos>=0.995, tokens=22, dim=768 | 200 | 22 | 768 | True | 1.000000000 | 0.999995275177 | 0.000403678 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | cos>=0.995, tokens=16, dim=768 | 200 | 16 | 768 | True | 1.000000004 | 0.999996497967 | 0.000278303 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | cos>=0.995, tokens=18, dim=768 | 200 | 18 | 768 | True | 0.999999994 | 0.999992410182 | 0.000565023 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | cos>=0.995, tokens=53, dim=768 | 200 | 53 | 768 | True | 0.999999996 | 0.999995368009 | 0.000388145 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | cos>=0.995, tokens=64, dim=768 | 200 | 64 | 768 | True | 1.000000000 | 0.999995609612 | 0.000385273 | PASS |

#### MRL 128/256/512/768（同源 CPU FP32 反量化参考，冷启动，36 项）

| case | 输入 | dim | 预期 cos 门限 | 实际 HTTP | 实际维 | 有限 | L2 范数 | 余弦 | 最大绝对差 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | 128 | 0.995 | 200 | 128 | True | 1.000000005 | 0.999997821214 | 0.000566974 | PASS |
| text-en-short | hello world | 256 | 0.995 | 200 | 256 | True | 0.999999991 | 0.999996553181 | 0.000506514 | PASS |
| text-en-short | hello world | 512 | 0.995 | 200 | 512 | True | 0.999999999 | 0.999995914004 | 0.000411820 | PASS |
| text-en-short | hello world | 768 | 0.995 | 200 | 768 | True | 1.000000000 | 0.999995586672 | 0.000365009 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 128 | 0.995 | 200 | 128 | True | 0.999999986 | 0.999989685933 | 0.001009621 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 256 | 0.995 | 200 | 256 | True | 0.999999986 | 0.999986096789 | 0.000899566 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 512 | 0.995 | 200 | 512 | True | 0.999999998 | 0.999982398631 | 0.000849873 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 768 | 0.995 | 200 | 768 | True | 1.000000000 | 0.999981440913 | 0.000749949 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 128 | 0.995 | 200 | 128 | True | 0.999999998 | 0.999997711065 | 0.000624493 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 256 | 0.995 | 200 | 256 | True | 0.999999999 | 0.999996527635 | 0.000545315 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 512 | 0.995 | 200 | 512 | True | 1.000000001 | 0.999996071193 | 0.000444781 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 768 | 0.995 | 200 | 768 | True | 1.000000003 | 0.999995822042 | 0.000393327 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 128 | 0.995 | 200 | 128 | True | 1.000000008 | 0.999995383146 | 0.000769004 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 256 | 0.995 | 200 | 256 | True | 1.000000014 | 0.999993223086 | 0.000630416 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 512 | 0.995 | 200 | 512 | True | 1.000000005 | 0.999992356147 | 0.000497058 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 768 | 0.995 | 200 | 768 | True | 1.000000003 | 0.999991643478 | 0.000439239 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 128 | 0.995 | 200 | 128 | True | 1.000000022 | 0.999996943262 | 0.000720929 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 256 | 0.995 | 200 | 256 | True | 1.000000005 | 0.999995883140 | 0.000580579 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 512 | 0.995 | 200 | 512 | True | 0.999999996 | 0.999995441371 | 0.000457339 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 768 | 0.995 | 200 | 768 | True | 1.000000000 | 0.999995275177 | 0.000403678 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 128 | 0.995 | 200 | 128 | True | 0.999999983 | 0.999997662940 | 0.000458955 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 256 | 0.995 | 200 | 256 | True | 0.999999995 | 0.999996807239 | 0.000399620 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 512 | 0.995 | 200 | 512 | True | 1.000000006 | 0.999996444024 | 0.000323907 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 768 | 0.995 | 200 | 768 | True | 1.000000004 | 0.999996497967 | 0.000278303 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 128 | 0.995 | 200 | 128 | True | 1.000000016 | 0.999995659267 | 0.000826225 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 256 | 0.995 | 200 | 256 | True | 0.999999995 | 0.999993705354 | 0.000725597 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 512 | 0.995 | 200 | 512 | True | 1.000000001 | 0.999992570648 | 0.000651732 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 768 | 0.995 | 200 | 768 | True | 0.999999994 | 0.999992410182 | 0.000565023 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 128 | 0.995 | 200 | 128 | True | 1.000000008 | 0.999997083217 | 0.000504818 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 256 | 0.995 | 200 | 256 | True | 0.999999989 | 0.999996068019 | 0.000504136 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 512 | 0.995 | 200 | 512 | True | 1.000000006 | 0.999995481292 | 0.000437498 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 768 | 0.995 | 200 | 768 | True | 0.999999996 | 0.999995368009 | 0.000388145 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 128 | 0.995 | 200 | 128 | True | 1.000000011 | 0.999997847395 | 0.000642665 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 256 | 0.995 | 200 | 256 | True | 1.000000004 | 0.999996515989 | 0.000540772 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 512 | 0.995 | 200 | 512 | True | 1.000000008 | 0.999995875715 | 0.000435215 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 768 | 0.995 | 200 | 768 | True | 1.000000000 | 0.999995609612 | 0.000385273 | PASS |

#### 官方高精度参考对照记录（冷启动，量化源仅记录实际偏差，不要求官方 >=0.999）

| case | 输入 | 官方原生余弦 | 官方原生最大绝对差 | 官方 MRL128 | 官方 MRL256 | 官方 MRL512 | 官方 MRL768 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | 0.999272859970 | 0.004503484 | 0.999642064831 | 0.999441477107 | 0.999337364231 | 0.999272859970 |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 0.993248405106 | 0.013364580 | 0.995953055511 | 0.994452056901 | 0.993384419891 | 0.993248405106 |
| text-zh-basic | 北京今天的天气怎么样？ | 0.999089707664 | 0.004581586 | 0.999530441459 | 0.999240408660 | 0.999133986007 | 0.999089707664 |
| text-code | def add(a, b):\n    return a + b\n | 0.996520221926 | 0.009204479 | 0.998135932437 | 0.997253262527 | 0.996839646335 | 0.996520221926 |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 0.998795762617 | 0.005414743 | 0.999263805815 | 0.998904412590 | 0.998844925984 | 0.998795762617 |
| text-raw-literal | task: search result \| query: What is the capital of France? | 0.999378517499 | 0.004039362 | 0.999656327920 | 0.999439553777 | 0.999380355301 | 0.999378517499 |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 0.998681831836 | 0.005870182 | 0.999271443776 | 0.998850599546 | 0.998748190211 | 0.998681831836 |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 0.998652338270 | 0.006741971 | 0.999066888158 | 0.998787774520 | 0.998682562150 | 0.998652338270 |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 0.998581263961 | 0.008567478 | 0.998979239665 | 0.998711276014 | 0.998614820738 | 0.998581263961 |

#### 执行分布、负载、内存与 ANE 归属

- 执行分布：`ghost-ane-embed: compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000`（主干 Neural Engine 权重 1.000000，CPU 承载嵌入表查表/输入准备，不冒充纯 CPU 为 ANE）。
- 60 次真实 /v1/embeddings 负载（128/256/512/768 与默认维轮转）：all_http_200=True，总耗时 464.3 ms，均值 7.738 ms，p50 7.536 ms，p95 9.828 ms，max 10.921 ms；240 tokens，墙钟 0.960 s，有效吞吐 62.53 req/s / 250.11 prompt-tokens/s；峰值 RSS 102720 KiB、峰值物理足迹 127345 KiB（libproc proc_pid_rusage(RUSAGE_INFO_V0).ri_resident_size (ps unavailable)）。
- 运行期 H1xANELoadBalancer 原始快照：t16c-ud-mixed-precision.ud_q5_k_xl.ane-ioreg-during.txt；service pid 8351 归属命中 True："IOUserClientCreator" = "pid 8351, ghost-ane-embed"。硬件节点：t16c-ud-mixed-precision.ane-ioreg-H11ANEIn.txt。
- 服务收尾：冷退出码 0（clean=True）；热退出码 0（clean=True）。

---

### UD-Q6_K_XL（ud-mixed-f32+bf16+q6_k+q8_0-gguf）

- 源：/Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-Q6_K_XL.gguf；实际档位：source_dtype=ud-mixed-f32+bf16+q6_k+q8_0-gguf、requested_quant=original、effective_profile=fp16、profile=fp16、compute_units=cpuAndNeuralEngine、function=embed_64、bucket=64 tokens、output_dimensions=768、MRL=[128, 256, 512, 768]、modalities=["text"]。
- 权重转换路线：weight_conversion=ud-mixed-f32+bf16+q6_k+q8_0-gguf-to-coreml-fp16+bf16-embedding-table；report=t16c-ud-mixed-precision.ud_q6_k_xl.conversion-report.json，缓存条目 /Volumes/外挂/cache/ghostane-t16c-cache/ud_q6_k_xl/coreml/feb94a4bd1684fb544e110d23127228e2ac40b5753c03274ac2a150b4eac04d7，manifest=t16c-ud-mixed-precision.ud_q6_k_xl.manifest.json，cache_key=feb94a4bd1684fb544e110d23127228e2ac40b5753c03274ac2a150b4eac04d7。
- 转换报告图权重：weights={tensors:412, elements:136784920, f32:194, f16:0, bf16:1, q8_0:48, iq4_nl:0, iq4_xs:0, q2_k:0, q3_k:0, q4_k:0, q5_k:0, q6_k:169, overflow:0, nonfinite:0, max_abs:87.5}；嵌入表源 dtype=Q6_K -> bfloat16（268435456 字节，非有限 0）。

| 阶段 | 就绪耗时 ms | /health 503 loading 采样 | 缓存决策 | compile_calls | compile_ms | load_ms | cache total_ms | 转换决策 | conversion_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 冷启动（转换+编译+加载） | 59072.4 | 2369 | miss / compile | 1 | 761.183 | 22136.606 | 56621.422 | generated / calls=1 | 3935.041 |
| 热缓存命中 | 3705.5 | 111 | hit / load | 0 | 0.000 | 144.200 | 2033.034 | cache-hit / calls=0 | 0.000 |

- 冷/热日志原文：t16c-ud-mixed-precision.ud_q6_k_xl.cold.log / t16c-ud-mixed-precision.ud_q6_k_xl.warm.log；冷启动日志转换行：`ghost-ane-embed: gemma gguf conversion decision=generated calls=1 conversion_ms=3935.041 report=/Volumes/外挂/cache/ghostane-t16c-cache/ud_q6_k_xl/coreml/feb94a4bd1684fb544e110d23127228e2ac40b5753c03274ac2a150b4eac04d7/conversion_report.json source_dtype=ud-mixed-f32+bf16+q6_k+q8_0-gguf source_gguf_sha256=dc84f042bc3ffbe6122b3b38b2fb299d66f5f37b276c9d458db85d4a4f1e6ba3 weight_tensors=412 weight_elements=136784920 overflow=0 nonfinite=0 max_abs=87.5 ops=4784 blobs=401 model_bytes=585647 weight_bytes=273791616`；热启动 manifest 字节未变（True），冷/热首个向量最大绝对差 0.000000000。
- 同源 CPU FP32 反量化参考（门限 0.995）：冷 9/9 原生 + 36/36 MRL PASS（native_min_cosine=0.999982898555，MRL 逐维最小 {"128": 0.9999913040306216, "256": 0.9999853463264532, "512": 0.9999839285831753, "768": 0.999982898555485}）；热 9/9 + 36/36 PASS（native_min_cosine=0.999982898555）。
- 官方高精度参考对照（仅记录，不作为量化源门限）：冷原生最小余弦 0.997775262095、MRL 逐维 {"128": 0.9986310939164713, "256": 0.9979831273930702, "512": 0.9978874677159156, "768": 0.9977752620950917}；热原生最小余弦 0.997775262095。
- /tokenize 43/43、/detokenize 101/101 逐项一致；77-token 超长拒绝：HTTP 400，结果 PASS。

#### 原生 768 维（同源 CPU FP32 反量化参考，冷启动）

| case | 输入 | 预期（门限/tokens/维） | 实际 HTTP | 实际 tokens | 实际维 | 有限 | L2 范数 | 余弦 | 最大绝对差 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | cos>=0.995, tokens=4, dim=768 | 200 | 4 | 768 | True | 1.000000004 | 0.999995473217 | 0.000393361 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | cos>=0.995, tokens=12, dim=768 | 200 | 12 | 768 | True | 1.000000000 | 0.999982898555 | 0.000832770 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | cos>=0.995, tokens=8, dim=768 | 200 | 8 | 768 | True | 0.999999997 | 0.999996227391 | 0.000323489 | PASS |
| text-code | def add(a, b):\n    return a + b\n | cos>=0.995, tokens=16, dim=768 | 200 | 16 | 768 | True | 1.000000000 | 0.999991746028 | 0.000588875 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | cos>=0.995, tokens=22, dim=768 | 200 | 22 | 768 | True | 1.000000001 | 0.999994059038 | 0.000423133 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | cos>=0.995, tokens=16, dim=768 | 200 | 16 | 768 | True | 0.999999998 | 0.999996962290 | 0.000338301 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | cos>=0.995, tokens=18, dim=768 | 200 | 18 | 768 | True | 0.999999999 | 0.999992737993 | 0.000501446 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | cos>=0.995, tokens=53, dim=768 | 200 | 53 | 768 | True | 0.999999992 | 0.999996505068 | 0.000367027 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | cos>=0.995, tokens=64, dim=768 | 200 | 64 | 768 | True | 0.999999998 | 0.999994537359 | 0.000378113 | PASS |

#### MRL 128/256/512/768（同源 CPU FP32 反量化参考，冷启动，36 项）

| case | 输入 | dim | 预期 cos 门限 | 实际 HTTP | 实际维 | 有限 | L2 范数 | 余弦 | 最大绝对差 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | 128 | 0.995 | 200 | 128 | True | 1.000000006 | 0.999997900422 | 0.000598140 | PASS |
| text-en-short | hello world | 256 | 0.995 | 200 | 256 | True | 0.999999997 | 0.999996536869 | 0.000532418 | PASS |
| text-en-short | hello world | 512 | 0.995 | 200 | 512 | True | 1.000000008 | 0.999995752028 | 0.000440165 | PASS |
| text-en-short | hello world | 768 | 0.995 | 200 | 768 | True | 1.000000004 | 0.999995473217 | 0.000393361 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 128 | 0.995 | 200 | 128 | True | 0.999999988 | 0.999991304031 | 0.001104563 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 256 | 0.995 | 200 | 256 | True | 0.999999986 | 0.999985346326 | 0.001162782 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 512 | 0.995 | 200 | 512 | True | 1.000000002 | 0.999983928583 | 0.000939695 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 768 | 0.995 | 200 | 768 | True | 1.000000000 | 0.999982898555 | 0.000832770 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 128 | 0.995 | 200 | 128 | True | 0.999999990 | 0.999997735955 | 0.000468276 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 256 | 0.995 | 200 | 256 | True | 1.000000002 | 0.999997011359 | 0.000457698 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 512 | 0.995 | 200 | 512 | True | 0.999999998 | 0.999996446194 | 0.000367437 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 768 | 0.995 | 200 | 768 | True | 0.999999997 | 0.999996227391 | 0.000323489 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 128 | 0.995 | 200 | 128 | True | 1.000000004 | 0.999995139488 | 0.000980057 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 256 | 0.995 | 200 | 256 | True | 0.999999997 | 0.999992718414 | 0.000842169 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 512 | 0.995 | 200 | 512 | True | 1.000000001 | 0.999992583003 | 0.000665687 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 768 | 0.995 | 200 | 768 | True | 1.000000000 | 0.999991746028 | 0.000588875 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 128 | 0.995 | 200 | 128 | True | 1.000000006 | 0.999995845086 | 0.000727556 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 256 | 0.995 | 200 | 256 | True | 1.000000004 | 0.999994672984 | 0.000600010 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 512 | 0.995 | 200 | 512 | True | 1.000000006 | 0.999994265325 | 0.000476845 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 768 | 0.995 | 200 | 768 | True | 1.000000001 | 0.999994059038 | 0.000423133 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 128 | 0.995 | 200 | 128 | True | 0.999999996 | 0.999998207660 | 0.000462651 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 256 | 0.995 | 200 | 256 | True | 1.000000002 | 0.999997313725 | 0.000447739 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 512 | 0.995 | 200 | 512 | True | 0.999999998 | 0.999996921832 | 0.000399694 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 768 | 0.995 | 200 | 768 | True | 0.999999998 | 0.999996962290 | 0.000338301 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 128 | 0.995 | 200 | 128 | True | 0.999999994 | 0.999995665726 | 0.000786670 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 256 | 0.995 | 200 | 256 | True | 1.000000005 | 0.999993881342 | 0.000703081 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 512 | 0.995 | 200 | 512 | True | 1.000000003 | 0.999993142265 | 0.000563055 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 768 | 0.995 | 200 | 768 | True | 0.999999999 | 0.999992737993 | 0.000501446 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 128 | 0.995 | 200 | 128 | True | 1.000000012 | 0.999997933504 | 0.000460450 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 256 | 0.995 | 200 | 256 | True | 1.000000005 | 0.999997131213 | 0.000524752 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 512 | 0.995 | 200 | 512 | True | 0.999999991 | 0.999996635343 | 0.000417920 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 768 | 0.995 | 200 | 768 | True | 0.999999992 | 0.999996505068 | 0.000367027 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 128 | 0.995 | 200 | 128 | True | 0.999999990 | 0.999996761048 | 0.000632141 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 256 | 0.995 | 200 | 256 | True | 0.999999998 | 0.999995340948 | 0.000533245 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 512 | 0.995 | 200 | 512 | True | 0.999999997 | 0.999994755919 | 0.000427037 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 768 | 0.995 | 200 | 768 | True | 0.999999998 | 0.999994537359 | 0.000378113 | PASS |

#### 官方高精度参考对照记录（冷启动，量化源仅记录实际偏差，不要求官方 >=0.999）

| case | 输入 | 官方原生余弦 | 官方原生最大绝对差 | 官方 MRL128 | 官方 MRL256 | 官方 MRL512 | 官方 MRL768 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | 0.999519030775 | 0.003696449 | 0.999726121683 | 0.999591747478 | 0.999535768804 | 0.999519030775 |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 0.997775262095 | 0.008038171 | 0.998631093916 | 0.997983127393 | 0.997887467716 | 0.997775262095 |
| text-zh-basic | 北京今天的天气怎么样？ | 0.999684138814 | 0.002509732 | 0.999835090088 | 0.999756408026 | 0.999703315729 | 0.999684138814 |
| text-code | def add(a, b):\n    return a + b\n | 0.998836972956 | 0.006115019 | 0.999296323180 | 0.998999139218 | 0.998869151615 | 0.998836972956 |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 0.999500578205 | 0.003657933 | 0.999688117101 | 0.999585919612 | 0.999521696260 | 0.999500578205 |
| text-raw-literal | task: search result \| query: What is the capital of France? | 0.999640079435 | 0.003175519 | 0.999765678066 | 0.999675537685 | 0.999625479410 | 0.999640079435 |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 0.999439945665 | 0.003998487 | 0.999700844715 | 0.999513055838 | 0.999477047894 | 0.999439945665 |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 0.999493526810 | 0.003839049 | 0.999672688984 | 0.999589744742 | 0.999537787043 | 0.999493526810 |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 0.999394526621 | 0.004279280 | 0.999665277345 | 0.999499078194 | 0.999386165367 | 0.999394526621 |

#### 执行分布、负载、内存与 ANE 归属

- 执行分布：`ghost-ane-embed: compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000`（主干 Neural Engine 权重 1.000000，CPU 承载嵌入表查表/输入准备，不冒充纯 CPU 为 ANE）。
- 60 次真实 /v1/embeddings 负载（128/256/512/768 与默认维轮转）：all_http_200=True，总耗时 336.1 ms，均值 5.601 ms，p50 5.597 ms，p95 6.016 ms，max 6.283 ms；240 tokens，墙钟 0.573 s，有效吞吐 104.70 req/s / 418.78 prompt-tokens/s；峰值 RSS 143488 KiB、峰值物理足迹 218513 KiB（libproc proc_pid_rusage(RUSAGE_INFO_V0).ri_resident_size (ps unavailable)）。
- 运行期 H1xANELoadBalancer 原始快照：t16c-ud-mixed-precision.ud_q6_k_xl.ane-ioreg-during.txt；service pid 10246 归属命中 True："IOUserClientCreator" = "pid 10246, ghost-ane-embed"。硬件节点：t16c-ud-mixed-precision.ane-ioreg-H11ANEIn.txt。
- 服务收尾：冷退出码 0（clean=True）；热退出码 0（clean=True）。

---

### UD-IQ4_K_XL（ud-mixed-f32+f16+q4_k+q6_k+iq4_nl+iq4_xs-gguf）

- 源：/Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-IQ4_K_XL.gguf；实际档位：source_dtype=ud-mixed-f32+f16+q4_k+q6_k+iq4_nl+iq4_xs-gguf、requested_quant=original、effective_profile=fp16、profile=fp16、compute_units=cpuAndNeuralEngine、function=embed_64、bucket=64 tokens、output_dimensions=768、MRL=[128, 256, 512, 768]、modalities=["text"]。
- 权重转换路线：weight_conversion=ud-mixed-f32+f16+q4_k+q6_k+iq4_nl+iq4_xs-gguf-to-coreml-fp16+bf16-embedding-table；report=t16c-ud-mixed-precision.ud_iq4_k_xl.conversion-report.json，缓存条目 /Volumes/外挂/cache/ghostane-t16c-cache/ud_iq4_k_xl/coreml/da2b789d020a72ab0e0a5b4fa8c9685dca93be53efea6d63437ded6b7fd475d3，manifest=t16c-ud-mixed-precision.ud_iq4_k_xl.manifest.json，cache_key=da2b789d020a72ab0e0a5b4fa8c9685dca93be53efea6d63437ded6b7fd475d3。
- 转换报告图权重：weights={tensors:412, elements:136784920, f32:194, f16:1, bf16:0, q8_0:0, iq4_nl:48, iq4_xs:24, q2_k:0, q3_k:0, q4_k:132, q5_k:0, q6_k:13, overflow:0, nonfinite:0, max_abs:87.5}；嵌入表源 dtype=Q4_K -> bfloat16（268435456 字节，非有限 0）。

| 阶段 | 就绪耗时 ms | /health 503 loading 采样 | 缓存决策 | compile_calls | compile_ms | load_ms | cache total_ms | 转换决策 | conversion_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 冷启动（转换+编译+加载） | 58320.2 | 2333 | miss / compile | 1 | 635.194 | 22677.843 | 55502.110 | generated / calls=1 | 4074.426 |
| 热缓存命中 | 4032.4 | 127 | hit / load | 0 | 0.000 | 184.912 | 2396.864 | cache-hit / calls=0 | 0.000 |

- 冷/热日志原文：t16c-ud-mixed-precision.ud_iq4_k_xl.cold.log / t16c-ud-mixed-precision.ud_iq4_k_xl.warm.log；冷启动日志转换行：`ghost-ane-embed: gemma gguf conversion decision=generated calls=1 conversion_ms=4074.426 report=/Volumes/外挂/cache/ghostane-t16c-cache/ud_iq4_k_xl/coreml/da2b789d020a72ab0e0a5b4fa8c9685dca93be53efea6d63437ded6b7fd475d3/conversion_report.json source_dtype=ud-mixed-f32+f16+q4_k+q6_k+iq4_nl+iq4_xs-gguf source_gguf_sha256=30463a41ade041790ef57b09b0c0d7c048515b5d2b960f990da47e925f87eb00 weight_tensors=412 weight_elements=136784920 overflow=0 nonfinite=0 max_abs=87.5 ops=4784 blobs=401 model_bytes=585647 weight_bytes=273791616`；热启动 manifest 字节未变（True），冷/热首个向量最大绝对差 0.000000000。
- 同源 CPU FP32 反量化参考（门限 0.995）：冷 9/9 原生 + 36/36 MRL PASS（native_min_cosine=0.999988729573，MRL 逐维最小 {"128": 0.9999938843835351, "256": 0.9999896606843146, "512": 0.9999889505779223, "768": 0.9999887295733995}）；热 9/9 + 36/36 PASS（native_min_cosine=0.999988729573）。
- 官方高精度参考对照（仅记录，不作为量化源门限）：冷原生最小余弦 0.975795925886、MRL 逐维 {"128": 0.985970737277816, "256": 0.9791895597716332, "512": 0.9765537671816614, "768": 0.9757959258859059}；热原生最小余弦 0.975795925886。
- /tokenize 43/43、/detokenize 101/101 逐项一致；77-token 超长拒绝：HTTP 400，结果 PASS。

#### 原生 768 维（同源 CPU FP32 反量化参考，冷启动）

| case | 输入 | 预期（门限/tokens/维） | 实际 HTTP | 实际 tokens | 实际维 | 有限 | L2 范数 | 余弦 | 最大绝对差 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | cos>=0.995, tokens=4, dim=768 | 200 | 4 | 768 | True | 1.000000000 | 0.999995419429 | 0.000500143 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | cos>=0.995, tokens=12, dim=768 | 200 | 12 | 768 | True | 0.999999999 | 0.999988729573 | 0.000618441 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | cos>=0.995, tokens=8, dim=768 | 200 | 8 | 768 | True | 0.999999998 | 0.999996244503 | 0.000352904 | PASS |
| text-code | def add(a, b):\n    return a + b\n | cos>=0.995, tokens=16, dim=768 | 200 | 16 | 768 | True | 1.000000004 | 0.999992098180 | 0.000446249 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | cos>=0.995, tokens=22, dim=768 | 200 | 22 | 768 | True | 0.999999997 | 0.999993051737 | 0.000439512 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | cos>=0.995, tokens=16, dim=768 | 200 | 16 | 768 | True | 0.999999999 | 0.999996295093 | 0.000344429 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | cos>=0.995, tokens=18, dim=768 | 200 | 18 | 768 | True | 0.999999988 | 0.999994757680 | 0.000425590 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | cos>=0.995, tokens=53, dim=768 | 200 | 53 | 768 | True | 1.000000002 | 0.999996286673 | 0.000315245 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | cos>=0.995, tokens=64, dim=768 | 200 | 64 | 768 | True | 1.000000006 | 0.999995314749 | 0.000425428 | PASS |

#### MRL 128/256/512/768（同源 CPU FP32 反量化参考，冷启动，36 项）

| case | 输入 | dim | 预期 cos 门限 | 实际 HTTP | 实际维 | 有限 | L2 范数 | 余弦 | 最大绝对差 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | 128 | 0.995 | 200 | 128 | True | 0.999999989 | 0.999997370936 | 0.000670012 | PASS |
| text-en-short | hello world | 256 | 0.995 | 200 | 256 | True | 0.999999995 | 0.999996088713 | 0.000574887 | PASS |
| text-en-short | hello world | 512 | 0.995 | 200 | 512 | True | 0.999999990 | 0.999995374527 | 0.000545561 | PASS |
| text-en-short | hello world | 768 | 0.995 | 200 | 768 | True | 1.000000000 | 0.999995419429 | 0.000500143 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 128 | 0.995 | 200 | 128 | True | 1.000000013 | 0.999993884384 | 0.000748746 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 256 | 0.995 | 200 | 256 | True | 0.999999985 | 0.999989660684 | 0.000789084 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 512 | 0.995 | 200 | 512 | True | 0.999999998 | 0.999988950578 | 0.000700660 | PASS |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 768 | 0.995 | 200 | 768 | True | 0.999999999 | 0.999988729573 | 0.000618441 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 128 | 0.995 | 200 | 128 | True | 0.999999983 | 0.999997890759 | 0.000534689 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 256 | 0.995 | 200 | 256 | True | 0.999999995 | 0.999996775843 | 0.000456193 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 512 | 0.995 | 200 | 512 | True | 0.999999996 | 0.999996371985 | 0.000369826 | PASS |
| text-zh-basic | 北京今天的天气怎么样？ | 768 | 0.995 | 200 | 768 | True | 0.999999998 | 0.999996244503 | 0.000352904 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 128 | 0.995 | 200 | 128 | True | 0.999999990 | 0.999995340507 | 0.000750832 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 256 | 0.995 | 200 | 256 | True | 0.999999996 | 0.999992423113 | 0.000639407 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 512 | 0.995 | 200 | 512 | True | 0.999999993 | 0.999992465659 | 0.000505416 | PASS |
| text-code | def add(a, b):\n    return a + b\n | 768 | 0.995 | 200 | 768 | True | 1.000000004 | 0.999992098180 | 0.000446249 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 128 | 0.995 | 200 | 128 | True | 1.000000001 | 0.999995370270 | 0.000777006 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 256 | 0.995 | 200 | 256 | True | 0.999999994 | 0.999993793369 | 0.000626102 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 512 | 0.995 | 200 | 512 | True | 1.000000000 | 0.999993273983 | 0.000497529 | PASS |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 768 | 0.995 | 200 | 768 | True | 0.999999997 | 0.999993051737 | 0.000439512 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 128 | 0.995 | 200 | 128 | True | 0.999999997 | 0.999997824749 | 0.000469100 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 256 | 0.995 | 200 | 256 | True | 0.999999995 | 0.999996665082 | 0.000502907 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 512 | 0.995 | 200 | 512 | True | 0.999999997 | 0.999996314722 | 0.000398767 | PASS |
| text-raw-literal | task: search result \| query: What is the capital of France? | 768 | 0.995 | 200 | 768 | True | 0.999999999 | 0.999996295093 | 0.000344429 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 128 | 0.995 | 200 | 128 | True | 1.000000013 | 0.999996904395 | 0.000710502 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 256 | 0.995 | 200 | 256 | True | 1.000000006 | 0.999995666415 | 0.000608481 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 512 | 0.995 | 200 | 512 | True | 1.000000000 | 0.999995149707 | 0.000484124 | PASS |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 768 | 0.995 | 200 | 768 | True | 0.999999988 | 0.999994757680 | 0.000425590 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 128 | 0.995 | 200 | 128 | True | 0.999999999 | 0.999997579065 | 0.000486989 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 256 | 0.995 | 200 | 256 | True | 0.999999994 | 0.999996749494 | 0.000414692 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 512 | 0.995 | 200 | 512 | True | 1.000000004 | 0.999996560496 | 0.000359014 | PASS |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 768 | 0.995 | 200 | 768 | True | 1.000000002 | 0.999996286673 | 0.000315245 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 128 | 0.995 | 200 | 128 | True | 1.000000008 | 0.999997886636 | 0.000714988 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 256 | 0.995 | 200 | 256 | True | 0.999999997 | 0.999996599173 | 0.000579417 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 512 | 0.995 | 200 | 512 | True | 1.000000002 | 0.999995786221 | 0.000481874 | PASS |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 768 | 0.995 | 200 | 768 | True | 1.000000006 | 0.999995314749 | 0.000425428 | PASS |

#### 官方高精度参考对照记录（冷启动，量化源仅记录实际偏差，不要求官方 >=0.999）

| case | 输入 | 官方原生余弦 | 官方原生最大绝对差 | 官方 MRL128 | 官方 MRL256 | 官方 MRL512 | 官方 MRL768 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-short | hello world | 0.993071061060 | 0.016879547 | 0.995805767781 | 0.993825359225 | 0.993270728410 | 0.993071061060 |
| text-en-sentence | The quick brown fox jumps over the lazy dog. | 0.975795925886 | 0.025772497 | 0.986767547612 | 0.979189559772 | 0.976553767182 | 0.975795925886 |
| text-zh-basic | 北京今天的天气怎么样？ | 0.996304045163 | 0.009798024 | 0.997917615727 | 0.996851949275 | 0.996455195913 | 0.996304045163 |
| text-code | def add(a, b):\n    return a + b\n | 0.979057507733 | 0.026846478 | 0.985970737278 | 0.981917761512 | 0.979266850380 | 0.979057507733 |
| text-multilingual | GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。 | 0.994109575380 | 0.018045686 | 0.995163776532 | 0.994557210663 | 0.994306793548 | 0.994109575380 |
| text-raw-literal | task: search result \| query: What is the capital of France? | 0.995120341843 | 0.011434469 | 0.996396112318 | 0.995449738040 | 0.995109947388 | 0.995120341843 |
| text-punctuation-whitespace |   Leading and trailing spaces, commas, semicolons; tabs	ok!   | 0.992911576786 | 0.015298943 | 0.996070649079 | 0.994451132853 | 0.993715801856 | 0.992911576786 |
| text-near-bucket | A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable. | 0.992819016956 | 0.016724186 | 0.995988277435 | 0.994201947024 | 0.992954821208 | 0.992819016956 |
| text-at-bucket-64 | EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds | 0.991945706725 | 0.019784316 | 0.994420809945 | 0.993315598401 | 0.992519223269 | 0.991945706725 |

#### 执行分布、负载、内存与 ANE 归属

- 执行分布：`ghost-ane-embed: compute plan: function=embed_64 ops=4784; neural_engine ops=4322 weight=1.000000; unassigned ops=462 weight=0.000000`（主干 Neural Engine 权重 1.000000，CPU 承载嵌入表查表/输入准备，不冒充纯 CPU 为 ANE）。
- 60 次真实 /v1/embeddings 负载（128/256/512/768 与默认维轮转）：all_http_200=True，总耗时 416.8 ms，均值 6.946 ms，p50 6.687 ms，p95 8.727 ms，max 12.315 ms；240 tokens，墙钟 0.769 s，有效吞吐 77.99 req/s / 311.97 prompt-tokens/s；峰值 RSS 109216 KiB、峰值物理足迹 129937 KiB（libproc proc_pid_rusage(RUSAGE_INFO_V0).ri_resident_size (ps unavailable)）。
- 运行期 H1xANELoadBalancer 原始快照：t16c-ud-mixed-precision.ud_iq4_k_xl.ane-ioreg-during.txt；service pid 11189 归属命中 True："IOUserClientCreator" = "pid 11189, ghost-ane-embed"。硬件节点：t16c-ud-mixed-precision.ane-ioreg-H11ANEIn.txt。
- 服务收尾：冷退出码 0（clean=True）；热退出码 0（clean=True）。

---

## 拒绝诊断（真实 CLI；派生副本仅写 /tmp 稀疏文件并在结束时清理）

- 总拒绝场景 25 项，PASS 25，FAIL 0。Q4_K_M 运行通用布局/类型拒绝；每个 K 源逐一运行其实际张量类型的超块对齐、非有限 d、非有限 dmin（若有）、末尾超块截断拒绝。

| 源 | 场景 | 输入变异 | 预期诊断定位 | 实际退出码 | 实际诊断 | 日志 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| UD-Q4_K_XL | missing-tensor | rename blk.0.proj.weight -> blk.0.pr0j.weight | missing tensor named with GGUF name and canonical slot; exit non-zero | 1 | '/tmp/ghostane-t16c-rejects-6511/ud_q4_k_xl/missing.gguf': GGUF file is missing tensor 'blk.0.proj.weight' (required for canonical 'language_model.layers.0.ple_block.per_layer_projection.weight') | t16c-ud-mixed-precision.ud_q4_k_xl.reject-missing-tensor.log | PASS |
| UD-Q4_K_XL | wrong-shape | blk.0.ffn_down.weight ne[0] 2048 -> 1024 | wrong tensor shape named with actual [1024, 512] and expected [2048, 512]; exit non-zero | 1 | '/tmp/ghostane-t16c-rejects-6511/ud_q4_k_xl/shape.gguf': GGUF tensor 'blk.0.ffn_down.weight' (canonical 'language_model.layers.0.mlp.down_proj.weight') has shape [1024, 512] (canonical [512, 1024]), expected [2048, 512] (canonical [512, 2048]) in GGUF ne order | t16c-ud-mixed-precision.ud_q4_k_xl.reject-wrong-shape.log | PASS |
| UD-Q4_K_XL | unsupported-type-q4-0 | blk.0.attn_v.weight type Q4_K(12) -> Q4_0(2) | unsupported quantized graph tensor type Q4_0 explicitly rejected naming tensor/type/code and supported set (per-tensor F16/BF16/Q8_0/K/IQ4 are accepted); exit non-zero | 1 | '/tmp/ghostane-t16c-rejects-6511/ud_q4_k_xl/type.gguf': GGUF tensor 'blk.0.attn_v.weight' has unsupported ggml type Q4_0 (code 2); GGUF import supports F32, F16, BF16, Q8_0 and K-quant Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, plus IQ4_NL and IQ4_XS | t16c-ud-mixed-precision.ud_q4_k_xl.reject-unsupported-type-q4-0.log | PASS |
| UD-Q4_K_XL | unsupported-q8-1 | blk.0.attn_k.weight type Q4_K(12) -> Q8_1(9) | unsupported quantized type Q8_1 explicitly rejected naming tensor/code and supported types; exit non-zero | 1 | '/tmp/ghostane-t16c-rejects-6511/ud_q4_k_xl/q81.gguf': GGUF tensor 'blk.0.attn_k.weight' has unsupported ggml type Q8_1 (code 9); GGUF import supports F32, F16, BF16, Q8_0 and K-quant Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, plus IQ4_NL and IQ4_XS | t16c-ud-mixed-precision.ud_q4_k_xl.reject-unsupported-q8-1.log | PASS |
| UD-Q4_K_XL | unsupported-q8-k | blk.0.attn_k.weight type Q4_K(12) -> Q8_K(15) | unsupported intermediate Q8_K weight type explicitly rejected naming tensor/code and supported types; exit non-zero | 1 | '/tmp/ghostane-t16c-rejects-6511/ud_q4_k_xl/q8k.gguf': GGUF tensor 'blk.0.attn_k.weight' has unsupported ggml type Q8_K (code 15); GGUF import supports F32, F16, BF16, Q8_0 and K-quant Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, plus IQ4_NL and IQ4_XS | t16c-ud-mixed-precision.ud_q4_k_xl.reject-unsupported-q8-k.log | PASS |
| UD-Q4_K_XL | misaligned-offset | blk.0.attn_k.weight data offset + 1 | misaligned tensor data offset named with tensor and alignment rule; exit non-zero | 1 | '/tmp/ghostane-t16c-rejects-6511/ud_q4_k_xl/misaligned.gguf': GGUF tensor 'blk.0.attn_k.weight' data offset 80149505 is not aligned to 32 bytes | t16c-ud-mixed-precision.ud_q4_k_xl.reject-misaligned-offset.log | PASS |
| UD-Q4_K_XL | out-of-bounds-offset | blk.0.attn_k.weight offset beyond file size | out-of-bounds tensor data offset named with tensor and file size; exit non-zero | 1 | '/tmp/ghostane-t16c-rejects-6511/ud_q4_k_xl/oob.gguf': GGUF tensor 'blk.0.attn_k.weight' data offset 175674368 is out of bounds for file size 175673856 | t16c-ud-mixed-precision.ud_q4_k_xl.reject-out-of-bounds-offset.log | PASS |
| UD-Q4_K_XL | architecture-mismatch | general.architecture -> gemma-embeddingX | architecture metadata mismatch named with actual and expected architecture; exit non-zero | 1 | '/tmp/ghostane-t16c-rejects-6511/ud_q4_k_xl/arch.gguf': unsupported GGUF architecture: general.architecture='gemma-embeddingX' (expected 'gemma-embedding2') | t16c-ud-mixed-precision.ud_q4_k_xl.reject-architecture-mismatch.log | PASS |
| UD-Q4_K_XL | truncated-header | first 32 bytes only | truncated GGUF header rejected; exit non-zero | 1 | failed to load tokenizer from '/tmp/ghostane-t16c-rejects-6511/ud_q4_k_xl/truncated.gguf': '/tmp/ghostane-t16c-rejects-6511/ud_q4_k_xl/truncated.gguf': unexpected end of file while reading GGUF metadata | t16c-ud-mixed-precision.ud_q4_k_xl.reject-truncated-header.log | PASS |
| UD-Q4_K_XL | non-gguf | plain text file | non-GGUF file rejected with bad magic; exit non-zero | 1 | failed to load tokenizer from '/tmp/ghostane-t16c-rejects-6511/ud_q4_k_xl/not-gguf.bin': '/tmp/ghostane-t16c-rejects-6511/ud_q4_k_xl/not-gguf.bin' is not a GGUF file (bad magic) | t16c-ud-mixed-precision.ud_q4_k_xl.reject-non-gguf.log | PASS |
| UD-Q4_K_XL | k-super-block-alignment | blk.0.attn_q.weight ne[0] 512 -> 128 (not multiple of 256) | Q4_K super-block alignment violation named with tensor, type and ne[0]; exit non-zero | 1 | '/tmp/ghostane-t16c-rejects-6511/ud_q4_k_xl/k-block-align.gguf': GGUF tensor 'blk.0.attn_q.weight' has Q4_K super-block alignment violation: ne[0]=128 is not a multiple of 256 | t16c-ud-mixed-precision.ud_q4_k_xl.reject-k-super-block-alignment.log | PASS |
| UD-Q4_K_XL | k-nonfinite-d | sparse derived copy with blk.0.attn_q.weight block-0 d bytes at file offset 96385792 set to 0x7c00 (+inf) | non-finite Q4_K FP16 d super-scale (+inf) rejected naming tensor, type, field and block 0; exit non-zero | 1 | '/tmp/ghostane-t16c-rejects-6511/ud_q4_k_xl/k-nonfinite-d.gguf': GGUF tensor 'blk.0.attn_q.weight' non-finite Q4_K scale d at block 0 (raw fp16 0x7c00) | t16c-ud-mixed-precision.ud_q4_k_xl.reject-k-nonfinite-d.log | PASS |
| UD-Q4_K_XL | k-nonfinite-dmin | sparse derived copy with blk.0.attn_q.weight block-1 dmin bytes at file offset 96385938 set to 0x7e01 (NaN) | non-finite Q4_K FP16 dmin super-scale (NaN) rejected naming tensor, type, field and block 1; exit non-zero | 1 | '/tmp/ghostane-t16c-rejects-6511/ud_q4_k_xl/k-nonfinite-dmin.gguf': GGUF tensor 'blk.0.attn_q.weight' non-finite Q4_K scale dmin at block 1 (raw fp16 0x7e01) | t16c-ud-mixed-precision.ud_q4_k_xl.reject-k-nonfinite-dmin.log | PASS |
| UD-Q4_K_XL | truncated-final-block | sparse derived copy truncated to 175673855 bytes (final tensor blk.23.proj.weight) | tensor whose final block byte is truncated rejected with file bounds diagnostic; exit non-zero | 1 | '/tmp/ghostane-t16c-rejects-6511/ud_q4_k_xl/truncated-final-block.gguf': GGUF tensor 'blk.23.proj.weight' data range [175395328, 175673856) exceeds file size 175673855 | t16c-ud-mixed-precision.ud_q4_k_xl.reject-truncated-final-block.log | PASS |
| UD-Q5_K_XL | k-super-block-alignment | blk.0.attn_q.weight ne[0] 512 -> 128 (not multiple of 256) | Q5_K super-block alignment violation named with tensor, type and ne[0]; exit non-zero | 1 | '/tmp/ghostane-t16c-rejects-6511/ud_q5_k_xl/k-block-align.gguf': GGUF tensor 'blk.0.attn_q.weight' has Q5_K super-block alignment violation: ne[0]=128 is not a multiple of 256 | t16c-ud-mixed-precision.ud_q5_k_xl.reject-k-super-block-alignment.log | PASS |
| UD-Q5_K_XL | k-nonfinite-d | sparse derived copy with blk.0.attn_q.weight block-0 d bytes at file offset 114096896 set to 0x7c00 (+inf) | non-finite Q5_K FP16 d super-scale (+inf) rejected naming tensor, type, field and block 0; exit non-zero | 1 | '/tmp/ghostane-t16c-rejects-6511/ud_q5_k_xl/k-nonfinite-d.gguf': GGUF tensor 'blk.0.attn_q.weight' non-finite Q5_K scale d at block 0 (raw fp16 0x7c00) | t16c-ud-mixed-precision.ud_q5_k_xl.reject-k-nonfinite-d.log | PASS |
| UD-Q5_K_XL | k-nonfinite-dmin | sparse derived copy with blk.0.attn_q.weight block-1 dmin bytes at file offset 114097074 set to 0x7e01 (NaN) | non-finite Q5_K FP16 dmin super-scale (NaN) rejected naming tensor, type, field and block 1; exit non-zero | 1 | '/tmp/ghostane-t16c-rejects-6511/ud_q5_k_xl/k-nonfinite-dmin.gguf': GGUF tensor 'blk.0.attn_q.weight' non-finite Q5_K scale dmin at block 1 (raw fp16 0x7e01) | t16c-ud-mixed-precision.ud_q5_k_xl.reject-k-nonfinite-dmin.log | PASS |
| UD-Q5_K_XL | truncated-final-block | sparse derived copy truncated to 210055679 bytes (final tensor blk.23.proj.weight) | tensor whose final block byte is truncated rejected with file bounds diagnostic; exit non-zero | 1 | '/tmp/ghostane-t16c-rejects-6511/ud_q5_k_xl/truncated-final-block.gguf': GGUF tensor 'blk.23.proj.weight' data range [209777152, 210055680) exceeds file size 210055679 | t16c-ud-mixed-precision.ud_q5_k_xl.reject-truncated-final-block.log | PASS |
| UD-Q6_K_XL | k-super-block-alignment | blk.0.attn_q.weight ne[0] 512 -> 128 (not multiple of 256) | Q6_K super-block alignment violation named with tensor, type and ne[0]; exit non-zero | 1 | '/tmp/ghostane-t16c-rejects-6511/ud_q6_k_xl/k-block-align.gguf': GGUF tensor 'blk.0.attn_q.weight' has Q6_K super-block alignment violation: ne[0]=128 is not a multiple of 256 | t16c-ud-mixed-precision.ud_q6_k_xl.reject-k-super-block-alignment.log | PASS |
| UD-Q6_K_XL | k-nonfinite-d | sparse derived copy with blk.0.attn_q.weight block-0 d bytes at file offset 139449296 set to 0x7c00 (+inf) | non-finite Q6_K FP16 d super-scale (+inf) rejected naming tensor, type, field and block 0; exit non-zero | 1 | '/tmp/ghostane-t16c-rejects-6511/ud_q6_k_xl/k-nonfinite-d.gguf': GGUF tensor 'blk.0.attn_q.weight' non-finite Q6_K scale d at block 0 (raw fp16 0x7c00) | t16c-ud-mixed-precision.ud_q6_k_xl.reject-k-nonfinite-d.log | PASS |
| UD-Q6_K_XL | truncated-final-block | sparse derived copy truncated to 248812031 bytes (final tensor blk.23.proj.weight) | tensor whose final block byte is truncated rejected with file bounds diagnostic; exit non-zero | 1 | '/tmp/ghostane-t16c-rejects-6511/ud_q6_k_xl/truncated-final-block.gguf': GGUF tensor 'blk.23.proj.weight' data range [248533504, 248812032) exceeds file size 248812031 | t16c-ud-mixed-precision.ud_q6_k_xl.reject-truncated-final-block.log | PASS |
| UD-IQ4_K_XL | iq4-block-alignment | blk.0.attn_q.weight ne[0] 512 -> 31 (not multiple of 32) | IQ4_NL block alignment violation named with tensor, type and ne[0]; exit non-zero | 1 | '/tmp/ghostane-t16c-rejects-6511/ud_iq4_k_xl/iq4-block-align.gguf': GGUF tensor 'blk.0.attn_q.weight' has IQ4_NL block alignment violation: ne[0]=31 is not a multiple of 32 | t16c-ud-mixed-precision.ud_iq4_k_xl.reject-iq4-block-alignment.log | PASS |
| UD-IQ4_K_XL | iq4-nonfinite-d | sparse derived copy with blk.0.attn_q.weight block-0 d bytes at file offset 104643200 set to 0x7c00 (+inf) | non-finite IQ4_NL FP16 d scale (+inf) rejected naming tensor, type, field and block 0; exit non-zero | 1 | '/tmp/ghostane-t16c-rejects-6511/ud_iq4_k_xl/iq4-nonfinite-d.gguf': GGUF tensor 'blk.0.attn_q.weight' non-finite IQ4_NL scale d at block 0 (raw fp16 0x7c00) | t16c-ud-mixed-precision.ud_iq4_k_xl.reject-iq4-nonfinite-d.log | PASS |
| UD-IQ4_K_XL | iq4-nan-d-block1 | sparse derived copy with blk.0.attn_q.weight block-1 d bytes at file offset 104643218 set to 0x7e01 (NaN) | non-finite IQ4_NL FP16 d scale (NaN) in block 1 rejected naming tensor, type, field and block 1; exit non-zero | 1 | '/tmp/ghostane-t16c-rejects-6511/ud_iq4_k_xl/iq4-nan-d-block1.gguf': GGUF tensor 'blk.0.attn_q.weight' non-finite IQ4_NL scale d at block 1 (raw fp16 0x7e01) | t16c-ud-mixed-precision.ud_iq4_k_xl.reject-iq4-nan-d-block1.log | PASS |
| UD-IQ4_K_XL | truncated-final-block | sparse derived copy truncated to 180687231 bytes (final tensor blk.23.proj.weight) | tensor whose final block byte is truncated rejected with file bounds diagnostic; exit non-zero | 1 | '/tmp/ghostane-t16c-rejects-6511/ud_iq4_k_xl/truncated-final-block.gguf': GGUF tensor 'blk.23.proj.weight' data range [180539776, 180687232) exceeds file size 180687231 | t16c-ud-mixed-precision.ud_iq4_k_xl.reject-truncated-final-block.log | PASS |

## 自动化验证与证据文件

（见交付回复与对应 .txt 证据文件）

- 独立参考重放（仓库外验收 venv，只读官方模型目录与只读 GGUF）：

    /Volumes/外挂/cache/gemma-ref-venv/bin/python -B tools/t16c_reference/generate_k_quant_reference.py \
      --gguf /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q4_K_M.gguf \
      --model-dir /Volumes/外挂/cache/gemma-official/google-embeddinggemma-2 \
      --out-dir tools/t16c_reference/references/q4_k_m --label Q4_K_M
    # 其余五个变体使用 --out-dir/--label 对应 q5_k_m/Q5_K_M、q6_k/Q6_K、q3_k_m/Q3_K_M、q2_k/Q2_K、q4_k_m_mix_q8_0/Q4_K_M-mix-Q8_0，输入为上文六个只读 GGUF。

- 真实进程证据重放（独立 HOME/TMPDIR/缓存；Python 仅采集，不参与引擎运行）：

    mkdir -p /tmp/ghostane-t16c-home /tmp/ghostane-t16c-tmp
    HOME=/tmp/ghostane-t16c-home CFFIXED_USER_HOME=/tmp/ghostane-t16c-home TMPDIR=/tmp/ghostane-t16c-tmp \
      python3 -B tools/t16c_reference/collect_evidence.py --exe build/ghost-ane-embed \
      --source UD-Q4_K_XL ud_q4_k_xl /Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-Q4_K_XL.gguf tools/t16c_reference/references/ud_q4_k_xl \
      --source UD-Q5_K_XL ud_q5_k_xl /Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-Q5_K_XL.gguf tools/t16c_reference/references/ud_q5_k_xl \
      --source UD-Q6_K_XL ud_q6_k_xl /Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-Q6_K_XL.gguf tools/t16c_reference/references/ud_q6_k_xl \
      --source UD-IQ4_K_XL ud_iq4_k_xl /Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-IQ4_K_XL.gguf tools/t16c_reference/references/ud_iq4_k_xl \
      --cache-root /Volumes/外挂/cache/t16c-evidence-cache --out-dir docs/evidence
    python3 -B tools/t16c_reference/render_report.py

- 证据文件：t16c-ud-mixed-precision.json（逐源输入/预期/实际：源快照、逐项原生/MRL/官方对照向量、tokenizer、负载分时/内存/IOKit 归属、逐场景拒绝诊断、清单/转换报告引用与自动检查日志）；每个源 t16c-ud-mixed-precision.<slug>.{cold,warm}.log、.manifest.json、.conversion-report.json、.ane-ioreg-during.txt、.reject-*.log；全局 .otool-L.txt、.ane-ioreg-H11ANEIn.txt、.source-sha256-{before,after}.txt、.source-stat-{before,after}.txt 与自动化输出 .txt。

## 范围与未决说明

- 本工单交付 EmbeddingGemma 2 Unsloth Dynamic / UD 混合精度 GGUF 的逐张量独立类型导入：F32/F16/BF16、Q8_0、K 系列 Q2_K/Q3_K/Q4_K/Q5_K/Q6_K 与新增 IQ4_NL/IQ4_XS 原生只读解码；按实际张量清单报告 `ud-mixed-<types>-gguf` source_dtype，进入缓存键、manifest、/props 与 Gemma GGUF IndexSignature，真实 UD 样本经共享 GemmaWeightSource 生成 embed_64 Core ML 包与 BF16 嵌入表。
- 本工单不实现 MLX/MXFP/NVFP、生成、动态 MoE、远程媒体下载或宿主集成；modalities=["text"]，媒体塔不可用。模型仍为 64-token 短桶、768 维、MRL 128/256/512/768。
- 三个 UD 测试源为 Unsloth 官方只读 Hugging Face 发布的 UD-Q4_K_XL/UD-Q5_K_XL/UD-Q6_K_XL，另有外部 llama-quantize 生成并带 imatrix recipe 标记的 UD-IQ4_K_XL 覆盖 IQ4_NL/IQ4_XS 真实进程路径；所有测试源保存在外部只读缓存目录、不入库、不改写。冷启动绝对耗时受共享主机 Core ML/ANE 编译加载争用影响，证据同时保留转换/编译/加载/就绪分项与负载分位，不把单次测速外推为无争用性能承诺。
- 独立参考由外部 Python/NumPy 按官方 GGML 布局公式实现并仅在仓库外验收阶段使用；运行时引擎零 Python 依赖（otool -L 不含 Python）。官方高精度参考对量化源只作误差记录，量化源验收门限为同源 CPU FP32 反量化参考余弦 >= 0.995。
