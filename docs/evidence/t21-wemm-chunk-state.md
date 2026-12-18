# T21 WeMM 分块状态连续性证据

- 工单：GhostAneEmbed #27 [T21] WeMM 分块状态连续性（父项 Home Repo #13；对应用户故事 17、20）
- 分支 / 派单基准：<code>issue/27-t21-wemm-chunked-state</code>，基线 <code>8469d86</code>（Merge pull request #93 from T20）
- 日期：2026-12-18
- 主机：Apple M5 Pro（arm64，18 核，64 GiB 内存）；原生 C++20 进程，运行时零 Python 依赖
- 模型源（只读）：<code>/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official</code>
- 短序列黄金参考（T19/T20）：<code>tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B/</code>
- 长序列官方参考（T21 外部独立采集）：<code>tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B-long-state/</code>
- 说明：实测期间宿主为共享高负载环境（load average 约 12–37），下表耗时/峰值为现场实际记录，只证明参考路径与可复现负载上下文，不作性能优化结论。

## 输入版本与配置

模型 id / revision：<code>tencent/WeMM-Embedding-Omni-0.9B</code> @ <code>027287f57de3d701f73361bfd35a141c997ebd81</code>。模型源严格只读；本单没有下载或改写任何权重，所有测试模型/参考路径均未写入 CMake 默认值或源码。

| 输入 | 字节数 | SHA-256 |
| --- | ---: | --- |
| <code>config.json</code> | 6280 | <code>10311c0ed6d37e1f48528f5b16bcf23166bd9b26bbb0c1797747948bdf696939</code> |
| <code>tokenizer.json</code> | 19990378 | <code>40e444c744512f423da4c8443c47c21e22ff76056ba4e9796a81c04c13a9daf0</code> |
| <code>model.safetensors</code> | 1921263018 | <code>31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34</code> |

T21 显式长序列输入（外部工具生成并随仓库保留；引擎以真实 CLI 读取）：

| 文件 | 字节数 | SHA-256 | 用例 / 总 token |
| --- | ---: | --- | --- |
| <code>tools/wemm_reference/cases/long-sequence.json</code> | 275 KiB | <code>f80de405dcd76306fdaeb674bfe1f790dfde4c792bc68ffcd6a39adfdf57f3d6</code> | long-64 / long-512 / long-2048 / long-8192 / long-32768，共 43584 |
| <code>tools/wemm_reference/cases/long-sequence-small.json</code> | 17 KiB | <code>596b9e30d1ae50f211d14bc4f5b2e82c6a854391e4b9e3063f2f3601831dea59</code> | long-64 / long-512 / long-2048，共 2624 |

生成规则：对长度 L，前 L−1 个 token 为 <code>1000 + (i * 7919) % 200000</code>（i = 0..L−2），末位固定 <code>&lt;embedding&gt;</code> token id <code>248077</code>；每个用例在引擎报告中的输入指纹为十进制 token id 逗号串的 SHA-256。

官方长序列参考目录 <code>tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B-long-state/</code> 产物哈希：

| 参考文件 | SHA-256 |
| --- | --- |
| <code>manifest.json</code> | <code>4ca9f6f9a67dc1ee2e5088f276c637aeac0fbf13de07372cac20c21b675b2f85</code> |
| <code>vectors.npz</code> | <code>5b524aaf9524bcb97c0e7ffb07fbeebc03eff973c370462e7400486d51771130</code> |
| <code>boundaries.npz</code> | <code>4ef6c39391d9613744d168ae5bcfdb7f3cc960716d0e24f5e413603f8f40df87</code> |
| <code>vectors.json</code> | <code>a29e14ef180be16cfdf1b7a3b72b18e805661f4b6d406039eb9e104aa373dfd8</code> |
| <code>boundaries.json</code> | <code>4f3cee2a71b6cd7e8de95871f8c12c01cb168927c191040e170a57d9d45f0c71</code> |
| <code>report.md</code> | <code>80fd94db73c004e938b7d4e5eb2a69c5a31914fc2ae0139e7b73e82ec13ad899</code> |

配置与档位：<code>WeMMEmbeddingOmniModel</code> / <code>qwen3_5_text</code>，hidden 1024，24 层 = 18 层 GDN linear_attention + 6 层 full_attention（层 3/7/11/15/19/23）；GDN 16 key/value heads × 128，causal conv kernel 4；全注意力 8 Q / 2 KV heads × 256，partial RoPE 64 @ theta 1e7；<code>rms_norm_eps</code> 1e-6；MLP intermediate 3584；权重源 BF16 safetensors（只读 mmap，升为 FP32 计算）；池化 <code>bf16_prefix</code>；embedding token 248077；<code>max_tokens</code> 32768。

- **实际档位**：<code>profile = "cpu-fp32-reference"</code>，<code>device = "cpu"</code>，<code>ane_used = false</code>，<code>formal_ane_success = false</code>。本单只交付 CPU FP32 参考路径的分块状态连续性，不冒充正式 ANE 加速结果；私有 ANE 计算段（#28）和 HTTP 正式服务（#29/#30）未在本单实现。

## 实现摘要（对照派单范围）

- <code>src/wemm_gdn.*</code>：新增有状态 <code>causal_conv1d_silu_stateful</code>（每通道保留最近 <code>kernel_size-1</code> 个原始 qkv 输入作为因果 conv 历史缓冲）与 <code>gated_delta_recurrence_stateful</code>（就地携带 FP32 <code>[heads, key_dim, value_dim]</code> 递推矩阵；融合状态更新与输出投影，保持 FP32 累加顺序）。
- <code>src/wemm_attention.*</code>：新增 <code>full_attention_gated_cache</code>，按块追加并读取 6 层全注意力 KV 缓存（按 head 转置存 key、按行存 value），对 query 分块并用 Accelerate SGEMM 计算因果 GQA 注意力；保留原 <code>full_attention_gated</code> 作为整段参考。
- <code>src/wemm_model.*</code>：新增 <code>WemmChunkState</code>（18 层 GDN conv+recurrence 状态、6 层 KV cache、绝对位置 <code>position</code>）与 <code>forward_chunked</code>。每个请求创建全新状态并调用 <code>reset()</code>；跨块保持 GDN 状态、RoPE 绝对位置偏移和 KV 缓存；默认捕获完整分层轨迹，长序列模式仅保留末位/边界输出以控制内存。
- <code>src/cli.* / src/main.* / src/self_check.* / src/wemm_chunk_check.*</code>：真实 CLI 增加 <code>--chunk-size</code>（黄金向量分块复跑）与 <code>--chunk-state-check/--chunk-sizes/--chunk-reference-dir</code>（显式 token 长序列状态检查，输出机器可读 JSON 报告）。复用现有 <code>json_dom</code>、<code>wemm_npz</code>、<code>wemm_weights</code> 的 SHA-256；未引入第三套 JSON 解析器。
- <code>tools/wemm_reference/</code>：外部 Python 验收工具新增 <code>chunk-cases</code>、<code>chunk-reference</code>、<code>chunk-compare</code>；官方 PyTorch 参考采集与引擎运行时彻底分离。参考生成脚本只在验收侧运行，引擎二进制不链接/调用 Python。

## 正例一：黄金向量分块复跑（块大小 1、3、5、7、24）

真实 CLI 命令与结果（报告保存于同目录）：

~~~bash
./build/ghost-ane-embed -m '/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official' \
  --self-check --reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B \
  --chunk-size 3 --self-check-output docs/evidence/t21-wemm-chunk-golden-cs3.json
# exit 0
~~~

- 汇总：<code>self-check PASSED: 300/300 checks passed, 0 failed across 3/3 cases</code>；<code>execution_mode=chunked-recurrent-state</code>，<code>chunk_size=3</code>；外部独立复核 <code>wemm_reference compare</code> 15/15 向量 PASS（见 <code>t21-wemm-chunk-golden-cs3.compare.txt</code>）。
- 3 个短用例逐项分块与官方黄金分层检查点（24 层 input/mixer/output、末位 hidden、5 个 MRL 桶）全部通过：

| case | token 数 | 块数 | 块边界 | 最小分层 cosine（门限 0.9999） | 最小向量 cosine vs 官方（门限 0.9999） |
| --- | ---: | ---: | --- | ---: | ---: |
| text-en-basic | 7 | 3 | 3,6,7 | 0.999999999995 | 0.999995891850 |
| text-zh-basic | 11 | 4 | 3,6,9,11 | 0.999999999993 | 0.999995345609 |
| text-mixed-short | 24 | 8 | 3,6,9,12,15,18,21,24 | 0.999999999990 | 0.999996577080 |

黑盒测试 <code>tests/wemm_chunk_state_tests.cpp</code> 另外对同一组黄金用例逐一运行 <code>--chunk-size 1,3,5,7,24</code>（含奇数/非对齐/大于序列长度的块大小），每个块大小均要求 <code>status=passed</code>、300/300 checks 通过、块边界恰为预期、且分块向量与整段向量 cosine ≥ 0.9999（实际均通过）。

## 正例二：64 / 512 / 2048 token 富边界调度（块大小 7、64、333、1000）

命令（在共享负载下实测，完整输出见同目录文件）：

~~~bash
./build/ghost-ane-embed -m '/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official' \
  --chunk-state-check tools/wemm_reference/cases/long-sequence-small.json \
  --chunk-sizes 7,64,333,1000 \
  --chunk-reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B-long-state \
  --self-check-output docs/evidence/t21-wemm-chunk-long-small.json
# exit 0
~~~

- 汇总：<code>chunk-state check PASSED: 675/675 checks passed, 0 failed across 3/3 cases and 12 chunk schedules</code>；报告 <code>status=passed</code>，<code>cases_passed=3/3</code>，<code>request_isolation_passed=true</code>；模型加载 1030.5 ms，整个进程总耗时 322884.9 ms，进程峰值 RSS 2897.56 MiB（含整段基线与所有分块调度）。
- 外部独立复核（<code>wemm_reference chunk-compare --allow-subset</code>）：<code>15 case/schedule groups across 3 candidate cases, 75 vector comparisons, 436 boundary probes verified, 0 failures</code>，exit 0（见 <code>t21-wemm-chunk-long-small.compare.txt</code>）。
- thick 调度覆盖：块大小 7（64=9×7+1、512=74×7+6、2048=293×7−3 的余数/跨块边界）、64（整除与跨块）、333（512=333+179、2048=6×333+50 的余数块）、1000（2048=1000+1000+48）；全部块边界均为实际执行并逐点对照官方 final-norm hidden。

| case | tokens | 调度 | chunk_size | 块数 | 耗时 ms | 尾位 hidden vs 整段 cosine | max abs | 官方向量最小 cosine | 边界探针 | 边界 hidden 最小 cosine | max abs | 结果 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| long-64 | 64 | whole | 64 | 1 | 872.2 | — | — | 0.999995515 | 1/1 | 0.999999999996 | 4.24e-05 | PASS |
| long-64 | 64 | chunk-7 | 7 | 10 | 2864.8 | 0.999999999997 | 3.98e-05 | 0.999995515 | 10/10 | 0.999999999989 | 7.25e-05 | PASS |
| long-64 | 64 | chunk-64 | 64 | 1 | 797.7 | 1.000000000000 | 0 | 0.999995515 | 1/1 | 0.999999999996 | 4.24e-05 | PASS |
| long-64 | 64 | chunk-333 | 333 | 1 | 899.9 | 1.000000000000 | 0 | 0.999995515 | 1/1 | 0.999999999996 | 4.24e-05 | PASS |
| long-64 | 64 | chunk-1000 | 1000 | 1 | 1366.9 | 1.000000000000 | 0 | 0.999995515 | 1/1 | 0.999999999996 | 4.24e-05 | PASS |
| long-512 | 512 | whole | 512 | 1 | 6652.4 | — | — | 0.999995773 | 1/1 | 0.999999999996 | 4.23e-05 | PASS |
| long-512 | 512 | chunk-7 | 7 | 74 | 88829.0 | 0.999999999997 | 4.53e-05 | 0.999995773 | 74/74 | 0.999999999986 | 7.55e-05 | PASS |
| long-512 | 512 | chunk-64 | 64 | 8 | 14283.2 | 1.000000000000 | 0 | 0.999995773 | 8/8 | 0.999999999991 | 6.10e-05 | PASS |
| long-512 | 512 | chunk-333 | 333 | 2 | 8584.9 | 1.000000000000 | 0 | 0.999995773 | 2/2 | 0.999999999996 | 4.23e-05 | PASS |
| long-512 | 512 | chunk-1000 | 1000 | 1 | 5825.3 | 1.000000000000 | 0 | 0.999995773 | 1/1 | 0.999999999996 | 4.23e-05 | PASS |
| long-2048 | 2048 | whole | 2048 | 1 | 21534.5 | — | — | 0.999995897 | 1/1 | 0.999999999994 | 5.34e-05 | PASS |
| long-2048 | 2048 | chunk-7 | 7 | 293 | 111545.6 | 0.999999999996 | 3.79e-05 | 0.999995897 | 293/293 | 0.999999999981 | 0.000101 | PASS |
| long-2048 | 2048 | chunk-64 | 64 | 32 | 22796.0 | 1.000000000000 | 0 | 0.999995897 | 32/32 | 0.999999999988 | 8.06e-05 | PASS |
| long-2048 | 2048 | chunk-333 | 333 | 7 | 10297.9 | 1.000000000000 | 0 | 0.999995897 | 7/7 | 0.999999999991 | 5.84e-05 | PASS |
| long-2048 | 2048 | chunk-1000 | 1000 | 3 | 17416.8 | 1.000000000000 | 0 | 0.999995897 | 3/3 | 0.999999999994 | 5.64e-05 | PASS |

## 正例三：完整长度桶 64 / 512 / 2048 / 8192 / 32768 token（块大小 512、3000）

命令（在共享负载下实测；完整报告与标准输出/错误见同目录文件）：

~~~bash
./build/ghost-ane-embed -m '/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official' \
  --chunk-state-check tools/wemm_reference/cases/long-sequence.json \
  --chunk-sizes 512,3000 \
  --chunk-reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B-long-state \
  --self-check-output docs/evidence/t21-wemm-chunk-long-full.json
# exit 0
~~~

- 汇总：<code>chunk-state check PASSED: 335/335 checks passed, 0 failed across 5/5 cases and 10 chunk schedules</code>；报告 <code>status=passed</code>，<code>official reference</code> 已启用（<code>vectors_sha256=5b524aaf...</code>，<code>boundaries_sha256=4ef6c393...</code>）；模型加载 1375.4 ms，进程总耗时 1192882.5 ms，峰值 RSS 4446.4 MiB（含 whole 基线 + 512/3000 调度）。
- 外部独立复核（<code>wemm_reference chunk-compare --profile fp32</code>）：<code>15 case/schedule groups across 5 candidate cases, 75 vector comparisons, 108 boundary probes verified, 0 failures</code>，exit 0（见 <code>t21-wemm-chunk-long-full.compare.txt</code>）。
- 关键边界：<code>long-32768</code> 的 512 块调度 64 块（32,768 = 64×512），3000 块调度 11 块（10×3000 + 末块 2768），末位均为 <code>&lt;embedding&gt;</code> 248077，未截断；<code>long-2048</code> 512 调度 4 块；<code>long-8192</code> 512 调度 16 块、3000 调度 3 块（3000+3000+2192）。所有多块调度与整段前向的尾位 hidden 和 5 个 MRL 向量均为 <code>max_abs_diff=0</code>、cosine=1（严格比特级对齐），同时相对官方 PyTorch 的每桶向量与每个块边界 hidden 均在门限以上。

| case | tokens | 调度 | chunk_size | 块数 | 耗时 ms | 尾位 hidden vs 整段 cosine | max abs | 官方向量最小 cosine | 边界探针 | 边界 hidden 最小 cosine | max abs | 结果 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| long-64 | 64 | whole | 64 | 1 | 1908.3 | — | — | 0.999995515 | 1/1 | 0.999999999996 | 4.24e-05 | PASS |
| long-64 | 64 | chunk-512 | 512 | 1 | 1682.6 | 1.000000000000 | 0 | 0.999995515 | 1/1 | 0.999999999996 | 4.24e-05 | PASS |
| long-64 | 64 | chunk-3000 | 3000 | 1 | 1065.5 | 1.000000000000 | 0 | 0.999995515 | 1/1 | 0.999999999996 | 4.24e-05 | PASS |
| long-512 | 512 | whole | 512 | 1 | 4950.0 | — | — | 0.999995773 | 1/1 | 0.999999999996 | 4.23e-05 | PASS |
| long-512 | 512 | chunk-512 | 512 | 1 | 5455.1 | 1.000000000000 | 0 | 0.999995773 | 1/1 | 0.999999999996 | 4.23e-05 | PASS |
| long-512 | 512 | chunk-3000 | 3000 | 1 | 6217.5 | 1.000000000000 | 0 | 0.999995773 | 1/1 | 0.999999999996 | 4.23e-05 | PASS |
| long-2048 | 2048 | whole | 2048 | 1 | 17592.6 | — | — | 0.999995897 | 1/1 | 0.999999999994 | 5.34e-05 | PASS |
| long-2048 | 2048 | chunk-512 | 512 | 4 | 21978.0 | 1.000000000000 | 0 | 0.999995897 | 4/4 | 0.999999999994 | 5.51e-05 | PASS |
| long-2048 | 2048 | chunk-3000 | 3000 | 1 | 13747.4 | 1.000000000000 | 0 | 0.999995897 | 1/1 | 0.999999999994 | 5.34e-05 | PASS |
| long-8192 | 8192 | whole | 8192 | 1 | 62422.7 | — | — | 0.999995819 | 1/1 | 0.999999999993 | 5.20e-05 | PASS |
| long-8192 | 8192 | chunk-512 | 512 | 16 | 65572.5 | 1.000000000000 | 0 | 0.999995819 | 16/16 | 0.999999999988 | 7.84e-05 | PASS |
| long-8192 | 8192 | chunk-3000 | 3000 | 3 | 66247.3 | 1.000000000000 | 0 | 0.999995819 | 3/3 | 0.999999999986 | 7.63e-05 | PASS |
| long-32768 | 32768 | whole | 32768 | 1 | 438606.6 | — | — | 0.999996024 | 1/1 | 0.999999999929 | 0.000189 | PASS |
| long-32768 | 32768 | chunk-512 | 512 | 64 | 288434.8 | 1.000000000000 | 0 | 0.999996024 | 64/64 | 0.999999999923 | 0.000238 | PASS |
| long-32768 | 32768 | chunk-3000 | 3000 | 11 | 190625.7 | 1.000000000000 | 0 | 0.999996024 | 11/11 | 0.999999999872 | 0.000217 | PASS |

### 官方 PyTorch 长序列参考（外部独立采集）

采集命令（仅验收侧运行；引擎运行时不需要 Python）：

~~~bash
export HF_HOME=/Volumes/外挂/cache/hf-home
PYTHONPATH=tools/wemm_reference /Volumes/外挂/cache/wemm-ref-venv/bin/python \
  -m wemm_reference chunk-reference \
  --model-dir '/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official' \
  --cases tools/wemm_reference/cases/long-sequence.json \
  --chunk-sizes 7,64,333,512,1000,3000 \
  --probe-plan '64:7,64,333,1000;512:7,64,333,1000;2048:7,64,333,1000,512,3000;8192:512,3000;32768:512,3000' \
  --out tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B-long-state
# exit 0
~~~

- 运行时：Python 3.12.15，torch 2.14.1，transformers 5.11.0，numpy 2.5.3，macOS-27.2.1-arm64；<code>dtype=float32</code>（实际 <code>torch.float32</code>），设备 CPU。
- 官方文本塔以完整无 padding 整段前向（SDPA，<code>use_cache=False</code>）执行；末位 final-norm hidden 由独立 <code>mrl.pool</code>（<code>bf16_prefix</code>）生成 5 个 MRL 维向量，并在每个 chunk 边界切片 final-norm hidden 作为外部块边界探针。共 5 cases、25 个向量、511 个边界探针。

| case | token 数 | 官方 forward 耗时 s | 峰值 RSS MiB | 边界探针数 |
| --- | ---: | ---: | ---: | ---: |
| long-64 | 64 | 8.045 | 3322.4 | 10 |
| long-512 | 512 | 71.481 | 3322.4 | 81 |
| long-2048 | 2048 | 50.395 | 3322.4 | 328 |
| long-8192 | 8192 | 84.684 | 3374.25 | 18 |
| long-32768 | 32768 | 417.400 | 5121.72 | 74 |

官方参考总耗时 638.34 s（模型加载 2.98 s）；以上耗时同样为共享宿主高负载现场记录，非性能结论。

## 连续请求状态清空与零跨请求污染

- 每个长序列被测用例和每个块调度都由引擎内部新建 <code>WemmChunkState</code> 并显式 <code>reset()</code>，包含 18 层 conv/recurrence 状态、6 层 KV cache 和 <code>position=0</code>；没有跨请求常驻状态。
- 在同一进程完成全部用例和调度后，报告重新回放首个用例（<code>request_isolation</code>）：small 报告探针为 <code>long-64</code>（baseline chunk_size=64 与 chunk_size=7），full 报告探针为 <code>long-64</code>（baseline chunk_size=64 与 chunk_size=512）。两次回放的末位 hidden、所有块边界 hidden、全部 5 个 MRL 向量均与首次执行逐位相同：<code>baseline_replay_identical=true</code>，<code>chunked_replay_identical=true</code>，<code>max_abs_diff_baseline=0</code>，<code>max_abs_diff_chunked=0</code>，<code>passed=true</code>。
- 单测 <code>tests/wemm_tests.cpp</code> 分别验证：将因果 conv 历史、GDN 递推矩阵、KV cache 状态清零后重放，输出与首次请求完全相等（逐位比较）。
- 黄金分块复跑在单一进程中顺序执行 3 个不同输入（7/11/24 token）并各自对照官方黄金参考通过；T21 黑盒还验证同一用例/不同块调度的顺序执行不互相污染。

## 拒绝、篡改与恢复控制（真实 CLI 黑盒测试）

黑盒测试文件 <code>tests/wemm_chunk_state_tests.cpp</code> 驱动真实 <code>ghost-ane-embed</code> 进程；full output 见 <code>docs/evidence/t21-wemm-chunk-blackbox-tests.txt</code>，结果 <code>272 checks, 0 failures, EXIT:0</code>。其中拒绝路径均以非零退出且不进入监听；随后独立正例进程/请求正常通过。

| 输入 / 操作 | 预期 | 实际 |
| --- | --- | --- |
| <code>--chunk-size 0/-1/abc</code> + <code>--self-check</code> | exit 2，诊断点明 chunk-size 合法范围 | 通过 |
| <code>--chunk-size 4</code> 未配 <code>--self-check</code> | exit 2，提示仅与 self-check 搭配 | 通过 |
| 同时指定 <code>--self-check</code> 与 <code>--chunk-state-check</code> | exit 2，提示互斥 | 通过 |
| <code>--chunk-state-check</code> 缺 <code>-m</code> / 缺 <code>--chunk-sizes</code> | exit 2，分别提示需要 model / chunk-sizes | 通过 |
| <code>--chunk-sizes 0</code>、<code>1,</code>、<code>abc</code>、<code>1,-2</code> | exit 2，诊断点明 chunk-sizes | 通过 |
| <code>--chunk-sizes</code> 未配 <code>--chunk-state-check</code> | exit 2，提示仅与 chunk-state-check 搭配 | 通过 |
| 长用例 cases 文件不存在 | exit 2，诊断点名路径 | 通过 |
| 长用例末位不是 <code>&lt;embedding&gt;</code> | exit 2，诊断提及 embedding | 通过 |
| 长用例 token id 超出词表 | exit 2，诊断提及 vocab | 通过 |
| 长用例 <code>cases: []</code> | exit 2 | 通过 |
| 长用例重复 id | exit 2，诊断提及 duplicate | 通过 |
| 伪造的匹配官方参考向量（由 whole 向量构建）跑 chunk-state-check | exit 0，<code>reference.provided=true</code>、<code>all_passed=true</code> | 通过 |
| 将伪造参考的向量首元素加 0.5 篡改后重跑 | exit 1，<code>status=failed</code>，<code>failures</code> 点名 <code>mrl/.*/cosine_vs_official</code> 且 <code>deviation.cosine_gap>0.0001</code> | 通过 |
| 传入不存在的 <code>--chunk-reference-dir</code> | exit 2，诊断点名该路径 | 通过 |
| 非零退出/失败后运行后续正例与隔离探针 | 全部恢复通过、无状态残留 | 通过（同一测试及顺序报告） |

外部独立复核工具还验证了篡改/缺块边界场景：<code>tools/wemm_reference/tests/test_chunk_state.py</code> 覆盖匹配参考通过、篡改某调度向量失败、缺少官方边界探针失败；共 3 项测试全绿（见 <code>t21-wemm-chunk-python-tool-tests.txt</code>）。

## 测试命令与真实退出码

| 命令 | 退出码 | 结果摘要 | 证据文件 |
| --- | ---: | --- | --- |
| <code>cmake -S . -B build -DWEMM_MODEL_DIR=... &amp;&amp; cmake --build build -j 8</code> | 0 | 原生二进制与 6 个测试目标构建成功，0 warning | — |
| <code>WEMM_MODEL_DIR=... ctest --test-dir build --output-on-failure</code> | 0 | 6/6 测试通过（5 passed，gemma_tokenizer_blackbox 因未提供可选 GGUF 显式 Skipped） | <code>t21-wemm-chunk-ctest.txt</code> |
| <code>./build/wemm_tests</code> | 0 | 54 checks / 0 failures（含 T20 原 45 项 + T21 9 项状态原语测试） | <code>t21-wemm-chunk-unit-tests.txt</code> |
| <code>./build/wemm_chunk_state_tests build/ghost-ane-embed &lt;model&gt; &lt;golden-ref&gt;</code> | 0 | 272 checks / 0 failures（T21 黑盒正例、分块黄金、拒绝与篡改控制） | <code>t21-wemm-chunk-blackbox-tests.txt</code> |
| <code>./build/wemm_selfcheck_tests build/ghost-ane-embed &lt;model&gt; &lt;golden-ref&gt;</code> | 0 | 304 checks / 0 failures（T20 回归，含源目录只读快照、黄金/篡改/自动发现等） | <code>t21-wemm-chunk-regression-t20.txt</code> |
| <code>PYTHONPATH=tools/wemm_reference .venv/bin/python -m unittest tests.test_chunk_state -v</code> | 0 | 3 tests OK（独立复核工具单测） | <code>t21-wemm-chunk-python-tool-tests.txt</code> |
| <code>WEMM_MODEL_DIR=... PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -v</code> | 0 | 62 tests OK（外部参考工具全套回归，含新增 chunk-state 3 项） | <code>t21-wemm-chunk-python-suite.txt</code> |
| <code>ghost-ane-embed ... --self-check --chunk-size 3 --self-check-output ...</code> | 0 | 300/300 checks，3/3 cases PASS；外部 compare 15/15 PASS | <code>t21-wemm-chunk-golden-cs3.{json,stdout,stderr,compare.txt}</code> |
| <code>ghost-ane-embed ... --chunk-state-check long-sequence-small.json --chunk-sizes 7,64,333,1000 --chunk-reference-dir ...</code> | 0 | 675/675 checks，3/3 cases，12 schedules；外部 compare 75 vectors/436 probes 0 failures | <code>t21-wemm-chunk-long-small.{json,stdout,stderr,compare.txt}</code> |
| <code>ghost-ane-embed ... --chunk-state-check long-sequence.json --chunk-sizes 512,3000 --chunk-reference-dir ...</code> | 0 | 335/335 checks，5/5 cases，10 schedules；外部 compare 75 vectors/108 probes 0 failures | <code>t21-wemm-chunk-long-full.{json,stdout,stderr,compare.txt}</code> |
| <code>PYTHONPATH=tools/wemm_reference ... -m wemm_reference chunk-reference ...</code> | 0 | 5 cases，25 vectors，511 boundary probes（官方参考采集，外部环境） | <code>tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B-long-state/</code> |
| <code>PYTHONPATH=tools/wemm_reference ... -m wemm_reference chunk-compare ...</code>（full） | 0 | 75 vector comparisons，108 boundary probes verified，0 failures | <code>t21-wemm-chunk-long-full.compare.txt</code> |
| <code>PYTHONPATH=tools/wemm_reference ... -m wemm_reference chunk-compare ... --allow-subset</code>（small） | 0 | 75 vector comparisons，436 boundary probes verified，0 failures | <code>t21-wemm-chunk-long-small.compare.txt</code> |

### T21 / T20 回归说明

- T01 黑盒（<code>blackbox</code>）与 T02 分词（<code>wemm_tokenizer</code>）在完整 ctest 中均 Passed；<code>gemma_tokenizer_blackbox</code> 因未传可选 EmbeddingGemma GGUF 跳过（与 T20 证据相同）。
- T20 的 <code>wemm_selfcheck_tests</code> 304 checks 0 failures 保持全绿；其源目录只读快照、篡改黄金向量/非有限值/分层/分词等控制均通过。
- T20 默认 <code>--self-check</code>（不带 <code>--chunk-size</code>）继续走原整段 <code>WemmModel::forward</code>；默认报告仅新增 <code>execution.execution_mode="whole-sequence"</code> 字段，不改变检查口径或黄金阈值。

## 未决问题与范围边界

- 本单仅完成 CPU FP32 参考路径的分块长序列状态连续性、状态清空验证与外部官方参考对齐；私有 ANE 计算段、设备执行分布/真实 ANE 主干跟踪与性能优化属 #28 及后续，HTTP 正式服务属 #29/#30，均未在本单实现，报告明确 <code>ane_used=false</code>、<code>formal_ane_success=false</code>。
- 报告中的峰值 RSS 为单个引擎进程内 whole 基线与所有分块调度的最大常驻内存（小序列为 2897.56 MiB，full 为 4446.4 MiB；官方 PyTorch 参考为 5121.72 MiB），不代表单独调度或正式服务的驻留指标；耗时受共享宿主高负载影响，仅作现场记录。
- 输出目录内的 JSON 报告与 <code>t21-wemm-chunk-long-*.compare.txt</code> 是本机真实运行产物；若重跑需相同模型文件 SHA-256 的只读 checkpoint、相同 cases 文件与 Python 验收环境（仅外部采集/复核使用，引擎运行零 Python）。
