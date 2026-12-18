# T20 WeMM 0.9B CPU 自检证据

- 工单：GhostAneEmbed #26 [T20] WeMM 0.9B CPU 自检（父项 Home Repo #13）
- 分支 / 派单基准：`issue/26-t20-wemm-cpu-selfcheck`，基线 `a5c8e7e3c2e80a724033948d53812a78a4751f886b4c335ea48baeffe1a3e3b0`
- 日期：2026-12-18
- 主机：Apple Silicon macOS（arm64），64 GiB 内存；原生 C++20 进程，零 Python 运行时依赖
- 模型源（只读）：`/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official`
- 黄金参考：`tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B/`

## 输入版本与配置

| 输入 | 字节数 | SHA-256 |
| --- | ---: | --- |
| `config.json` | 6280 | `10311c0ed6d37e1f48528f5b16bcf23166bd9b26bbb0c1797747948bdf696939` |
| `tokenizer.json` | 19990378 | `40e444c744512f423da4c8443c47c21e22ff76056ba4e9796a81c04c13a9daf0` |
| `model.safetensors` | 1921263018 | `31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34` |
| 参考 `manifest.json` | — | `a75caca29a49d4da63f9c602aaabb1349d92dfdfef4ef64c1c3b75193c071dac` |

- 模型 id / revision：`tencent/WeMM-Embedding-Omni-0.9B` @ `027287f57de3d701f73361bfd35a141c997ebd81`。
- 自检对 manifest 列出的 9 个模型文件逐一核对 SHA-256 与字节数，全部匹配（`source/*` 检查通过）。
- 原生 `tokenizer.json` 解析：模型词表 248044、merges 247587、added tokens 34；原生 ICU 正则 + CoreFoundation NFC + BPE 与官方处理器 58 条分词夹具逐词对齐（`tests/fixtures/wemm_tokenizer_cases.json`，由官方 `processor.prepare({"text": ...})` 生成）。

## 配置 / 实际档位 / 设备

- 架构：`WeMMEmbeddingOmniModel` / `qwen3_5_text`，24 层（18 层 `linear_attention` GDN + 6 层 `full_attention`，位于 3/7/11/15/19/23）。
- hidden 1024，head_dim 256，8 Q / 2 KV heads，partial RoPE 64 @ theta 1e7，GDN 16 key heads / 16 value heads × 128，conv kernel 4，MLP intermediate 3584，`rms_norm_eps` 1e-6。
- 权重源 BF16 safetensors（只读 `mmap PROT_READ`，按行查词表向量），计算全程 CPU FP32；GDN 递推状态 FP32；池化 `bf16_prefix`；embedding token 248077；MRL 桶 64/128/256/512/1024。
- **实际档位**：`profile = "cpu-fp32-reference"`，`device = "cpu"`，`ane_used = false`，`formal_ane_success = false`。纯 CPU 仅为参考路径，不冒充正式 ANE 加速结果。

## 正例：真实权重 + 黄金参考

### 命令与实际退出码

```bash
./build/ghost-ane-embed -m '/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official' \
  --self-check --reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B \
  --self-check-output docs/evidence/t20-wemm-0.9b-cpu-selfcheck.json
# exit 0
```

完整输出见同目录：

- `t20-wemm-0.9b-cpu-selfcheck.json`：机器可读报告（含 15 组 `results` 向量）。
- `t20-wemm-0.9b-cpu-selfcheck.stdout.txt` / `.stderr.txt`：人类可读摘要与落盘诊断。
- `t20-wemm-0.9b-cpu-selfcheck.compare.txt`：独立外部工具复核输出。

摘要结果：`status=passed`，3/3 样例通过，**300/300 项检查通过、0 项失败**（9 项源哈希、3 项分词检查 ×3、4 项末位/掩码/位置/末位标记、24×3 分层 ×3、首尾隐藏/池化/向量范数与官方余弦等）。

### 逐样例逐桶结果（对官方参考）

| case | token 数 | 末位 token | MRL 维 | cosine（门限 0.9999） | max_abs_diff | L2 范数（bf16_prefix） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| text-en-basic | 7 | 248077 (`<embedding>`) | 64 | 0.999997346365 | 0.0009765625 | 0.999742197 |
| text-en-basic | 7 | 248077 | 128 | 0.999995891850 | 0.0019531250 | 1.000062542 |
| text-en-basic | 7 | 248077 | 256 | 0.999996772199 | 0.0009765625 | 0.999926541 |
| text-en-basic | 7 | 248077 | 512 | 0.999999495154 | 0.0004882812 | 0.999730692 |
| text-en-basic | 7 | 248077 | 1024 | 0.999996960830 | 0.0009765625 | 1.000071710 |
| text-zh-basic | 11 | 248077 (`<embedding>`) | 64 | 0.999997460560 | 0.0009765625 | 0.999466200 |
| text-zh-basic | 11 | 248077 | 128 | 0.999999374174 | 0.0004882812 | 1.000105737 |
| text-zh-basic | 11 | 248077 | 256 | 0.999995345609 | 0.0019531250 | 1.000039518 |
| text-zh-basic | 11 | 248077 | 512 | 0.999996366118 | 0.0009765625 | 1.000009925 |
| text-zh-basic | 11 | 248077 | 1024 | 0.999998746816 | 0.0004882812 | 1.000058711 |
| text-mixed-short | 24 | 248077 (`<embedding>`) | 64 | 0.999997734149 | 0.0019531250 | 0.999937580 |
| text-mixed-short | 24 | 248077 | 128 | 0.999998638482 | 0.0009765625 | 1.000148112 |
| text-mixed-short | 24 | 248077 | 256 | 0.999996577080 | 0.0009765625 | 1.000334097 |
| text-mixed-short | 24 | 248077 | 512 | 0.999999813033 | 0.0002441406 | 0.999941360 |
| text-mixed-short | 24 | 248077 | 1024 | 0.999999431656 | 0.0002441406 | 1.000150019 |

输入词元 id：

- text-en-basic：`[248045, 846, 198, 14556, 1814, 248046, 248077]`
- text-zh-basic：`[248045, 846, 198, 97798, 95869, 96524, 96526, 105264, 103725, 248046, 248077]`
- text-mixed-short：`[248045, 846, 198, 62499, 32, 785, 24676, 220, 95772, 7905, 35919, 220, 95802, 98836, 1165, 7782, 220, 15, 13, 24, 33, 1710, 248046, 248077]`

### 分层参考对齐（24 层 × input / mixer / output）

| case | 分层最小余弦 | 分层最大绝对偏差 |
| --- | ---: | ---: |
| text-en-basic | 0.999999999995 | 1.669e-05 |
| text-zh-basic | 0.999999999994 | 1.287e-05 |
| text-mixed-short | 0.999999999990 | 1.794e-05 |

此外以下逐项均通过（余弦 ≥ 0.9999 且有限）：
`embedding/token_embeddings`、`recurrence/layer_XX.input`、`.mixer`、`.output`（0..23，含 18 个 GDN 线性注意力层与 6 个全注意力层）、`recurrence/final_norm`、`pooling/last_token_hidden`、`pooling/mrl_064/128/256/512/1024`、`final/embedding_1024`、`native/dimension`、`native/cosine_vs_official`；分词 `input_ids`、`attention_mask`、`position_ids` 与参考精确一致，末位标记为 248077。

### 独立外部复核（仓库自带 Python 参考工具）

```bash
PYTHONPATH=tools/wemm_reference /Volumes/外挂/cache/wemm-ref-venv/bin/python \
  -m wemm_reference compare \
  --reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B \
  --candidate docs/evidence/t20-wemm-0.9b-cpu-selfcheck.json --profile fp32
# exit 0，15/15 PASS
```

输出见 `t20-wemm-0.9b-cpu-selfcheck.compare.txt`：fp32 档位下 3 样例 × 5 MRL 维共 15 项余弦全部 ≥ 0.9999 PASS。该外部核对只在验收侧运行，引擎进程与构建不依赖 Python。

### 实测耗时（本次运行，仅记录不用于性能优化结论）

生成当前 `t20-wemm-0.9b-cpu-selfcheck.json` 的热页缓存运行为：`source_hash_ms=910.5`，`tokenizer_load_ms=169.1`，`model_load_ms=210.5`，forward：text-en-basic 175.3 ms（7 token）、text-zh-basic 113.8 ms（11 token）、text-mixed-short 118.8 ms（24 token）；`total_ms=1759.4`。首次冷缓存运行曾测得 total≈4.0–11.9 s（磁盘读取与缓存波动），耗时随页面缓存变化；本证据只声明参考路径正确性，不把 CPU 耗时当作 ANE 性能结论。

## 拒绝与失败控制（真实 CLI 进程黑盒测试）

`./build/wemm_selfcheck_tests build/ghost-ane-embed '<model-dir>' tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B`
→ exit 0，304 checks / 0 failures（完整输出见 `.blackbox-tests.txt`）。其中：

| 输入 / 操作 | 预期 | 实际 |
| --- | --- | --- |
| `--self-check` 缺 `-m` | 非零退出，诊断提到 model | 通过（exit 2） |
| `-m` 缺值 | 非零退出，点名 `-m` | 通过 |
| 不存在模型目录 | 非零退出，诊断点名路径 | 通过 |
| 缺 `model.safetensors` 的模型目录 | 非零退出，诊断点名该文件 | 通过 |
| 非 WeMM 架构 config | 非零退出，显式 unsupported 诊断 | 通过 |
| 缺参考目录 | 非零退出，诊断提到 reference directory | 通过 |
| 篡改 `vectors.npz` `text-en-basic__64`（首元素 +0.10 偏移） | exit 1；报告 model/case/bucket=`mrl/064/cosine_vs_official`/profile=`cpu-fp32-reference` 与 deviation.cosine_gap>0 | 通过 |
| 篡改 `vectors.npz` `text-zh-basic__128` 首元素为 NaN（非有限） | exit 1；bucket=`mrl/128/cosine_vs_official`，deviation.reason 为 non-finite，报告 `actual` 为 null 且仍为合法 JSON | 通过 |
| 篡改 `text-mixed-short.npz` `recurrence/layer_03.mixer` 全取负 | exit 1；bucket=`recurrence/layer_03.mixer` 且 cosine_gap 明显 | 通过 |
| 篡改 `text-en-basic.npz` `tokenization/input_ids` 首元素为 1 | exit 1；bucket=`tokenization/input_ids`，报告首个差异位置/参考/候选 | 通过 |
| 即使 `--host/--port` 指向已占用端口 | 自检仍 exit 0，不监听（不打印 listening） | 通过 |
| 省略 `--self-check-output` | stdout 为完整 JSON 报告，stderr 为摘要 | 通过 |
| 省略 `--reference-dir`，cwd 在仓库根 | 自动发现 `tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B` 并通过 | 通过 |
| 全部自检运行后比对模型目录条目大小/mtime | 源目录只读、无新增/修改 | 通过 |

## 测试命令汇总

| 命令 | 退出码 | 结果 |
| --- | ---: | --- |
| `cmake -S . -B build && cmake --build build -j 8` | 0 | 原生二进制与 5 个测试目标构建成功，0 warning |
| `ctest --test-dir build --output-on-failure` | 0 | 4/4：blackbox（T01 回归）、wemm_unit、wemm_tokenizer、wemm_selfcheck |
| `./build/wemm_tests` | 0 | 45 checks / 0 failures（BF16 舍入、RMSNorm(+1)、L2 范数、bf16_prefix 池化、GDN FP32 递推、causal conv+SiLU、带门控因果全注意力） |
| `./build/wemm_tokenizer_tests '<tokenizer.json>' tests/fixtures/wemm_tokenizer_cases.json` | 0 | 59 checks / 0 failures（官方处理器 58 条输入逐词对齐 + 加载检查） |
| `./build/wemm_selfcheck_tests <exe> <model-dir> <reference-dir>` | 0 | 304 checks / 0 failures |
| 真实 `ghost-ane-embed -m <model-dir> --self-check --self-check-output ...` | 0 | 300/300 checks，3/3 cases PASS |
| 外部 `wemm_reference compare --profile fp32 --candidate <report>` | 0 | 15/15 PASS |

## 备注

- 本证据只覆盖 WeMM-Embedding-Omni-0.9B 短文本 CPU FP32 参考路径（T20）。长序列分块状态连续性（T21）、真实 ANE 计算段与硬件分布（T22 及后续）不在本单范围；本报告明确 `ane_used=false`、`formal_ane_success=false`，不把纯 CPU 通过当作正式加速成功。
- 源目录严格只读：权重以 `O_RDONLY` + `PROT_READ` mmap 读取，分词器/配置只读打开；黑盒测试前后比对源目录文件大小与 mtime 未变化。
