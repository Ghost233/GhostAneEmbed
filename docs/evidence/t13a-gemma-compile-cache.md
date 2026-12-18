# T13a Gemma 自动编译与缓存证据（真实 Core ML / ANE 服务）

- 工单：GhostAneEmbed #15 [T13a] Gemma 自动编译与缓存（父项 Home Repo #13，用户故事 11）
- 分支 / 派单基准：`issue/15-t13a-gemma-compile-cache` / `97853b6c893211c0920773f803d95b79354c8339b4e8e8d52c9e93c7b68b0ea0`
- 采集时间：2026-12-18T16:52:30.201716+00:00
- 主机：arm64 / 27.2.1 (build 26B131) / binary sha256 `b0ddf6c48fc91fa195c653c586755ff1ebe349721d2510730871bb0251a57923`
- 原生 C++20 / Objective-C++ Core ML 引擎进程；运行时零 Python 依赖（Python 仅用于外部证据采集与独立比对）

## 输入版本与配置

- 官方参考模型：`google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e`；参考向量文件 cases.json sha256 `90775a092247503c9934110903d00e376bd512ac3347bbe23fcff9443c71a3b1`（9 条正例，official-pytorch-fp32-cpu，FP32 compute over BF16 official weights）
- 只读兼容包：`junmo-k/embeddinggemma-2-ane` @ `97558c0a567bd56e04f1a9945d69a16e1628587b`；`/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane`（源目录全程只读）
- 实际加载档位与设备：模型 `embeddinggemma-2`、function `embed_64`、短桶 `64` tokens、profile `fp16`（fp16 ML Program）、compute units `cpuAndNeuralEngine`、OS `Version 27.2.1 (Build 26B131)`；单进程只服务一个模型
- Core ML compute plan 预检（实际启动日志）：`ghost-ane-embed: compute plan: function=embed_64 ops=7551; neural_engine ops=4321 weight=1.000000; unassigned ops=3230 weight=0.000000`
- 环境隔离：HOME/CFFIXED_USER_HOME=`/private/tmp/ghostane-t13a-evidence-home`、TMPDIR=`/private/tmp/ghostane-t13a-evidence-home/tmp`（Core ML 内部 e5rt 运行时缓存与默认用户缓存 `$HOME/Library/Caches/GhostAneEmbed` 实测均在该隔离 HOME）；模型编译缓存根位于仓库外工作目录 `/Volumes/外挂/cache/ghostane-t13a-evidence` 下，原始模型目录只读

### 只读源文件指纹（测试前 = 测试后，逐文件 SHA-256 与字节数）

| 相对路径 | 字节 | 测试前 SHA-256 | 测试后 SHA-256 | 结果 |
| --- | ---: | --- | --- | --- |
| `EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel` | 25433206 | `2f6f3333c9c6e6ac6d5fc15c7c8cb0c866c463cf34ad75b1cf0fd44355d6d430` | `2f6f3333c9c6e6ac6d5fc15c7c8cb0c866c463cf34ad75b1cf0fd44355d6d430` | PASS |
| `EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights/weight.bin` | 363060416 | `44cdb8da93ec8c128e4a00972179a9551773a3c14b7db06374fa79deca01583d` | `44cdb8da93ec8c128e4a00972179a9551773a3c14b7db06374fa79deca01583d` | PASS |
| `EmbeddingGemma2Text.mlpackage/Manifest.json` | 617 | `d1e7de8b974456250e398a86cdb62b9c2bfc6fd41bc63da63c311a3a386d1dc3` | `d1e7de8b974456250e398a86cdb62b9c2bfc6fd41bc63da63c311a3a386d1dc3` | PASS |
| `LICENSE` | 11357 | `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` | `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` | PASS |
| `NOTICE` | 1406 | `85984dc1a9e2d3d4885020209283aa25d84952133a4e6b8d099aae573b4876dc` | `85984dc1a9e2d3d4885020209283aa25d84952133a4e6b8d099aae573b4876dc` | PASS |
| `README.md` | 13775 | `19095c71bc164b948182b00162082d06c5bf8addad950f779cc628f32ce327dc` | `19095c71bc164b948182b00162082d06c5bf8addad950f779cc628f32ce327dc` | PASS |
| `embeddings.bf16` | 268435456 | `56ebbdbfd706c827f3fae1d97aa39135c7ddc0f1e6d9b12f8565f84bbfbda877` | `56ebbdbfd706c827f3fae1d97aa39135c7ddc0f1e6d9b12f8565f84bbfbda877` | PASS |
| `manifest.json` | 24601 | `91ff64fc39cec9a55ea51eeab8440425093728df57b20770f04fe55989231d6e` | `91ff64fc39cec9a55ea51eeab8440425093728df57b20770f04fe55989231d6e` | PASS |
| `selftest.bin` | 127936 | `f3091185d13d8fc36674b03c849e363040e7484bf4ba2d9ffeba566c3228778b` | `f3091185d13d8fc36674b03c849e363040e7484bf4ba2d9ffeba566c3228778b` | PASS |
| `selftest.json` | 146366 | `cb9d7e2c7aa9ce93d1189f7ed218c4030307b2509bf42b16ad871463136fc587` | `cb9d7e2c7aa9ce93d1189f7ed218c4030307b2509bf42b16ad871463136fc587` | PASS |
| `tokenizer.json` | 32170510 | `4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4` | `4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4` | PASS |

- 只读源总数：11 个文件 / 689425646 字节；源文件整体指纹（聚合 SHA-256）：before `75512123cf7d809cbb9cfc4d34096899031a515251bd41ad7eca151d3f7731be` / after `75512123cf7d809cbb9cfc4d34096899031a515251bd41ad7eca151d3f7731be`，一致=True。
- 源指纹逐文件完整清单位于 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t13a-gemma-compile-cache/docs/evidence/t13a-gemma-compile-cache.source-sha256-before.txt` 与 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t13a-gemma-compile-cache/docs/evidence/t13a-gemma-compile-cache.source-sha256-after.txt`。

## 1) 冷启动：只读源首次编译并写入独立用户缓存

- 输入：`--cache-dir` 指向全新空目录，且设置 `GHOST_ANE_EMBED_CACHE_DIR` 为另一空目录（验证 CLI 优先）；真实引擎进程启动。
- 预期：缓存决策 miss；真实调用 `compileModelAtURL` 一次；写入内容寻址条目、compiled artifact 与 `manifest.json`；加载就绪后 `/v1/embeddings` 对齐官方参考。
- 实际：cache root `/Volumes/外挂/cache/ghostane-t13a-evidence/cache-cli`（source=`cli:--cache-dir`）；decision=`miss` action=`compile` compile_calls=1；compile_ms=8035.413，load_ms=25040.262，validate_ms=0.020，total_ms=63813.226；进程启动到 `/health` 200 实测 63831.2 ms；加载期 `/health` 采样到 503 loading 5056 次；SIGTERM 退出码 0。
- 实际缓存键：`a44bb1c8f15f48df871fcaeb951de222a1f2215c5df428bbf75e19030420c25d`；源指纹：`75512123cf7d809cbb9cfc4d34096899031a515251bd41ad7eca151d3f7731be`；manifest：`/Volumes/外挂/cache/ghostane-t13a-evidence/cache-cli/coreml/a44bb1c8f15f48df871fcaeb951de222a1f2215c5df428bbf75e19030420c25d/manifest.json`；artifact：`/Volumes/外挂/cache/ghostane-t13a-evidence/cache-cli/coreml/a44bb1c8f15f48df871fcaeb951de222a1f2215c5df428bbf75e19030420c25d/EmbeddingGemma2Text.mlmodelc`。
- manifest 校验：metadata/源文件清单/artifact 文件清单全部匹配=True；manifest 记录 created_at=`2026-12-18T16:45:24Z`、format=`ghostane-embed-coreml-cache-manifest/1`、config=`{"model_name": "embeddinggemma-2", "function_name": "embed_64", "bucket_tokens": 64, "compute_units": "cpuAndNeuralEngine", "profile": "fp16", "os_version": "Version 27.2.1 (Build 26B131)"}`、artifact file_count=4、artifact bytes=388323293。
- manifest 原始副本：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t13a-gemma-compile-cache/docs/evidence/t13a-gemma-compile-cache.cold.manifest.json`；服务日志：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t13a-gemma-compile-cache/docs/evidence/t13a-gemma-compile-cache.cold.log`。

### 冷启动 `/v1/embeddings` 逐项输入 / 预期 / 实际

| case | 输入（raw） | 预期 tokens | 实际 usage | 预期余弦门限 | 实际余弦 | max_abs_diff | L2 范数 | 有限值 | 结果 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| text-en-short | `hello world` | 4 | 4/4 | 0.999 | 0.999995605 | 0.000342187 | 0.999913155 | True | PASS |
| text-en-sentence | `The quick brown fox jumps over the lazy dog.` | 12 | 12/12 | 0.999 | 0.999984094 | 0.000647062 | 0.999730765 | True | PASS |
| text-zh-basic | `北京今天的天气怎么样？` | 8 | 8/8 | 0.999 | 0.999997236 | 0.000306755 | 0.999817618 | True | PASS |
| text-code | `def add(a, b):\n    return a + b\n` | 16 | 16/16 | 0.999 | 0.999991985 | 0.000546685 | 1.000344160 | True | PASS |
| text-multilingual | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 22 | 22/22 | 0.999 | 0.999993890 | 0.000462830 | 1.000140116 | True | PASS |
| text-raw-literal | `task: search result \| query: What is the capital of France?` | 16 | 16/16 | 0.999 | 0.999997157 | 0.000269681 | 0.999975922 | True | PASS |
| text-punctuation-whitespace | `  Leading and trailing spaces, commas, semicolons; tabs	ok!  ` | 18 | 18/18 | 0.999 | 0.999994433 | 0.000368804 | 0.999617032 | True | PASS |
| text-near-bucket | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 53 | 53/53 | 0.999 | 0.999995499 | 0.000390939 | 0.999905649 | True | PASS |
| text-at-bucket-64 | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 64 | 64/64 | 0.999 | 0.999995401 | 0.000366091 | 0.999658759 | True | PASS |

## 2) 热启动：命中缓存直接加载，不再调用 `compileModelAtURL`，冷/热向量一致

- 输入：同一只读源、同一 `--cache-dir`、同一 HOME；第二次启动真实引擎进程。
- 预期：缓存决策 hit；action=load；compile_calls=0、compile_ms=0；manifest 与 artifact 的 inode/mtime/size/SHA-256 全不变（未重写、未重新编译）；就绪后输出与冷启动逐值一致且仍对齐官方参考。
- 实际：decision=`hit` action=`load` compile_calls=0；compile_ms=0.000，load_ms=2009.465，validate_ms=188.470，total_ms=6889.195；启动到 `/health` 200 实测 6908.4 ms（冷启动 63831.2 ms）；加载期 503 loading 采样 555 次；SIGTERM 退出码 0。
- 实际：cached key 与冷启动一致=True；manifest 路径一致=True；源指纹一致=True；命中 reason=`manifest and artifact checksums verified (4 files)`。
- 缓存条目完整性：热启动前后条目文件状态（inode/mtime_ns/size/SHA-256）完全一致=True（5 个条目文件，共 388326499 字节）；manifest/artifact 均未被重写；日志无编译调用。
- 冷/热向量一致：逐项逐值相等=True；最大绝对差=0.0；冷/热对官方参考逐项余弦最小值=0.999984094（门限 0.999）。
- 服务日志：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t13a-gemma-compile-cache/docs/evidence/t13a-gemma-compile-cache.warm.log`。

### 热启动 `/v1/embeddings` 逐项输入 / 预期 / 实际

| case | 输入（raw） | 预期 tokens | 实际 usage | 预期余弦门限 | 实际余弦 | max_abs_diff | L2 范数 | 冷/热逐值相等 | 结果 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| text-en-short | `hello world` | 4 | 4/4 | 0.999 | 0.999995605 | 0.000342187 | 0.999913155 | True | PASS |
| text-en-sentence | `The quick brown fox jumps over the lazy dog.` | 12 | 12/12 | 0.999 | 0.999984094 | 0.000647062 | 0.999730765 | True | PASS |
| text-zh-basic | `北京今天的天气怎么样？` | 8 | 8/8 | 0.999 | 0.999997236 | 0.000306755 | 0.999817618 | True | PASS |
| text-code | `def add(a, b):\n    return a + b\n` | 16 | 16/16 | 0.999 | 0.999991985 | 0.000546685 | 1.000344160 | True | PASS |
| text-multilingual | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 22 | 22/22 | 0.999 | 0.999993890 | 0.000462830 | 1.000140116 | True | PASS |
| text-raw-literal | `task: search result \| query: What is the capital of France?` | 16 | 16/16 | 0.999 | 0.999997157 | 0.000269681 | 0.999975922 | True | PASS |
| text-punctuation-whitespace | `  Leading and trailing spaces, commas, semicolons; tabs	ok!  ` | 18 | 18/18 | 0.999 | 0.999994433 | 0.000368804 | 0.999617032 | True | PASS |
| text-near-bucket | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 53 | 53/53 | 0.999 | 0.999995499 | 0.000390939 | 0.999905649 | True | PASS |
| text-at-bucket-64 | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 64 | 64/64 | 0.999 | 0.999995401 | 0.000366091 | 0.999658759 | True | PASS |

## 3) 缓存根优先级：`--cache-dir` > `GHOST_ANE_EMBED_CACHE_DIR` > 默认独立用户缓存

| 模式 | CLI `--cache-dir` | 环境变量 `GHOST_ANE_EMBED_CACHE_DIR` | 预期生效根 | 实际根（source） | 实际决策/编译调用 | 其他目录未被写入 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cold+warm | /Volumes/外挂/cache/ghostane-t13a-evidence/cache-cli | /Volumes/外挂/cache/ghostane-t13a-evidence/cache-env-fresh | /Volumes/外挂/cache/ghostane-t13a-evidence/cache-cli | `/Volumes/外挂/cache/ghostane-t13a-evidence/cache-cli` (source=`cli:--cache-dir`) | decision=miss action=compile compile_calls=1 | True | PASS |
| cli-over-env | /Volumes/外挂/cache/ghostane-t13a-evidence/cache-cli | /Volumes/外挂/cache/ghostane-t13a-evidence/cache-env-fresh | /Volumes/外挂/cache/ghostane-t13a-evidence/cache-cli | `/Volumes/外挂/cache/ghostane-t13a-evidence/cache-cli` (source=`cli:--cache-dir`) | decision=hit action=load compile_calls=0 | True | PASS |
| env-over-default | None | /Volumes/外挂/cache/ghostane-t13a-evidence/cache-cli | /Volumes/外挂/cache/ghostane-t13a-evidence/cache-cli | `/Volumes/外挂/cache/ghostane-t13a-evidence/cache-cli` (source=`env:GHOST_ANE_EMBED_CACHE_DIR`) | decision=hit action=load compile_calls=0 | True | PASS |
| default | None | None | /private/tmp/ghostane-t13a-evidence-home/Library/Caches/GhostAneEmbed | `/private/tmp/ghostane-t13a-evidence-home/Library/Caches/GhostAneEmbed` (source=`default:$HOME/Library/Caches/GhostAneEmbed`) | decision=miss action=compile compile_calls=1 | True | PASS |

- `--help` 实际输出保存在 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t13a-gemma-compile-cache/docs/evidence/t13a-gemma-compile-cache.help.txt`，明确列出 `--cache-dir > GHOST_ANE_EMBED_CACHE_DIR > $HOME/Library/Caches/GhostAneEmbed` 优先级与缓存 manifest 复用/失效/诊断语义。
- 仅 `--cache-dir` 模式的冷启动日志：decision=miss、compile_calls=1，编译产物及 manifest 写入 `/Volumes/外挂/cache/ghostane-t13a-evidence/cache-cli`；随后热启动命中同一 cache key。
- `GHOST_ANE_EMBED_CACHE_DIR` 模式：无 `--cache-dir` 时解析到 env 路径并命中既有条目，默认 `$HOME/Library/Caches/GhostAneEmbed` 未被写入；同时给出 `--cache-dir` 与 env 时 CLI 生效且 env 目录保持不存在。
- 默认模式：两者均未提供时在 `/private/tmp/ghostane-t13a-evidence-home/Library/Caches/GhostAneEmbed` 创建独立用户缓存条目；decision=`miss`、compile_calls=1、ready=61241.2 ms，并返回官方参考一致向量。

## 4) 失败/恢复：源或配置/元数据变化与损坏缓存

### 4a) 只读源内容变化触发失效重编译（临时副本验证）

- 输入：将只读源复制到临时可写目录 `/Volumes/外挂/cache/ghostane-t13a-evidence/model-copy`，仅修改包结构文件 `EmbeddingGemma2Text.mlpackage/Manifest.json`（追加一个换行空白，JSON 仍有效）；原始只读目录未改动。修改前文件大小/哈希：`617` bytes / `d1e7de8b974456250e398a86cdb62b9c2bfc6fd41bc63da63c311a3a386d1dc3`；修改后：`618` bytes / `d3199534ed4ea4bd985eea5b325e342c0cdd874c0265fc6c344050c953ea6cd7`。
- 预期：源指纹变化 -> 新缓存键 -> 新条目独立目录，decision=miss action=compile compile_calls=1 compile_ms>0；旧条目文件与 artifact 原样保留、不被误复用；新条目就绪且向量对齐官方参考。
- 实际：源指纹 `75512123cf7d809cbb9cfc4d34096899031a515251bd41ad7eca151d3f7731be` -> `43429e9932be7f779d8fb7c43eb5733495383d18abd00c5fcf690b0b1552199a`（变化=True）；cache key `a44bb1c8f15f48df871fcaeb951de222a1f2215c5df428bbf75e19030420c25d` -> `4a5bf49215b87a261704dd9a7b888117242222f1ccd350394e8c492db75be0b2`（变化=True）；decision=`miss` action=`compile` compile_calls=1 compile_ms=8232.653 load_ms=19793.898；新 manifest=`/Volumes/外挂/cache/ghostane-t13a-evidence/cache-cli/coreml/4a5bf49215b87a261704dd9a7b888117242222f1ccd350394e8c492db75be0b2/manifest.json`（存在=True，source files 与修改后副本清单一致=True）；旧条目文件/artifact 全部状态不变=True（5 文件）；SIGTERM 退出码 0；向量逐项通过=True。

### 4b) 配置/元数据不匹配触发失效重编译

- 输入：保持只读源与缓存键不变，仅篡改缓存条目 `manifest.json` 的 `config.profile`：`fp16` -> `w8a16`。
- 预期：manifest 校验判定 invalid，诊断指出 `manifest config mismatch` 和 `profile`；重新调用编译（compile_calls=1、compile_ms>0）并原子替换 artifact/manifest；重建后 manifest 恢复 `profile=fp16`、cache key 不变；向量对齐官方参考。
- 实际：decision=`invalid` action=`compile` compile_calls=1 compile_ms=7139.149 load_ms=20294.383；reason=`manifest config mismatch for profile: found 'w8a16', expected 'fp16'`；重建后 profile=`fp16`、key 不变=True；artifact coremldata.bin inode 变化=True（重编译替换）；向量逐项通过=True；SIGTERM 退出码 0。
- 缓存键/配置绑定（model_name、function_name、bucket_tokens、compute_units、profile、os_version 任一变化均更换 key；源文件任一变化更换指纹与 key）由原生单元测试 `gemma_cache_tests` 覆盖（85 checks, 0 failures）。

### 4c) 损坏缓存安全重建

| 损坏场景 | 输入 | 预期 | 实际日志决策/诊断 | 重建后检查 | 向量 | 结果 |
| --- | --- | --- | --- | --- | --- | --- |
| manifest 截断为非法 JSON | `manifest.json` 内容改为 `{"format": ` | 本次 invalid、compile_calls=1、诊断 not valid JSON，重建有效 manifest | decision=`invalid` action=`compile` calls=1 reason=`cache manifest '/Volumes/外挂/cache/ghostane-t13a-evidence/cache-cli/coreml/a44bb1c8f15f48df871fcaeb951de222a1f2215c5df428bbf75e19030420c25d/manifest.json' is not valid JSON: JSON parse error at byte 11: unexpected end of input` | manifest 再次可解析且 key 一致=True | 逐项通过=True | PASS |
| artifact `model.mil` 被覆盖损坏 | 用损坏字符串覆盖 `model.mil`（manifest 仍有效） | 本次 invalid、compile_calls=1、诊断 artifact 大小/校验不匹配，重建完整 artifact | decision=`invalid` action=`compile` calls=1 reason=`manifest artifact size mismatch for 'model.mil': found 32 bytes, expected 25260316 bytes` | model.mil 恢复为 25260316 字节=True | 逐项通过=True | PASS |

### 4d) 不可写缓存路径的清晰诊断

| 场景 | 输入 | 预期 | 实际退出码 | 实际诊断 | 结果 |
| --- | --- | --- | ---: | --- | --- |
| cache root 指向普通文件 | `--cache-dir /Volumes/外挂/cache/ghostane-t13a-evidence/cache-path-blocking-file` | 非零退出并指出缓存目录路径/原因，不崩溃 | 1 | `ghost-ane-embed: failed to load embedding model from '/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane': cannot create Core ML cache directory '/Volumes/外挂/cache/ghostane-t13a-evidence/cache-path-blocking-file/coreml/a44bb1c8f15f48df871fcaeb951de222a1f2215c5df428bbf75e19030420c25d' under cache root '/Volumes/外挂/cache/ghostane-t13a-evidence/cache-path-blocking-file': Not a directory (check --cache-dir / GHOST_ANE_EMBED_CACHE_DIR writability)` | PASS |
| cache root 目录只读（0555） | `--cache-dir /Volumes/外挂/cache/ghostane-t13a-evidence/readonly-cache` | 非零退出并给出 Permission denied 缓存目录诊断 | 1 | `ghost-ane-embed: failed to load embedding model from '/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane': cannot create Core ML cache directory '/Volumes/外挂/cache/ghostane-t13a-evidence/readonly-cache/coreml/a44bb1c8f15f48df871fcaeb951de222a1f2215c5df428bbf75e19030420c25d' under cache root '/Volumes/外挂/cache/ghostane-t13a-evidence/readonly-cache': Permission denied (check --cache-dir / GHOST_ANE_EMBED_CACHE_DIR writability)` | PASS |

## 汇总

- CLI --help 优先级与缓存语义：PASS — `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t13a-gemma-compile-cache/docs/evidence/t13a-gemma-compile-cache.help.txt` exit=0
- 冷启动 miss/compile/manifest：PASS — ready=63831.2 ms, compile=8035.413 ms, load=25040.262 ms, key=a44bb1c8f15f...
- 热启动 hit/load/无重编译/逐值一致：PASS — ready=6908.4 ms, compile_calls=0, load=2009.465 ms, identical=True
- --cache-dir 优先于 GHOST_ANE_EMBED_CACHE_DIR：PASS — root=/Volumes/外挂/cache/ghostane-t13a-evidence/cache-cli, source=cli:--cache-dir
- GHOST_ANE_EMBED_CACHE_DIR 回退并优先于默认缓存：PASS — root=/Volumes/外挂/cache/ghostane-t13a-evidence/cache-cli, manifest_same=True
- 默认独立用户缓存目录：PASS — root=/private/tmp/ghostane-t13a-evidence-home/Library/Caches/GhostAneEmbed, ready=61241.2 ms, compile_calls=1
- 源内容变化 -> 新指纹/新 key/重编译，旧条目不被复用：PASS — old_key=a44bb1c8f15f..., new_key=4a5bf49215b8..., old_untouched=True
- manifest 元数据不匹配 -> invalid/重编译/恢复：PASS — reason=`manifest config mismatch for profile: found 'w8a16', expected 'fp16'`, inode_changed=True
- 损坏 manifest JSON -> 安全重建：PASS — reason=`cache manifest '/Volumes/外挂/cache/ghostane-t13a-evidence/cache-cli/coreml/a44bb1c8f15f48df871fcaeb951de222a1f2215c5df428bbf75e19030420c25d/manifest.json' is not valid JSON: JSON parse error at byte 11: unexpected end of input`
- 损坏 artifact -> 校验拦截并安全重建：PASS — reason=`manifest artifact size mismatch for 'model.mil': found 32 bytes, expected 25260316 bytes`
- 不可写 cache root（普通文件）清晰诊断：PASS — exit=1
- 不可写 cache root（只读目录）清晰诊断：PASS — exit=1
- 只读源测试前后内容与 SHA-256 不变：PASS — 11 files, 689425646 bytes, fingerprint_unchanged=True
- 原生单元测试 gemma_cache_tests：PASS — exit=0, 85 checks, 0 failures
- 总结果：PASS。

## 边界

本证据仅覆盖 T13a：兼容 EmbeddingGemma 2 Core ML 包的自动编译缓存、目录优先级、源/配置失效、损坏缓存安全重建与只读源完整性。`--pack-only`（T13b）、原始权重转换（T14）、更长桶/批量/MRL/媒体不在本单范围；服务能力仍保持 T03 单条 raw 文本 64-token 短桶。Core ML 内部 e5rt 运行时缓存位于 HOME 下并由系统管理，本证据同时记录隔离 HOME 与真实端到端冷/热启动耗时，不把系统缓存耗时冒充为编译缓存命中。

## 原生复核命令与退出码（最终二进制 sha256 `b0ddf6c48fc91fa195c653c586755ff1ebe349721d2510730871bb0251a57923`）

- `./build/gemma_cache_tests`：exit 0，85 checks, 0 failures；输出见 `docs/evidence/t13a-gemma-compile-cache.unit-tests.txt`。
- `ctest --test-dir build --output-on-failure -R '^(gemma_cache|embedding_http|gemma_tokenizer_json|blackbox)$'`：exit 0，4/4 passed；输出见 `docs/evidence/t13a-gemma-compile-cache.ctest-quick.txt`。
- `./build/gemma_cache_blackbox_tests ./build/ghost-ane-embed /path/to/junmo-k-embeddinggemma-2-ane tools/gemma_embedding_reference/references/google-embeddinggemma-2`：exit 0，88 checks, 0 failures；真实进程覆盖冷启动 miss/compile、热启动 hit/load（无编译调用、缓存条目 inode/mtime/SHA 不变、冷热向量逐值一致）、缓存根优先级、源变更新 key/重编译且旧条目不动、manifest 元数据不匹配、损坏 manifest/artifact 安全重建、不可写路径诊断、只读源 11 文件 SHA-256 前后不变；输出见 `docs/evidence/t13a-gemma-compile-cache.blackbox-tests.txt`。
- 现有 T03 真实服务回归 `./build/embedding_blackbox_tests ./build/ghost-ane-embed /path/to/junmo-k-embeddinggemma-2-ane tools/gemma_embedding_reference/references/google-embeddinggemma-2`（隔离 `GHOSTANE_TEST_CACHE_DIR`/`GHOSTANE_TEST_HOME`）：exit 0，119 checks, 0 failures；输出见 `docs/evidence/t13a-gemma-compile-cache.embedding-blackbox-regression.txt`。

