# T13b 独立离线预打包证据（真实 Core ML / ANE 引擎进程）

- 工单：GhostAneEmbed #16 [T13b] 独立离线预打包（父项 Home Repo #13，用户故事 12）
- 分支 / 基准提交：`issue/16-t13b-offline-prepack` / `c6b962c9bffad09e39cf3956b8fbe88b4e49ed0cfef857368ef8e65f08385e1a`
- 采集时间：2026-12-18T22:04:02.367802+00:00
- 主机 / 运行时：macOS-27.2.1-arm64-arm-64bit / arm64；原生 C++20 / Objective-C++ Core ML 引擎进程，运行时零 Python 依赖（Python 仅用于本证据采集与独立比对）
- 最终引擎二进制 sha256：`0842a2e2b7fa85f176b6f74730eb8cffa9f05b9078af2611a9f42239fbd34062`

## 输入版本与配置

- 只读兼容包源：`/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane`（源目录全程只读；15 个常规文件 / 998383802 字节）
- 官方参考：`google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e`；参考文件 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t13b-offline-prepack/tools/gemma_embedding_reference/references/google-embeddinggemma-2/cases.json` sha256 `90775a092247503c9934110903d00e376bd512ac3347bbe23fcff9443c71a3b1`；参考口径 official-pytorch-fp32-cpu（FP32 compute over the official BF16 checkpoint weights，PyTorch 2.14.1 / transformers 5.22.2，CPU；L2 归一化；余弦门限 0.999）
- 实际加载档位与设备：模型 `embeddinggemma-2`、function `embed_64`、短桶 `64` tokens、profile `fp16`（requested_quant=`original`、effective_profile=`fp16`、source_dtype=`fp16-mlprogram+bf16-embedding-table`）、compute units `cpuAndNeuralEngine`、OS `Version 27.2.1 (Build 26B131)`；单进程只服务一个模型
- 实际 compute plan（Core ML 加载后检查）：`compute plan: function=embed_64 ops=7551; neural_engine ops=4321 weight=1.000000; unassigned ops=3230 weight=0.000000`
- 输出维度与 MRL：default=`768`，可选=`[128, 256, 512, 768]`；归一化协议 `l2`；声明模态 `['text', 'image']`；本次预打包实际准备塔 `['text']`，正常服务懒加载塔 `['vision']`（T39a/T39b 另行接入预加载/空闲释放）
- 环境隔离：HOME/CFFIXED_USER_HOME=`/tmp/ghostane-t13b-home`、TMPDIR=`/tmp/ghostane-t13b-tmp`；证据工作目录（仓库外）`/Volumes/外挂/cache/ghostane-t13b-evidence`；预打包缓存根 `/Volumes/外挂/cache/ghostane-t13b-evidence/cache-cold`（source=`cli:--cache-dir`）；`GHOST_ANE_EMBED_CACHE_DIR` 指向另一空目录用于验证 CLI 优先级，运行后该目录仍不存在=True

### 只读源文件指纹（测试前 = 测试后，逐文件 SHA-256 与字节数）

| 相对路径 | 字节 | 测试前 SHA-256 | 测试后 SHA-256 | 结果 |
| --- | ---: | --- | --- | --- |
| `EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel` | 25433206 | `2f6f3333c9c6e6ac6d5fc15c7c8cb0c866c463cf34ad75b1cf0fd44355d6d430` | `2f6f3333c9c6e6ac6d5fc15c7c8cb0c866c463cf34ad75b1cf0fd44355d6d430` | PASS |
| `EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights/weight.bin` | 363060416 | `44cdb8da93ec8c128e4a00972179a9551773a3c14b7db06374fa79deca01583d` | `44cdb8da93ec8c128e4a00972179a9551773a3c14b7db06374fa79deca01583d` | PASS |
| `EmbeddingGemma2Text.mlpackage/Manifest.json` | 617 | `d1e7de8b974456250e398a86cdb62b9c2bfc6fd41bc63da63c311a3a386d1dc3` | `d1e7de8b974456250e398a86cdb62b9c2bfc6fd41bc63da63c311a3a386d1dc3` | PASS |
| `EmbeddingGemma2Vision.mlpackage/Data/com.apple.CoreML/model.mlmodel` | 1732147 | `553f12838b6b043726e48a18896382d959927b884ca05c4a9a730ede099ac729` | `553f12838b6b043726e48a18896382d959927b884ca05c4a9a730ede099ac729` | PASS |
| `EmbeddingGemma2Vision.mlpackage/Data/com.apple.CoreML/weights/weight.bin` | 304079664 | `f83fbb1bc8a8d43378f9ca4b9acf91630668bfbf7d732e7b5b45afc147b19691` | `f83fbb1bc8a8d43378f9ca4b9acf91630668bfbf7d732e7b5b45afc147b19691` | PASS |
| `EmbeddingGemma2Vision.mlpackage/Manifest.json` | 617 | `23ae11e8b2c7316a83abe598e8cbf1158e1feabe25c68dd61f84b2bf4eac0032` | `23ae11e8b2c7316a83abe598e8cbf1158e1feabe25c68dd61f84b2bf4eac0032` | PASS |
| `LICENSE` | 11357 | `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` | `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` | PASS |
| `NOTICE` | 1406 | `85984dc1a9e2d3d4885020209283aa25d84952133a4e6b8d099aae573b4876dc` | `85984dc1a9e2d3d4885020209283aa25d84952133a4e6b8d099aae573b4876dc` | PASS |
| `README.md` | 13775 | `19095c71bc164b948182b00162082d06c5bf8addad950f779cc628f32ce327dc` | `19095c71bc164b948182b00162082d06c5bf8addad950f779cc628f32ce327dc` | PASS |
| `embeddings.bf16` | 268435456 | `56ebbdbfd706c827f3fae1d97aa39135c7ddc0f1e6d9b12f8565f84bbfbda877` | `56ebbdbfd706c827f3fae1d97aa39135c7ddc0f1e6d9b12f8565f84bbfbda877` | PASS |
| `manifest.json` | 24601 | `91ff64fc39cec9a55ea51eeab8440425093728df57b20770f04fe55989231d6e` | `91ff64fc39cec9a55ea51eeab8440425093728df57b20770f04fe55989231d6e` | PASS |
| `position_embeddings.f16` | 3145728 | `17de9480acc23638c0634a97ed89e51ed664433256d7d6f109587dcd91c79124` | `17de9480acc23638c0634a97ed89e51ed664433256d7d6f109587dcd91c79124` | PASS |
| `selftest.bin` | 127936 | `f3091185d13d8fc36674b03c849e363040e7484bf4ba2d9ffeba566c3228778b` | `f3091185d13d8fc36674b03c849e363040e7484bf4ba2d9ffeba566c3228778b` | PASS |
| `selftest.json` | 146366 | `cb9d7e2c7aa9ce93d1189f7ed218c4030307b2509bf42b16ad871463136fc587` | `cb9d7e2c7aa9ce93d1189f7ed218c4030307b2509bf42b16ad871463136fc587` | PASS |
| `tokenizer.json` | 32170510 | `4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4` | `4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4` | PASS |

- 只读源总数：15 个文件 / 998383802 字节；源文件整体指纹（聚合 SHA-256，与 `coreml_cache.cpp` 同一算法）：before `010b870911c64c0debc1e7532e181ce1755956923cd531707ebe49f8ca94a8ec` / after `010b870911c64c0debc1e7532e181ce1755956923cd531707ebe49f8ca94a8ec`，一致=True；逐文件 inode/mtime_ns/size/SHA-256 状态完全一致=True。
- 完整逐文件清单位于 [t13b-offline-prepack.source-sha256-before.txt](t13b-offline-prepack.source-sha256-before.txt) 与 [t13b-offline-prepack.source-sha256-after.txt](t13b-offline-prepack.source-sha256-after.txt)。

## 1) 冷 `--pack-only`：离线准备 + 完整性校验且不监听服务端口

- 输入：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t13b-offline-prepack/build/ghost-ane-embed --pack-only -m /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane --cache-dir /Volumes/外挂/cache/ghostane-t13b-evidence/cache-cold --host 127.0.0.1 --port 51865`（`--host 127.0.0.1 --port 51865` 仅用于证明预打包不监听；缓存根为全新空目录，隔离 HOME，另设 `GHOST_ANE_EMBED_CACHE_DIR` 空目录验证 CLI 优先）。
- 预期：进程退出码 0、不构造/绑定/监听任何端口（对 --port 轮询始终不可连接）、stdout 恰为一个结构化 JSON 报告；缓存决策 miss、调用 `compileModelAtURL` 一次、发布内容寻址 artifact 与 manifest、完成第二次完整性校验并报告 verified；不污染 env 缓存目录。
- 实际：exit=0、timed_out=False、进程外轮询 `--port 51865` 是否曾连接=False、stderr 含 `listening on http`=False；实测进程总耗时 245627.482 ms。报文：`status=ok`、`valid=True`、`pack_complete=True`、`integrity_verified=True`、`listened=False`、`cache_decision=miss`、`cache_action=compile`、`compile_calls=1`、`conversion_calls=0`、`reused=False`。
- 实际缓存键：`e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e`；源指纹：`010b870911c64c0debc1e7532e181ce1755956923cd531707ebe49f8ca94a8ec`；manifest：`/Volumes/外挂/cache/ghostane-t13b-evidence/cache-cold/coreml/e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e/manifest.json`；artifact：`/Volumes/外挂/cache/ghostane-t13b-evidence/cache-cold/coreml/e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e/EmbeddingGemma2Text.mlmodelc`；条目共 5 个文件 / 388327331 字节；无 staging 残留。
- manifest 校验：`manifest and artifact checksums verified (4 compiled files, 0 generated assets)`；cache_reason=`cache manifest missing: no cache entry at '/Volumes/外挂/cache/ghostane-t13b-evidence/cache-cold/coreml/e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e'`；manifest 原始副本见 [t13b-offline-prepack.cold.manifest.json](t13b-offline-prepack.cold.manifest.json)，完整 JSON 报告见 [t13b-offline-prepack.cold.json](t13b-offline-prepack.cold.json)，stderr 日志见 [t13b-offline-prepack.cold.log](t13b-offline-prepack.cold.log)。
- 计时（毫秒）：validate=0.012、conversion=0.000、compile=7505.473、load=130485.875、engine_total=245218.091、process=245534.664。

## 2) 完整包复用：再次 `--pack-only` 直接校验并命中，不重编译/不改写条目

- 输入：同一只读源、同一缓存根、同一隔离 HOME，第二次真实预打包进程：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t13b-offline-prepack/build/ghost-ane-embed --pack-only -m /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane --cache-dir /Volumes/外挂/cache/ghostane-t13b-evidence/cache-cold --host 127.0.0.1 --port 62730`。
- 预期：exit 0；不监听 --port；`status=ok valid=true pack_complete=true integrity_verified=true reused=true`；`cache_decision=hit`、`cache_action=load`、`compile_calls=0`、`compile_ms=0`；选中同一 cache key/manifest/artifact；条目文件 inode/mtime/size/SHA-256 全部不变。
- 实际：exit=0、timed_out=False、曾连接轮询端口=False、耗时 8034.581 ms；报文 `cache_decision=hit`、`cache_action=load`、`compile_calls=0`、`conversion_calls=0`、`compile_ms=0.000`、`reused=True`、`integrity_verified=True`、cache_reason=`manifest and artifact checksums verified (4 compiled files, 0 generated assets)`。
- 关键值一致：cache_key 相同=True，source_fingerprint 相同=True，manifest/artifact 路径相同=True。
- 条目状态快照前后完全一致（inode/mtime_ns/size/SHA-256）=True（前：[t13b-offline-prepack.entry-after-cold.json](t13b-offline-prepack.entry-after-cold.json)，后：[t13b-offline-prepack.entry-after-reuse.json](t13b-offline-prepack.entry-after-reuse.json)）。stderr/报文：[t13b-offline-prepack.reuse.log](t13b-offline-prepack.reuse.log) / [t13b-offline-prepack.reuse.json](t13b-offline-prepack.reuse.json)。

## 3) 正常服务复用已在预打包阶段编译好的缓存（热缓存命中，无编译调用）

- 输入：启动真实服务进程：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t13b-offline-prepack/build/ghost-ane-embed -m /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane --host 127.0.0.1 --port 63817 --cache-dir /Volumes/外挂/cache/ghostane-t13b-evidence/cache-cold`；与预打包相同缓存根与隔离 HOME。
- 预期：服务就绪 `/health` 200 ok（加载期 503 loading），日志 `coreml cache decision=hit action=load compile_calls=0 compile_ms=0`，cache key/manifest/artifact/源指纹与预打包一致，不再调用 `compileModelAtURL`，不重写缓存条目；9 条官方参考向量均有限、L2 归一化且余弦 ≥ 0.999；SIGTERM 干净退出码 0。
- 实际：ready=True、加载期采样到 503 loading=True、进程启动到 `/health` 200 实测 8248.666 ms（对比冷预打包进程 245627.482 ms）、SIGTERM 退出码=0。
- 服务 stderr 缓存日志行：`decision=hit`、`action=load`、`compile_calls=0`、`compile_ms=0.000`、`load_ms=2255.964`、`validate_ms=224.285`、`key=e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e`、`source_fingerprint=010b870911c64c0debc1e7532e181ce1755956923cd531707ebe49f8ca94a8ec`、`manifest=/Volumes/外挂/cache/ghostane-t13b-evidence/cache-cold/coreml/e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e/manifest.json`、`artifact=/Volumes/外挂/cache/ghostane-t13b-evidence/cache-cold/coreml/e6bd1a8dfd3197208795418220325f7b7b3d6621ed702531fbe5191cab0fc50e/EmbeddingGemma2Text.mlmodelc`。
- 与预打包关键值一致：key 相同=True、manifest 相同=True、artifact 相同=True、source_fingerprint 相同=True；日志无编译调用/编译错误；entry 在服务运行后仍未被改写=True（快照：[t13b-offline-prepack.entry-after-warm-serving.json](t13b-offline-prepack.entry-after-warm-serving.json)）。
- 服务完整 stderr 日志：[t13b-offline-prepack.warm.log](t13b-offline-prepack.warm.log)；逐用例机器可读结果：[t13b-offline-prepack.warm.cases.json](t13b-offline-prepack.warm.cases.json)。

### 服务 `POST /v1/embeddings` 逐项输入 / 预期 / 实际（预打包缓存热复用）

| case | 输入（raw） | 预期 tokens | 实际 usage prompt/total | 预期余弦门限 | 实际余弦 | max_abs_diff | L2 范数 | 有限值 | 结果 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- | --- |
| text-en-short | `hello world` | 4 | 4/4 | 0.999 | 0.999995605 | 0.000343755 | 0.999999995 | True | PASS |
| text-en-sentence | `The quick brown fox jumps over the lazy dog.` | 12 | 12/12 | 0.999 | 0.999984094 | 0.000655552 | 1.000000000 | True | PASS |
| text-zh-basic | `北京今天的天气怎么样？` | 8 | 8/8 | 0.999 | 0.999997236 | 0.000286234 | 0.999999997 | True | PASS |
| text-code | `def add(a, b):\n    return a + b\n` | 16 | 16/16 | 0.999 | 0.999991985 | 0.000538364 | 1.000000001 | True | PASS |
| text-multilingual | `GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。` | 22 | 22/22 | 0.999 | 0.999993890 | 0.000449382 | 1.000000005 | True | PASS |
| text-raw-literal | `task: search result \| query: What is the capital of France?` | 16 | 16/16 | 0.999 | 0.999997157 | 0.000266001 | 0.999999998 | True | PASS |
| text-punctuation-whitespace | `  Leading and trailing spaces, commas, semicolons; tabs\tok!  ` | 18 | 18/18 | 0.999 | 0.999994433 | 0.000356175 | 1.000000000 | True | PASS |
| text-near-bucket | `A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served. Reproducible checks make those claims verifiable.` | 53 | 53/53 | 0.999 | 0.999995499 | 0.000393126 | 1.000000003 | True | PASS |
| text-at-bucket-64 | `EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result. A nice natural sentence reaches the full sixty four token bucket boundary so that every row takes part in the mean pooling computation. This note adds` | 64 | 64/64 | 0.999 | 0.999995401 | 0.000364791 | 1.000000000 | True | PASS |

- 汇总：9/9 通过=True；全部有限值=True；全部 L2 归一化（|norm-1| ≤ 0.005）=True；实测最小余弦 0.999984094（门限 0.999）；最大绝对差 0.000655552。

## 4) 残缺 / 不可编译源包：明确失败且不留下有效标记

| 场景 | 输入（只读源目录的测试夹具，均指向/复制真实源文件） | 预期 | 实际退出码 | 耗时 ms | JSON status / valid / pack_complete | 缓存内 manifest 数 | staging 残留 | 实际诊断 | 结果 |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | --- | --- |
| neg-incomplete-no-table | embeddings.bf16 missing from source package | exit 1、status=error、valid=false、pack_complete=false、manifest=0、staging=0、诊断命中 `embeddings.bf16 is missing or has the wrong size` | 1 | 33.3 | error / False / False | 0 | 0 | `'/Volumes/外挂/cache/ghostane-t13b-evidence/fixtures/incomplete-no-table': embeddings.bf16 is missing or has the wrong size (expected 268435456 bytes)` | PASS |
| neg-incomplete-no-weight | Core ML package weights/weight.bin missing | exit 1、status=error、valid=false、pack_complete=false、manifest=0、staging=0、诊断命中 `weights/weight.bin` | 1 | 32.6 | error / False / False | 0 | 0 | `'/Volumes/外挂/cache/ghostane-t13b-evidence/fixtures/incomplete-no-weight': Core ML package is missing 'Data/com.apple.CoreML/weights/weight.bin'` | PASS |
| neg-incomplete-media | vision package present without position_embeddings.f16 | exit 1、status=error、valid=false、pack_complete=false、manifest=0、staging=0、诊断命中 `incomplete vision resources` | 1 | 28.1 | error / False / False | 0 | 0 | `source model package is incomplete: incomplete vision resources: missing vision position table '/Volumes/外挂/cache/ghostane-t13b-evidence/fixtures/incomplete-media/position_embeddings.f16'` | PASS |
| neg-uncompilable-package | Core ML package files present but compilation fails | exit 1、status=error、valid=false、pack_complete=false、manifest=0、staging=0、诊断命中 `compilation failed` | 1 | 672.5 | error / False / False | 0 | 0 | `Core ML package compilation failed: Failed to parse the model specification. Error: Field number 13 has wireType 6, which is not supported. (com.apple.mlassetio code 1) (cache entry '/Volumes/外挂/cache/ghostane-t13b-evidence/cache-neg-uncompilable-package/coreml/286cfefe5d7cbc526eb589eac01ba481b39780e4021560b4cfa9927e4b3186a8')` | PASS |

- neg-incomplete-no-table：报文 [t13b-offline-prepack.neg-incomplete-no-table.json](t13b-offline-prepack.neg-incomplete-no-table.json)，stderr [t13b-offline-prepack.neg-incomplete-no-table.log](t13b-offline-prepack.neg-incomplete-no-table.log)，meta [t13b-offline-prepack.neg-incomplete-no-table.meta.json](t13b-offline-prepack.neg-incomplete-no-table.meta.json)。
- neg-incomplete-no-weight：报文 [t13b-offline-prepack.neg-incomplete-no-weight.json](t13b-offline-prepack.neg-incomplete-no-weight.json)，stderr [t13b-offline-prepack.neg-incomplete-no-weight.log](t13b-offline-prepack.neg-incomplete-no-weight.log)，meta [t13b-offline-prepack.neg-incomplete-no-weight.meta.json](t13b-offline-prepack.neg-incomplete-no-weight.meta.json)。
- neg-incomplete-media：报文 [t13b-offline-prepack.neg-incomplete-media.json](t13b-offline-prepack.neg-incomplete-media.json)，stderr [t13b-offline-prepack.neg-incomplete-media.log](t13b-offline-prepack.neg-incomplete-media.log)，meta [t13b-offline-prepack.neg-incomplete-media.meta.json](t13b-offline-prepack.neg-incomplete-media.meta.json)。
- neg-uncompilable-package：报文 [t13b-offline-prepack.neg-uncompilable-package.json](t13b-offline-prepack.neg-uncompilable-package.json)，stderr [t13b-offline-prepack.neg-uncompilable-package.log](t13b-offline-prepack.neg-uncompilable-package.log)，meta [t13b-offline-prepack.neg-uncompilable-package.meta.json](t13b-offline-prepack.neg-uncompilable-package.meta.json)。

- 失败语义：源校验失败在写入缓存前即退出；进入编译阶段后失败会丢弃临时 staging，并在任何发布后/加载后失败路径调用 `invalidate_coreml_cache_entry`（先删 `manifest.json` 再删 artifact），因此以上缓存目录中无 `manifest.json`、无 `.staging-` 残留，绝不会把残缺/失败准备标为有效。正常服务后续遇到无效缓存仍按 T13a 安全重建（见回归测试）。
- 只读源全程保持只读（见上方 15 文件逐项 before/after 与聚合指纹一致）；残缺夹具本身只包含符号链接/复制副本或临时无效文件，未触碰只读源目录。

## 5) 原生命令、单元/黑盒测试与退出码

- `--help`：exit 0，列出 `--pack-only`=True、无监听说明=True；原始输出见 [t13b-offline-prepack.help.txt](t13b-offline-prepack.help.txt)。
- 证据采集脚本：`HOME=/tmp/ghostane-t13b-home CFFIXED_USER_HOME=/tmp/ghostane-t13b-home TMPDIR=/tmp/ghostane-t13b-tmp python3 -B tools/gemma_embedding_reference/collect_pack_only_evidence.py --binary build/ghost-ane-embed --model-dir /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane --reference-dir tools/gemma_embedding_reference/references/google-embeddinggemma-2 --out-dir docs/evidence --prefix t13b-offline-prepack --work-dir /Volumes/外挂/cache/ghostane-t13b-evidence --home /tmp/ghostane-t13b-home --tmpdir /tmp/ghostane-t13b-tmp`；exit 0。
- 原生单元测试 `pack_only_tests`（CLI 解析/冲突/服务专用开关拒绝/缓存失效 helper）：exit 0，30 checks, 0 failures；原始输出见 [t13b-offline-prepack.unit-tests.txt](t13b-offline-prepack.unit-tests.txt)。
- T13a 回归单元测试 `gemma_cache_tests`：exit 0，85 checks, 0 failures；原始输出见 [t13b-offline-prepack.gemma-cache-unit.txt](t13b-offline-prepack.gemma-cache-unit.txt)。
- 原生真实进程黑盒 `pack_only_blackbox_tests`（无监听轮询、完整包复用、热缓存服务与官方 9 用例向量、四类负例、只读源不变）：exit 0，66 checks, 0 failures；原始输出见 [t13b-offline-prepack.blackbox-tests.txt](t13b-offline-prepack.blackbox-tests.txt)。
- T13a 真实进程回归 `gemma_cache_blackbox_tests`（冷/热/优先级/源变化/失效/损坏 manifest 与 artifact 安全重建/不可写缓存）：exit 0，88 checks, 0 failures；原始输出见 [t13b-offline-prepack.gemma-cache-blackbox.txt](t13b-offline-prepack.gemma-cache-blackbox.txt)。说明：该 T13a 重型回归在最终防御性 `Manifest.json` 结构预校验与 Core ML 异常包装加固之前的同一分支构建上完成（加固只影响畸形/不可编译包在调用 Core ML 前的显式诊断，不改变合法包的缓存校验/重建路径）；核心单元 `gemma_cache_tests`、`pack_only_tests`、`pack_only_blackbox_tests`、`ctest` 快速集与最终证据采集均在最终二进制（sha256 `0842a2e2b7fa85f176b6f74730eb8cffa9f05b9078af2611a9f42239fbd34062`）上运行。
- 定向快速 CTest：100% tests passed out of 10；原始输出见 [t13b-offline-prepack.ctest-quick.txt](t13b-offline-prepack.ctest-quick.txt)。

复现实验命令（缓存/工作目录为仓库外路径，HOME/TMPDIR 位于可写本地 /tmp；不要求引擎运行时安装 Python）：

```bash
cmake -S . -B build -DGHOSTANE_GEMMA_COREML_DIR=/path/to/junmo-k-embeddinggemma-2-ane
cmake --build build --target ghost-ane-embed pack_only_tests pack_only_blackbox_tests -j
TMPDIR=/tmp/ghostane-t13b-tmp ./build/pack_only_tests
HOME=/tmp/ghostane-t13b-home CFFIXED_USER_HOME=/tmp/ghostane-t13b-home TMPDIR=/tmp/ghostane-t13b-tmp \
  ./build/pack_only_blackbox_tests ./build/ghost-ane-embed /path/to/junmo-k-embeddinggemma-2-ane \
  tools/gemma_embedding_reference/references/google-embeddinggemma-2
```

## 6) 范围与边界

- 本次证据覆盖 EmbeddingGemma 2 兼容 Core ML 包的独立离线预打包、完整包再次预打包与正常服务热缓存直接复用、9 条官方参考向量逐项校验、四类残缺/不可编译源拒绝及只读源前后不变。
- 同一 `GemmaEmbeddingEngine::load` 路径自然覆盖 T14 原始 safetensors 与 T15 高精度 GGUF 源的转换+编译+发布校验；本证据 run 以当前主线 EmbeddingGemma 2 兼容包为主，未另行采集其他源的单独重复证据。`--pack-only` 另接入 WeMM 模型目录复用 `WemmEmbeddingEngine::load` 准备/校验 `wemm-ane-fp16` 权重缓存的结构化路径；共享主机上对 WeMM 做的一次探索性 smoke 因暂时无 ANE 资源而按设计结构化失败（exit 1、`valid=false`、`pack_complete=false`、backend=wemm-ane，无有效标记），未在可用 ANE 资源下完成 WeMM 正向验收，因此不计入本单通过项。媒体塔在正常服务中仍懒加载（预打包仅准备文本主干缓存，报告如实列出 `prepared_towers=[text]` 与 `lazy_media_towers=[vision]`），预加载/空闲释放归 T39a/T39b，自检归 T12，远程媒体/生成/宿主集成始终排除。
- 性能数字为共享主机上的单次实际观测（采集时机器存在其他并行工作负载，冷编译/load 耗时含资源竞争）；本证据只证明离线准备与后续服务热复用分离（compile_calls=1 vs 0、compile_ms>0 vs 0、条目不变）及向量正确性，不将单次耗时当作绝对性能上限。
