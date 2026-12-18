# Gemma 单条文本向量官方参考与 T03 可复现证据

本目录保存 T03「Gemma 单条文本向量」的独立官方 PyTorch 参考、用例与真实原生服务证据采集脚本。
运行时 `ghost-ane-embed` 为 C++20 / Objective-C++ 原生程序，对 Python 零依赖；Python 仅在外部独立采集官方参考
与验收侧证据时使用（不是引擎运行时依赖）。

## 官方参考来源与口径

- 模型：`google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e`（Apache-2.0）
- 输入文件校验（脚本逐项核对字节数与 SHA-256）：
  - `model.safetensors`: 1488915288 bytes，`197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79`
  - `tokenizer.json`: 32170510 bytes，`4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4`
  - `config.json`: 4455 bytes，`b8f1e9931b57fbc054acdb445c41765d55b0074c58d145fa82839941ad1b5bb3`
  - `tokenizer_config.json`: 1599 bytes，`17bd5d6e9364ca49a534e1502076593317c298d4a663623091ed45388f004874`
  - `modules.json`: 413 bytes，`3d02572a0455b832de67fb8e63a54981bc7e8b46e337c95e917bd8122a533bfd`
  - `1_Pooling/config.json`: 90 bytes，`8759bdf7c77efc7df7723f64856a593c8943b71ee38baf2a88771fbaf78438f9`
  - `2_Normalize/config.json`: 97 bytes，`cdb09dfca347a56aa2d691744e38d5ad3c7cbc2834e7181272b9a15328b82524`
- 参考环境（外部验收 venv）：`torch==2.14.1`、`transformers==5.22.2`、`tokenizers==0.23.3`，CPU FP32 计算官方 BF16 权重
  （`AutoModel.from_pretrained(..., dtype=torch.float32)`，`eval()`，`torch.no_grad()`）。
- 逐样本计算：
  1. 输入序列 `token_ids = [<bos>=2] + tokenizer(text, add_special_tokens=False)['input_ids'] + [<eos>=1]`（raw，不加任务前缀）；
  2. `out = model(input_ids=torch.tensor([token_ids]))`，取 `last_hidden_state[0].float()`（`[n,768]`）；
  3. 对所有真实 token 做均值池化（`mean(dim=0)`，attention mask 全 1），再 L2 归一化；
  4. 输出 768 维 float32 参考向量。
- 精度门限：兼容包为高精度源转出的 fp16 ML Program，按共同口径对官方 FP32/BF16 参考余弦 ≥ `0.999`；
  证据同时记录实际余弦、最大绝对偏差与 L2 范数（实测最小余弦约 0.999984）。
- 本机模型路径只通过脚本参数传入，不写入仓库默认值；官方模型目录与外部 venv 均只存放在仓库外的缓存目录。

## 文件

- `generate_reference.py`：校验官方输入、生成 `references/google-embeddinggemma-2/cases.json`（输入、raw `token_ids`、`token_count`、官方 FP32 参考向量、`overflow` 77-token 拒绝输入）与 `manifest.json`。
- `collect_evidence.py`：仅用 Python 标准库启动真实 `ghost-ane-embed` 进程，通过公开 CLI/HTTP 逐项采集加载期 503→就绪 200、9 条正例、`/tokenize`、`encoding_format=float`、`model` 回显、`--embedding`/`--embeddings`/省略开关、拒绝/超长/恢复，以及 Core ML 启动日志中的 compute plan 和 `ioreg` 运行期 ANE load balancer 客户端观测；输出机器可读 JSON、逐项报告 Markdown、服务日志与 ioreg 快照。
- `references/google-embeddinggemma-2/cases.json`：9 条 raw 文本参考用例（英文、中文、代码、多语言、字面任务前缀文本、标点空白、53-token 近边界、恰好 64-token 边界）；含参考向量与官方 token ids。
- `references/google-embeddinggemma-2/manifest.json`：官方输入哈希、参考环境、用例计数与摘要、`cases.json` SHA-256、参考耗时。
- 真实服务证据位于仓库 `docs/evidence/t03-gemma-single-embedding.*`（见下方）。

## 重新生成官方参考（外部验收环境）

先准备只在仓库外使用的官方模型目录与 Python 验收环境（例如 `torch`、`transformers`、`tokenizers`、`safetensors`）。
无需在引擎运行环境安装这些包。输入哈希不符时脚本以非零退出并报错：

```bash
python tools/gemma_embedding_reference/generate_reference.py \
  --model-dir /path/to/google-embeddinggemma-2 \
  --out-dir tools/gemma_embedding_reference/references/google-embeddinggemma-2
# 预期 exit 0；本次实际运行 exit 0（9 cases，overflow 77 tokens）
```

## 重新采集真实服务证据

先按仓库根 README 构建 `build/ghost-ane-embed`，再准备只读兼容 Core ML 包目录（`EmbeddingGemma2Text.mlpackage`、`embeddings.bf16`、`tokenizer.json`；例如 `junmo-k/embeddinggemma-2-ane` @ `97558c0a567bd56e04f1a9945d69a16e1628587b`）与可写编译缓存目录。

```bash
python3 tools/gemma_embedding_reference/collect_evidence.py \
  --binary build/ghost-ane-embed \
  --model-dir /path/to/embeddinggemma-2-ane-dir \
  --cache-dir /path/to/writable/coreml-cache \
  --reference-dir tools/gemma_embedding_reference/references/google-embeddinggemma-2 \
  --out-dir docs/evidence
# 预期 exit 0；本次实际运行 exit 0，summary.all_passed=true
```

注意：本机 DSH 沙箱禁止写默认 `~/Library/Caches`，而 Core ML 自身需要可写 HOME 缓存；本次证据采集在命令前设置
`HOME=/tmp/ghostane-t03-home CFFIXED_USER_HOME=/tmp/ghostane-t03-home TMPDIR=/tmp/ghostane-t03-home/tmp`，
同时用 `--cache-dir` 明确指定编译缓存目录（实际值记录在 `actual.json.environment`）。正常未沙箱终端使用默认 HOME 即可。

## 证据产物（`docs/evidence/`）

- `t03-gemma-single-embedding.md`：逐项输入/预期/实际结果报告（加载 503→200、正例向量与偏差、`/tokenize`、`--embedding`/`--embeddings`/省略、拒绝/恢复、compute plan、ANE 运行期观测、汇总）。
- `t03-gemma-single-embedding.json`：完整机器可读结果（每用例请求、预期、实际字段、768 维向量、usage、余弦/最大偏差/范数、拒绝响应、compute plan、环境与输入哈希）。
- `t03-gemma-single-embedding.stdout.txt` / `.stderr.txt`：采集脚本输出与退出状态摘要。
- `t03-gemma-single-embedding.service-{omitted,embedding,embeddings}.log`：三种开关下真实服务启动/加载/就绪日志（含 `compute plan: function=embed_64 ops=7551; neural_engine ops=4321 weight=1.000000; unassigned ops=3230 weight=0.000000`）。
- `t03-gemma-single-embedding.ane-ioreg-during.txt`：服务存活并完成 50 次真实推理请求时 `ioreg -l -w0 -r -c H1xANELoadBalancer` 快照，含 `H1xANELoadBalancerDirectPathClient` / `IOUserClientCreator = "pid <N>, ghost-ane-embed"`。
- `t03-gemma-single-embedding.ane-ioreg-H11ANEIn.txt`：ANE 硬件节点快照（16 ANE cores、h17 架构、FirmwareLoaded=Yes）。
- `t03-gemma-single-embedding.ctest.txt`：T03 完成后全量 CTest 8/8 通过记录（含 T01/T02/T20 回归与新增测试）。

## T06 MRL 官方参考与可复现证据

- 新版官方参考文件 `references/google-embeddinggemma-2/mrl_cases.json`（`mrl_manifest.json` 记录其 SHA-256）由外部验收环境运行 `generate_mrl_reference.py` 生成：对同一 9 条 raw 文本，基于官方 PyTorch FP32 输出取前 128/256/512/768 维并各自重新 L2 归一化；768 维结果与 T03 `cases.json` 最大绝对差为 0。T03 的 `cases.json`/`manifest.json` 保持原样不变，旧 T03 证据哈希仍可复核对。
- `collect_mrl_evidence.py` 仅用 Python 标准库驱动真实 `ghost-ane-embed` 进程（运行时零 Python 依赖），独立用 hashlib 复算 5 个只读源文件哈希、权重源聚合指纹与 4 个维度签名，逐项采集：未加载/加载中/就绪的 `/props`、`/v1/models`、`/v1/embeddings` 门控；就绪能力文档全部字段；36 项 MRL 向量（9 case × 4 维）的有限值、L2 范数、官方余弦、维度与响应签名；默认维度与 768 显式请求一致性及截断关系；非法维度拒绝与恢复；服务重启签名确定性；在临时目录复制并翻转 `embeddings.bf16` 末字节后签名随源目录变化（原目录只读不变）；运行期 `ioreg` ANE 客户端观测与硬件节点快照。
- 真实逐项输入/预期/实际证据位于 `docs/evidence/t06-dimensions-signature.md` 与 `docs/evidence/t06-dimensions-signature.json`，并附 `.stdout.txt`、`.stderr.txt`、`.ctest.txt`、`.service-*.log`、`.ane-ioreg-during.txt`、`.ane-ioreg-H11ANEIn.txt`。
- 官方 MRL 参考重生成（外部验收 venv，模型目录只读）：
  ```bash
  /path/to/python tools/gemma_embedding_reference/generate_mrl_reference.py --model-dir /path/to/google-embeddinggemma-2 --out-dir tools/gemma_embedding_reference/references/google-embeddinggemma-2
  ```
- 真实服务证据重采集（沙箱内 HOME/TMPDIR 使用 /tmp 下可写目录，`--cache-dir` 指定独立编译缓存；模型与缓存目录按实际只读/可写路径替换）：
  ```bash
  HOME=/tmp/ghostane-t06-home CFFIXED_USER_HOME=/tmp/ghostane-t06-home TMPDIR=/tmp/ghostane-t06-home/tmp python3 -B tools/gemma_embedding_reference/collect_mrl_evidence.py --binary build/ghost-ane-embed --model-dir /path/to/embeddinggemma-2-ane-dir --cache-dir /path/to/writable/coreml-cache --reference-dir tools/gemma_embedding_reference/references/google-embeddinggemma-2 --out-dir docs/evidence --prefix t06-dimensions-signature --baseline 97853b6c893211c0920773f803d95b79354c8339b4e8e8d52c9e93c7b68b0ea0
  ```

## CTest 自动复核（无 Python 运行时依赖）

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DGHOSTANE_GEMMA_GGUF=/path/to/embeddinggemma-2-F16.gguf \
  -DGHOSTANE_GEMMA_COREML_DIR=/path/to/embeddinggemma-2-ane-dir
cmake --build build -j
ctest --test-dir build --output-on-failure
```

`embedding_blackbox` 以真实服务进程的 CLI/HTTP 为统一入口，读取本目录 `cases.json` 与 `mrl_cases.json` 逐项比对官方 T03 与 T06 MRL 参考、`/props`/`/v1/models` 能力与每维签名、非法维度拒绝与恢复；模型目录未提供时报告 SKIP（返回码 77）。可用 `GHOSTANE_TEST_CACHE_DIR` 复用编译缓存、`GHOSTANE_TEST_HOME` 指定子进程可写的 Core ML 缓存 HOME（测试自动把子进程 HOME/CFFIXED_USER_HOME/TMPDIR 隔离到该目录；沙箱内请指向 /tmp 下可写路径，避免 Core ML 在外部卷 HOME 下加载失败）。

## 范围边界

T03 覆盖兼容 EmbeddingGemma 2 Core ML 包的单个 64-token 短桶、单条 raw 文本、`encoding_format=float`、`--embedding`/`--embeddings`/省略开关、加载 503→200、拒绝/恢复与 ANE 运行期观测；T06 覆盖 128/256/512/768 维 MRL、非法维度拒绝、`/props`/`/v1/models` 能力与确定性 IndexSignature；T13a 覆盖自动编译、内容寻址缓存、目录优先级、manifest 校验与安全重建；T13b 覆盖 `--pack-only` 独立离线预打包、无监听退出、完整包热复用与残缺/不可编译源明确失败。批量（T08）、更长桶 128–8192（T07）、媒体塔、原始权重转换（T14）与 WeMM 签名（T25b）不在本范围。

## T13a Gemma 自动编译与缓存证据（独立采集脚本）

* `collect_cache_evidence.py`：仅用 Python 标准库（引擎运行时零 Python 依赖）启动真实
  `ghost-ane-embed` 进程，通过公开 CLI/HTTP 采集 T13a 自动编译与缓存证据：
  * 冷启动（空 `--cache-dir`）真实 `compileModelAtURL` 一次，记录编译/加载/总耗时、`manifest.json` 元数据与源文件 SHA-256 清单；
  * 热启动同一缓存与 HOME，记录 cache hit、`compile_calls=0`、`compile_ms=0`、manifest/artifact inode/mtime/size/SHA-256 不变，冷/热 9 条参考向量逐值一致且对官方参考余弦 ≥ 0.999；
  * 缓存根优先级：`--cache-dir` > `GHOST_ANE_EMBED_CACHE_DIR` > 默认 `$HOME/Library/Caches/GhostAneEmbed`（包括 CLI 与 env 同时存在、仅 env、仅默认三种真实启动）；
  * 只读源临时副本修改包结构文件 `EmbeddingGemma2Text.mlpackage/Manifest.json` 后源指纹/新缓存键变化、真实重编译、旧条目 artifact 与 manifest 原样保留不被复用；
  * 篡改缓存 `manifest.json` 的 `config.profile` 触发 invalid 与重编译；截断 manifest JSON 或破坏 artifact `model.mil` 时安全重建；
  * `--cache-dir` 指向普通文件或只读目录（0555）时非零退出并输出清晰缓存诊断；
  * 原始只读模型目录所有文件测试前后 SHA-256 与字节数逐项不变。
* 输出位于仓库 `docs/evidence/t13a-gemma-compile-cache.*`：Markdown 逐项输入/预期/实际报告、机器可读 JSON、冷/热/优先级/失效与损坏场景的服务日志、`--help` 输出、源文件 SHA-256 前后清单、单元测试输出。
* 注意：本机 DSH 沙箱禁止写默认用户目录，Core ML 内部 e5rt 运行时缓存在 `HOME/Library/Caches/ghost-ane-embed`；
  证据采集用 `--home-dir /tmp/ghostane-t13a-evidence-home` 隔离 HOME/CFFIXED_USER_HOME/TMPDIR，
  把模型编译缓存放在仓库外 `/Volumes/外挂/cache/...` 工作目录。HOME 必须位于可写本地卷（不要把 HOME 指向外置卷），否则 Core ML 内部运行时缓存初始化失败会表现为模型类型识别错误；编译缓存 `--cache-dir` 可在任意可写路径。

```bash
python3 tools/gemma_embedding_reference/collect_cache_evidence.py \
  --binary build/ghost-ane-embed \
  --model-dir /path/to/junmo-k-embeddinggemma-2-ane \
  --reference-dir tools/gemma_embedding_reference/references/google-embeddinggemma-2 \
  --out-dir docs/evidence --prefix t13a-gemma-compile-cache \
  --work-dir /path/to/outside-cache-work-dir \
  --home-dir /tmp/ghostane-t13a-evidence-home \
  --unit-test-binary build/gemma_cache_tests
# 预期 exit 0 且 summary.all_passed=true；本次实际运行结果记录在 docs/evidence/t13a-gemma-compile-cache.json
```

原生单元/黑盒复核（无 Python 依赖）：

```bash
./build/gemma_cache_tests
GHOSTANE_GEMMA_COREML_DIR=/path/to/junmo-k-embeddinggemma-2-ane \
  ./build/gemma_cache_blackbox_tests ./build/ghost-ane-embed \
  "$GHOSTANE_GEMMA_COREML_DIR" tools/gemma_embedding_reference/references/google-embeddinggemma-2
```

T13a 范围仅限自动编译、内容寻址缓存、目录优先级、manifest 校验与安全重建。`--pack-only`（T13b）见下节；原始权重转换（T14）仍不在本单与 T03 范围。

## T13b 独立离线预打包证据（独立采集脚本）

- `collect_pack_only_evidence.py`：仅 Python 标准库（引擎运行时零 Python 依赖；Python 只用于外部证据采集与独立比对），驱动真实 `ghost-ane-embed --pack-only` 与后续真实服务进程：
  - 冷预打包：空 `--cache-dir`、隔离 HOME，轮询 `--port` 验证预打包进程从未接受连接/未监听，记录 stdout 单个结构化 JSON（`valid=true`、`pack_complete=true`、`integrity_verified=true`、`listened=false`、`decision=miss/action=compile/compile_calls=1`、`cache_key`、`source_fingerprint`、实际档位/profile/桶/compute plan/耗时）；保存只读源逐文件 SHA-256（前后）、发布后的 `manifest.json` 副本与条目快照。
  - 完整包复用：同一缓存再次 `--pack-only`（`decision=hit action=load compile_calls=0 compile_ms=0 reused=true`，条目 inode/mtime/size/SHA-256 不变）；随后真实服务进程以同一缓存/HOME 启动（`decision=hit action=load compile_calls=0`，无重编译日志）并逐项验证 9 条官方 PyTorch FP32 参考向量（有限值、L2 范数、余弦 ≥ 0.999、最大绝对差）与条目不变，SIGTERM 退出码 0。
  - 残缺/不可编译源负例：缺 `embeddings.bf16`、缺 `EmbeddingGemma2Text.mlpackage/.../weight.bin`、视觉包存在但缺 `position_embeddings.f16`、必需文件齐备但 Core ML 编译失败；逐项断言退出码 1、JSON `status=error valid=false pack_complete=false`、缓存内无 `manifest.json`/staging，并记录 stderr 诊断。
  - 只读源目录所有常规文件前后逐文件与聚合指纹（与 `coreml_cache.cpp` 相同的聚合算法）及 inode/mtime/size/SHA-256 不变。
- 输出位于仓库 `docs/evidence/t13b-offline-prepack.*`：Markdown 逐项输入/预期/实际报告（`docs/evidence/t13b-offline-prepack.md`）、机器可读汇总 JSON、help 输出、cold/reuse/负例 stdout JSON 与 stderr 日志及 meta、发布 manifest 副本、缓存条目快照、warm 服务日志与逐用例参考向量结果、只读源 SHA-256 前后清单。
- 重放命令（外部工作目录必须是全新空目录；HOME/TMPDIR 使用可写本地 /tmp 目录隔离 Core ML e5rt 缓存）：
  ```bash
  HOME=/tmp/ghostane-t13b-home CFFIXED_USER_HOME=/tmp/ghostane-t13b-home TMPDIR=/tmp/ghostane-t13b-tmp \
  python3 -B tools/gemma_embedding_reference/collect_pack_only_evidence.py \
    --binary build/ghost-ane-embed \
    --model-dir /path/to/junmo-k-embeddinggemma-2-ane \
    --reference-dir tools/gemma_embedding_reference/references/google-embeddinggemma-2 \
    --out-dir docs/evidence --prefix t13b-offline-prepack \
    --work-dir /path/to/outside/ghostane-t13b-evidence \
    --home /tmp/ghostane-t13b-home --tmpdir /tmp/ghostane-t13b-tmp
  # 预期 exit 0；本次实际 exit 0，完整结果字段见 docs/evidence/t13b-offline-prepack.json
  ```
- 原生复核（无 Python 运行时依赖）：`./build/pack_only_tests`；`./build/pack_only_blackbox_tests ./build/ghost-ane-embed /path/to/junmo-k-embeddinggemma-2-ane tools/gemma_embedding_reference/references/google-embeddinggemma-2`；以及 T13a 回归 `./build/gemma_cache_tests` / `gemma_cache_blackbox_tests`。
- 范围边界：`--pack-only` 在当前构建为 EmbeddingGemma 2 文本主干准备/验证 Core ML 缓存（兼容包、T14 safetensors、T15 GGUF 共用同一缓存路径），另接入 WeMM 模型目录复用 `WemmEmbeddingEngine::load` 准备/校验 `wemm-ane-fp16` 权重缓存的结构化路径（正向验收不在本次证据范围；共享主机 ANE 资源暂不可用时实测结构化失败 exit 1 / valid=false，CPU/CoreML 路径不受影响）。媒体塔保持正常服务中的懒加载（T39a/T39b 预加载/空闲释放另立工单）。

## T05a Gemma 任务前缀官方参考与可复现证据

- **官方模板来源**：`config_sentence_transformers.json`（1565 bytes，sha256 `031e56a498d33c349ab489a21885bcfe25b4fcba841149dc99e1e90d4a7c28f5`）的 20 个 `prompts` key 逐项校验等于固定表；`query` => `task: search result | query: `，`document`/`Document` => `title: none | text: `，`Clustering` => `task: clustering | query: `，`Classification` => `task: classification | query: `，`STS` => `task: sentence similarity | query: ` 等全部按官方 config 对齐。
- **`generate_task_prompt_reference.py`**：校验官方 `google/embeddinggemma-2` @ `f9972ac22e696a105c482202646979e33e4b5a1e` 的输入文件哈希（新增 `config_sentence_transformers.json`），对外部验收 venv 的官方 PyTorch FP32 CPU 计算 17 条用例：raw（省略/显式）、query、document、中文、raw 字面模板与 `<bos>/<eos>` 标记、已带官方模板不重复、带标题文档 `title: Northern Lights | text: ...`、`prompt_name` Classification/Clustering/STS 及 search_query/search_document 别名。每条显式写出预期生效文本/模板语义（不调用引擎代码），并生成 `token_ids`、`token_count`、官方 768 维向量；`overflow` 固定 raw 恰好 64 tokens、同文本加 query/document 模板为 71/70 tokens 的预算边界。输出 `references/google-embeddinggemma-2/task_prompt_cases.json` 与 `task_prompt_manifest.json`（记录 cases SHA-256、输入哈希、官方版本与参考环境）。
- **`collect_task_prompt_evidence.py`**：仅用 Python 标准库（引擎运行时零 Python 依赖）驱动真实 `ghost-ane-embed` 进程，记录只读模型目录 5 个源文件前后 SHA-256、`/health` 加载→就绪、`/props` 实际档位/设备字段、启动日志计算计划、17 条正例逐项 HTTP 200/有限值/L2/usage/官方余弦/最大绝对差、省略=raw 字节一致、同文本 raw/query/document 互异、已带前缀/别名与规范请求向量逐值相等、flat text-only 对象 query、64-token 前缀预算超限 400 与恢复、12 类非法/冲突/媒体带前缀拒绝与恢复、运行期 12 次查询期间 `ioreg` `H1xANELoadBalancerDirectPathClient` 匹配真实 PID 及 `H11ANEIn` 硬件节点。输出 `docs/evidence/t05a-gemma-task-prefix.*`（Markdown 逐项输入/预期/实际、JSON、服务日志、ioreg 快照、stdout/stderr）。
- **重放命令**（外部验收 venv 与沙箱 HOME/TMPDIR/缓存按实际路径替换；缓存先克隆到独立目录，不写共享缓存）：
  ```bash
  # 1) 官方参考重生成（外部 PyTorch venv；模型目录只读）
  python3 -B tools/gemma_embedding_reference/generate_task_prompt_reference.py \
    --model-dir /path/to/google-embeddinggemma-2 \
    --out-dir tools/gemma_embedding_reference/references/google-embeddinggemma-2
  # 2) 真实服务证据采集（运行时仅需原生二进制；HOME/TMPDIR 在 /tmp 可写目录）
  HOME=/tmp/ghostane-t05a-home CFFIXED_USER_HOME=/tmp/ghostane-t05a-home TMPDIR=/tmp/ghostane-t05a-tmp \
  python3 -B tools/gemma_embedding_reference/collect_task_prompt_evidence.py \
    --binary build/ghost-ane-embed --model-dir /path/to/junmo-k-embeddinggemma-2-ane \
    --cache-dir /tmp/ghostane-t05a-cache \
    --reference-dir tools/gemma_embedding_reference/references/google-embeddinggemma-2 \
    --out-dir docs/evidence --prefix t05a-gemma-task-prefix
  # 预期 exit 0，summary.all_passed=true（本次实际 49/49 checks，17/17 正例，min_cosine=0.999984862）
  ```
- **原生复核（无 Python 运行时依赖）**：
  ```bash
  ./build/gemma_task_prompt_tests
  ./build/embedding_http_tests
  HOME=/tmp/ghostane-t05a-home CFFIXED_USER_HOME=/tmp/ghostane-t05a-home TMPDIR=/tmp/ghostane-t05a-tmp \
  GHOSTANE_TEST_CACHE_DIR=/tmp/ghostane-t05a-cache GHOSTANE_TEST_HOME=/tmp/ghostane-t05a-home \
  ./build/embedding_blackbox_tests ./build/ghost-ane-embed /path/to/junmo-k-embeddinggemma-2-ane \
    tools/gemma_embedding_reference/references/google-embeddinggemma-2
  ```
- **范围边界**：仅 EmbeddingGemma 2 文本、64-token 短桶、768 维；媒体带任务前缀显式拒绝，未做视觉/音频模板；WeMM 任务语义归 T25a（当前保持 non-raw 400 拒绝，未改其模型模板）。

## T07 长文本长度桶与截断参考/证据

- 官方长参考 `references/google-embeddinggemma-2/long_cases.json`（`long_manifest.json` 记录 SHA-256 与耗时）由外部验收环境运行 `generate_long_reference.py` 生成：同一 `google/embeddinggemma-2 @ f9972ac22e696a105c482202646979e33e4b5a1e` FP32 CPU 参考，覆盖 13 个文本函数桶的 26 个上下边界用例（`embed_64` 下界为可行的 2 tokens，即仅 `<bos>/<eos>`；其后每个桶下界=上一桶上限+1、上界=本桶容量），并额外计算超长 `" cat"*8300`（8302 tokens）按服务显式截断策略截到 8192 后的官方参考向量（等于 `winl8192_b512` upper-8192 边界序列 `[bos]+8190×5866+[eos]`，生成时断言两向量逐值一致）。
- 每用例输入为 raw 文本 `" cat"*(N-2)`（官方与原生 tokenizer 对每个 `" cat"` 恰产生一个 id=5866 内容 token，加 `<bos>/<eos>` 后实际评估数=N）；参考向量为官方模型对所有真实 token 的均值池化再 L2 归一化（FP32 CPU）。
- 证据采集脚本 `collect_long_evidence.py` 仅用 Python 标准库启动真实 `ghost-ane-embed` 进程，通过公开 CLI/HTTP 采集：`/props` 能力与 `length_buckets`；默认 `-c 0` 的 26 条边界正例（有限值、L2 范数、逐桶官方余弦≥0.999、实际 usage/function/bucket、首次懒加载与热请求分位耗时、峰值 RSS）；超长默认 400（`/tokenize` 独立真实 8302 tokens、错误含真实数与 `8192-token` 及 `--allow-truncate` 提示、无向量、随后恢复）；默认上下文 `--allow-truncate` 将 8302 tokens 显式截到 8192 的官方截断参考余弦与实际 usage=8192/original=8302/truncated=true；`-c 128` 接受 128 tokens 但拒绝 129 tokens；`-c 128 --allow-truncate` 将 200 tokens 截为 128 并对照官方 `embed_128` upper-128 参考；CLI 非法 `-c` 退出码 2；模型源目录前后 SHA-256 不变；进程存活时外部 `ioreg -l -w0 -r -c H1xANELoadBalancer`（匹配 `pid <N>, ghost-ane-embed`）与 `H11ANEIn` 快照。
- 真实逐项输入/预期/实际结果见 `docs/evidence/t07-long-text-truncation.md` 与 `docs/evidence/t07-long-text-truncation.json`，并附 `.help.txt`、`.service-default.log`、`.service-allow-truncate.log`、`.service-ctx128.log`、`.service-ctx128-allow-truncate.log`、`.ane-ioreg-during.txt`、`.ane-ioreg-H11ANEIn.txt`。
- 官方长参考重生成（外部验收 venv，模型目录只读；约 1 分钟）：
  ```bash
  /Volumes/外挂/cache/gemma-ref-venv/bin/python tools/gemma_embedding_reference/generate_long_reference.py \
    --model-dir /path/to/google-embeddinggemma-2 \
    --out-dir tools/gemma_embedding_reference/references/google-embeddinggemma-2
  ```
- 真实服务证据重采集（沙箱内使用 /tmp 可写 HOME 与独立编译缓存副本；复用已预热编译缓存可避免重复冷编译，多函数包只编译一次、各函数句柄按需懒加载）：
  ```bash
  HOME=/tmp/ghostane-t07-home CFFIXED_USER_HOME=/tmp/ghostane-t07-home TMPDIR=/tmp/ghostane-t07-tmp \
  python3 -B tools/gemma_embedding_reference/collect_long_evidence.py \
    --binary build/ghost-ane-embed --model-dir /path/to/junmo-k-embeddinggemma-2-ane \
    --official-model-dir /path/to/google-embeddinggemma-2 \
    --reference-dir tools/gemma_embedding_reference/references/google-embeddinggemma-2 \
    --out-dir docs/evidence --prefix t07-long-text-truncation \
    --cache-dir /path/to/warm-cache-copy --home-dir /tmp/ghostane-t07-home \
    --work-dir /tmp/ghostane-t07-work --baseline <base-commit>
  ```
- 原生单测/黑盒复核（无 Python 依赖）：
  ```bash
  ./build/gemma_text_buckets_tests && ./build/cli_long_text_tests
  GHOSTANE_TEST_CACHE_DIR=/path/to/warm-cache GHOSTANE_TEST_HOME=/tmp/ghostane-t07-home \
    ./build/gemma_long_text_blackbox_tests ./build/ghost-ane-embed /path/to/junmo-k-embeddinggemma-2-ane \
    tools/gemma_embedding_reference/references/google-embeddinggemma-2
  ```
- 范围：EmbeddingGemma 2 单条 raw 文本的 13 个长度桶（64..8192）、0/显式 `-c`、默认超长 400 与 `--allow-truncate` 显式截断；不包含批量（T08）、messages、媒体、MRL 逐桶新组合或 WeMM 长桶。
