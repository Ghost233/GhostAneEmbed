# T39a 预加载全部可用模态塔（`--preload-all`）证据

- **工单**：Ghost233/GhostAneEmbed#51 · [T39a] 预加载全部可用模态塔（父项 Home Repo #13，用户故事 19）。
- **工作树 / 分支 / 基准 HEAD**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t39a-preload-modality-towers` · `issue/51-t39a-preload-modality-towers` · `f23312a3010fac9c88480314516a3665d8c5f1ab8b93077c42afe8196d8e807a`。
- **结论**：最终真实进程黑盒 `preload_blackbox_tests` **64 checks, 0 failures，进程退出码 0**；本单单测 `modality_preload_tests` **14 checks, 0 failures，退出码 0**；含既有秒级核心回归的指定 CTest 集合 **6/6 通过（1.98s 级，复跑 0.07s）**。
- **采集时间 / 主机 / 运行时**：2026-12-18T22:42Z（记录生成）；macOS 27.2.1 build 26B131（Darwin 27.2.0 arm64，Apple Silicon）；`ghost-ane-embed 0.1.0`（`--version` 见 [version](t39a-preload-modality-towers.version.txt)）。
- **结论口径**：`--preload-all` 在 `/health` 就绪前准备全部可用媒体塔（Gemma vision→audio）及共享多模态文本桶 `embed_512`；默认仍保持懒加载；缺失/无媒体塔明确 `unavailable/available=no/loaded=0`，不虚报。首请求、内存、向量均为同一批真实进程实测；不使用自检或计算计划冒充运行期结果。

## 输入、配置、实际档位与输出

| 项目 | 实际值 |
| --- | --- |
| 可执行文件 | `./build/ghost-ane-embed`（本次 worktree 构建，RelWithDebInfo） |
| 只读视觉/文本模型源 | `/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane`（含 Text/Vision 包、`position_embeddings.f16`） |
| 只读音频包所在模型源 | `/Volumes/外挂/cache/t36-test-model`（仅作 `EmbeddingGemma2Audio.mlpackage` 硬链接/复制来源） |
| 预热缓存来源（只读） | `/Volumes/外挂/cache/ghostane-wave5-main-cache`（文本+vision 编译产物）与 `/Volumes/外挂/cache/t36-test-cache`（`coreml_audio` 编译产物） |
| 隔离运行目录 | `GHOSTANE_TEST_HOME=/tmp/ghostane-t39a-home`，`TMPDIR=/tmp/ghostane-t39a-tmp`，测试在 `$TMPDIR/ghostane-t39a-*` 创建独立缓存克隆与临时模型目录（见 [JSON inputs](t39a-preload-modality-towers.json)） |
| 模型实际身份/能力 | `embeddinggemma-2`；`modalities=["text","image","audio"]`；`output_dimensions=768`；`mrl_dimensions=[128,256,512,768]`；`normalization=l2`；`pooling=mean`；`function=embed_64`；`bucket_tokens=64` |
| 实际档位/设备 | `requested_quant=original`；`profile=fp16`；`effective_profile=fp16`；`compute_units=cpuAndNeuralEngine`；`source_dtype=fp16-mlprogram+bf16-embedding-table`；`weight_conversion=source-fp16-passthrough-no-requantization` |
| 权源指纹 | `weight_source_sha256=e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8` |
| 视觉请求/官方参考 | 输入 `{"input":{"image":"tools/gemma_vision_reference/images/vision_gradient_96x96.png"}}`；官方 `vision_cases.json` case `image-png-gradient-only` 768d 参考，门限 cosine ≥ 0.999 |
| 音频请求/官方参考 | 输入 `{"input":{"audio":"tools/gemma_audio_reference/audio/tone440_0.8s.wav"}}`；官方 `audio_cases.json` case `audio-tone440-only` 768d 参考，门限 cosine ≥ 0.999 |
| 临时模型拼合目录 | 从上述只读源硬链接/复制出 text、vision、position、audio 到测试私有临时目录；只读源不改写。测试用 `coreml_cache` 公共 API 从预热文本产物为临时目录播种文本缓存键（文本模型仅作隔离启动夹具） |
| 宿主条件（如实披露） | 最终采集期间本机同时有其他工单的并发引擎/测试进程（负载均值约 6–21，波动明显）；所有延迟与内存均为同次真实观测，含主机竞争与 OS 内存回收影响，不作为安静主机的绝对性能基线；内存方向不做预设断言 |

### 默认懒加载、显式预加载与冷缓存编译位置

- **默认懒加载（`lazy-warm`）**：不含 `--preload-all`。`/props` 与 `/v1/models` 就绪基线：`text=loaded/available=true`，`vision=unloaded/available=true`，`audio=unloaded/available=true`；`/metrics` 基线 `text loaded=1`、`vision loaded=0`、`audio loaded=0`，`info` 均为 `unloaded/available=yes`，每塔有真实进程 RSS 样本、无 `memory_bytes` 样本。`/health` 200 前经过 `loading`。纯文本 `hello world` 200/768d/4 tokens 且未触发媒体塔。首个图片请求日志出现 vision `lazy load requested` → `ready state=lazy-loaded` 与 `gemma text bucket lazy-loaded`，随后 `/props` 仅 vision 变 `loaded`、`/metrics` `vision loaded=1`；首个音频请求触发 audio `lazy load requested` → `ready state=lazy-loaded`，随后三塔均 `loaded`。
- **显式预加载（`preload-warm`）**：`--preload-all --metrics`。启动日志包含 vision/audio `preload requested: state=unloaded -> loading` → `ready state=preloaded`、`gemma text bucket preloaded: state=loaded function=embed_512`，以及 `preload-all: requested=yes preloaded_towers=[vision,audio] lazy_unloaded_towers=[] unavailable_towers=[]`；以上均在 `/health` 200 之前完成（`saw_loading=yes`）。就绪后首次 `/props` 即三塔 `available=true/loaded=true/state=loaded`；`/metrics` 即三塔 `loaded=1`、`info state=loaded available=yes`、RSS 样本 >0、`memory_bytes` 仍省略。首图/首音频请求期间服务 stderr 增量均为 **0 字节**（无塔/文本桶加载或 `compile_calls=1` 行），请求后 `/props` 与就绪基线逐字节一致。
- **冷媒体缓存下的预加载（`preload-cold`）**：缓存克隆自热缓存后仅保留文本键、删除 vision/coreml_audio 媒体编译产物。启动日志 vision/audio 均 `cache_decision=miss cache_action=compile ... compile_calls=1` 且 `state=preloaded`；其中 vision `compile_ms=390.670 load_ms=19739.150 total_ms=50273.194`，audio `compile_ms=127.902 load_ms=28209.366 total_ms=48309.802`。就绪前已完成编译与加载（`saw_loading=yes`，ready 耗时 `172316.9 ms`）；首图/首音频请求 stderr 增量均 0 字节、耗时 `438.6 ms`/`125.5 ms`，无冷编译无懒加载；三塔在流量前 `/props`/`/metrics` 即 `loaded`，且 `memory_bytes` 仍不伪造。
- **唯一正例/拒绝/恢复与缺失塔语义**：`text-only + --preload-all` 服务正常就绪（`attempts=1`）；启动日志 `preloaded_towers=[] unavailable_towers=[vision,audio]`，无塔预加载尝试；`/props` 与 `/v1/models.data[0]` 均 `modalities=["text"]`、`vision/audio={available:false,loaded:false,state:unavailable}`；`/metrics` 明确 `vision/audio loaded=0, info{state=unavailable,available=no}` 且有 RSS 样本。图片/音频请求均返回 **HTTP 501** 且诊断含 `not available`，拒绝后文本请求 HTTP 200/768d 恢复；再次读取 `/props` 与基线逐字节相同，`/metrics` 缺失塔仍 `loaded=0`，未虚报加载。`--help` 文档化 `--preload-all` 默认/预加载/不可用语义；`--self-check --preload-all` 返回退出码 2 并说明仅服务模式。
- **CLI/指标/元数据接线**：`--preload-all` 仅服务模式（`--self-check`/`--chunk-state-check` 退出码 2）；`/props`、`/v1/models` 新增 `modality_towers`（仅观测，不改变 `IndexSignature`，单测验证）；`/metrics` 使用 T11 既有 `ghostane_modality_tower_loaded/info/process_rss_bytes`，塔状态来自真实塔加载路径回调（`loading`→`loaded`/`unloaded`/`unavailable`）；无独立塔内存实测，故不输出 `ghostane_modality_tower_memory_bytes`，不写 0。

### 启动内存对照（独立外部观测 + /metrics 对账）

所有阶段 `ghostane_process_resident_memory_bytes` / `ghostane_process_physical_footprint_bytes` 与测试对子进程 pid 的独立 `libproc proc_pid_rusage(RUSAGE_INFO_V0)` 对照比值均 **0.9998–1.0000**（差值门限 max(25%, 64MiB) 内）。以下为最终一次完整运行实际值（单位 bytes；`ext` 为独立 libproc 读数）：

| 场景/阶段 | 外部 RSS | 外部 phys_footprint | /metrics RSS | /metrics footprint |
| --- | ---: | ---: | ---: | ---: |
| lazy-warm baseline（就绪、流量前） | 1,404,305,408 | 152,405,672 | 1,404,272,640 | 152,372,904 |
| lazy-warm after-first-image | 1,605,533,696 | 351,373,184 | 1,605,533,696 | 351,373,184 |
| lazy-warm after-first-audio（最终） | 1,378,615,296 | 257,247,032 | 1,378,615,296 | 257,247,032 |
| preload-warm baseline（就绪、流量前） | 1,270,120,448 | 152,372,880 | 1,270,120,448 | 152,372,880 |
| preload-warm after-first-image | 1,348,829,184 | 227,788,600 | 1,348,829,184 | 227,788,600 |
| preload-warm after-first-audio（最终） | 1,362,182,144 | 239,994,704 | 1,362,182,144 | 239,994,704 |
| preload-cold baseline（就绪、流量前） | 1,234,583,552 | 1,217,005,272 | 1,234,567,168 | 1,216,988,888 |
| preload-cold after-first-image | 1,298,726,912 | 1,277,527,864 | 1,298,726,912 | 1,277,527,864 |
| preload-cold after-first-audio（最终） | 1,312,358,400 | 1,289,750,352 | 1,312,358,400 | 1,289,750,352 |

同次 warm 对照差值（preload-warm − lazy-warm）：baseline RSS **−134,184,960 B（−9.56%）**、footprint **−32,792 B（−0.02%）**；after-media RSS **−16,433,152 B（−1.19%）**、footprint **−17,252,328 B（−6.71%）**。本次观测**没有**得到“预加载就绪基线内存一定更高”的方向性结论：在宿主并发负载和 macOS 可回收/压缩页面影响下，RSS 与 phys_footprint 的变化不一致且可被系统回收；因此测试将两模式内存作为可复核的实际观测对照记录（不预设方向、不虚报塔独立内存），不将单次数值包装成稳定基准。冷预加载 baseline 的 footprint 显著高于热预加载，符合冷启动编译产物/加载页驻留的额外成本。

### 首次请求与向量对照

| 指标 | lazy-warm（默认懒加载） | preload-warm（热缓存预加载） | preload-cold（冷媒体缓存预加载） |
| --- | ---: | ---: | ---: |
| ready_ms（spawn → /health 200） | 41,950.2 | 138,338.3 | 172,316.9 |
| 首次图片请求 ms | 63,417.2 | 445.3 | 438.6 |
| 首次音频请求 ms | 25,770.5 | 124.8 | 125.5 |
| 图片向量维度/有限/L2 norm | 768 / 是 / 1.00000000684 | 768 / 是 / 1.00000000684 | 768 / 是 / 1.00000000684 |
| 图片 prompt_tokens | 260 | 260 | 260 |
| 图片官方参考 cosine | 0.999980866379 | 0.999980866379 | 0.999980866379 |
| 音频向量维度/有限/L2 norm | 768 / 是 / 1.00000000391 | 768 / 是 / 1.00000000391 | 768 / 是 / 1.00000000391 |
| 音频 prompt_tokens | 24 | 24 | 24 |
| 音频官方参考 cosine | 0.999952801845 | 0.999952801845 | 0.999952801845 |
| 首请求日志塔/桶加载或冷编译 | vision+embed_512 / audio 懒加载，`compile_calls=0`（热缓存） | 无（delta 0 B） | 无（delta 0 B）；编译已在启动期 `compile_calls=1` |

跨模式向量（真实 HTTP 响应逐值比较）：lazy-warm 对 preload-warm：image cosine=**1.000000000**、max_abs=**0.000000000**，audio cosine=**1.000000000**、max_abs=**0.000000000**；lazy-warm 对 preload-cold：image/audio cosine 均 **1.000000000**、max_abs 均 **0.000000000**。即预加载/冷编译位置不改变向量；默认懒加载与显式预加载的首请求延迟差来自塔/文本桶准备前移。延迟绝对值受并发宿主负载影响（尤其冷编译在重负载下变慢约 2–3 倍），未做分位/吞吐优化宣称。

## 复现命令（模型与缓存均外部注入，CMake/源码无本机绝对路径默认值）

```bash
cd /Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t39a-preload-modality-towers
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DGHOSTANE_GEMMA_COREML_DIR=/path/to/embeddinggemma-2-ane-dir \
  -DGHOSTANE_GEMMA_AUDIO_MODEL_DIR=/path/to/audio-package-model-dir
cmake --build build --target ghost-ane-embed modality_preload_tests preload_blackbox_tests -j
./build/modality_preload_tests
ctest --test-dir build -R '^(modality_preload|metrics|model_metadata|pooling|embedding_http|ane_quant)$' --output-on-failure
export HOME=/tmp/ghostane-t39a-home CFFIXED_USER_HOME=/tmp/ghostane-t39a-home TMPDIR=/tmp/ghostane-t39a-tmp
export GHOSTANE_TEST_CACHE_DIR=/path/to/warm-text-vision-cache
export GHOSTANE_TEST_AUDIO_CACHE_DIR=/path/to/warm-audio-cache
export GHOSTANE_TEST_HOME=/tmp/ghostane-t39a-home
export GHOSTANE_TEST_EVIDENCE_DIR="$PWD/docs/evidence"
export GHOSTANE_TEST_EVIDENCE_JSON="$PWD/docs/evidence/t39a-preload-modality-towers.json"
./build/preload_blackbox_tests ./build/ghost-ane-embed \
  /path/to/embeddinggemma-2-ane-dir /path/to/audio-package-model-dir \
  tools/gemma_vision_reference/references/google-embeddinggemma-2 \
  tools/gemma_vision_reference/images \
  tools/gemma_audio_reference/references/google-embeddinggemma-2 \
  tools/gemma_audio_reference/audio
```

本次实际运行使用的只读模型/参考/预热缓存目录见 [JSON inputs](t39a-preload-modality-towers.json)；测试把缓存硬链接/克隆到私有 `$TMPDIR` 下，不修改只读源。服务子进程由测试按精确 PID `SIGTERM` 回收并断言退出码 0；超时/终止只对精确子 PID 发信号。

## 逐项输入、预期与实际结果（64 项，全部通过）

下表由最终运行生成的 [t39a-preload-modality-towers.json](t39a-preload-modality-towers.json) 逐项转写（原始 `stdout/stderr` 见 [blackbox-tests.txt](t39a-preload-modality-towers.blackbox-tests.txt)）：

| ID | 检查项 | 输入 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- | --- | --- |
| T39A-CLI-HELP | --help documents --preload-all, default lazy and unavailable semantics | ghost-ane-embed --help | exit 0; mentions --preload-all, default, preloaded towers, unavailable | exit=0; mentions=yes | 通过 |
| T39A-CLI-REJECT | --preload-all rejected outside serving mode with exit 2 | ghost-ane-embed -m <dir> --self-check --preload-all | exit code 2; stderr names --preload-all and serving mode | exit=2; output=ghost-ane-embed: option '--preload-all' is only valid in serving mode Try 'ghost-ane-embed --help' for more information. | 通过 |
| T39A-TEXTONLY-READY | text-only model starts ready with --preload-all (no media tower to preload) | ghost-ane-embed -m <text-only-dir> --cache-dir <cache> --metrics --preload-all | /health 200 ok; transient CoreML internal-failure startup retried up to 3 attempts | ready=yes; attempts=1 | 通过 |
| T39A-TEXTONLY-LOG | --preload-all logs empty preloaded set and explicit unavailable towers | startup log for text-only model with --preload-all | preload-all requested=yes preloaded_towers=[] unavailable_towers=[vision,audio]; no tower preload attempts | log_matched=yes | 通过 |
| T39A-TEXTONLY-PROPS | text-only model reports unavailable vision/audio explicitly and never claims them loaded | GET /props and GET /v1/models with no media towers | modalities=[text]; text loaded; vision/audio available=no loaded=no state=unavailable | props{available=yes loaded=yes state=loaded; vision available=no loaded=no state=unavailable; audio available=no loaded=no state=unavailable}; models_matched=yes | 通过 |
| T39A-TEXTONLY-METRICS | metrics explicitly report unavailable vision/audio with loaded=0 and no memory fabrication | GET /metrics on text-only --preload-all service before traffic | text loaded=1 state=loaded; vision/audio loaded=0 state=unavailable available=no; RSS samples >0; memory_bytes absent | text_loaded=1; vision_loaded=0; audio_loaded=0 | 通过 |
| T39A-TEXTONLY-REJECT-RECOVER | missing image/audio towers reject 501 with clear diagnostic and text recovers | POST image then audio then text on text-only --preload-all service | image/audio HTTP 501 naming unavailable resources; text HTTP 200 768 finite; no false load claim | image_status=501; audio_status=501; text_status=200 | 通过 |
| T39A-TEXTONLY-NO-FALSE-LOAD | rejected media requests never flip unavailable towers to loaded | GET /metrics and /props after image/audio 501 rejections | vision/audio remain unavailable/loaded=0; /props unchanged | vision_loaded=0; audio_loaded=0; props_identical=yes | 通过 |
| T39A-TEXTONLY-SHUTDOWN | text-only service exits cleanly on SIGTERM | SIGTERM to exact child pid | exit code 0 | exit 0 | 通过 |
| T39A-lazy-warm-READY | service becomes ready and reports loading while preparing towers | ghost-ane-embed (default lazy) --metrics -m <model> --cache-dir <isolated-cache> | /health 200 ok; loading 503 observed during asynchronous startup; ready_ms measured; transient CoreML internal-failure startup retried up to 3 attempts | ready=yes; saw_loading=yes; attempts=1; ready_ms=41950.2 | 通过 |
| T39A-lazy-warm-STARTUP-MODE | default startup keeps vision/audio towers unloaded (lazy on demand) | service startup log before any media request (lazy-unloaded) | vision+audio state=lazy-unloaded, no tower ready/preload/text-bucket lazy log before requests | preload_logs=matched; cold_compile_at_startup=not-required; log_head=ghost-ane-embed: pooling constraint: model=embeddinggemma-2 native=mean normalization=l2 requested=omitted action=accepted-native ghost-ane-embed: Core ML cache root: /tmp/ghostane-t39a-tmp/ghostane-t39a-NXscp4/cache-warm (source=cli:--cache-dir) ghost-ane-embed listening on http://127.0.0.1:51460 ( | 通过 |
| T39A-lazy-warm-PROPS-BEFORE | /props reports text loaded and vision/audio available but unloaded at startup | GET /props at ready before traffic | text available=yes loaded=yes state=loaded; vision/audio available=yes loaded=no state=unloaded | text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=no state=unloaded}; audio{available=yes loaded=no state=unloaded} | 通过 |
| T39A-lazy-warm-METRICS-BEFORE | /metrics reports text loaded and vision/audio unloaded available before media traffic | GET /metrics at ready before traffic | loaded 1 only for actually loaded towers; info state matches; process RSS sample >0; memory_bytes omitted | text{loaded=1,1}; vision{loaded=0}; audio{loaded=0} | 通过 |
| T39A-lazy-warm-MEMORY-BASELINE | baseline RSS/footprint gauges cross-check with independent libproc child observation | GET /metrics memory gauges vs libproc proc_pid_rusage(pid) before media requests | both metric and external RSS/footprint >0; difference within max(25%, 64MiB) | metric_rss=1404272640 ext_rss=1404305408 ratio=1.0000; metric_footprint=152372904 ext_footprint=152405672 ratio=0.9998 | 通过 |
| T39A-lazy-warm-TEXT-BEFORE-MEDIA | text embedding works before/without media tower activation | POST /v1/embeddings {input:hello world} before first media request | HTTP 200, 768 finite L2 values, positive tokens | status=200; dims=768; norm=1.000000; tokens=4 | 通过 |
| T39A-lazy-warm-IMAGE | first image request succeeds against official reference vector | {"input":{"image":"tools/gemma_vision_reference/images/vision_gradient_96x96.png"}} | HTTP 200, 768 finite L2 values, positive tokens, cosine vs official reference >= 0.999 | status=200; dims=768; finite=yes; norm=1.000000; tokens=260; reference_cos=0.999980866; first_request_ms=63417.2 | 通过 |
| T39A-lazy-warm-IMAGE-TRIGGER | lazy first image request loads vision tower and shared embed_512 bucket, not audio | service stderr delta produced while serving first image request | vision lazy load requested + vision ready state=lazy-loaded + text bucket lazy-loaded; no audio ready | delta_bytes=1380; delta_head=ghost-ane-embed: gemma vision tower lazy load requested: state=unloaded -> loading function=vision_280 package=/tmp/ghostane-t39a-tmp/ghostane-t39a-NXscp4/model-both/EmbeddingGemma2Vision.mlpackage ghost-ane-embed: gemma vision tower ready: state=lazy-loaded f | 通过 |
| T39A-lazy-warm-PROPS-AFTER-IMAGE | /props updates vision tower to loaded after image request; audio remains unloaded | GET /props after first image request | vision available=yes loaded=yes state=loaded; audio available=yes loaded=no state=unloaded | vision{available=yes loaded=yes state=loaded}; audio{available=yes loaded=no state=unloaded}; identical_to_before=no | 通过 |
| T39A-lazy-warm-METRICS-AFTER-IMAGE | real vision tower lifecycle state is reflected in /metrics after image request | GET /metrics after first image request | vision loaded=1 info state=loaded available=yes; audio loaded=0 state=unloaded available=yes | vision_loaded=1; audio_loaded=0 | 通过 |
| T39A-lazy-warm-AUDIO | first audio request succeeds against official reference vector | {"input":{"audio":"tools/gemma_audio_reference/audio/tone440_0.8s.wav"}} | HTTP 200, 768 finite L2 values, positive tokens, cosine vs official reference >= 0.999 | status=200; dims=768; finite=yes; norm=1.000000; tokens=24; reference_cos=0.999952802; first_request_ms=25770.5 | 通过 |
| T39A-lazy-warm-AUDIO-TRIGGER | lazy first audio request loads the audio tower on demand | service stderr delta produced while serving first audio request | audio lazy load requested + audio ready state=lazy-loaded | delta_bytes=834; delta_head=ghost-ane-embed: gemma audio tower lazy load requested: state=unloaded -> loading function=audio_512 source=auto ghost-ane-embed: gemma audio tower ready: state=lazy-loaded function=audio_512 profile=fp16 compute_units=cpuAndNeuralEngine bucket_tokens=512 cach | 通过 |
| T39A-lazy-warm-PROPS-AFTER-AUDIO | /props reports all three towers loaded after both media requests | GET /props after first audio request | text/vision/audio available=yes loaded=yes state=loaded | text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=yes state=loaded}; audio{available=yes loaded=yes state=loaded}; identical_to_before=no | 通过 |
| T39A-lazy-warm-METRICS-AFTER-AUDIO | all loaded towers are observable in /metrics with real RSS samples and no fabricated memory | GET /metrics after first audio request | text/vision/audio loaded=1 state=loaded available=yes; process RSS sample per tower >0; memory_bytes omitted | text_loaded=1; vision_loaded=1; audio_loaded=1 | 通过 |
| T39A-lazy-warm-MEMORY-AFTER-MEDIA | final RSS/footprint gauges cross-check with independent libproc child observation | GET /metrics memory gauges vs libproc proc_pid_rusage(pid) after image+audio requests | both metric and external RSS/footprint >0; difference within max(25%, 64MiB) | metric_rss=1378615296 ext_rss=1378615296 ratio=1.0000; metric_footprint=257247032 ext_footprint=257247032 ratio=1.0000 | 通过 |
| T39A-lazy-warm-SHUTDOWN | service exits cleanly on SIGTERM (exact child pid) | SIGTERM to child pid 95834 | exit code 0 | exit 0 | 通过 |
| T39A-preload-warm-READY | service becomes ready and reports loading while preparing towers | ghost-ane-embed --preload-all --metrics -m <model> --cache-dir <isolated-cache> | /health 200 ok; loading 503 observed during asynchronous startup; ready_ms measured; transient CoreML internal-failure startup retried up to 3 attempts | ready=yes; saw_loading=yes; attempts=1; ready_ms=138338.3 | 通过 |
| T39A-preload-warm-STARTUP-MODE | --preload-all compiles/loads vision, audio and shared multimodal text bucket before readiness | service startup log before any media request (preload requested) | vision+audio preload requested/ready state=preloaded, text bucket preloaded, preload-all summary, no lazy tower load | preload_logs=matched; cold_compile_at_startup=not-required; log_head=ghost-ane-embed: pooling constraint: model=embeddinggemma-2 native=mean normalization=l2 requested=omitted action=accepted-native ghost-ane-embed: Core ML cache root: /tmp/ghostane-t39a-tmp/ghostane-t39a-NXscp4/cache-warm (source=cli:--cache-dir) ghost-ane-embed listening on http://127.0.0.1:54918 ( | 通过 |
| T39A-preload-warm-PROPS-BEFORE | /props reports all three towers loaded before the first media request | GET /props at ready before traffic | text/vision/audio available=yes loaded=yes state=loaded | text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=yes state=loaded}; audio{available=yes loaded=yes state=loaded} | 通过 |
| T39A-preload-warm-METRICS-BEFORE | /metrics reports loaded/info/RSS for all towers before traffic; no invented tower memory gauge | GET /metrics at ready before traffic | loaded 1 only for actually loaded towers; info state matches; process RSS sample >0; memory_bytes omitted | text{loaded=1,1}; vision{loaded=1}; audio{loaded=1} | 通过 |
| T39A-preload-warm-MEMORY-BASELINE | baseline RSS/footprint gauges cross-check with independent libproc child observation | GET /metrics memory gauges vs libproc proc_pid_rusage(pid) before media requests | both metric and external RSS/footprint >0; difference within max(25%, 64MiB) | metric_rss=1270120448 ext_rss=1270120448 ratio=1.0000; metric_footprint=152372880 ext_footprint=152372880 ratio=1.0000 | 通过 |
| T39A-preload-warm-TEXT-BEFORE-MEDIA | text embedding works before/without media tower activation | POST /v1/embeddings {input:hello world} before first media request | HTTP 200, 768 finite L2 values, positive tokens | status=200; dims=768; norm=1.000000; tokens=4 | 通过 |
| T39A-preload-warm-IMAGE | first image request succeeds against official reference vector | {"input":{"image":"tools/gemma_vision_reference/images/vision_gradient_96x96.png"}} | HTTP 200, 768 finite L2 values, positive tokens, cosine vs official reference >= 0.999 | status=200; dims=768; finite=yes; norm=1.000000; tokens=260; reference_cos=0.999980866; first_request_ms=445.3 | 通过 |
| T39A-preload-warm-IMAGE-TRIGGER | preloaded first image request performs no tower/text-bucket load or compile | service stderr delta produced while serving first image request | no gemma vision/audio/text-bucket load/ready lines and no compile_calls=1 | delta_bytes=0; delta_head= | 通过 |
| T39A-preload-warm-PROPS-AFTER-IMAGE | /props remains identical after image request while all towers stay loaded | GET /props after first image request | byte-identical to ready /props; vision/audio loaded=yes state=loaded | vision{available=yes loaded=yes state=loaded}; audio{available=yes loaded=yes state=loaded}; identical_to_before=yes | 通过 |
| T39A-preload-warm-METRICS-AFTER-IMAGE | real vision tower lifecycle state is reflected in /metrics after image request | GET /metrics after first image request | vision loaded=1 state=loaded; audio still loaded=1 state=loaded | vision_loaded=1; audio_loaded=1 | 通过 |
| T39A-preload-warm-AUDIO | first audio request succeeds against official reference vector | {"input":{"audio":"tools/gemma_audio_reference/audio/tone440_0.8s.wav"}} | HTTP 200, 768 finite L2 values, positive tokens, cosine vs official reference >= 0.999 | status=200; dims=768; finite=yes; norm=1.000000; tokens=24; reference_cos=0.999952802; first_request_ms=124.8 | 通过 |
| T39A-preload-warm-AUDIO-TRIGGER | preloaded first audio request performs no tower/text-bucket load or compile | service stderr delta produced while serving first audio request | no gemma vision/audio/text-bucket load/ready lines and no compile_calls=1 | delta_bytes=0; delta_head= | 通过 |
| T39A-preload-warm-PROPS-AFTER-AUDIO | /props stays byte-identical after both media requests | GET /props after first audio request | byte-identical to ready /props with all towers loaded | text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=yes state=loaded}; audio{available=yes loaded=yes state=loaded}; identical_to_before=yes | 通过 |
| T39A-preload-warm-METRICS-AFTER-AUDIO | all loaded towers are observable in /metrics with real RSS samples and no fabricated memory | GET /metrics after first audio request | text/vision/audio loaded=1 state=loaded available=yes; process RSS sample per tower >0; memory_bytes omitted | text_loaded=1; vision_loaded=1; audio_loaded=1 | 通过 |
| T39A-preload-warm-MEMORY-AFTER-MEDIA | final RSS/footprint gauges cross-check with independent libproc child observation | GET /metrics memory gauges vs libproc proc_pid_rusage(pid) after image+audio requests | both metric and external RSS/footprint >0; difference within max(25%, 64MiB) | metric_rss=1362182144 ext_rss=1362182144 ratio=1.0000; metric_footprint=239994704 ext_footprint=239994704 ratio=1.0000 | 通过 |
| T39A-preload-warm-SHUTDOWN | service exits cleanly on SIGTERM (exact child pid) | SIGTERM to child pid 97020 | exit code 0 | exit 0 | 通过 |
| T39A-preload-cold-READY | service becomes ready and reports loading while preparing towers | ghost-ane-embed --preload-all --metrics -m <model> --cache-dir <isolated-cache> | /health 200 ok; loading 503 observed during asynchronous startup; ready_ms measured; transient CoreML internal-failure startup retried up to 3 attempts | ready=yes; saw_loading=yes; attempts=1; ready_ms=172316.9 | 通过 |
| T39A-preload-cold-STARTUP-MODE | --preload-all compiles/loads vision, audio and shared multimodal text bucket before readiness | service startup log before any media request (preload requested) | vision+audio preload requested/ready state=preloaded, text bucket preloaded, preload-all summary, no lazy tower load | preload_logs=matched; cold_compile_at_startup=yes(miss>=2,compile_calls=1>=2); log_head=ghost-ane-embed: pooling constraint: model=embeddinggemma-2 native=mean normalization=l2 requested=omitted action=accepted-native ghost-ane-embed: Core ML cache root: /tmp/ghostane-t39a-tmp/ghostane-t39a-NXscp4/cache-cold-preload (source=cli:--cache-dir) ghost-ane-embed listening on http://127.0.0.1 | 通过 |
| T39A-preload-cold-PROPS-BEFORE | /props reports all three towers loaded before the first media request | GET /props at ready before traffic | text/vision/audio available=yes loaded=yes state=loaded | text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=yes state=loaded}; audio{available=yes loaded=yes state=loaded} | 通过 |
| T39A-preload-cold-METRICS-BEFORE | /metrics reports loaded/info/RSS for all towers before traffic; no invented tower memory gauge | GET /metrics at ready before traffic | loaded 1 only for actually loaded towers; info state matches; process RSS sample >0; memory_bytes omitted | text{loaded=1,1}; vision{loaded=1}; audio{loaded=1} | 通过 |
| T39A-preload-cold-MEMORY-BASELINE | baseline RSS/footprint gauges cross-check with independent libproc child observation | GET /metrics memory gauges vs libproc proc_pid_rusage(pid) before media requests | both metric and external RSS/footprint >0; difference within max(25%, 64MiB) | metric_rss=1234567168 ext_rss=1234583552 ratio=1.0000; metric_footprint=1216988888 ext_footprint=1217005272 ratio=1.0000 | 通过 |
| T39A-preload-cold-TEXT-BEFORE-MEDIA | text embedding works before/without media tower activation | POST /v1/embeddings {input:hello world} before first media request | HTTP 200, 768 finite L2 values, positive tokens | status=200; dims=768; norm=1.000000; tokens=4 | 通过 |
| T39A-preload-cold-IMAGE | first image request succeeds against official reference vector | {"input":{"image":"tools/gemma_vision_reference/images/vision_gradient_96x96.png"}} | HTTP 200, 768 finite L2 values, positive tokens, cosine vs official reference >= 0.999 | status=200; dims=768; finite=yes; norm=1.000000; tokens=260; reference_cos=0.999980866; first_request_ms=438.6 | 通过 |
| T39A-preload-cold-IMAGE-TRIGGER | preloaded first image request performs no tower/text-bucket load or compile | service stderr delta produced while serving first image request | no gemma vision/audio/text-bucket load/ready lines and no compile_calls=1 | delta_bytes=0; delta_head= | 通过 |
| T39A-preload-cold-PROPS-AFTER-IMAGE | /props remains identical after image request while all towers stay loaded | GET /props after first image request | byte-identical to ready /props; vision/audio loaded=yes state=loaded | vision{available=yes loaded=yes state=loaded}; audio{available=yes loaded=yes state=loaded}; identical_to_before=yes | 通过 |
| T39A-preload-cold-METRICS-AFTER-IMAGE | real vision tower lifecycle state is reflected in /metrics after image request | GET /metrics after first image request | vision loaded=1 state=loaded; audio still loaded=1 state=loaded | vision_loaded=1; audio_loaded=1 | 通过 |
| T39A-preload-cold-AUDIO | first audio request succeeds against official reference vector | {"input":{"audio":"tools/gemma_audio_reference/audio/tone440_0.8s.wav"}} | HTTP 200, 768 finite L2 values, positive tokens, cosine vs official reference >= 0.999 | status=200; dims=768; finite=yes; norm=1.000000; tokens=24; reference_cos=0.999952802; first_request_ms=125.5 | 通过 |
| T39A-preload-cold-AUDIO-TRIGGER | preloaded first audio request performs no tower/text-bucket load or compile | service stderr delta produced while serving first audio request | no gemma vision/audio/text-bucket load/ready lines and no compile_calls=1 | delta_bytes=0; delta_head= | 通过 |
| T39A-preload-cold-PROPS-AFTER-AUDIO | /props stays byte-identical after both media requests | GET /props after first audio request | byte-identical to ready /props with all towers loaded | text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=yes state=loaded}; audio{available=yes loaded=yes state=loaded}; identical_to_before=yes | 通过 |
| T39A-preload-cold-METRICS-AFTER-AUDIO | all loaded towers are observable in /metrics with real RSS samples and no fabricated memory | GET /metrics after first audio request | text/vision/audio loaded=1 state=loaded available=yes; process RSS sample per tower >0; memory_bytes omitted | text_loaded=1; vision_loaded=1; audio_loaded=1 | 通过 |
| T39A-preload-cold-MEMORY-AFTER-MEDIA | final RSS/footprint gauges cross-check with independent libproc child observation | GET /metrics memory gauges vs libproc proc_pid_rusage(pid) after image+audio requests | both metric and external RSS/footprint >0; difference within max(25%, 64MiB) | metric_rss=1312358400 ext_rss=1312358400 ratio=1.0000; metric_footprint=1289750352 ext_footprint=1289750352 ratio=1.0000 | 通过 |
| T39A-preload-cold-SHUTDOWN | service exits cleanly on SIGTERM (exact child pid) | SIGTERM to child pid 98538 | exit code 0 | exit 0 | 通过 |
| T39A-VECTOR-LAZY-VS-PRELOAD-WARM | preloaded and lazy warm vectors are numerically equivalent | lazy-warm vs preload-warm real HTTP embedding outputs | cosine >= 0.999999 and max_abs <= 1e-5 for both image and audio vectors | image_cos=1.000000000; image_max_abs=0.000000000; audio_cos=1.000000000; audio_max_abs=0.000000000 | 通过 |
| T39A-VECTOR-LAZY-WARM-VS-PRELOAD-COLD | preloaded cold-compiled and default lazy warm vectors are numerically equivalent | lazy-warm vs preload-cold real HTTP embedding outputs | cosine >= 0.999999 and max_abs <= 1e-5 for both image and audio vectors | image_cos=1.000000000; image_max_abs=0.000000000; audio_cos=1.000000000; audio_max_abs=0.000000000 | 通过 |
| T39A-MEMORY-BASELINE-COMPARISON | records both startup modes baseline RSS/physical footprint and deltas at ready before media traffic | independent libproc proc_pid_rusage for lazy-warm and preload-warm at baseline; both cross-checked with /metrics | both modes have valid non-zero RSS/footprint; comparative deltas recorded without assuming a direction under host memory pressure | lazy{ext_rss=1404305408,ext_footprint=152405672}; preload{ext_rss=1270120448,ext_footprint=152372880}; preload_minus_lazy{rss=-134184960,footprint=-32792} | 通过 |
| T39A-MEMORY-AFTER-MEDIA-COMPARISON | records both startup modes RSS/physical footprint and deltas after serving image and audio requests | independent libproc proc_pid_rusage for lazy-warm and preload-warm after image+audio; both cross-checked with /metrics | both modes have valid non-zero RSS/footprint; comparative deltas recorded; ratio is descriptive under host memory pressure | lazy{ext_rss=1378615296,ext_footprint=257247032}; preload{ext_rss=1362182144,ext_footprint=239994704}; preload_minus_lazy{rss=-16433152,footprint=-17252328}; footprint_relative_delta=0.0671 | 通过 |
| T39A-LATENCY-WARM-FIRST-IMAGE | preloaded warm first image request is faster than lazy warm first image request | time POST /v1/embeddings image on preload-warm vs lazy-warm | preload first_image_ms < lazy first_image_ms; lazy log shows tower load while preload log shows none | lazy_ms=63417.2; preload_ms=445.3 | 通过 |
| T39A-LATENCY-WARM-FIRST-AUDIO | preloaded warm first audio request is faster than lazy warm first audio request | time POST /v1/embeddings audio on preload-warm vs lazy-warm | preload first_audio_ms < lazy first_audio_ms; lazy log shows tower load while preload log shows none | lazy_ms=25770.5; preload_ms=124.8 | 通过 |
| T39A-LATENCY-COLD-PRELOAD-VS-WARM-LAZY | cold-media preload moves compile cost into startup before ready; first media requests have no cold compile | ready_ms and first request latencies on lazy-warm vs cold-media preload-cold; cold preload startup logs show compile_calls=1 | cold preload ready_ms > warm lazy ready_ms; cold preload first image/audio ms < warm lazy first image/audio ms; cold preload first request logs show no tower/text-bucket compile/load | ready_ms lazy_warm=41950.2 preload_cold=172316.9; image_ms lazy_warm=63417.2 preload_cold=438.6; audio_ms lazy_warm=25770.5 preload_cold=125.5 | 通过 |

## 产物清单

- 源码：`src/cli.{h,cpp}`（`--preload-all` 解析/服务模式校验/help）、`src/model_metadata.{h,cpp}`（`modality_towers`）、`src/gemma_embedding.{h,mm}`（预加载编排、共享 `embed_512` 预加载、状态同步/指标接入）、`src/gemma_vision.{h,mm}` 与 `src/gemma_audio.{h,mm}`（可复用锁内加载器与 `preload()`，真实状态回调写 `/metrics`）、`src/main.cpp`（loader 接入与如实日志）、`src/wemm_embedding.cpp`（WeMM 现有加载期 vision/缺失 audio 状态上报）、`CMakeLists.txt`、`README.md`。
- 测试：`tests/modality_preload_tests.cpp`（14 项：CLI 默认/接受/组合/非服务模式退出2/help，元数据三塔状态/缺失明确语义/不伪造 memory_bytes/`/v1/models` 同构/IndexSignature 不变）、`tests/preload_blackbox_tests.cpp`（真实进程 64 项：text-only 缺失拒绝恢复、热缓存 lazy vs preload、冷媒体缓存预加载编译前移、首请求、内存、参考向量与跨模式向量）。
- 证据文件（[docs/evidence](.)）：
  - [t39a-preload-modality-towers.md](t39a-preload-modality-towers.md)：本文件
  - [t39a-preload-modality-towers.json](t39a-preload-modality-towers.json)：机器可读报告（`inputs`/`runs`/`comparisons`/`records`/`summary`）
  - [t39a-preload-modality-towers.blackbox-tests.txt](t39a-preload-modality-towers.blackbox-tests.txt)：黑盒完整输出（64 checks, 0 failures, RC=0）
  - [t39a-preload-modality-towers.unit-tests.txt](t39a-preload-modality-towers.unit-tests.txt)：单测完整输出（14 checks, 0 failures）
  - [t39a-preload-modality-towers.ctest-quick.txt](t39a-preload-modality-towers.ctest-quick.txt)：指定 6 个快速回归目标输出（6/6 通过）
  - [t39a-preload-modality-towers.help.txt](t39a-preload-modality-towers.help.txt)、[t39a-preload-modality-towers.cli-reject.txt](t39a-preload-modality-towers.cli-reject.txt)、[t39a-preload-modality-towers.version.txt](t39a-preload-modality-towers.version.txt)
  - 原始抓取/日志：`t39a-preload-modality-towers.metrics-{lazy-warm,preload-warm,preload-cold,text-only}-*.prom`、`t39a-preload-modality-towers.props-{...}-*.json`、`t39a-preload-modality-towers.service-{lazy-warm,preload-warm,preload-cold,text-only}.log`（同名模式见目录）。

## 边界与未决风险

- **WeMM 范围边界**：现有 T40 WeMM 引擎在自身 load 阶段就准备可用视觉塔（CPU FP32），不存在单独的懒加载开关；本单不改变 WeMM 行为，`--preload-all` 对 WeMM 为无额外可预加载塔。其 `/props` 与 `/metrics` 如实上报 vision 已加载/缺失与 audio unavailable，不虚报，也不宣称 WeMM 有 Gemma 式懒加载/预加载对照。若后续要求 WeMM 也按需懒加载，需另立跨 T40/T39 变更并回归 T40。
- **T39b 不在本单**：未实现空闲卸载/恢复，`unloading` 仅保留在 T11 指标词表；本单不声称释放。
- **塔级内存**：当前后端没有独立塔内存实测，`ghostane_modality_tower_memory_bytes` 不输出，`/props` 不含该字段；`process_rss_bytes` 是状态更新时的整进程 RSS 粗粒度采样，不冒充塔独立占用。
- **宿主并发影响**：最终采集期间机器有其他工单并发引擎负载与波动，延迟和内存为真实但有竞争的单次观测；内存结论不做方向性预设。若需安静主机上的统计分位/稳定内存基线，应在无并发负载时重跑同一黑盒命令。黑盒对 `Failed to construct compute plan, internal failure` 这类 Apple CoreML 瞬时启动内部失败最多重试 3 次并保留失败日志；最终本次运行各场景 `attempts=1`，无重试日志。
- **范围排除**：视频 T37、两模型跨族新组合、动态 MoE/生成/远程下载/宿主集成仍按总规格排除；T39a 只做模态塔预加载与观测。
