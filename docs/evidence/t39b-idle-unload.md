# T39b 空闲释放与重载（`--idle-unload-seconds`）证据

- **工单**：Ghost233/GhostAneEmbed#52 · [T39b] 空闲释放与重载（父项 Home Repo #13，用户故事 19）。
- **工作树 / 分支 / 基准 HEAD**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t39b-modality-idle-unload` · `issue/52-t39b-modality-idle-unload` · `31776eadb6f71f43892de8bbeed78337dd01f0554110030ccbf3d4ea4c340c63`。
- **结论**：最终真实引擎进程黑盒 `idle_unload_blackbox_tests` **28 checks, 0 failures，进程退出码 0**；本单单测 `modality_idle_tests` **49 checks, 0 failures，退出码 0**；指定秒级 CTest 集合 **9/9 通过（末次合并集合 0.75s；其中核心回归 7/7 2.90s 与视觉/音频塔 2/2 0.07s 分别先行通过）**。
- **采集时间 / 主机 / 运行时**：2026-12-18T23:20:19Z（记录生成）；Darwin 27.2.0 arm64（macOS 27.2.1 build 26B131，Apple Silicon）；`ghost-ane-embed 0.1.0`（见 [version](t39b-idle-unload.version.txt)）。
- **结论口径**：`--idle-unload-seconds` 为规范主名，`--modality-idle-timeout` 为兼容别名；默认关闭（不自动卸载）。真实进程黑盒以 `--preload-all --idle-unload-seconds 2 --metrics -np 4` 驱动：先在预加载就绪态取得释放前向量，随后在没有任何媒体请求的情况下观察到 vision/audio 空闲释放（文本主干保持在线且背景文本请求连续成功），再由图片/音频请求按需从已验证编译缓存重载（`cache_decision=hit cache_action=load compile_calls=0`），释放前后向量逐值一致（余弦 `1.000000000`、`max_abs=0.000000000`），并覆盖 -np 4 并发请求与定时器竞态、二次空闲释放与文本最终可用。内存与激活状态为同一真实进程的实测；参考向量来自仓库只读官方参考。

## 输入、配置、实际档位与输出

| 项目 | 实际值 |
| --- | --- |
| 可执行文件 | `./build/ghost-ane-embed`（本次 worktree 构建，RelWithDebInfo） |
| 只读视觉/文本模型源 | `/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane`（Text/Vision 包、`position_embeddings.f16`、`embeddings.bf16`、tokenizer） |
| 只读音频包所在模型源 | `/Volumes/外挂/cache/t36-test-model`（仅作 `EmbeddingGemma2Audio.mlpackage` 来源） |
| 只读预热缓存来源 | `/Volumes/外挂/cache/ghostane-wave5-main-cache`（文本+vision 编译产物）与 `/Volumes/外挂/cache/t36-test-cache`（`coreml_audio` 编译产物）；测试仅克隆到独立 `/tmp/ghostane-t39b-tmp/ghostane-t39b-*/cache-warm`，不写共享缓存 |
| 隔离运行目录 | `HOME=/tmp/ghostane-t39b-home`、`CFFIXED_USER_HOME=/tmp/ghostane-t39b-home`、`TMPDIR=/tmp/ghostane-t39b-tmp`；临时模型拼合目录由 Read-only 源复制/硬链接得到（`/tmp/ghostane-t39b-tmp/ghostane-t39b-YjErXX/model-both`，运行结束已清理），文本编译产物由测试用 `coreml_cache` 公共 API 从预热缓存播种 |
| CLI 标志 | `--metrics --preload-all --idle-unload-seconds 2 -np 4`；超时 2 秒；自动释放默认禁用由 CLI 单测覆盖 |
| 模型实际身份/能力（`/props`） | `model=embeddinggemma-2`；`modalities=["text","image","video","audio"]`；`output_dimensions=768`；`mrl_dimensions=[128,256,512,768]`；`normalization=l2`；`pooling=mean`；`context_length=8192`；`function=embed_64`；`bucket_tokens=64` |
| 实际档位/设备 | `requested_quant=original`；`profile=fp16`；`effective_profile=fp16`；`compute_units=cpuAndNeuralEngine`；`source_dtype=fp16-mlprogram+bf16-embedding-table`；`weight_conversion=source-fp16-passthrough-no-requantization` |
| 权源指纹 | `weight_source_sha256=e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8` |
| 图片请求/官方参考 | 输入 `{"input":{"image":"tools/gemma_vision_reference/images/vision_gradient_96x96.png"}}`；官方 `vision_cases.json` case `image-png-gradient-only` 768d 参考，门限 cosine ≥ 0.999 |
| 音频请求/官方参考 | 输入 `{"input":{"audio":"tools/gemma_audio_reference/audio/tone440_0.8s.wav"}}`；官方 `audio_cases.json` case `audio-tone440-only` 768d 参考，门限 cosine ≥ 0.999 |
| 文本请求 | `{"input":"hello world"}`（实测 4 tokens；释放前、释放窗口内 26 次背景请求、释放后与最终均 200/768d 且与基线一致） |
| 释放/重载日志摘要 | 空闲 2s 后：`tower=vision state=loaded -> unloading` → `tower=vision state=unloading -> unloaded`；audio 相同；`gemma text bucket embed_512: state=loaded -> unloaded`；`modality idle unload: timeout_ms=2000 released=[vision,audio,embed_512]`。重载：vision `lazy load requested: state=unloaded -> loading` → `ready: state=lazy-loaded ... cache_decision=hit cache_action=load compile_ms=0.000 load_ms=29026.219 compile_calls=0`，`embed_512 ... compile_calls=0`；audio 同样 `cache_decision=hit cache_action=load load_ms=16069.596 compile_calls=0` |
| 宿主条件（如实披露） | 采集期间共享主机仍有其他工单并发负载（load average 约 9–10 持续波动）；因此耗时与内存为真实单次观测，含主机竞争与 OS 缓存/回收影响，内存方向不做预设断言。首次探索性采集在并发音频重载时遇到 Apple CoreML 瞬态 `Failed to construct compute plan, internal failure`；实现已对仅此显式瞬态诊断增加最多 3 次有界重试并清理失败加载的 CoreML 句柄；最终验收运行无该错误 |

### 激活状态与内存变化（独立外部观测 + /metrics 对账）

所有阶段 `ghostane_process_resident_memory_bytes` / `ghostane_process_physical_footprint_bytes` 与测试对子进程 pid 的独立 `libproc proc_pid_rusage(RUSAGE_INFO_V0)` 对账均满足 `cross_check_ok=true`（比值 0.9999–1.0000，差值门限 max(25%, 64MiB) 内）。以下为最终运行实际值（bytes）：

| 场景/阶段 | 外部 RSS | 外部 phys_footprint | /metrics RSS | /metrics footprint |
| --- | ---: | ---: | ---: | ---: |
| 预加载就绪基线（三塔+embed_512 loaded，流量前） | 1,419,706,368 | 154,666,688 | 1,419,706,368 | 154,666,688 |
| 图片+音频预加载流量后、进入空闲前 | 1,494,712,320 | 227,591,968 | 1,494,695,936 | 227,575,584 |
| 空闲释放后（vision/audio/embed_512 unloaded） | 1,470,742,528 | 204,359,456 | 1,470,742,528 | 204,359,456 |
| 图片+音频重载后 | 1,482,326,016 | 542,050,176 | 1,482,326,016 | 542,050,176 |
| 并发突发后再次空闲释放 | 1,458,012,160 | 518,342,480 | 1,458,012,160 | 518,342,480 |

同次释放前后观测差值（after_release − loaded_baseline）：外部 RSS **−23,969,792 B**、phys_footprint **−23,232,512 B**；方向与幅度受主机内存竞争/可回收页影响，仅作可复核实际记录，不包装为稳定基线或塔级独立内存。激活状态变化是确定性的：`/props` 与 `/v1/models` 在释放后为 `text={available:true,loaded:true,state:"loaded"}`、`vision/audio={available:true,loaded:false,state:"unloaded"}`；`/metrics` 为 `text loaded=1`、`vision/audio loaded=0`、`info{state="unloaded",available="yes"}=1`，RSS 样本 >0 且不输出虚构 `memory_bytes`。

### 释放、取消、重载与并发语义

- **空闲计时**：媒体塔/共享 `embed_512` 加载与每次媒体请求（媒体 lease 获取与释放）刷新计时；纯文本请求不刷新媒体计时，故背景文本持续可用不阻止释放。视觉/音频按各自窗口释放，`embed_512` 仅在无媒体塔仍驻留且自身窗口到达时释放。
- **取消与互斥**：在途媒体请求持有 `ModalityIdleController` 媒体锁时释放定时器等待；新请求在释放前到达会刷新时间并在到点检查时取消释放；释放回调持有媒体锁期间到达的新请求等待，随后观察到已释放资源并按需重载。媒体请求与文本请求共用 `bucket_mutex` 保护的桶句柄表（`embed_64` 与其他文本桶不释放），`/props`/`/v1/models` 与请求路径通过受锁的 `metadata_copy()` 快照读元数据，避免与生命周期状态更新数据竞争。
- **失败恢复**：媒体塔加载中 Apple CoreML 仅对显式瞬态 compute-plan internal failure 最多重试 3 次（视觉/音频懒加载与预加载共用路径）；若持久失败则释放已加载的 CoreML holder、保持 `loaded=false/unloaded` 并返回真实诊断，下一次请求可再次按需加载，不会残留悬空句柄。

## 复现命令（模型、预热缓存与参考均外部注入；CMake/源码无本机绝对路径默认值）

```bash
cd /Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t39b-modality-idle-unload
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DGHOSTANE_GEMMA_COREML_DIR=/path/to/embeddinggemma-2-ane-dir \
  -DGHOSTANE_GEMMA_AUDIO_MODEL_DIR=/path/to/audio-model-dir
cmake --build build --target ghost-ane-embed modality_idle_tests idle_unload_blackbox_tests \
  modality_preload_tests metrics_tests model_metadata_tests pooling_tests embedding_http_tests ane_quant_tests -j
./build/modality_idle_tests | tee docs/evidence/t39b-idle-unload.unit-tests.txt
ctest --test-dir build -R '^(modality_idle|modality_preload|metrics|model_metadata|pooling|embedding_http|ane_quant)$' \
  --output-on-failure | tee docs/evidence/t39b-idle-unload.ctest-quick.txt
export HOME=/tmp/ghostane-t39b-home CFFIXED_USER_HOME=/tmp/ghostane-t39b-home TMPDIR=/tmp/ghostane-t39b-tmp
export GHOSTANE_TEST_CACHE_DIR=/path/to/warm-text-vision-cache
export GHOSTANE_TEST_AUDIO_CACHE_DIR=/path/to/warm-audio-cache
export GHOSTANE_TEST_HOME=/tmp/ghostane-t39b-home
export GHOSTANE_TEST_EVIDENCE_DIR="$PWD/docs/evidence"
export GHOSTANE_TEST_EVIDENCE_JSON="$PWD/docs/evidence/t39b-idle-unload.json"
./build/idle_unload_blackbox_tests ./build/ghost-ane-embed \
  /path/to/embeddinggemma-2-ane-dir /path/to/audio-model-dir \
  tools/gemma_vision_reference/references/google-embeddinggemma-2 \
  tools/gemma_vision_reference/images \
  tools/gemma_audio_reference/references/google-embeddinggemma-2 \
  tools/gemma_audio_reference/audio
```

本单实际运行使用的只读模型/参考/缓存来源见 [JSON inputs](t39b-idle-unload.json)；测试在 `$TMPDIR` 创建隔离临时目录并从预热缓存克隆，最后清理临时目录，服务子进程仅按精确 `$PID` 发送 `SIGTERM`（无宽泛 pkill），最终退出码 0。

## 逐项输入、预期与实际结果（真实进程黑盒 28 项，全部通过）

下表由最终运行生成的 [t39b-idle-unload.json](t39b-idle-unload.json) 逐项转写（完整 stdout/stderr 见 [blackbox-tests.txt](t39b-idle-unload.blackbox-tests.txt)；原始状态/指标/日志/向量文件同目录）：

| ID | 检查项 | 输入 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- | --- | --- |
| T39B-CLI-HELP | --help documents --idle-unload-seconds default disable and reload semantics | ghost-ane-embed --help | exit 0; mentions --idle-unload-seconds, --modality-idle-timeout alias, disabled default, unloaded, compile_calls and serving mode | exit=0; mentions=yes | 通过 |
| T39B-CLI-REJECT | --idle-unload-seconds rejected outside serving mode with exit 2 | ghost-ane-embed -m <dir> --self-check --idle-unload-seconds 2 | exit code 2; stderr names --idle-unload-seconds and serving mode | exit=2; output=ghost-ane-embed: option '--idle-unload-seconds' is only valid in serving mode Try 'ghost-ane-embed --help' for more information. | 通过 |
| T39B-CLI-REJECT-ALIAS | alias --modality-idle-timeout also rejected outside serving mode with exit 2 | ghost-ane-embed -m <dir> --pack-only --modality-idle-timeout 2 | exit code 2; stderr names serving mode | exit=2; output=ghost-ane-embed: option '--idle-unload-seconds' is only valid in serving mode Try 'ghost-ane-embed --help' for more information. | 通过 |
| T39B-CLI-INVALID | negative idle-unload-seconds value is rejected as a usage error before serving | ghost-ane-embed -m <dir> --idle-unload-seconds -1 | exit code 2; stderr names --idle-unload-seconds | exit=2; output=ghost-ane-embed: invalid value for '--idle-unload-seconds': '-1' (expected 'off', 'disabled', 'none', '0' or positive integer seconds 1-86400) Try 'ghost-ane-embed --help' for more information. | 通过 |
| T39B-STARTUP-CONFIG | service logs enabled idle-unload window and real preload state before readiness | --preload-all --idle-unload-seconds 2 --metrics -np 4 startup stderr before /health 200 | startup log contains timeout_seconds=2 enabled=yes and preloaded vision/audio/shared embed_512 with compile_calls=0 | attempts=1; has_config=yes; vision_preloaded=yes; audio_preloaded=yes; shared_preloaded=yes | 通过 |
| T39B-READY-ACTIVATION | preloaded baseline reports all three towers loaded while available and no invented tower memory | GET /props and GET /metrics at ready before any traffic | props text/vision/audio available=yes loaded=yes state=loaded; metrics loaded=1 state=loaded available=yes RSS>0 memory_bytes absent | props text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=yes state=loaded}; audio{available=yes loaded=yes state=loaded}; metrics=all_loaded_yes | 通过 |
| T39B-MEMORY-PRELOADED-BASELINE | preloaded idle baseline memory gauges cross-check with independent libproc child observation | GET /metrics process RSS/footprint gauges vs libproc proc_pid_rusage(pid) at ready with all towers loaded | both metric and external RSS/footprint >0 and within max(25%, 64MiB) | metric_rss=1419706368 ext_rss=1419706368 ratio=1.0000; metric_footprint=154666688 ext_footprint=154666688 ratio=1.0000 | 通过 |
| T39B-TEXT-BEFORE | text trunk serves an embedding before any idle release | POST /v1/embeddings {input:hello world} at ready | HTTP 200, 768 finite L2 values, positive tokens | status=200; dims=768; finite=yes; norm=1.000000; tokens=4 | 通过 |
| T39B-IMAGE-BEFORE-RELEASE | preloaded image request succeeds against official reference without loading or compiling | POST /v1/embeddings vision_gradient_96x96.png on preloaded ready service | HTTP 200, 768 finite L2 values, official reference cosine >= 0.999; request stderr delta has no tower load/compile | status=200; dims=768; norm=1.000000; tokens=260; reference_cos=0.999980866; log_delta_bytes=0 | 通过 |
| T39B-AUDIO-BEFORE-RELEASE | preloaded audio request succeeds against official reference without loading or compiling | POST /v1/embeddings tone440_0.8s.wav on preloaded ready service | HTTP 200, 768 finite L2 values, official reference cosine >= 0.999; request stderr delta has no tower load/compile | status=200; dims=768; norm=1.000000; tokens=24; reference_cos=0.999952802; log_delta_bytes=0 | 通过 |
| T39B-MEMORY-MEDIA-LOADED | memory observation after preloaded image and audio traffic cross-checks with libproc | GET /metrics process memory vs independent libproc child observation after preloaded media requests | both metric and external RSS/footprint >0 and close | metric_rss=1494695936 ext_rss=1494712320; metric_footprint=227575584 ext_footprint=227591968 | 通过 |
| T39B-IDLE-RELEASE-ACTIVATION | idle timer releases the media towers without any media request and keeps text loaded | wait more than --idle-unload-seconds 2 after preloaded ready/media requests; poll GET /props | vision/audio available=yes loaded=false state=unloaded; text available=yes loaded=true state=loaded; no false unavailable | observed_in_s=2.06; props text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=no state=unloaded}; audio{available=yes loaded=no state=unloaded} | 通过 |
| T39B-IDLE-RELEASE-LOG | release log records unloading/unloaded transitions and release list while text trunk stays online | service stderr produced by the idle timer after no media request for 2 seconds | logs vision and audio loaded -> unloading -> unloaded, embed_512 loaded -> unloaded, and release summary with timeout_ms=2000 | marker_count=1; vision_transition=yes; audio_transition=yes; embed512=yes | 通过 |
| T39B-IDLE-RELEASE-METRICS | /metrics reports released media towers as unloaded with loaded=0 and text still loaded=1 | GET /metrics after idle release observed in /props | text loaded=1 state=loaded available=yes; vision/audio loaded=0 state=unloaded available=yes; RSS samples >0; no invented memory_bytes | text_info=1; vision_info=1; audio_info=1; vision_loaded=0 | 通过 |
| T39B-MEMORY-AFTER-RELEASE | records independent libproc and /metrics memory observations after idle release without assuming a direction | GET /metrics process memory gauges vs independent libproc child observation after idle release | both metric and external values valid and cross-checked; deltas vs loaded baseline recorded for review | after_release metric_rss=1470742528 ext_rss=1470742528 (baseline ext_rss=1494712320); ext_footprint=204359456 (baseline ext_footprint=227591968); delta_rss=-23969792; delta_footprint=-23232512 | 通过 |
| T39B-TEXT-DURING-RELEASE | text requests remain continuously available and identical while media towers are released | background thread POST /v1/embeddings hello world every ~70ms across the idle release window, then one synchronous text request | at least one streamed request, every streamed and post-release text response HTTP 200 768 finite L2 identical to baseline | streamed_count=26; all_ok=yes; min_cosine_vs_baseline=1.000000000; max_abs_vs_baseline=0.000000000 | 通过 |
| T39B-TEXT-AFTER-RELEASE | text embedding remains available and numerically unchanged immediately after idle release | POST /v1/embeddings {input:hello world} after /props shows vision/audio unloaded | HTTP 200, 768 finite L2 values, cosine and max_abs versus baseline within 1e-9/1e-5 | status=200; dims=768; cosine=1.000000000; max_abs=0.000000000 | 通过 |
| T39B-IMAGE-RELOAD | first media request after release reloads vision lazily from compiled cache with compile_calls=0 | POST /v1/embeddings vision_gradient_96x96.png after idle release | HTTP 200 768 finite L2; vision log unloaded -> lazy-loaded cache hit action=load compile_calls=0; shared embed_512 lazy-loaded compile_calls=0; no compile_calls=1 | status=200; ms=31813.5; vision_ready=yes; vision_requested=yes; vision_compile_calls_zero=yes; embed512=yes; compile_calls_one=no | 通过 |
| T39B-IMAGE-RELOAD-STATE | after image reload /props and /metrics show vision loaded again while audio stays unloaded and text stays loaded | GET /props and GET /metrics after post-release image request | props text/vision available loaded, audio available unloaded; metrics vision loaded=1 audio=0 text=1 | props text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=yes state=loaded}; audio{available=yes loaded=no state=unloaded}; metrics vision_loaded=1 audio_loaded=0 | 通过 |
| T39B-VECTOR-IMAGE-RELOAD | image vector after idle release and reload is identical to the pre-release vector | pre-release image response vs post-release reloaded image response for same input | finite 768d; cosine >= 0.999999 and max_abs <= 1e-5; official reference cosine >= 0.999 | pre_vs_post_cosine=1.000000000; max_abs=0.000000000; post_reference_cosine=0.999980866 | 通过 |
| T39B-AUDIO-RELOAD | audio request after release reloads the audio tower from compiled cache with compile_calls=0 | POST /v1/embeddings tone440_0.8s.wav after post-release image reload | HTTP 200 768 finite L2; audio log unloaded -> lazy-loaded cache hit action=load compile_calls=0; no compile_calls=1 or vision reload | status=200; ms=35215.2; audio_ready=yes; audio_requested=yes; compile_calls_one=no | 通过 |
| T39B-AUDIO-RELOAD-STATE | after audio reload /props and /metrics show all three towers loaded again | GET /props and GET /metrics after post-release audio request | props text/vision/audio available=yes loaded=yes state=loaded; metrics all loaded=1 | props text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=yes state=loaded}; audio{available=yes loaded=yes state=loaded}; metrics all_loaded=yes | 通过 |
| T39B-VECTOR-AUDIO-RELOAD | audio vector after idle release and reload is identical to the pre-release vector | pre-release audio response vs post-release reloaded audio response for same input | finite 768d; cosine >= 0.999999 and max_abs <= 1e-5; official reference cosine >= 0.999 | pre_vs_post_cosine=1.000000000; max_abs=0.000000000; post_reference_cosine=0.999952802 | 通过 |
| T39B-MEMORY-RELOADED-MEDIA | memory observation after post-release reloaded media traffic cross-checks with libproc | GET /metrics process memory gauges vs independent libproc child observation after image+audio reloaded | both metric and external RSS/footprint >0 and close; comparison with loaded baseline/after-release recorded | metric_rss=1482326016 ext_rss=1482326016; ext_footprint=542050176 | 通过 |
| T39B-CONCURRENT-REQUESTS-TIMER | concurrent image/audio requests racing the idle deadline all succeed without dangling handles or crashes | 4 concurrent POST /v1/embeddings (2 image, 2 audio) with -np 4 starting ~1.85s after reload activity began (timeout 2s) | all 4 HTTP 200 768 finite L2; vectors identical to pre-release baselines; release timer may either wait for in-flight lease or release then reload within the burst | release_events_before=1; after=1; elapsed_ms=997.6; all_ok=yes; min_image_cos=1.000000000; min_audio_cos=1.000000000; max_abs=0.000000000 | 通过 |
| T39B-FINAL-IDLE-RELEASE | after concurrent traffic stops the idle timer releases the media towers again and text stays loaded | wait > --idle-unload-seconds 2 after last concurrent media request; poll /props, /metrics, stderr | vision/audio unloaded available; text loaded; metrics loaded 0/0/1; new release log event after burst | observed_in_s=2.02; release_events=1->2; props text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=no state=unloaded}; audio{available=yes loaded=no state=unloaded} | 通过 |
| T39B-TEXT-FINAL | text requests remain available and identical after repeated media release/reload cycles | POST /v1/embeddings hello world after final idle release | HTTP 200 768 finite L2 identical to baseline | status=200; dims=768; cosine=1.000000000; max_abs=0.000000000 | 通过 |
| T39B-SHUTDOWN | service exits cleanly with code 0 on SIGTERM to its exact child pid | SIGTERM to exact ghost-ane-embed child pid | WIFEXITED status 0 | exit=0; child_exit_code=0 | 通过 |

## 纯单测与回归（49 + 7 + 2）

`./build/modality_idle_tests` 退出码 0，**49 checks, 0 failures**（完整逐项输出见 [unit-tests.txt](t39b-idle-unload.unit-tests.txt)）：

- **CLI（13 项）**：默认 0/未显式开启；规范主名 `--idle-unload-seconds` 空格与 `=` 形式；别名 `--modality-idle-timeout`；`off/disabled/none/0` 禁用；负数/小数/非数字/越界/缺失/空值/重复（含别名与主名同时）均退出码 2；`--self-check`/`--chunk-state-check`/`--pack-only` 非服务模式拒绝退出 2；与 `--metrics/--preload-all/-np` 组合；help 文档完整。
- **元数据与指标（14 项）**：释放后 `/props` 文本塔 `loaded=true`、可用媒体塔 `available=true,loaded=false,state="unloaded"`；`/v1/models` 同构；IndexSignature 不因释放改变且不出现虚构 `memory_bytes`；`MetricsRegistry` 上报 `loading`→`loaded`→`unloading`→`unloaded`，释放/重载后 `loaded` gauge 0/1 正确且文本保持 loaded=1。
- **空闲控制器手动时钟（14 项）**：timeout 0 永不释放且保留 loaded 标志；2999ms 不释放、3000ms 按 `vision,audio,embed_512` 顺序释放；重复检查不二次释放；未加载/不可用资源不释放、不虚构文本桶；音频先空闲就绪时仅释放音频、共享 `embed_512` 继续服务较新的视觉塔，待后者到点一起释放；touch 取消旧截止点并只在完整新窗口后释放；重载后可再次空闲释放；媒体 lease 进入与结束都刷新计时。
- **真实线程互斥与释放顺序（8 项）**：80ms 超时下在途 media lease 保持 150ms 时释放不触发且无重叠，lease 结束后才释放且仅一次；90ms 超时下连续 8 次 lease 拉长 200ms 期间释放计数保持 0，`stop()` 不伪造卸载；释放回调持有媒体锁阻塞期间新请求等待且不重叠，回调结束后新请求重载成功（未观察到悬空使用）；线程重复 start/stop 清理正常。

其余回归：最终 `ctest -R '^(modality_idle|modality_preload|metrics|model_metadata|pooling|embedding_http|ane_quant|gemma_vision|gemma_audio)$'` **9/9 通过**（[ctest-quick.txt](t39b-idle-unload.ctest-quick.txt)，退出码 0，0.75s）；其中先行的核心 7 项曾单独 7/7 于 2.90s 通过，`ctest -R '^(gemma_vision|gemma_audio)$'` 单独 2/2 于 0.07s 通过并保留在 [tower-regression-tests.txt](t39b-idle-unload.tower-regression-tests.txt)。

## 产物清单

- 源码：`src/cli.{h,cpp}`（规范主名/兼容别名、禁用与正整数校验、服务模式校验、help）、`src/modality_idle.{h,cpp}`（新增纯 C++ 空闲调度/媒体 lease）、`src/gemma_embedding.{h,mm}`（控制器接入、释放回调、媒体 lease/刷新、线程安全桶检查、`metadata_copy` 快照、`embed_512` 重载日志 `compile_calls=0`、顺序记录 unloading→unloaded）、`src/gemma_vision.{h,mm}` 与 `src/gemma_audio.{h,mm}`（`unload()` 释放两种视觉函数/位置表与音频句柄、视频函数加载指标、瞬态 compute-plan 有界重试与失败句柄清理）、`src/embedding_http.{h,cpp}` 与 `src/model_metadata.cpp`（`metadata_copy()` 并发安全快照）、`src/main.cpp`（传递超时、WeMM 不适用日志）、`CMakeLists.txt`、`README.md`。
- 测试：`tests/modality_idle_tests.cpp`（49 项纯单测）、`tests/idle_unload_blackbox_tests.cpp`（真实进程黑盒 28 项；只读模型/隔离缓存/参考/证据 JSON）。
- 证据文件（[docs/evidence](.)）：
  - [t39b-idle-unload.md](t39b-idle-unload.md)：本文件
  - [t39b-idle-unload.json](t39b-idle-unload.json)：机器可读报告（`inputs/runs/memory/records/summary`，含完整重载日志）
  - [t39b-idle-unload.blackbox-tests.txt](t39b-idle-unload.blackbox-tests.txt)：黑盒完整输出（28 checks, 0 failures）
  - [t39b-idle-unload.unit-tests.txt](t39b-idle-unload.unit-tests.txt)、[t39b-idle-unload.ctest-quick.txt](t39b-idle-unload.ctest-quick.txt)、[t39b-idle-unload.tower-regression-tests.txt](t39b-idle-unload.tower-regression-tests.txt)
  - [t39b-idle-unload.help.txt](t39b-idle-unload.help.txt)、[t39b-idle-unload.cli-reject.txt](t39b-idle-unload.cli-reject.txt)、[t39b-idle-unload.cli-reject-alias.txt](t39b-idle-unload.cli-reject-alias.txt)、[t39b-idle-unload.version.txt](t39b-idle-unload.version.txt)
  - 状态/指标/日志/向量原始抓取：`t39b-idle-unload.props-{ready,released,image-reload,audio-reload,final-release}.json`、`t39b-idle-unload.metrics-{ready,released,released-after-memory,image-reload,audio-reload,final-release}.prom`、`t39b-idle-unload.service.log`、`t39b-idle-unload.{image,audio}-post-reload.{log,json}`、`t39b-idle-unload.{image,audio}-pre-release.json`、`t39b-idle-unload.text-{pre-release,post-release,final}.json`、`t39b-idle-unload.burst-{0..3}.json`、`t39b-idle-unload.burst.log`。

## 边界与未决风险

- **WeMM 范围边界**：空闲释放实现仅作用于 EmbeddingGemma 2 的懒加载媒体塔（`vision/audio` 与共享 `embed_512`）；WeMM 由 T40 引擎加载期准备常驻塔，传递 `--idle-unload-seconds` 时日志如实记录 `applied=no reason=wemm-towers-prepared-during-engine-load`，不释放也不虚报状态。
- **默认关闭与禁用词**：默认与 `0/off/disabled/none` 不启动释放线程；CLI 与控制器单测覆盖，真实进程正例以 `--idle-unload-seconds 2` 开启。别名 `--modality-idle-timeout` 在 CLI 与 unit 层验证，真实进程正例使用规范主名。
- **内存方向**：释放后单次观测 RSS −23.97MB、footprint −23.23MB；共享主机并发、CoreML/OS 缓存与可回收页使幅度不稳定，测试门禁只验证外部/内部读数有效且对账、激活状态确定变化、重载向量与可用性，不将单次差值设为稳定性能承诺。
- **视频/文本桶**：`unload()` 同时释放 `vision_280` 与 `vision_140` 并清空位置表，重载路径共用既有视觉懒加载器；本单黑盒正例按验收重点覆盖图片与音频两种媒体请求，未另列视频长序列组合（回到 T37/T39b 后续组合回归范围）。
- **宿主瞬时错误**：Apple CoreML 的瞬态 compute-plan internal failure 在共享并发下偶发；已做仅针对该显式诊断的最多 3 次有界重试并清理失败 holder（持久失败仍如实报错且下次请求重试）。最终采集服务日志无该错误；如静默主机复测可获得更稳定的延迟/内存统计。
