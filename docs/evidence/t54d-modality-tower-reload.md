# T54d 跨模态塔重载联验证据

- **工单**：Ghost233/GhostAneEmbed#82 · [T54d] 跨模态塔重载联验（父项 Home Repo #13，用户故事 19；Timeline tree=tree-612fa460725aa93b, tasks=issue-82）。
- **工作树 / 分支 / 基准 HEAD**：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t54d-modality-tower-reload` · `issue/82-t54d-modality-tower-reload` · `03b2ec3`（main）。
- **结论**：真实引擎进程黑盒 WeMM `wemm_tower_reload_blackbox_tests` **44 checks / 0 failures，exit 0**；Gemma `idle_unload_blackbox_tests`（含 T54D-*）**32 checks / 0 failures，exit 0**；既有 WeMM `wemm_vision_blackbox_tests`（`--preload-all` 兼容回归）**88 checks / 0 failures，exit 0**。离线 CTest 回归 **21 项通过（1 项因外部夹具缺失按设计 Skipped）**，含 `modality_preload` 17/0、`modality_idle` 49/0、`metrics` 136/0、`model_metadata` 154/0、`embedding_http` 756/0。
- **双家族**：EmbeddingGemma 2（Core ML，文本主干 + 视觉/音频塔 + 共享 `embed_512`）与 WeMM-Embedding-Omni-0.9B（私有 ANE 24 层文本主干 + CPU FP32 视觉/音频塔）。

## 输入、配置、实际档位与设备

| 项目 | 实际值 |
| --- | --- |
| 可执行文件 | `./build/ghost-ane-embed`（本 worktree RelWithDebInfo 构建） |
| Gemma 只读模型源 | `/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane`（文本/视觉包、位置表、词表、分词器） |
| Gemma 音频包源 | `/Volumes/外挂/cache/t36-test-model`（`EmbeddingGemma2Audio.mlpackage`） |
| Gemma 预热缓存（只读克隆） | `/Volumes/外挂/cache/ghostane-wave5-main-cache`（文本+视觉）、`/Volumes/外挂/cache/ghostane-t54c1-cache/t54c1-evidence-cache`（音频编译产物，含当前缓存键 `656e8823…`） |
| WeMM 只读模型源 | `/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official` |
| WeMM 预热权重缓存（只读克隆） | `/Volumes/外挂/cache/ghostane-t54d-cache/wemm-ane-fp16`（自 `ghostane-t23-cache` 复制） |
| 隔离运行目录 | `HOME=CFFIXED_USER_HOME=/tmp/ghostane-t54d-home`、`TMPDIR=/tmp/ghostane-t54d-tmp`；测试在 `$TMPDIR` 创建私有工作目录并于结束清理 |
| CLI 标志（WeMM） | 懒加载场景 `--metrics --modality-idle-timeout 2 -np 4`；预加载场景追加 `--preload-modalities`（`--preload-all` 兼容别名） |
| CLI 标志（Gemma） | `--metrics --preload-all --idle-unload-seconds 2 -np 4` |
| WeMM 实际档位/设备 | 文本主干 24 层私有 ANE（`ane-fp16+cpu-fp32`，96 常驻 kernel）；视觉/音频塔 CPU FP32（`accelerate-cblas-sgemm+scalar-fp32`），不虚报 ANE/GPU |
| Gemma 实际档位/设备 | 文本主干/媒体文本桶 Core ML `fp16`，`compute_units=cpuAndNeuralEngine`；视觉/音频塔 Core ML `fp16` |
| 外部参考 | WeMM 官方 CPU FP32 npz（`tools/wemm_{vision,audio,interleave}_reference/references`）、Gemma 官方参考（`tools/gemma_{vision,audio}_reference`） |
| 内存外部观测 | `libproc proc_pid_rusage(RUSAGE_INFO_V0)` 对照 `/metrics` 的 `ghostane_process_resident_memory_bytes` / `ghostane_process_physical_footprint_bytes` |

## 双家族观察摘要

| 观察项 | WeMM 默认懒加载 | WeMM `--preload-modalities` | Gemma `--preload-all` + 空闲释放 |
| --- | --- | --- | --- |
| 就绪耗时 | 8726.1 ms | 6767.1 ms | 167371.7 ms（预热缓存仍编译/加载三塔） |
| 就绪时塔状态 | text loaded；vision/audio available unloaded | text/vision/audio loaded | text/vision/audio loaded（含共享 embed_512） |
| 空闲释放观测 | 2.02 s | 2.02 s | 2.06 s |
| 释放后塔状态 | vision/audio available unloaded；text loaded | 同左 | vision/audio/embed_512 unloaded；text loaded |
| 图片向量对官方参考余弦 | 0.999951209 | 0.999951209 | 0.999980866（T39B 既有项） |
| 音频向量对官方参考余弦 | 0.999418283 | 0.999418283 | 0.999952802（T39B 既有项） |
| 混合图+音交错对官方参考余弦 | 0.999779938 | 0.999779938 | 1.000000000（重载前后） |
| 重载向量：图片 余弦 / max_abs | 1.000000000 / 0 | 1.000000000 / 0 | 1.000000000 / 0 |
| 重载向量：音频 余弦 / max_abs | 1.000000000 / 0 | 1.000000000 / 0 | 1.000000000 / 0 |
| 重载向量：混合 余弦 / max_abs | 1.000000000 / 0 | 1.000000000 / 0 | 1.000000000 / 0 |
| 文本连续性（释放窗口内） | 19 次流式请求全部一致 | 18 次全部一致 | 全部一致；323-token 长文本重载前后逐字节一致 |
| 并发突发（图/音/混合/文本） | 5 请求全成功，6176.2 ms | 5 请求全成功，9733.9 ms | 5 请求全成功，1626.5 ms |
| 释放事件（突发前→后→最终） | 1→1→2 | 1→1→2 | 2→2→3 |
| 峰值外部 RSS / footprint | 1,488,420,864 B / 1,452,772,664 B | 1,515,405,312 B / 1,460,194,640 B | 由 t54d-gemma JSON 与 blackbox 日志记录 |
| 再次空闲释放 | 2.05 s | 2.04 s | 2.01 s（仅 embed_512） |
| SIGTERM 退出 | 精确子 PID，exit 0 | exit 0 | exit 0 |

内存观测（外部 libproc，单位 bytes；同一进程实测，含主机竞争与 OS 回收，不作稳定基准）：

| 阶段 | WeMM 懒加载 ext RSS | WeMM 预加载 ext RSS | WeMM 懒加载 footprint | WeMM 预加载 footprint |
| --- | ---: | ---: | ---: | ---: |
| 媒体塔已加载 | 1,488,420,864 | 1,496,530,944 | 1,452,772,664 | 1,460,194,640 |
| 空闲释放后 | 821,231,616 | 829,276,160 | 707,349,216 | 706,857,744 |
| 重载后 | 1,483,833,344 | 1,515,405,312 | 1,370,361,144 | 1,393,446,248 |
| 释放相对已加载差值 RSS / footprint | -667,189,248 / -745,423,448 | -667,254,784 / -753,336,896 | | |

所有阶段 `/metrics` 与外部 libproc 读数均在 max(25%, 64MiB) 门限内对账（`cross_check_ok=true`）。

## 逐项记录：WeMM（44 项，全部通过）

原始完整输出：[t54d-wemm-tower-reload.blackbox-tests.txt](t54d-wemm-tower-reload.blackbox-tests.txt)；机器可读：[t54d-wemm-tower-reload.json](t54d-wemm-tower-reload.json)。

| ID | 输入 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- | --- |
| T54D-WEMM-LAZY-STARTUP-LAZY | ghost-ane-embed -m <wemm> --modality-idle-timeout 2 --metrics -np 4 (startup stderr) | preload-all requested=no preloaded_towers=[] lazy_unloaded_towers=[vision,audio]; both towers state=lazy-unloaded; idle timeout_seconds=2; no preloaded tower | preload_summary=yes; vision_lazy=yes; audio_lazy=yes; idle_config=yes | 通过 |
| T54D-WEMM-LAZY-READY-TOWERS | GET /props and GET /metrics before any request lazy mode | text loaded=yes; vision/audio available=yes loaded=no state=unloaded in both endpoints | props text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=no state=unloaded}; audio{available=yes loaded=no state=unloaded}; metrics_ok=yes; memory_cross_check=yes | 通过 |
| T54D-WEMM-LAZY-TEXT-BASELINE | POST /v1/embeddings {input:hello world} at ready | HTTP 200, 1024 finite L2-ish bf16_prefix values, positive tokens; no wemm vision/audio tower lazy load in stderr delta | status=200; dims=1024; norm=0.999969; tokens=7; tower_load_in_delta=no | 通过 |
| T54D-WEMM-LAZY-IMAGE | POST /v1/embeddings {input:{image:square_gradient_96x96.png}} | HTTP 200, 1024 finite values, cosine vs official CPU FP32 >= 0.999; vision lazy-loads, audio stays unloaded | status=200; dims=1024; norm=1.000250; tokens=70; reference_cos=0.999951209; lazy_pattern_ok=yes | 通过 |
| T54D-WEMM-LAZY-IMAGE-STATE | GET /props after image request | text/vision loaded, audio available unloaded | text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=yes state=loaded}; audio{available=yes loaded=no state=unloaded} | 通过 |
| T54D-WEMM-LAZY-AUDIO | POST /v1/embeddings {input:{audio:tone440_0.8s.wav}} | HTTP 200, 1024 finite values, cosine vs official CPU FP32 >= 0.999; audio lazy-loads, no extra vision reload | status=200; dims=1024; norm=0.999824; tokens=162; reference_cos=0.999418283; lazy_pattern_ok=yes | 通过 |
| T54D-WEMM-LAZY-AUDIO-STATE | GET /props after audio request | text/vision/audio available=yes loaded=yes state=loaded | text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=yes state=loaded}; audio{available=yes loaded=yes state=loaded} | 通过 |
| T54D-WEMM-LAZY-MIXED | POST /v1/embeddings ordered parts: before <image square_gradient_96x96.png> between <audio tone440_0.8s.wav> after | HTTP 200, 1024 finite values, prompt_tokens=226, cosine vs official CPU FP32 >= 0.999; no tower lazy load | status=200; dims=1024; tokens=226; reference_cos=0.999779938; lazy_load_in_delta=no | 通过 |
| T54D-WEMM-LAZY-MEMORY-MEDIA-LOADED | GET /metrics process RSS/footprint vs libproc proc_pid_rusage(pid) with vision+audio loaded | metric and external RSS/footprint >0 and within max(25%, 64MiB) | metric_rss=1488437248 ext_rss=1488420864; metric_footprint=1452772664 ext_footprint=1452772664 | 通过 |
| T54D-WEMM-LAZY-IDLE-RELEASE | wait more than --modality-idle-timeout 2 after last media request; poll GET /props | vision/audio available=yes loaded=false state=unloaded; text available=yes loaded=true state=loaded | observed_in_s=2.02; props text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=no state=unloaded}; audio{available=yes loaded=no state=unloaded} | 通过 |
| T54D-WEMM-LAZY-IDLE-RELEASE-LOG | service stderr after idle timer fires | vision and audio loaded->unloading->unloaded and release summary released=[vision,audio] | vision_transition=yes; audio_transition=yes; summary=yes | 通过 |
| T54D-WEMM-LAZY-IDLE-RELEASE-METRICS-MEMORY | GET /metrics after idle release; libproc proc_pid_rusage(pid) | text loaded=1; vision/audio loaded=0 state=unloaded available=yes; RSS samples >0; metric/external cross-check; deltas vs loaded recorded (no direction assumed) | metrics_ok=yes; delta_ext_rss=-667189248; delta_ext_footprint=-745423448; cross_check=yes | 通过 |
| T54D-WEMM-LAZY-TEXT-DURING-RELEASE | background thread POST /v1/embeddings {input:hello world} every ~70ms across idle window, then one synchronous request | at least one streamed request; every streamed response HTTP 200 1024 finite values identical to baseline | streamed_count=19; all_ok=yes; max_abs_vs_baseline=0.000000000 | 通过 |
| T54D-WEMM-LAZY-TEXT-AFTER-RELEASE | POST /v1/embeddings {input:hello world} after /props shows vision/audio unloaded | HTTP 200 1024 finite; body identical to pre-release baseline | status=200; identical=yes; max_abs=0.000000000 | 通过 |
| T54D-WEMM-LAZY-IMAGE-RELOAD | POST /v1/embeddings {input:{image:square_gradient_96x96.png}} after idle release | HTTP 200 1024 finite; vision lazy-load log, no audio load; pre vs post cosine >=0.999999 max_abs <=1e-5; /props vision loaded audio unloaded | status=200; pre_vs_post_cos=1.000000000; max_abs=0.000000000; log_ok=yes; props text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=yes state=loaded}; audio{available=yes loaded=no state=unloaded} | 通过 |
| T54D-WEMM-LAZY-AUDIO-RELOAD | POST /v1/embeddings {input:{audio:tone440_0.8s.wav}} after image reload | HTTP 200 1024 finite; audio lazy-load log, no vision reload; pre vs post cosine >=0.999999 max_abs <=1e-5; /props all loaded | status=200; pre_vs_post_cos=1.000000000; max_abs=0.000000000; log_ok=yes; props text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=yes state=loaded}; audio{available=yes loaded=yes state=loaded} | 通过 |
| T54D-WEMM-LAZY-MIXED-RELOAD | POST /v1/embeddings ordered parts before/image/between/audio/after after both towers reloaded | HTTP 200 1024 finite prompt_tokens=226; pre vs post cosine >=0.999999 max_abs <=1e-5; no tower reload in delta | status=200; tokens=226; pre_vs_post_cos=1.000000000; max_abs=0.000000000; body_identical=yes | 通过 |
| T54D-WEMM-LAZY-MEMORY-RELOADED | GET /metrics process RSS/footprint vs libproc after image+audio reloaded | metric and external RSS/footprint >0 and close | metric_rss=1483849728 ext_rss=1483833344 | 通过 |
| T54D-WEMM-LAZY-CONCURRENT-BURST | 5 concurrent POST /v1/embeddings (image, audio, mixed interleaved, text, image) with -np 4 started ~1.85s after reload activity (timeout 2s) | all 5 HTTP 200 1024 finite; each vector identical to its pre-release baseline (max_abs <=1e-5); no hang | elapsed_ms=6176.2; release_events_before=1; after=1; [0:status=200,max_abs=0.000000000][1:status=200,max_abs=0.000000000][2:status=200,max_abs=0.000000000][3:status=200,max_abs=0.000000000][4:status=200,max_abs=0.000000000] | 通过 |
| T54D-WEMM-LAZY-FINAL-IDLE-RELEASE | wait > --modality-idle-timeout 2 after burst; GET /props and stderr release events | vision/audio available unloaded, text loaded; release events count >=2 | observed_in_s=2.05; release_events=2; props text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=no state=unloaded}; audio{available=yes loaded=no state=unloaded} | 通过 |
| T54D-WEMM-LAZY-TEXT-FINAL | POST /v1/embeddings {input:hello world} after final idle release | HTTP 200 1024 finite; body identical to baseline | status=200; identical=yes | 通过 |
| T54D-WEMM-LAZY-SHUTDOWN | SIGTERM to exact ghost-ane-embed child pid | WIFEXITED status 0 | exit=0 | 通过 |
| T54D-WEMM-PRELOAD-STARTUP-PRELOAD | ghost-ane-embed -m <wemm> --preload-modalities --modality-idle-timeout 2 --metrics -np 4 (startup stderr) | preload-all requested=yes preloaded_towers=[vision,audio]; both towers preload requested/ready state=preloaded; idle timeout_seconds=2 enabled=yes engine=wemm-private-ane | preload_summary=yes; vision_preloaded=yes; audio_preloaded=yes; idle_config=yes | 通过 |
| T54D-WEMM-PRELOAD-READY-TOWERS | GET /props and GET /metrics before any request preload mode | text/vision/audio available=yes loaded=yes state=loaded in both endpoints | props text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=yes state=loaded}; audio{available=yes loaded=yes state=loaded}; metrics_ok=yes; memory_cross_check=yes | 通过 |
| T54D-WEMM-PRELOAD-TEXT-BASELINE | POST /v1/embeddings {input:hello world} at ready | HTTP 200, 1024 finite L2-ish bf16_prefix values, positive tokens; no wemm vision/audio tower lazy load in stderr delta | status=200; dims=1024; norm=0.999969; tokens=7; tower_load_in_delta=no | 通过 |
| T54D-WEMM-PRELOAD-IMAGE | POST /v1/embeddings {input:{image:square_gradient_96x96.png}} | HTTP 200, 1024 finite values, cosine vs official CPU FP32 >= 0.999; no lazy tower load/compile | status=200; dims=1024; norm=1.000250; tokens=70; reference_cos=0.999951209; lazy_pattern_ok=yes | 通过 |
| T54D-WEMM-PRELOAD-IMAGE-STATE | GET /props after image request | text/vision/audio loaded | text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=yes state=loaded}; audio{available=yes loaded=yes state=loaded} | 通过 |
| T54D-WEMM-PRELOAD-AUDIO | POST /v1/embeddings {input:{audio:tone440_0.8s.wav}} | HTTP 200, 1024 finite values, cosine vs official CPU FP32 >= 0.999; no lazy tower load/compile | status=200; dims=1024; norm=0.999824; tokens=162; reference_cos=0.999418283; lazy_pattern_ok=yes | 通过 |
| T54D-WEMM-PRELOAD-AUDIO-STATE | GET /props after audio request | text/vision/audio available=yes loaded=yes state=loaded | text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=yes state=loaded}; audio{available=yes loaded=yes state=loaded} | 通过 |
| T54D-WEMM-PRELOAD-MIXED | POST /v1/embeddings ordered parts: before <image square_gradient_96x96.png> between <audio tone440_0.8s.wav> after | HTTP 200, 1024 finite values, prompt_tokens=226, cosine vs official CPU FP32 >= 0.999; no tower lazy load | status=200; dims=1024; tokens=226; reference_cos=0.999779938; lazy_load_in_delta=no | 通过 |
| T54D-WEMM-PRELOAD-MEMORY-MEDIA-LOADED | GET /metrics process RSS/footprint vs libproc proc_pid_rusage(pid) with vision+audio loaded | metric and external RSS/footprint >0 and within max(25%, 64MiB) | metric_rss=1496547328 ext_rss=1496530944; metric_footprint=1460194640 ext_footprint=1460194640 | 通过 |
| T54D-WEMM-PRELOAD-IDLE-RELEASE | wait more than --modality-idle-timeout 2 after last media request; poll GET /props | vision/audio available=yes loaded=false state=unloaded; text available=yes loaded=true state=loaded | observed_in_s=2.02; props text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=no state=unloaded}; audio{available=yes loaded=no state=unloaded} | 通过 |
| T54D-WEMM-PRELOAD-IDLE-RELEASE-LOG | service stderr after idle timer fires | vision and audio loaded->unloading->unloaded and release summary released=[vision,audio] | vision_transition=yes; audio_transition=yes; summary=yes | 通过 |
| T54D-WEMM-PRELOAD-IDLE-RELEASE-METRICS-MEMORY | GET /metrics after idle release; libproc proc_pid_rusage(pid) | text loaded=1; vision/audio loaded=0 state=unloaded available=yes; RSS samples >0; metric/external cross-check; deltas vs loaded recorded (no direction assumed) | metrics_ok=yes; delta_ext_rss=-667254784; delta_ext_footprint=-753336896; cross_check=yes | 通过 |
| T54D-WEMM-PRELOAD-TEXT-DURING-RELEASE | background thread POST /v1/embeddings {input:hello world} every ~70ms across idle window, then one synchronous request | at least one streamed request; every streamed response HTTP 200 1024 finite values identical to baseline | streamed_count=18; all_ok=yes; max_abs_vs_baseline=0.000000000 | 通过 |
| T54D-WEMM-PRELOAD-TEXT-AFTER-RELEASE | POST /v1/embeddings {input:hello world} after /props shows vision/audio unloaded | HTTP 200 1024 finite; body identical to pre-release baseline | status=200; identical=yes; max_abs=0.000000000 | 通过 |
| T54D-WEMM-PRELOAD-IMAGE-RELOAD | POST /v1/embeddings {input:{image:square_gradient_96x96.png}} after idle release | HTTP 200 1024 finite; vision lazy-load log, no audio load; pre vs post cosine >=0.999999 max_abs <=1e-5; /props vision loaded audio unloaded | status=200; pre_vs_post_cos=1.000000000; max_abs=0.000000000; log_ok=yes; props text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=yes state=loaded}; audio{available=yes loaded=no state=unloaded} | 通过 |
| T54D-WEMM-PRELOAD-AUDIO-RELOAD | POST /v1/embeddings {input:{audio:tone440_0.8s.wav}} after image reload | HTTP 200 1024 finite; audio lazy-load log, no vision reload; pre vs post cosine >=0.999999 max_abs <=1e-5; /props all loaded | status=200; pre_vs_post_cos=1.000000000; max_abs=0.000000000; log_ok=yes; props text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=yes state=loaded}; audio{available=yes loaded=yes state=loaded} | 通过 |
| T54D-WEMM-PRELOAD-MIXED-RELOAD | POST /v1/embeddings ordered parts before/image/between/audio/after after both towers reloaded | HTTP 200 1024 finite prompt_tokens=226; pre vs post cosine >=0.999999 max_abs <=1e-5; no tower reload in delta | status=200; tokens=226; pre_vs_post_cos=1.000000000; max_abs=0.000000000; body_identical=yes | 通过 |
| T54D-WEMM-PRELOAD-MEMORY-RELOADED | GET /metrics process RSS/footprint vs libproc after image+audio reloaded | metric and external RSS/footprint >0 and close | metric_rss=1515405312 ext_rss=1515405312 | 通过 |
| T54D-WEMM-PRELOAD-CONCURRENT-BURST | 5 concurrent POST /v1/embeddings (image, audio, mixed interleaved, text, image) with -np 4 started ~1.85s after reload activity (timeout 2s) | all 5 HTTP 200 1024 finite; each vector identical to its pre-release baseline (max_abs <=1e-5); no hang | elapsed_ms=9733.9; release_events_before=1; after=1; [0:status=200,max_abs=0.000000000][1:status=200,max_abs=0.000000000][2:status=200,max_abs=0.000000000][3:status=200,max_abs=0.000000000][4:status=200,max_abs=0.000000000] | 通过 |
| T54D-WEMM-PRELOAD-FINAL-IDLE-RELEASE | wait > --modality-idle-timeout 2 after burst; GET /props and stderr release events | vision/audio available unloaded, text loaded; release events count >=2 | observed_in_s=2.04; release_events=2; props text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=no state=unloaded}; audio{available=yes loaded=no state=unloaded} | 通过 |
| T54D-WEMM-PRELOAD-TEXT-FINAL | POST /v1/embeddings {input:hello world} after final idle release | HTTP 200 1024 finite; body identical to baseline | status=200; identical=yes | 通过 |
| T54D-WEMM-PRELOAD-SHUTDOWN | SIGTERM to exact ghost-ane-embed child pid | WIFEXITED status 0 | exit=0 | 通过 |

## 逐项记录：Gemma（32 项，全部通过）

原始完整输出：[t54d-gemma-tower-reload.blackbox-tests.txt](t54d-gemma-tower-reload.blackbox-tests.txt)；机器可读：[t54d-gemma-tower-reload.json](t54d-gemma-tower-reload.json)。

| ID | 输入 | 预期 | 实际 | 结果 |
| --- | --- | --- | --- | --- |
| T39B-CLI-HELP | ghost-ane-embed --help | exit 0; mentions --idle-unload-seconds, --modality-idle-timeout alias, disabled default, unloaded, compile_calls and serving mode | exit=0; mentions=yes | 通过 |
| T39B-CLI-REJECT | ghost-ane-embed -m <dir> --self-check --idle-unload-seconds 2 | exit code 2; stderr names --idle-unload-seconds and serving mode | exit=2; output=ghost-ane-embed: option '--idle-unload-seconds' is only valid in serving mode Try 'ghost-ane-embed --help' for more information.  | 通过 |
| T39B-CLI-REJECT-ALIAS | ghost-ane-embed -m <dir> --pack-only --modality-idle-timeout 2 | exit code 2; stderr names serving mode | exit=2; output=ghost-ane-embed: option '--idle-unload-seconds' is only valid in serving mode Try 'ghost-ane-embed --help' for more information.  | 通过 |
| T39B-CLI-INVALID | ghost-ane-embed -m <dir> --idle-unload-seconds -1 | exit code 2; stderr names --idle-unload-seconds | exit=2; output=ghost-ane-embed: invalid value for '--idle-unload-seconds': '-1' (expected 'off', 'disabled', 'none', '0' or positive integer seconds 1-86400) Try 'ghost-ane-embed --help' for more information.  | 通过 |
| T39B-STARTUP-CONFIG | --preload-all --idle-unload-seconds 2 --metrics -np 4 startup stderr before /health 200 | startup log contains timeout_seconds=2 enabled=yes and preloaded vision/audio/shared embed_512 with compile_calls=0 | attempts=1; has_config=yes; vision_preloaded=yes; audio_preloaded=yes; shared_preloaded=yes | 通过 |
| T39B-READY-ACTIVATION | GET /props and GET /metrics at ready before any traffic | props text/vision/audio available=yes loaded=yes state=loaded; metrics loaded=1 state=loaded available=yes RSS>0 memory_bytes absent | props text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=yes state=loaded}; audio{available=yes loaded=yes state=loaded}; metrics=all_loaded_yes | 通过 |
| T39B-MEMORY-PRELOADED-BASELINE | GET /metrics process RSS/footprint gauges vs libproc proc_pid_rusage(pid) at ready with all towers loaded | both metric and external RSS/footprint >0 and within max(25%, 64MiB) | metric_rss=818741248 ext_rss=818806784 ratio=0.9999; metric_footprint=768493320 ext_footprint=768493320 ratio=1.0000 | 通过 |
| T39B-TEXT-BEFORE | POST /v1/embeddings {input:hello world} at ready | HTTP 200, 768 finite L2 values, positive tokens | status=200; dims=768; finite=yes; norm=1.000000; tokens=4 | 通过 |
| T39B-IMAGE-BEFORE-RELEASE | POST /v1/embeddings vision_gradient_96x96.png on preloaded ready service | HTTP 200, 768 finite L2 values, official reference cosine >= 0.999; request stderr delta has no tower load/compile | status=200; dims=768; norm=1.000000; tokens=260; reference_cos=0.999980866; log_delta_bytes=0 | 通过 |
| T39B-AUDIO-BEFORE-RELEASE | POST /v1/embeddings tone440_0.8s.wav on preloaded ready service | HTTP 200, 768 finite L2 values, official reference cosine >= 0.999; request stderr delta has no tower load/compile | status=200; dims=768; norm=1.000000; tokens=24; reference_cos=0.999980210; log_delta_bytes=0 | 通过 |
| T54D-GEMMA-LONG-TEXT-BASELINE | POST /v1/embeddings repeated hello world x90 on preloaded service with --idle-unload-seconds 2 | HTTP 200, 768 finite L2 values, prompt_tokens in (256, 512]; no lazy bucket/tower load | status=200; dims=768; tokens=323; finite=yes; norm=1.000000 | 通过 |
| T54D-GEMMA-MIXED-BASELINE | POST /v1/embeddings {input:{image:vision_gradient_96x96.png,audio:tone440_0.8s.wav}} | HTTP 200, 768 finite L2 values, positive tokens | status=200; dims=768; tokens=283; finite=yes; norm=1.000000 | 通过 |
| T39B-MEMORY-MEDIA-LOADED | GET /metrics process memory vs independent libproc child observation after preloaded media requests | both metric and external RSS/footprint >0 and close | metric_rss=300793856 ext_rss=300810240; metric_footprint=680363904 ext_footprint=680363904 | 通过 |
| T39B-IDLE-RELEASE-ACTIVATION | wait more than --idle-unload-seconds 2 after preloaded ready/media requests; poll GET /props | vision/audio available=yes loaded=false state=unloaded; text available=yes loaded=true state=loaded; no false unavailable | observed_in_s=2.06; props text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=no state=unloaded}; audio{available=yes loaded=no state=unloaded} | 通过 |
| T39B-IDLE-RELEASE-LOG | service stderr produced by the idle timer after no media request for 2 seconds | logs vision and audio loaded -> unloading -> unloaded, embed_512 loaded -> unloaded, and release summary with timeout_ms=2000 | marker_count=1; vision_transition=yes; audio_transition=yes; embed512=yes | 通过 |
| T39B-IDLE-RELEASE-METRICS | GET /metrics after idle release observed in /props | text loaded=1 state=loaded available=yes; vision/audio loaded=0 state=unloaded available=yes; RSS samples >0; no invented memory_bytes | text_info=1; vision_info=1; audio_info=1; vision_loaded=0 | 通过 |
| T39B-MEMORY-AFTER-RELEASE | GET /metrics process memory gauges vs independent libproc child observation after idle release | both metric and external values valid and cross-checked; deltas vs loaded baseline recorded for review | after_release metric_rss=241795072 ext_rss=241844224 (baseline ext_rss=300810240); ext_footprint=407127888 (baseline ext_footprint=680363904); delta_rss=-58966016; delta_footprint=-273236016 | 通过 |
| T39B-TEXT-DURING-RELEASE | background thread POST /v1/embeddings hello world every ~70ms across the idle release window, then one synchronous text request | at least one streamed request, every streamed and post-release text response HTTP 200 768 finite L2 identical to baseline | streamed_count=26; all_ok=yes; min_cosine_vs_baseline=1.000000000; max_abs_vs_baseline=0.000000000 | 通过 |
| T39B-TEXT-AFTER-RELEASE | POST /v1/embeddings {input:hello world} after /props shows vision/audio unloaded | HTTP 200, 768 finite L2 values, cosine and max_abs versus baseline within 1e-9/1e-5 | status=200; dims=768; cosine=1.000000000; max_abs=0.000000000 | 通过 |
| T54D-GEMMA-LONG-TEXT-RELOAD | POST /v1/embeddings repeated hello world x90 after vision/audio/embed_512 idle release | HTTP 200 768 finite L2, prompt_tokens in (256,512], body identical to baseline; log shows embed_512 lazy-loaded with compile_calls=0 and no tower reload; request completes during/after release without dangling handle | status=200; tokens=323; identical=yes; embed512_reloaded=yes; compile_calls_one=no | 通过 |
| T54D-GEMMA-LONG-TEXT-IDLE-TRACKING | wait > 2s after long text reload; inspect stderr and GET /props | second idle release released=[embed_512]; text trunk stays loaded; vision/audio remain available unloaded | observed_in_s=2.01; second_release=yes; props text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=no state=unloaded}; audio{available=yes loaded=no state=unloaded} | 通过 |
| T39B-IMAGE-RELOAD | POST /v1/embeddings vision_gradient_96x96.png after idle release | HTTP 200 768 finite L2; vision log unloaded -> lazy-loaded cache hit action=load compile_calls=0; shared embed_512 lazy-loaded compile_calls=0; no compile_calls=1 | status=200; ms=46345.2; vision_ready=yes; vision_requested=yes; vision_compile_calls_zero=yes; embed512=yes; compile_calls_one=no | 通过 |
| T39B-IMAGE-RELOAD-STATE | GET /props and GET /metrics after post-release image request | props text/vision available loaded, audio available unloaded; metrics vision loaded=1 audio=0 text=1 | props text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=yes state=loaded}; audio{available=yes loaded=no state=unloaded}; metrics vision_loaded=1 audio_loaded=0 | 通过 |
| T39B-VECTOR-IMAGE-RELOAD | pre-release image response vs post-release reloaded image response for same input | finite 768d; cosine >= 0.999999 and max_abs <= 1e-5; official reference cosine >= 0.999 | pre_vs_post_cosine=1.000000000; max_abs=0.000000000; post_reference_cosine=0.999980866 | 通过 |
| T39B-AUDIO-RELOAD | POST /v1/embeddings tone440_0.8s.wav after post-release image reload | HTTP 200 768 finite L2; audio log unloaded -> lazy-loaded cache hit action=load compile_calls=0; no compile_calls=1 or vision reload | status=200; ms=43487.0; audio_ready=yes; audio_requested=yes; compile_calls_one=no | 通过 |
| T39B-AUDIO-RELOAD-STATE | GET /props and GET /metrics after post-release audio request | props text/vision/audio available=yes loaded=yes state=loaded; metrics all loaded=1 | props text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=yes state=loaded}; audio{available=yes loaded=yes state=loaded}; metrics all_loaded=yes | 通过 |
| T39B-VECTOR-AUDIO-RELOAD | pre-release audio response vs post-release reloaded audio response for same input | finite 768d; cosine >= 0.999999 and max_abs <= 1e-5; official reference cosine >= 0.999 | pre_vs_post_cosine=1.000000000; max_abs=0.000000000; post_reference_cosine=0.999980210 | 通过 |
| T39B-MEMORY-RELOADED-MEDIA | GET /metrics process memory gauges vs independent libproc child observation after image+audio reloaded | both metric and external RSS/footprint >0 and close; comparison with loaded baseline/after-release recorded | metric_rss=81526784 ext_rss=81543168; ext_footprint=152340304 | 通过 |
| T39B-CONCURRENT-REQUESTS-TIMER | 5 concurrent POST /v1/embeddings (2 image, 2 audio, 1 mixed image+audio) with -np 4 starting ~1.85s after reload activity began (timeout 2s) | all 5 HTTP 200 768 finite L2; image/audio/mixed vectors identical to pre-release baselines; release timer may either wait for in-flight lease or release then reload within the burst | release_events_before=2; after=2; elapsed_ms=1626.5; all_ok=yes; min_image_cos=1.000000000; min_audio_cos=1.000000000; max_abs=0.000000000 | 通过 |
| T39B-FINAL-IDLE-RELEASE | wait > --idle-unload-seconds 2 after last concurrent media request; poll /props, /metrics, stderr | vision/audio unloaded available; text loaded; metrics loaded 0/0/1; new release log event after burst | observed_in_s=2.04; release_events=2->3; props text{available=yes loaded=yes state=loaded}; vision{available=yes loaded=no state=unloaded}; audio{available=yes loaded=no state=unloaded} | 通过 |
| T39B-TEXT-FINAL | POST /v1/embeddings hello world after final idle release | HTTP 200 768 finite L2 identical to baseline | status=200; dims=768; cosine=1.000000000; max_abs=0.000000000 | 通过 |
| T39B-SHUTDOWN | SIGTERM to exact ghost-ane-embed child pid | WIFEXITED status 0 | exit=0; child_exit_code=0 | 通过 |

## 既有 WeMM 回归（`--preload-all` 兼容路径）

`wemm_vision_blackbox_tests`：**88 checks / 0 failures，exit 0**（[t54d-wemm-vision-blackbox-regression.txt](t54d-wemm-vision-blackbox-regression.txt)）。该测试现已显式传 `--preload-all`，验证 T54d 改成懒加载默认后，预加载路径的启动日志、塔状态、官方参考向量、拒绝/恢复与干净退出全部保持兼容。

## 实现要点与修复

- **WeMM 懒加载/预加载/空闲卸载/重载**（`src/wemm_embedding.{h,cpp}`）：能力探测（`WemmVisionTower::probe`、`WemmAudioTower::probe/probe_gguf`）不解码权重；默认不加载媒体塔；`--preload-all`/`--preload-modalities` 在就绪前预加载；接入 `ModalityIdleController` 媒体 lease 与空闲计时；释放回调在媒体锁内清零共享引用；请求路径在 media lease → inference mutex 顺序下按需重载。`/props`、`/v1/models` 与 `/metrics` 通过受锁的 `metadata_copy()` 与真实生命周期回调更新。
- **Gemma 共享桶竞态修复**（`src/gemma_embedding.mm`）：257..512 token 纯文本路由到共享 `embed_512` 时持有媒体 lease，并在懒重载后 `note_loaded(kMultimodalText,true)`，避免与空闲释放并发卸载/悬空引用，且可在下一空闲窗口再次释放。
- **CLI**：`--preload-modalities` 作为 `--preload-all` 兼容别名（重复/非服务模式校验、help 同步）；`--modality-idle-timeout` 保持既有别名。
- **测试**：`tests/wemm_tower_reload_blackbox_tests.cpp`（新增）、`tests/idle_unload_blackbox_tests.cpp`（T54D-* 长文本/混合/并发与证据字段）、`tests/modality_preload_tests.cpp`（别名）、既有 WeMM 黑盒显式 `--preload-all`。

## 复现命令（模型与缓存外部注入；CMake/源码无本机绝对路径默认值）

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DGHOSTANE_GEMMA_COREML_DIR=<gemma-coreml-dir> -DGHOSTANE_GEMMA_AUDIO_MODEL_DIR=<audio-package-dir>
cmake --build build -j
ctest --test-dir build -R '^(modality_preload|modality_idle|metrics|model_metadata|pooling|embedding_http|ane_quant|wemm_vision|wemm_video|wemm_video_audio|wemm_audio|wemm_interleave|interleaved_media_http|shared_media_http|wemm_long_context|wemm_tokenizer|wemm_gguf_audio|selfcheck_cli|instance_alias)$'

export HOME=/tmp/ghostane-t54d-home CFFIXED_USER_HOME=/tmp/ghostane-t54d-home TMPDIR=/tmp/ghostane-t54d-tmp
export GHOSTANE_TEST_EVIDENCE_DIR="$PWD/docs/evidence"
# WeMM（默认懒加载 + 预加载别名）
GHOSTANE_TEST_EVIDENCE_JSON=$PWD/docs/evidence/t54d-wemm-tower-reload.json \
  ./build/wemm_tower_reload_blackbox_tests ./build/ghost-ane-embed <wemm-model-dir> <warm-wemm-cache> tools
# Gemma（预加载 + 空闲释放 + 长文本共享桶）
GHOSTANE_TEST_CACHE_DIR=<warm-gemma-cache> GHOSTANE_TEST_AUDIO_CACHE_DIR=<warm-audio-cache> \
GHOSTANE_TEST_HOME=/tmp/ghostane-t54d-home GHOSTANE_TEST_EVIDENCE_PREFIX=t54d-gemma \
GHOSTANE_TEST_EVIDENCE_JSON=$PWD/docs/evidence/t54d-gemma-tower-reload.json \
  ./build/idle_unload_blackbox_tests ./build/ghost-ane-embed <gemma-model-dir> <audio-package-dir> \
  tools/gemma_vision_reference/references/google-embeddinggemma-2 tools/gemma_vision_reference/images \
  tools/gemma_audio_reference/references/google-embeddinggemma-2 tools/gemma_audio_reference/audio
```

## 边界与未决风险

- 本次为 ANE 独占窗口，但主机仍有其他非 ANE 工作；耗时与内存为真实单次观测，含 OS 缓存/回收影响，不作稳定性能承诺。
- WeMM 视觉/音频塔本身是 CPU FP32、由只读权重每次重载构建；释放的是塔的 CPU 权重，不是私有 ANE 文本主干。Gemma 释放的是 Core ML 句柄，重载命中已编译缓存（`compile_calls=0`）。
- 塔级独立内存仍无实测，`ghostane_modality_tower_memory_bytes` 不输出；只记录整进程 RSS/footprint。
- WeMM GGUF 文本包 + 独立音频 GGUF 资源的懒加载/空闲路径沿用同一实现，但本次真实进程验收使用 safetensors 目录；GGUF 组合回归留在对应工单。
- 视频塔（`vision_140` 等）的懒加载/释放沿用既有 Gemma 路径；本单真实进程重点覆盖图片、音频、混合图+音与长文本。
