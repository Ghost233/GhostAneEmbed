# T54b Omni 配套资源联验：外部参考与证据工具

本目录只含外部证据/复核/渲染脚本，不参与引擎构建或运行时。`ghost-ane-embed` 运行时为零 Python 原生 C++/ObjC++，不链接私有 `AppleNeuralEngine.framework`（仅运行时 dlopen），不使用 ffmpeg 子进程。Python/numpy/ioreg 仅用于外部证据采集、官方参考复核与渲染。

## 挂载设计

- 保留既有单值 `-mm/--mmproj <path>` 语义与全部重复/错配单测：对 WeMM GGUF 文本包单独传入时按 GGUF 元数据自动分类为视觉 clip mmproj（`general.architecture=clip` + `general.type=mmproj`）或音频 `audio.gguf`（`general.architecture=wemm_audio`）。重复 `--mmproj` 仍为 usage exit 2。
- 新增 `--audio-mmproj <path>` 显式音频配套，只能用于 WeMM GGUF 文本包（serving 与 `--pack-only` 接受；`--self-check`/`--chunk-state-check`/缺 `-m` 拒绝；重复为 usage exit 2）。单独传入等价于 `-mm <audio.gguf>`。
- 双配套：`-m language.gguf -mm vision.gguf --audio-mmproj audio.gguf`。解析器/引擎在 ANE 准备前通过 `resolve_wemm_gguf_companions` 校验：`-mm` 必须为视觉 clip mmproj，`--audio-mmproj` 必须为 `wemm_audio`；视觉误作音频、两个音频资源、缺失/非 GGUF/截断/错架构/错协议/语言包误用均 exit 1 并点名选项与文件。
- 双配套 `/props` 与 `/v1/models` 声明 `modalities=[text,image,video,audio]`，三塔 loaded；`vision_source` 与 `audio_resource` 分别报告各自文件/SHA-256/source_dtype/CPU FP32 档位；`weight_source_files` 含文本包+视觉 mmproj+audio.gguf 三个 SHA-256，聚合 `weight_source_sha256` 与全部 5 个 MRL `IndexSignature` 同时覆盖三者与文本 `source_dtype`，与纯文本/仅视觉/仅音频签名隔离。
- 请求路径复用既有 T40/T41/T42/T43a/T43b 实现：`image`/`audio`/有序图音文数组/`messages`/`video` 与 `use_audio_in_video=true|false`；缺塔时缺失模态明确 HTTP 501 且无部分向量，可用模态保持 200。

## 只读输入（仓库外缓存，绝不改写）

- BF16 语言 GGUF：`/Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf`（bf16-gguf；T26 生成的自包含 qwen35+wemm 文本包）
- 官方 Q6_K 语言 GGUF：`/Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf`（q6_k-gguf）
- 官方视觉 mmproj：`/Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf`（f16+f32-mmproj；clip/qwen3vl_merger，154 GGUF/153 canonical 张量）
- 官方音频 GGUF：`/Volumes/外挂/cache/wemm-gguf-audio/audio.gguf`（f16-gguf；wemm_audio，244 张量，Whisper-12 + Q-Former-2）
- 仓库内已检入官方参考与夹具（外部 PyTorch CPU FP32 采集）：`tools/wemm_vision_reference/`（5 图用例）、`tools/wemm_audio_reference/`（9 音频用例）、`tools/wemm_interleave_reference/`（8 图音文交错用例）、`tools/wemm_video_audio_reference/`（5 视频音轨开关用例及夹具）。

## 原生测试（真实进程部分严格需独占 ANE 窗口）

纯 C++ 单测（零 `ghost-ane-embed` 进程、零 ANE）：

    HOME=/tmp/ghostane-t54b-home CFFIXED_USER_HOME=/tmp/ghostane-t54b-home TMPDIR=/tmp/ghostane-t54b-tmp \
      GHOSTANE_T54B_VISION_GGUF=/Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf \
      GHOSTANE_T54B_AUDIO_GGUF=/Volumes/外挂/cache/wemm-gguf-audio/audio.gguf \
      GHOSTANE_T54B_LANGUAGE_GGUF=/Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf \
      ./build/wemm_gguf_companion_tests

（未设置 `GHOSTANE_T54B_*` 时仍运行全部 CLI 配对规则测试，并明确打印只读真实文件探针跳过。）

真实进程黑盒（需独占 ANE 窗口批复后执行；只驱动公开 CLI/HTTP；只读源与官方参考；缺输入 SKIP 77）：

    HOME=/tmp/ghostane-t54b-home CFFIXED_USER_HOME=/tmp/ghostane-t54b-home TMPDIR=/tmp/ghostane-t54b-tmp \
      ./build/wemm_gguf_companion_blackbox_tests ./build/ghost-ane-embed \
      /Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf \
      /Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf \
      /Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf \
      /Volumes/外挂/cache/wemm-gguf-audio/audio.gguf /Volumes/外挂/cache/ghostane-t54b-cache/blackbox

CMake 集成（`GHOSTANE_T54B_*` cache 变量或同名环境变量提供只读 GGUF 路径；未提供时该 CTest 以 77 跳过；`tools` 目录由编译期 `GHOSTANE_T54B_TOOLS_DIR` 指向本 worktree）：

    cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DGHOSTANE_T54B_BF16_GGUF=/Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf \
      -DGHOSTANE_T54B_Q6K_GGUF=/Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf \
      -DGHOSTANE_T54B_VISION_GGUF=/Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf \
      -DGHOSTANE_T54B_AUDIO_GGUF=/Volumes/外挂/cache/wemm-gguf-audio/audio.gguf \
      -DGHOSTANE_T54B_BLACKBOX_CACHE_DIR=/Volumes/外挂/cache/ghostane-t54b-cache/blackbox
    cmake --build build --target ghost-ane-embed wemm_gguf_companion_tests wemm_gguf_companion_blackbox_tests -j 12
    ./build/wemm_gguf_companion_tests
    ./build/wemm_gguf_companion_blackbox_tests ./build/ghost-ane-embed <BF16> <Q6K> <vision> <audio> <cache>

黑盒测试覆盖：CLI 配对/错配/重复/损坏拒绝；BF16 与 Q6_K 双配套真实服务的 `/props`/`/v1/models`/指纹/5 维 IndexSignature；视觉/音频/图音文交错（含多图多音、位置交换）/视频 `use_audio_in_video=true|false` 与显式 false 逐字节等价的官方参考余弦；MRL 64..1024；messages 单组与平面等价；请求拒绝与恢复；文本-only / 视觉-only / `--audio-mmproj` 音频-only 缺塔 501 矩阵与可用向量跨挂载逐字节一致；SIGTERM exit 0；只读源 size/mode/mtime/inode/SHA-256 前后一致。

## 真实进程证据采集（需独占 ANE 窗口批复后执行）

    HOME=/tmp/ghostane-t54b-home CFFIXED_USER_HOME=/tmp/ghostane-t54b-home TMPDIR=/tmp/ghostane-t54b-tmp \
      PYTHONDONTWRITEBYTECODE=1 /Volumes/外挂/cache/wemm-ref-venv/bin/python -B \
      tools/t54b_reference/collect_evidence.py \
      --binary ./build/ghost-ane-embed \
      --bf16-gguf /Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf \
      --q6k-gguf /Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf \
      --vision-gguf /Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf \
      --audio-gguf /Volumes/外挂/cache/wemm-gguf-audio/audio.gguf \
      --work-dir /Volumes/外挂/cache/ghostane-t54b-cache/evidence-work \
      --cache-dir /Volumes/外挂/cache/ghostane-t54b-cache/evidence-bf16-<fresh-stamp> \
      --out-dir docs/evidence --prefix t54b-wemm-gguf-companion --samples 3

采集器只启动真实 `ghost-ane-embed` 进程并仅走 CLI/HTTP：13 项 CLI 配套拒绝（exit 2/1，均不进入 ANE）；BF16 双配套冷启动（全新缓存）→ 能力/来源/指纹 → 全部 T40 视觉 5 例、T41 音频 9 例、T43b 图音文交错 7 例、T43a 视频音轨开关 5 例（联合+仅画面+显式 false）、MRL 5 维、messages 单组与嵌套批次、混合 string/object 批次与吞吐 → 请求拒绝/恢复 → 同缓存热启动；Q6_K 双配套独立冷启动（门限 ≥0.995）→ 代表性正例；三个缺塔控制（text-only、vision-only、`--audio-mmproj` 单独 audio-only）能力/矩阵/恢复；`--pack-only` 双配套；源文件只读前后审计。所有子进程仅按精确 PID 终止（`Service.stop` SIGTERM 等待，超时只 kill 该 PID）。

独立 numpy 复核：

    /Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/t54b_reference/compare_vectors.py \
      --responses docs/evidence/t54b-wemm-gguf-companion.responses.json \
      --report docs/evidence/t54b-wemm-gguf-companion.compare.json

运行期外部 IOReg 跟踪（warm 双配套缓存目录；精确 PID SIGTERM）：

    HOME=/tmp/ghostane-t54b-home CFFIXED_USER_HOME=/tmp/ghostane-t54b-home TMPDIR=/tmp/ghostane-t54b-tmp \
      /Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/t54b_reference/ioreg_capture.py \
      --binary ./build/ghost-ane-embed \
      --bf16-gguf /Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf \
      --vision-gguf /Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf \
      --audio-gguf /Volumes/外挂/cache/wemm-gguf-audio/audio.gguf \
      --cache-dir /Volumes/外挂/cache/ghostane-t54b-cache/evidence-bf16-<fresh-stamp> \
      --log docs/evidence/t54b-wemm-gguf-companion.service-ioreg-during.log \
      --ioreg-out docs/evidence/t54b-wemm-gguf-companion.ane-ioreg-during.txt \
      --h11-out docs/evidence/t54b-wemm-gguf-companion.ane-ioreg-H11ANEIn.txt \
      --summary-json docs/evidence/t54b-wemm-gguf-companion.ioreg-summary.json

渲染中文证据文档（逐项输入、预期、实际）：

    python3 -B tools/t54b_reference/render_evidence_md.py \
      --json docs/evidence/t54b-wemm-gguf-companion.json \
      --compare docs/evidence/t54b-wemm-gguf-companion.compare.json \
      --ioreg-summary docs/evidence/t54b-wemm-gguf-companion.ioreg-summary.json \
      --unit-log docs/evidence/t54b-wemm-gguf-companion.unit-tests.txt \
      --blackbox-log docs/evidence/t54b-wemm-gguf-companion.blackbox-tests.txt \
      --out docs/evidence/t54b-wemm-gguf-companion.md

证据文件位于 `docs/evidence/t54b-wemm-gguf-companion.*`。
