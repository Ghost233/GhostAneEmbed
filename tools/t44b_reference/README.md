# T44b WeMM GGUF 音频资源：外部参考与证据工具

本目录只含外部参考/证据脚本，不参与引擎构建或运行时。`ghost-ane-embed` 运行时为零 Python 原生 C++，不链接 Python/llama.cpp/ffmpeg；源 GGUF 统一通过 `gguf::MappedModel` 以 `O_RDONLY/PROT_READ/MAP_PRIVATE` 只读 mmap 读取，绝不写入源文件。

## 输入源与只读测试音频 GGUF

- 官方语言 GGUF 文本包（外部只读缓存，T26）：`/Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf`（1,204,521,312 bytes，SHA-256 `08171cda2db1d6f0d1a52d22ca527ad6f7b17b7ce5becec771fe4de3dafa1b9b`），来自 `tencent/WeMM-Embedding-Omni-0.9B-GGUF`。
- 官方音频 GGUF 资源（外部只读缓存，本工单）：`/Volumes/外挂/cache/wemm-gguf-audio/audio.gguf`（216,005,024 bytes，SHA-256 `7fc0a6d5a8c1b11d533663dfa969526e0d77e8635e8245930310eb73124f54ab`，与 HF LFS oid 一致；`chmod 444`，绝不入库）。
  - 下载来源：`https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B-GGUF/resolve/main/audio.gguf`。上游 README 说明 `mmproj.gguf` 是视觉包，`audio.gguf` 是独立音频包（两者均为 F16 原生媒体文件，跨语言档位共用）。T44b 只消费 `audio.gguf`，不下载、不读取视觉 `mmproj.gguf`，也不声明视觉模态。
  - 复现下载：`mkdir -p /Volumes/外挂/cache/wemm-gguf-audio && curl -fL --retry 3 -o /Volumes/外挂/cache/wemm-gguf-audio/audio.gguf.part https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B-GGUF/resolve/main/audio.gguf && mv .../audio.gguf.part .../audio.gguf && chmod 444 .../audio.gguf && shasum -a 256 .../audio.gguf`。
  - 实际结构（由 `wemm_gguf_audio_tests` 只读探针核对）：GGUF v3，`general.architecture=wemm_audio`，`wemm.audio.protocol=wemm_embedding_whisper30_qformer_v1`，`wemm.audio.config` 为完整 Whisper-30/Q-Former JSON（768 维、12 Whisper 层 + 2 Q-Former 层、80 mel、1500 帧、out 1024、second_per_window=stride=0.2），`wemm.audio.source_config_sha256=5964df503a1b487f9e9c184d2e7805da029578095295616f8d29de05de366c93`。
  - 244 个张量：97 个 F16 + 147 个 F32（96 个 2-D 权重 F16；q_tokens 高精度 F16；其余 bias/norm 为 F32）。名称规则为 `a.<canonical tail>`，Q-Former 的 `qformer.bert.` 紧凑为 `qf.`；几何还原同官方 `native_audio_encoder.h`（conv1/conv2 bias 的 GGUF 形状是 `[1,768]`，其余 GGUF ne 顺序为规范形状反序）。
- 官方参考向量（复用 T41，外部独立采集）：`tools/wemm_audio_reference/references/WeMM-Embedding-Omni-0.9B-audio/`（9 个用例 NPZ + manifest；参考设备 CPU FP32，torch 2.14.1 / transformers 5.11.0，官方 BF16 safetensors 权重升位 FP32）；音频夹具 `tools/wemm_audio_reference/audio/*.wav`。
- 范围说明：按共同口径「媒体来源的首条路径使用对应基础格式」，T44b 以官方 F16 `audio.gguf` 作为基础格式验收到官方 ≥0.999（离线音频塔实测 flat/token 均 ≥0.99999999）；解码复用 `gguf::q8_0_dequantize`/`gguf::k_quant_dequantize` 且有合成 Q8_0 单测，混合量化音频变体按口径留待后接入方复验。

## 原生离线测试（零 ANE、零真实进程）

    HOME=/tmp/ghostane-t44b-home CFFIXED_USER_HOME=/tmp/ghostane-t44b-home TMPDIR=/tmp/ghostane-t44b-tmp \
      GHOSTANE_T44B_AUDIO_GGUF=/Volumes/外挂/cache/wemm-gguf-audio/audio.gguf \
      ./build/wemm_gguf_audio_tests

`wemm_gguf_audio_tests`（纯 C++，无模型/ANE）：元数据/协议/配置拒绝、244 映射、合成稀疏只读 inventory（缺失/额外/错形状/低精度 aux/不支持类型）、F32/F16/Q8_0 解码、非有限值拒绝与 `load_gguf` 缺失/错架构诊断；设置 `GHOSTANE_T44B_AUDIO_GGUF` 时追加官方 `audio.gguf` 探针（mmap 头、配置、244 张量清单、源 dtype、抽样解码）。

    HOME=/tmp/ghostane-t44b-home CFFIXED_USER_HOME=/tmp/ghostane-t44b-home TMPDIR=/tmp/ghostane-t44b-tmp \
      ./build/wemm_gguf_audio_offline_tests \
      /Volumes/外挂/cache/wemm-gguf-audio/audio.gguf \
      /Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf \
      tools/wemm_audio_reference/references/WeMM-Embedding-Omni-0.9B-audio \
      tools/wemm_audio_reference/audio

离线测试只加载 GGUF 音频塔（CPU FP32）与语言 GGUF 的 `tokenizer.ggml.*` 原生分词器，不启动 `ghost-ane-embed`、不调用 ANE；逐用例重放 T41 官方参考的 log-mel 特征、standalone 分组、原生模板 token ids、3-D MRoPE positions 与 Whisper+Q-Former+audio_proj 输出，并核对 `audio_embeds` 对官方 FP32 余弦（高精度 F16 源门限 ≥0.999，同时打印 flat/token 最小值与 max_abs）。

## 真实进程证据采集（需独占私有 ANE 窗口批复后执行）

    HOME=/tmp/ghostane-t44b-home CFFIXED_USER_HOME=/tmp/ghostane-t44b-home TMPDIR=/tmp/ghostane-t44b-tmp \
      HF_HOME=/Volumes/外挂/cache/hf-home /Volumes/外挂/cache/wemm-ref-venv/bin/python -B \
      tools/t44b_reference/collect_evidence.py --binary ./build/ghost-ane-embed \
      --language-gguf /Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf \
      --audio-gguf /Volumes/外挂/cache/wemm-gguf-audio/audio.gguf \
      --reference-dir tools/wemm_audio_reference/references/WeMM-Embedding-Omni-0.9B-audio \
      --audio-dir tools/wemm_audio_reference/audio \
      --work-dir /Volumes/外挂/cache/ghostane-t44b-evidence-work \
      --cache-dir /Volumes/外挂/cache/ghostane-t44b-cache/evidence-<fresh-stamp> \
      --out-dir docs/evidence --prefix t44b-wemm-gguf-audio --samples 3 --long-samples 2

采集器只以真实 `ghost-ane-embed` 进程的 CLI/HTTP 为入口：先跑 7 项 CLI 资源拒绝（缺失路径、把语言包误作音频资源、错架构、错协议、额外/错名张量、截断、非 GGUF magic；全部应在 ANE 工作前退出 1 并给明确诊断），再清空独立缓存冷启动 `-m language-Q6_K.gguf -mm audio.gguf`，审计 `/props` 与 `/v1/models`（模态严格 `[text,audio]`、vision unavailable/false、audio loaded、`audio_resource` 完整溯源与 `weight_source_files`/聚合指纹）、9 个官方参考音频用例的本地路径与 `data:audio/wav;base64,...` 响应逐字节一致与最终余弦 ≥0.999、协议拒绝/恢复、纯文本前后一致；随后同缓存热启动验证 `cache_hit=true` 与首音逐字节一致；再不带 `-mm` 启动同语言包验证 `modalities=[text]`、音频 501 且诊断含 `-mm/--mmproj`、文本仍 200；最后 `--pack-only -m language -mm audio` 输出 `modalities=[text,audio]` 与 `audio_resource`（可用 `--skip-pack-only` 跳过）。脚本默认不重算冷缓存目录以免覆盖证据，并前后比对源文件大小/mode/mtime_ns/SHA-256 证明只读。

独立 numpy 复核（`tools/t44b_reference/compare_vectors.py` 基于 T41 脚本，按共同口径显式设置门限：官方 language-Q6_K 为已量化文本源 → 最终嵌入对官方 ≥0.995；F16 audio 塔离线单独对官方音频参考 ≥0.999）：

    HOME=/tmp/ghostane-t44b-home TMPDIR=/tmp/ghostane-t44b-tmp /Volumes/外挂/cache/wemm-ref-venv/bin/python -B \
      tools/t44b_reference/compare_vectors.py \
      --responses docs/evidence/t44b-wemm-gguf-audio.responses.json \
      --reference-dir tools/wemm_audio_reference/references/WeMM-Embedding-Omni-0.9B-audio \
      --report docs/evidence/t44b-wemm-gguf-audio.compare.json --cosine-threshold 0.995

    /usr/bin/python3 -B tools/t44b_reference/render_evidence_md.py \
      --json docs/evidence/t44b-wemm-gguf-audio.json \
      --compare docs/evidence/t44b-wemm-gguf-audio.compare.json \
      --unit-log docs/evidence/t44b-wemm-gguf-audio.unit-tests.txt \
      --offline-log docs/evidence/t44b-wemm-gguf-audio.offline-tests.txt \
      --blackbox-log docs/evidence/t44b-wemm-gguf-audio.blackbox-tests.txt \
      --trace-json docs/evidence/t44b-wemm-gguf-audio.trace-workload.json \
      --trace-log docs/evidence/t44b-wemm-gguf-audio.trace-workload.log \
      --ioreg-summary docs/evidence/t44b-wemm-gguf-audio.ioreg-summary.json \
      --out docs/evidence/t44b-wemm-gguf-audio.md

硬件跟踪（独立于采集器，需独占窗口）：

    HOME=/tmp/ghostane-t44b-home CFFIXED_USER_HOME=/tmp/ghostane-t44b-home TMPDIR=/tmp/ghostane-t44b-tmp \
      ./build/ane_trace --interval 50 --idle-ms 300 \
      --output docs/evidence/t44b-wemm-gguf-audio.trace-workload.json -- \
      /Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/t44b_reference/service_trace_workload.py \
      --exe ./build/ghost-ane-embed \
      --language-gguf /Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf \
      --audio-gguf /Volumes/外挂/cache/wemm-gguf-audio/audio.gguf \
      --cache-dir /Volumes/外挂/cache/ghostane-t44b-cache/warm-trace \
      --audio-dir tools/wemm_audio_reference/audio \
      --log docs/evidence/t44b-wemm-gguf-audio.trace-workload.log --requests 8 --ready-idle-ms 1000

运行期 IORegistry 证据使用独立进程（精确 PID 的 SIGTERM 清理，绝不宽泛 pkill）：

    HOME=/tmp/ghostane-t44b-home CFFIXED_USER_HOME=/tmp/ghostane-t44b-home TMPDIR=/tmp/ghostane-t44b-tmp \
      /usr/bin/python3 -B tools/t44b_reference/ioreg_capture.py --binary ./build/ghost-ane-embed \
      --language-gguf /Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf \
      --audio-gguf /Volumes/外挂/cache/wemm-gguf-audio/audio.gguf \
      --cache-dir /Volumes/外挂/cache/ghostane-t44b-cache/warm-trace \
      --audio-dir tools/wemm_audio_reference/audio \
      --log docs/evidence/t44b-wemm-gguf-audio.service-ioreg-during.log \
      --ioreg-out docs/evidence/t44b-wemm-gguf-audio.ane-ioreg-during.txt \
      --h11-out docs/evidence/t44b-wemm-gguf-audio.ane-ioreg-H11ANEIn.txt \
      --summary-json docs/evidence/t44b-wemm-gguf-audio.ioreg-summary.json

脚本捕获 `H1xANELoadBalancer` 中 `IOUserClientCreator = "pid <PID>, ghost-ane-embed"` 的本进程客户端条目、`H11ANEIn` 硬件节点快照，并只对该 PID 发 SIGTERM；若需固定时间点快照，可直接使用同脚本内的 `ioreg -l -w0 -r -c <class>` 原始输出。

真实进程黑盒测试（CMake 已注册 `wemm_gguf_audio_blackbox`；需独占 ANE 窗口）：

    HOME=/tmp/ghostane-t44b-home CFFIXED_USER_HOME=/tmp/ghostane-t44b-home TMPDIR=/tmp/ghostane-t44b-tmp \
      ./build/wemm_gguf_audio_blackbox_tests ./build/ghost-ane-embed \
      /Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf \
      /Volumes/外挂/cache/wemm-gguf-audio/audio.gguf \
      tools/wemm_audio_reference/references/WeMM-Embedding-Omni-0.9B-audio \
      tools/wemm_audio_reference/audio /Volumes/外挂/cache/ghostane-t44b-cache/blackbox
