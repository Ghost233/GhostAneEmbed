# T44a WeMM GGUF 视觉资源：外部参考、证据与黑盒工具

本目录只含外部参考/证据/渲染工具，不参与引擎构建或运行时。`ghost-ane-embed` 运行时为零 Python 原生 C++/ObjC++，仅运行时 dlopen 私有 ANE；测试/采集所用 Python、llama-quantize、ioreg 都是外部工具。

## 只读测试源（仓库外缓存，不入库）

`/Volumes/外挂/cache/wemm-gguf-vision/`（全部文件 chmod 444）：

- `mmproj.gguf`：官方 `tencent/WeMM-Embedding-Omni-0.9B-GGUF` @ `2dad52f2b1d0f64e177fddc65dd1067a11582fed` 的 `mmproj.gguf`（204,986,688 bytes，SHA-256 `849e9e10dc96d2a71e71efcc0a54fc63d6926e9a11dde028e6dff126b5eda925`，与 HF LFS oid 一致）。GGUF v3：`general.architecture=clip`、`general.type=mmproj`、`clip.has_vision_encoder=true`、`clip.projector_type=qwen3vl_merger`；154 个原始张量（F32=102、F16=52：50 个 2D 线性权重 + 2 个 patch temporal slice 权重），映射到 153 个 canonical `model.visual.*` 张量。
- `mmproj-Q8_0.gguf` / `mmproj-Q4_K_M.gguf`：由本机外部 `llama-quantize` 从官方 `mmproj.gguf` 生成的量化测试源（不是官方原生文件），只读。Q8_0：F32=102、F16=2（patch 4D 权重）、Q8_0=50；Q4_K_M：F32=102、F16=2、Q4_K=32、Q6_K=18。
- `manifest.json`：记录 3 个视觉源、2 个只读 WeMM GGUF 文本包（T26 `generated/language-BF16.gguf`、官方 `official-Q6_K/language-Q6_K.gguf`）及 4 个配对；采集前后核对 inode/mtime_ns/size/mode/SHA-256 不变。

生成量化源（外部工具，一次性）：

    Q='/Users/ghost233/Library/Application Support/GhostModelDeck/engines/llama.cpp/v1.1.1/llama-quantize'
    "$Q" /Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf /Volumes/外挂/cache/wemm-gguf-vision/mmproj-Q8_0.gguf Q8_0 4
    "$Q" /Volumes/外挂/cache/wemm-gguf-vision/mmproj.gguf /Volumes/外挂/cache/wemm-gguf-vision/mmproj-Q4_K_M.gguf Q4_K_M 4
    chmod a-w /Volumes/外挂/cache/wemm-gguf-vision/*.gguf

## 同源 CPU FP32 参考生成

    HOME=/tmp/ghostane-t44a-home CFFIXED_USER_HOME=/tmp/ghostane-t44a-home TMPDIR=/tmp/ghostane-t44a-tmp \
    HF_HOME=/Volumes/外挂/cache/hf-home PYTHONDONTWRITEBYTECODE=1 \
    /Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/t44a_reference/generate_reference.py \
      --official-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
      --vision-manifest /Volumes/外挂/cache/wemm-gguf-vision/manifest.json \
      --official-vision-reference-dir tools/wemm_vision_reference/references/WeMM-Embedding-Omni-0.9B-vision \
      --images-dir tools/wemm_vision_reference/images \
      --out-dir tools/t44a_reference/references/WeMM-Embedding-Omni-0.9B-mmproj

脚本独立解析 GGUF（NumPy/mmap），按每个张量实际 GGML 类型（F32/F16/BF16/Q8_0/Q2_K..Q6_K）复用 T26 独立反量化器解码文本 qwen35 与视觉 clip 张量；视觉 patch 的 `v.patch_embd.weight` / `.1` 两个 temporal slice 按 canonical `[768,3,2,16,16]` 交错。把解码得到的 320 文本参数与 153 视觉参数替换进官方 WeMM PyTorch FP32 CPU 模型，对 T40 的 5 个视觉用例（单图与图文联合）生成 final bf16_prefix 向量与 image_embeds；参考目录 `references/WeMM-Embedding-Omni-0.9B-mmproj/` 含 manifest 与 20 个只读 npz。4 对参考的 final 对官方参考余弦仅作信息记录（高精度对≈1.0；Q4_K_M 源量化偏差约 0.991–0.994，验收门限是对同源反量化参考 ≥0.995）。

## 真实引擎黑盒与证据采集

原生自动化测试（离线段不启动引擎；真实服务段需要私有 ANE 独占窗口）：

    ./build/wemm_vision_gguf_tests                                   # 纯映射/元数据单测；带 GHOSTANE_T44A_PROBE_* 时加载只读 mmproj 做 CPU FP32 投影对照
    ./build/wemm_vision_gguf_blackbox_tests ./build/ghost-ane-embed \
      tools/t44a_reference/references/WeMM-Embedding-Omni-0.9B-mmproj \
      tools/wemm_vision_reference/images /Volumes/外挂/cache/ghostane-t44a-cache/blackbox

外部证据采集（真实 ghost-ane-embed 进程 CLI/HTTP；缓存/日志/派生临时文件都在仓库外 work-dir；仅按精确 Popen PID terminate/kill，`try/finally` 清理）：

    HOME=/tmp/ghostane-t44a-home CFFIXED_USER_HOME=/tmp/ghostane-t44a-home TMPDIR=/tmp/ghostane-t44a-tmp \
    PYTHONDONTWRITEBYTECODE=1 /Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/t44a_reference/collect_evidence.py \
      --exe build/ghost-ane-embed \
      --vision-manifest /Volumes/外挂/cache/wemm-gguf-vision/manifest.json \
      --reference-dir tools/t44a_reference/references/WeMM-Embedding-Omni-0.9B-mmproj \
      --images-dir tools/wemm_vision_reference/images \
      --videos-dir tools/wemm_video_reference/videos \
      --t42-reference-dir tools/wemm_video_reference/references/WeMM-Embedding-Omni-0.9B-video \
      --work-dir /Volumes/外挂/cache/ghostane-t44a-cache/evidence \
      --out-dir docs/evidence --prefix t44a-wemm-gguf-vision
    /usr/bin/python3 -B tools/t44a_reference/render_evidence_md.py \
      --json docs/evidence/t44a-wemm-gguf-vision.json \
      --reference tools/t44a_reference/references/WeMM-Embedding-Omni-0.9B-mmproj/manifest.json \
      --out docs/evidence/t44a-wemm-gguf-vision.md

渲染脚本只读证据 JSON/参考 manifest，生成逐项写明输入、预期、实际结果的中文证据文档。
