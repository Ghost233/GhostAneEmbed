# T26 WeMM GGUF 文本包：外部参考与证据工具

本目录只含外部参考/证据工具，不参与引擎构建或运行时。`ghost-ane-embed` 运行时为零 Python 原生 C++，不链接 Python/llama.cpp，仅运行时 dlopen 私有 ANE 框架。所有测试 GGUF 位于仓库外只读缓存 `/Volumes/外挂/cache/wemm-gguf/`，不入库。

## 输入源与只读测试 GGUF

- 官方只读 BF16 权重：`/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official`（tencent/WeMM-Embedding-Omni-0.9B @ 027287f57de3d701f73361bfd35a141c997ebd81）。
- 官方 GGUF 语言包（外部缓存，已 chmod 只读）：`official-Q6_K/language-Q6_K.gguf`（1,204,521,312 字节，SHA-256 `08171cda2db1d6f0d1a52d22ca527ad6f7b17b7ce5becec771fe4de3dafa1b9b`）、`official-Q8_0/language-Q8_0.gguf`（1,268,517,216 字节，SHA-256 `f37cbdb2a1f0b29364f41d606cce5ea73ae95db65caa948587821bab21023834`），来自 `tencent/WeMM-Embedding-Omni-0.9B-GGUF`。
- 生成的只读测试源（`generated/`，chmod 444）：
  - `language-BF16.gguf` / `language-F16.gguf`：`build_high_precision_sources.py` 从官方 BF16 safetensors 与官方 GGUF 的 qwen35/tokenizer 元数据模板生成（187 个 2D 权重/embedding 为 BF16 或 F16，133 个 aux/norm 为 F32；应用官方 llama.cpp qwen35 语义变换：RMSNorm 存 1+w、ssm_a=-exp(A_log)、gated ssm_norm 直通）。
  - `language-Q2_K.gguf` / `language-Q3_K_M.gguf` / `language-Q4_K_M.gguf` / `language-Q5_K_M.gguf`：本机既有外部工具 llama-quantize 从生成 BF16 包量化（llama.cpp 各档位混合布局：Q2_K 实际含 Q2_K+Q3_K+Q4_K+Q6_K，Q3_K_M 含 Q3_K+Q4_K+Q5_K+Q6_K，Q4_K_M 含 Q4_K+Q6_K，Q5_K_M 含 Q5_K+Q6_K）。
- 清单 `/Volumes/外挂/cache/wemm-gguf/manifest.json` 记录 8 个正式源（official-q6-k、generated-bf16、generated-f16、official-q8-0、generated-q2-k、generated-q3-k-m、generated-q4-k-m、generated-q5-k-m）及 expected_source_dtype。

生成高精度源：

    HOME=/tmp/ghostane-t26-home CFFIXED_USER_HOME=/tmp/ghostane-t26-home TMPDIR=/tmp/ghostane-t26-tmp \
    /Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/t26_reference/build_high_precision_sources.py \
      --official-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
      --template-gguf /Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf \
      --out-dir /Volumes/外挂/cache/wemm-gguf/generated --dtypes bf16 f16

    Q='/Users/ghost233/Library/Application Support/GhostModelDeck/engines/llama.cpp/v1.1.1/llama-quantize'
    F=/Volumes/外挂/cache/wemm-gguf/generated/language-BF16.gguf
    "$Q" "$F" /Volumes/外挂/cache/wemm-gguf/generated/language-Q2_K.gguf Q2_K 4
    "$Q" "$F" /Volumes/外挂/cache/wemm-gguf/generated/language-Q3_K_M.gguf Q3_K_M 4
    "$Q" "$F" /Volumes/外挂/cache/wemm-gguf/generated/language-Q4_K_M.gguf Q4_K_M 4
    "$Q" "$F" /Volumes/外挂/cache/wemm-gguf/generated/language-Q5_K_M.gguf Q5_K_M 4
    chmod 444 /Volumes/外挂/cache/wemm-gguf/generated/language-*.gguf

## 生成同源 CPU FP32 反量化参考

    HOME=/tmp/ghostane-t26-home CFFIXED_USER_HOME=/tmp/ghostane-t26-home TMPDIR=/tmp/ghostane-t26-tmp \
    HF_HOME=/Volumes/外挂/cache/hf-home PYTHONDONTWRITEBYTECODE=1 \
    /Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/t26_reference/generate_reference.py \
      --official-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
      --sources-manifest /Volumes/外挂/cache/wemm-gguf/manifest.json \
      --official-reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B \
      --out tools/t26_reference/references/WeMM-Embedding-Omni-0.9B/gguf_cases.json

脚本独立解析 GGUF v3 头/元数据/张量并校验 qwen35 + tokenizer 元数据；按每个张量实际 GGML 类型用 NumPy 解码 F32/F16/BF16/Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K（K 量化公式与 T16b 外部参考一致）；按 llama.cpp qwen35 语义变换还原 canonical 权重（RMSNorm v-1、ssm_a log(-v)、ssm_norm 直通）；将 320 个参数替换进官方 WeMM PyTorch FP32 CPU 模型，对 T19 三条官方输入输出 64/128/256/512/1024 维 bf16_prefix 参考向量，并记录对 T19 官方高精度向量的对照余弦（非门槛）。参考 JSON 记录各源 SHA-256、类型计数、变换计数、量化块统计与逐项向量。

## 采集真实进程证据

    HOME=/tmp/ghostane-t26-home CFFIXED_USER_HOME=/tmp/ghostane-t26-home TMPDIR=/tmp/ghostane-t26-tmp \
    /usr/bin/python3 -B tools/t26_reference/collect_evidence.py \
      --exe build/ghost-ane-embed \
      --sources-manifest /Volumes/外挂/cache/wemm-gguf/manifest.json \
      --reference tools/t26_reference/references/WeMM-Embedding-Omni-0.9B/gguf_cases.json \
      --cache-dir /Volumes/外挂/cache/ghostane-t26-cache \
      --home-dir /tmp/ghostane-t26-home --tmp-dir /tmp/ghostane-t26-tmp \
      --out-dir docs/evidence --prefix t26-wemm-gguf-text-pack
    /usr/bin/python3 -B tools/t26_reference/render_evidence_md.py \
      --json docs/evidence/t26-wemm-gguf-text-pack.json \
      --reference tools/t26_reference/references/WeMM-Embedding-Omni-0.9B/gguf_cases.json \
      --out docs/evidence/t26-wemm-gguf-text-pack.md

采集器仅以真实 `ghost-ane-embed` 进程的 CLI/HTTP 为入口，逐源清空独立缓存后冷启动（默认 `--ane-quant original`），验证 /health 503 loading→200 ok、/props 与 /v1/models（字段、缺失媒体 towers、5 维 GGUF IndexSignature）、3 输入×5 维 /v1/embeddings 同源参考余弦/有限值/L2/token/字段/签名；审计 manifest（320 映射、类型计数、source_kind/source_dtype、96 个 fp16 blob 尺寸与 cache key/config/weights SHA）、index 文件；热启动复用同一缓存，核对 cache hit、无 GGUF 重算 SHA、冷热逐值一致、manifest/index 字节不变；热负载 30 次混合维度请求期间外部线程 `ioreg -l -w0 -r -c H1xANELoadBalancer` 取证 `pid <server_pid>, ghost-ane-embed` 归属；源单文件 inode/mtime_ns/size/mode/SHA-256 前后一致；对 /tmp 稀疏派生非法输入运行真实 CLI `--pack-only` 拒绝取证并清理。所有子进程仅按精确 Popen PID terminate/kill，绝不宽泛 pkill；采集器自身为外部标准库 Python，运行时零 Python。

## 原生自动化测试

    cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DGHOSTANE_WEMM_GGUF_SOURCES_MANIFEST=/Volumes/外挂/cache/wemm-gguf/manifest.json
    cmake --build build --target ghost-ane-embed wemm_gguf_source_tests wemm_gguf_blackbox_tests -j 8
    ./build/wemm_gguf_source_tests
    GHOSTANE_T26_PROBE_GGUF=/Volumes/外挂/cache/wemm-gguf/official-Q6_K/language-Q6_K.gguf ./build/wemm_gguf_source_tests
    ./build/wemm_gguf_blackbox_tests ./build/ghost-ane-embed \
      /Volumes/外挂/cache/wemm-gguf/manifest.json \
      tools/t26_reference/references/WeMM-Embedding-Omni-0.9B/gguf_cases.json

`wemm_gguf_source_tests` 纯 C++ 不依赖模型/ANE；`wemm_gguf_blackbox_tests` 为真实进程验收，manifest/参考缺失打印 SKIP 返回 77，`--rejections-only` 仅重放 18 项派生拒绝（不进入 ANE）。
