# T27 WeMM MLX affine 文本包：外部参考与证据工具

本目录只含外部参考/证据工具，不参与引擎构建或运行时。`ghost-ane-embed` 运行时为零 Python 原生 C++/Objective-C++，不链接 Python、MLX 或 AppleNeuralEngine 私有框架（私有 ANE 仅运行时 dlopen）。

## 参考环境与生成源

- MLX 参考环境（外部缓存）：`/Volumes/外挂/cache/t17-mlx-venv/bin/python`（mlx 0.33.0、numpy 2.5.5、safetensors 0.8.0）。
- 官方只读 WeMM 源：`/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official`（tencent/WeMM-Embedding-Omni-0.9B @ 027287f57de3d701f73361bfd35a141c997ebd81，config.json SHA-256 10311c0e…6939，model.safetensors 31da1f39…93e34）。
- 官方 PyTorch 参考环境（外部缓存）：`/Volumes/外挂/cache/wemm-ref-venv/bin/python`（torch 2.14.1、transformers 5.11.0、numpy 2.5.3）；离线运行，HF_HOME 指向可写缓存，PYTHONDONTWRITEBYTECODE=1 避免写入只读源目录。
- 测试用只读 WeMM MLX affine 源目录（不入库）：`/Volumes/外挂/cache/wemm-mlx-affine/<name>/`，文件 0444 / 目录 0555，每个目录含 config.json、config_sentence_transformers.json、model.safetensors、tokenizer.json。清单 manifest.json 的 `sources` 为正式 6 源（uniform 3/4/5/6/8bit-g64 + mixed-overrides）；`diagnostic_sources` 记录额外 2-bit 极端诊断源（仅记录 ANE FP16 数值边界，不纳入正式门限）。

### 生成只读源

    HOME=/tmp/ghostane-t27-home CFFIXED_USER_HOME=/tmp/ghostane-t27-home TMPDIR=/tmp/ghostane-t27-tmp \
    /Volumes/外挂/cache/t17-mlx-venv/bin/python -B tools/t27_reference/build_mlx_sources.py \
      --official-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
      --out-dir /Volumes/外挂/cache/wemm-mlx-affine

脚本只读官方 719 张量中的 320 个 `model.language_model.*` 文本主干张量（正式源 694 个输出张量：320 逻辑张量，量化模块拆为 U32 weight + BF16 scales/biases；mixed 183 量化 + 4 高精度）。`mixed-overrides` 默认 4bit-g64，逐模块覆盖：embed_tokens=false（保留 BF16）、layer0 in_proj_qkv 6bit-g32、in_proj_z 8bit-g128、in_proj_b 2bit-g128、in_proj_a=false、out_proj 5bit-g32、gate_proj 3bit-g32、up_proj 2bit-g32、down_proj 8bit-g128；layer1 gate_proj 6bit-g128；layer3 q_proj 4bit-g128、k_proj 2bit-g128、v_proj=false、o_proj 5bit-g32、down_proj 8bit-g128；layer7 q_proj=true；layer23 o_proj=false、down_proj 6bit-g128。`config.json` 保留官方架构并写入等值 quantization/quantization_config，`model.safetensors` 头 `__metadata__={"format":"mlx"}`。

### 生成同源 CPU FP32 反量化参考

    HOME=/tmp/ghostane-t27-home CFFIXED_USER_HOME=/tmp/ghostane-t27-home TMPDIR=/tmp/ghostane-t27-tmp \
    HF_HOME=/Volumes/外挂/cache/hf-home PYTHONDONTWRITEBYTECODE=1 \
    /Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/t27_reference/generate_reference.py \
      --official-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
      --sources-manifest /Volumes/外挂/cache/wemm-mlx-affine/manifest.json \
      --official-reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B \
      --out tools/t27_reference/references/WeMM-Embedding-Omni-0.9B/mlx_affine_cases.json

独立 numpy 读取 MLX safetensors 头并校验 U32 packed weight/BF16 scales/biases 的形状、dtype、分组；按 `q*scale+bias` 在 CPU FP32 反量化同一源（BF16 精确扩展 FP32），加载官方 WeMM PyTorch FP32 模型（`AutoModel`/`AutoProcessor`，local_files_only）并替换量化文本权重；对 3 条 T19 输入输出 64/128/256/512/1024 维 bf16_prefix MRL 参考向量，记录对 T19 官方高精度向量的对照余弦（非门槛）。参考文件位于 `tools/t27_reference/references/WeMM-Embedding-Omni-0.9B/mlx_affine_cases.json`。

### 采集真实进程证据

    HOME=/tmp/ghostane-t27-home CFFIXED_USER_HOME=/tmp/ghostane-t27-home TMPDIR=/tmp/ghostane-t27-tmp \
    /usr/bin/python3 -B tools/t27_reference/collect_evidence.py \
      --exe build/ghost-ane-embed \
      --sources-manifest /Volumes/外挂/cache/wemm-mlx-affine/manifest.json \
      --reference tools/t27_reference/references/WeMM-Embedding-Omni-0.9B/mlx_affine_cases.json \
      --cache-dir /Volumes/外挂/cache/ghostane-t27-evidence-cache \
      --home-dir /tmp/ghostane-t27-home --tmp-dir /tmp/ghostane-t27-tmp \
      --out-dir docs/evidence --prefix t27-wemm-mlx-text-pack
    /usr/bin/python3 -B tools/t27_reference/render_evidence_md.py \
      --json docs/evidence/t27-wemm-mlx-text-pack.json \
      --out docs/evidence/t27-wemm-mlx-text-pack.md

采集器只启动真实 `ghost-ane-embed` 进程并驱动 /health、/props、/v1/models、/v1/embeddings，逐源记录冷/热启动、cache miss/hit、manifest/index 与配置逐模块核对、同源参考逐项对照、显式 fp16 隔离、IOReg 私有 ANE pid 归属、只读源前后快照与派生拒绝副本（仅 /tmp，稀疏头/symlink）。过程使用精确 PID terminate，绝不宽泛 pkill。

### 原生自动化测试

    cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DGHOSTANE_WEMM_MLX_SOURCES_MANIFEST=/Volumes/外挂/cache/wemm-mlx-affine/manifest.json
    cmake --build build --target wemm_mlx_source_tests wemm_mlx_blackbox_tests ghost-ane-embed -j 8
    ./build/wemm_mlx_source_tests
    ./build/wemm_mlx_blackbox_tests ./build/ghost-ane-embed \
      /Volumes/外挂/cache/wemm-mlx-affine/manifest.json \
      tools/t27_reference/references/WeMM-Embedding-Omni-0.9B/mlx_affine_cases.json

黑盒在 manifest 未配置/缺失时打印 SKIP 返回 77；`--rejections-only` 可在不占用 ANE 的条件下重放全部派生拒绝用例（非法配置在模型准备前被拒绝）。所有测试子进程 HOME/CFFIXED_USER_HOME/TMPDIR 隔离到 /tmp，源目录只读且前后快照一致。
