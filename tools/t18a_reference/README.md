# T18a MLX MXFP 导入：外部参考与证据采集工具

本目录只包含外部参考/证据工具，不参与引擎构建或运行时。`ghost-ane-embed` 运行时为零 Python 原生 C++/Objective-C++，不链接 Python、MLX 或私有 AppleNeuralEngine.framework。

## 参考环境与生成源

- MLX 参考环境（外部缓存）：`/Volumes/外挂/cache/t17-mlx-venv/bin/python`（`mlx==0.33.0`，`numpy==2.5.5`）。
- 官方只读 EmbeddingGemma 2 源：`/Volumes/外挂/cache/gemma-official/google-embeddinggemma-2`（hash 校验见脚本）。
- 测试用只读 MLX MXFP 源目录（不入库）：`/Volumes/外挂/cache/gemma-mlx-mxfp/<name>/`，每个目录仅含 `config.json`、`model.safetensors`、`tokenizer.json`，权限只读（文件 0444 / 目录 0555）。
- 生成清单：`/Volumes/外挂/cache/gemma-mlx-mxfp/manifest.json`（逐源文件字节数/SHA-256、量化配置、逐模块 weight/scales 形状/dtype、schemes 与高精度保留权重）。

### 生成 3 个真实 MLX MXFP 源目录

```bash
HOME=/tmp/ghostane-t18a-home CFFIXED_USER_HOME=/tmp/ghostane-t18a-home TMPDIR=/tmp/ghostane-t18a-tmp \
/Volumes/外挂/cache/t17-mlx-venv/bin/python -B tools/t18a_reference/build_mlx_sources.py \
  --official-dir /Volumes/外挂/cache/gemma-official/google-embeddinggemma-2 \
  --out-dir /Volumes/外挂/cache/gemma-mlx-mxfp
```

- `uniform-mxfp4-g32`（source_dtype `mlx-mxfp4-g32`）：全部 219 个可量化文本主干模块以 `mlx.core.quantize(x_bf16, group_size=32, bits=4, mode="mxfp4")` 量化，输出 `U32` 打包 `weight`（形状 `[rows, cols/8]`，每 U32 8 个 E2M1 码）与 `U8` `scales`（形状 `[rows, cols/32]`，UE8M0 有偏指数），无 `biases`。
- `uniform-mxfp8-g32`（`mlx-mxfp8-g32`）：全部 219 个模块以 `mx.quantize(..., group_size=32, bits=8, mode="mxfp8")` 量化，输出 `U32` `weight`（`[rows, cols/4]`，每 U32 4 个 E4M3 码）与 `U8` `scales`（`[rows, cols/32]`），无 `biases`。
- `mixed-overrides`（`mlx-mxfp-mixed`）：默认 `mxfp4` g32 bits4；逐模块覆盖：`embed_tokens`、`layers.0.self_attn.v_proj`、`layers.23.self_attn.o_proj` 为 `false`（保留 BF16 高精度权重，共 3 个禁用模块）；`layers.2.mlp.up_proj` 为 `true`（显式默认）；`layers.0.self_attn.q_proj`/`layers.5.self_attn.k_proj` 为显式 `mxfp4` 对象；`embedding_projection`、`layers.0.self_attn.k_proj`、`layers.1.mlp.gate_proj`、`layers.7.self_attn.q_proj` 为 `mxfp8` g32 bits8；`ple.per_layer_model_projection` 为 affine 6-bit g64、`layers.0.self_attn.o_proj` affine 4-bit g32、`layers.0.mlp.down_proj` affine 8-bit g128、`layers.5.self_attn.q_proj` affine 4-bit g64、`layers.23.mlp.down_proj` affine 4-bit g128。合计 216 个量化模块（207 mxfp4 + 4 mxfp8 + 5 affine），`model_tensors=634`。
- `config.json` 保留官方架构并写入 `quantization` 与等值 `quantization_config` 别名；`model.safetensors` 头 `__metadata__={"format":"mlx"}`，仅包含 `language_model.*` 文本主干。所有源由官方 BF16 权重直接量化，不是预先升精度的假数据。

### 生成独立同源 CPU FP32 反量化参考向量

`generate_reference.py` 使用外部 PyTorch 参考环境（`/Volumes/外挂/cache/gemma-ref-venv/bin/python`，PyTorch 2.14.1 / transformers 5.22.2，CPU FP32）。它独立用 numpy 读取 safetensors 头，逐模块校验 U32 packed weight/[rows, cols*bits/32]、U8 scales/[rows, cols/32]、无 biases（mxfp4/mxfp8）或 affine 覆盖的 scales/biases，并以 CPU FP32 按 OCP E2M1/E4M3 × `2^(UE8M0-127)`（每 32 列共享一个 U8 scale；E8M0 byte 0 → 2^-127，与 MLX CPU/fp8.h 语义一致）反量化，affine 覆盖用 `q*scale+bias`（BF16/F32 精确扩展为 FP32）。随后替换官方 PyTorch 模型的量化文本权重，运行官方前向与 T03 的 9 条 raw 文本得到同源 CPU FP32 参考向量；同时记录对官方高精度参考的余弦作为对照（非门槛）。

```bash
HOME=/tmp/ghostane-t18a-home CFFIXED_USER_HOME=/tmp/ghostane-t18a-home TMPDIR=/tmp/ghostane-t18a-tmp \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /Volumes/外挂/cache/gemma-ref-venv/bin/python -B tools/t18a_reference/generate_reference.py \
  --official-dir /Volumes/外挂/cache/gemma-official/google-embeddinggemma-2 \
  --sources-manifest /Volumes/外挂/cache/gemma-mlx-mxfp/manifest.json \
  --official-reference tools/gemma_embedding_reference/references/google-embeddinggemma-2/cases.json \
  --out tools/t18a_reference/references/google-embeddinggemma-2/mlx_mxfp_cases.json
```

### 生成 MLX MXFP 反量化单元夹具

`generate_unit_fixture.py` 生成 `tests/fixtures/gemma_mlx_mxfp_reference.json`：10 例，覆盖 mxfp4/mxfp8 的 `mx.quantize`+`mx.dequantize`（F32/BF16 源、全零/常规组）、raw E2M1 全 16 码、raw E4M3 全 254 个有限码，以及 mxfp4/mxfp8 的 E8M0 scale 表（字节 0/1/2/126/127/253/254）。反量化期望使用 `mx.dequantize(..., dtype=mx.float32, stream=mx.cpu)`，以确定性覆盖 OCP 语义（E8M0 byte 0 = 2^-127；MLX GPU 对 byte 0 的 dequantize 快速路径返回 0，不用于夹具）。E8M0 0xFF 与 E4M3 0x7F/0xFF 为非法 NaN 编码，不进入正例，由单元拒绝用例与真实 CLI 派生副本验证。

```bash
HOME=/tmp/ghostane-t18a-home CFFIXED_USER_HOME=/tmp/ghostane-t18a-home TMPDIR=/tmp/ghostane-t18a-tmp \
/Volumes/外挂/cache/t17-mlx-venv/bin/python -B tools/t18a_reference/generate_unit_fixture.py \
  --out tests/fixtures/gemma_mlx_mxfp_reference.json
```

### 采集真实服务证据

`collect_evidence.py` 仅用 Python 标准库驱动真实 `ghost-ane-embed` 进程，逐源记录冷转换/编译/加载、503 loading、9 原生 + 36 MRL 参考对照、超长拒绝、热缓存命中与无重转换/编译、manifest 不变、冷热输出一致、独立 IOKit ANE 归属、只读源 inode/mtime/size/SHA-256 前后快照以及派生副本拒绝日志（配置校验、逐模块覆盖、缺张量/错分组/错 dtype/意外 biases、E8M0 0xFF、E4M3 0x7F、overflow、nvfp4 留给 T18b）。

```bash
HOME=/tmp/ghostane-t18a-home CFFIXED_USER_HOME=/tmp/ghostane-t18a-home TMPDIR=/tmp/ghostane-t18a-tmp \
python3 -B tools/t18a_reference/collect_evidence.py \
  --exe build/ghost-ane-embed \
  --sources-manifest /Volumes/外挂/cache/gemma-mlx-mxfp/manifest.json \
  --reference tools/t18a_reference/references/google-embeddinggemma-2/mlx_mxfp_cases.json \
  --cache-dir /Volumes/外挂/cache/t18a-evidence-cache \
  --home-dir /tmp/ghostane-t18a-home --tmp-dir /tmp/ghostane-t18a-tmp \
  --out-dir docs/evidence --prefix t18a-mlx-mxfp-import
```

证据报告见 `docs/evidence/t18a-mlx-mxfp-import.md` 与 `.json`；Markdown 可由 `python3 -B tools/t18a_reference/render_evidence_md.py --json docs/evidence/t18a-mlx-mxfp-import.json --out docs/evidence/t18a-mlx-mxfp-import.md` 重新渲染。快速拒绝重放：`./build/gemma_mlx_mxfp_blackbox_tests ./build/ghost-ane-embed /Volumes/外挂/cache/gemma-mlx-mxfp/manifest.json tools/t18a_reference/references/google-embeddinggemma-2/mlx_mxfp_cases.json --rejections-only`。

### 原生自动化测试

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DGHOSTANE_GEMMA_MLX_MXFP_SOURCES_MANIFEST=/Volumes/外挂/cache/gemma-mlx-mxfp/manifest.json
cmake --build build -j 12
./build/gemma_mlx_converter_tests
./build/gemma_mlx_mxfp_blackbox_tests ./build/ghost-ane-embed \
  /Volumes/外挂/cache/gemma-mlx-mxfp/manifest.json \
  tools/t18a_reference/references/google-embeddinggemma-2/mlx_mxfp_cases.json
```

黑盒测试在未配置 manifest（或文件不存在）时打印 SKIP 并返回 77。测试子进程将 HOME/CFFIXED_USER_HOME/TMPDIR 隔离到 `/tmp` 下临时目录，缓存写临时目录，所有源目录只读且测试前后快照一致。
