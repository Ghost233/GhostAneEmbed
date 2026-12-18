# T17 MLX affine 导入：外部参考与证据采集工具

本目录只包含外部参考/证据工具，不参与引擎构建或运行时。`ghost-ane-embed` 运行时为零 Python 原生 C++/Objective-C++，不链接 Python 或 MLX。

## 参考环境与生成源

- MLX 参考环境（外部缓存）：`/Volumes/外挂/cache/t17-mlx-venv/bin/python`（`mlx==0.33.0`，`numpy==2.5.5`，`safetensors==0.8.0`）。
- 官方只读 EmbeddingGemma 2 源：`/Volumes/外挂/cache/gemma-official/google-embeddinggemma-2`（hash 校验见脚本）。
- 测试用只读 MLX affine 源目录（不入库）：`/Volumes/外挂/cache/gemma-mlx-affine/<name>/`，每个目录仅含 `config.json`、`model.safetensors`、`tokenizer.json`，权限只读（文件 0444 / 目录 0555）。
- 生成清单：`/Volumes/外挂/cache/gemma-mlx-affine/manifest.json`（逐源文件字节数/SHA-256、量化配置与逐模块 scales/biases/分组形状）。

### 生成 7 个真实 MLX affine 源目录

```bash
/Volumes/外挂/cache/t17-mlx-venv/bin/python -B tools/t17_reference/build_mlx_sources.py \
  --official-dir /Volumes/外挂/cache/gemma-official/google-embeddinggemma-2 \
  --out-dir /Volumes/外挂/cache/gemma-mlx-affine
```

- `uniform-2bit-g64`、`uniform-3bit-g64`、`uniform-4bit-g64`、`uniform-5bit-g64`、`uniform-6bit-g64`、`uniform-8bit-g64`：全部 219 个可量化文本主干模块分别以对应 bit 宽度、`group_size=64` 执行 `mlx.core.quantize(x_bf16, group_size=64, bits=bits, mode="affine")`，输出 `U32` 打包 `weight` + `BF16` `scales`/`biases`（与 mlx-community 真实 MLX EmbeddingGemma 2 源一致）；含文本嵌入表。
- `mixed-overrides`：默认 4-bit g64；逐模块覆盖包括 `embed_tokens: false`（保留 BF16 原始表）、`self_attn.v_proj`（layer 0）/`self_attn.o_proj`（layer 23）`false`、`true`（显式默认），以及 `group_size` 32/64/128 与 2/3/4/5/6/8-bit 的逐模块对象覆盖（如 `embedding_projection` 8-bit g128、`ple.per_layer_model_projection` 6-bit g32、`layers.0.self_attn.q_proj` 6-bit g32、`layers.0.self_attn.k_proj` 2-bit g128、`layers.0.self_attn.o_proj` 5-bit g32、`layers.0.mlp.down_proj` 8-bit g128、`layers.1.mlp.gate_proj` 3-bit g32、`layers.2.mlp.up_proj` 2-bit g32、`layers.5.self_attn.q_proj` 4-bit g128、`layers.5.self_attn.k_proj` 4-bit g64、`layers.23.mlp.down_proj` 6-bit g128）。
- `config.json` 保留官方架构并写入 `quantization` 与等值的 `quantization_config` 别名；`model.safetensors` 头 `__metadata__={"format":"mlx"}`，只包含 `language_model.*` 文本主干（T17 只交付文本主干；视觉/听觉塔不在本工单）。
- 由官方 BF16 权重直接量化，因此 `scales`/`biases` 为 BF16（真实 MLX 行为），不是预先升精度的假数据。

### 生成独立同源 CPU FP32 反量化参考向量

`generate_reference.py` 使用外部 PyTorch 参考环境（`/Volumes/外挂/cache/gemma-ref-venv/bin/python`，PyTorch 2.14.1 / transformers 5.22.2，CPU FP32）。它独立用 numpy 读取 MLX safetensors 头、逐模块校验 U32 packed weight 与 BF16 scales/biases 的形状/分组（每 `group_size` 个连续输入维度共享一个 scale/bias），再以 CPU FP32 `q * scale + bias` 反量化（BF16 精确扩展到 FP32）并替换官方 PyTorch 模型的量化文本权重，运行官方前向与 T03 的 9 条 raw 文本得到同源 CPU FP32 参考向量；同时记录与官方高精度参考的余弦作为对照（非门槛）。

```bash
HOME=/tmp/ghostane-t17-home CFFIXED_USER_HOME=/tmp/ghostane-t17-home TMPDIR=/tmp/ghostane-t17-tmp \
/Volumes/外挂/cache/gemma-ref-venv/bin/python -B tools/t17_reference/generate_reference.py \
  --official-dir /Volumes/外挂/cache/gemma-official/google-embeddinggemma-2 \
  --sources-manifest /Volumes/外挂/cache/gemma-mlx-affine/manifest.json \
  --official-reference tools/gemma_embedding_reference/references/google-embeddinggemma-2/cases.json \
  --out tools/t17_reference/references/google-embeddinggemma-2/mlx_affine_cases.json
```

产出参考向量位于 `references/google-embeddinggemma-2/mlx_affine_cases.json`（输入文本、token_ids、同源 CPU FP32 反量化参考向量、对官方参考余弦、逐源配置/哈希）。

### 生成 MLX 反量化单元夹具

`generate_unit_fixture.py` 用 MLX 对确定性随机权重执行 `mx.quantize` 与 `mx.dequantize`（先将 scales/biases 扩为 FP32 再反量化），输出 `tests/fixtures/gemma_mlx_affine_reference.json`：覆盖 2/3/4/5/6/8-bit × g32/64/128 的 18 个 F32 案例，外加 BF16 与 F16 scales/biases 案例；记录原始 U32/F32/BF16/F16 小端字节与期望 FP32 值。

```bash
/Volumes/外挂/cache/t17-mlx-venv/bin/python -B tools/t17_reference/generate_unit_fixture.py \
  --out tests/fixtures/gemma_mlx_affine_reference.json
```

### 采集真实服务证据

`collect_evidence.py` 仅用 Python 标准库驱动真实 `ghost-ane-embed` 进程，逐源记录冷转换/编译/加载、503 loading、9 原生 + 36 MRL 参考对照、溢出拒绝、热缓存命中与无重转换/编译、manifest 不变、冷热输出一致、独立 IOKit ANE 归属、只读源 inode/mtime/size/SHA-256 前后快照以及派生副本拒绝日志。

```bash
HOME=/tmp/ghostane-t17-home CFFIXED_USER_HOME=/tmp/ghostane-t17-home TMPDIR=/tmp/ghostane-t17-tmp \
python3 -B tools/t17_reference/collect_evidence.py \
  --exe build/ghost-ane-embed \
  --sources-manifest /Volumes/外挂/cache/gemma-mlx-affine/manifest.json \
  --reference tools/t17_reference/references/google-embeddinggemma-2/mlx_affine_cases.json \
  --cache-dir /Volumes/外挂/cache/t17-evidence-cache \
  --home-dir /tmp/ghostane-t17-home --tmp-dir /tmp/ghostane-t17-tmp \
  --out-dir docs/evidence --prefix t17-mlx-affine-import
```

证据报告见 `docs/evidence/t17-mlx-affine-import.md` 与 `.json`；Markdown 可由 `python3 -B tools/t17_reference/render_evidence_md.py --json docs/evidence/t17-mlx-affine-import.json --out docs/evidence/t17-mlx-affine-import.md` 重新渲染。快速拒绝重放：`./build/gemma_mlx_blackbox_tests ./build/ghost-ane-embed /Volumes/外挂/cache/gemma-mlx-affine/manifest.json tools/t17_reference/references/google-embeddinggemma-2/mlx_affine_cases.json --rejections-only`（完整运行仍会执行全部源与拒绝检查）。

### 原生自动化测试

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DGHOSTANE_GEMMA_MLX_SOURCES_MANIFEST=/Volumes/外挂/cache/gemma-mlx-affine/manifest.json
cmake --build build -j 8
./build/gemma_mlx_converter_tests
./build/gemma_mlx_blackbox_tests ./build/ghost-ane-embed \
  /Volumes/外挂/cache/gemma-mlx-affine/manifest.json \
  tools/t17_reference/references/google-embeddinggemma-2/mlx_affine_cases.json
```

黑盒测试在未配置 manifest（或文件不存在）时打印 SKIP 并返回 77。测试子进程将 HOME/CFFIXED_USER_HOME/TMPDIR 隔离到 `/tmp` 下临时目录，缓存写临时目录，所有源目录只读且测试前后快照一致。