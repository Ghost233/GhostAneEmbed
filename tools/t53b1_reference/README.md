# T53b1 WeMM MXFP4 与 MXFP8 导入：外部参考与证据工具

本目录只含外部参考/证据工具，不参与引擎构建或运行时。`ghost-ane-embed` 运行时为零 Python 原生 C++/Objective-C++，不链接 Python、MLX 或 AppleNeuralEngine.framework（私有 ANE 仅运行时 dlopen）。

## 参考环境与只读测试源

- MLX 参考环境（外部缓存）：`/Volumes/外挂/cache/t17-mlx-venv/bin/python`（mlx 0.33.0、numpy 2.5.5）。
- 官方只读 WeMM 源：`/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official`（tencent/WeMM-Embedding-Omni-0.9B @ 027287f57de3d701f73361bfd35a141c997ebd81；config.json SHA-256 10311c0e…6939，model.safetensors 31da1f39…93e34，tokenizer.json 40e444c7…daf0，config_sentence_transformers.json e6b3f196…7e87，脚本逐项校验）。
- 官方 PyTorch 参考环境（外部缓存）：`/Volumes/外挂/cache/wemm-ref-venv/bin/python`（torch 2.14.1、transformers 5.11.0、numpy 2.5.3）；离线运行，HF_HOME 指向可写缓存，PYTHONDONTWRITEBYTECODE=1 避免写入只读源目录。
- 测试用只读 WeMM MLX MXFP 源目录（不入库）：`/Volumes/外挂/cache/wemm-mlx-mxfp/<name>/`，文件 0444 / 目录 0555，每个目录含 config.json、config_sentence_transformers.json、model.safetensors、tokenizer.json。清单 manifest.json 的 sources 为正式 3 源：uniform-mxfp4-g32、uniform-mxfp8-g32、mixed-overrides。

### 生成只读源

    HOME=/tmp/ghostane-t53b1-home CFFIXED_USER_HOME=/tmp/ghostane-t53b1-home TMPDIR=/tmp/ghostane-t53b1-tmp \
    /Volumes/外挂/cache/t17-mlx-venv/bin/python -B tools/t53b1_reference/build_mlx_sources.py \
      --official-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
      --out-dir /Volumes/外挂/cache/wemm-mlx-mxfp

脚本只读官方 719 张量中的 320 个 model.language_model.* 文本主干逻辑张量，把 187 个可量化模块按规则用 mlx.core.quantize 直接量化（其余 1D norm/A_log/dt_bias 与 3D conv1d 保持官方 BF16）：

- uniform-mxfp4-g32（expected source_dtype mlx-mxfp4-g32）：全部 187 个模块 mx.quantize(x_bf16, group_size=32, bits=4, mode="mxfp4")，输出 U32 打包 weight（[rows, cols/8]，每 U32 8 个 E2M1 码）与 U8 scales（[rows, cols/32]，UE8M0 共享指数），无 biases；model.safetensors 507 张量。
- uniform-mxfp8-g32（mlx-mxfp8-g32）：全部 187 个模块 mx.quantize(..., group_size=32, bits=8, mode="mxfp8")，U32 weight（[rows, cols/4]，每 U32 4 个 E4M3 码）与 U8 scales（[rows, cols/32]），无 biases；507 张量。
- mixed-overrides（mlx-mxfp-mixed）：默认 mxfp4-g32；逐模块覆盖：embed_tokens=false、layer0 linear_attn.in_proj_a=false、layer3 self_attn.v_proj=false、layer23 self_attn.o_proj=false（保留 BF16，共 4 个高精度保留模块）；mxfp8 覆盖 layer0 linear_attn.in_proj_qkv、layer0 linear_attn.in_proj_b、layer1 mlp.gate_proj、layer3 self_attn.q_proj（4 个）；affine 覆盖 layer0 linear_attn.in_proj_z 8bit-g128、layer0 linear_attn.out_proj 4bit-g32、layer0 mlp.gate_proj 4bit-g64、layer0 mlp.down_proj 8bit-g128、layer3 self_attn.o_proj 4bit-g32、layer3 mlp.down_proj 8bit-g128、layer23 mlp.down_proj 4bit-g128（7 个）；显式 mxfp4 对象 layer0 mlp.up_proj、layer3 self_attn.k_proj；layer7 self_attn.q_proj=true（继承默认 mxfp4）。合计 183 量化模块（172 mxfp4 + 4 mxfp8 + 7 affine）+ 4 高精度保留；510 张量。
- config.json 保留官方架构并写入等值 quantization/quantization_config 别名；model.safetensors 头 __metadata__={"format":"mlx"}，只含文本主干张量；所有源由官方 BF16 权重直接量化，不是预升精度数据。
- 生成清单路径 /Volumes/外挂/cache/wemm-mlx-mxfp/manifest.json（SHA-256 95f59a5987baf98c3e012b8b246a2b6d646527fe47abaf12c42d2a0ddbf518aa，逐源文件字节数/SHA-256、量化配置、逐模块 mode/bits/group_size/形状/dtype、高精度权重清单）。

### 生成独立同源 CPU FP32 反量化参考

    HOME=/tmp/ghostane-t53b1-home CFFIXED_USER_HOME=/tmp/ghostane-t53b1-home TMPDIR=/tmp/ghostane-t53b1-tmp \
    HF_HOME=/Volumes/外挂/cache/hf-home PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    /Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/t53b1_reference/generate_reference.py \
      --official-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
      --sources-manifest /Volumes/外挂/cache/wemm-mlx-mxfp/manifest.json \
      --official-reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B \
      --out tools/t53b1_reference/references/WeMM-Embedding-Omni-0.9B/mlx_mxfp_cases.json

generate_reference.py 使用外部 PyTorch 参考环境（CPU FP32）与独立 numpy 解码，不复用引擎解码器：读取 safetensors 头并逐模块核对 U32 weight / U8 scales 形状、分组、无 biases 与 MXFP/affine 规则；MXFP4 按每字节低/高 nibble 解 OCP E2M1 全 16 码，MXFP8 按 E4M3FN 全 256 码（0x7F/0xFF NaN 拒绝），每 32 个连续输入列共享一个 UE8M0 尺度 2^(s-127)（s=0→2^-127，0xFF 拒绝），affine 覆盖按 T17 LSB-first 连续位流 q*scale+bias（BF16 scales/biases 精确扩展 FP32）；按 CPU FP32 乘积并检查有限性。随后在官方 WeMM PyTorch FP32 模型上替换全部量化文本权重，对 T19 三条输入（text-en-basic 7 tokens、text-zh-basic 11 tokens、text-mixed-short 24 tokens）运行官方前向与 bf16_prefix MRL 池化，输出 64/128/256/512/1024 五维同源参考向量；同时记录对官方高精度参考的余弦（mxfp4 最小 0.948078、mxfp8 0.997082、mixed 0.963198；仅对照，非门槛）。官方 FP32 基线自检对已存 T19 向量最小余弦约 1.000000。参考文件位于 tools/t53b1_reference/references/WeMM-Embedding-Omni-0.9B/mlx_mxfp_cases.json（SHA-256 ce26b99c894f43fa62280ad75ec402b3eddf62cb328f0fd549488579f5f526a0）。

### 单元夹具

复用 T18a 的 tests/fixtures/gemma_mlx_mxfp_reference.json（10 例：mxfp4/mxfp8 量化反量化、raw E2M1 全 16 码、raw E4M3 全 254 有限码、UE8M0 scale 字节 0/1/2/126/127/253/254）。新增纯 C++ 单测 tests/wemm_mlx_mxfp_source_tests.cpp 以 WemmWeightSource 经共享 gemma_mlx_decode_mxfp 逐值校验（1e-6），另测混合 mxfp4/mxfp8/affine/false 解码、错误分组/尺度 dtype/形状/意外 biases/global_scale/E8M0 0xFF/E4M3 NaN/overflow 拒绝，以及 source_dtype 在 5 维 IndexSignature 与私有 ANE FP16 cache key/index 的隔离；不启动引擎或 ANE。

### 采集真实进程证据（需先获私有 ANE 独占窗口）

    HOME=/tmp/ghostane-t53b1-home CFFIXED_USER_HOME=/tmp/ghostane-t53b1-home TMPDIR=/tmp/ghostane-t53b1-tmp \
    /usr/bin/python3 -B tools/t53b1_reference/collect_evidence.py \
      --exe build/ghost-ane-embed \
      --sources-manifest /Volumes/外挂/cache/wemm-mlx-mxfp/manifest.json \
      --reference tools/t53b1_reference/references/WeMM-Embedding-Omni-0.9B/mlx_mxfp_cases.json \
      --cache-dir /Volumes/外挂/cache/ghostane-t53b1-cache \
      --home-dir /tmp/ghostane-t53b1-home --tmp-dir /tmp/ghostane-t53b1-tmp \
      --out-dir docs/evidence --prefix t53b1-wemm-mxfp-import
    /usr/bin/python3 -B tools/t53b1_reference/render_evidence_md.py \
      --json docs/evidence/t53b1-wemm-mxfp-import.json \
      --out docs/evidence/t53b1-wemm-mxfp-import.md \
      --automation-json docs/evidence/t53b1-wemm-mxfp-import.automation.json

采集器只启动真实 ghost-ane-embed 进程并驱动 /health、/props、/v1/models、/v1/embeddings：逐源记录冷/热启动、cache miss/hit、96 个 FP16 blob、manifest/index 与配置逐模块 mode/bits/group_size 核对、3 输入 × 5 维同源参考逐项对照、显式 fp16 隔离、IOReg 私有 ANE pid 归属、只读源前后 inode/mode/bytes/mtime_ns/SHA-256 快照，以及 /tmp 派生副本拒绝日志（配置、逐模块覆盖、缺失/错形/错 dtype 张量、意外 biases/global_scale、E8M0 0xFF、E4M3 0x7F/0xFF、overflow、缺 tokenizer/model）。过程使用精确 PID terminate，绝不宽泛 pkill。automation JSON 记录纯单测与真实黑盒日志的实际退出码/计数，供证据 Markdown 引用。

### 原生自动化测试

    cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DGHOSTANE_WEMM_MLX_MXFP_SOURCES_MANIFEST=/Volumes/外挂/cache/wemm-mlx-mxfp/manifest.json
    cmake --build build --target wemm_mlx_source_tests wemm_mlx_mxfp_source_tests wemm_mlx_mxfp_blackbox_tests ghost-ane-embed -j 12
    ./build/wemm_mlx_source_tests
    ./build/wemm_mlx_mxfp_source_tests
    ./build/wemm_mlx_mxfp_blackbox_tests ./build/ghost-ane-embed \
      /Volumes/外挂/cache/wemm-mlx-mxfp/manifest.json \
      tools/t53b1_reference/references/WeMM-Embedding-Omni-0.9B/mlx_mxfp_cases.json

黑盒在 manifest 未配置/缺失时打印 SKIP 返回 77；--rejections-only 可在不占用 ANE 的条件下重放全部派生拒绝用例（非法配置在模型准备前被拒绝）。所有测试子进程 HOME/CFFIXED_USER_HOME/TMPDIR 隔离到 /tmp，源目录只读且前后快照一致。
