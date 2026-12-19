# T53b2 WeMM NVFP4 导入：外部参考与证据工具

本目录只含外部参考/证据工具，不参与引擎构建或运行时。`ghost-ane-embed` 运行时为零 Python 原生 C++/Objective-C++，不链接 Python、MLX 或 AppleNeuralEngine.framework（私有 ANE 仅运行时 dlopen）。

## 参考环境与只读测试源

- MLX 参考环境（外部缓存）：`/Volumes/外挂/cache/t17-mlx-venv/bin/python`（mlx 0.33.0、numpy 2.5.5）。
- 官方只读 WeMM 源：`/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official`（tencent/WeMM-Embedding-Omni-0.9B @ 027287f57de3d701f73361bfd35a141c997ebd81；config.json SHA-256 10311c0e…6939，model.safetensors 31da1f39…93e34，tokenizer.json 40e444c7…daf0，config_sentence_transformers.json e6b3f196…7e87，脚本逐项校验）。
- 官方 PyTorch 参考环境（外部缓存）：`/Volumes/外挂/cache/wemm-ref-venv/bin/python`（torch 2.14.1、transformers 5.11.0、numpy 2.5.3）；离线运行，HF_HOME 指向可写缓存，PYTHONDONTWRITEBYTECODE=1 避免写入只读源目录。
- 测试用只读 WeMM MLX NVFP4 源目录（不入库）：`/Volumes/外挂/cache/wemm-mlx-nvfp4/<name>/`，文件 0444 / 目录 0555，每个目录含 config.json、config_sentence_transformers.json、model.safetensors、tokenizer.json。清单 manifest.json 的 sources 为正式 3 源：uniform-nvfp4-g16、uniform-nvfp4-g16-global-scale、mixed-overrides。

### 生成只读源

    HOME=/tmp/ghostane-t53b2-home CFFIXED_USER_HOME=/tmp/ghostane-t53b2-home TMPDIR=/tmp/ghostane-t53b2-tmp \
    /Volumes/外挂/cache/t17-mlx-venv/bin/python -B tools/t53b2_reference/build_mlx_sources.py \
      --official-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
      --out-dir /Volumes/外挂/cache/wemm-mlx-nvfp4

脚本只读官方 719 张量中的 320 个 model.language_model.* 文本主干逻辑张量，把 187 个可量化模块按规则用 mlx.core.quantize 直接量化（其余 1D norm/A_log/dt_bias、3D conv1d 与 false 覆盖模块保持官方 BF16）：

- uniform-nvfp4-g16（expected source_dtype mlx-nvfp4-g16）：全部 187 个模块 mx.quantize(x_bf16, group_size=16, bits=4, mode="nvfp4")，输出 U32 打包 weight（[rows, cols/8]，每 U32 8 个 FP4 E2M1 码）与 U8 scales（[rows, cols/16]，每 16 列一个 FP8 E4M3FN 分组尺度），无 biases、无 global_scale；model.safetensors 507 张量。
- uniform-nvfp4-g16-global-scale（mlx-nvfp4-g16）：全部 187 个模块计算 mlx-lm NVFP4 约定的标量 `gs = max|w|`（F32），以 `mx.quantize(x_bf16, group_size=16, bits=4, mode="nvfp4", global_scale=gs)` 量化，并保存 `<module>.global_scale` 标量 F32 张量；config.quantization 与别名写入 `"global_scale": true`；model.safetensors 694 张量。
- mixed-overrides（mlx-nvfp4-mixed）：默认 plain nvfp4-g16；逐模块覆盖：embed_tokens、layer0 linear_attn.in_proj_a、layer3 self_attn.v_proj、layer23 self_attn.o_proj 为 false（保留 BF16）；layer0 linear_attn.in_proj_b 与 layer3 self_attn.q_proj 为显式 nvfp4 且 `global_scale=true`；layer0 linear_attn.in_proj_qkv 与 layer1 mlp.gate_proj 为 mxfp8 g32 bits8；layer0 mlp.up_proj 与 layer3 self_attn.k_proj 为 mxfp4 g32 bits4；layer0 linear_attn.in_proj_z 8bit-g128、layer0 linear_attn.out_proj 4bit-g32、layer0 mlp.gate_proj 4bit-g64、layer0 mlp.down_proj 8bit-g128、layer3 self_attn.o_proj 4bit-g32、layer3 mlp.down_proj 8bit-g128、layer23 mlp.down_proj 4bit-g128 为 affine 覆盖；layer7 self_attn.q_proj=true（继承默认 plain nvfp4）。合计 183 量化模块（plain nvfp4 170 + nvfp4+global_scale 2 + mxfp8 2 + mxfp4 2 + affine 7）+ 4 高精度保留；model.safetensors 512 张量。
- config.json 保留官方架构并写入等值 quantization/quantization_config 别名；model.safetensors 头 `__metadata__={"format":"mlx"}`，只含文本主干张量；所有源由官方 BF16 权重直接量化，不是预升精度数据。
- 生成清单路径 /Volumes/外挂/cache/wemm-mlx-nvfp4/manifest.json（SHA-256 c7204d61d7cf28fa02ab240df5cf12993ace1a0066508efbdb1e40b5126faad0，逐源文件字节数/SHA-256、量化配置、逐模块 mode/bits/group_size/global_scale/形状/dtype、高精度权重清单）。

### 生成独立同源 CPU FP32 反量化参考

    HOME=/tmp/ghostane-t53b2-home CFFIXED_USER_HOME=/tmp/ghostane-t53b2-home TMPDIR=/tmp/ghostane-t53b2-tmp \
    HF_HOME=/Volumes/外挂/cache/hf-home PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    /Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/t53b2_reference/generate_reference.py \
      --official-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
      --sources-manifest /Volumes/外挂/cache/wemm-mlx-nvfp4/manifest.json \
      --official-reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B \
      --out tools/t53b2_reference/references/WeMM-Embedding-Omni-0.9B/mlx_nvfp4_cases.json

generate_reference.py 使用外部 PyTorch 参考环境（CPU FP32）与独立 numpy 解码，不复用引擎解码器：读取 safetensors 头并逐模块核对 U32 weight / U8 scales 形状、分组（weight packed cols 对应 cols*4/32、scales [rows, cols/16]）、无 biases，以及 global_scale 张量的存在性与 F32 标量形状/有限正值；NVFP4 按每字节低/高 nibble 解 OCP E2M1 全 16 码，每 16 个连续输入列共享一个 FP8 E4M3FN U8 尺度（0x7F/0xFF NaN 拒绝，兼含次正规/零/负号），可选 global_scale 按 `value = E2M1[code] * E4M3FN[scale] * global_scale/(448*6)`（与 MLX NVFP4 约定一致）；mxfp4/mxfp8 与 affine 覆盖按 T53b1 同口径解码，全部 CPU 乘积后检查有限性。随后在官方 WeMM PyTorch FP32 模型上替换全部量化文本权重，对 T19 三条输入（text-en-basic 7 tokens、text-zh-basic 11 tokens、text-mixed-short 24 tokens）运行官方前向与 bf16_prefix MRL 池化，输出 64/128/256/512/1024 五维同源参考向量；同时记录对官方高精度参考的余弦（uniform plain 0.960469、uniform global_scale 0.969067、mixed 0.968104；仅对照，非门槛）。官方 FP32 基线自检对已存 T19 向量最小余弦约 0.999999。参考文件位于 tools/t53b2_reference/references/WeMM-Embedding-Omni-0.9B/mlx_nvfp4_cases.json（SHA-256 3570a033602f37ba495d9633ef9977be5ec4a1d41b5662b1f4e468812ca85439）。

### 单元夹具

复用 T18b 的 tests/fixtures/gemma_mlx_nvfp4_reference.json（9 例：F32/BF16 gaussian nvfp4 与带 global_scale 量化反量化、raw E2M1 全 16 码（正/负 E4M3FN 尺度）、raw E4M3FN 全 254 有限 scale 码、带 global_scale=2.5 的 raw 全码）。新增纯 C++ 单测 tests/wemm_mlx_nvfp4_source_tests.cpp 以 WemmWeightSource 经共享 gemma_mlx_decode_nvfp4 逐值校验（相对误差 1e-6），另测混合 nvfp4(plain/global_scale)/mxfp4/mxfp8/affine/BF16 解码、错误 bits/group_size/scales dtype/形状/字节数/意外 biases/global_scale 缺失或多余/F16/非标量/0/负/NaN/inf、E4M3FN 0x7F/0xFF 组尺度 NaN 拒绝，以及 source_dtype 在 5 维 IndexSignature 与私有 ANE FP16 cache key/index 的隔离；不启动引擎或 ANE。解析层单测 tests/wemm_mlx_source_tests.cpp 新增 NVFP4 默认/global_scale 继承/opt-out/mixed/拒绝诊断覆盖。

### 采集真实进程证据（需先获私有 ANE 独占窗口）

    HOME=/tmp/ghostane-t53b2-home CFFIXED_USER_HOME=/tmp/ghostane-t53b2-home TMPDIR=/tmp/ghostane-t53b2-tmp \
    /usr/bin/python3 -B tools/t53b2_reference/collect_evidence.py \
      --exe build/ghost-ane-embed \
      --sources-manifest /Volumes/外挂/cache/wemm-mlx-nvfp4/manifest.json \
      --reference tools/t53b2_reference/references/WeMM-Embedding-Omni-0.9B/mlx_nvfp4_cases.json \
      --cache-dir /Volumes/外挂/cache/ghostane-t53b2-cache \
      --home-dir /tmp/ghostane-t53b2-home --tmp-dir /tmp/ghostane-t53b2-tmp \
      --out-dir docs/evidence --prefix t53b2-wemm-nvfp4-import
    /usr/bin/python3 -B tools/t53b2_reference/render_evidence_md.py \
      --json docs/evidence/t53b2-wemm-nvfp4-import.json \
      --out docs/evidence/t53b2-wemm-nvfp4-import.md \
      --automation-json docs/evidence/t53b2-wemm-nvfp4-import.automation.json

采集器只启动真实 ghost-ane-embed 进程并驱动 /health、/props、/v1/models、/v1/embeddings：逐源记录冷/热启动、cache miss/hit、96 个 FP16 blob、manifest/index 与配置逐模块 mode/bits/group_size/global_scale 核对、3 输入 × 5 维同源参考逐项对照、显式 fp16 隔离、IOReg 私有 ANE pid 归属、只读源前后 inode/mode/bytes/mtime_ns/SHA-256 快照，以及 /tmp 派生副本拒绝日志（NVFP4 配置、逐模块覆盖、缺失/错形/错 dtype 张量、意外 biases/global_scale、缺失/错形/非标量/非法值 global_scale、E4M3FN 0x7F/0xFF 组尺度、缺 tokenizer/model）。过程使用精确 PID terminate/kill，绝不宽泛 pkill。automation JSON 记录纯单测与真实黑盒日志的实际退出码/计数，供证据 Markdown 引用。

### 原生自动化测试

    cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DGHOSTANE_WEMM_MLX_NVFP4_SOURCES_MANIFEST=/Volumes/外挂/cache/wemm-mlx-nvfp4/manifest.json
    cmake --build build --target wemm_mlx_source_tests wemm_mlx_mxfp_source_tests wemm_mlx_nvfp4_source_tests wemm_mlx_nvfp4_blackbox_tests ghost-ane-embed -j 12
    ./build/wemm_mlx_source_tests
    ./build/wemm_mlx_mxfp_source_tests
    ./build/wemm_mlx_nvfp4_source_tests
    ./build/wemm_mlx_nvfp4_blackbox_tests ./build/ghost-ane-embed \
      /Volumes/外挂/cache/wemm-mlx-nvfp4/manifest.json \
      tools/t53b2_reference/references/WeMM-Embedding-Omni-0.9B/mlx_nvfp4_cases.json

黑盒在 manifest 未配置/缺失时打印 SKIP 返回 77；`--rejections-only` 可在不占用 ANE 的条件下重放全部派生拒绝用例（非法配置/载荷在模型准备前被拒绝）。所有测试子进程 HOME/CFFIXED_USER_HOME/TMPDIR 隔离到 /tmp，源目录只读且前后快照一致；所有临时引擎子进程仅按精确 PID SIGTERM/必要时 SIGKILL。
