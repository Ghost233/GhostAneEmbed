# T53b3 MLX 跨后端保真联验：外部校验与证据工具

本目录只含外部校验/证据工具，不参与引擎构建或运行时。`ghost-ane-embed` 运行时为零 Python 原生 C++/Objective-C++，不链接 Python、MLX 或 AppleNeuralEngine.framework（私有 ANE 仅运行时 dlopen）。Python 只用于外部源生成、同源参考生成、证据采集与契约审计。

## 1. 本工具做什么

对两套静态后端、六族已接通的 MLX 源逐源真实进程重放：

- EmbeddingGemma 2（Core ML ML Program，Core ML / ANE 主干）：
  - affine 7 源（uniform 2/3/4/5/6/8-bit g64 + mixed-overrides）
  - MXFP 3 源（uniform-mxfp4-g32、uniform-mxfp8-g32、mixed-overrides）
  - NVFP4 3 源（uniform-nvfp4-g16、uniform-nvfp4-g16-global-scale、mixed-overrides）
- WeMM-Embedding-Omni-0.9B（私有 ANE fp16 主干 + CPU FP32 辅助）：
  - affine formal 6 源（uniform 3/4/5/6/8-bit g64 + mixed-overrides）+ diagnostic 1 源（uniform-2bit-g64，仅诊断记录，不计入 formal 门限）
  - MXFP 3 源、NVFP4 3 源（同 Gemma 组合）

每个正式源执行：

1. 冷启动真实 `ghost-ane-embed` 进程，HTTP 观测 503 loading → 200 ready，读取公开 /health、/props、/v1/models、/v1/embeddings。
2. 独立从源 config.json + safetensors header 推导逐模块分组、尺度、实际档位与 4 维（Gemma）/5 维（WeMM）IndexSignature，再与引擎 manifest / conversion_report / 缓存 index / 元数据 / 日志逐项核对。
3. 与各模型自己的同源 CPU FP32 反量化参考（T17/T18a/T18b/T27/T53b1/T53b2 外部 PyTorch CPU 参考）逐输入逐维度比较：有限值、|L2 norm−1|≤0.005、同源余弦≥0.995、token 精确一致、返回字段与签名一致；官方高精度余弦仅对照记录。
4. 同缓存根热重启：验证 cache hit、转换/编译 calls=0、manifest/report/index 字节不变、冷热输出最大绝对差为 0。
5. 对 Gemma/WeMM NVFP4 mixed-overrides 代表源执行显式 `--ane-quant fp16`：验证 requested_quant 隔离、source_dtype 不变、原 original 条目字节不变、签名附加 requested_quant、输出逐值一致。
6. 混合覆盖源采集外部 IOKit `H1xANELoadBalancer` ANE 硬件归属；每源日志记录 Gemma compute plan / WeMM 96 个 ANE kernel 与设备分布。
7. 源目录前后逐文件 inode/mode/bytes/mtime_ns/SHA-256 快照，只读不变。
8. 重放六族派生拒绝套件（`--rejections-only`，不占 ANE）与纯单测/回归测试。

## 2. 文件

- `verify_checks.py`：纯函数契约校验库（不启动进程）：
  - 独立推导 Gemma 219 模块 / WeMM 187 模块的 MLX 量化规则、schemes、format、source_dtype、model_tensors；
  - 独立计算 IndexSignature preimage（Gemma 4 维、WeMM 5 维，含 source_dtype/requested_quant 契约）、weight-source 聚合指纹、Core ML source fingerprint/cache key、WeMM fp16 cache key/index 路径；
  - 审计 `conversion_report.json`（逐模块形状/dtype/scale_encoding/global_scale/biases/高精度模块/张量计数）与 WeMM fp16 manifest（逐模块 mode/bits/group_size/global_scale、scale_encoding、高精度模块、kernel 汇总、cache key 公式）；
  - 审计 Core ML cache manifest（源指纹、cache key、生成文件集）与单条 embedding 响应（有限、L2、余弦、token、档位字段、签名）。
- `test_verify_checks.py`：纯单测（TDD），覆盖规则推导、六族分类、签名与缓存公式（以历史只读证据为独立夹具）、审计正/负例与向量门限。运行：`/usr/bin/python3 -B tools/t53b3_reference/test_verify_checks.py`。
- `collect_evidence.py`：真实进程串行采集器（纯标准库）。只按精确 PID `terminate`/必要时 `kill` 自己的子进程，绝不宽泛 pkill。
- `render_evidence_md.py`：将证据 JSON 渲染为逐项输入/预期/实际 Markdown 报告。

## 3. 只读源与参考

全部已有只读 MLX 源位于 `/Volumes/外挂/cache/`（0444/0555，绝不修改）：

- Gemma：`gemma-mlx-affine`、`gemma-mlx-mxfp`、`gemma-mlx-nvfp4`
- WeMM：`wemm-mlx-affine`、`wemm-mlx-mxfp`、`wemm-mlx-nvfp4`

对应外部参考位于仓库 `tools/{t17,t18a,t18b,t27,t53b1,t53b2}_reference/references/`，生成命令见各自 README；本工具只读它们并记录 SHA-256，不重新生成参考。

## 4. 采集命令（须先获 lead 独占 ANE 窗口）

    export HOME=/tmp/ghostane-t53b3-home CFFIXED_USER_HOME=/tmp/ghostane-t53b3-home TMPDIR=/tmp/ghostane-t53b3-tmp
    mkdir -p $HOME $TMPDIR

    # 1) 纯单测与离线 preflight（不启动任何 ghost-ane-embed 进程）
    /usr/bin/python3 -B tools/t53b3_reference/test_verify_checks.py
    /usr/bin/python3 -B tools/t53b3_reference/collect_evidence.py \
      --exe build/ghost-ane-embed --out-dir docs/evidence --prefix t53b3-mlx-cross-backend-fidelity \
      --cache-dir /Volumes/外挂/cache/ghostane-t53b3-cache \
      --home-dir /tmp/ghostane-t53b3-home --tmp-dir /tmp/ghostane-t53b3-tmp --preflight-only

    # 2) 独占 ANE 窗口内真实重放（默认 --scope all：25 formal + 1 diagnostic）
    /usr/bin/python3 -B tools/t53b3_reference/collect_evidence.py \
      --exe build/ghost-ane-embed --out-dir docs/evidence --prefix t53b3-mlx-cross-backend-fidelity \
      --cache-dir /Volumes/外挂/cache/ghostane-t53b3-cache \
      --home-dir /tmp/ghostane-t53b3-home --tmp-dir /tmp/ghostane-t53b3-tmp

    # 3) 渲染报告
    /usr/bin/python3 -B tools/t53b3_reference/render_evidence_md.py \
      --json docs/evidence/t53b3-mlx-cross-backend-fidelity.json \
      --out docs/evidence/t53b3-mlx-cross-backend-fidelity.md

可选参数：

- `--scope core`：只跑 NVFP4 三变体 + affine/MXFP mixed-overrides（每后端 5 源，共 10 源）；`--scope mixed` 只跑 6 个 mixed-overrides；`--scope formal` 不含 diagnostic。
- `--only <key|suffix|name>`：只选匹配条目（可重复）。
- `--resume`：保留已完成的证据条目与缓存，接着跑未完成条目（同一 cache root 内已完成源缓存保留；未完成源仍冷启动校验）。
- `--skip-rejections` / `--skip-automation` / `--no-fp16-checks`：按窗口时长取舍；正式完整证据默认全部执行。

## 5. 缓存与隔离

- cache root：`/Volumes/外挂/cache/ghostane-t53b3-cache/`（脚本只清理其下 `gemma/` 与 `wemm/` 两个后端子目录）。
- Gemma：`cache_root/gemma/coreml/<cache_key>/`（同一后端共享根，逐源冷启动必须新建唯一 cache entry，热重启命中同一条目）。
- WeMM：`cache_root/wemm/wemm-ane-fp16/<cache_key>/` + `index-<sha256(identity)>.json`（同一后端共享根，逐源独立 key/index，96 个 `.fp16` kernel blob）。
- 采集器把 HOME/CFFIXED_USER_HOME/TMPDIR 隔离到指定 /tmp 目录，且不触碰源目录。

## 6. 证据输出

- `docs/evidence/t53b3-mlx-cross-backend-fidelity.json`：完整机器可读证据（环境/输入哈希、逐源输入/预期/实际/检查、冷/热向量指标与实际向量、manifest/report/index 审计、签名/缓存隔离汇总、拒绝与自动化日志结果）。
- `docs/evidence/t53b3-mlx-cross-backend-fidelity.md`：逐项输入、预期、实际与结论的可读报告。
- 同前缀派生产物：`.otool-L.txt`、`.ane-ioreg-H11ANEIn.txt`、每源 `.cold.log`/`.warm.log`、代表源 `.fp16.log`、Gemma 每源 `.manifest.json`/`.conversion-report.json`、WeMM 每源 `.cold.manifest.json`、混合源 `.ane-ioreg-during.txt`、拒绝套件 `.rejections.txt`、测试日志与 `.automation.json`。

## 7. 本次实测结果（2026-12-19 独占 ANE 窗口，基线 `02df96a`）

- 引擎 `build/ghost-ane-embed` SHA-256 `a9b8b2cfa4b677e3c9bc5e488f8ea413e8fdec6369233da48d9f22f91c4cec24`；25 formal 源（Gemma 13 + WeMM 12）+ WeMM affine 2-bit diagnostic，25/25 冷/热 PASS，765/765 冷向量与 765/765 热向量通过；同源余弦最小 Gemma 0.999392344 / WeMM 0.999798213；冷热最大绝对差 0.0。
- 请求缓存隔离：Gemma 13 条 + WeMM 12 条 cache key 全唯一；4 维/5 维 IndexSignature 按各自 preimage 独立重算一致且全唯一；2 个 mixed-overrides 代表源显式 `--ane-quant fp16` 隔离全部 PASS（输出与 original 差 0.0）。
- 拒绝套件 376 checks / 0 failures；纯单测/回归 734 checks / 0 failures；源只读不变 True；6 个 mixed 源 IOReg pid 归属 True。
- 完整证据：`docs/evidence/t53b3-mlx-cross-backend-fidelity.{md,json}` 及同前缀日志/manifest/index/IOReg/拒绝/单测文件；diagnostic `wemm-affine-uniform-2bit-g64` 14/15、最小同源余弦 0.994880400，不计入 formal。
