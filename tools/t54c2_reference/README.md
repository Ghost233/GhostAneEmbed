# T54c2 Gemma MLX 多塔导入外部验收工具

这些脚本属于外部独立采集与对照环境，不参与引擎构建或运行：`ghost-ane-embed` 运行路径零 Python/无子进程依赖。大型只读 MLX 源、同源参考 JSON 与缓存都放在仓库外。

## 1. 构建只读多塔 MLX 源

`build_mlx_multitower_sources.py` 使用 MLX Python 环境读取官方只读 `google/embeddinggemma-2` 权重，按各组配置用 `mlx.core.quantize(mode='affine')` 生成只读的 `config.json + model.safetensors + tokenizer.json` 目录：

- `all-affine-4bit-g64`：语言 219 + 视觉 114 + 音频 135 个可量化模块全部 4-bit group_size=64；
- `per-tower-mixed`：语言 4-bit g64；视觉显式逐模块覆盖为 8-bit g32；音频显式逐模块覆盖为 4-bit g128；
- `media-high-precision`：仅语言塔按 MLX 默认量化；视觉/音频保持 BF16 高精度（验证从实际张量类型解析）；
- `vision-only-mlx` / `audio-only-mlx`：缺一整个媒体塔；
- `partial-vision-mlx` / `partial-audio-mlx`：移除一个规范张量（缺项拒绝）；
- `corrupt-vision-scales-mlx`：视觉 affine scales 首元素为 BF16 NaN（损坏权重拒绝）；
- `mismatch-override-mlx`：config 把存储为 U32/scales/biases 的视觉模块标为 false（配置/权重错配拒绝）。

```bash
<mlx-venv>/bin/python tools/t54c2_reference/build_mlx_multitower_sources.py \
  --official-dir <readonly-google-embeddinggemma-2> --out-dir <external-readonly-dir>
```

源目录按脚本设置为 `chmod 555/444`，不写入仓库。

## 2. 生成同源 CPU FP32 反量化参考

`generate_reference.py` 在独立的 PyTorch/transformers 环境加载官方模型为 CPU FP32，并把每个 MLX affine 量化权重替换为同源 CPU FP32 反量化值（`q * scale + bias`）；高精度 BF16 媒体塔与官方权重一致。脚本用官方 AutoProcessor + AutoModel 生成图文/音文 768d 与 MRL 128/256/512/768 参考向量。

```bash
PYTHONPATH=<torchvision-overlay> <ref-venv>/bin/python tools/t54c2_reference/generate_reference.py \
  --official-dir <readonly-google-embeddinggemma-2> --processor-dir <readonly-processor-configs> \
  --images-dir tools/gemma_vision_reference/images --audio-dir tools/gemma_audio_reference/audio \
  --source <external-source-1> --source <external-source-2> --source <external-source-3> \
  --out-dir <external-reference-dir>
```

## 3. 真实引擎进程证据采集

`collect_evidence.py` 只通过真实 `ghost-ane-embed` 的 CLI/HTTP 工作：正例冷/热启动、图文/音文与 MRL 参考余弦、转换/编译缓存复用、配置变体同缓存失效、显式配套媒体包、缺塔 501 与恢复、partial/corrupt/mismatch 拒绝、只读源快照、ANE ioreg 采样。子进程只按精确 PID SIGTERM（超时才 kill 同一 PID）。

```bash
<ref-venv>/bin/python tools/t54c2_reference/collect_evidence.py \
  --exe build/ghost-ane-embed --sources-dir <external-readonly-dir> --references-dir <external-reference-dir> \
  --official-companion-media-dir <readonly-companion-media-dir> --text-only-mlx-source <readonly-text-only-mlx-dir> \
  --work-root <external-work-dir> --evidence-dir docs/evidence \
  --home /tmp/ghostane-t54c2-home --tmpdir /tmp/ghostane-t54c2-tmp
```

采集前需按团队 ANE 排程取得 lead 的独占窗口批复；`HOME/CFFIXED_USER_HOME/TMPDIR` 由采集器注入真实服务子进程。
