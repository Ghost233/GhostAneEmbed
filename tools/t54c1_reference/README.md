# T54c1 外部独立参考向量

本目录仅用于外部验收环境采集独立参考向量；原生引擎运行时零 Python 依赖。参考文件均在仓库外只读官方模型与 GGUF 源上生成，模型/权重通过参数传入，不写入引擎默认路径。

## 文件

- `generate_reference.py`：两种模式
  - `--mode official`：加载未修改的官方 `google/embeddinggemma-2` FP32 CPU `AutoProcessor + AutoModel`，计算 7 条视觉（T34 夹具）与 6 条音频（T36 夹具）用例的 768 维与 128/256/512/768 MRL 向量，并与仓库已有 T34/T36 官方参考逐项交叉核对。
  - `--mode gguf --gguf <read-only.gguf>`：脚本内独立解析 GGUF 容器并反量化文本权重（F32/F16/BF16/Q8_0；Q8_0 为每 32 元素 `float(fp16(d))*int8(qs)`）到 FP32，载入官方模型 `language_model`，保留官方官方 FP32 视觉/音频塔，得到同源 CPU FP32 反量化参考并记录与官方参考的余弦。
- `references/official_media_cases.json`：13 例 × 4 维官方 FP32 CPU 参考；与既有 `tools/gemma_vision_reference/.../vision_cases.json`、`tools/gemma_audio_reference/.../audio_cases.json` 交叉核对，最小 native cosine = 1.000000000。
- `references/gguf_media_cases_q8_0.json`：Q8_0 GGUF 同源 CPU FP32 反量化参考（源 SHA-256 `4e1661d3…5d833`，218 个 Q8_0 图权重张量）；与官方 768 维参考最小余弦 0.999890820。
- `render_evidence.py`：将真进程黑盒 `docs/evidence/t54c1-gemma-gguf-media.json` 渲染为逐项输入/预期/实际 Markdown。

## 采集命令（外部 venv + torchvision overlay）

```bash
export PYTHONPATH=/Volumes/外挂/cache/ghostane-t34-pydeps
PY=/Volumes/外挂/cache/gemma-ref-venv/bin/python
MODEL=/Volumes/外挂/cache/ghostane-t34-official
$PY tools/t54c1_reference/generate_reference.py --mode official --model-dir "$MODEL" \
  --out-dir tools/t54c1_reference/references
$PY tools/t54c1_reference/generate_reference.py --mode gguf \
  --gguf /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q8_0.gguf \
  --model-dir "$MODEL" --out-dir tools/t54c1_reference/references
```

运行时引擎不调用该 venv、不调用 ffmpeg、不链接私有 ANE framework。
