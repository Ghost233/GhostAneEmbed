# WeMM 参考向量验收工具

从官方 `tencent/WeMM-Embedding-Omni-0.9B` checkpoint 建立独立的 FP32 参考对照，
保存可重放输入、版本、分词/递推/池化分层参考与最终向量。它是验收工具，不是服务，
也不进入引擎运行时。

## 覆盖范围

- 文本塔：分词（input_ids / attention_mask / position_ids）、token embedding、
  24 层递推（每层输入、mixer 输出、层输出）、最终 RMSNorm、末位 `<embedding>`
  标记的池化。
- 原生维度 1024 与 MRL 维度 64/128/256/512/1024。
- 官方 checkpoint 声明的归一化协议 `bf16_prefix`：先按原生维度取前缀并转
  bfloat16，再切 MRL 维度，最后在 bfloat16 中做 L2 归一化。因此参考向量的单位范数
  只在 bf16 精度内成立（实测偏差约 2e-3，工具用 5e-3 容差显式判定）。
- 图文/音视频样本属于多模态扩展，不在本工具当前范围。

## 依赖与准备

官方 checkpoint 目录需包含 `config.json`、tokenizer、remote code 与
`model.safetensors`。工具不下载权重，也不修改 checkpoint。参考环境：

```bash
python3.12 -m venv .venv
.venv/bin/pip install torch transformers==5.11.0 numpy qwen-vl-utils requests pillow
```

`transformers==5.11.0` 是 checkpoint 的 processor 自身校验的版本。
如果 `~/.cache/huggingface` 不可写（受限沙箱、只读 home 等），把 `HF_HOME`
指向可写目录，remote code 的模块缓存会写在那里：

```bash
export HF_HOME=/path/to/writable/hf-home
```

## 用法

```bash
export WEMM_MODEL_DIR=/path/to/WeMM-Embedding-Omni-0.9B
PYTHONPATH=tools/wemm_reference .venv/bin/python -m wemm_reference run \
  --model-dir "$WEMM_MODEL_DIR" \
  --cases tools/wemm_reference/cases/text-minimal.json \
  --out tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B \
  --model-id tencent/WeMM-Embedding-Omni-0.9B \
  --revision 027287f57de3d701f73361bfd35a141c997ebd81
```

`run` 默认以 `float32` 在 CPU 上加载（bf16 权重到 fp32 是无损升位），逐样本执行：

- 官方 processor 分词；
- 官方模型前向，并在 hook 中记录分层隐藏状态；
- 独立实现的 MRL 池化（`wemm_reference.mrl`），再与官方 `model(**inputs, dimension=d)`
  输出做余弦对照；
- 有限值、单位范数、原生维度、MRL 前缀一致性检查。

其他命令：

```bash
# 离线复核已保存的参考集（不加载模型）
PYTHONPATH=tools/wemm_reference .venv/bin/python -m wemm_reference check \
  --reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B

# 将候选实现的向量与参考集比较
PYTHONPATH=tools/wemm_reference .venv/bin/python -m wemm_reference compare \
  --reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B \
  --candidate candidate.json --profile fp32
```

候选文件格式：

```json
{"results": [{"case": "text-en-basic", "dimension": 1024, "embedding": [0.1, 0.2]}]}
```

`--profile` 对应项目精度口径：`fp32` 0.9999，`fp16` 0.999，
`w8a16`/`w8a8` 0.995，`w4a16` 0.995（对同源 CPU FP32 反量化参考）。

## 产物

```
<out>/
  manifest.json      # 模型 id/revision、逐文件 sha256、profile、运行时版本、样本 sha256
  <case>.npz         # 分层 checkpoint（见 checkpoints.py 的声明顺序）
  vectors.npz        # 最终向量，key 为 <case>__<dimension>
  vectors.json       # case -> dimension -> key 索引
  report.md          # 逐项输入、预期、实际结果
```

`manifest.json` 不含权重字节，重放时需用相同 sha256 的 checkpoint 目录。
`report.md` 与 `.npz` 一起构成可复现证据；随机或合成权重不会被当作参考。

## 测试

```bash
cd tools/wemm_reference
PYTHONPATH=. python -m unittest discover -s tests -v
```

集成测试仅当 `WEMM_MODEL_DIR` 指向完整官方 checkpoint 时运行，否则显式跳过。
