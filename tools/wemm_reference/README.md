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

## 长序列分块状态连续性（T21）

这条验收路径把 WeMM 0.9B CPU FP32 参考前向延伸到长序列：引擎以显式 token id
逐块执行，跨块携带 18 层 GDN 的因果 conv1d 历史与 FP32 递推矩阵、绝对位置
RoPE 偏移和 6 层全注意力 KV 缓存；官方参考仍由外部 Python 环境独立采集。

```bash
# 1. 生成可复现的显式 token 输入（64/512/2048/8192/32768）
PYTHONPATH=tools/wemm_reference .venv/bin/python -m wemm_reference chunk-cases \
  --out tools/wemm_reference/cases/long-sequence.json

# 2. 外部官方 PyTorch FP32 整段前向参考：末位池化向量 + 块边界 final-norm hidden
PYTHONPATH=tools/wemm_reference .venv/bin/python -m wemm_reference chunk-reference \
  --model-dir /path/to/WeMM-Embedding-Omni-0.9B \
  --cases tools/wemm_reference/cases/long-sequence.json \
  --chunk-sizes 7,64,333,512,1000,3000 \
  --probe-plan '64:7,64,333,1000;512:7,64,333,1000;2048:7,64,333,1000,512,3000;8192:512,3000;32768:512,3000' \
  --out tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B-long-state

# 3. 真实引擎 CLI：整段前向 vs 多分块调度，输出 JSON 报告
./build/ghost-ane-embed -m /path/to/WeMM-Embedding-Omni-0.9B \
  --chunk-state-check tools/wemm_reference/cases/long-sequence.json \
  --chunk-sizes 512,3000 \
  --chunk-reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B-long-state \
  --self-check-output /tmp/t21-long.json

# 4. 外部独立复核每项调度向量与块边界覆盖
PYTHONPATH=tools/wemm_reference .venv/bin/python -m wemm_reference chunk-compare \
  --reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B-long-state \
  --candidate /tmp/t21-long.json --profile fp32
```

`--probe-plan` 为每个长度指定需要官方块边界 hidden 的块大小，使参考证据保持紧凑；
同一 cases 文件也可截取短长度子集（例如 `chunk-cases --lengths 64,512,2048`）以增加
非对齐/奇数块大小调度。引擎运行时不需要 Python，也不读取 Python 虚拟环境。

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
