# 参考向量产物

本目录保存由 `wemm_reference run` 从官方 WeMM-Embedding-Omni 0.9B checkpoint
生成的分层参考与最终向量。每个子目录必须同时包含 `manifest.json`、
`report.md`、逐样本 `.npz` 与 `vectors.npz`。

- 参考只来自真实官方权重；缺失权重时工具明确失败，不使用随机或合成权重。
- `manifest.json` 固定模型 revision、逐文件 sha256、profile 与运行时版本，
  用于判断产物能否重放。
- 修改工具数值路径后必须重新生成并复核参考，不得手工编辑向量。

## 当前产物来源

`WeMM-Embedding-Omni-0.9B/` 由官方 Hugging Face 仓库
`tencent/WeMM-Embedding-Omni-0.9B` 的 `027287f57de3d701f73361bfd35a141c997ebd81`
revision 生成。官方权重文件 `model.safetensors` 约 1.92 GB，未纳入仓库；
其 sha256（`31da1f39…3e34`）与其余配置文件哈希记录在
`manifest.json` 的 `model.files` 中。重放前请按相同 revision 取回官方
checkpoint 并核对哈希。
