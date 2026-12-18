# 解耦权重源与 ANE 执行量化档位并通过重打包缓存执行

Apple Neural Engine 不原生执行 GGUF 分块量化（如 `Q4_K_M`、`Q6_K`）或 MLX packed 量化算子。为兼顾广泛的模型文件兼容与最高 ANE 推理效率，GhostAneEmbed 将磁盘上的**权重源**（`safetensors`、`GGUF`、`MLX`、`.mlpackage`）与硬件上的**ANE 执行量化档位**（`FP16`、`W8A16`、`W8A8`、`W4A16`）解耦：`AneClientBackend` 在首次加载或导入时于 CPU 解包并重打包到本地 ANE 缓存，避免每次请求重复转换源文件；`CoreMLBackend` 自动调用配套转换器生成模型包或复用兼容包，用户无需自行安装 Python。

## Considered Options

- **仅接受 BF16 `safetensors`**：实现最简单，但无法直接复用社区与本地已有的 GGUF、MLX 权重文件。
- **运行时逐请求在 CPU 反量化再送入 ANE**：省去本地重打包缓存，但会引入显著 CPU 开销与内存带宽浪费，违背最高效率目标。

## Consequences

- `--ane-quant original` 为默认值，尽量保留各张量表达的源数值，允许必要的反量化、布局转换和编译，不主动二次量化。显式选择 `auto` 时，可在精度验证合格的档位中按实测性能选择。指定 `fp16`、`w8a16`、`w8a8` 或 `w4a16` 时按指定档位准备，不支持则明确报错。所有模式均保持源文件只读，并独立优化 ANE、CPU 与 GPU 的分工。
- 词表 `embed_tokens` 恒采用 CPU `mmap` 查表，WeMM 的 GDN 递推状态恒保持 CPU `FP32`。
- 权重源指纹与实际采用的 ANE 执行量化档位纳入 `IndexSignature`，避免不同精度空间的向量混入同一索引。
