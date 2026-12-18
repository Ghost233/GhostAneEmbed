# 权重导入和模型输入调研

## Q15 · 默认权重行为

[Splash 权重说明](https://raw.githubusercontent.com/incoai/splash/main/docs/models.md#L762-L781) 将 original 设为默认。auto 将适用的 BF16/F16 权重转成 Q8_0，已量化张量不统一重压。[设备调度与激活选项](https://raw.githubusercontent.com/incoai/splash/main/docs/server.md#L257-L259) 单独控制。
[llama.cpp 加载器](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-model-loader.cpp#L1520-L1545) 按 GGUF 张量元数据创建张量。布局重排与改变数值是两件事。[量化工具](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/quantize/README.md#L54) 对已量化张量再次量化要求显式允许，并警告质量风险。

`--ane-quant original` 为默认值，尽量保留各张量表达的源数值，允许必要的反量化、布局转换和编译，不主动二次量化。显式选择 `auto` 时，可在精度验证合格的档位中按实测性能选择。指定 `fp16`、`w8a16`、`w8a8` 或 `w4a16` 时按指定档位准备，不支持则明确报错。所有模式均保持源文件只读，并独立优化 ANE、CPU 与 GPU 的分工。

## Q18 · 输入顺序

[Gemma](https://huggingface.co/google/embeddinggemma-2/raw/main/README.md) 与 [WeMM Omni](https://raw.githubusercontent.com/Tencent/WeMM-Embedding/main/README.md) 都要求媒体与占位位置对应。[WeMM 2B](https://huggingface.co/tencent/WeMM-Embedding-2B/raw/main/README.md) 支持有序消息内容。[vLLM](https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/entrypoints/pooling/embed/protocol.py#L78-L108) 用 messages 区分单组和多组消息。
保留文本和扁平多模态 `input`。`messages[].content[]` 按原顺序表达交错内容，由模型驱动生成占位符并处理媒体。单组消息合成一个向量，多组独立消息按输入顺序每组返回一个向量。不支持的模态组合明确报错。

## 验收与实现边界

已确认逐款验收 WeMM-Embedding-Omni 0.9B、3B、5B、9B 和 WeMM-Embedding 2B、4B、9B，两个 9B 独立记录。保留 EmbeddingGemma 2。

[Google 模型卡](https://huggingface.co/google/embeddinggemma-2/raw/main/README.md) 指出原始图激活可能超出 FP16 范围，官方参考使用 BF16 或 FP32。[社区 Core ML 包](https://huggingface.co/junmo-k/embeddinggemma-2-ane) 对 RMSNorm 做了防溢出改写。转换路径须检查非有限值和逐桶向量偏差，单凭文件位宽无法判定可用。

[腾讯部署说明](https://github.com/Tencent/WeMM-Embedding/blob/main/patch/README.md) 的服务限制只适用于相应部署路径。样本内的媒体位置由模型适配层按顺序生成，整条返回一个向量。`messages` 传消息列表表示一组，传消息列表的数组表示独立样本批次。
