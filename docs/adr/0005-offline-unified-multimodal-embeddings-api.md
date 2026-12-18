# 采用统一离线多模态 `/v1/embeddings` HTTP 契约

GhostAneEmbed 通过同一 `POST /v1/embeddings` 端点同时服务标准 OpenAI 纯文本请求与多模态请求：纯文本完全兼容 `input: string | string[]`；多模态主格式在 `input` 数组中支持扁平对象（`text`、`image`、`audio`、`video`、`use_audio_in_video`、`input_type`），同时兼容 `messages`，内部统一保留各段内容的顺序。`input_type` 默认为 `raw` 不静默拼接指令前缀；媒体输入仅接受本地文件路径与 base64 data URI，禁止引擎主动拉取远程 HTTP(S) URL。

## Considered Options

- **拆分为 `/v1/embeddings`（纯文本）与 `/v1/multimodal/embeddings`（多模态）**：可保持单端点 schema 更窄，但割裂了纯文本与图文/音视频混排批量编码能力，增加客户端适配成本。
- **支持引擎直接拉取远程 HTTP(S) 媒体 URL**：调用方便，但引入网络阻塞、超时重试复杂度与 SSRF 安全面，不符合纯离线本地推理引擎定位。

## Consequences

- 保留文本和扁平多模态 `input`。`messages[].content[]` 按原顺序表达交错内容，由模型驱动生成占位符并处理媒体。单组消息合成一个向量，多组独立消息按输入顺序每组返回一个向量。不支持的模态组合明确报错。
- `messages` 传消息列表表示一组，传消息列表的数组表示一批。`data[i]` 对应第 i 个嵌入样本。
- 同一请求禁止同时传 `input` 与 `messages`，非法载荷返回明确的 400 错误。
