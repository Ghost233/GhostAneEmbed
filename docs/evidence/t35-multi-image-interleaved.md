# T35 交错多图文档证据（真实 EmbeddingGemma 2 引擎）

- 工单：GhostAneEmbed #47 [T35] 交错多图文档（父项 Home Repo #13，对应用户故事 5、6）
- Timeline：`tree=tree-612fa460725aa93b`, `task=issue-47`
- 分支：`issue/47-t35-multi-image-interleaved`（本 worktree 未执行任何 Git 写操作；改动由 lead 统一核验/提交）
- 真实入口：外部黑盒测试脚本通过公开 CLI/HTTP 驱动真实 `ghost-ane-embed` 进程；官方 PyTorch FP32 参考向量由独立 Python 验收脚本在外部采集，运行时零 Python 依赖

## 结论

- 黑盒检查：`checks_total=58`，`checks_failed=0`，`verdict=PASS`。
- 逐项证据：`cases` 共 41 项，PASS 41，FAIL 0；每项均写入 `input`、`expected`、`actual`、`verdict`。
- 官方参考对照（FP32 CPU，门限余弦 ≥ `0.999`）：共 42 个请求维度组合，最小余弦 `0.999794022605`；覆盖 `embed_512`、`embed_768`、`embed_1024`、`embed_1280`、`winp1536_b512`、`winp2048_b512`、`winl3072_b512`、`winl4096_b512`、`winl6144_b512`、`winl8192_b512` 十个多模态文本长度桶，以及 128/256/512/768 维 MRL。
- 每组一个向量：交错两图扁平文档、交换图片顺序、三条/仅图/显式占位符、messages 图文交替、嵌套三组消息（图文档、纯文本、交换图文档）与扁平图文/纯文本混批均返回精确数量、顺序和 `index`；交换图片后对照各自官方参考，向量随顺序变化且正确。
- 拒绝与恢复：远程 URL（有序扁平部分、messages image/image_url）在 HTTP 层拒绝且 never downloads；缺图/损坏 data URI、占位符数目不符、不支持 messages 音频/视频、非 raw 任务前缀、混批非法对象、8302 行超长输入全部 HTTP 400 且无 `data`；每次拒绝后基准请求立即恢复且响应与基线逐字节一致。
- 缺视觉塔：独立 text-only 模型目录服务启动声明 `vision unavailable`，多图交错与 messages 图像请求均返回显式 HTTP 501，远程 URL 仍先 400，纯文本请求保持可用且恢复后响应逐字节一致。

## 输入版本、配置与实际档位

| 项 | 值 |
| --- | --- |
| 参考模型 | google/embeddinggemma-2@f9972ac22e696a105c482202646979e33e4b5a1e |
| 模式/精度 | 官方 `official-pytorch-fp32-cpu`（官方 BF16 权重上 CPU FP32 计算，门限 ≥0.999） |
| 真实二进制 | /tmp/ghostane-t35-build/ghost-ane-embed |
| 实测二进制 SHA-256 | e72d1598987709e7ee0a79c9f307c6bbef3c3da34e431f590af3f072841eda95 |
| 只读兼容 Core ML 源 | /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane |
| 官方参考向量 | /Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t35-multi-image-interleaved/tools/gemma_multi_image_reference/references/google-embeddinggemma-2/multi_image_cases.json |
| 图片夹具 | /Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t35-multi-image-interleaved/tools/gemma_multi_image_reference/images |
| 隔离缓存（克隆自只读预热缓存） | /tmp/ghostane-t35-cache |
| 隔离环境 | HOME=/tmp/ghostane-t35-tmp/ghostane-t35-blackbox-eQ0BBm/home CFFIXED_USER_HOME=/tmp/ghostane-t35-tmp/ghostane-t35-blackbox-eQ0BBm/home TMPDIR=/tmp/ghostane-t35-tmp/ghostane-t35-blackbox-eQ0BBm/home/tmp |
| 引擎参数 | -m <model-dir> --host 127.0.0.1 --port <dynamic> --cache-dir <isolated-clone> --metrics |

实际 `/props` 与启动观测：

| 字段 | 实际值 |
| --- | --- |
| modalities | ["text","image","video"] |
| profile | fp16 |
| requested_quant | original |
| effective_profile | fp16 |
| source_dtype | fp16-mlprogram+bf16-embedding-table |
| compute_units | cpuAndNeuralEngine |
| function | embed_64 |
| bucket_tokens | 64 |
| context_length | 8192 |
| max_context_length | 8192 |

- 热缓存就绪：`ready=true`，`ready_ms=58155.216`，`loading_503_observed=true`；SIGTERM 退出码 `0`；视觉塔从克隆缓存懒加载 `true`；文本/视觉服务日志共 `133` 行，见 [raw service log](t35-multi-image-interleaved.service.log)。
- 缺视觉塔 text-only 启动声明准确（`vision unavailable` 且无 lazy load）：`true`。

## 官方参考口径与覆盖

- 官方 `AutoProcessor`（`EmbeddingGemma2Processor` / `Gemma4ImageProcessor`）按规范提示词 tokenize 后，把每个 `<|image|>` 占位符按其在文本/内容中的精确顺序展开为 `<|image>` + 该图原生 soft tokens（`valid_patches/9`，预算 280）+ `<image|>`；随后官方 `AutoModel` 在 CPU FP32 计算 `last_hidden_state` 并沿真实 attention mask 做均值池化，MRL 取前 d 维后重新 L2 归一化。
- 官方参考用例：扁平交错两图/交换/仅图/显式占位符/三图、两条 3840×48 宽条短文档（`embed_512`）、单图回归、纯文本组，以及合计 10 个多模态文本长度桶的精确上界（512/768/1024/1280/1536/2048/3072/4096/6144/8192 行）；超长 8302 行只验证显式 400。
- 每张图按各自原生顺序插入，soft token 数随长宽比不同（例如 PNG 96×96 = 256、JPEG 320×180 = 264、WebP 160×120 = 266、宽条 3840×48 = 149）。

## 1. 扁平交错多图与 messages 图文交替（官方参考逐项）

| 用例 / MRL | tokens | function | bucket_tokens | dim | cosine vs 官方 | max_abs_diff | L2 范数 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| flat-two-image-interleaved | 531 | embed_768 | 768 | 768 | 0.999916917 | 0.001469746 | 0.999999996 | PASS |
| flat-two-image-interleaved (MRL 128d) | 531 | embed_768 | 768 | 128 | 0.999949423 | 0.002325608 | 1.000000003 | PASS |
| flat-two-image-interleaved (MRL 256d) | 531 | embed_768 | 768 | 256 | 0.999927528 | 0.002025745 | 1.000000008 | PASS |
| flat-two-image-interleaved (MRL 512d) | 531 | embed_768 | 768 | 512 | 0.999916869 | 0.001672959 | 1.000000004 | PASS |
| flat-two-image-swapped | 531 | embed_768 | 768 | 768 | 0.999907810 | 0.001791321 | 1.000000007 | PASS |
| flat-two-image-swapped (MRL 128d) | 531 | embed_768 | 768 | 128 | 0.999948244 | 0.002766788 | 0.999999989 | PASS |
| flat-two-image-swapped (MRL 256d) | 531 | embed_768 | 768 | 256 | 0.999926117 | 0.002368897 | 0.999999996 | PASS |
| flat-two-image-swapped (MRL 512d) | 531 | embed_768 | 768 | 512 | 0.999909197 | 0.002021581 | 0.999999994 | PASS |
| flat-two-image-only | 529 | embed_768 | 768 | 768 | 0.999959377 | 0.001153618 | 1.000000006 | PASS |
| flat-two-image-only (MRL 128d) | 529 | embed_768 | 768 | 128 | 0.999975133 | 0.001762137 | 1.000000023 | PASS |
| flat-two-image-only (MRL 256d) | 529 | embed_768 | 768 | 256 | 0.999962979 | 0.001519574 | 1.000000004 | PASS |
| flat-two-image-only (MRL 512d) | 529 | embed_768 | 768 | 512 | 0.999959704 | 0.001311526 | 0.999999995 | PASS |
| flat-two-image-explicit-placeholders | 541 | embed_768 | 768 | 768 | 0.999910626 | 0.001714762 | 1.000000005 | PASS |
| flat-two-image-explicit-placeholders (MRL 128d) | 541 | embed_768 | 768 | 128 | 0.999939341 | 0.002814963 | 1.000000008 | PASS |
| flat-two-image-explicit-placeholders (MRL 256d) | 541 | embed_768 | 768 | 256 | 0.999921079 | 0.002383307 | 0.999999997 | PASS |
| flat-two-image-explicit-placeholders (MRL 512d) | 541 | embed_768 | 768 | 512 | 0.999910492 | 0.001952272 | 1.000000001 | PASS |
| flat-three-image-interleaved | 801 | embed_1024 | 1024 | 768 | 0.999950397 | 0.001112684 | 1.000000003 | PASS |
| flat-three-image-interleaved (MRL 128d) | 801 | embed_1024 | 1024 | 128 | 0.999974039 | 0.001611418 | 1.000000002 | PASS |
| flat-three-image-interleaved (MRL 256d) | 801 | embed_1024 | 1024 | 256 | 0.999965611 | 0.001382071 | 0.999999997 | PASS |
| flat-three-image-interleaved (MRL 512d) | 801 | embed_1024 | 1024 | 512 | 0.999954172 | 0.001245156 | 1.000000000 | PASS |
| flat-two-wide-short | 313 | embed_512 | 512 | 768 | 0.999979993 | 0.000760740 | 1.000000006 | PASS |
| flat-two-wide-short (MRL 128d) | 313 | embed_512 | 512 | 128 | 0.999988582 | 0.001262029 | 0.999999994 | PASS |
| flat-two-wide-short (MRL 256d) | 313 | embed_512 | 512 | 256 | 0.999985613 | 0.001059558 | 1.000000006 | PASS |
| flat-two-wide-short (MRL 512d) | 313 | embed_512 | 512 | 512 | 0.999981381 | 0.000865663 | 1.000000006 | PASS |
| single-image-regression | 271 | embed_512 | 512 | 768 | 0.999878948 | 0.001747029 | 1.000000006 | PASS |
| single-image-regression (MRL 128d) | 271 | embed_512 | 512 | 128 | 0.999936271 | 0.002650823 | 1.000000000 | PASS |
| single-image-regression (MRL 256d) | 271 | embed_512 | 512 | 256 | 0.999904661 | 0.002316557 | 0.999999994 | PASS |
| single-image-regression (MRL 512d) | 271 | embed_512 | 512 | 512 | 0.999883254 | 0.001979092 | 1.000000001 | PASS |
| text-plain-group | 6 | embed_64 | 64 | 768 | 0.999996182 | 0.000356799 | 1.000000002 | PASS |
| text-plain-group (MRL 128d) | 6 | embed_64 | 64 | 128 | 0.999998137 | 0.000555076 | 1.000000015 | PASS |
| text-plain-group (MRL 256d) | 6 | embed_64 | 64 | 256 | 0.999996743 | 0.000507072 | 0.999999994 | PASS |
| text-plain-group (MRL 512d) | 6 | embed_64 | 64 | 512 | 0.999996438 | 0.000404090 | 0.999999999 | PASS |
| bucket-512-upper | 512 | embed_512 | 512 | 768 | 0.999968039 | 0.000846818 | 1.000000000 | PASS |
| bucket-768-upper | 768 | embed_768 | 768 | 768 | 0.999893672 | 0.001697015 | 1.000000006 | PASS |
| bucket-1024-upper | 1024 | embed_1024 | 1024 | 768 | 0.999904799 | 0.001538945 | 0.999999996 | PASS |
| bucket-1280-upper | 1280 | embed_1280 | 1280 | 768 | 0.999795726 | 0.002504661 | 1.000000001 | PASS |
| bucket-1536-upper | 1536 | winp1536_b512 | 1536 | 768 | 0.999794023 | 0.002504599 | 0.999999997 | PASS |
| bucket-2048-upper | 2048 | winp2048_b512 | 2048 | 768 | 0.999859633 | 0.002061359 | 0.999999988 | PASS |
| bucket-3072-upper | 3072 | winl3072_b512 | 3072 | 768 | 0.999871308 | 0.002091471 | 1.000000001 | PASS |
| bucket-4096-upper | 4096 | winl4096_b512 | 4096 | 768 | 0.999889218 | 0.002019605 | 1.000000001 | PASS |
| bucket-6144-upper | 6144 | winl6144_b512 | 6144 | 768 | 0.999894129 | 0.001893051 | 1.000000007 | PASS |
| bucket-8192-upper | 8192 | winl8192_b512 | 8192 | 768 | 0.999907013 | 0.002145861 | 1.000000006 | PASS |

### messages 单组图文交替（一向量，与扁平输入逐值对照）

| 用例 | 样本数 | index | tokens | function | bucket | cosine vs 官方 | max_abs_diff vs 扁平 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| flat-two-image-interleaved-messages | 1 | 0 | 531 | embed_768 | 768 | 0.999916917 | null | PASS |
| flat-two-image-swapped-messages | 1 | 0 | 531 | embed_768 | 768 | 0.999907810 | null | PASS |

### 数据 URI（两张图均由 data:image/...;base64 传入）

- `flat-two-image-data-uri`：PASS；HTTP 200，tokens=531，余弦=0.999916917，与本地路径向量 `max_abs_diff=0`。

## 2. 多组消息与扁平图文/文本混批

- `messages-batch-interleaved-text-swapped-three-groups`：**PASS**；HTTP 200，样本数 3，`usage.prompt_tokens=1068`，`usage.total_tokens=1068`。
  - group0: index=0，参考 `flat-two-image-interleaved`，finite=true，L2 范数=0.999999996，余弦=0.999916917，与单独请求 max_abs_diff=0
  - group1: index=1，参考 `text-plain-group`，finite=true，L2 范数=1.000000002，余弦=0.999996182，与单独请求 max_abs_diff=0
  - group2: index=2，参考 `flat-two-image-swapped`，finite=true，L2 范数=1.000000007，余弦=0.999907810，与单独请求 max_abs_diff=0
  - 预期：{"http_status":200,"samples":3,"data_indices":"[0,1,2]","usage_prompt_tokens":1068,"group0":"flat-two-image-interleaved","group1":"text-plain-group","group2":"flat-two-image-swapped","cosine_min":0.999}
- `flat-mixed-batch-text-image-text`：**PASS**；HTTP 200，样本数 3，`usage.prompt_tokens=283`，`usage.total_tokens=283`。
  - index0: index=0，参考 `text-plain-group`，finite=true，L2 范数=1.000000002，余弦=0.999996182，与单独请求 max_abs_diff=0
  - index1: index=1，参考 `single-image-regression`，finite=true，L2 范数=1.000000006，余弦=0.999878948，与单独请求 max_abs_diff=0
  - index2: index=2，参考 `text-plain-group`，finite=true，L2 范数=1.000000002，余弦=0.999996182，与单独请求 max_abs_diff=0
  - 预期：{"http_status":200,"samples":3,"data_indices":"[0,1,2]","usage_prompt_tokens":283,"entries":"[text-plain-group, single-image-regression, text-plain-group]","cosine_min":0.999}
- `all-text-flat-object-batch`：**PASS**；HTTP 200，样本数 2，`usage.prompt_tokens=12`，`usage.total_tokens=None`。
  - 预期：{"http_status":200,"samples":2,"usage_prompt_tokens":12}

## 3. 拒绝、边界与恢复

| 用例 | 输入（截断） | 预期错误片段/状态 | 实际状态 | 实际错误/结果 | 恢复逐字节一致 | 结果 |
| --- | --- | --- | --- | --- | --- | --- |
| remote-url-ordered-multi-image | "{\"input\":[{\"text\":\"x\"},{\"image\":\"https://example.com/a.png\"},{\"image\":\"/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t35-multi-image-interleaved/tools/gemma_multi_image_referen... | ["remote","never downloads"] | 400 | "remote image URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local image file path or data:image/...;base64,... URI" | true | PASS |
| remote-url-messages-image | "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"x\"},{\"type\":\"image\",\"image\":\"http://example.com/a.png\"}]}]}" | ["remote","never downloads"] | 400 | "remote image URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local image file path or data:image/...;base64,... URI" | true | PASS |
| remote-url-messages-image-url | "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"https://example.com/a.png\"}}]}]}" | ["remote","never downloads"] | 400 | "remote image URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local image file path or data:image/...;base64,... URI" | true | PASS |
| missing-second-image | "{\"input\":[{\"text\":\"x\"},{\"image\":\"/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t35-multi-image-interleaved/tools/gemma_multi_image_reference/images/vision_gradient_96x96.png\"},{\"... | ["image input rejected","image at index 1","not found"] | 400 | "image input rejected: image at index 1: image file not found or is not a regular file: '/tmp/ghostane-t35-missing.png'" | true | PASS |
| corrupt-second-data-uri | "{\"input\":[{\"image\":\"/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t35-multi-image-interleaved/tools/gemma_multi_image_reference/images/vision_gradient_96x96.png\"},{\"image\":\"data:im... | ["image input rejected","image at index 1"] | 400 | "image input rejected: image at index 1: image data URI: ImageIO could not decode the image (unsupported or corrupt media)" | true | PASS |
| explicit-placeholder-count-mismatch-flat | "{\"input\":[{\"text\":\"only one <\|image\|>\"},{\"image\":\"/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t35-multi-image-interleaved/tools/gemma_multi_image_reference/images/vision_gradient... | ["placeholder","1","2"] | 400 | "explicit <\|image\|> placeholder count (1) must match the number of images (2) so every image keeps its position in order" | true | PASS |
| explicit-placeholder-count-mismatch-messages | "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"only one <\|image\|>\"},{\"type\":\"image\",\"image\":\"/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t35-multi-im... | ["placeholder","1","2"] | 400 | "'messages': explicit <\|image\|> placeholder count (1) must match the number of images (2) so every image keeps its position in order" | true | PASS |
| messages-audio-part-unsupported | "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"audio\",\"audio\":\"/tmp/a.wav\"}]}]}" | ["unsupported content part type 'audio'"] | 400 | "unsupported content part type 'audio' in 'messages' message 0: ordered messages support text and image parts only in this build; audio and video parts are not implemented for messages" | true | PASS |
| messages-video-part-unsupported | "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"video\",\"video\":\"/tmp/a.mp4\"}]}]}" | ["unsupported content part type 'video'"] | 400 | "unsupported content part type 'video' in 'messages' message 0: ordered messages support text and image parts only in this build; audio and video parts are not implemented for messages" | true | PASS |
| messages-image-missing-source | "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image\"}]}]}" | ["image","requires"] | 400 | "'messages' message 0 content part 0 of type 'image' requires a string 'image' field" | true | PASS |
| task-prefix-on-multi-image | "{\"input\":[{\"text\":\"x\"},{\"image\":\"/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t35-multi-image-interleaved/tools/gemma_multi_image_reference/images/vision_gradient_96x96.png\"},{\"... | ["text-only"] | 400 | "'input_type' task prefixes are only supported for text-only inputs in this build; image inputs must be sent with raw/omitted 'input_type'" | true | PASS |
| prompt-name-on-messages-image | "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image\",\"image\":\"/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t35-multi-image-interleaved/tools/gemma_multi_image_reference/im... | ["text-only"] | 400 | "'prompt_name' task prefixes are only supported for text-only inputs in this build; image inputs must be sent without a task prefix" | true | PASS |
| mixed-batch-malformed-object | "{\"input\":[\"a plain text group\",{\"image\":42},\"tail\"]}" | ["batch element at index 1","image"] | 400 | "batch element at index 1: 'image' must be a string containing a local image path or data:image/...;base64,... URI" | true | PASS |
| mixed-batch-remote-url | "{\"input\":[\"a plain text group\",{\"image\":\"https://example.com/a.png\"},\"tail\"]}" | ["remote","never downloads"] | 400 | "batch element at index 1: remote image URL is not supported (HTTP 400): GhostAneEmbed never downloads remote media; provide a local image file path or data:image/...;base64,... URI" | true | PASS |
| mixed-batch-task-prefix | "{\"input\":[\"a plain text group\",{\"image\":\"/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t35-multi-image-interleaved/tools/gemma_multi_image_reference/images/vision_gradient_96x96.png\... | ["text-only"] | 400 | "'input_type' task prefixes are only supported for text-only inputs in this build; image inputs must be sent with raw/omitted 'input_type'" | true | PASS |
| overflow-8302-evaluated-tokens | "{\"input\":[{\"text\":\"<\|image\|>  cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat cat c... | ["too long","8302","8192"] | 400 | "image input is too long: 8302 evaluated tokens exceeds the 8192-token long sequence supported by this build (maximum 8192); multimodal inputs are not truncated" | true | PASS |
| no-vision-tower-501-and-remote-400 | "{\"input\":[{\"text\":\"before\"},{\"image\":\"/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t35-multi-image-interleaved/tools/gemma_multi_image_reference/images/vision_gradient_96x96.png\"... | 501 | 501 | "image input is not available: this model instance has no vision resources (EmbeddingGemma2Vision.mlpackage and position_embeddings.f16). Start with -m <model-dir> containing the vision pack or pass -mm/--mmproj <path>; text-only request... | true | PASS |

## 4. 性能、内存、指标与设备观察

- 测量条件：single warm-cache ghost-ane-embed process on the same host; sequential HTTP/1.1 client, one fresh connection per request; latency is full HTTP round trip including loopback, JSON and MRL normalization; percentiles linear interpolation p*(n-1); descriptive single-run observations
| 场景 | 请求数 | 向量数 | tokens | min ms | p50 ms | p95 ms | p99 ms | 有效向量/s | 有效 tokens/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| short-two-image-interleaved | 20 | 20 | 10620 | 810.664 | 811.953 | 814.432 | 814.654 | 1.231 | 653.633 |
| multi-group-messages-two-image-interleaved-plus-text | 10 | 30 | 10680 | 1629.682 | 1633.601 | 1641.955 | 1645.580 | 1.836 | 653.568 |

- Prometheus 对账：HTTP 200 增量 30（预期 30），prompt_tokens 增量 21300（预期 21300），total_tokens 增量 21300（预期 21300）。

- 峰值内存（外部采样，external libproc proc_pid_rusage(RUSAGE_INFO_V0), sampled every 10 ms while the timed workload ran）：采样 2411 次，峰值 RSS `1015332864` bytes，峰值物理足迹 `None` bytes；observed sampled peak for the child process; not a hard bound。

- 硬件跟踪（外部独立快照）：`external ioreg snapshots taken during the timed multi-group batch workload`；在真实多组批负载期间，`ioreg -l -w0 -r -c H1xANELoadBalancer` 将 ANE 客户端归属为 `pid 84252, ghost-ane-embed`（命中 `true`）；H11ANEIn 快照已保存 `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t35-multi-image-interleaved/docs/evidence/t35-multi-image-interleaved.ane-ioreg-H11ANEIn.txt`（含 ANE 架构属性 `true`）。

## 5. 逐项输入/预期/实际原始证据

完整逐项记录、原始请求体、预期与实测字段见机器可读 [t35-multi-image-interleaved.json](t35-multi-image-interleaved.json)（41 项，全部含 `input`、`expected`、`actual`、`verdict`）。官方参考向量与输入/图像哈希见 [multi_image_cases.json](../../tools/gemma_multi_image_reference/references/google-embeddinggemma-2/multi_image_cases.json) 与 [multi_image_manifest.json](../../tools/gemma_multi_image_reference/references/google-embeddinggemma-2/multi_image_manifest.json)。

## 6. 复现命令与产物索引

```bash
# 1) 生成官方多图/图文交替 FP32 参考（外部验收 venv；模型目录按只读传入）
PYTHONPATH=<torchvision-overlay> <ref-venv>/bin/python -B tools/gemma_multi_image_reference/generate_reference.py \
  --model-dir <read-only-official-embeddinggemma-2-with-processor-configs> \
  --out-dir tools/gemma_multi_image_reference/references/google-embeddinggemma-2
# 2) 克隆只读预热缓存并运行真实进程黑盒证据（隔离 HOME/TMPDIR；不使用宽泛 pkill）
HOME=/tmp/ghostane-t35-home CFFIXED_USER_HOME=/tmp/ghostane-t35-home TMPDIR=/tmp/ghostane-t35-tmp \
GHOSTANE_TEST_CACHE_DIR=/tmp/ghostane-t35-cache \
GHOSTANE_T35_EVIDENCE_JSON=docs/evidence/t35-multi-image-interleaved.json \
GHOSTANE_T35_SERVICE_LOG=docs/evidence/t35-multi-image-interleaved.service.log \
GHOSTANE_T35_IOREG_BALANCER=docs/evidence/t35-multi-image-interleaved.ane-ioreg-H1xANELoadBalancer.txt \
GHOSTANE_T35_IOREG_ANE=docs/evidence/t35-multi-image-interleaved.ane-ioreg-H11ANEIn.txt \
build/multi_image_blackbox_tests build/ghost-ane-embed <read-only-gemma-coreml-dir> \
  tools/gemma_multi_image_reference/references/google-embeddinggemma-2 tools/gemma_multi_image_reference/images
```

- 快速核心单测与回归：`embedding_http_tests`、`gemma_vision_tests`、`gemma_video_tests`、`gemma_audio_tests`（见证据测试输出文件）。
- 本次单测原始输出：[unit-tests.txt](t35-multi-image-interleaved.unit-tests.txt)。
- 真实服务原始日志：[service.log](t35-multi-image-interleaved.service.log)；黑盒测试原始输出：[blackbox-tests.txt](t35-multi-image-interleaved.blackbox-tests.txt)。
- T33 有序消息回归（真实服务，更新 T35 媒体期望后 67 checks / 0 failure）：[messages-regression.txt](t35-multi-image-interleaved.messages-regression.txt)。
- 硬件快照：[H1xANELoadBalancer](t35-multi-image-interleaved.ane-ioreg-H1xANELoadBalancer.txt)、[H11ANEIn](t35-multi-image-interleaved.ane-ioreg-H11ANEIn.txt)。

### 产物 SHA-256

- t35-multi-image-interleaved.json: `430c2255d4a856e068b8a735f19b517e67b0d7834f9d895909925d97c7313b61` (225648 bytes)
- t35-multi-image-interleaved.unit-tests.txt: `7b3e687dc21a766ef551d01aeedf7109d66c2e243d7eee911a471f12448bfa2a` (51220 bytes)
- t35-multi-image-interleaved.service.log: `cea6f2aa2aaa79681df30a7a7eb63301e58a24fda2094ee7b4b77b5eb7d696ac` (30074 bytes)
- t35-multi-image-interleaved.blackbox-tests.txt: `f0fc9fdd1538781a7926de34074f0e75d03a86e1e583fc04ba9732f1948046e0` (7463 bytes)
- t35-multi-image-interleaved.ane-ioreg-H1xANELoadBalancer.txt: `34f230ef30c33f037a1b6b696d038e639f3c683ddb5eef3ca899e5f375e530cf` (8270 bytes)
- t35-multi-image-interleaved.ane-ioreg-H11ANEIn.txt: `8ba79490549409b106214d87e122bbbe5fe3366d9df855af12751bc6581bb22e` (1337 bytes)
