# EmbeddingGemma 2 持久化缓存实机验证

只处理本引擎生成的 FP16 文本包。验证使用 macOS 27.2.1、Apple M5 Pro、Xcode macOS 27.3 SDK。应用启动不需要网络、uv 或系统 Python。构建自带转换器时使用 uv 管理的 Python 3.12 及 Apple Core AI 的 authoring 接口。

## 本地构建

在仓库根执行 `bash tools/coreai_cache_probe/build-local.sh <新的构建目录>`。将生成的 runtime 目录整体保留，供 GMD 关联本地引擎。只复制引擎二进制会丢失转换器。构建目录不要覆盖已安装的引擎。

转换器只接收模型包路径与新 .aimodel 目录路径。模型包含原权重，禁止把输出放进 Git。现有目录不会被覆盖。转换成功只说明通过了图验证，实际设备程序必须由稳定身份的引擎调用 Core AI 专用化并重新载入。

## 8192 单档实验

`bash tools/coreai_cache_probe/run.sh <原始 8192 mlpackage 绝对路径> <独立实验目录>`。原包旁需有同名 .mlmodelc 和 embeddings.bf16。每个模型版本使用不同实验目录。脚本启动一个进程准备持久缓存，退出后另起进程以 `--hit-only` 加载，未命中直接失败。它用确定性 token 序列验证满长与填充两类输入，比较 768 维输出与原 Core ML 图，余弦下限 0.999。比较硬件采样文件的 idle_window 与 workload_window，机器上其他 ANE 工作会影响统计。

在同一实验目录使用 `./infer "$PWD/gemma.aimodel" --delete-experiment` 可单独清理该实验生成的系统条目。请勿对使用中的服务资产执行。

## 服务对照

```sh
python3 tools/coreai_cache_probe/service_check.py "$OLD" "$GGUF" before -
python3 tools/coreai_cache_probe/service_check.py "$NEW" "$GGUF" after before.json --cache-dir "$ISOLATED_CACHE"
```

每轮使用新的输出前缀，脚本只停止自己启动的回环实例。分别使用 32、256、700、2000、3500、5600、8192 个 token，验证分词、长度档位、维度、归一化与余弦。另行核查引擎日志的实际后端、逐档缓存状态和系统编译事件，避免误把兼容回退当成持久化命中。
