# 采用 llama-server 的嵌入服务接口子集

单一程序直接接收 `-m/--model`、`-mm/--mmproj`、`-a/--alias`、`--host`、`--port`、`-c/--ctx-size`、`-np/--parallel`、`--pooling`、`--api-key`、`--api-key-file`、`-to/--timeout`、`--metrics`、`--version`、`--help`，兼容 `--embedding` 和 `--embeddings`。参数清单与实际支持范围同步，避免为生成任务引入无关功能。

- 嵌入接口为 `POST /v1/embeddings`。按模型原生方式池化，拒绝改变其语义的覆盖值。
- 支持 `/tokenize`、`/detokenize`、`/health`、`/props`、`/v1/models` 和可选 `/metrics`。
- `--ane-quant` 默认为 `original`，可选 `auto`、`fp16`、`w8a16`、`w8a8`、`w4a16`。详见 [权重策略](0004-weight-source-and-ane-repacking.md)。
- 扩展开关为 `--ane-quant`、`--cache-dir`、`--preload-all`、`--idle-unload-seconds`、`--allow-truncate`、`--pack-only`、`--self-check`。
- 首次启动自动准备模型，用户无需手工转换或自行安装 Python。允许提前打包。默认缓存 `~/Library/Caches/GhostAneEmbed/`，可通过 `--cache-dir` 或 `GHOST_ANE_EMBED_CACHE_DIR` 覆盖，原模型目录只读。
