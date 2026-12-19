# T29a Core ML · W8A16 外部验收采集器

本目录脚本只运行在外部验收 Python/numpy 环境（本次使用 `/Volumes/外挂/cache/gemma-ref-venv/bin/python`），
不属于 `ghost-ane-embed` 运行时；原生引擎进程严格零 Python 依赖。采集器使用与 T28 共用的
`tools/t28_reference/collect_evidence.py` 中的只读、回环 HTTP 与子进程停止工具，并独立完成：

- 以真实 `ghost-ane-embed` 的公开 CLI 核对 `--help`、保留未实现档位 `auto/w8a8/w4a16`（退出 1）、
  未知值（退出 2）、以及 `w8a16` 与 `--mmproj`、预打包 `.mlpackage`、WeMM、已量化 GGUF 的错误组合拒绝；
- 从只读官方 `model.safetensors` 直接读取 218 个线性/投影 BF16 张量（136,708,096 元素），
  用 numpy 按输出通道独立重做对称 int8 量化/反量化，核对字节数、零行、截断计数、最大绝对误差与 RMS；
- 真实服务进程冷/热缓存启动，采样 `/health` 503→200、`/props`、`/v1/models`，并读取缓存 manifest/
  conversion report 对照 W8A16 与同源 fp16 的 `.mlpackage`/编译产物体积与转换、编译、加载分项；
- 通过真实回环 HTTP 验证 9 条官方 PyTorch FP32 参考向量（768 维）与 36 条 MRL（128/256/512/768）
  的有限值、L2 归一化及 cosine ≥ 0.995，并记录 W8A16 对同源 fp16 的向量偏差；
- 77-token 超长请求 HTTP 400 与后续恢复、单条短请求回环延迟 p50/p95、8 条批量有效吞吐；
- 外部 `ps`/`libproc` 采样服务进程 RSS/phys_footprint 峰值（启动/加载/推理全程）；
- 外部 `ioreg` 采集 ANE 运行期客户端归属（`H1xANELoadBalancer` 中匹配服务 PID 的
  `IOUserClientCreator`）与 `H11ANEIn` 硬件节点快照；
- 源目录逐文件大小、mtime_ns、SHA-256 前后快照，确认源保持只读不变。

## 复现

```bash
# 1) 先构建原生二进制（仓库根，独立 build 目录）
cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build --target ghost-ane-embed coreml_w8a16_tests ane_quant_tests -j8

# 2) 外部验收采集（模型/参考目录按实际只读路径传入；缓存/HOME 独立于默认用户目录）
HOME=/tmp/ghostane-t29a-home CFFIXED_USER_HOME=/tmp/ghostane-t29a-home TMPDIR=/tmp/ghostane-t29a-tmp \
  /Volumes/外挂/cache/gemma-ref-venv/bin/python tools/t29a_reference/collect_evidence.py \
  --exe ./build/ghost-ane-embed \
  --model-dir /Volumes/外挂/cache/gemma-official/google-embeddinggemma-2 \
  --reference-dir tools/gemma_embedding_reference/references/google-embeddinggemma-2 \
  --cache-root /Volumes/外挂/cache/ghostane-t29a-evidence-cache \
  --incompatible-package /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane \
  --wemm-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --already-quantized-source /Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q8_0.gguf \
  --out-dir docs/evidence --prefix t29a-coreml-w8a16 \
  --rounds 10 --batch-size 8 --batch-repeats 5
# 预期 exit 0；summary.all_passed=true（本次实测 exit 0）
```

采集器默认对 `--cache-root` 下新目录执行两次真实 `--pack-only`（W8A16 与 fp16 基线），再进行热启动服务实测。
若只想在已准备好的独立缓存上重跑 HTTP/内存/IOKit 采集，可显式传入 `--reuse-prepared --w8-cache <dir> --fp16-cache <dir>`；
此时主 JSON 的冷准备分项保留为空，正式证据必须用不带 `--reuse-prepared` 的新缓存采集。
脚本仅在结束时终止自己启动的精确子进程 PID（先 SIGTERM，超时才 SIGKILL），不会按进程名宽泛清理。

## 产物（`--out-dir --prefix`）

- `<prefix>.md`：逐项输入/预期/实际 Markdown 报告；
- `<prefix>.json`：机器可读主证据（CLI、独立权重审计、体积/准备分项、9+36 参考向量对照、
  MRL 逐维汇总、签名/能力核对、边界/恢复、延迟/批量/内存、IOKit 归属、只读源前后快照、汇总 checks）；
- `<prefix>.responses.json`：W8A16/fp16 服务完整 `/props`、`/v1/models`、9 原生 + 36 MRL HTTP 响应正文；
- `<prefix>.w8a16.pack-only.json/.log`、`<prefix>.fp16.pack-only.json/.log`：真实 `--pack-only` 冷准备 stdout/诊断；
- `<prefix>.w8a16.service.log`、`<prefix>.fp16.service.log`：真实服务启动/缓存/转换/量化/就绪日志；
- `<prefix>.help.txt`：真实 `--help` 原文；
- `<prefix>.ane-ioreg-during.w8a16.txt`、`<prefix>.ane-ioreg-during.fp16.txt`、`<prefix>.ane-ioreg-H11ANEIn.txt`：外部 IOKit 快照。

捕获的响应包含完整 768/MRL 维向量；实测余弦、延迟、批量吞吐与观测峰值内存属于当前主机单次采集，
不作为跨机性能承诺。W8A16 较长长度桶与媒体塔不在本工单范围，报告在 bounded_scope 中如实标明。