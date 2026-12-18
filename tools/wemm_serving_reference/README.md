# T23 WeMM 0.9B 正式文本服务外部验收工具

这些脚本只运行在验收用的 Python/numpy 环境（\`/Volumes/外挂/cache/wemm-ref-venv/bin/python\`），
不属于 \`ghost-ane-embed\` 运行时；原生引擎进程零 Python 依赖。驱动的始终是真实服务进程的
公开 CLI 与 HTTP 接口，参考向量由独立的 T19 官方 PyTorch 与 T20 CPU FP32 自检产出。

## 1. 采集服务证据

\`\`\`bash
rm -rf /Volumes/外挂/cache/ghostane-t23-cache
/Volumes/外挂/cache/wemm-ref-venv/bin/python tools/wemm_serving_reference/collect_evidence.py \
  --exe ./build/ghost-ane-embed \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B \
  --cache-dir /Volumes/外挂/cache/ghostane-t23-cache \
  --evidence-dir docs/evidence \
  --prefix t23-wemm-0.9b-text-service \
  --samples 31
\`\`\`

采集器依次：冷缓存启动真实服务（采样加载期 \`/health\` 503 \`loading\` 与加载期请求 503），记录三次官方
输入、请求选项、15 项拒绝与恢复、31×3 条分位延迟样本、SIGTERM 退出码和 stderr 准备/请求分解；
用同一 cache 目录热启动一次验证 prepared 缓存命中；运行 T20 \`--self-check\` 生成 CPU FP32 报告；
以缺失私有框架路径与缺少 \`_ANE*\` 类的可加载库各运行一次真实服务记录非零诊断；记录只读源目录
前后条目/大小/mtime 与 \`--help\`。所有输出写到 \`docs/evidence/<prefix>.*\`，其中
\`<prefix>.json\` 是机器可读主证据，\`<prefix>.responses.json\` 保留三次真实 HTTP 响应全文。

## 2. 独立外部向量复核（不经过引擎代码）

\`\`\`bash
/Volumes/外挂/cache/wemm-ref-venv/bin/python tools/wemm_serving_reference/compare_serving_vectors.py \
  --responses docs/evidence/t23-wemm-0.9b-text-service.responses.json \
  --reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B \
  --cpu-report docs/evidence/t23-wemm-0.9b-text-service.t20-cpu-report.json \
  --profile fp16
\`\`\`

读取保存的 HTTP 响应，独立计算有限值、1024 维、\`bf16_prefix\` L2 范数误差、真实 usage、对 T19 官方
\`vectors.npz\` 与 T20 CPU FP32 报告的余弦（门限 0.999）及 max_abs_diff；全部通过才返回 0。

## 3. 进程外 IOReport 硬件跟踪

\`service_trace_workload.py\` 作为 \`ane_trace\` 的子进程启动真实服务、等待 \`/health\` 200、在已加载
空闲态停留 1.5 秒、发送 30 次短文本向量请求与一次超长拒绝后 SIGTERM。建议先用采集器/服务预热
prepared 缓存（命令中 \`--cache-dir\` 指向同一个 cache 目录），以便 workload 窗口同时覆盖 96 个
private ANE kernel 的编译/加载与真实请求评估：

\`\`\`bash
./build/ane_trace --interval 50 --idle-ms 300 \
  --output docs/evidence/t23-wemm-0.9b-text-service.trace-sleep-control.json -- /bin/sleep 1
./build/ane_trace --interval 50 --idle-ms 300 \
  --output docs/evidence/t23-wemm-0.9b-text-service.trace-t20-cpu-control.json -- \
  ./build/ghost-ane-embed -m /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --self-check --reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B \
  --self-check-output build/t23_trace_t20_cpu_control.json
./build/ane_trace --interval 50 --idle-ms 300 \
  --output docs/evidence/t23-wemm-0.9b-text-service.trace-wemm-service.json -- \
  /Volumes/外挂/cache/wemm-ref-venv/bin/python \
  tools/wemm_serving_reference/service_trace_workload.py \
  --exe ./build/ghost-ane-embed \
  --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  --cache-dir /Volumes/外挂/cache/ghostane-t23-cache \
  --log docs/evidence/t23-wemm-0.9b-text-service.trace-workload.log \
  --requests-per-case 10 --ready-idle-ms 1500
\`\`\`

IOReport 是整机计数视图；通过同窗口 idle 基线、sleep 对照、T20 CPU 自检对照与真实服务窗口的
\`PMP0/AF BW/ANE L0 RD/WR\`、\`ANE L1 RD/WR\`、\`SOC-NI8 ANE UP\`、\`SOC-NI9 ANEXL U\`、\`ANE-DCS-BW\`
F2+ 频段与 \`ANE-LNK VMAX\` 驻留交叉验证。实测结果见
[docs/evidence/t23-wemm-0.9b-text-service.md](../../docs/evidence/t23-wemm-0.9b-text-service.md)。

## 测试

\`\`\`bash
cmake --build build -j 8
./build/wemm_serving_tests ./build/ghost-ane-embed \
  /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official \
  tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B
\`\`\`

C++ 黑盒测试不依赖 Python 或这些脚本；它单独驱动真实服务并检查加载/就绪、官方/T20 向量、
原生长度/范数/usage、拒绝与恢复、冷/热缓存、三个 CLI 开关、私有 ANE 不可用诊断与只读源。
