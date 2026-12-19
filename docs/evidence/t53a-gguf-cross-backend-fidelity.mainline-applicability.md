# T53a 证据候选身份与主线 ccd9ccf 适用性核对

- 工单：GhostAneEmbed #71 [T53a] GGUF 跨后端保真（tree=tree-612fa460725aa93b，tasks=issue-71）
- 隔离 worktree / 分支：`/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t53a-gguf-all-fidelity-rejections` / `issue/71-t53a-gguf-all-fidelity-rejections`
- 基线提交：`92a0740`（main 在 T53a 开工时的 HEAD）。本 worktree 未执行 git add / git commit / git push。

## 1. 实机证据采自原候选（明确标注）

`docs/evidence/t53a-gguf-cross-backend-fidelity.{json,md}` 与同前缀 243 个日志/清单/快照/拒绝原文，均由**本隔离 worktree 的原候选二进制**在独占 ANE 窗口内采集：

- 引擎 binary：`build/ghost-ane-embed`，SHA-256 `614e290d446ee7a254e25c46cbc660359aedf87a5c3f605702989d0648d20993`（2026-12-19 17:36 构建；`otool -L` 无 Python、无私有 AppleNeuralEngine 链接）
- 候选内容：基线 `92a0740` + 本 worktree 的 `src/wemm_embedding.cpp` early-context GGUF 配置修复 + `src/wemm_gguf_source.cpp` 辅助张量高精度白名单修复 + Gemma F32 测试/文档 + `tools/t53a_reference/*` 外部采集工具。
- 证据 JSON 中 `binary.sha256`、`binary.path`、`cache_root`、逐源日志/转换报告/manifest/index 路径均指向该原候选与隔离 worktree；它们**不是**主线 `ccd9ccf` 或其后合并提交的重新采集结果。
- 采集环境：HOME=`/tmp/ghostane-t53a-home`、CFFIXED_USER_HOME=`/tmp/ghostane-t53a-home`、TMPDIR=`/tmp/ghostane-t53a-tmp`、共享缓存 `/Volumes/外挂/cache/ghostane-t53a-cache`；全部只读源在采集前后 inode/mtime_ns/size/mode/SHA-256 一致（`inputs_unchanged=true`）。
- 采集后已按精确 PID 清理全部引擎/采集器进程；本说明写入时无 `ghost-ane-embed` / `ane_trace` / `collect_evidence` 进程运行，未再启动 ANE。

## 2. 主线 `ccd9ccf`（含 #153–#163）核对

干线在 T53a 期间已合并至 `ccd9ccf`（Merge pull request #163，T47 Omni 5B text acceptance）。以下均为对主 checkout 的**只读**核对（`git -C /Volumes/外挂/Ghost233HomeRepo/GhostAneEmbed show ccd9ccf:<path>`），没有写入主 checkout 或其他 worktree。

### 2.1 重叠：#159 / T54b 已独立补齐 WeMM GGUF early config

- 主线性 `c98308f`（Merge PR #159，T54b Omni companion combo）中的 `4ffc500` 已修改 `src/wemm_embedding.cpp`：early context limit 解析对 `gguf_source` 使用 `wemm_gguf_load_config(options.model_dir, &early_config, ...)`，仅目录模式调用 `load_wemm_config`；`ccd9ccf` 第 624–634 行已包含该逻辑。
- 这与本候选 `src/wemm_embedding.cpp` 的修复**语义相同、位置重叠**（同一 early_config 分支）。合入/重放时**不需要也不应重复应用**本 worktree 的 `src/wemm_embedding.cpp` hunk；若 rebase 该 hunk 会与主线冲突，保留主线版本即可。
- 由此：本证据中“WeMM GGUF 服务无法启动”缺陷已被 #159 独立修复；T53a 证据中 WeMM 7 源真实服务/拒绝/恢复结果是在原候选（含本 worktree 的等价修复）上测得，与 `ccd9ccf` 的该部分行为一致，但**二进制 SHA 不同**。若发布流程要求最终合并候选的实机二进制哈希，需在 rebase 到 `ccd9ccf` 后重新在独占 ANE 窗口重跑采集；本次按指示不再启动 ANE。

### 2.2 其余改动在 `ccd9ccf` 的适用性

在 /tmp 提取 `ccd9ccf` 版本的目标文件，对本候选非重叠 diff 执行 `patch -p1 --dry-run --forward` 的离线适用性核对结果：

| 文件 | 本候选改动 | ccd9ccf 状态 | 适用性 / 重叠 |
| --- | --- | --- | --- |
| `src/wemm_embedding.cpp` | early config 按 gguf_source 走 `wemm_gguf_load_config` | #159/T54b `4ffc500` 已包含等价逻辑（624–634 行） | **重叠，已由主线覆盖；跳过该 hunk** |
| `src/wemm_gguf_source.cpp` | auxiliary/norm 严格 F32/F16/BF16 白名单，拒绝 IQ4_NL/IQ4_XS 漏检 | `ccd9ccf` 仍为旧 `if (mapping.auxiliary && quantized_type(info))`（IQ4 辅助张量仍会漏到解码阶段） | **仍适用，无重叠** |
| `tests/wemm_gguf_source_tests.cpp` | 新增 3 个 T53a 8b 检查（IQ4_NL/IQ4_XS aux 与 IQ4_NL 2-D 权重拒绝） | `ccd9ccf` 无这些检查 | 仍适用，dry-run 可应用；与 `src/wemm_gguf_source.cpp` 一同合入 |
| `src/gemma_gguf_converter.h` | F32 高精度注释、f32-gguf 列表 | `ccd9ccf` 仍为旧注释 | 仍适用，dry-run 可应用 |
| `src/gemma_gguf_converter.cpp` | F32 注释/诊断文案（功能上 F32 已支持） | `ccd9ccf` 仍为旧文案 | 仍适用；前两个 hunk 通过，末尾仅“文件末尾补换行”的 cosmetic hunk 在 ccd9ccf 不适用（可丢弃，不影响行为） |
| `tests/gemma_gguf_converter_tests.cpp` | 缓存键隔离加入 `f32-gguf` | `ccd9ccf` 无 f32 键检查 | 仍适用，dry-run 可应用 |
| `tests/gemma_gguf_blackbox_tests.cpp` | 可选 `GHOSTANE_GGUF_F32` 高精度源、F32 报告/计数断言 | `ccd9ccf` 无 F32 支持 | 仍适用，dry-run 可应用 |
| `CMakeLists.txt` | `GHOSTANE_GEMMA_GGUF_F32` 缓存变量 + `gemma_gguf_f32_blackbox` CTest | `ccd9ccf` 无该目标 | 仍适用，dry-run 以 +19 行偏移通过 |
| `README.md` | T53a 章节、F32 说明、测试列表条目 | `ccd9ccf` README 已继续增长，无 T53a 内容 | 仍适用；dry-run 通过（片段偏移 +57 行、1 处 fuzz），合并时按主线章节位置复核即可 |
| `tools/t53a_reference/*`（4 文件） | 外部独立清单/尺度扫描、真实进程采集、报告渲染、README | `ccd9ccf` 无同目录 | 新文件，无重叠，可直接携带 |
| `docs/evidence/t53a-*`（246 文件） | T53a 实机证据、日志、单测/F32 黑盒输出、本说明 | `ccd9ccf` 无同前缀 | 新文件，无重叠；注意其证据归属为原候选二进制（见第 1 节） |
| F32 只读派生源 `/Volumes/外挂/cache/ghostane-t53a-gguf/embeddinggemma-2-F32.gguf` | 仓库外 chmod 444 测试源（llama-quantize F16→F32，不入库） | 不在仓库/主线 | 供 `gemma_gguf_f32_blackbox` 复现时使用；不修改任何既有只读源 |

离线核对命令与结果：非重叠 patch dry-run 中 `CMakeLists.txt`（2/2，+19 行）、`README.md`（3/3，+57 行/fuzz 1）、`src/gemma_gguf_converter.h`（2/2）、`src/wemm_gguf_source.cpp`（1/1）、`tests/gemma_gguf_blackbox_tests.cpp`（1/1）、`tests/gemma_gguf_converter_tests.cpp`（1/1）、`tests/wemm_gguf_source_tests.cpp`（1/1）通过；`src/gemma_gguf_converter.cpp`（2/3，仅末尾换行 cosmetic hunk 不适用）。`src/wemm_embedding.cpp` 因与 #159 重叠单列，不纳入非重叠 patch。

## 3. 本次实际运行的验证命令与退出码（原候选）

- 真实进程总采集：`HOME=/tmp/ghostane-t53a-home CFFIXED_USER_HOME=/tmp/ghostane-t53a-home TMPDIR=/tmp/ghostane-t53a-tmp /usr/bin/python3 -B -u tools/t53a_reference/collect_evidence.py --exe build/ghost-ane-embed --cache-root /Volumes/外挂/cache/ghostane-t53a-cache --home-dir /tmp/ghostane-t53a-home --tmp-dir /tmp/ghostane-t53a-tmp --out-dir docs/evidence --clean-cache` → exit 0；stdout 末行：`WROTE t53a-gguf-cross-backend-fidelity.json all_pass=True sources=15/15 rejections=69/69 recovery=2/2 inputs_unchanged=True`。
- 渲染：`/usr/bin/python3 -B tools/t53a_reference/render_report.py --json docs/evidence/t53a-gguf-cross-backend-fidelity.json --out docs/evidence/t53a-gguf-cross-backend-fidelity.md` → exit 0（745 行）。
- F32 真实黑盒：`HOME=... TMPDIR=... ctest --test-dir build -R '^gemma_gguf_f32_blackbox$' -V` → exit 0；`87 checks, 0 failures`；44.22 s；日志 `docs/evidence/t53a-gguf-cross-backend-fidelity.gemma-f32-blackbox.txt`。
- 离线单测：`build/gemma_gguf_converter_tests` → exit 0，158 checks / 0 failures；`build/gemma_ud_mixed_tests` → exit 0，35 / 0；`build/wemm_gguf_source_tests` → exit 0，91 / 0；合并输出 `docs/evidence/t53a-gguf-cross-backend-fidelity.unit-tests.txt`。
- 只读/依赖：采集结束时 `ps -ax ... | grep -E 'ghost-ane-embed|ane_trace|collect_evidence'` → 无匹配（`NO_ANE_PROCS`）；`grep -iE 'python|NeuralEngine' docs/evidence/t53a-gguf-cross-backend-fidelity.otool-L.txt` → 无匹配（`NO_PYTHON_OR_PRIVATE_ANE_LINK`）。

## 4. 已知限制与未决事项

1. 证据属于原候选二进制 SHA `614e290d...`（基线 `92a0740`）；未在 `ccd9ccf` 上重新跑 ANE（按 lead 指示不再启动 ANE）。合并到 `ccd9ccf` 后若需以最终二进制哈希作为发布证据，应在新的独占 ANE 窗口重跑同一 collector（缓存根需清空；预计 Gemma 8 冷启动约 4–5 分钟 + WeMM 7 源约 2 分钟 + 拒绝约 1 分钟）。
2. 本候选的 `src/wemm_embedding.cpp` early-config 修复与主线 #159/T54b 重叠且已被主线覆盖；合入时只保留主线版本，不重复应用。
3. `src/wemm_gguf_source.cpp` 的 auxiliary IQ4 白名单修复与对应测试、F32 harness/文档/CMake/README 改动在 `ccd9ccf` 仍适用且无重叠；README 因主线新增章节需在最终合入时按主线位置重放。
4. T53a 证据为代表性源（Gemma 8 + WeMM 7），逐类型覆盖 11 种 GGML 类型；其余既有变体（如 Q4_K_M-mix-Q8_0、UD-Q4_K_XL/Q5_K_XL、官方 Q4_K_M/Q3_K_M 等）的历史实测证据仍见对应 T15/T16a/T16b/T16c/T26 文档，本次未重复冷启动。
