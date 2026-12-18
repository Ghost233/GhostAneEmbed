# T04 实例绑定与别名 · 验收证据

- 工单：GhostAneEmbed #4「[T04] 实例绑定与别名」（关联 Home Repo 总 issue #13；用户故事 2、18）。
- 工作目录：/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t04-instance-alias；分支 issue/4-t04-instance-alias；派单基准 HEAD 1e2b11ea9c07352e4fd7e5ef369613ecd14ba34370fcf5427edbd04bff190be8。
- 采集时间：2026-12-19 04:16–04:18（Asia/Shanghai），本机真实引擎进程黑盒采集，最终代码运行。
- 结论：**通过**。无模型单元测试 instance_alias 57/57 checks；真实双进程黑盒 **69/69 checks，0 failures，result=pass**；快速 CTest 子集 7/7 通过。

## 1. 契约与实现范围

- -a / --alias：仅服务模式（与 --self-check / --chunk-state-check 同用退出码 2）。非空、不得含 ASCII 控制字符（含 \n/\r/\t/DEL）、C1 控制字符、Unicode 行/段分隔符（U+2028/U+2029）或非法 UTF-8；纯空白视为空；重复 -a/--alias 拒绝；均退出码 2 且 stderr 指明 --alias。复用 src/utf8.h 的严格 UTF-8 校验。
- GET /props、GET /v1/models：对外 id/model 绑定本实例别名（未指定别名时为底层规范模型 ID）；新增 alias（未指定时为空串）与 underlying_model（始终为真实规范模型 ID：Gemma embeddinggemma-2，WeMM wemm-embedding-omni-0.9b），保留底层真实模型信息。
- POST /v1/embeddings：成功响应 model 始终为本实例对外 ID（匹配请求或省略 model）；显式 model 必须等于该对外 ID。不匹配（交叉别名、别名实例传底层规范名、未知名称）在进入嵌入后端前即返回 HTTP 400 JSON 错误，错误文本含请求名、仅服务的模型/别名、only serves 与 never hot-switches，无 data/向量；不触发热切换、不加载其他模型。null/空串仍以 400 拒绝。
- IndexSignature / preimage 仍以底层规范模型 metadata.model 等计价；别名不改变签名。未修改 src/gemma_embedding.mm、src/wemm_embedding.cpp 内部逻辑；未引入新 JSON 解析器（HTTP 用 src/json.{h,cpp} 严格解析，测试报告用现有 ghostane::json）。

## 2. 输入、环境与实际档位

模型源目录只读，引擎只读访问；隔离的 HOME/TMPDIR/日志均在 /tmp/ghostane-t04-final-run，缓存写入只发生在显式 --cache-dir。

| 项目 | 实例 A（EmbeddingGemma 2） | 实例 B（WeMM-Embedding-Omni-0.9B） |
| --- | --- | --- |
| 模型目录（只读输入） | /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane（EmbeddingGemma2Text.mlpackage + embeddings.bf16 + tokenizer.json；视觉包存在但仅按需懒加载） | /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official（config.json、model.safetensors、tokenizer.json） |
| 预热点缓存（--cache-dir） | /Volumes/外挂/cache/ghostane-wave5-main-cache（日志 coreml cache decision=hit action=load compile_calls=0） | /Volumes/外挂/cache/ghostane-t23-cache（日志 cache_hit=true cache_status=hit；该预热目录保存 WeMM prepared FP16 blobs；wave5-main-cache 仅含 Gemma coreml 条目） |
| 对外别名 / CLI 写法 | gemma-a（-a gemma-a） | wemm-b（--alias wemm-b） |
| 端口 / PID（初次） | 53453 / 61197；就绪 65835 ms（加载期观测 2766 次 503 loading） | 53454 / 61198；就绪 8884 ms（加载期观测 372 次 503 loading） |
| 独立重启实例 | gemma-restarted：别名 gemma-a，端口 49310，PID 64615，就绪 67709 ms | 停 WeMM 后由重启的 Gemma 继续服务 |
| /props 对外字段 | id/model/alias=gemma-a，underlying_model=embeddinggemma-2，output_dimensions=768，mrl_dimensions=[128,256,512,768]，modalities=[text,image] | id/model/alias=wemm-b，underlying_model=wemm-embedding-omni-0.9b，output_dimensions=1024，mrl_dimensions=[]，modalities=[text]，normalization=bf16_prefix |
| 实际档位 / 设备 | requested_quant=original，source_dtype=fp16-mlprogram+bf16-embedding-table，effective_profile/profile=fp16，compute_units=cpuAndNeuralEngine（embed_64 ML Program，日志 compute plan neural_engine ops=4321 weight=1.000000） | requested_quant=original，source_dtype=bf16-safetensors，effective_profile/profile=ane-fp16+cpu-fp32，compute_units=privateANE+CPU，ane_trunk_layers=24，ane_kernels=96，formal_ane_success=true（GDN 递推/注意力 softmax/归一化等 CPU FP32 辅助） |
| 响应向量（同输入 hello world） | 768 维有限值，L2 范数在 1±1e-4 内，匹配别名与省略 model 向量逐元素一致 | 1024 维有限值，L2 范数在 1±0.005 内，匹配别名与省略 model 向量逐元素一致 |

- 进程 gemma-initial：pid 61197，port 53453，alias gemma-a，ready_ms 65835，args -m /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane -a gemma-a --host 127.0.0.1 --port 53453 --cache-dir /Volumes/外挂/cache/ghostane-wave5-main-cache，log /tmp/ghostane-t04-final-run/gemma-initial.log
- 进程 wemm：pid 61198，port 53454，alias wemm-b，ready_ms 8884，args -m /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official --alias wemm-b --host 127.0.0.1 --port 53454 --cache-dir /Volumes/外挂/cache/ghostane-t23-cache，log /tmp/ghostane-t04-final-run/wemm.log
- 进程 gemma-restarted：pid 64615，port 49310，alias gemma-a，ready_ms 67709，args -m /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane --alias gemma-a --host 127.0.0.1 --port 49310 --cache-dir /Volumes/外挂/cache/ghostane-wave5-main-cache，log /tmp/ghostane-t04-final-run/gemma-restarted.log

## 3. 验收命令与真实退出码

| 命令（workdir 为上述工作目录） | 真实退出码 | 结果摘要 / 证据 |
| --- | --- | --- |
| cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_OBJCXX_COMPILER_LAUNCHER=ccache -DBUILD_TESTING=ON | 0 | 配置成功 |
| cmake --build build --target instance_alias_tests instance_alias_blackbox_tests ghost-ane-embed embedding_http_tests model_metadata_tests ... -j 18 | 0 | 构建全部目标无错误；embedding_blackbox_tests、wemm_serving_tests 也仅编译验证（exit 0） |
| ./build/ghost-ane-embed --help | 0 | 含 -a, --alias <name>、underlying_model、never hot-switches、退出码 2 校验说明；见 t04-instance-alias.help.txt |
| ./build/instance_alias_tests | 0 | 57 checks, 0 failures；见 t04-instance-alias.unit-tests.txt |
| GHOSTANE_T04_WORK_DIR=/tmp/ghostane-t04-final-run GHOSTANE_T04_GEMMA_CACHE=/Volumes/外挂/cache/ghostane-wave5-main-cache GHOSTANE_T04_WEMM_CACHE=/Volumes/外挂/cache/ghostane-t23-cache GHOSTANE_T04_REPORT=/tmp/t04-final-report.json ./build/instance_alias_blackbox_tests ./build/ghost-ane-embed /Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official | 0 | **69 checks, 0 failures**；逐项 stdout 见 t04-instance-alias.blackbox-tests.txt，完整报告 t04-instance-alias.json |
| ctest --test-dir build -R '^(blackbox|embedding_http|model_metadata|gemma_cache|ane_quant|wemm_unit|instance_alias)$' --output-on-failure | 0 | 7/7 通过（含 blackbox/instance_alias），见 t04-instance-alias.ctest-quick.txt |
| ./build/embedding_http_tests | 0 | 117 checks, 0 failures（回归；含更新后的 model 绑定/拒绝断言） |
| ./build/model_metadata_tests | 0 | 100 checks, 0 failures（回归；默认元数据兼容） |
| ./build/ane_quant_tests | 0 | 97 checks, 0 failures（秒级回归） |
| ./build/gemma_cache_tests | 0 | 85 checks, 0 failures（秒级回归） |
| ./build/wemm_tests | 0 | 54 checks, 0 failures（秒级回归） |

回归单测完整输出见 t04-instance-alias.regression-unit-tests.txt。未按派单要求重跑耗时历史大黑盒（gemma_cache_blackbox、gemma_vision_blackbox、ane_quant_blackbox、embedding_blackbox、wemm_serving）；其中 embedding_blackbox_tests.cpp / wemm_serving_tests.cpp 中原依赖“任意 model 字符串回显”的旧断言已随契约更新为“匹配规范模型名 200 + 不匹配 400 拒绝且不热切换”，两者编译通过，待 lead 合入后统一运行。

## 4. 验收项摘要（逐项输入/预期/实际）

| 验收项 | 输入 | 预期 | 实际结果 |
| --- | --- | --- | --- |
| cli-help-documents-alias | --help | 退出 0，列明 -a, --alias <name>、underlying_model、never hot-switches 与退出码 2 | 退出 0；四项文本均出现 |
| cli-alias-missing-value | -a 无值 | 退出码 2，错误含 requires a value / alias | 退出码 2；stderr: option '-a' requires a value (alias must be non-empty) |
| cli-alias-empty | --alias 空串 | 退出码 2，错误提及 alias/empty | 退出码 2；stderr: option '--alias' requires a value (alias must be non-empty) |
| cli-alias-whitespace-only | --alias 三个空格 | 退出码 2，纯空白视为空 | 退出码 2；stderr: alias must not be empty or whitespace-only |
| cli-alias-newline | --alias 含换行 | 退出码 2，控制字符/换行被拒 | 退出码 2；stderr: alias must not contain control characters or line breaks |
| cli-alias-carriage-return | -a 含 CR | 退出码 2，CR 被拒 | 退出码 2；同 control characters/line breaks 诊断 |
| cli-alias-tab | --alias 含 TAB | 退出码 2，TAB 被拒 | 退出码 2；同 control characters/line breaks 诊断 |
| cli-alias-duplicate | -a gemma-a --alias wemm-b | 退出码 2，重复参数被拒 | 退出码 2；stderr: option '--alias' cannot be given more than once |
| cli-alias-outside-serving | --self-check -m <gemma> --alias gemma-a | 退出码 2，仅服务模式允许 | 退出码 2；stderr: option '--alias' is only valid in serving mode |
| both-instances-ready | 同时启动 gemma-a(port 53453) 与 wemm-b(port 53454) | 两进程不同 PID/端口/别名，均 /health 200 ok | 都 ready；PID 61197/61198；ready_ms 65835/8884；loading 503 样本 2766/372 |
| gemma-initial-props | GET /props on gemma-a | id/model=gemma-a，alias=gemma-a，underlying_model=embeddinggemma-2，768 维，含签名 | 200；id/model/alias/underlying_model 符合；output_dimensions=768；index_signature 存在 |
| gemma-initial-models | GET /v1/models on gemma-a | data[0] 同能力文档，id/model=gemma-a，underlying_model=embeddinggemma-2 | 200；data[0] 字段一致，index_signature 与 /props 相同 |
| wemm-props | GET /props on wemm-b | id/model=wemm-b，alias=wemm-b，underlying_model=wemm-embedding-omni-0.9b，1024 维 | 200；字段符合；profile=ane-fp16+cpu-fp32；mrl_dimensions=[] |
| wemm-models | GET /v1/models on wemm-b | data[0].id/model=wemm-b，underlying_model=wemm-embedding-omni-0.9b | 200；字段一致，签名与 /props 相同 |
| gemma-encode-alias | POST /v1/embeddings input=hello world model=gemma-a | 200，model=gemma-a，768 维有限向量，L2≈1 | 200；model=gemma-a；dimensions=768；768 个有限值；L2 误差 ≤1e-4 |
| gemma-encode-omitted-model | 同上省略 model | 200，model=gemma-a，768 维 | 200；model=gemma-a；L2 误差 ≤1e-4；与显式别名向量逐元素一致 |
| wemm-encode-alias | POST /v1/embeddings input=hello world model=wemm-b | 200，model=wemm-b，1024 维有限向量，L2≈1 | 200；model=wemm-b；dimensions=1024；1024 个有限值；L2 误差 ≤0.005 |
| wemm-encode-omitted-model | 同上省略 model | 200，model=wemm-b，1024 维 | 200；model=wemm-b；与显式别名向量逐元素一致 |
| gemma-reject-cross-alias-wemm-b | gemma-a 实例 POST model=wemm-b | HTTP 400 明确拒绝，说明只服务 gemma-a，不热切换，无 data | 400；error 含 wemm-b、gemma-a、only serves、never hot-switches；无 data/embedding |
| gemma-reject-underlying-canonical-id | gemma-a 实例 POST model=embeddinggemma-2 | HTTP 400（别名实例只接受其别名） | 400；错误说明 instance alias gemma-a / underlying model embeddinggemma-2 且只服务 gemma-a |
| gemma-reject-unknown-model | gemma-a 实例 POST model=unknown-model | HTTP 400 拒绝 | 400；错误含 unknown-model、gemma-a、only serves、never hot-switches |
| wemm-reject-cross-alias-gemma-a | wemm-b 实例 POST model=gemma-a | HTTP 400 拒绝，说明只服务 wemm-b | 400；error 含 gemma-a、wemm-b、only serves、never hot-switches；无 data |
| wemm-reject-underlying-canonical-id | wemm-b 实例 POST model=wemm-embedding-omni-0.9b | HTTP 400（别名实例只接受其别名） | 400；错误说明别名 wemm-b 与底层规范名且只服务 wemm-b |
| gemma-no-hot-switch-after-rejections | 多次错误 model 请求后检查 gemma-initial 进程/日志 | 同一 PID 存活；ready 日志恰 1 行；日志无 WeMM 模型/加载 | pid 61197 alive=true；ready_lines before/after=1/1；log_contains_foreign_model=false |
| wemm-no-hot-switch-after-rejections | 错误 model 请求后检查 wemm 进程/日志 | 同一 PID 存活；ready 日志恰 1 行；日志无 Gemma 规范模型 | pid 61198 alive=true；ready_lines before/after=1/1；log_contains_foreign_model=false |
| gemma-log-silent-on-rejections | 拒绝请求前后 gemma 日志字节数 | 无新增字节（未加载/编译其他模型） | bytes_before=bytes_after（2553）；无请求日志 |
| wemm-log-silent-on-rejections | 拒绝请求前后 wemm 日志字节数 | 无新增字节 | bytes_before=bytes_after（12077）；拒绝未进入后端 |
| gemma-stable-after-rejections | 拒绝后再次 POST model=gemma-a | 200，向量与基线逐元素一致 | 200；max_abs_diff=0；L2≈1 |
| wemm-stable-after-rejections | 拒绝后再次 POST model=wemm-b | 200，向量与基线逐元素一致 | 200；max_abs_diff=0；L2≈1 |
| gemma-props-unchanged-after-rejections | 拒绝后 GET /props gemma-a | 与初始响应逐字节一致 | 200；body_identical=true |
| gemma-models-unchanged-after-rejections | 拒绝后 GET /v1/models gemma-a | 与初始响应逐字节一致 | 200；body_identical=true |
| wemm-props-unchanged-after-rejections | 拒绝后 GET /props wemm-b | 与初始响应逐字节一致 | 200；body_identical=true |
| wemm-models-unchanged-after-rejections | 拒绝后 GET /v1/models wemm-b | 与初始响应逐字节一致 | 200；body_identical=true |
| stop-gemma-clean | SIGTERM gemma-initial pid 61197 | 优雅退出码 0；端口 53453 关闭 | exit=0；port_closed=true |
| wemm-health-after-gemma-stop | 停 gemma-a 后 GET /health wemm-b | 200 ok | 200 {status:ok} |
| wemm-props-after-gemma-stop | 停 gemma-a 后 GET /props wemm-b | 仍为 wemm-b / underlying WeMM / 1024 维 | 200；字段符合 |
| wemm-encode-after-gemma-stop | 停 gemma-a 后 POST model=wemm-b 同输入 | 200，向量稳定 | 200；max_abs_diff=0；L2≈1 |
| wemm-encode-omitted-after-gemma-stop | 停 gemma-a 后省略 model | 200 model=wemm-b | 200；model=wemm-b；1024 维有限向量 |
| wemm-reject-gemma-a-after-gemma-stop | 停 gemma-a 后 POST model=gemma-a 到 wemm-b | 仍 400 拒绝，不热切换 | 400；error 含 gemma-a/wemm-b/only serves/never hot-switches |
| wemm-no-hot-switch-after-gemma-stop | 停 gemma-a 并拒绝 gemma-a 请求后检查 wemm | 同一 PID；ready 日志 1 行；无 Gemma 模型/加载 | pid 61198 alive=true；ready 1/1；foreign=false |
| gemma-restart-ready | 另起独立 gemma-a 进程：新 PID/新端口，同一别名/缓存，同时 wemm-b 仍在运行 | 健康就绪；新 PID 与原 Gemma、WeMM 均不同 | ready=true；pid 64615；port 49310；ready_ms 67709；loading 503 样本 4151；三者 PID 不同 |
| gemma-restarted-props | 重启 gemma-a GET /props | id/model/alias=gemma-a，underlying_model=embeddinggemma-2，768 维 | 200；字段符合；签名存在 |
| gemma-restarted-models | 重启 gemma-a GET /v1/models | data[0] 绑定一致 | 200；字段一致 |
| gemma-restarted-metadata-matches-initial | 比较重启实例与初次实例 /props、/v1/models 原始响应 | 字节一致（别名绑定不随端口/重启改变） | props_identical=true；models_identical=true |
| gemma-restarted-encode-alias | 重启 gemma-a POST model=gemma-a | 200，model=gemma-a，768 维 | 200；max_abs_diff=0 相对初始基线；L2≈1 |
| gemma-restarted-encode-omitted | 重启 gemma-a 省略 model | 200，model=gemma-a | 200；768 维有限向量；model=gemma-a |
| wemm-encode-while-gemma-restarted | 重启 gemma-a 运行期间 POST model=wemm-b 到 wemm-b | 200，向量稳定 | 200；max_abs_diff=0；L2≈1 |
| gemma-restarted-reject-wemm-b | 重启 gemma-a POST model=wemm-b | 400 拒绝，只服务 gemma-a | 400；error 含 wemm-b/gemma-a/only serves/never hot-switches |
| gemma-restarted-reject-underlying-id | 重启 gemma-a POST model=embeddinggemma-2 | 400 拒绝 | 400；error 含底层规范名但仍只服务 gemma-a |
| gemma-restarted-no-hot-switch | 拒绝请求后检查重启 gemma 进程与日志 | PID 64615 存活；ready 恰 1 行；无 WeMM 加载 | pid 64615 alive=true；ready 1/1；foreign=false |
| stop-wemm-clean | SIGTERM wemm pid 61198 | 退出码 0；端口 53454 关闭 | exit=0；port_closed=true |
| gemma-health-after-wemm-stop | 停 wemm-b 后 GET /health 重启 gemma-a | 200 ok | 200 {status:ok} |
| gemma-props-after-wemm-stop | 停 wemm-b 后 GET /props gemma-a | 别名/底层信息不变 | 200；字段符合 |
| gemma-encode-after-wemm-stop | 停 wemm-b 后 POST model=gemma-a 同输入 | 200，向量稳定 | 200；max_abs_diff=0；L2≈1 |
| gemma-encode-omitted-after-wemm-stop | 停 wemm-b 后省略 model | 200 model=gemma-a | 200；model=gemma-a；768 维有限向量 |
| gemma-reject-wemm-b-after-wemm-stop | 停 wemm-b 后 POST model=wemm-b 到 gemma-a | 仍 400 拒绝 | 400；error 含 wemm-b/gemma-a/only serves/never hot-switches |
| gemma-restarted-no-hot-switch-after-wemm-stop | 停 wemm-b 并拒绝 wemm-b 后检查重启 gemma | PID 存活；ready 1 行；无 WeMM 模型/加载 | pid 64615 alive=true；ready 1/1；foreign=false |
| gemma-props-unchanged-after-wemm-stop | 停 wemm-b 后 GET /props gemma-a | 与初始 /props 逐字节一致 | 200；body_identical=true |
| stop-gemma-restarted-clean | SIGTERM gemma-restarted pid 64615 | 优雅退出码 0；端口 49310 关闭 | exit=0；port_closed=true |
| gemma-encode-after-rejections | POST /v1/embeddings on gemma-a instance (port 53453) body={"input":"hello world","model":"gemma-a"} | HTTP 200; model='gemma-a'; dimensions=768; data[0].embedding has 768 finite values; L2 norm within 0.000100 of 1 | status=200; model='gemma-a'; dimensions=768; embedding_length=768; all_finite=true; l2_norm=1.000000; body={"model":"gemma-a","dimensions":768,"normalization":"l2","requested_quant":"original","source_dtype":"fp16-mlprogram+bf16-embedding-table","effective_profile":"fp16","profile":"fp16","weight_conversion":"source-fp16-passthrough-no-requantization","index_signature":"0eef29abb723974fdad0778fd1c15932f79d6047deff01e …（截断，完整见 JSON） |
| gemma-omitted-matches-alias | gemma-a explicit alias vs omitted model on same input | HTTP 200 embedding matches the instance baseline vector (max element diff <= 1e-6) | status=200; model='gemma-a'; length=768; max_abs_diff=0.000000 |
| gemma-restarted-vector-stable | restarted gemma-a explicit alias vs initial gemma-a vector | HTTP 200 embedding matches the instance baseline vector (max element diff <= 1e-6) | status=200; model='gemma-a'; length=768; max_abs_diff=0.000000 |
| gemma-vector-stable-after-wemm-stop | restarted gemma-a encode after wemm-b process stopped | HTTP 200 embedding matches the instance baseline vector (max element diff <= 1e-6) | status=200; model='gemma-a'; length=768; max_abs_diff=0.000000 |
| props-models-signature-consistent-gemma | compare index_signature from gemma-initial /props and /v1/models | both endpoints report the same underlying-model index signature | props_signature=0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403; models_signature=0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403 |
| props-models-signature-consistent-wemm | compare index_signature from wemm /props and /v1/models | both endpoints report the same underlying-model index signature | props_signature=efe0c60bcebf5293c8da80e1d5f29b4a52580ea275249fb5753f70d3bf22b60e; models_signature=efe0c60bcebf5293c8da80e1d5f29b4a52580ea275249fb5753f70d3bf22b60e |
| wemm-encode-after-rejections | POST /v1/embeddings on wemm-b instance (port 53454) body={"input":"hello world","model":"wemm-b"} | HTTP 200; model='wemm-b'; dimensions=1024; data[0].embedding has 1024 finite values; L2 norm within 0.005000 of 1 | status=200; model='wemm-b'; dimensions=1024; embedding_length=1024; all_finite=true; l2_norm=0.999969; body={"model":"wemm-b","dimensions":1024,"normalization":"bf16_prefix","requested_quant":"original","source_dtype":"bf16-safetensors","effective_profile":"ane-fp16+cpu-fp32","profile":"ane-fp16+cpu-fp32","weight_conversion":"bf16-source-to-required-ane-fp16-no-lower-bit-requant","index_signature":"efe0c60bcebf5293c8 …（截断，完整见 JSON） |
| wemm-omitted-matches-alias | wemm-b explicit alias vs omitted model on same input | HTTP 200 embedding matches the instance baseline vector (max element diff <= 1e-6) | status=200; model='wemm-b'; length=1024; max_abs_diff=0.000000 |
| wemm-stable-while-gemma-restarted | wemm-b encode while restarted gemma-a also runs | HTTP 200 embedding matches the instance baseline vector (max element diff <= 1e-6) | status=200; model='wemm-b'; length=1024; max_abs_diff=0.000000 |
| wemm-vector-stable-after-gemma-stop | wemm-b encode after gemma-a process stopped | HTTP 200 embedding matches the instance baseline vector (max element diff <= 1e-6) | status=200; model='wemm-b'; length=1024; max_abs_diff=0.000000 |

全部 69 项逐项原始记录（含完整 HTTP 响应体、日志字节数、向量范数等）保存在 t04-instance-alias.json 的 checks 数组（字段：id、kind、input、expected、actual、passed），services 数组记录 PID/端口/别名/模型目录/缓存/隔离 HOME/TMPDIR/日志/启动耗时/完整 argv。

## 5. 证据文件

- t04-instance-alias.json：机器可读逐项报告（69 checks，summary pass）。
- t04-instance-alias.blackbox-tests.txt：最终双进程黑盒 stdout（69 项 ok，0 failures）。
- t04-instance-alias.unit-tests.txt：instance_alias_tests 57 checks ok。
- t04-instance-alias.regression-unit-tests.txt：embedding_http_tests 117/117 与 model_metadata_tests 100/100。
- t04-instance-alias.ctest-quick.txt：快速 CTest 子集 7/7 通过。
- t04-instance-alias.help.txt：最终二进制 --help 输出（exit 0）。
- t04-instance-alias.service-gemma-initial.log、t04-instance-alias.service-gemma-restarted.log、t04-instance-alias.service-wemm.log：真实服务进程合并 stdout/stderr 日志（含 alias 启动行、缓存命中、实际档位、ANE/CPU 分工与请求日志）。

## 6. 简化与边界检查（simplify-design）

- 复用既有 utf8::is_valid / utf8::next_code_point（src/utf8.h）替代重复手写 UTF-8 解码；别名校验仅保留在 src/cli.cpp 单一入口。
- 复用既有 ModelMetadata / render_model_* / HTTP handler 路径：新增 ModelMetadata.alias 与 exposed_model_id()；请求期只在栈上拷贝 metadata 注入别名，不修改引擎已加载 metadata，不新增模型注册表或热切换路径。错误沿用既有 json_error 字符串格式与 400 分类。
- 没有新增字段驱动状态机、缓存键或 IndexSignature 变化；底层规范模型信息通过 underlying_model/alias 保留。未改动引擎内部与缓存格式。
- 定向验证：最终代码重新构建并运行 instance_alias_tests、快速 CTest、最终双进程黑盒（均使用最终二进制）。
