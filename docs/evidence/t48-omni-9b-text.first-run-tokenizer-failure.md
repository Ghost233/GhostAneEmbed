# T48 首轮实机验收失败留存 · Omni-9B 分词器 normalizer 失配

- 时间：2026-12-19 21:31–21:35（首轮冷启动服务 PID 11423，runner PID 11419；按精确 PID 终止，未完成长序列）
- 结论：首轮实机向量余弦 **0.976–0.990 < 0.999**，判定失败；根因不是 ANE/NN 数值，而是 `src/wemm_tokenizer.cpp` 硬编码旧 0.9B/3B/5B 的 `Replace(\n$,"") + 折叠换行` normalizer，丢弃了 9B 模板首尾换行 token。
- 处置：修复 `src/wemm_tokenizer.cpp` 按 `tokenizer.json.normalizer` 声明决定是否启用旧换行剥离；重新实机验收。本文件保留首轮已观测事实（首轮唯一冷启动日志随后被同名前缀复测覆盖）。

## 首轮冷启动与环境（实测）
- 冷启动就绪：`112.43 s`，`cache_hit=false` `cache_status=miss_prepared`，`peak_rss_mb=9151.2`，`cache_key=00ad560a9f22de81ac9598aaaeda5db6329f93657ffda7b0581627dd56bb4ace`。
- 身份：`/props model=wemm-embedding-omni-9b`、`function=wemm_ane_32l_h4096_64`、`modalities=["text","image","video","audio"]`；`vision/audio` probe 为 `available=true, state=unloaded`（T52a 通用媒体塔探针）。
- 布局日志：`wemm ANE trunk prepared: layers=32 (gdn=24 full_attention=8) kernels=116 profile=ane-fp16+cpu-fp32 ... ane_models=116`；`wemm ANE kernels: ... trunk_ane=32_layers_mixed_linear_mlp ... ane_models=116 cpu_mlp_down_layers=12`。

## 首轮向量失败（vs 官方 PyTorch CPU BF16）
| 用例 | 维度 | 参考 tokens（官方） | 引擎 tokens（首轮） | 首轮余弦 | 结果 |
| --- | ---: | ---: | ---: | ---: | :---: |
| short_en_weather | 64 | 15 | 13 | 0.9900360976 | FAIL |
| short_en_weather | 128 | 15 | 13 | 0.9860580573 | FAIL |
| short_en_weather | 256 | 15 | 13 | 0.9831944343 | FAIL |
| short_en_weather | 512 | 15 | 13 | 0.9799056191 | FAIL |
| short_en_weather | 1024 | 15 | 13 | 0.9783078363 | FAIL |
| short_en_weather | 2048 | 15 | 13 | 0.9764631575 | FAIL |
| short_en_weather | 4096 | 15 | 13 | 0.9771856050 | FAIL |
| short_zh_ai | 4096 | 20 | 18 | 0.9822492075 | FAIL |
| short_code_math | 4096 | 27 | 25 | 0.9896900204 | FAIL |
| len_512_en | 4096 | 512 | 510 | 0.9830706233 | FAIL |
| len_2048_mixed | 4096 | 2727 | 2725 | 0.9776752485 | FAIL |

全部 L2 范数 ≈1（0.9994–1.00046），但 token 数均少 2，直接对应解码器丢弃模板首尾各一个换行 token。

## 根因证据
- 官方 9B `tokenizer.json`：`"normalizer": {"type": "NFC"}`（仅 NFC）。
- 旧 0.9B/3B/5B `tokenizer.json`：`"normalizer": {"type":"Sequence","normalizers":[{"type":"Replace","pattern":{"Regex":"\\n$"},"content":""},{"type":"NFC"}]}`。
- 修复前 `WemmTokenizer::encode_prompt("What is the weather in Tokyo tomorrow?")` 输出 13 个 ID：`248045 846 198 3710 ... 30 248046 248077`（缺开头 198 与结尾 198）。
- 官方 AutoTokenizer 对同一渲染模板输出 15 个 ID：`198 248045 846 198 3710 ... 30 248046 198 248077`。
- 修复后离线逐 ID 对比 9B 官方 tokenizer：`short_en_weather=15`、`short_zh_ai=20`、`short_code_math=27`、`len_512_en=512`、`len_2048_mixed=2727`、`len_8192_en=8198`、`boundary_32768=32768`、`boundary_32769=32769` 全部与官方完全一致（`TOKENIZER_PARITY_OK`）。
