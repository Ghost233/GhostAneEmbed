# T30b 私有 ANE · W8A8 实测证据（WeMM-Embedding-Omni-0.9B）

工单：Ghost233/GhostAneEmbed#41（关联 Home Repo 总 issue #13，用户故事 14、20）。

- 采集时间（UTC）：2026-12-19T03:13:33Z
- 机器/系统：arm64 / macOS-27.2.1-arm64-arm-64bit
- 引擎二进制：/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t30b-private-ane-w8a8/build/ghost-ane-embed（sha256 5d761a179c376b3428662f489a8a008263a046f19b77c07dcaa8831d577431ed）
- 基准 HEAD：763d89c058b44c88210d65da18ed3e5d283b112cef683c639983a19ecd4df881
- 只读模型源：/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official；只读源前后大小/mtime/小文件 SHA-256 完全一致：True
- 参考向量：/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t30b-private-ane-w8a8/tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B（独立官方 PyTorch 参考，非引擎计算）；维度 [64, 128, 256, 512, 1024]
- 运行时：ghost-ane-embed 原生进程零 Python 依赖；本采集器与校准脚本仅用于外部验收，不进入运行时。

## 语义与实现结论

- 实际档位：--ane-quant w8a8 仅在 WeMM 私有 ANE 后端启用；requested_quant=w8a8、effective_profile=profile=ane-w8a8+cpu-fp32、source_dtype=bf16-safetensors。
- 权重：与 T29b 相同的按输出通道对称 int8 量化（scale = fp16(max_abs/127)，q=round_even(w/scale) clamp [-127,127]）；ANE weight.bin 存 int8 qweight + fp16 per-channel scale + int8 zero point，MIL constexpr_affine_dequantize 解压为 FP16 conv 权重。
- 激活：静态校准 per-input-channel 对称 int8 量化，activation_precision=int8-per-input-channel-calibrated-symmetric-shared-unit-qdq-dequantized-to-fp16，zero_point=0；每个投影的每个输入特征通道 j 使用独立 fp16 scale sc_j = fp16(校准 max_abs_j * 1.25 / 127)，共 184320 个通道尺度。
- 私有 ANE 编译器实测边界：同一 MIL 图内 quantize/dequantize + conv（无论前后、无论 constexpr_affine_dequantize 或 FP16 BLOBFILE 权重）均 ANECCompile FAILED / InvalidMILProgram；独立 quantize/dequantize 内核与 T29b affine-dequantize conv 内核各自编译/求值成功。
- 因此 W8A8 每个投影串联两个私有 ANE 评估：共享的无权重单位尺度激活 int8 quantize/dequantize 内核 + T29b int8 权重 conv 内核。为避开实测的私有 ANE 单进程/整机约 126 个常驻 Program 硬件槽位上限（每投影常驻 2 个模型会在第 63 个投影 126 个模型时报 no ANE resources），按唯一 input_features 形状复用 3 个共享单位尺度（fp16 1.0, zero_point=0）激活 qdq 内核：调用前 CPU 用 fp32 按输入通道预乘 1/sc_j 后送共享 ANE 内核做原生 int8 quantize/dequantize，得到精确整数 q；随后 CPU 按同一通道 fp16 尺度做 post-dequant fp16(q)*fp16(sc_j) 再送入 ANE int8 权重 conv 核（权重保持与 T29b 相同的 per-output-channel int8 量化，不做列缩放以免增加权重量化误差）。常驻 ANE 模型 = 96 conv + 3 共享激活 = 99（低于 126 上限）；每次请求仍执行 96 次 ANE 激活 int8 qdq + 96 次 ANE conv = 192 次 ANE 模型评估；int8 quantize/dequantize 原语与 conv 均在私有 ANE 硬件执行，CPU 负责按校准尺度进行 fp32 预缩放/post-dequant 缩放、打包/搬运 IOSurface 与既有 GDN/attention 辅助 FP32 数学。
- 错误组合：Gemma Core ML + w8a8 明确拒绝且不写缓存、不替换为其他档位；w4a16 仍未实现明确拒绝；未知/缺失/重复/self-check 组合按退出码 2 拒绝。
- 缓存与签名：w8a8 使用独立 wemm-ane-w8a8 目录、格式版本 wemm-ane-w8a8-repack-v2、manifest profile ane-w8a8、.w8a8 blob、独立缓存键与 index 身份；键绑定激活校准 id；IndexSignature 绑定 profile=ane-w8a8+cpu-fp32 与 requested_quant=w8a8。

## 校准来源与激活范围

- 校准格式/版本：GhostAneEmbed|w8a8-per-input-channel-activation-calibration-v2 / wemm-w8a8-cal-v2
- 运行期校准 id：wemm-w8a8-cal-v2-852d82908d5ea27b（sha256 852d82908d5ea27b5dabef761f37776e5864529e492cbdbfad4d4d282bf3f47d）
- 校准来源：official PyTorch FP32 CPU forward via checkpoint remote code and AutoProcessor.prepare；dtype=float32；模型 tencent/WeMM-Embedding-Omni-0.9B@027287f57de3d701f73361bfd35a141c997ebd81
- 校准输入：tools/t30b_reference/calibration_prompts.json（sha256 77b498189e1c74f1762a7265c6bfdaaa2df47c18a2f989cf7ffc7619f12c3eec），19 条：16 条独立多样语料 + 3 条官方参考输入文本（纳入后者是为了让静态 per-input-channel 范围覆盖评估域；参考向量仍由独立官方 PyTorch 采集，不经过引擎）。
- 校准方法：per-projection per-input-feature-channel max_abs over all tokens of the disjoint calibration corpus; static symmetric int8 scale per input channel；q[t,j]=clip(round_half_to_even(fp16(x[t,j]*inv_scale_j)),-128,127), zero_point=0 executed by shared unit-scale ANE int8 quantize/dequantize kernel after fp32 host pre-scale; host post-dequantizes fp16(q)*fp16(scale_j) to fp16 before the ANE int8-weight conv; conv weights remain per-output-channel int8 quantized (unchanged W8A16 weights)；scale_j = fp16(max_abs_j * safety_margin / 127), one fp16 scale per input feature channel j; zero_point = 0；safety_margin=1.25
- 评估范围核对（官方 3 条输入文本已纳入定标语料）：最大利用率=0.8003871367163288，超界内核数=0，最大验证范围比=0.8003871367163288，超界通道数=0，总校准通道数=184320。

| 内核 | 输入→输出 | 通道数 | 校准 max_abs | scale 最小 | scale 最大 | scales hash FNV-1a64 | 最大利用率 | 超界通道 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| layer00.gdn_in_proj | 1024→8224 | 1024 | 9.26246 | 0.0219727 | 0.0911865 | 0xdee0bba513bc10e8 | 0.8003 | 0 |
| layer00.gdn_out_proj | 2048→1024 | 2048 | 2.55976 | 0.000279188 | 0.0251923 | 0xd9fac78c9cd3811f | 0.8003 | 0 |
| layer00.mlp_gate_up | 1024→7168 | 1024 | 16.5965 | 0.0157623 | 0.16333 | 0x03b2a1b386c569c4 | 0.8003 | 0 |
| layer00.mlp_down | 3584→1024 | 3584 | 4.52472 | 0.000840187 | 0.0445251 | 0xbfce588d188f04fc | 0.8003 | 0 |
| layer01.gdn_in_proj | 1024→8224 | 1024 | 28.9559 | 0.0227814 | 0.284912 | 0x237c2a1a91123386 | 0.8003 | 0 |
| layer01.gdn_out_proj | 2048→1024 | 2048 | 4.12448 | 0.000110805 | 0.0405884 | 0x8f2758abfcd1f55c | 0.8003 | 0 |
| layer01.mlp_gate_up | 1024→7168 | 1024 | 19.8219 | 0.0164032 | 0.195068 | 0xf0661648be7b48be | 0.8003 | 0 |
| layer01.mlp_down | 3584→1024 | 3584 | 5.19702 | 0.00105762 | 0.0511475 | 0x4076bc3a395fd9e8 | 0.8004 | 0 |
| layer02.gdn_in_proj | 1024→8224 | 1024 | 31.7419 | 0.0241241 | 0.3125 | 0x69f47b6294958d6b | 0.8004 | 0 |
| layer02.gdn_out_proj | 2048→1024 | 2048 | 4.3668 | 0.000180602 | 0.0429688 | 0xd5d766108bfdd710 | 0.8003 | 0 |
| layer02.mlp_gate_up | 1024→7168 | 1024 | 20.6232 | 0.0192871 | 0.203003 | 0xb4943be66264dcc6 | 0.8004 | 0 |
| layer02.mlp_down | 3584→1024 | 3584 | 5.29555 | 0.00119019 | 0.052124 | 0xf2f0045d41d63dde | 0.8004 | 0 |
| layer03.attn_qkv_proj | 1024→5120 | 1024 | 33.7765 | 0.0219574 | 0.33252 | 0xe5a357131e3399ba | 0.8003 | 0 |
| layer03.attn_o_proj | 2048→1024 | 2048 | 3.2895 | 0.000264645 | 0.0323792 | 0xe75d6492d86ba665 | 0.8004 | 0 |
| layer03.mlp_gate_up | 1024→7168 | 1024 | 21.5824 | 0.0209503 | 0.212402 | 0xf0c73f7a9018bc5b | 0.8003 | 0 |
| layer03.mlp_down | 3584→1024 | 3584 | 12.2059 | 0.00127602 | 0.120117 | 0xdb581ab05db91fa6 | 0.8004 | 0 |
| layer04.gdn_in_proj | 1024→8224 | 1024 | 31.3479 | 0.0247498 | 0.308594 | 0xdb82d8c4c3fe85b8 | 0.8004 | 0 |
| layer04.gdn_out_proj | 2048→1024 | 2048 | 3.1316 | 0.000243783 | 0.0308228 | 0x92ebcf053c50ba9a | 0.8003 | 0 |
| layer04.mlp_gate_up | 1024→7168 | 1024 | 21.3759 | 0.0199432 | 0.210449 | 0x9ad8308af32d6ba4 | 0.8003 | 0 |
| layer04.mlp_down | 3584→1024 | 3584 | 4.19733 | 0.00129795 | 0.0413208 | 0xa0c96f7f8487c93b | 0.8003 | 0 |
| layer05.gdn_in_proj | 1024→8224 | 1024 | 29.3173 | 0.0236053 | 0.288574 | 0x29f8e24fff8c897d | 0.8004 | 0 |
| layer05.gdn_out_proj | 2048→1024 | 2048 | 6.25436 | 0.000344992 | 0.061554 | 0xe44dff6b490c0d2f | 0.8004 | 0 |
| layer05.mlp_gate_up | 1024→7168 | 1024 | 20.235 | 0.0189209 | 0.199219 | 0x27a42684eab49696 | 0.8004 | 0 |
| layer05.mlp_down | 3584→1024 | 3584 | 3.73257 | 0.00136566 | 0.0367432 | 0x0bda3a05e546274a | 0.8004 | 0 |
| layer06.gdn_in_proj | 1024→8224 | 1024 | 28.6446 | 0.0222168 | 0.281982 | 0x867648032b2d1bb3 | 0.8004 | 0 |
| layer06.gdn_out_proj | 2048→1024 | 2048 | 45.4071 | 0.000385284 | 0.447021 | 0x15979d1450aafc3f | 0.8003 | 0 |
| layer06.mlp_gate_up | 1024→7168 | 1024 | 23.8582 | 0.0193634 | 0.234863 | 0x82049b0661922b54 | 0.8003 | 0 |
| layer06.mlp_down | 3584→1024 | 3584 | 3.78211 | 0.0012064 | 0.0372314 | 0x2c6386adc067d9cb | 0.8004 | 0 |
| layer07.attn_qkv_proj | 1024→5120 | 1024 | 24.8604 | 0.0171204 | 0.244629 | 0x41f137e3056f1c25 | 0.8003 | 0 |
| layer07.attn_o_proj | 2048→1024 | 2048 | 15.399 | 0.000234008 | 0.151611 | 0x837ff2819ef6f030 | 0.8004 | 0 |
| layer07.mlp_gate_up | 1024→7168 | 1024 | 19.2241 | 0.0176544 | 0.189209 | 0xf1f3b981ea754e85 | 0.8003 | 0 |
| layer07.mlp_down | 3584→1024 | 3584 | 3.44263 | 0.00101662 | 0.0338745 | 0x0ba67498739d50fb | 0.8004 | 0 |
| layer08.gdn_in_proj | 1024→8224 | 1024 | 30.1916 | 0.0191803 | 0.297119 | 0x8cc423956ea3873c | 0.8004 | 0 |
| layer08.gdn_out_proj | 2048→1024 | 2048 | 8.15529 | 0.000310898 | 0.0802612 | 0x1c24f9d625cdc73f | 0.8004 | 0 |
| layer08.mlp_gate_up | 1024→7168 | 1024 | 18.2484 | 0.0152435 | 0.179565 | 0x7922a8b2072cd4fd | 0.8003 | 0 |
| layer08.mlp_down | 3584→1024 | 3584 | 1.46788 | 0.00110149 | 0.0144501 | 0x73bb287874e3723f | 0.8003 | 0 |
| layer09.gdn_in_proj | 1024→8224 | 1024 | 26.7541 | 0.0177612 | 0.263428 | 0xb1b6059d56d1fe4e | 0.8004 | 0 |
| layer09.gdn_out_proj | 2048→1024 | 2048 | 1.90619 | 0.00029397 | 0.0187683 | 0x3db9ba31750e2503 | 0.8004 | 0 |
| layer09.mlp_gate_up | 1024→7168 | 1024 | 18.7506 | 0.01548 | 0.18457 | 0xe7e4130c49969692 | 0.8003 | 0 |
| layer09.mlp_down | 3584→1024 | 3584 | 2.2198 | 0.00096941 | 0.0218506 | 0xc543acaf95fb96ee | 0.8004 | 0 |
| layer10.gdn_in_proj | 1024→8224 | 1024 | 29.5956 | 0.0162964 | 0.29126 | 0xaa606336ccc6e066 | 0.8003 | 0 |
| layer10.gdn_out_proj | 2048→1024 | 2048 | 2.04891 | 0.000320673 | 0.0201721 | 0xf4206718c6fb1ec5 | 0.8003 | 0 |
| layer10.mlp_gate_up | 1024→7168 | 1024 | 21.2989 | 0.0141449 | 0.209595 | 0x1eca130b284d8c19 | 0.8004 | 0 |
| layer10.mlp_down | 3584→1024 | 3584 | 3.69978 | 0.000836372 | 0.0364075 | 0xef3d0ac890da18e8 | 0.8004 | 0 |
| layer11.attn_qkv_proj | 1024→5120 | 1024 | 24.494 | 0.0122681 | 0.241089 | 0xbfebd6764a801eb1 | 0.8003 | 0 |
| layer11.attn_o_proj | 2048→1024 | 2048 | 2.0243 | 0.000192881 | 0.019928 | 0xf47db63e96279e0c | 0.8003 | 0 |
| layer11.mlp_gate_up | 1024→7168 | 1024 | 20.3003 | 0.016983 | 0.199829 | 0xa99efcff7e0db969 | 0.8003 | 0 |
| layer11.mlp_down | 3584→1024 | 3584 | 4.08422 | 0.000988007 | 0.0401917 | 0x74d6042c3c08b900 | 0.8004 | 0 |
| layer12.gdn_in_proj | 1024→8224 | 1024 | 31.8127 | 0.0214691 | 0.313232 | 0x86f749151cdc807e | 0.8004 | 0 |
| layer12.gdn_out_proj | 2048→1024 | 2048 | 2.69857 | 0.000257492 | 0.0265656 | 0x4dbdf53709113446 | 0.8003 | 0 |
| layer12.mlp_gate_up | 1024→7168 | 1024 | 20.1431 | 0.0182037 | 0.198242 | 0x4b33b2aa50b1ac1a | 0.8003 | 0 |
| layer12.mlp_down | 3584→1024 | 3584 | 2.77634 | 0.000935078 | 0.0273285 | 0xe2527339a9c9614b | 0.8003 | 0 |
| layer13.gdn_in_proj | 1024→8224 | 1024 | 30.655 | 0.0196838 | 0.301758 | 0x11b279fd7d018bb8 | 0.8004 | 0 |
| layer13.gdn_out_proj | 2048→1024 | 2048 | 1.69286 | 0.000268221 | 0.0166626 | 0xc8783e0501640aca | 0.8004 | 0 |
| layer13.mlp_gate_up | 1024→7168 | 1024 | 21.2913 | 0.0169067 | 0.209595 | 0xfe2a99fb06342277 | 0.8003 | 0 |
| layer13.mlp_down | 3584→1024 | 3584 | 2.70707 | 0.00101662 | 0.0266418 | 0xf7128622233971e7 | 0.8003 | 0 |
| layer14.gdn_in_proj | 1024→8224 | 1024 | 30.7405 | 0.0213928 | 0.30249 | 0xaa21882087558e1d | 0.8004 | 0 |
| layer14.gdn_out_proj | 2048→1024 | 2048 | 4.54737 | 0.000210881 | 0.0447693 | 0x64ffbd9a240f1ce6 | 0.8004 | 0 |
| layer14.mlp_gate_up | 1024→7168 | 1024 | 21.5632 | 0.0172577 | 0.21228 | 0x8894d60a10118482 | 0.8004 | 0 |
| layer14.mlp_down | 3584→1024 | 3584 | 75.6028 | 0.0012064 | 0.744141 | 0x646c4b331caf0fa5 | 0.8004 | 0 |
| layer15.attn_qkv_proj | 1024→5120 | 1024 | 23.5856 | 0.0174103 | 0.232178 | 0x7224d57962e2f127 | 0.8003 | 0 |
| layer15.attn_o_proj | 2048→1024 | 2048 | 28.0466 | 0.000108123 | 0.276123 | 0xe982143c3071c0a8 | 0.8003 | 0 |
| layer15.mlp_gate_up | 1024→7168 | 1024 | 20.8574 | 0.0181885 | 0.205322 | 0xc904e21093efb471 | 0.8003 | 0 |
| layer15.mlp_down | 3584→1024 | 3584 | 12.2985 | 0.00134468 | 0.121033 | 0x71677d2d21a6a6bd | 0.8004 | 0 |
| layer16.gdn_in_proj | 1024→8224 | 1024 | 29.532 | 0.0224152 | 0.290771 | 0x7583754cc2efc32d | 0.8004 | 0 |
| layer16.gdn_out_proj | 2048→1024 | 2048 | 6.31923 | 0.000319242 | 0.0621948 | 0x8d5572959d79c8a7 | 0.8004 | 0 |
| layer16.mlp_gate_up | 1024→7168 | 1024 | 20.8113 | 0.0195312 | 0.204834 | 0x13eb2bf1e782e533 | 0.8003 | 0 |
| layer16.mlp_down | 3584→1024 | 3584 | 12.5644 | 0.00172234 | 0.123657 | 0x4ce3c69a41cccaf3 | 0.8003 | 0 |
| layer17.gdn_in_proj | 1024→8224 | 1024 | 32.352 | 0.0273438 | 0.318359 | 0x068a112341add671 | 0.8004 | 0 |
| layer17.gdn_out_proj | 2048→1024 | 2048 | 8.42895 | 0.000270844 | 0.0829468 | 0x2be5914a6fcd4377 | 0.8004 | 0 |
| layer17.mlp_gate_up | 1024→7168 | 1024 | 20.0274 | 0.0197601 | 0.197144 | 0xb872aeeb00b082b5 | 0.8004 | 0 |
| layer17.mlp_down | 3584→1024 | 3584 | 19.0191 | 0.00189209 | 0.187256 | 0x95f7d3a7e5843b60 | 0.8004 | 0 |
| layer18.gdn_in_proj | 1024→8224 | 1024 | 33.5779 | 0.0288849 | 0.330566 | 0xf3678987c420f5a5 | 0.8003 | 0 |
| layer18.gdn_out_proj | 2048→1024 | 2048 | 15.3627 | 0.000369787 | 0.151245 | 0x41cbdec6ee78485f | 0.8004 | 0 |
| layer18.mlp_gate_up | 1024→7168 | 1024 | 23.0088 | 0.0215454 | 0.22644 | 0xcf8deda6cbcf4ef8 | 0.8004 | 0 |
| layer18.mlp_down | 3584→1024 | 3584 | 18.4274 | 0.00195312 | 0.181396 | 0x23bd5e7821c23bb0 | 0.8004 | 0 |
| layer19.attn_qkv_proj | 1024→5120 | 1024 | 26.5283 | 0.0168915 | 0.260986 | 0x3b3a25a0899b3af8 | 0.8004 | 0 |
| layer19.attn_o_proj | 2048→1024 | 2048 | 4.67981 | 0.000279188 | 0.046051 | 0x3d9f770e33a298d6 | 0.8004 | 0 |
| layer19.mlp_gate_up | 1024→7168 | 1024 | 26.1798 | 0.0220337 | 0.257568 | 0xb9bbc2ab2337b217 | 0.8003 | 0 |
| layer19.mlp_down | 3584→1024 | 3584 | 9.7999 | 0.00173378 | 0.0964355 | 0x611d05735099076b | 0.8004 | 0 |
| layer20.gdn_in_proj | 1024→8224 | 1024 | 32.3987 | 0.0262909 | 0.318848 | 0x2505df58f6beb522 | 0.8003 | 0 |
| layer20.gdn_out_proj | 2048→1024 | 2048 | 13.3334 | 0.00026536 | 0.131226 | 0x3103c3716ef3e6d8 | 0.8004 | 0 |
| layer20.mlp_gate_up | 1024→7168 | 1024 | 23.1688 | 0.0208282 | 0.228027 | 0x6ea8660f66c02438 | 0.8004 | 0 |
| layer20.mlp_down | 3584→1024 | 3584 | 8.83033 | 0.00162888 | 0.0869141 | 0x936ed740c8c51255 | 0.8004 | 0 |
| layer21.gdn_in_proj | 1024→8224 | 1024 | 31.7935 | 0.0266571 | 0.312988 | 0x37dac569838f67c4 | 0.8003 | 0 |
| layer21.gdn_out_proj | 2048→1024 | 2048 | 5.21849 | 0.000222445 | 0.0513611 | 0x12e0620a6bdcc790 | 0.8004 | 0 |
| layer21.mlp_gate_up | 1024→7168 | 1024 | 23.6727 | 0.0216827 | 0.233032 | 0xe7a753cbf4fe9acb | 0.8004 | 0 |
| layer21.mlp_down | 3584→1024 | 3584 | 13.0771 | 0.00205231 | 0.128662 | 0xeb837981d8cbeb97 | 0.8004 | 0 |
| layer22.gdn_in_proj | 1024→8224 | 1024 | 30.6439 | 0.0232239 | 0.301514 | 0xe0b857fbf97e85bb | 0.8004 | 0 |
| layer22.gdn_out_proj | 2048→1024 | 2048 | 11.0885 | 0.000353575 | 0.109131 | 0x1d91f770dc7fcfd1 | 0.8004 | 0 |
| layer22.mlp_gate_up | 1024→7168 | 1024 | 26.6857 | 0.0215607 | 0.262695 | 0xc6b4df4fb82a8f39 | 0.8003 | 0 |
| layer22.mlp_down | 3584→1024 | 3584 | 13.4213 | 0.00200653 | 0.13208 | 0x197d5f58366c1614 | 0.8003 | 0 |
| layer23.attn_qkv_proj | 1024→5120 | 1024 | 27.3534 | 0.0207977 | 0.269287 | 0x8d4b47093de12ad3 | 0.8003 | 0 |
| layer23.attn_o_proj | 2048→1024 | 2048 | 15.5123 | 0.000225663 | 0.15271 | 0xed1e7bdeeb8d549d | 0.8004 | 0 |
| layer23.mlp_gate_up | 1024→7168 | 1024 | 25.966 | 0.0181274 | 0.255615 | 0x6d9e13fe3063d7a3 | 0.8004 | 0 |
| layer23.mlp_down | 3584→1024 | 3584 | 11.2135 | 0.00170422 | 0.110352 | 0x992877e35bda8ef1 | 0.8003 | 0 |

## CLI 逐项输入 / 预期 / 实际

| 输入 | 预期 | 实际退出码 | 结果 |
| --- | --- | --- | --- |
| --help | exit 0; documents implemented original/fp16/auto/w8a16/w8a8, w8a8 private ANE int8 weight+calibrated int8 activations, wemm-ane-w8a8 isolation, w4a16 reserved rejection | 0 | PASS |
| --ane-quant w4a16 | exit 1; explicit unsupported reserved-mode diagnostic names implemented original/fp16/auto/w8a16 plus w8a8 | 1 | PASS |
| --ane-quant 'bogus' | exit 2; unknown value usage error | 2 | PASS |
| --ane-quant 'FP16' | exit 2; unknown value usage error | 2 | PASS |
| --ane-quant 'w8a8 ' | exit 2; unknown value usage error | 2 | PASS |
| --ane-quant (missing value) | exit 2; diagnostic/behavior matches | 2 | PASS |
| --ane-quant fp16 --ane-quant original (duplicate) | exit 2; diagnostic/behavior matches | 2 | PASS |
| --ane-quant w8a8 --self-check -m /nonexistent | exit 2; diagnostic/behavior matches | 2 | PASS |
| --ane-quant w8a8 --version | exit 0; diagnostic/behavior matches | 0 | PASS |
| --ane-quant auto --version | exit 0; diagnostic/behavior matches | 0 | PASS |
| --pack-only -m <EmbeddingGemma 2 Core ML package> --ane-quant w8a8 | exit 1; explicit diagnostic: w8a8 not supported by Gemma Core ML backend, only WeMM private ANE; no cache prepared; never substituted with another mode | 1 | PASS |

## 档位、签名与缓存隔离

| 运行 | requested_quant | 实际 profile / effective_profile | source_dtype | weight_precision | activation_precision | weight_quantization | ready_ms | cache 决策 | cache_key | /props 签名 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| w8a8_cold | w8a8 | ane-w8a8+cpu-fp32 / ane-w8a8+cpu-fp32 | bf16-safetensors | int8-per-output-channel-symmetric | int8-per-input-channel-calibrated-symmetric-shared-unit-qdq-dequantized-to-fp16 | constexpr_affine_dequantize-int8-symmetric-per-output-channel+mil-quantize-dequantize-int8-unit-scale-shared-kernel | 14134.5 | false/miss_prepared | 1eb3b265d03c4e11... | c6d068eb06f9339e4c9c6509... |
| w8a8_warm | w8a8 | ane-w8a8+cpu-fp32 / ane-w8a8+cpu-fp32 | bf16-safetensors | int8-per-output-channel-symmetric | int8-per-input-channel-calibrated-symmetric-shared-unit-qdq-dequantized-to-fp16 | constexpr_affine_dequantize-int8-symmetric-per-output-channel+mil-quantize-dequantize-int8-unit-scale-shared-kernel | 6587.2 | true/hit | 1eb3b265d03c4e11... | c6d068eb06f9339e4c9c6509... |
| w8a16_cold | w8a16 | ane-w8a16+cpu-fp32 / ane-w8a16+cpu-fp32 | bf16-safetensors | int8-per-output-channel-symmetric | fp16 | constexpr_affine_dequantize-int8-symmetric-per-output-channel | 9548.5 | false/miss_prepared | 89f455feea8e2bdf... | c6260ca9301d212df08e81c8... |
| w8a16_warm | w8a16 | ane-w8a16+cpu-fp32 / ane-w8a16+cpu-fp32 | bf16-safetensors | int8-per-output-channel-symmetric | fp16 | constexpr_affine_dequantize-int8-symmetric-per-output-channel | 6052.7 | true/hit | 89f455feea8e2bdf... | c6260ca9301d212df08e81c8... |
| fp16_cold | fp16 | ane-fp16+cpu-fp32 / ane-fp16+cpu-fp32 | bf16-safetensors | fp16 | fp16 | none | 13292.3 | false/miss_prepared | 3d36c707e89ac9f1... | 5f752279841453cf37f43f6e... |
| fp16_warm | fp16 | ane-fp16+cpu-fp32 / ane-fp16+cpu-fp32 | bf16-safetensors | fp16 | fp16 | none | 14015.5 | true/hit | 3d36c707e89ac9f1... | 5f752279841453cf37f43f6e... |
| original_cold | original | ane-fp16+cpu-fp32 / ane-fp16+cpu-fp32 | bf16-safetensors | fp16 | fp16 | none | 12675.6 | false/miss_prepared | b7aacfe4beafa0d0... | efe0c60bcebf5293c8da80e1... |
| w8a8_tamper_recovered | w8a8 | ane-w8a8+cpu-fp32 / ane-w8a8+cpu-fp32 | bf16-safetensors | int8-per-output-channel-symmetric | int8-per-input-channel-calibrated-symmetric-shared-unit-qdq-dequantized-to-fp16 | constexpr_affine_dequantize-int8-symmetric-per-output-channel+mil-quantize-dequantize-int8-unit-scale-shared-kernel | 8444.2 | false/miss_prepared | 1eb3b265d03c4e11... | c6d068eb06f9339e4c9c6509... |

### 五维 MRL IndexSignature（/props）

| 运行 | 64 | 128 | 256 | 512 | 1024 |
| --- | --- | --- | --- | --- | --- |
| w8a8_cold | cf695bafbeeb9568a0f7860f... | b7bf1b0afb55fb1cb066ed42... | de4879a9cc7560c139d5524c... | cea21475b52d5fd2bd600aac... | c6d068eb06f9339e4c9c6509... |
| w8a8_warm | cf695bafbeeb9568a0f7860f... | b7bf1b0afb55fb1cb066ed42... | de4879a9cc7560c139d5524c... | cea21475b52d5fd2bd600aac... | c6d068eb06f9339e4c9c6509... |
| w8a16_cold | c43b2be4bb4d7b1dc448feea... | 00b3b51449bfd3b94bdfee07... | 36b614fb216b58939e0bfdca... | 0c983ca0a0a84993d6ca95dc... | c6260ca9301d212df08e81c8... |
| w8a16_warm | c43b2be4bb4d7b1dc448feea... | 00b3b51449bfd3b94bdfee07... | 36b614fb216b58939e0bfdca... | 0c983ca0a0a84993d6ca95dc... | c6260ca9301d212df08e81c8... |
| fp16_cold | 32d121d5b4a3d8fef2f80760... | caf2d9d2a184b3e015d42589... | 9bffc1661bcfc435783ed9be... | 8f181bce6e21d2234bd0ee2d... | 5f752279841453cf37f43f6e... |
| fp16_warm | 32d121d5b4a3d8fef2f80760... | caf2d9d2a184b3e015d42589... | 9bffc1661bcfc435783ed9be... | 8f181bce6e21d2234bd0ee2d... | 5f752279841453cf37f43f6e... |
| original_cold | 6576c169c254d5dcc082ee09... | 65074b7eb93ee21ba96b9030... | c178b36ded29938a3f7c5cda... | c677ad8e15bf5c692421e800... | efe0c60bcebf5293c8da80e1... |
| w8a8_tamper_recovered | cf695bafbeeb9568a0f7860f... | b7bf1b0afb55fb1cb066ed42... | de4879a9cc7560c139d5524c... | cea21475b52d5fd2bd600aac... | c6d068eb06f9339e4c9c6509... |

### 权重 blob 体积与关键准备日志

- w8a8_cold prepared: ghost-ane-embed: wemm ANE trunk prepared: layers=24 (gdn=18 full_attention=6) kernels=96 profile=ane-w8a8+cpu-fp32 bucket=64 output_dim=1024 tokenizer_load_ms=434.6 weight_prepare_ms=2962.6 ane_compile_ms=6484.7 ane_load_ms=713.0 total_prepare_ms=14074.2 peak_rss_mb=1861.2 cache_hit=false cache_enabled=1 cache_status=miss_prepared cache_key=1eb3b265d03c4e114f57d8ce1b2d6712390e6ecc5c4827d56e01edb79bc825d2 cache_lookup_ms=0.2 weights_hash_ms=1570.0 cache_read_ms=0.0 cache_write_ms=302.5 source_weights_sha256=31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34 weight_precision=int8-per-output-channel-symmetric activation_precision=int8-per-input-channel-calibrated-symmetric-shared-unit-qdq-dequantized-to-fp16 weight_storage=int8-qweight+fp16-per-output-channel-scale+int8-zero-point-ane-weight-file-constexpr-affine-dequantize weight_quantization=constexpr_affine_dequantize-int8-symmetric-per-output-channel+mil-quantize-dequantize-int8-unit-scale-shared-kernel cached_weight_bytes=498417792 fp16_equivalent_weight_bytes=995229696 weight_blob_reduction_ratio=0.499193 activation_calibration=wemm-w8a8-cal-v2-852d82908d5ea27b activation_quant_kernels=3 ane_models=99
- w8a8_warm prepared: ghost-ane-embed: wemm ANE trunk prepared: layers=24 (gdn=18 full_attention=6) kernels=96 profile=ane-w8a8+cpu-fp32 bucket=64 output_dim=1024 tokenizer_load_ms=211.9 weight_prepare_ms=946.9 ane_compile_ms=4366.3 ane_load_ms=489.4 total_prepare_ms=6531.4 peak_rss_mb=1121.8 cache_hit=true cache_enabled=1 cache_status=hit cache_key=1eb3b265d03c4e114f57d8ce1b2d6712390e6ecc5c4827d56e01edb79bc825d2 cache_lookup_ms=1.0 weights_hash_ms=0.0 cache_read_ms=141.4 cache_write_ms=0.0 source_weights_sha256=31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34 weight_precision=int8-per-output-channel-symmetric activation_precision=int8-per-input-channel-calibrated-symmetric-shared-unit-qdq-dequantized-to-fp16 weight_storage=int8-qweight+fp16-per-output-channel-scale+int8-zero-point-ane-weight-file-constexpr-affine-dequantize weight_quantization=constexpr_affine_dequantize-int8-symmetric-per-output-channel+mil-quantize-dequantize-int8-unit-scale-shared-kernel cached_weight_bytes=498417792 fp16_equivalent_weight_bytes=995229696 weight_blob_reduction_ratio=0.499193 activation_calibration=wemm-w8a8-cal-v2-852d82908d5ea27b activation_quant_kernels=3 ane_models=99
- w8a16_cold prepared: ghost-ane-embed: wemm ANE trunk prepared: layers=24 (gdn=18 full_attention=6) kernels=96 profile=ane-w8a16+cpu-fp32 bucket=64 output_dim=1024 tokenizer_load_ms=230.0 weight_prepare_ms=1805.7 ane_compile_ms=4827.1 ane_load_ms=771.6 total_prepare_ms=9521.6 peak_rss_mb=2138.2 cache_hit=false cache_enabled=1 cache_status=miss_prepared cache_key=89f455feea8e2bdff6643df513bb5b1d2f08289562c02343a2eff6844b6cb30a cache_lookup_ms=0.3 weights_hash_ms=1116.0 cache_read_ms=0.0 cache_write_ms=381.4 source_weights_sha256=31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34 weight_precision=int8-per-output-channel-symmetric activation_precision=fp16 weight_storage=int8-qweight+fp16-per-output-channel-scale+int8-zero-point-ane-weight-file-constexpr-affine-dequantize weight_quantization=constexpr_affine_dequantize-int8-symmetric-per-output-channel cached_weight_bytes=498416256 fp16_equivalent_weight_bytes=995229696 weight_blob_reduction_ratio=0.499195 activation_calibration=none activation_quant_kernels=0 ane_models=96
- w8a16_warm prepared: ghost-ane-embed: wemm ANE trunk prepared: layers=24 (gdn=18 full_attention=6) kernels=96 profile=ane-w8a16+cpu-fp32 bucket=64 output_dim=1024 tokenizer_load_ms=213.6 weight_prepare_ms=874.6 ane_compile_ms=3948.6 ane_load_ms=580.2 total_prepare_ms=5989.1 peak_rss_mb=1278.7 cache_hit=true cache_enabled=1 cache_status=hit cache_key=89f455feea8e2bdff6643df513bb5b1d2f08289562c02343a2eff6844b6cb30a cache_lookup_ms=1.1 weights_hash_ms=0.0 cache_read_ms=97.2 cache_write_ms=0.0 source_weights_sha256=31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34 weight_precision=int8-per-output-channel-symmetric activation_precision=fp16 weight_storage=int8-qweight+fp16-per-output-channel-scale+int8-zero-point-ane-weight-file-constexpr-affine-dequantize weight_quantization=constexpr_affine_dequantize-int8-symmetric-per-output-channel cached_weight_bytes=498416256 fp16_equivalent_weight_bytes=995229696 weight_blob_reduction_ratio=0.499195 activation_calibration=none activation_quant_kernels=0 ane_models=96
- fp16_cold prepared: ghost-ane-embed: wemm ANE trunk prepared: layers=24 (gdn=18 full_attention=6) kernels=96 profile=ane-fp16+cpu-fp32 bucket=64 output_dim=1024 tokenizer_load_ms=257.5 weight_prepare_ms=1960.3 ane_compile_ms=8508.4 ane_load_ms=737.7 total_prepare_ms=13246.2 peak_rss_mb=2150.0 cache_hit=false cache_enabled=1 cache_status=miss_prepared cache_key=3d36c707e89ac9f1b9988f574993f4e91a647288fd96e3ea430f70eb01527d31 cache_lookup_ms=0.3 weights_hash_ms=1039.9 cache_read_ms=0.0 cache_write_ms=467.4 source_weights_sha256=31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34 weight_precision=fp16 activation_precision=fp16 weight_storage=fp16-row-major-ane-weight-file weight_quantization=none cached_weight_bytes=995229696 fp16_equivalent_weight_bytes=995229696 weight_blob_reduction_ratio=0.000000 activation_calibration=none activation_quant_kernels=0 ane_models=96
- original_cold prepared: ghost-ane-embed: wemm ANE trunk prepared: layers=24 (gdn=18 full_attention=6) kernels=96 profile=ane-fp16+cpu-fp32 bucket=64 output_dim=1024 tokenizer_load_ms=224.1 weight_prepare_ms=2385.6 ane_compile_ms=6555.4 ane_load_ms=695.7 total_prepare_ms=12621.9 peak_rss_mb=1801.3 cache_hit=false cache_enabled=1 cache_status=miss_prepared cache_key=b7aacfe4beafa0d0cffc198849a862cc81ef73f1d18dba54c209693303a8a576 cache_lookup_ms=0.1 weights_hash_ms=1422.4 cache_read_ms=0.0 cache_write_ms=407.9 source_weights_sha256=31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34 weight_precision=fp16 activation_precision=fp16 weight_storage=fp16-row-major-ane-weight-file weight_quantization=none cached_weight_bytes=995229696 fp16_equivalent_weight_bytes=995229696 weight_blob_reduction_ratio=0.000000 activation_calibration=none activation_quant_kernels=0 ane_models=96
- w8a8 quant: ghost-ane-embed: wemm ane quant: requested_quant=w8a8 source_dtype=bf16-safetensors effective_profile=ane-w8a8+cpu-fp32 profile=ane-w8a8+cpu-fp32 weight_conversion=bf16-source-to-ane-w8a8-per-output-channel-int8-weights-per-input-channel-int8-calibrated-activations weight_precision=int8-per-output-channel-symmetric activation_precision=int8-per-input-channel-calibrated-symmetric-shared-unit-qdq-dequantized-to-fp16 weight_storage=int8-qweight+fp16-per-output-channel-scale+int8-zero-point-ane-weight-file-constexpr-affine-dequantize weight_quantization=constexpr_affine_dequantize-int8-symmetric-per-output-channel+mil-quantize-dequantize-int8-unit-scale-shared-kernel activation_calibration=wemm-w8a8-cal-v2-852d82908d5ea27b
- w8a8 kernels: ghost-ane-embed: wemm ANE kernels: device=ane+cpu profile=ane-w8a8+cpu-fp32 trunk_ane=24_layers_all_linear_mlp gdn_state_dtype=fp32 cpu_aux=gdn_recurrence_attention_softmax_rope_rmsnorm_gate_residual_embedding_lookup_pooling formal_ane_success=true weight_precision=int8-per-output-channel-symmetric activation_precision=int8-per-input-channel-calibrated-symmetric-shared-unit-qdq-dequantized-to-fp16 weight_quantization=constexpr_affine_dequantize-int8-symmetric-per-output-channel+mil-quantize-dequantize-int8-unit-scale-shared-kernel activation_calibration=wemm-w8a8-cal-v2-852d82908d5ea27b activation_quant_kernels=3 ane_models=99
- w8a8 96 个投影 conv 内核逐条日志中带 weight_precision=int8-per-output-channel-symmetric、activation_precision=int8-per-input-channel-calibrated-symmetric-shared-unit-qdq-dequantized-to-fp16、activation_kernel=shared_unit_qdq_in*、private_models=1 的记录数：96。
- w8a8 共享激活 qdq 内核逐条日志记录数：3（预期 3：shared_unit_qdq_in1024 / in2048 / in3584，scale_fp16_hex=0x3c00，zero_point=0）。

- wemm-ane-w8a8 目录存在=True；磁盘 .w8a8 文件总字节=498417792；entries=1
- wemm-ane-w8a16 目录存在=True；磁盘 .w8a16 文件总字节=498416256；entries=1
- wemm-ane-fp16 目录存在=True；磁盘 .fp16 文件总字节=1990459392；entries=2

| 指标 | 实测 |
| --- | --- |
| 缓存目录 | wemm-ane-w8a8 / wemm-ane-w8a16 / wemm-ane-fp16 同根共存；w8a8 key 1eb3b265d03c4e114f57d8ce1b2d6712390e6ecc5c4827d56e01edb79bc825d2，w8a16 key 89f455feea8e2bdff6643df513bb5b1d2f08289562c02343a2eff6844b6cb30a，fp16 key 3d36c707e89ac9f1b9988f574993f4e91a647288fd96e3ea430f70eb01527d31，original key b7aacfe4beafa0d0cffc198849a862cc81ef73f1d18dba54c209693303a8a576 |
| w8a8 manifest cached_weight_bytes / fp16_equivalent_weight_bytes | 498417792 / 995229696；weight_blob_reduction_ratio=0.499193207354 |
| w8a8 独立 manifest | format_version=wemm-ane-w8a8-repack-v2 profile=ane-w8a8 requested_quant=w8a8 weight_precision=int8-per-output-channel-symmetric activation_precision=int8-per-input-channel-calibrated-symmetric-shared-unit-qdq-dequantized-to-fp16 weight_quantization=constexpr_affine_dequantize-int8-symmetric-per-output-channel+mil-quantize-dequantize-int8-unit-scale-shared-kernel weight_storage=int8-qweight+fp16-per-output-channel-scale+int8-zero-point-ane-weight-file-constexpr-affine-dequantize activation_calibration=wemm-w8a8-cal-v2-852d82908d5ea27b activation_scale_folding=host-prescale-by-inverse-calibrated-scale+host-post-dequant-fp16-scale-before-conv-int8-weights-unchanged activation_quant_kernel_count=3 ane_model_count=99 activation_kernels=[{'tag': 'shared_unit_qdq_in1024', 'kind': 'weightless-unit-scale-int8-quantize-dequantize', 'input_features': 1024, 'output_features': 1024, 'spatial_length': 64, 'scale_fp16_bits': 15360, 'scale_hex': '0x3c00', 'scale_fp16': 1, 'zero_point': 0, 'private_models': 1}, {'tag': 'shared_unit_qdq_in2048', 'kind': 'weightless-unit-scale-int8-quantize-dequantize', 'input_features': 2048, 'output_features': 2048, 'spatial_length': 64, 'scale_fp16_bits': 15360, 'scale_hex': '0x3c00', 'scale_fp16': 1, 'zero_point': 0, 'private_models': 1}, {'tag': 'shared_unit_qdq_in3584', 'kind': 'weightless-unit-scale-int8-quantize-dequantize', 'input_features': 3584, 'output_features': 3584, 'spatial_length': 64, 'scale_fp16_bits': 15360, 'scale_hex': '0x3c00', 'scale_fp16': 1, 'zero_point': 0, 'private_models': 1}] |

## 官方参考向量逐项输入 / 预期 / 实际（冷启动，MRL 全维）

### w8a8_cold

| 用例 | 维度 | 状态 | 有限 | L2 范数 | 范数误差 | 官方余弦 | 门限 | max_abs_diff | 实际 profile | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-basic | 64 | 200 | True | 0.999282249 | 7.178e-04 | 0.999601445146 | 0.995 | 0.009765625 | ane-w8a8+cpu-fp32 | PASS |
| text-en-basic | 128 | 200 | True | 1.000258624 | 2.586e-04 | 0.999389864824 | 0.995 | 0.009765625 | ane-w8a8+cpu-fp32 | PASS |
| text-en-basic | 256 | 200 | True | 0.999565252 | 4.347e-04 | 0.999129374040 | 0.995 | 0.008300781 | ane-w8a8+cpu-fp32 | PASS |
| text-en-basic | 512 | 200 | True | 1.000116099 | 1.161e-04 | 0.998931385063 | 0.995 | 0.006591797 | ane-w8a8+cpu-fp32 | PASS |
| text-en-basic | 1024 | 200 | True | 1.000051620 | 5.162e-05 | 0.998841884818 | 0.995 | 0.005126953 | ane-w8a8+cpu-fp32 | PASS |
| text-zh-basic | 64 | 200 | True | 1.000304985 | 3.050e-04 | 0.999723345496 | 0.995 | 0.008758545 | ane-w8a8+cpu-fp32 | PASS |
| text-zh-basic | 128 | 200 | True | 1.000098110 | 9.811e-05 | 0.999579208569 | 0.995 | 0.007568359 | ane-w8a8+cpu-fp32 | PASS |
| text-zh-basic | 256 | 200 | True | 0.999529343 | 4.707e-04 | 0.999414221886 | 0.995 | 0.006408691 | ane-w8a8+cpu-fp32 | PASS |
| text-zh-basic | 512 | 200 | True | 1.000001844 | 1.844e-06 | 0.999298505156 | 0.995 | 0.005249023 | ane-w8a8+cpu-fp32 | PASS |
| text-zh-basic | 1024 | 200 | True | 0.999916224 | 8.378e-05 | 0.999221996150 | 0.995 | 0.004272461 | ane-w8a8+cpu-fp32 | PASS |
| text-mixed-short | 64 | 200 | True | 1.000344481 | 3.445e-04 | 0.999627467088 | 0.995 | 0.010223389 | ane-w8a8+cpu-fp32 | PASS |
| text-mixed-short | 128 | 200 | True | 0.999718031 | 2.820e-04 | 0.999472785378 | 0.995 | 0.008575439 | ane-w8a8+cpu-fp32 | PASS |
| text-mixed-short | 256 | 200 | True | 1.000407521 | 4.075e-04 | 0.999310345614 | 0.995 | 0.007003784 | ane-w8a8+cpu-fp32 | PASS |
| text-mixed-short | 512 | 200 | True | 0.999916736 | 8.326e-05 | 0.999211816889 | 0.995 | 0.005798340 | ane-w8a8+cpu-fp32 | PASS |
| text-mixed-short | 1024 | 200 | True | 1.000309034 | 3.090e-04 | 0.999093019343 | 0.995 | 0.004447937 | ane-w8a8+cpu-fp32 | PASS |

- 最小官方余弦：0.998841884818；全部有限：True；全部通过：True。

### w8a16_cold

| 用例 | 维度 | 状态 | 有限 | L2 范数 | 范数误差 | 官方余弦 | 门限 | max_abs_diff | 实际 profile | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-basic | 64 | 200 | True | 0.999458530 | 5.415e-04 | 0.999792438616 | 0.995 | 0.005859375 | ane-w8a16+cpu-fp32 | PASS |
| text-en-basic | 128 | 200 | True | 1.000424095 | 4.241e-04 | 0.999701131414 | 0.995 | 0.006591797 | ane-w8a16+cpu-fp32 | PASS |
| text-en-basic | 256 | 200 | True | 0.999515665 | 4.843e-04 | 0.999640830814 | 0.995 | 0.005737305 | ane-w8a16+cpu-fp32 | PASS |
| text-en-basic | 512 | 200 | True | 1.000447427 | 4.474e-04 | 0.999594354243 | 0.995 | 0.004768372 | ane-w8a16+cpu-fp32 | PASS |
| text-en-basic | 1024 | 200 | True | 1.000037407 | 3.741e-05 | 0.999516818916 | 0.995 | 0.003730774 | ane-w8a16+cpu-fp32 | PASS |
| text-zh-basic | 64 | 200 | True | 0.999915920 | 8.408e-05 | 0.999883240204 | 0.995 | 0.006103516 | ane-w8a16+cpu-fp32 | PASS |
| text-zh-basic | 128 | 200 | True | 1.000099577 | 9.958e-05 | 0.999830028441 | 0.995 | 0.004882812 | ane-w8a16+cpu-fp32 | PASS |
| text-zh-basic | 256 | 200 | True | 0.999768765 | 2.312e-04 | 0.999737906391 | 0.995 | 0.004272461 | ane-w8a16+cpu-fp32 | PASS |
| text-zh-basic | 512 | 200 | True | 1.000022001 | 2.200e-05 | 0.999684763563 | 0.995 | 0.003906250 | ane-w8a16+cpu-fp32 | PASS |
| text-zh-basic | 1024 | 200 | True | 1.000240726 | 2.407e-04 | 0.999645904790 | 0.995 | 0.002929687 | ane-w8a16+cpu-fp32 | PASS |
| text-mixed-short | 64 | 200 | True | 1.001056146 | 1.056e-03 | 0.999770323911 | 0.995 | 0.007812500 | ane-w8a16+cpu-fp32 | PASS |
| text-mixed-short | 128 | 200 | True | 1.000450964 | 4.510e-04 | 0.999659691401 | 0.995 | 0.006347657 | ane-w8a16+cpu-fp32 | PASS |
| text-mixed-short | 256 | 200 | True | 1.000224932 | 2.249e-04 | 0.999560763848 | 0.995 | 0.005371094 | ane-w8a16+cpu-fp32 | PASS |
| text-mixed-short | 512 | 200 | True | 1.000024694 | 2.469e-05 | 0.999497334979 | 0.995 | 0.004394531 | ane-w8a16+cpu-fp32 | PASS |
| text-mixed-short | 1024 | 200 | True | 1.000143604 | 1.436e-04 | 0.999451447401 | 0.995 | 0.003784180 | ane-w8a16+cpu-fp32 | PASS |

- 最小官方余弦：0.999451447401；全部有限：True；全部通过：True。

### fp16_cold

| 用例 | 维度 | 状态 | 有限 | L2 范数 | 范数误差 | 官方余弦 | 门限 | max_abs_diff | 实际 profile | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-basic | 64 | 200 | True | 0.999804639 | 1.954e-04 | 0.999948536740 | 0.999 | 0.003173828 | ane-fp16+cpu-fp32 | PASS |
| text-en-basic | 128 | 200 | True | 0.999802439 | 1.976e-04 | 0.999925957589 | 0.999 | 0.003906250 | ane-fp16+cpu-fp32 | PASS |
| text-en-basic | 256 | 200 | True | 0.999534536 | 4.655e-04 | 0.999905721692 | 0.999 | 0.002929688 | ane-fp16+cpu-fp32 | PASS |
| text-en-basic | 512 | 200 | True | 0.999194616 | 8.054e-04 | 0.999884404461 | 0.999 | 0.002929688 | ane-fp16+cpu-fp32 | PASS |
| text-en-basic | 1024 | 200 | True | 0.999968836 | 3.116e-05 | 0.999880200351 | 0.999 | 0.001953125 | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 64 | 200 | True | 0.999580269 | 4.197e-04 | 0.999957185820 | 0.999 | 0.003417969 | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 128 | 200 | True | 1.000366201 | 3.662e-04 | 0.999936724125 | 0.999 | 0.002929688 | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 256 | 200 | True | 1.000168233 | 1.682e-04 | 0.999920943474 | 0.999 | 0.002441407 | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 512 | 200 | True | 1.000056241 | 5.624e-05 | 0.999913044503 | 0.999 | 0.001953125 | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 1024 | 200 | True | 1.000102553 | 1.026e-04 | 0.999906088653 | 0.999 | 0.001586914 | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 64 | 200 | True | 1.000127305 | 1.273e-04 | 0.999927040063 | 0.999 | 0.003417969 | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 128 | 200 | True | 0.999981736 | 1.826e-05 | 0.999903183957 | 0.999 | 0.003173828 | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 256 | 200 | True | 1.000120378 | 1.204e-04 | 0.999906221747 | 0.999 | 0.002929688 | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 512 | 200 | True | 1.000024808 | 2.481e-05 | 0.999896569957 | 0.999 | 0.002197266 | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 1024 | 200 | True | 1.000040831 | 4.083e-05 | 0.999889235511 | 0.999 | 0.001708984 | ane-fp16+cpu-fp32 | PASS |

- 最小官方余弦：0.999880200351；全部有限：True；全部通过：True。

### original_cold

| 用例 | 维度 | 状态 | 有限 | L2 范数 | 范数误差 | 官方余弦 | 门限 | max_abs_diff | 实际 profile | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| text-en-basic | 64 | 200 | True | 0.999804639 | 1.954e-04 | 0.999948536740 | 0.999 | 0.003173828 | ane-fp16+cpu-fp32 | PASS |
| text-en-basic | 128 | 200 | True | 0.999802439 | 1.976e-04 | 0.999925957589 | 0.999 | 0.003906250 | ane-fp16+cpu-fp32 | PASS |
| text-en-basic | 256 | 200 | True | 0.999534536 | 4.655e-04 | 0.999905721692 | 0.999 | 0.002929688 | ane-fp16+cpu-fp32 | PASS |
| text-en-basic | 512 | 200 | True | 0.999194616 | 8.054e-04 | 0.999884404461 | 0.999 | 0.002929688 | ane-fp16+cpu-fp32 | PASS |
| text-en-basic | 1024 | 200 | True | 0.999968836 | 3.116e-05 | 0.999880200351 | 0.999 | 0.001953125 | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 64 | 200 | True | 0.999580269 | 4.197e-04 | 0.999957185820 | 0.999 | 0.003417969 | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 128 | 200 | True | 1.000366201 | 3.662e-04 | 0.999936724125 | 0.999 | 0.002929688 | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 256 | 200 | True | 1.000168233 | 1.682e-04 | 0.999920943474 | 0.999 | 0.002441407 | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 512 | 200 | True | 1.000056241 | 5.624e-05 | 0.999913044503 | 0.999 | 0.001953125 | ane-fp16+cpu-fp32 | PASS |
| text-zh-basic | 1024 | 200 | True | 1.000102553 | 1.026e-04 | 0.999906088653 | 0.999 | 0.001586914 | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 64 | 200 | True | 1.000127305 | 1.273e-04 | 0.999927040063 | 0.999 | 0.003417969 | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 128 | 200 | True | 0.999981736 | 1.826e-05 | 0.999903183957 | 0.999 | 0.003173828 | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 256 | 200 | True | 1.000120378 | 1.204e-04 | 0.999906221747 | 0.999 | 0.002929688 | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 512 | 200 | True | 1.000024808 | 2.481e-05 | 0.999896569957 | 0.999 | 0.002197266 | ane-fp16+cpu-fp32 | PASS |
| text-mixed-short | 1024 | 200 | True | 1.000040831 | 4.083e-05 | 0.999889235511 | 0.999 | 0.001708984 | ane-fp16+cpu-fp32 | PASS |

- 最小官方余弦：0.999880200351；全部有限：True；全部通过：True。

## W8A8 对 W8A16 / fp16 / original 实测输出对照与热缓存

| 用例 | 维度 | w8a8 vs w8a16 余弦 | w8a8 vs w8a16 max_abs_diff | w8a8 vs fp16 余弦 | w8a8 vs original 余弦 |
| --- | --- | --- | --- | --- | --- |
| text-en-basic | 64 | 0.999771063529 | 0.006347656 | 0.999608663016 | 0.999608663016 |
| text-en-basic | 128 | 0.999680823995 | 0.005493164 | 0.999387285024 | 0.999387285024 |
| text-en-basic | 256 | 0.999541157001 | 0.005371094 | 0.998988166596 | 0.998988166596 |
| text-en-basic | 512 | 0.999428968036 | 0.004211426 | 0.998822646325 | 0.998822646325 |
| text-en-basic | 1024 | 0.999404547026 | 0.003295898 | 0.998741287647 | 0.998741287647 |
| text-zh-basic | 64 | 0.999797702365 | 0.006835938 | 0.999659592611 | 0.999659592611 |
| text-zh-basic | 128 | 0.999700915073 | 0.005615234 | 0.999533418054 | 0.999533418054 |
| text-zh-basic | 256 | 0.999632212971 | 0.004638672 | 0.999343283958 | 0.999343283958 |
| text-zh-basic | 512 | 0.999577979124 | 0.003784180 | 0.999211189003 | 0.999211189003 |
| text-zh-basic | 1024 | 0.999535302918 | 0.002929688 | 0.999113918934 | 0.999113918934 |
| text-mixed-short | 64 | 0.999753856909 | 0.007366180 | 0.999638070921 | 0.999638070921 |
| text-mixed-short | 128 | 0.999678982357 | 0.006347656 | 0.999428723528 | 0.999428723528 |
| text-mixed-short | 256 | 0.999629046298 | 0.005247593 | 0.999281427685 | 0.999281427685 |
| text-mixed-short | 512 | 0.999580525253 | 0.004346848 | 0.999174344179 | 0.999174344179 |
| text-mixed-short | 1024 | 0.999556103459 | 0.003322601 | 0.999037077404 | 0.999037077404 |

- w8a8 冷/热向量最大绝对差：0.000000000；热启动 cache_hit=true cache_status=hit。
- 跨档位误标：把 w8a8 manifest requested_quant 改为 w8a16 后重启 w8a8：ready=True，cache_hit=false，重建后 manifest 恢复 requested_quant=w8a8=True，向量匹配冷启动=True。
- pack-only 暖复用：exit=0，解析报告=True，cache_hit=True，cache_key 与 w8a8 服务一致=True，activation_quant_kernel_count=3，ane_model_count=99。

## 性能、内存与延迟分项（同缓存热启动、同硬件同输入）

| 指标 | w8a8 warm | w8a16 warm | fp16 warm |
| --- | --- | --- | --- |
| 准备：total_prepare_ms | 6531.400000 | 5989.100000 | 13932.900000 |
| 准备：weight_prepare_ms | 946.900000 | 874.600000 | 2101.200000 |
| 准备：ane_compile_ms | 4366.300000 | 3948.600000 | 9890.200000 |
| 准备：ane_load_ms | 489.400000 | 580.200000 | 928.300000 |
| 准备：cache_read_ms | 141.400000 | 97.200000 | 318.200000 |
| 准备：peak_rss_mb | 1121.800000 | 1278.700000 | 1105.000000 |
| 准备日志 cached_weight_bytes | 498417792.000000 | 498416256.000000 | 995229696.000000 |
| 准备日志 fp16_equivalent_weight_bytes | 995229696.000000 | 995229696.000000 | 995229696.000000 |
| 准备日志 weight_blob_reduction_ratio | 0.499193 | 0.499195 | 0.000000 |
| 就绪墙钟 ready_wall_ms | 6591.278625 | 6055.325417 | 14020.181500 |
| cold prepared peak_rss_mb | 1861.200000 | 2138.200000 | 2150.000000 |
| cold total_prepare_ms | 14074.200000 | 9521.600000 | 13246.200000 |
| cold ane_compile_ms | 6484.700000 | 4827.100000 | 8508.400000 |
| original cold peak_rss_mb / total_prepare_ms | 1801.300000 / 12621.900000 | | |

### 单条短文本 hello world

| 指标 | w8a8 warm | w8a16 warm | fp16 warm |
| --- | --- | --- | --- |
| HTTP 往返 p50 ms | 69.522042 | 39.897396 | 50.839230 |
| HTTP 往返 p95 ms | 84.424084 | 43.528585 | 56.753483 |
| HTTP 往返 p99 ms | 102.647311 | 60.504188 | 60.797723 |
| server total_ms p50 | 68.664000 | 39.099000 | 49.914000 |
| server total_ms p95 | 83.200250 | 42.763700 | 55.724200 |
| ane_eval_ms p50 | 36.760000 | 14.683500 | 20.811000 |
| ane_pack_ms p50 | 8.183000 | 4.217500 | 4.910000 |
| ane_unpack_ms p50 | 9.290000 | 8.641500 | 10.232000 |
| cpu_aux_ms p50 | 13.420500 | 11.343000 | 12.999500 |
| forward_ms p50 | 68.625000 | 39.040000 | 49.880000 |
| server ane_kernels | [192] | [96] | [96] |
| server activation_precision | ['int8-per-input-channel-calibrated-symmetric-shared-unit-qdq-dequantized-to-fp16'] | ['fp16'] | ['fp16'] |
| peak_rss_mb max | 1121.800000 | 1278.700000 | 1164.200000 |
| effective_vectors_per_s |  |  |  |
| effective_tokens_per_s |  |  |  |
| server line_count | 60 | 60 | 60 |

### 批量 3 条独立文本（有效吞吐）

| 指标 | w8a8 warm | w8a16 warm | fp16 warm |
| --- | --- | --- | --- |
| HTTP 往返 p50 ms | 260.836709 | 174.661688 | 208.863833 |
| HTTP 往返 p95 ms | 282.261235 | 188.928355 | 226.636323 |
| HTTP 往返 p99 ms | 300.408547 | 189.798871 | 229.864265 |
| server total_ms p50 | 74.471500 | 49.932500 | 58.344500 |
| server total_ms p95 | 129.588000 | 87.458250 | 103.076450 |
| ane_eval_ms p50 | 34.264000 | 16.180500 | 21.330500 |
| ane_pack_ms p50 | 9.462500 | 5.587500 | 5.899000 |
| ane_unpack_ms p50 | 10.786500 | 10.636000 | 11.457000 |
| cpu_aux_ms p50 | 20.424500 | 17.675500 | 19.901000 |
| forward_ms p50 | 74.398000 | 49.853000 | 58.275500 |
| server ane_kernels | [192] | [96] | [96] |
| server activation_precision | ['int8-per-input-channel-calibrated-symmetric-shared-unit-qdq-dequantized-to-fp16'] | ['fp16'] | ['fp16'] |
| peak_rss_mb max | 1121.800000 | 1278.700000 | 1164.200000 |
| effective_vectors_per_s | 11.465054 | 16.932810 | 14.470846 |
| effective_tokens_per_s | 160.510758 | 237.059338 | 202.591845 |
| server line_count | 60 | 60 | 60 |

### 长文本代表

| 指标 | w8a8 warm | w8a16 warm | fp16 warm |
| --- | --- | --- | --- |
| HTTP 往返 p50 ms | 147.640417 | 118.146542 | 140.787541 |
| HTTP 往返 p95 ms | 172.469803 | 126.102996 | 198.166654 |
| HTTP 往返 p99 ms | 179.165793 | 129.817499 | 219.808531 |
| server total_ms p50 | 146.868000 | 117.134000 | 139.871000 |
| server total_ms p95 | 169.892900 | 125.167500 | 196.927800 |
| ane_eval_ms p50 | 32.921000 | 17.914000 | 24.135000 |
| ane_pack_ms p50 | 18.647000 | 13.610000 | 14.426000 |
| ane_unpack_ms p50 | 25.032000 | 22.928000 | 25.928000 |
| cpu_aux_ms p50 | 69.867000 | 62.583000 | 73.512000 |
| forward_ms p50 | 146.758000 | 116.995000 | 139.725000 |
| server ane_kernels | [192] | [96] | [96] |
| server activation_precision | ['int8-per-input-channel-calibrated-symmetric-shared-unit-qdq-dequantized-to-fp16'] | ['fp16'] | ['fp16'] |
| peak_rss_mb max | 1121.800000 | 1278.700000 | 1164.200000 |
| effective_vectors_per_s |  |  |  |
| effective_tokens_per_s |  |  |  |
| server line_count | 15 | 15 | 15 |
- w8a8 单条 n=60，批量 20 批×3 向量 = 60 向量/840 tokens，长文本 n=15（usage {'prompt_tokens': 37, 'total_tokens': 37}）。
- w8a8 进程 RSS 采样（ps rss KB）：{'before_single': None, 'after_phases': None}；超长拒绝 status=400，后续合法请求恢复=True。
- w8a16 单条 n=60，批量 20 批×3 向量 = 60 向量/840 tokens，长文本 n=15（usage {'prompt_tokens': 37, 'total_tokens': 37}）。
- w8a16 进程 RSS 采样（ps rss KB）：{'before_single': None, 'after_phases': None}；超长拒绝 status=400，后续合法请求恢复=True。
- fp16 单条 n=60，批量 20 批×3 向量 = 60 向量/840 tokens，长文本 n=15（usage {'prompt_tokens': 37, 'total_tokens': 37}）。
- fp16 进程 RSS 采样（ps rss KB）：{'before_single': None, 'after_phases': None}；超长拒绝 status=400，后续合法请求恢复=True。
- 峰值内存以引擎 getrusage peak_rss_mb 与外部 ps 采样（若可用）分别记录；以上性能为本机同条件实测描述性数据，不是绝对上限；未以未实测的加速假设替代记录。

## ANE 实际使用外部硬件证据

- 运行期 ioreg H1xANELoadBalancer 记录真实引擎 PID 为 H1xANELoadBalancerDirectPathClient：True；命中片段：['|     "IOUserClientCreator" = "pid 44990, ghost-ane-embed"', '|     "IOUserClientCreator" = "pid 44990, ghost-ane-embed"', '|     "IOUserClientCreator" = "pid 44990, ghost-ane-embed"']
- 原始快照：docs/evidence/t30b-wemm-w8a8.ioreg-H1xANELoadBalancer.txt、docs/evidence/t30b-wemm-w8a8.ioreg-H11ANEIn.txt。
- ioreg H1xANELoadBalancer 中真实引擎 PID 的 IOUserClientCreator 条目数：99（预期 99 个常驻私有 ANE 模型客户端：96 conv 内核 + 3 共享单位尺度激活 qdq 内核；请求期共 192 次 ANE 模型评估）。
- 独立 IOReport 跟踪（ane_trace）：docs/evidence/t30b-wemm-w8a8.ane-trace.json；workload 输出：docs/evidence/t30b-wemm-w8a8.trace-workload.log；外部 trace 汇总：{'child_exit_code': 0, 'host': {'chip': 'Apple M5 Pro', 'hw_model': 'Mac17,8', 'os_version': '27.2.1', 'os_build': '26B131'}, 'instrument': 'IOReport (dlopen /usr/lib/libIOReport.dylib, unprivileged)', 'interval_ms': 50, 'idle_window': {'duration_ms': 340.27, 'sample_count': 1, 'channels': {'PMP0/DCS Floor/ANE-DCS-BW': 8116335, 'PMP0/SOC Floor/ANE-LNK0-AF-BW': 8116336, 'PMP0/SOC Floor/ANE-LNK1-AF-BW': 8116335, 'PMP0/SOC-NI Util BW/SOC-NI8 ANE UP': 6}}, 'workload_window': {'duration_ms': 11642.7, 'sample_count': 115, 'channels': {'PMP0/AF BW/ANE L0 RD': 49435, 'PMP0/AF BW/ANE L0 RD+WR': 49436, 'PMP0/AF BW/ANE L0 WR': 49435, 'PMP0/AF BW/ANE L1 RD': 49436, 'PMP0/AF BW/ANE L1 RD+WR': 49437, 'PMP0/AF BW/ANE L1 WR': 49436, 'PMP0/DCS BW/ANE L0 RD': 49436, 'PMP0/DCS BW/ANE L0 RD+WR': 49436, 'PMP0/DCS BW/ANE L0 WR': 49436, 'PMP0/DCS BW/ANE L1 RD': 49437, 'PMP0/DCS BW/ANE L1 RD+WR': 49437, 'PMP0/DCS BW/ANE L1 WR': 49437, 'PMP0/DCS Floor/ANE-DCS-BW': 278320773, 'PMP0/SOC Floor/ANE-LNK0-AF-BW': 278324692, 'PMP0/SOC Floor/ANE-LNK1-AF-BW': 278324691, 'PMP0/SOC-NI Util BW/SOC-NI8 ANE UP': 4514, 'PMP0/SOC-NI Util BW/SOC-NI9 ANEXL U': 5801}}}
- 服务启动日志确认 96 个投影 conv 内核 weight_precision=int8-per-output-channel-symmetric、activation_precision=int8-per-input-channel-calibrated-symmetric-shared-unit-qdq-dequantized-to-fp16、activation_kernel=shared_unit_qdq_in*、private_models=1，以及 3 个 shared_unit_qdq_in* 激活 qdq 内核（scale_fp16_hex=0x3c00/zero_point=0），24 层主干全部走私有 ANE 并实际评估（见 prepared/kernels/quant 原始日志）。

## 媒体模态 smoke（可选，真实服务 HTTP）

- /props: requested_quant=w8a8 effective_profile=ane-w8a8+cpu-fp32 modalities=['text', 'image', 'audio'] weight_precision=int8-per-output-channel-symmetric activation_precision=int8-per-input-channel-calibrated-symmetric-shared-unit-qdq-dequantized-to-fp16
- image+text: HTTP 200 dim=1024 finite=True l2_norm=1.0000879497148136 usage={'prompt_tokens': 74, 'total_tokens': 74} weight_precision=int8-per-output-channel-symmetric activation_precision=int8-per-input-channel-calibrated-symmetric-shared-unit-qdq-dequantized-to-fp16
- audio+text: HTTP 200 dim=1024 finite=True l2_norm=1.0003829046033972 usage={'prompt_tokens': 167, 'total_tokens': 167} weight_precision=int8-per-output-channel-symmetric activation_precision=int8-per-input-channel-calibrated-symmetric-shared-unit-qdq-dequantized-to-fp16
- 随后文本恢复: {'status': 200, 'ok': True}；服务退出码=0；启动日志 kernel 记录数=96；媒体塔仍为 CPU FP32（不虚报 ANE）。原始：/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t30b-private-ane-w8a8/docs/evidence/t30b-wemm-w8a8.media-smoke.json / /Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t30b-private-ane-w8a8/docs/evidence/t30b-wemm-w8a8.media-smoke.log

## 拒绝/恢复与只读源

- 只读模型目录运行前后文件清单/大小/mtime/小文件 SHA-256 完全一致：True。
- Gemma Core ML + w8a8 拒绝：{'input': '--pack-only -m <EmbeddingGemma 2 Core ML package> --ane-quant w8a8', 'expected': 'exit 1; explicit diagnostic: w8a8 not supported by Gemma Core ML backend, only WeMM private ANE; no cache prepared; never substituted with another mode', 'exit_code': 1, 'output': '{\n  "mode": "pack-only",\n  "status": "error",\n  "valid": false,\n  "pack_complete": false,\n  "listened": false,\n  "backend": "coreml-gemma",\n  "model_source": "/Volumes/外挂/cache/gemma-coreml/junmo-k-embeddinggemma-2-ane",\n  "cache_root": "/Volumes/外挂/cache/t30b-wemm-w8a8-gemma-reject-cache",\n  "cache_root_source": "cli:--cache-dir",\n  "error": "option \'--ane-quant w8a8\' is not supported by the EmbeddingGemma 2 Core ML backend; w8a8 is implemented only on the WeMM private ANE backend (Gemma supports original, fp16, auto and w8a16)",\n  "timings_ms": {\n    "process": 3.826833\n  }\n}\n\nghost-ane-embed: pack-only cache root: /Volumes/外挂/cache/t30b-wemm-w8a8-gemma-reject-cache (source=cli:--cache-dir)\nghost-ane-embed: pack-only failed: option \'--ane-quant w8a8\' is not supported by the EmbeddingGemma 2 Core ML backend; w8a8 is implemented only on the WeMM private ANE backend (Gemma supports original, fp16, auto and w8a16)\n', 'cache_created': False, 'pass': True}
- 所有真实子进程由精确 PID SIGTERM 停止并已回收；退出码：w8a8_cold=0, w8a8_warm=0, w8a16_cold=0, w8a16_warm=0, fp16_cold=0, fp16_warm=0, original_cold=0, w8a8_tamper_recovered=0。

原始证据文件：

- help: docs/evidence/t30b-wemm-w8a8.help.txt
- cli_json: docs/evidence/t30b-wemm-w8a8.cli.json
- pack_only: docs/evidence/t30b-wemm-w8a8.pack-only-warm.json
- tamper_json: docs/evidence/t30b-wemm-w8a8.tamper.json
- responses_json: docs/evidence/t30b-wemm-w8a8.responses.json
- log_w8a8-cold: docs/evidence/t30b-wemm-w8a8.w8a8-cold.log
- log_w8a8-warm: docs/evidence/t30b-wemm-w8a8.w8a8-warm.log
- log_w8a16-cold: docs/evidence/t30b-wemm-w8a8.w8a16-cold.log
- log_w8a16-warm: docs/evidence/t30b-wemm-w8a8.w8a16-warm.log
- log_fp16-cold: docs/evidence/t30b-wemm-w8a8.fp16-cold.log
- log_fp16-warm: docs/evidence/t30b-wemm-w8a8.fp16-warm.log
- log_original-cold: docs/evidence/t30b-wemm-w8a8.original-cold.log
- log_w8a8-tamper-recovered: docs/evidence/t30b-wemm-w8a8.w8a8-tamper-recovered.log
- ane_trace: docs/evidence/t30b-wemm-w8a8.ane-trace.json
- trace_workload: docs/evidence/t30b-wemm-w8a8.trace-workload.log
- ioreg_loadbalancer: docs/evidence/t30b-wemm-w8a8.ioreg-H1xANELoadBalancer.txt
- ioreg_h11anein: docs/evidence/t30b-wemm-w8a8.ioreg-H11ANEIn.txt
- json: docs/evidence/t30b-wemm-w8a8.json
- md: docs/evidence/t30b-wemm-w8a8.md
- media_smoke_json: /Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t30b-private-ane-w8a8/docs/evidence/t30b-wemm-w8a8.media-smoke.json
- media_smoke_log: /Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t30b-private-ane-w8a8/docs/evidence/t30b-wemm-w8a8.media-smoke.log
