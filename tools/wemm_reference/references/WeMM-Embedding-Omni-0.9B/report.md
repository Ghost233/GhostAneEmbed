# WeMM reference vectors (tencent/WeMM-Embedding-Omni-0.9B)

- Model directory: `/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official`
- Requested dtype: float32; actual: torch.float32
- Device: cpu
- Native dimension: 1024
- MRL dimensions: [64, 128, 256, 512, 1024]
- Pooling normalization: bf16_prefix

### text-en-basic

- Input: "hello world"
- Tokens: 7
- Token preview: <\|im_start\|> user Ċ hello Ġworld <\|im_end\|> <embedding>

| check | expected | actual | result |
| --- | --- | --- | --- |
| tokenization/final_token | 248077 | 248077 (the final valid token must be <embedding>) | PASS |
| recurrence/layer_count | 24 | 24 | PASS |
| native/dimension | 1024 | 1024 | PASS |
| mrl/064/finite_unit_norm | finite, \|v\|=1 +/- 0.005 | passed | PASS |
| mrl/064/cosine_vs_official | >= 0.999999 | 1.000000000 | PASS |
| mrl/128/finite_unit_norm | finite, \|v\|=1 +/- 0.005 | passed | PASS |
| mrl/128/cosine_vs_official | >= 0.999999 | 1.000000000 | PASS |
| mrl/256/finite_unit_norm | finite, \|v\|=1 +/- 0.005 | passed | PASS |
| mrl/256/cosine_vs_official | >= 0.999999 | 1.000000000 | PASS |
| mrl/512/finite_unit_norm | finite, \|v\|=1 +/- 0.005 | passed | PASS |
| mrl/512/cosine_vs_official | >= 0.999999 | 1.000000000 | PASS |
| mrl/1024/finite_unit_norm | finite, \|v\|=1 +/- 0.005 | passed | PASS |
| mrl/1024/cosine_vs_official | >= 0.999999 | 1.000000000 | PASS |
| native/cosine_vs_official | >= 0.999999 | 1.000000000 | PASS |
| mrl/064/prefix_consistency | max \|diff\| <= 1e-6 | 0.000e+00 | PASS |
| mrl/128/prefix_consistency | max \|diff\| <= 1e-6 | 0.000e+00 | PASS |
| mrl/256/prefix_consistency | max \|diff\| <= 1e-6 | 0.000e+00 | PASS |
| mrl/512/prefix_consistency | max \|diff\| <= 1e-6 | 0.000e+00 | PASS |
| mrl/1024/prefix_consistency | max \|diff\| <= 1e-6 | 0.000e+00 | PASS |

### text-zh-basic

- Input: "微信多模态嵌入模型"
- Tokens: 11
- Token preview: <\|im_start\|> user Ċ å¾®ä¿¡ å¤ļ æ¨¡ æĢģ åµĮåħ¥ æ¨¡åŀĭ <\|im_end\|> <embedding>

| check | expected | actual | result |
| --- | --- | --- | --- |
| tokenization/final_token | 248077 | 248077 (the final valid token must be <embedding>) | PASS |
| recurrence/layer_count | 24 | 24 | PASS |
| native/dimension | 1024 | 1024 | PASS |
| mrl/064/finite_unit_norm | finite, \|v\|=1 +/- 0.005 | passed | PASS |
| mrl/064/cosine_vs_official | >= 0.999999 | 1.000000000 | PASS |
| mrl/128/finite_unit_norm | finite, \|v\|=1 +/- 0.005 | passed | PASS |
| mrl/128/cosine_vs_official | >= 0.999999 | 1.000000000 | PASS |
| mrl/256/finite_unit_norm | finite, \|v\|=1 +/- 0.005 | passed | PASS |
| mrl/256/cosine_vs_official | >= 0.999999 | 1.000000000 | PASS |
| mrl/512/finite_unit_norm | finite, \|v\|=1 +/- 0.005 | passed | PASS |
| mrl/512/cosine_vs_official | >= 0.999999 | 1.000000000 | PASS |
| mrl/1024/finite_unit_norm | finite, \|v\|=1 +/- 0.005 | passed | PASS |
| mrl/1024/cosine_vs_official | >= 0.999999 | 1.000000000 | PASS |
| native/cosine_vs_official | >= 0.999999 | 1.000000000 | PASS |
| mrl/064/prefix_consistency | max \|diff\| <= 1e-6 | 0.000e+00 | PASS |
| mrl/128/prefix_consistency | max \|diff\| <= 1e-6 | 0.000e+00 | PASS |
| mrl/256/prefix_consistency | max \|diff\| <= 1e-6 | 0.000e+00 | PASS |
| mrl/512/prefix_consistency | max \|diff\| <= 1e-6 | 0.000e+00 | PASS |
| mrl/1024/prefix_consistency | max \|diff\| <= 1e-6 | 0.000e+00 | PASS |

### text-mixed-short

- Input: "GhostAneEmbed 在 Apple Silicon 上运行 WeMM 0.9B。"
- Tokens: 24
- Token preview: <\|im_start\|> user Ċ Ghost A ne Embed Ġ åľ¨ ĠApple ĠSilicon Ġ ä¸Ĭ è¿Ĳè¡Į ĠWe MM Ġ 0 . 9 B ãĢĤ <\|im_end\|> <embedding>

| check | expected | actual | result |
| --- | --- | --- | --- |
| tokenization/final_token | 248077 | 248077 (the final valid token must be <embedding>) | PASS |
| recurrence/layer_count | 24 | 24 | PASS |
| native/dimension | 1024 | 1024 | PASS |
| mrl/064/finite_unit_norm | finite, \|v\|=1 +/- 0.005 | passed | PASS |
| mrl/064/cosine_vs_official | >= 0.999999 | 1.000000000 | PASS |
| mrl/128/finite_unit_norm | finite, \|v\|=1 +/- 0.005 | passed | PASS |
| mrl/128/cosine_vs_official | >= 0.999999 | 1.000000000 | PASS |
| mrl/256/finite_unit_norm | finite, \|v\|=1 +/- 0.005 | passed | PASS |
| mrl/256/cosine_vs_official | >= 0.999999 | 1.000000000 | PASS |
| mrl/512/finite_unit_norm | finite, \|v\|=1 +/- 0.005 | passed | PASS |
| mrl/512/cosine_vs_official | >= 0.999999 | 1.000000000 | PASS |
| mrl/1024/finite_unit_norm | finite, \|v\|=1 +/- 0.005 | passed | PASS |
| mrl/1024/cosine_vs_official | >= 0.999999 | 1.000000000 | PASS |
| native/cosine_vs_official | >= 0.999999 | 1.000000000 | PASS |
| mrl/064/prefix_consistency | max \|diff\| <= 1e-6 | 0.000e+00 | PASS |
| mrl/128/prefix_consistency | max \|diff\| <= 1e-6 | 0.000e+00 | PASS |
| mrl/256/prefix_consistency | max \|diff\| <= 1e-6 | 0.000e+00 | PASS |
| mrl/512/prefix_consistency | max \|diff\| <= 1e-6 | 0.000e+00 | PASS |
| mrl/1024/prefix_consistency | max \|diff\| <= 1e-6 | 0.000e+00 | PASS |

## Summary

57 checks, 57 passed, 0 failed.
- text-en-basic: PASS
- text-zh-basic: PASS
- text-mixed-short: PASS
