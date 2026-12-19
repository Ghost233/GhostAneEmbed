# T24 WeMM long raw-text official reference (float32, cpu)

- Model: `tencent/WeMM-Embedding-Omni-0.9B` @ `027287f57de3d701f73361bfd35a141c997ebd81`
- Model directory: `/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official`
- Cases: `/Volumes/外挂/Ghost233HomeRepo/worktrees/GhostAneEmbed-t24-wemm-long-context/tools/t24_reference/cases/long-text.json` sha256 `e76d6b2bb9f3f64f1b0f85a14fd1d2c68b843f78683461bea921eca70c0b83eb`
- Runtime: {'python': '3.12.15', 'torch': '2.14.1', 'transformers': '5.11.0', 'numpy': '2.5.3', 'platform': 'macOS-27.2.1-arm64-arm-64bit', 'machine': 'arm64'}
- Native dimension: 1024; MRL: [64, 128, 256, 512, 1024]; pooling: bf16_prefix
- Forward: official full unpadded sequence, SDPA, use_cache=False, CPU FP32

| case | original tokens | evaluated tokens | truncated | forward s | vector alias |
| --- | ---: | ---: | --- | ---: | --- |
| text-64 | 64 | 64 | False | 7.669 | - |
| text-65 | 65 | 65 | False | 6.636 | - |
| text-512 | 512 | 512 | False | 7.482 | - |
| text-2048 | 2048 | 2048 | False | 9.178 | - |
| text-8192 | 8192 | 8192 | False | 23.256 | - |
| text-32768 | 32768 | 32768 | False | 142.210 | - |
| text-65-truncated-64 | 65 | 64 | True | 8.179 | - |
| text-2048-truncated-512 | 2048 | 512 | True | 9.676 | - |
| text-8192-truncated-2048 | 8192 | 2048 | True | 12.493 | - |
| text-32769-truncated-32768 | 32769 | 32768 | True | 0.000 | text-32768 |

All pooled vectors passed independent finite + bf16_prefix unit-norm checks.
Total wall time: 240.87s (model load 10.76s).
