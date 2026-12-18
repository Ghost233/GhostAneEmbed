# WeMM long-sequence official reference (qwen3_5_text)

- Model directory: /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official
- Requested dtype: float32; actual: torch.float32
- Device: cpu
- Native dimension: 1024
- MRL dimensions: [64, 128, 256, 512, 1024]
- Pooling normalization: bf16_prefix
- Internal attention implementation: sdpa (official full unpadded forward, use_cache=False)
- Chunk sizes for boundary probes: [7, 64, 333, 512, 1000, 3000]

| case | tokens | forward s | peak RSS MiB | boundary probes |
| --- | ---: | ---: | ---: | ---: |
| long-64 | 64 | 8.045 | 3322.4 | 10 |
| long-512 | 512 | 71.481 | 3322.4 | 81 |
| long-2048 | 2048 | 50.395 | 3322.4 | 328 |
| long-8192 | 8192 | 84.684 | 3374.2 | 18 |
| long-32768 | 32768 | 417.400 | 5121.7 | 74 |

All pooled vectors passed independent finite + unit-norm checks within the bf16_prefix tolerance.
Boundary hidden states are final-norm official outputs at each requested chunk end.
Total wall time: 638.34s (model load 2.98s).
