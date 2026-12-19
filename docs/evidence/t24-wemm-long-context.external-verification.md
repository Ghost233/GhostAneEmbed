# T24 WeMM 长上下文服务独立复核

- 生成时间（UTC）：2026-12-19T03:58:04.943616+00:00
- 参考包：tools/t24_reference/references/WeMM-Embedding-Omni-0.9B-long-text；cases=10，vectors=50；vectors.npz SHA-256 4e6c8ef0a40a9ee70d519fda24b369953b289804f9b9b143637d8986081e4cf2
- 输入文件：tools/t24_reference/cases/long-text.json SHA-256 e76d6b2bb9f3f64f1b0f85a14fd1d2c68b843f78683461bea921eca70c0b83eb
- 汇总：records=62，official vector comparisons=39，HTTP 400 rejections=2，recovery=10，failures=0
- 最小官方余弦：0.9997164934557635（门限 0.999）；最大范数误差：0.0009849422769006022（门限 0.005）；最大绝对差：0.006103515674999997

| id | input case | dim | HTTP | orig/eval | truncated | chunks | context | cosine | norm err | 结果 |
| --- | --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| A-baseline-before | text | 1024 | 200 | 7/7 | False | 1 | 32768 | n/a | 0.000031 | PASS |
| A-text-64-d1024 | text-64 | 1024 | 200 | 64/64 | False | 1 | 32768 | 0.999901261 | 0.000230 | PASS |
| A-text-64-d64 | text-64 | 64 | 200 | 64/64 | False | 1 | 32768 | 0.999918727 | 0.000062 | PASS |
| A-text-64-d128 | text-64 | 128 | 200 | 64/64 | False | 1 | 32768 | 0.999924709 | 0.000620 | PASS |
| A-text-64-d256 | text-64 | 256 | 200 | 64/64 | False | 1 | 32768 | 0.999906134 | 0.000216 | PASS |
| A-text-64-d512 | text-64 | 512 | 200 | 64/64 | False | 1 | 32768 | 0.999902171 | 0.000015 | PASS |
| A-baseline-after-text-64 | text | 1024 | 200 | 7/7 | False | 1 | 32768 | n/a | 0.000031 | PASS |
| A-text-65-d1024 | text-65 | 1024 | 200 | 65/65 | False | 2 | 32768 | 0.999906682 | 0.000253 | PASS |
| A-text-65-d64 | text-65 | 64 | 200 | 65/65 | False | 2 | 32768 | 0.999939600 | 0.000570 | PASS |
| A-text-65-d128 | text-65 | 128 | 200 | 65/65 | False | 2 | 32768 | 0.999936544 | 0.000030 | PASS |
| A-text-65-d256 | text-65 | 256 | 200 | 65/65 | False | 2 | 32768 | 0.999923786 | 0.000300 | PASS |
| A-text-65-d512 | text-65 | 512 | 200 | 65/65 | False | 2 | 32768 | 0.999914298 | 0.000023 | PASS |
| A-baseline-after-text-65 | text | 1024 | 200 | 7/7 | False | 1 | 32768 | n/a | 0.000031 | PASS |
| A-text-512-d1024 | text-512 | 1024 | 200 | 512/512 | False | 8 | 32768 | 0.999862582 | 0.000060 | PASS |
| A-text-512-d64 | text-512 | 64 | 200 | 512/512 | False | 8 | 32768 | 0.999913249 | 0.000674 | PASS |
| A-text-512-d128 | text-512 | 128 | 200 | 512/512 | False | 8 | 32768 | 0.999884772 | 0.000522 | PASS |
| A-text-512-d256 | text-512 | 256 | 200 | 512/512 | False | 8 | 32768 | 0.999877511 | 0.000124 | PASS |
| A-text-512-d512 | text-512 | 512 | 200 | 512/512 | False | 8 | 32768 | 0.999859890 | 0.000038 | PASS |
| A-baseline-after-text-512 | text | 1024 | 200 | 7/7 | False | 1 | 32768 | n/a | 0.000031 | PASS |
| A-text-2048-d1024 | text-2048 | 1024 | 200 | 2048/2048 | False | 32 | 32768 | 0.999869551 | 0.000091 | PASS |
| A-text-2048-d64 | text-2048 | 64 | 200 | 2048/2048 | False | 32 | 32768 | 0.999919487 | 0.000985 | PASS |
| A-text-2048-d128 | text-2048 | 128 | 200 | 2048/2048 | False | 32 | 32768 | 0.999906499 | 0.000647 | PASS |
| A-text-2048-d256 | text-2048 | 256 | 200 | 2048/2048 | False | 32 | 32768 | 0.999887300 | 0.000242 | PASS |
| A-text-2048-d512 | text-2048 | 512 | 200 | 2048/2048 | False | 32 | 32768 | 0.999868808 | 0.000096 | PASS |
| A-baseline-after-text-2048 | text | 1024 | 200 | 7/7 | False | 1 | 32768 | n/a | 0.000031 | PASS |
| A-text-8192-d1024 | text-8192 | 1024 | 200 | 8192/8192 | False | 128 | 32768 | 0.999764442 | 0.000246 | PASS |
| A-text-8192-d64 | text-8192 | 64 | 200 | 8192/8192 | False | 128 | 32768 | 0.999872194 | 0.000374 | PASS |
| A-text-8192-d128 | text-8192 | 128 | 200 | 8192/8192 | False | 128 | 32768 | 0.999841464 | 0.000365 | PASS |
| A-text-8192-d256 | text-8192 | 256 | 200 | 8192/8192 | False | 128 | 32768 | 0.999809227 | 0.000144 | PASS |
| A-text-8192-d512 | text-8192 | 512 | 200 | 8192/8192 | False | 128 | 32768 | 0.999767992 | 0.000133 | PASS |
| A-baseline-after-text-8192 | text | 1024 | 200 | 7/7 | False | 1 | 32768 | n/a | 0.000031 | PASS |
| A-text-32768-d1024 | text-32768 | 1024 | 200 | 32768/32768 | False | 512 | 32768 | 0.999716493 | 0.000081 | PASS |
| A-text-32768-d64 | text-32768 | 64 | 200 | 32768/32768 | False | 512 | 32768 | 0.999804766 | 0.000133 | PASS |
| A-text-32768-d128 | text-32768 | 128 | 200 | 32768/32768 | False | 512 | 32768 | 0.999796697 | 0.000678 | PASS |
| A-text-32768-d256 | text-32768 | 256 | 200 | 32768/32768 | False | 512 | 32768 | 0.999758415 | 0.000219 | PASS |
| A-text-32768-d512 | text-32768 | 512 | 200 | 32768/32768 | False | 512 | 32768 | 0.999722722 | 0.000153 | PASS |
| A-baseline-after-text-32768 | text | 1024 | 200 | 7/7 | False | 1 | 32768 | n/a | 0.000031 | PASS |
| A-batch-mixed-mrl64 | batch | 64 | 200 | 64/64 | False | 1 | 32768 | n/a | 0.000062 | PASS |
| A-batch-mixed-mrl64 | batch | 64 | 200 | 65/65 | False | 2 | 32768 | n/a | 0.000570 | PASS |
| A-batch-mixed-mrl64 | batch | 64 | 200 | 2048/2048 | False | 32 | 32768 | n/a | 0.000985 | PASS |
| A-batch-mixed-mrl64 | batch | 64 | 200 | 65/65 | False | 2 | 32768 | n/a | 0.000570 | PASS |
| A-batch-mixed-mrl64 | batch | 64 | 200 | 512/512 | False | 8 | 32768 | n/a | 0.000674 | PASS |
| A-baseline-after-batch | text | 1024 | 200 | 7/7 | False | 1 | 32768 | n/a | 0.000031 | PASS |
| A-overlong-32769-single | rejection | - | 400 | - | - | - | - | - | - | PASS |
| A-overlong-32769-batch | rejection | - | 400 | - | - | - | - | - | - | PASS |
| A-baseline-after-rejections | text | 1024 | 200 | 7/7 | False | 1 | 32768 | n/a | 0.000031 | PASS |
| B-baseline-before | text | 1024 | 200 | 7/7 | False | 1 | 512 | n/a | 0.000031 | PASS |
| B-text-512-d1024 | text-512 | 1024 | 200 | 512/512 | False | 8 | 512 | 0.999862582 | 0.000060 | PASS |
| B-text-2048-truncated-512-d1024 | text-2048-truncated-512 | 1024 | 200 | 2048/512 | True | 8 | 512 | 0.999895905 | 0.000185 | PASS |
| B-text-2048-truncated-512-d64 | text-2048-truncated-512 | 64 | 200 | 2048/512 | True | 8 | 512 | 0.999922519 | 0.000214 | PASS |
| B-text-8192-truncated-512 | text-2048-truncated-512 | 1024 | 200 | 8192/512 | True | 8 | 512 | 0.999895905 | 0.000185 | PASS |
| B-text-32768-truncated-512 | text-2048-truncated-512 | 1024 | 200 | 32768/512 | True | 8 | 512 | 0.999895905 | 0.000185 | PASS |
| B-batch-mixed-truncation | batch | 1024 | 200 | 65/65 | False | 2 | 512 | n/a | 0.000253 | PASS |
| B-batch-mixed-truncation | batch | 1024 | 200 | 2048/512 | True | 8 | 512 | n/a | 0.000185 | PASS |
| B-batch-mixed-truncation | batch | 1024 | 200 | 512/512 | False | 8 | 512 | n/a | 0.000060 | PASS |
| B-batch-mixed-truncation | batch | 1024 | 200 | 32768/512 | True | 8 | 512 | n/a | 0.000185 | PASS |
| B-baseline-after-batch | text | 1024 | 200 | 7/7 | False | 1 | 512 | n/a | 0.000031 | PASS |
| C-baseline-before | text | 1024 | 200 | 7/7 | False | 1 | 32768 | n/a | 0.000031 | PASS |
| C-text-32769-truncated-32768-d1024 | text-32769-truncated-32768 | 1024 | 200 | 32769/32768 | True | 512 | 32768 | 0.999716493 | 0.000081 | PASS |
| C-text-65-d1024 | text-65 | 1024 | 200 | 65/65 | False | 2 | 32768 | 0.999906682 | 0.000253 | PASS |
| C-baseline-after | text | 1024 | 200 | 7/7 | False | 1 | 32768 | n/a | 0.000031 | PASS |
| D-text-65-truncated-64-d1024 | text-65-truncated-64 | 1024 | 200 | 65/64 | True | 1 | 64 | 0.999913843 | 0.000043 | PASS |
| D-text-64-exact-d1024 | text-64 | 1024 | 200 | 64/64 | False | 1 | 64 | 0.999901261 | 0.000230 | PASS |
| D-batch-64-boundary | batch | 1024 | 200 | 65/64 | True | 1 | 64 | n/a | 0.000043 | PASS |
| D-batch-64-boundary | batch | 1024 | 200 | 64/64 | False | 1 | 64 | n/a | 0.000230 | PASS |

## 恢复与日志

- A-baseline-after-text-64: byte_identical=True
- A-baseline-after-text-65: byte_identical=True
- A-baseline-after-text-512: byte_identical=True
- A-baseline-after-text-2048: byte_identical=True
- A-baseline-after-text-8192: byte_identical=True
- A-baseline-after-text-32768: byte_identical=True
- A-baseline-after-batch: byte_identical=True
- A-baseline-after-rejections: byte_identical=True
- B-baseline-after-batch: byte_identical=True
- C-baseline-after: byte_identical=True
- service-A.log: 201 lines, 50640 bytes, sha256 d0f34b280320a708257e18ea58691c9878b547262eaefedd67ea7ffa9a4ac0bc
- service-B.log: 133 lines, 29549 bytes, sha256 e024de95613398dc48d507ae0192799faa4ec30409254d54006343b8b877f773
- service-C.log: 118 lines, 24988 bytes, sha256 eb29b32196bfafc45bcaf91ebc2f22de42ba7eeda1333ebf6af9b78a4dbdd654
- service-D.log: 119 lines, 25144 bytes, sha256 5305870d9a17d71fe544066ed71e807cb1e2dd026ca6f66026ff6d700bac4904
