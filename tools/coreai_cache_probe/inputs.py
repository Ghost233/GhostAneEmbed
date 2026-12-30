import sys
from pathlib import Path

import numpy as np

table = np.memmap(
    Path(sys.argv[1]).parent / "embeddings.bf16", mode="r", dtype="<u2"
).reshape(-1, 512)
s = 8192
r = np.arange(s, dtype=np.int32)[:, None]
k = r // 512 * 512 - 512 + np.arange(1536, dtype=np.int32)
for n in (8192, 6201):
    ids = np.random.default_rng(n).integers(1000, 12000, size=n)
    ids[0] = 2
    ids[-1] = 1
    x = np.zeros((s, 512), np.float16)
    x[:n] = (table[ids].astype(np.uint32) << 16).view(np.float32) * np.float32(
        np.sqrt(512)
    )
    mask = ((k >= 0) & (k < n) & (r < n) & (np.abs(r - k) <= 512)) | (r == k)
    for key, data in {
        "inputs_embeds": x,
        "band_bias": np.where(mask, 0, -10000),
        "key_bias": np.where(r < n, 0, -10000),
        "pool": np.where(r < n, 2**-10, 0),
    }.items():
        data.astype(np.float16).tofile(f"{n}-{key}.bin")
