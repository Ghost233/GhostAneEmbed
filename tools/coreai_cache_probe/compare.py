import numpy as np

for n in [8192, 6201]:

    def vector(tag, i, n=n):
        v = np.fromfile(f"{tag}-{n}-{i}.bin", np.float32).astype(np.float64)
        assert v.size == 768 and np.all(np.isfinite(v)) and np.linalg.norm(v) > 0
        return v

    x = vector("ref", 1)
    y = vector("ai", 1)
    cosine = x @ y / np.linalg.norm(x) / np.linalg.norm(y)
    print(
        n,
        "cosine",
        cosine,
        "max_abs",
        np.max(abs(x - y)),
        "norms",
        np.linalg.norm(x),
        np.linalg.norm(y),
        "repeat",
        np.max(abs(y - vector("ai", 0))),
    )
    assert cosine >= 0.999, "Core ML parity below 0.999"
