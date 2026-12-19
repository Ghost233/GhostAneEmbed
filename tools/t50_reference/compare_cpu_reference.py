#!/usr/bin/env python3
"""Compare the T50 native CPU-reference probe output with official PyTorch vectors."""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np


def cosine(a, b) -> float:
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    return float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--probe", required=True)
    parser.add_argument("--threshold", type=float, default=0.9999)
    args = parser.parse_args()

    vectors = np.load(Path(args.reference_dir) / "vectors.npz")
    raw = Path(args.probe).read_bytes()
    offset = 0
    (count,) = struct.unpack_from("i", raw, offset)
    offset += 4
    failures = 0
    for _ in range(count):
        (dim,) = struct.unpack_from("i", raw, offset)
        offset += 4
        value = np.frombuffer(raw, dtype=np.float32, count=dim, offset=offset)
        offset += 4 * dim
        official = vectors[f"{args.case}__official_{dim}"]
        protocol = vectors[f"{args.case}__bf16_prefix_{dim}"]
        cos_official = cosine(value, official)
        cos_protocol = cosine(value, protocol)
        norm = float(np.linalg.norm(value.astype(np.float64)))
        ok = cos_official >= args.threshold
        failures += 0 if ok else 1
        print(f"{dim:5d} cos_official={cos_official:.9f} cos_bf16_prefix={cos_protocol:.9f} "
              f"l2={norm:.6f} {'PASS' if ok else 'FAIL'}")
    print(f"{count} dimensions, {failures} failure(s), threshold={args.threshold}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())