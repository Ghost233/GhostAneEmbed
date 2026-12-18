"""Cosine acceptance checks with the project's precision thresholds."""
from __future__ import annotations

import numpy as np

THRESHOLDS = {
    "fp32": 0.9999,
    "fp16": 0.999,
    "w8a16": 0.995,
    "w8a8": 0.995,
    "w4a16": 0.995,
}
PROFILE_NOTES = {
    "fp32": "CPU FP32 against the official PyTorch reference",
    "fp16": "FP16 from a high-precision source against the official reference",
    "w8a16": "W8A16 against the official reference",
    "w8a8": "W8A8 against the official reference",
    "w4a16": "W4A16 (or an already-quantized source) against the same-source CPU FP32 dequantized reference",
}


def threshold_for_profile(profile):
    if profile not in THRESHOLDS:
        raise ValueError(f"Unknown precision profile: {profile!r}")
    return THRESHOLDS[profile]


def cosine(left, right):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.shape != right.shape:
        raise ValueError(f"shape mismatch: {left.shape} != {right.shape}")
    if left.size == 0:
        raise ValueError("cannot compare empty vectors")
    left_norm = np.linalg.norm(left)
    right_norm = np.linalg.norm(right)
    if left_norm == 0 or right_norm == 0:
        raise ValueError("cannot compute cosine with a zero vector")
    return float((left * right).sum() / (left_norm * right_norm))


def _as_dimension_map(vectors):
    result = {}
    for key, value in vectors.items():
        try:
            dimension = int(key)
        except (TypeError, ValueError):
            raise ValueError(f"invalid dimension key: {key!r}")
        if dimension in result:
            raise ValueError(f"duplicate dimension: {dimension}")
        result[dimension] = np.asarray(value)
    return result


def compare_vectors(reference, candidate, *, profile="fp32"):
    reference = _as_dimension_map(reference)
    candidate = _as_dimension_map(candidate)
    missing = sorted(set(reference) - set(candidate))
    extra = sorted(set(candidate) - set(reference))
    if missing or extra:
        raise ValueError(f"candidate dimensions do not match reference: missing={missing} extra={extra}")
    threshold = threshold_for_profile(profile)
    rows = []
    for dimension in sorted(reference):
        value = cosine(reference[dimension], candidate[dimension])
        rows.append({"dimension": dimension, "cosine": value,
                     "threshold": threshold, "passed": value >= threshold})
    return rows
