"""Matryoshka representation learning (MRL) pooling, implemented independently.

The WeMM-Embedding-Omni checkpoint declares its normalization protocol in
config.json. This module implements that protocol without importing the
checkpoint's own code so it can serve as an independent cross-check.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

NORMALIZATION_MODES = ("bf16_prefix", "bf16_full_then_fp32_mrl")
# bf16_prefix normalizes in bfloat16, so unit norm only holds to bf16 precision.
NORM_TOLERANCES = {"bf16_prefix": 5e-3, "bf16_full_then_fp32_mrl": 1e-5}


def norm_tolerance(normalization):
    if normalization not in NORM_TOLERANCES:
        raise ValueError(f"Unsupported normalization: {normalization!r}")
    return NORM_TOLERANCES[normalization]


def _as_float_tensor(value):
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", torch.float32)
    array = np.asarray(value)
    if array.dtype == object or not np.issubdtype(array.dtype, np.number):
        raise ValueError("hidden states must be numeric")
    return torch.as_tensor(array, dtype=torch.float32)


def _validate_dimension(dimension, output_dimension):
    if dimension is None:
        return
    if type(dimension) is not int or not 1 <= dimension <= output_dimension:
        raise ValueError(f"Invalid MRL dimension: {dimension!r}")


def mrl_dimensions(output_dimension, dimensions):
    """Return the sorted MRL dimensions plus the native output dimension."""
    if type(output_dimension) is not int or output_dimension < 1:
        raise ValueError(f"Invalid output dimension: {output_dimension!r}")
    result = {output_dimension}
    for size in dimensions or ():
        if type(size) is not int or not 1 <= size <= output_dimension:
            raise ValueError(f"Invalid MRL dimension: {size!r}")
        result.add(size)
    return tuple(sorted(result))


def pool(hidden, dimension=None, *, output_dimension=None, normalize=True,
         normalization="bf16_prefix"):
    """Pool last-token hidden states the way the checkpoint declares.

    Returns a float32 numpy array. The bf16 casts are intentional: they are
    part of the checkpoint's declared numerics, not an implementation detail.
    """
    if normalization not in NORMALIZATION_MODES:
        raise ValueError(f"Unsupported normalization: {normalization!r}")
    value = _as_float_tensor(hidden)
    if value.ndim < 1:
        raise ValueError("hidden states must have at least one dimension")
    output_dimension = output_dimension or value.shape[-1]
    if type(output_dimension) is not int or not 1 <= output_dimension <= value.shape[-1]:
        raise ValueError("Invalid embedding output dimension")
    _validate_dimension(dimension, output_dimension)
    value = value[..., :output_dimension].to(torch.bfloat16)
    if normalization == "bf16_prefix":
        if dimension is not None:
            value = value[..., :dimension]
        return (F.normalize(value, p=2, dim=-1).float() if normalize else value.float()).numpy()
    value = F.normalize(value, p=2, dim=-1).float() if normalize else value.float()
    if dimension is not None:
        value = value[..., :dimension]
        if normalize:
            value = F.normalize(value, p=2, dim=-1)
    return value.numpy()


def check_vector(vector, *, atol=1e-5):
    """Return a list of human-readable problems; empty means the vector passed."""
    array = np.asarray(vector)
    if array.size == 0:
        return ["empty vector"]
    problems = []
    if not np.isfinite(array).all():
        problems.append("vector contains non-finite values")
    norms = np.linalg.norm(array.astype(np.float64), axis=-1)
    if not np.allclose(norms, 1.0, atol=atol):
        problems.append(f"vector is not L2-normalized: norms={norms.tolist()}")
    return problems
