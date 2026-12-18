"""Layered evidence checkpoints and their on-disk container."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

METADATA_KEY = "__metadata__"


def checkpoint_names(num_layers, mrl_dimensions, output_dimension=None):
    """Declared checkpoint order: tokenization, recurrence, pooling, final."""
    if type(num_layers) is not int or num_layers < 1:
        raise ValueError("num_layers must be a positive integer")
    dimensions = tuple(sorted(set(mrl_dimensions)))
    if not dimensions:
        raise ValueError("mrl_dimensions must not be empty")
    output_dimension = output_dimension or max(dimensions)
    names = [
        "tokenization/input_ids",
        "tokenization/attention_mask",
        "tokenization/position_ids",
        "embedding/token_embeddings",
    ]
    for index in range(num_layers):
        names += [
            f"recurrence/layer_{index:02d}.input",
            f"recurrence/layer_{index:02d}.mixer",
            f"recurrence/layer_{index:02d}.output",
        ]
    names += ["recurrence/final_norm", "pooling/last_token_hidden"]
    names += [f"pooling/mrl_{dimension:03d}" for dimension in dimensions]
    names.append(f"final/embedding_{output_dimension}")
    return names


def validate_checkpoint_set(actual, expected):
    actual, expected = set(actual), set(expected)
    problems = [f"missing checkpoint: {name}" for name in sorted(expected - actual)]
    problems += [f"unexpected checkpoint: {name}" for name in sorted(actual - expected)]
    return problems


class EvidenceRecorder:
    """Ordered checkpoint recorder that rejects silent overwrites."""

    def __init__(self):
        self._items = {}

    def record(self, name, value):
        if not isinstance(name, str) or not name:
            raise ValueError("checkpoint name must be a non-empty string")
        if name in self._items:
            raise ValueError(f"duplicate checkpoint: {name}")
        if isinstance(value, torch.Tensor):
            array = value.detach().to("cpu").float().numpy()
        else:
            array = np.asarray(value)
        self._items[name] = array

    def arrays(self):
        return dict(self._items)


def save_evidence(path, arrays, metadata=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(arrays)
    payload[METADATA_KEY] = np.asarray(
        json.dumps(metadata or {}, ensure_ascii=False, sort_keys=True))
    np.savez_compressed(path, **payload)


def load_evidence(path):
    with np.load(Path(path), allow_pickle=False) as handle:
        metadata = json.loads(str(handle[METADATA_KEY])) if METADATA_KEY in handle else {}
        arrays = {key: handle[key] for key in handle.files if key != METADATA_KEY}
    return arrays, metadata
