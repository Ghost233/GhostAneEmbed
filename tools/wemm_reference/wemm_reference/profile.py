"""Independent reading of the checkpoint's declared embedding profile."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ReferenceProfile:
    hidden_size: int
    output_dimension: int
    mrl_dimensions: tuple
    pooling_normalization: str
    embedding_token_id: int | None
    num_layers: int
    layer_types: tuple

    @classmethod
    def from_config(cls, config):
        text = config["text_config"]
        inference = config.get("embedding_inference", {})
        hidden = int(text["hidden_size"])
        dimension = int(inference.get("embedding_dimension",
                                       config.get("embedding_dimension", hidden)))
        dimensions = inference.get("matryoshka_dimensions",
                                   inference.get("mrl_dimensions",
                                                 config.get("matryoshka_dimensions",
                                                            config.get("mrl_dimensions"))))
        if dimensions is None:
            dimensions = [size for size in (64, 128, 256, 512, 1024, 2048, 4096)
                          if size <= dimension]
        if inference.get("is_matryoshka", config.get("is_matryoshka", True)) is False:
            dimensions = []
        if not 1 <= dimension <= hidden:
            raise ValueError("embedding_dimension must be within the hidden size")
        from .mrl import NORMALIZATION_MODES, mrl_dimensions
        normalization = inference.get("pooling_normalization",
                                      config.get("pooling_normalization",
                                                 "bf16_full_then_fp32_mrl"))
        if normalization not in NORMALIZATION_MODES:
            raise ValueError(f"Unsupported pooling normalization: {normalization!r}")
        return cls(
            hidden_size=hidden,
            output_dimension=dimension,
            mrl_dimensions=mrl_dimensions(dimension, dimensions),
            pooling_normalization=normalization,
            embedding_token_id=config.get("embedding_token_id"),
            num_layers=int(text["num_hidden_layers"]),
            layer_types=tuple(text.get("layer_types", ())),
        )

    @classmethod
    def from_model_dir(cls, model_dir):
        path = Path(model_dir) / "config.json"
        return cls.from_config(json.loads(path.read_text(encoding="utf-8")))
