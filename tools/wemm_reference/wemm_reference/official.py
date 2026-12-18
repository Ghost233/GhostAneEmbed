"""Official WeMM-Embedding-Omni forward with layered checkpoint capture.

Requires the official checkpoint directory (config, tokenizer, modeling code
and safetensors weights). The checkpoint's own code is used for tokenization
and the reference forward; pooling is recomputed independently in mrl.py and
cross-checked against the official forward output.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

from .checkpoints import EvidenceRecorder
from .mrl import pool
from .profile import ReferenceProfile


class OfficialReference:
    def __init__(self, model_dir, dtype=torch.float32, device="cpu"):
        from transformers import AutoModel, AutoProcessor

        self.model_dir = Path(model_dir).resolve()
        if not (self.model_dir / "config.json").is_file():
            raise FileNotFoundError(f"config.json not found under {self.model_dir}")
        self.config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.profile = ReferenceProfile.from_config(self.config)
        self.device = torch.device(device)
        self.dtype = dtype
        self.model = AutoModel.from_pretrained(
            self.model_dir, trust_remote_code=True, local_files_only=True,
            dtype=dtype, attn_implementation="sdpa").eval().to(self.device)
        self.processor = AutoProcessor.from_pretrained(
            self.model_dir, trust_remote_code=True, local_files_only=True)

    def tokenize(self, text):
        inputs = self.processor.prepare({"text": text})
        return {key: value for key, value in inputs.items()
                if isinstance(value, torch.Tensor)}

    def pool(self, hidden, dimension=None):
        return pool(hidden, dimension,
                    output_dimension=self.profile.output_dimension,
                    normalization=self.profile.pooling_normalization)

    def embed(self, inputs, dimension=None):
        moved = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            output = self.model(**moved, dimension=dimension)
        return output.embeddings[0].float().cpu().numpy()

    def capture(self, case):
        inputs = self.tokenize(case["text"])
        recorder = EvidenceRecorder()
        recorder.record("tokenization/input_ids", inputs["input_ids"])
        recorder.record("tokenization/attention_mask", inputs["attention_mask"])
        if "position_ids" in inputs:
            recorder.record("tokenization/position_ids", inputs["position_ids"])

        handles = []

        def forward_hook(name, transform=None):
            def hook(module, args, output):
                value = transform(output) if transform else output
                recorder.record(name, value)
            return hook

        def pre_hook(name):
            def hook(module, args, kwargs=None):
                recorder.record(name, args[0])
            return hook

        # WeMMEmbeddingOmniModel -> Qwen3_5Model -> Qwen3_5TextModel
        text_model = self.model.model.language_model
        handles.append(text_model.embed_tokens.register_forward_hook(
            forward_hook("embedding/token_embeddings")))
        for index, layer in enumerate(text_model.layers):
            handles.append(layer.register_forward_pre_hook(
                pre_hook(f"recurrence/layer_{index:02d}.input")))
            handles.append(layer.register_forward_hook(
                forward_hook(f"recurrence/layer_{index:02d}.output")))
            mixer = layer.linear_attn if hasattr(layer, "linear_attn") else layer.self_attn
            handles.append(mixer.register_forward_hook(
                forward_hook(f"recurrence/layer_{index:02d}.mixer",
                             lambda out: out[0] if isinstance(out, tuple) else out)))
        handles.append(text_model.norm.register_forward_hook(
            forward_hook("recurrence/final_norm")))
        try:
            with torch.inference_mode():
                output = text_model(**inputs, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()

        mask = inputs["attention_mask"]
        last = int(mask.sum(dim=1)[0].item()) - 1
        hidden = output.last_hidden_state[0, last].float().cpu().numpy()
        recorder.record("pooling/last_token_hidden", hidden)
        vectors = {}
        for dimension in self.profile.mrl_dimensions:
            vector = self.pool(hidden, dimension)
            recorder.record(f"pooling/mrl_{dimension:03d}", vector)
            vectors[dimension] = vector
        native = self.pool(hidden, None)
        recorder.record(f"final/embedding_{self.profile.output_dimension}", native)
        vectors[self.profile.output_dimension] = native

        tokens = self.processor.tokenizer.convert_ids_to_tokens(
            inputs["input_ids"][0].tolist())
        return {"id": case["id"], "text": case["text"], "tokens": tokens,
                "last_token_index": last, "checkpoints": recorder.arrays(),
                "vectors": vectors,
                "position_ids": inputs.get("position_ids")}
