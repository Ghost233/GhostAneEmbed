#!/usr/bin/env python3
"""External acceptance reference generator for T31a Core ML W4A16.

Runs only in the external Python/PyTorch/numpy acceptance environment; the
native ghost-ane-embed runtime never imports or invokes Python.

Independently reproduces the engine quantization of the 218 official
EmbeddingGemma 2 text-trunk linear/projection tensors (symmetric signed int4,
block size 32 along input features, fp16 block scales, round-to-nearest-even,
nibble-packed low nibble first), dequantizes those weights to CPU FP32, and
runs the official PyTorch model on the nine raw reference inputs. The
resulting vectors are the "same-source CPU FP32 dequantized reference" required
by the W4A16 common accuracy gate (cosine >= 0.995).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np

BLOCK_SIZE = 32
# T31a production granularity is per-output-channel: one symmetric scale per
# output row (all input features in the block).
OFFICIAL_CASE_IDS = [
    "text-en-short", "text-en-sentence", "text-zh-basic", "text-code", "text-multilingual",
    "text-raw-literal", "text-punctuation-whitespace", "text-near-bucket", "text-at-bucket-64",
]
MRL_DIMENSIONS = [128, 256, 512, 768]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_linear_inventory(config: dict) -> list[tuple[str, tuple[int, int]]]:
    tc = config["text_config"]
    hidden = int(tc["hidden_size"])
    intermediate = int(tc["intermediate_size"])
    embedding = int(tc["embedding_dim"])
    layers = int(tc["num_hidden_layers"])
    heads = int(tc["num_attention_heads"])
    kv_base = int(tc["num_key_value_heads"])
    hd_base = int(tc["head_dim"])
    per_layer = tc.get("per_layer_config", {}) or {}
    layer_types = tc["layer_types"]
    inventory = [
        ("language_model.embedding_projection.weight", (embedding, hidden)),
        ("language_model.ple.per_layer_model_projection.weight", (layers * hidden, hidden)),
    ]
    for i in range(layers):
        hd = int(hd_base)
        kv = int(kv_base)
        override = per_layer.get(f"{i:02d}")
        if isinstance(override, dict):
            hd = int(override.get("head_dim", hd))
            kv = int(override.get("num_key_value_heads", kv))
        if layer_types[i] == "full_attention":
            hd = int(hd_base) * 2
            kv = 1
        prefix = f"language_model.layers.{i}."
        rows = [
            (prefix + "self_attn.q_proj.weight", (heads * hd, hidden)),
            (prefix + "self_attn.k_proj.weight", (kv * hd, hidden)),
            (prefix + "self_attn.v_proj.weight", (kv * hd, hidden)),
            (prefix + "self_attn.o_proj.weight", (hidden, heads * hd)),
            (prefix + "mlp.gate_proj.weight", (intermediate, hidden)),
            (prefix + "mlp.up_proj.weight", (intermediate, hidden)),
            (prefix + "mlp.down_proj.weight", (hidden, intermediate)),
            (prefix + "ple_block.per_layer_input_gate.weight", (hidden, hidden)),
            (prefix + "ple_block.per_layer_projection.weight", (hidden, hidden)),
        ]
        inventory.extend(rows)
    return inventory


def quantize_dequantize_w4_symmetric(weight: np.ndarray) -> tuple[np.ndarray, dict]:
    """Independent numpy implementation of the W4A16 symmetric block32 spec."""
    w = np.ascontiguousarray(weight, dtype=np.float32)
    if w.ndim != 2 or w.shape[1] % BLOCK_SIZE != 0:
        raise ValueError(f"unexpected weight shape {w.shape} for block size {BLOCK_SIZE}")
    rows, cols = w.shape
    blocks = w
    max_abs = np.max(np.abs(blocks), axis=1, keepdims=True).astype(np.float32)
    raw_scale = (max_abs / np.float32(7.0)).astype(np.float32)
    scale_fp16 = raw_scale.astype(np.float16)
    # Match the engine: all-zero blocks keep scale 1.0; nonzero blocks that
    # underflow to fp16 zero clamp to the smallest positive subnormal 0x0001.
    scale_bits = scale_fp16.view(np.uint16).copy()
    scale_bits = np.where(max_abs == 0.0, np.uint16(0x3C00), scale_bits)
    nonzero = max_abs > 0.0
    scale_bits = np.where(nonzero & (scale_bits == 0), np.uint16(0x0001), scale_bits)
    zero_blocks = int(np.count_nonzero(~nonzero))
    scale_fp16 = scale_bits.view(np.float16)
    scale_f32 = scale_fp16.astype(np.float32)
    scale_eff = np.where(nonzero, scale_f32, np.float32(1.0))
    ratio = (blocks / scale_eff).astype(np.float32)
    q_unclipped = np.rint(ratio).astype(np.int32)
    clipped = int(np.count_nonzero((q_unclipped > 7) | (q_unclipped < -7)))
    q = np.clip(q_unclipped, -7, 7)
    q = np.where(nonzero, q, 0)
    dq = (q.astype(np.float32) * scale_eff).astype(np.float32)
    errors = dq.astype(np.float64) - blocks.astype(np.float64)
    stats = {
        "rows": int(rows),
        "cols": int(cols),
        "elements": int(w.size),
        "blocks": int(rows),
        "zero_blocks": zero_blocks,
        "clipped_values": clipped,
        "max_abs_error": float(np.max(np.abs(errors))) if errors.size else 0.0,
        "sum_squared_error": float(np.sum(errors * errors)),
        "scale_bits": scale_bits.reshape(rows, 1),
        "q": q.reshape(rows, cols),
    }
    return dq.reshape(rows, cols), stats


def pack_nibbles_low_first(q: np.ndarray) -> bytes:
    flat = q.reshape(-1)
    if flat.size % 2:
        flat = np.concatenate([flat, np.zeros(1, dtype=flat.dtype)])
    low = (flat[0::2].astype(np.int8) & 0x0F).astype(np.uint8)
    high = (flat[1::2].astype(np.int8) & 0x0F).astype(np.uint8)
    return (low | (high << 4)).astype(np.uint8).tobytes()


def l2(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector.astype(np.float64)))
    if not (norm > 0.0) or not math.isfinite(norm):
        raise ValueError("non-finite or zero-norm reference embedding")
    return (vector.astype(np.float64) / norm).astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--official-reference-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    model_dir = Path(args.model_dir).resolve()
    official_dir = Path(args.official_reference_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch
    import transformers
    from transformers import AutoModel

    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    official = json.loads((official_dir / "cases.json").read_text(encoding="utf-8"))
    official_cases = {case["id"]: case for case in official["cases"]}
    missing = [case_id for case_id in OFFICIAL_CASE_IDS if case_id not in official_cases]
    if missing:
        raise SystemExit(f"official reference is missing cases: {missing}")

    started = time.perf_counter()
    model = AutoModel.from_pretrained(str(model_dir), dtype=torch.float32, local_files_only=True)
    model.eval()
    load_ms = (time.perf_counter() - started) * 1000.0

    modules = dict(model.named_modules())
    inventory = text_linear_inventory(config)
    if len(inventory) != 218:
        raise SystemExit(f"expected 218 text-trunk linear tensors, got {len(inventory)}")
    aggregate = {
        "source_tensors": 0, "source_elements": 0, "blocks": 0, "zero_blocks": 0,
        "clipped_values": 0, "packed_int4_bytes": 0, "scale_bytes": 0,
        "sum_squared_error": 0.0, "max_abs_error": 0.0,
    }
    tensor_audit = []
    packed_digest = hashlib.sha256()
    with torch.no_grad():
        for name, shape in inventory:
            module_name = name[:-len(".weight")] if name.endswith(".weight") else name
            module = modules.get(module_name)
            if not isinstance(module, torch.nn.Linear):
                raise SystemExit(f"official model has no linear module {name}")
            weight = module.weight.detach().cpu().numpy().astype(np.float32)
            if tuple(weight.shape) != tuple(shape):
                raise SystemExit(f"{name} shape {weight.shape} does not match expected {shape}")
            dq, stats = quantize_dequantize_w4_symmetric(weight)
            packed = pack_nibbles_low_first(stats["q"])
            packed_digest.update(packed)
            module.weight.copy_(torch.from_numpy(dq))
            aggregate["source_tensors"] += 1
            aggregate["source_elements"] += stats["elements"]
            aggregate["blocks"] += stats["blocks"]
            aggregate["zero_blocks"] += stats["zero_blocks"]
            aggregate["clipped_values"] += stats["clipped_values"]
            aggregate["packed_int4_bytes"] += len(packed)
            aggregate["scale_bytes"] += int(stats["scale_bits"].size) * 2
            aggregate["sum_squared_error"] += stats["sum_squared_error"]
            aggregate["max_abs_error"] = max(aggregate["max_abs_error"], stats["max_abs_error"])
            tensor_audit.append({
                "name": name, "shape": list(shape), "elements": stats["elements"],
                "blocks": stats["blocks"], "zero_blocks": stats["zero_blocks"],
                "clipped_values": stats["clipped_values"],
                "max_abs_error": stats["max_abs_error"],
            })
    aggregate["rms_dequantization_error"] = math.sqrt(aggregate["sum_squared_error"] / aggregate["source_elements"])
    aggregate["packed_tensor_inventory_sha256"] = packed_digest.hexdigest()
    aggregate["blockwise_shift_scale_ops"] = 241  # 217 linear + 24 PLE per-layer slabs
    aggregate["granularity"] = "per-output-channel"

    cases = []
    timings = {}
    official_min = 1.0
    with torch.no_grad():
        for case_id in OFFICIAL_CASE_IDS:
            source_case = official_cases[case_id]
            ids = torch.tensor([source_case["token_ids"]], dtype=torch.long)
            t0 = time.perf_counter()
            hidden = model(input_ids=ids).last_hidden_state.float()
            pooled = hidden[0].mean(dim=0).cpu().numpy().astype(np.float32)
            native = l2(pooled)
            timings[case_id] = round((time.perf_counter() - t0) * 1000.0, 3)
            mrl = {}
            for dim in MRL_DIMENSIONS:
                mrl[str(dim)] = l2(native[:dim]).tolist()
            official_vec = np.asarray(source_case["embedding"], dtype=np.float32)
            cos_official = float(np.dot(native.astype(np.float64), official_vec.astype(np.float64)) /
                                 (np.linalg.norm(native.astype(np.float64)) * np.linalg.norm(official_vec.astype(np.float64))))
            official_min = min(official_min, cos_official)
            cases.append({
                "id": case_id, "input": source_case["input"], "token_ids": source_case["token_ids"],
                "embedding": native.tolist(), "mrl_embeddings": mrl,
                "diagnostic_cosine_vs_official_original": cos_official,
            })

    source_files = {}
    for rel in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "modules.json"):
        p = model_dir / rel
        if p.is_file():
            source_files[rel] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    document = {
        "format": "ghostane-embed-w4a16-same-source-reference/1",
        "generator": "tools/t31a_reference/generate_w4_reference.py",
        "model": {"id": official.get("model", {}).get("id", "google/embeddinggemma-2"),
                  "revision": official.get("model", {}).get("revision"),
                  "source_directory": str(model_dir), "source_files": source_files},
        "reference": {
            "profile": "same-source-cpu-fp32-dequantized",
            "precision": "CPU FP32 compute over symmetrically int4-quantized, fp16-scaled, FP32-dequantized weights",
            "torch": torch.__version__, "transformers": transformers.__version__,
            "device": "cpu", "dtype": "float32", "pooling": "mean over all real input tokens",
            "normalization": "L2; MRL keeps leading d dimensions and L2-normalizes again",
            "mrl_dimensions": MRL_DIMENSIONS, "cosine_min_gate": 0.995,
        },
        "quantization": {
            "scheme": "w4a16", "weight_precision": "int4-per-output-channel-symmetric",
            "activation_precision": "fp16", "op": "constexpr_blockwise_shift_scale",
            "granularity": "per-output-channel", "block_size": "input_features", "scale_shape": "[out, 1]", "axis": 0,
            "quantization_mode": "linear_symmetric", "int4_range": [-7, 7],
            "rounding": "round-to-nearest-even", "nibble_order": "low-nibble-first",
            "signed_encoding": "twos-complement", "scale_dtype": "float16",
            "offset": "omitted-implicit-zero",
        },
        "aggregate_quantization": aggregate,
        "tensor_audit": tensor_audit,
        "official_original_reference_diagnostic": {
            "cosine_min": official_min,
            "note": "Diagnostic only: 4-bit weight error vs the unquantized official PyTorch FP32 reference; the W4A16 acceptance gate uses the same-source CPU FP32 dequantized reference above.",
        },
        "cases": cases,
        "timings_ms": {"model_load": round(load_ms, 3), "per_case": timings},
        "host": {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version()},
    }
    out_path = out_dir / "cases.json"
    out_path.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_path} ({len(cases)} cases, sha256 {sha256_file(out_path)})")
    print(f"source_tensors={aggregate['source_tensors']} source_elements={aggregate['source_elements']} "
          f"blocks={aggregate['blocks']} zero_blocks={aggregate['zero_blocks']} clipped={aggregate['clipped_values']}")
    print(f"packed_int4_bytes={aggregate['packed_int4_bytes']} scale_bytes={aggregate['scale_bytes']} "
          f"max_abs_error={aggregate['max_abs_error']:.12g} rms={aggregate['rms_dequantization_error']:.12g}")
    print(f"diagnostic official-original min cosine={official_min:.12f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
