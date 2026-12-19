#!/usr/bin/env python3
"""T31b independent same-source CPU FP32 dequantized reference for W4A16.

Runs only in the external acceptance Python/PyTorch environment. It never
links the native engine or uses its forward path. It reads the engine-prepared
.w4a16 weight blobs (packed signed int4 qweight + fp16 per-output-channel
scales), independently decodes/dequantizes them to CPU FP32, installs those
exact dequantized matrices into the official PyTorch WeMM checkpoint, and
collects fresh reference vectors through the official model forward.
The native ghost-ane-embed runtime has zero Python dependency.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
sys.path.insert(0, str(TOOLS / "wemm_reference"))

DIMS = [64, 128, 256, 512, 1024]
MAGIC = b"W4A16Q01"
HEADER_BYTES = 24


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_w4a16_blob(path: Path):
    raw = path.read_bytes()
    if len(raw) < HEADER_BYTES or raw[:8] != MAGIC:
        raise ValueError(f"{path}: bad W4A16 magic/header")
    in_features, out_features, group_size, reserved = struct.unpack_from("<4I", raw, 8)
    if in_features <= 0 or out_features <= 0 or group_size <= 0 or reserved != 0:
        raise ValueError(f"{path}: invalid header dims/group/reserved")
    if in_features % 2 != 0 or in_features % group_size != 0:
        raise ValueError(f"{path}: invalid packed/group geometry")
    packed_bytes = in_features * out_features // 2
    scale_count = out_features * (in_features // group_size)
    expected = HEADER_BYTES + packed_bytes + scale_count * 2
    if len(raw) != expected:
        raise ValueError(f"{path}: size {len(raw)} != expected {expected}")
    packed = np.frombuffer(raw, dtype=np.uint8, count=packed_bytes, offset=HEADER_BYTES)
    low = (packed & 0x0F).astype(np.int16)
    high = ((packed >> 4) & 0x0F).astype(np.int16)
    q = np.empty((in_features * out_features,), dtype=np.int16)
    q[0::2] = low
    q[1::2] = high
    q = np.where(q >= 8, q - 16, q).astype(np.float32).reshape(out_features, in_features)
    scales = np.frombuffer(raw, dtype="<f2", count=scale_count, offset=HEADER_BYTES + packed_bytes)
    scales = scales.astype(np.float32).reshape(out_features, in_features // group_size)
    if not np.all(np.isfinite(scales)) or np.any(scales < 0):
        raise ValueError(f"{path}: invalid fp16 scales")
    dequant = q * np.repeat(scales, group_size, axis=1).astype(np.float32)
    return dequant.astype(np.float32), {
        "path": str(path), "sha256": sha256_file(path), "bytes": len(raw),
        "input_features": int(in_features), "output_features": int(out_features),
        "group_size": int(group_size), "packed_qweight_bytes": int(packed_bytes),
        "scale_bytes": int(scale_count * 2),
        "dequant_float32_sha256": hashlib.sha256(dequant.astype("<f4").tobytes()).hexdigest(),
    }


def find_w4_cache_entry(cache_root: Path):
    w4_root = cache_root / "wemm-ane-w4a16"
    candidates = []
    if w4_root.is_dir():
        for entry in sorted(p for p in w4_root.iterdir() if p.is_dir()):
            manifest_path = entry / "manifest.json"
            if not manifest_path.is_file():
                continue
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("requested_quant") == "w4a16":
                candidates.append((entry, manifest, manifest_path))
    if len(candidates) != 1:
        raise RuntimeError(f"expected exactly one w4a16 cache entry under {w4_root}, found {len(candidates)}")
    return w4_root, candidates[0]


def expected_keys(layer_index: int, suffix: str, layer_type: str, config: dict, layer_weights: dict):
    prefix = f"model.language_model.layers.{layer_index}."
    H = int(config["hidden_size"])
    I = int(config["intermediate_size"])
    if suffix == "gdn_in_proj":
        return [prefix + "linear_attn.in_proj_qkv.weight", prefix + "linear_attn.in_proj_z.weight",
                prefix + "linear_attn.in_proj_b.weight", prefix + "linear_attn.in_proj_a.weight"]
    if suffix == "gdn_out_proj":
        return [prefix + "linear_attn.out_proj.weight"]
    if suffix == "attn_qkv_proj":
        return [prefix + "self_attn.q_proj.weight", prefix + "self_attn.k_proj.weight",
                prefix + "self_attn.v_proj.weight"]
    if suffix == "attn_o_proj":
        return [prefix + "self_attn.o_proj.weight"]
    if suffix == "mlp_gate_up":
        return [prefix + "mlp.gate_proj.weight", prefix + "mlp.up_proj.weight"]
    if suffix == "mlp_down":
        return [prefix + "mlp.down_proj.weight"]
    raise KeyError(suffix)


def install_dequantized_weights(model, config: dict, entry: Path, manifest: dict):
    params = dict(model.named_parameters())
    installed = []
    total_rows = 0
    for kernel in manifest.get("kernels", []):
        tag = kernel["tag"]
        layer_index = int(tag.split(".", 1)[0].replace("layer", ""))
        suffix = tag.split(".", 1)[1]
        blob_path = entry / (tag + ".w4a16")
        dequant, info = decode_w4a16_blob(blob_path)
        out_features, in_features = dequant.shape
        if out_features != int(kernel["output_features"]) or in_features != int(kernel["input_features"]):
            raise ValueError(f"{tag}: blob shape {dequant.shape} != manifest kernel dims")
        keys = expected_keys(layer_index, suffix, config["layer_types"][layer_index], config, params)
        offset = 0
        for key in keys:
            if key not in params:
                raise KeyError(f"official model parameter missing: {key}")
            param = params[key]
            shape = tuple(param.shape)
            if len(shape) != 2 or shape[1] != in_features:
                raise ValueError(f"{key}: shape {shape} incompatible with input_features {in_features}")
            rows = shape[0]
            block = dequant[offset:offset + rows, :]
            if block.shape[0] != rows:
                raise ValueError(f"{tag}: split exceeds fused rows for {key}")
            if param.dtype != getattr(__import__("torch"), "float32"):
                raise ValueError(f"{key}: official reference parameter is {param.dtype}, expected torch.float32")
            import torch
            with torch.no_grad():
                param.copy_(torch.from_numpy(np.ascontiguousarray(block, dtype=np.float32)))
            installed.append({"kernel_tag": tag, "parameter": key, "shape": list(shape),
                              "row_offset": int(offset), "rows": int(rows),
                              "blob_sha256": info["sha256"], "dequant_float32_sha256": info["dequant_float32_sha256"]})
            offset += rows
        if offset != out_features:
            raise ValueError(f"{tag}: row split {offset} != blob out_features {out_features}")
        total_rows += out_features
    if len(manifest.get("kernels", [])) != 96 or len(installed) != 186:
        raise RuntimeError(f"expected 96 kernels / 186 installed linear parameters, got "
                           f"{len(manifest.get('kernels', []))} / {len(installed)}")
    return installed, total_rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default=str(TOOLS / "wemm_reference" / "cases" / "text-minimal.json"))
    args = ap.parse_args()

    from wemm_reference.official import OfficialReference
    import torch
    from wemm_reference.cases import load_cases

    model_dir = Path(args.model_dir).resolve()
    cache_root = Path(args.cache_root).resolve()
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)

    raw_config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    config = raw_config.get("text_config", raw_config)
    w4_root, (entry, manifest, manifest_path) = find_w4_cache_entry(cache_root)
    cases = load_cases(args.cases)
    reference = OfficialReference(model_dir, dtype=torch.float32, device="cpu")
    installed, total_rows = install_dequantized_weights(reference.model, config, entry, manifest)

    vectors = {}
    vector_index = {}
    case_info = []
    for case in cases:
        inputs = reference.tokenize(case.text)
        moved = {k: v.to(reference.device) for k, v in inputs.items()}
        text_model = reference.model.model.language_model
        with torch.inference_mode():
            hidden_out = text_model(**moved, use_cache=False)
        mask = moved["attention_mask"]
        last = int(mask.sum(dim=1)[0].item()) - 1
        hidden = hidden_out.last_hidden_state[0, last].float().cpu().numpy()
        dims = {}
        for dim in DIMS:
            vec = reference.pool(hidden, dim).astype(np.float32)
            key = f"{case.id}__{dim}"
            vectors[key] = vec
            vector_index.setdefault(case.id, {})[str(dim)] = key
            dims[str(dim)] = {"l2_norm": float(np.linalg.norm(vec.astype(np.float64))),
                              "finite": bool(np.all(np.isfinite(vec)))}
        case_info.append({"id": case.id, "text": case.text, "last_token_index": last,
                          "input_ids": [int(x) for x in moved["input_ids"][0].tolist()],
                          "checks": dims})
        print(f"reference {case.id}: dims={DIMS} finite={all(v['finite'] for v in dims.values())}", flush=True)

    np.savez_compressed(out / "vectors.npz", **vectors)
    (out / "vectors.json").write_text(json.dumps(vector_index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest_doc = {
        "tool": "t31b-w4a16-dequantized-official-cpu-fp32-reference",
        "model": {"directory": str(model_dir),
                  "config_sha256": sha256_file(model_dir / "config.json"),
                  "weights_sha256": sha256_file(model_dir / "model.safetensors")},
        "reference": {"dtype": "float32", "device": "cpu", "framework": "official PyTorch WeMM checkpoint via transformers",
                      "pooling": "official bf16_prefix MRL via wemm_reference.mrl.pool",
                      "source": "engine-produced .w4a16 blobs independently decoded to CPU FP32 dequantized weights"},
        "quantized_source": {"cache_root": str(w4_root), "entry": str(entry), "manifest_path": str(manifest_path),
                             "manifest": manifest, "blob_count": len(manifest.get("kernels", [])),
                             "installed_parameter_count": len(installed), "total_rows": int(total_rows)},
        "runtime": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__},
        "dimensions": DIMS,
        "cases": case_info,
        "dequantized_linear_parameters": installed,
    }
    (out / "manifest.json").write_text(json.dumps(manifest_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {out} vectors={len(vectors)} dequantized_parameters={len(installed)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
