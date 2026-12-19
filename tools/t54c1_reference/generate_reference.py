#!/usr/bin/env python3
"""Independent external reference generator for T54c1 Gemma GGUF paired media.

External acceptance harness only; the native engine has zero Python runtime
dependency. Two modes:
  --mode official  runs the unmodified official google/embeddinggemma-2 FP32
                   CPU model through AutoProcessor + AutoModel for all T54c1
                   vision (7) and audio (6) cases, producing 768-d and
                   128/256/512/768 MRL vectors. Existing T34/T36 reference
                   vectors are cross-checked for provenance.
  --mode gguf      independently parses and dequantizes a read-only GGUF text
                   pack (BF16/F16/F32/Q8_0) and loads those FP32 weights into
                   the official model's language_model, keeping official
                   vision/audio towers, then computes the same-source media
                   references and records comparison with official vectors.
"""
import argparse
import hashlib
import json
import math
import mmap
import os
import platform
import struct
import time
from pathlib import Path

EXPECTED_MODEL_ID = "google/embeddinggemma-2"
EXPECTED_REVISION = "f9972ac22e696a105c482202646979e33e4b5a1e"
EXPECTED_FILES = {
    "model.safetensors": (1488915288, "197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79"),
    "tokenizer.json": (32170510, "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4"),
    "config.json": (4455, "b8f1e9931b57fbc054acdb445c41765d55b0074c58d145fa82839941ad1b5bb3"),
    "tokenizer_config.json": (1599, "17bd5d6e9364ca49a534e1502076593317c298d4a663623091ed45388f004874"),
    "processor_config.json": (1788, "168f6a08522f3ce5dea596d94d003af2fd691742d4f41fe1f9d8cce76bfbf69c"),
}
DIMENSIONS = [128, 256, 512, 768]
GLOBAL_MAP = {
    "token_embd.weight": "embed_tokens.weight",
    "output.weight": "embedding_projection.weight",
    "output_norm.weight": "norm.weight",
    "per_layer_model_proj.weight": "ple.per_layer_model_projection.weight",
    "per_layer_proj_norm.weight": "ple.per_layer_projection_norm.weight",
}
LAYER_SUFFIX_MAP = {
    "attn_norm.weight": "input_layernorm.weight",
    "post_attention_norm.weight": "post_attention_layernorm.weight",
    "ffn_norm.weight": "pre_feedforward_layernorm.weight",
    "post_ffw_norm.weight": "post_feedforward_layernorm.weight",
    "post_norm.weight": "ple_block.post_per_layer_input_norm.weight",
    "inp_gate.weight": "ple_block.per_layer_input_gate.weight",
    "proj.weight": "ple_block.per_layer_projection.weight",
    "layer_output_scale.weight": "layer_scalar",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_official_inputs(model_dir: Path) -> dict:
    source = {}
    for name, (expected_size, expected_sha) in EXPECTED_FILES.items():
        path = model_dir / name
        if not path.is_file():
            raise SystemExit(f"missing official file: {path}")
        size, sha = path.stat().st_size, sha256_file(path)
        if (size, sha) != (expected_size, expected_sha):
            raise SystemExit(f"official input mismatch for {name}: size={size} sha256={sha}")
        source[name] = {"size": size, "sha256": sha}
    return source


def model_key_for_gguf(name: str) -> str:
    if name in GLOBAL_MAP:
        return GLOBAL_MAP[name]
    if name.startswith("blk."):
        parts = name.split(".")
        if len(parts) == 4 and parts[1].isdigit():
            layer = int(parts[1])
            suffix = parts[2] + "." + parts[3]
            if 0 <= layer < 24 and suffix in LAYER_SUFFIX_MAP:
                return f"layers.{layer}." + LAYER_SUFFIX_MAP[suffix]
    raise ValueError(f"no independent reference mapping for GGUF tensor {name}")


def parse_gguf(mapping, path: Path):
    version, tensor_count, kv_count = struct.unpack_from("<IQQ", mapping, 4)
    pos = 24
    scalar = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def read_string(offset):
        length = struct.unpack_from("<Q", mapping, offset)[0]
        return mapping[offset + 8:offset + 8 + length], offset + 8 + length

    def skip_value(offset, value_type):
        if value_type == 8:
            return read_string(offset)[1]
        if value_type == 9:
            element_type, count = struct.unpack_from("<IQ", mapping, offset)
            offset += 12
            if element_type == 8:
                for _ in range(count):
                    offset = read_string(offset)[1]
                return offset
            if element_type == 9:
                for _ in range(count):
                    offset = skip_value(offset, 9)
                return offset
            if element_type not in scalar:
                raise ValueError(f"unsupported GGUF array element type {element_type}")
            return offset + count * scalar[element_type]
        if value_type not in scalar:
            raise ValueError(f"unsupported GGUF value type {value_type}")
        return offset + scalar[value_type]

    alignment = 32
    architecture = ""
    for _ in range(kv_count):
        key, pos = read_string(pos)
        value_type = struct.unpack_from("<I", mapping, pos)[0]
        pos += 4
        if key == b"general.architecture":
            length = struct.unpack_from("<Q", mapping, pos)[0]
            architecture = mapping[pos + 8:pos + 8 + length].decode("utf-8")
        if key == b"general.alignment":
            alignment = struct.unpack_from("<I", mapping, pos)[0]
        pos = skip_value(pos, value_type)
    tensors = []
    for _ in range(tensor_count):
        name, pos = read_string(pos)
        ndims = struct.unpack_from("<I", mapping, pos)[0]
        dims = list(struct.unpack_from("<" + "Q" * ndims, mapping, pos + 4))
        pos += 4 + 8 * ndims
        ggml_type, offset = struct.unpack_from("<IQ", mapping, pos)
        pos += 12
        tensors.append({"name": name.decode("utf-8"), "dims": dims, "type": ggml_type, "offset": offset})
    data_start = (pos + alignment - 1) // alignment * alignment
    if architecture != "gemma-embedding2":
        raise ValueError(f"unexpected GGUF architecture {architecture!r}")
    file_size = os.path.getsize(path)
    for tensor in tensors:
        if tensor["offset"] % alignment != 0:
            raise ValueError(f"tensor {tensor['name']} offset not aligned")
        if tensor["offset"] > file_size - data_start:
            raise ValueError(f"tensor {tensor['name']} offset out of bounds")
        elements = 1
        for dim in tensor["dims"]:
            elements *= dim
        if tensor["type"] == 8:
            if tensor["dims"][0] % 32 != 0:
                raise ValueError(f"Q8_0 tensor {tensor['name']} ne[0] not multiple of 32")
            tensor["byte_size"] = (elements // 32) * 34
        elif tensor["type"] in (0, 1, 30):
            tensor["byte_size"] = elements * ({0: 4, 1: 2, 30: 2}[tensor["type"]])
        else:
            raise ValueError(f"unsupported ggml type {tensor['type']} for {tensor['name']}")
        tensor["absolute_offset"] = data_start + tensor["offset"]
        if tensor["absolute_offset"] + tensor["byte_size"] > file_size:
            raise ValueError(f"tensor {tensor['name']} exceeds file size")
        tensor["elements"] = elements
    return {"version": version, "tensor_count": tensor_count, "kv_count": kv_count,
            "alignment": alignment, "data_start": data_start, "tensors": tensors}


def dequantize_tensor(mapping, tensor, stats):
    import numpy as np
    dims = tensor["dims"]
    elements = tensor["elements"]
    offset = tensor["absolute_offset"]
    if tensor["type"] == 8:
        blocks = elements // 32
        raw = np.frombuffer(mapping, dtype=np.uint8, count=blocks * 34, offset=offset).reshape(blocks, 34)
        scale_bits = raw[:, :2].copy().view("<f2").reshape(-1)
        if not np.all(np.isfinite(scale_bits)):
            raise ValueError(f"non-finite Q8_0 scale in {tensor['name']}")
        scales = scale_bits.astype(np.float32)
        quants = raw[:, 2:].view(np.int8).astype(np.float32)
        values = (scales[:, None] * quants).reshape(-1)
        stats["q8_0_blocks"] += blocks
        stats["q8_0_elements"] += elements
        stats["types"]["Q8_0"] += 1
    elif tensor["type"] == 1:
        values = np.frombuffer(mapping, dtype="<f2", count=elements, offset=offset).astype(np.float32)
        stats["types"]["F16"] += 1
    elif tensor["type"] == 30:
        bits = np.frombuffer(mapping, dtype="<u2", count=elements, offset=offset).astype(np.uint32) << 16
        values = bits.view("<f4").astype(np.float32)
        stats["types"]["BF16"] += 1
    elif tensor["type"] == 0:
        values = np.frombuffer(mapping, dtype="<f4", count=elements, offset=offset).astype(np.float32)
        stats["types"]["F32"] += 1
    else:
        raise ValueError(f"unsupported tensor type {tensor['type']}")
    return values.reshape(tuple(reversed(dims)))


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a)
    nb = sum(y * y for y in b)
    return dot / math.sqrt(na * nb) if na > 0 and nb > 0 else -2.0


def max_abs_diff(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def prompt_for(text, placeholder):
    if text is None or text.strip() == "":
        return placeholder
    if placeholder in text:
        if text.count(placeholder) != 1:
            raise SystemExit(f"expected one placeholder: {text!r}")
        return text
    return text + " " + placeholder


def pooled_vectors(pooled):
    import torch
    native = (pooled / torch.linalg.vector_norm(pooled)).tolist()
    mrl = {}
    for dim in DIMENSIONS:
        leading = pooled[:dim]
        mrl[str(dim)] = (leading / torch.linalg.vector_norm(leading)).tolist()
    return native, mrl


def run_case(model, processor, case, modality, media_path):
    import torch
    from PIL import Image
    import soundfile as sf
    prompt = prompt_for(case["text"], "<|image|>" if modality == "image" else "<|audio|>")
    started = time.perf_counter()
    if modality == "image":
        image = Image.open(media_path).convert("RGB")
        inputs = processor(text=prompt, images=[image], return_tensors="pt")
        soft_tokens = int((inputs["image_position_ids"][0] != -1).all(dim=-1).sum().item()) // 9
    else:
        wave, sr = sf.read(str(media_path), dtype="float32")
        if sr != 16000 or wave.ndim != 1:
            raise SystemExit(f"audio fixture must be mono 16 kHz: {media_path}")
        inputs = processor(text=prompt, audio=wave, sampling_rate=sr, return_tensors="pt")
        with torch.no_grad():
            tower = model.audio_tower(inputs["input_features"], inputs["input_features_mask"], return_dict=True)
            soft_tokens = int(tower.attention_mask.sum().item())
    token_ids = inputs["input_ids"][0].tolist()
    with torch.no_grad():
        output = model(**inputs)
        hidden = output.last_hidden_state.float()
        mask = inputs["attention_mask"][0].bool()
        if int(mask.sum().item()) != len(token_ids):
            raise SystemExit(f"attention mask mismatch for {case['id']}")
        pooled = hidden[0][mask].mean(dim=0)
        native, mrl = pooled_vectors(pooled)
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    if len(native) != 768 or not all(math.isfinite(v) for v in native):
        raise SystemExit(f"invalid embedding for {case['id']}")
    result = {
        "id": case["id"], "modality": modality,
        "text": case["text"], "prompt": prompt,
        "token_ids": token_ids, "token_count": len(token_ids),
        "soft_tokens": soft_tokens,
        "embedding": native, "mrl_embeddings": mrl,
        "reference_ms": elapsed_ms,
    }
    if modality == "image":
        result["image_file"] = media_path.name
        result["image_sha256"] = sha256_file(media_path)
    else:
        result["audio_file"] = media_path.name
        result["audio_sha256"] = sha256_file(media_path)
        result["audio_samples"] = int(len(wave))
    return result


def main() -> int:
    here = Path(__file__).resolve().parent
    repo = here.parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["official", "gguf"], required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--gguf", default="")
    parser.add_argument("--vision-cases", default=str(repo / "tools/gemma_vision_reference/references/google-embeddinggemma-2/vision_cases.json"))
    parser.add_argument("--audio-cases", default=str(repo / "tools/gemma_audio_reference/references/google-embeddinggemma-2/audio_cases.json"))
    parser.add_argument("--images-dir", default=str(repo / "tools/gemma_vision_reference/images"))
    parser.add_argument("--audio-dir", default=str(repo / "tools/gemma_audio_reference/audio"))
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    model_dir = Path(args.model_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    images_dir = Path(args.images_dir).resolve()
    audio_dir = Path(args.audio_dir).resolve()
    vision_doc = json.loads(Path(args.vision_cases).read_text(encoding="utf-8"))
    audio_doc = json.loads(Path(args.audio_cases).read_text(encoding="utf-8"))
    source = verify_official_inputs(model_dir)

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModel, AutoProcessor

    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    torch.set_default_dtype(torch.float32)
    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    started = time.perf_counter()
    model = AutoModel.from_pretrained(str(model_dir), dtype=torch.float32, local_files_only=True)
    model.eval()

    gguf_info = None
    if args.mode == "gguf":
        if not args.gguf:
            raise SystemExit("--gguf is required for --mode gguf")
        gguf_path = Path(args.gguf).resolve()
        with gguf_path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mapping:
            header = parse_gguf(mapping, gguf_path)
            stats = {"types": {"F32": 0, "F16": 0, "BF16": 0, "Q8_0": 0}, "q8_0_blocks": 0, "q8_0_elements": 0}
            state = {}
            for tensor in header["tensors"]:
                key = model_key_for_gguf(tensor["name"])
                array = dequantize_tensor(mapping, tensor, stats)
                state[key] = torch.from_numpy(np.ascontiguousarray(array))
        expected = model.language_model.state_dict()
        missing = sorted(set(expected.keys()) - set(state.keys()))
        extra = sorted(set(state.keys()) - set(expected.keys()))
        if missing or extra:
            raise SystemExit(f"GGUF language_model state key mismatch: missing={missing[:8]} extra={extra[:8]}")
        for key, value in expected.items():
            if tuple(state[key].shape) != tuple(value.shape):
                raise SystemExit(f"shape mismatch for {key}: {tuple(state[key].shape)} vs {tuple(value.shape)}")
        model.language_model.load_state_dict(state, strict=True)
        del state
        gguf_info = {
            "path": str(gguf_path), "basename": gguf_path.name, "bytes": gguf_path.stat().st_size,
            "sha256": sha256_file(gguf_path), "gguf_version": header["version"],
            "tensor_count": header["tensor_count"], "kv_count": header["kv_count"],
            "alignment_bytes": header["alignment"], "tensor_data_offset": header["data_start"],
            "tensor_type_counts": stats["types"], "q8_0_blocks": stats["q8_0_blocks"],
            "q8_0_elements": stats["q8_0_elements"],
        }
        if args.gguf and "BF16" in gguf_path.name and stats["types"]["BF16"] == 0:
            raise SystemExit("expected BF16 tensors in BF16 GGUF source")
        if "Q8_0" in gguf_path.name and stats["types"]["Q8_0"] == 0:
            raise SystemExit("expected Q8_0 tensors in Q8_0 GGUF source")

    official_vision = {c["id"]: c for c in vision_doc["cases"]}
    official_audio = {c["id"]: c for c in audio_doc["cases"]}
    cases = []
    for case in vision_doc["cases"]:
        media_path = images_dir / case["image_file"]
        if sha256_file(media_path) != case["image_sha256"]:
            raise SystemExit(f"image fixture hash mismatch: {media_path}")
        result = run_case(model, processor, case, "image", media_path)
        result["expected_token_count"] = case["token_count"]
        result["expected_soft_tokens"] = case["soft_tokens"]
        if result["token_count"] != case["token_count"] or result["soft_tokens"] != case["soft_tokens"]:
            raise SystemExit(f"vision layout mismatch for {case['id']}")
        cases.append(result)
    for case in audio_doc["cases"]:
        media_path = audio_dir / case["audio_file"]
        if sha256_file(media_path) != case["audio_sha256"]:
            raise SystemExit(f"audio fixture hash mismatch: {media_path}")
        result = run_case(model, processor, case, "audio", media_path)
        result["expected_token_count"] = case["token_count"]
        result["expected_soft_tokens"] = case["audio_soft_tokens"]
        if result["token_count"] != case["token_count"] or result["soft_tokens"] != case["audio_soft_tokens"]:
            raise SystemExit(f"audio layout mismatch for {case['id']}")
        cases.append(result)

    # Cross-check against the recorded official references.
    comparison = {}
    if args.mode == "official":
        for result in cases:
            cid = result["id"]
            if result["modality"] == "image":
                ref = official_vision[cid]["mrl_embeddings"]
                mrl_cos = {dim: cosine(result["mrl_embeddings"][dim], ref[dim]) for dim in ref}
                native_cos = mrl_cos["768"]
            else:
                ref = official_audio[cid]["embedding"]
                native_cos = cosine(result["embedding"], ref)
                mrl_cos = {"768": native_cos}
            comparison[cid] = {"native_cosine": native_cos, "mrl_cosine": mrl_cos}
            if native_cos < 0.99999:
                raise SystemExit(f"official reference reproducibility check failed for {cid}: cosine={native_cos}")
        profile = "official-pytorch-fp32-cpu"
        precision = "FP32 compute over the official BF16 checkpoint weights"
        fmt = "gemma-t54c1-official-media-reference/1"
        prefix = "official_media_cases"
    else:
        for result in cases:
            cid = result["id"]
            if result["modality"] == "image":
                ref = official_vision[cid]["mrl_embeddings"]
                mrl_cos = {dim: cosine(result["mrl_embeddings"][dim], ref[dim]) for dim in ref}
                native_cos = mrl_cos["768"]
            else:
                ref = official_audio[cid]["embedding"]
                native_cos = cosine(result["embedding"], ref)
                mrl_cos = {"768": native_cos}
            comparison[cid] = {
                "official_native_cosine": native_cos,
                "official_mrl_cosine": mrl_cos,
                "official_native_max_abs_diff": max_abs_diff(result["embedding"], ref if result["modality"] == "audio" else official_vision[cid]["mrl_embeddings"]["768"]),
            }
            result["official_cosine"] = native_cos
        profile = "same-source-dequant-cpu-fp32"
        precision = "FP32 compute over GGUF weights independently dequantized to FP32; official FP32 vision/audio towers"
        fmt = "gemma-t54c1-gguf-media-reference/1"
        prefix = "gguf_media_cases_" + gguf_path.stem.replace("embeddinggemma-2-", "").lower()

    doc = {
        "format": fmt,
        "model": {"id": EXPECTED_MODEL_ID, "revision": EXPECTED_REVISION, "license": "Apache-2.0"},
        "input_hashes": source,
        "reference": {
            "profile": profile, "precision": precision,
            "torch": torch.__version__, "transformers": transformers.__version__, "device": "cpu",
            "sequence": "official AutoProcessor expands <|image|>/<|audio|> to begin marker + soft tokens + end marker with bos/eos",
            "pooling": "mean over all real evaluated rows of last_hidden_state, then L2 normalize",
            "mrl_rule": "keep the leading d dimensions of the pooled projected vector, then L2-normalize again",
            "dimensions": DIMENSIONS,
            "media_order": "vision cases then audio cases; each case is one independent single-sample request",
        },
        "cases": cases,
        "official_reference_comparison": comparison,
    }
    if gguf_info is not None:
        doc["source"] = gguf_info
    cases_path = out_dir / f"{prefix}.json"
    cases_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "format": "gemma-t54c1-media-reference-manifest/1",
        "generator": "tools/t54c1_reference/generate_reference.py",
        "mode": args.mode, "model": doc["model"], "reference": doc["reference"],
        "source": gguf_info, "cases_json": {"path": cases_path.name, "sha256": sha256_file(cases_path), "size": cases_path.stat().st_size},
        "case_ids": [{"id": c["id"], "modality": c["modality"], "token_count": c["token_count"], "soft_tokens": c["soft_tokens"]} for c in cases],
        "comparison": comparison,
        "timings_ms": {c["id"]: c["reference_ms"] for c in cases},
        "total_seconds": round(time.perf_counter() - started, 2),
        "host": {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version()},
    }
    (out_dir / f"{prefix}_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {cases_path} ({len(cases)} cases, sha256 {manifest['cases_json']['sha256']})")
    if args.mode == "official":
        print(f"official min native cosine vs recorded references: {min(v['native_cosine'] for v in comparison.values()):.9f}")
    else:
        print(f"same-source min official native cosine: {min(v['official_native_cosine'] for v in comparison.values()):.9f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
