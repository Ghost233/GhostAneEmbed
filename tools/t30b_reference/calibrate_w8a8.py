#!/usr/bin/env python3
"""T30b W8A8 static per-input-channel activation calibration (external, not runtime).

Runs the read-only official WeMM-Embedding-Omni-0.9B checkpoint in FP32 on CPU
and records, for each of the 96 private-ANE linear projections, the maximum
absolute activation per input feature channel over a calibration corpus that is
disjoint from the official reference evaluation cases. Emits calibration JSON
and the generated C++ header embedded in ghost-ane-embed. Runtime never invokes
Python.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import struct
import sys
from pathlib import Path

import numpy as np
import torch


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fnv1a64_u16(values) -> int:
    value = 0xCBF29CE484222325
    for bits in values:
        for byte in struct.pack("<H", int(bits) & 0xFFFF):
            value ^= byte
            value = (value * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return value


def f16_bits_array(values) -> np.ndarray:
    return np.asarray(values, dtype=np.float16).view(np.uint16)


def f16_values(bits) -> np.ndarray:
    return np.asarray(bits, dtype=np.uint16).view(np.float16).astype(np.float32)


def kernel_layout(config: dict):
    tc = config.get("text_config", config)
    H = int(tc["hidden_size"])
    I = int(tc["intermediate_size"])
    heads = int(tc["linear_num_value_heads"])
    key_heads = int(tc["linear_num_key_heads"])
    key_dim = key_heads * int(tc["linear_key_head_dim"])
    value_dim = heads * int(tc["linear_value_head_dim"])
    conv_dim = key_dim * 2 + value_dim
    q_out = int(tc["num_attention_heads"]) * int(tc["head_dim"]) * 2
    kv_out = int(tc["num_key_value_heads"]) * int(tc["head_dim"])
    q_stride = int(tc["num_attention_heads"]) * int(tc["head_dim"])
    layout = []
    for li, layer_type in enumerate(tc["layer_types"]):
        if layer_type == "linear_attention":
            layout.append((f"layer{li:02d}.gdn_in_proj", H, conv_dim + value_dim + 2 * heads))
            layout.append((f"layer{li:02d}.gdn_out_proj", value_dim, H))
        else:
            layout.append((f"layer{li:02d}.attn_qkv_proj", H, q_out + 2 * kv_out))
            layout.append((f"layer{li:02d}.attn_o_proj", q_stride, H))
        layout.append((f"layer{li:02d}.mlp_gate_up", H, 2 * I))
        layout.append((f"layer{li:02d}.mlp_down", I, H))
    return layout, tc["layer_types"], int(tc["num_hidden_layers"])


def collect_channel_max(model, processor, prompts, is_linear, num_layers):
    text_model = model.model.language_model
    layer_max = {}
    handles = []

    def hook(key):
        def fn(module, args, output=None):
            tensor = output if output is not None else args[0]
            if isinstance(tensor, (tuple, list)):
                tensor = tensor[0]
            flat = tensor.detach().float().abs().reshape(-1, tensor.shape[-1])
            channel_max = flat.amax(dim=0).cpu()
            if key in layer_max:
                layer_max[key] = torch.maximum(layer_max[key], channel_max)
            else:
                layer_max[key] = channel_max
        return fn

    for li, layer in enumerate(text_model.layers):
        handles.append(layer.input_layernorm.register_forward_hook(hook(f"in:{li}")))
        if is_linear[li]:
            handles.append(layer.linear_attn.out_proj.register_forward_pre_hook(hook(f"out:{li}")))
        else:
            handles.append(layer.self_attn.o_proj.register_forward_pre_hook(hook(f"out:{li}")))
        handles.append(layer.mlp.register_forward_pre_hook(hook(f"mlp:{li}")))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(hook(f"down:{li}")))
    token_counts = []
    try:
        for pid, text in prompts:
            inputs = processor.prepare({"text": text})
            tensors = {k: v for k, v in inputs.items() if isinstance(v, torch.Tensor)}
            token_counts.append({"id": pid, "tokens": int(tensors["input_ids"].shape[1])})
            with torch.inference_mode():
                text_model(**tensors, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return layer_max, token_counts


def map_channels(layer_max, is_linear, layout):
    by_tag = {}
    for key, vec in layer_max.items():
        kind, idx = key.split(":")
        idx = int(idx)
        if kind == "in":
            tag = f"layer{idx:02d}." + ("gdn_in_proj" if is_linear[idx] else "attn_qkv_proj")
        elif kind == "out":
            tag = f"layer{idx:02d}." + ("gdn_out_proj" if is_linear[idx] else "attn_o_proj")
        elif kind == "mlp":
            tag = f"layer{idx:02d}.mlp_gate_up"
        else:
            tag = f"layer{idx:02d}.mlp_down"
        by_tag[tag] = vec.numpy().astype(np.float64)
    return by_tag


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--validation-cases", default="tools/wemm_reference/cases/text-minimal.json")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--header-out", default="")
    ap.add_argument("--safety-margin", type=float, default=1.25)
    ap.add_argument("--calibration-version", default="wemm-w8a8-cal-v2")
    args = ap.parse_args()
    if args.safety_margin <= 0.0:
        raise SystemExit("--safety-margin must be positive")
    from transformers import AutoModel, AutoProcessor

    model_dir = Path(args.model_dir)
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    layout, layer_types, num_layers = kernel_layout(config)
    is_linear = [t == "linear_attention" for t in layer_types]
    prompts_doc = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    cal_prompts = [(p["id"], p["text"]) for p in prompts_doc["prompts"]]
    validation_cases = json.loads(Path(args.validation_cases).read_text(encoding="utf-8"))
    val_prompts = [(c["id"], c["text"]) for c in validation_cases]

    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True,
                                      dtype=torch.float32, attn_implementation="sdpa").eval()
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    print(f"collecting per-channel calibration ({len(cal_prompts)} prompts)...", file=sys.stderr)
    cal_raw, cal_tokens = collect_channel_max(model, processor, cal_prompts, is_linear, num_layers)
    print(f"collecting validation coverage ({len(val_prompts)} official inputs)...", file=sys.stderr)
    val_raw, val_tokens = collect_channel_max(model, processor, val_prompts, is_linear, num_layers)
    cal_by_tag = map_channels(cal_raw, is_linear, layout)
    val_by_tag = map_channels(val_raw, is_linear, layout)

    entries = []
    pool = []
    coverage = []
    for tag, in_f, out_f in layout:
        raw = cal_by_tag[tag]
        if raw.shape[0] != in_f:
            raise SystemExit(f"channel count mismatch for {tag}: got {raw.shape[0]} expected {in_f}")
        scale_raw = raw * args.safety_margin / 127.0
        bits = f16_bits_array(scale_raw)
        zero_max = int(np.sum(raw == 0.0))
        # A channel that is exactly zero throughout calibration still needs a
        # strictly positive quantize scale; use the smallest fp16 normal.
        if zero_max:
            bits = bits.copy()
            bits[raw == 0.0] = 0x0400
        scales = f16_values(bits)
        if not np.all(np.isfinite(scales)) or not np.all(scales > 0):
            raise SystemExit(f"invalid per-channel activation scale for {tag}")
        val_vec = val_by_tag[tag]
        if val_vec.shape[0] != in_f:
            raise SystemExit(f"validation channel mismatch for {tag}")
        limits = scales.astype(np.float64) * 127.0  # calibrated symmetric range per channel
        util = val_vec / limits
        max_util = float(np.max(util))
        exceed_channels = int(np.sum(util > 1.0))
        coverage.append({"tag": tag, "channels": in_f, "max_utilization": max_util,
                         "exceeds_range_channels": exceed_channels,
                         "validation_max_abs": float(np.max(val_vec)),
                         "calibrated_min_range_abs": float(np.min(limits)),
                         "calibrated_max_range_abs": float(np.max(limits))})
        scale_bits = [int(b) for b in bits.tolist()]
        scale_list = [float(s) for s in scales.tolist()]
        scale_hash = fnv1a64_u16(scale_bits)
        scales_sha = hashlib.sha256(np.asarray(scale_bits, dtype="<u2").tobytes()).hexdigest()
        entry = {
            "tag": tag, "input_features": in_f, "output_features": out_f,
            "max_abs": float(np.max(raw)), "zero_max_channels": zero_max,
            "max_abs_per_channel": [round(float(v), 7) for v in raw.tolist()],
            "scales_fp16_bits": scale_bits,
            "scales_fp16": [round(v, 8) for v in scale_list],
            "scale_min_fp16": float(np.min(scales)), "scale_max_fp16": float(np.max(scales)),
            "scales_sha256": scales_sha, "scales_fnv1a64": f"0x{scale_hash:016x}",
            "validation_max_utilization": max_util, "validation_exceeds_range_channels": exceed_channels,
        }
        entries.append(entry)
        pool.extend(scale_bits)

    identity_payload = {
        "format": "GhostAneEmbed|w8a8-per-input-channel-activation-calibration-v2",
        "calibration_version": args.calibration_version,
        "model_sha256": {"config.json": sha256_file(model_dir / "config.json"),
                         "tokenizer.json": sha256_file(model_dir / "tokenizer.json"),
                         "model.safetensors": sha256_file(model_dir / "model.safetensors")},
        "prompts_sha256": sha256_file(Path(args.prompts)),
        "dtype": "float32",
        "safety_margin": args.safety_margin,
        "scale_policy": "per-input-channel symmetric int8, zero_point=0, host prescale + shared unit-scale ANE qdq + host post-dequant fp16 scale, unchanged per-output-channel int8 weights",
        "entries": [{"tag": e["tag"], "input_features": e["input_features"],
                     "output_features": e["output_features"], "scales_sha256": e["scales_sha256"]}
                    for e in entries],
    }
    canonical = json.dumps(identity_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    calibration_id = hashlib.sha256(canonical).hexdigest()
    runtime_tag = f"{args.calibration_version}-{calibration_id[:16]}"
    coverage_summary = {
        "max_utilization": max(c["max_utilization"] for c in coverage),
        "exceeds_range_count": sum(1 for c in coverage if c["exceeds_range_channels"] > 0),
        "exceeds_range_channels_total": sum(c["exceeds_range_channels"] for c in coverage),
        "max_ratio": max(c["max_utilization"] for c in coverage),
        "channel_count": len(pool),
    }
    doc = {
        "format": identity_payload["format"],
        "calibration_version": args.calibration_version,
        "calibration_id": calibration_id,
        "runtime_calibration_tag": runtime_tag,
        "model": "wemm-embedding-omni-0.9b",
        "model_dir": str(model_dir.resolve()),
        "model_revision": "tencent/WeMM-Embedding-Omni-0.9B@027287f57de3d701f73361bfd35a141c997ebd81",
        "model_sha256": identity_payload["model_sha256"],
        "reference": "official PyTorch FP32 CPU forward via checkpoint remote code and AutoProcessor.prepare",
        "activation_range": "per-projection per-input-feature-channel max_abs over all tokens of the disjoint calibration corpus; static symmetric int8 scale per input channel",
        "quantization": "q[t,j]=clip(round_half_to_even(fp16(x[t,j]*inv_scale_j)),-128,127), zero_point=0 executed by shared unit-scale ANE int8 quantize/dequantize kernel after fp32 host pre-scale; host post-dequantizes fp16(q)*fp16(scale_j) to fp16 before the ANE int8-weight conv; conv weights remain per-output-channel int8 quantized (unchanged W8A16 weights)",
        "scale_formula": "scale_j = fp16(max_abs_j * safety_margin / 127), one fp16 scale per input feature channel j; zero_point = 0",
        "safety_margin": args.safety_margin,
        "dtype": "float32",
        "runtime": {"python": sys.version.split()[0], "torch": torch.__version__,
                    "numpy": np.__version__, "platform": platform.platform(), "machine": platform.machine()},
        "calibration_prompts_file": str(Path(args.prompts)),
        "calibration_prompts_sha256": identity_payload["prompts_sha256"],
        "calibration_prompt_ids": [p[0] for p in cal_prompts],
        "validation_cases_file": args.validation_cases,
        "validation_case_ids": [c["id"] for c in validation_cases],
        "calibration_tokens": cal_tokens,
        "validation_tokens": val_tokens,
        "entries": entries,
        "validation_coverage": coverage,
        "coverage_summary": coverage_summary,
        "per_kernel_count": len(entries),
        "total_scale_channels": len(pool),
        "scale_hash_algorithm": "FNV-1a 64-bit over little-endian uint16 fp16 scale bits, input-channel order",
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"calibration_id={calibration_id} runtime_tag={runtime_tag} coverage={coverage_summary}", file=sys.stderr)
    if args.header_out:
        lines = [
            "// Generated by tools/t30b_reference/calibrate_w8a8.py -- do not hand edit.",
            f"// Calibration: {runtime_tag} (sha256 {calibration_id})",
            f"// Per-input-channel fp16 activation scales ({len(pool)} channels across 96 projection kernels).",
            "// Source: official WeMM-Embedding-Omni-0.9B PyTorch FP32 CPU forward over",
            "// tools/t30b_reference/calibration_prompts.json (disjoint from evaluation cases).",
            "// scale_j = fp16(max_abs_j * safety_margin / 127), zero_point = 0.",
            "// Scale hash: FNV-1a 64-bit over little-endian uint16 scale bits in channel order.",
            "#pragma once",
            "",
            "#include <cstddef>",
            "#include <cstdint>",
            "",
            "namespace ghostane {",
            "namespace ane_w8a8 {",
            "",
            f'inline constexpr const char *kWemmCalibrationId = "{runtime_tag}";',
            f'inline constexpr const char *kWemmCalibrationVersion = "{args.calibration_version}";',
            "",
            "struct CalibrationEntry {",
            "  const char *tag;",
            "  int input_features;",
            "  int output_features;",
            "  std::size_t scale_offset;",
            "  std::uint64_t scale_hash_fnv1a64;",
            "  float calibrated_max_abs;",
            "  int zero_max_channels;",
            "};",
            "",
            "// Concatenated per-input-channel fp16 activation scale bits in kernel order.",
            "inline constexpr std::uint16_t kWemmOfficialActivationScalePool[] = {",
        ]
        for i in range(0, len(pool), 16):
            lines.append("    " + ", ".join(str(int(v)) for v in pool[i:i+16]) + ",")
        lines += [
            "};",
            f"inline constexpr std::size_t kWemmOfficialActivationScalePoolCount = {len(pool)};",
            "",
            "inline constexpr CalibrationEntry kWemmOfficialActivationCalibrationTable[] = {",
        ]
        offset = 0
        for e in entries:
            lines.append(f'    {{"{e["tag"]}", {e["input_features"]}, {e["output_features"]}, {offset}, '
                         f'{e["scales_fnv1a64"]}ULL, {e["max_abs"]:.9g}f, {e["zero_max_channels"]}}},')
            offset += e["input_features"]
        lines += [
            "};",
            "inline constexpr std::size_t kWemmOfficialActivationCalibrationCount =",
            "    sizeof(kWemmOfficialActivationCalibrationTable) / sizeof(kWemmOfficialActivationCalibrationTable[0]);",
            "",
            "inline constexpr const std::uint16_t *calibration_scales(const CalibrationEntry &entry) {",
            "  return kWemmOfficialActivationScalePool + entry.scale_offset;",
            "}",
            "",
            "}  // namespace ane_w8a8",
            "}  // namespace ghostane",
            "",
        ]
        Path(args.header_out).write_text("\n".join(lines), encoding="utf-8")
        print(f"wrote header {args.header_out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
