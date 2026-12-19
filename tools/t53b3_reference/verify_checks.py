#!/usr/bin/env python3
"""Pure verification helpers for T53b3 MLX cross-backend fidelity replay.

External evidence tooling only: Python standard library, no engine import.
All functions are deterministic and read-only. They encode the observed
contracts of both static backends (Core ML EmbeddingGemma 2 and private-ANE
WeMM-Embedding-Omni-0.9B) for independent manifest/report/vector auditing.
"""
import hashlib
import json
import math
import os
import struct
from pathlib import Path

GEMMA_MODEL = "embeddinggemma-2"
WEMM_MODEL = "wemm-embedding-omni-0.9b"
GEMMA_DIMS = (128, 256, 512, 768)
WEMM_DIMS = (64, 128, 256, 512, 1024)
GEMMA_NORMALIZATION = "l2"
WEMM_NORMALIZATION = "bf16_prefix"
GEMMA_PROFILE = "fp16"
WEMM_PROFILE = "ane-fp16+cpu-fp32"
GEMMA_COMPUTE_UNITS = "cpuAndNeuralEngine"
WEMM_COMPUTE_UNITS = "privateANE+CPU"
COSINE_MIN = 0.995
NORM_TOL = 0.005
GEMMA_WEIGHT_SOURCE_FILES = (
    "EmbeddingGemma2Text.mlpackage/Manifest.json",
    "EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel",
    "EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights/weight.bin",
    "embeddings.bf16",
    "tokenizer.json",
)
WEMM_CACHE_FORMAT_VERSION = "wemm-ane-fp16-repack-v3"
WEMM_CACHE_PROFILE = "ane-fp16"
WEMM_CACHE_ROOT_NAME = "wemm-ane-fp16"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def l2_norm(values):
    return math.sqrt(sum(float(v) * float(v) for v in values))


def cosine(a, b):
    if not a or not b or len(a) != len(b):
        return -2.0
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    na = sum(float(x) * float(x) for x in a)
    nb = sum(float(y) * float(y) for y in b)
    if na <= 0.0 or nb <= 0.0:
        return -2.0
    return dot / math.sqrt(na * nb)


def is_finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def read_safetensors_header(path):
    with open(path, "rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError("safetensors file too short: %s" % path)
        length = struct.unpack("<Q", prefix)[0]
        if length <= 0 or length > (256 << 20):
            raise ValueError("invalid safetensors header length %d in %s" % (length, path))
        raw = handle.read(length)
    header = json.loads(raw.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("safetensors header is not an object: %s" % path)
    header.pop("__metadata__", None)
    return header


def _tensor_bytes(info):
    offsets = info.get("data_offsets")
    if not isinstance(offsets, list) or len(offsets) != 2:
        return None
    return int(offsets[1]) - int(offsets[0])


def gemma_quantizable_modules():
    modules = ["language_model.embed_tokens", "language_model.embedding_projection",
               "language_model.ple.per_layer_model_projection"]
    suffixes = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
                "ple_block.per_layer_input_gate", "ple_block.per_layer_projection")
    for layer in range(24):
        for suffix in suffixes:
            modules.append("language_model.layers.%d.%s" % (layer, suffix))
    return modules


def wemm_quantizable_modules(layer_types):
    if not isinstance(layer_types, list) or not layer_types:
        raise ValueError("config.text_config.layer_types must be a non-empty array")
    modules = ["model.language_model.embed_tokens"]
    linear = ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_b",
              "linear_attn.in_proj_a", "linear_attn.out_proj")
    attention = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
    mlp = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
    for layer, layer_type in enumerate(layer_types):
        base = "model.language_model.layers.%d." % layer
        if layer_type == "linear_attention":
            suffixes = linear
        elif layer_type == "full_attention":
            suffixes = attention
        else:
            raise ValueError("unsupported layer_types[%d] %r" % (layer, layer_type))
        modules.extend(base + suffix for suffix in suffixes)
        modules.extend(base + suffix for suffix in mlp)
    return modules


def _integer_field(obj, key, context):
    value = obj.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("%s.%s must be an integer" % (context, key))
    return value


def _parse_rule(obj, context, allow_extra):
    if not isinstance(obj, dict):
        raise ValueError("%s must be an object" % context)
    mode = obj.get("mode", "affine")
    if not isinstance(mode, str) or mode not in ("affine", "mxfp4", "mxfp8", "nvfp4"):
        raise ValueError("unsupported mode %r in %s" % (mode, context))
    global_scale = obj.get("global_scale", False)
    if not isinstance(global_scale, bool):
        raise ValueError("%s.global_scale must be a boolean" % context)
    if global_scale and mode != "nvfp4":
        raise ValueError("%s.global_scale=true only supported for nvfp4" % context)
    bits = _integer_field(obj, "bits", context)
    group = _integer_field(obj, "group_size", context)
    if mode == "affine":
        if bits not in (2, 3, 4, 5, 6, 8):
            raise ValueError("unsupported affine bits=%d in %s" % (bits, context))
        if group not in (32, 64, 128):
            raise ValueError("unsupported affine group_size=%d in %s" % (group, context))
    elif mode == "mxfp4":
        if bits != 4 or group != 32:
            raise ValueError("mxfp4 requires bits=4 group_size=32 in %s" % context)
    elif mode == "mxfp8":
        if bits != 8 or group != 32:
            raise ValueError("mxfp8 requires bits=8 group_size=32 in %s" % context)
    else:
        if bits != 4 or group != 16:
            raise ValueError("nvfp4 requires bits=4 group_size=16 in %s" % context)
    if not allow_extra:
        for key in obj:
            if key not in ("bits", "group_size", "mode", "global_scale"):
                raise ValueError("%s has unsupported field %r" % (context, key))
    return bits, group, mode, global_scale


def derive_rules(config, model):
    """Derive the effective MLX quantization plan independently from config.json."""
    if model not in ("gemma", "wemm"):
        raise ValueError("unknown model %r" % model)
    if not isinstance(config, dict):
        raise ValueError("config must be an object")
    quantization = config.get("quantization")
    alias = config.get("quantization_config")
    if quantization is not None and alias is not None and quantization != alias:
        raise ValueError("config.quantization and config.quantization_config disagree")
    if quantization is None:
        quantization = alias
    if not isinstance(quantization, dict):
        raise ValueError("config.json is missing MLX quantization settings")
    bits, group, mode, global_scale = _parse_rule(quantization, "config.quantization", True)
    defaults = {"bits": bits, "group_size": group, "mode": mode, "global_scale": global_scale}
    if model == "gemma":
        modules = gemma_quantizable_modules()
    else:
        text = config.get("text_config")
        if not isinstance(text, dict):
            raise ValueError("config.text_config must be an object")
        modules = wemm_quantizable_modules(text.get("layer_types"))
    rules = {}
    for module in modules:
        rules[module] = {"module": module, "listed": False, "quantized": True,
                         "bits": bits, "group_size": group, "mode": mode,
                         "global_scale": global_scale if mode == "nvfp4" else False}
    for key, value in quantization.items():
        if key in ("bits", "group_size", "mode", "global_scale"):
            continue
        if key == "quant_method":
            if value not in ("mlx", "affine"):
                raise ValueError("config.quantization.quant_method must be mlx or affine")
            continue
        if key not in rules:
            raise ValueError("unknown quantization module key %r" % key)
        rule = rules[key]
        rule["listed"] = True
        if isinstance(value, bool):
            if not value:
                rule.update({"quantized": False, "bits": 0, "group_size": 0, "mode": "", "global_scale": False})
            else:
                rule.update({"quantized": True, "bits": bits, "group_size": group, "mode": mode,
                             "global_scale": global_scale if mode == "nvfp4" else False})
        elif isinstance(value, dict):
            b, g, m, gs = _parse_rule(value, "config.quantization." + key, False)
            rule.update({"quantized": True, "bits": b, "group_size": g, "mode": m, "global_scale": gs})
        else:
            raise ValueError("config.quantization.%s must be false, true or an object" % key)
    if not any(rule["quantized"] for rule in rules.values()):
        raise ValueError("quantization marks no module as quantized")
    return defaults, modules, rules


def scheme_label(rule):
    if not rule["quantized"]:
        return "BF16"
    if rule["mode"] == "nvfp4":
        return "nvfp4-g%d%s" % (rule["group_size"], "+global_scale" if rule["global_scale"] else "")
    if rule["mode"] in ("mxfp4", "mxfp8"):
        return "%s-g%d" % (rule["mode"], rule["group_size"])
    return "%dbit-g%d" % (rule["bits"], rule["group_size"])


def summarize_plan(model, defaults, rules, modules):
    quantized = [m for m in modules if rules[m]["quantized"]]
    high_precision = [m for m in modules if not rules[m]["quantized"]]
    schemes = {}
    counts = {"quantized": len(quantized), "high_precision": len(high_precision),
              "affine": 0, "mxfp": 0, "nvfp4": 0, "nvfp4_global_scale": 0}
    any_mxfp = False
    any_nvfp4 = False
    for module in quantized:
        rule = rules[module]
        label = scheme_label(rule)
        schemes[label] = schemes.get(label, 0) + 1
        if rule["mode"] == "affine":
            counts["affine"] += 1
        elif rule["mode"] in ("mxfp4", "mxfp8"):
            counts["mxfp"] += 1
            any_mxfp = True
        elif rule["mode"] == "nvfp4":
            counts["nvfp4"] += 1
            any_nvfp4 = True
            if rule["global_scale"]:
                counts["nvfp4_global_scale"] += 1
    scheme_keys = set()
    for module in quantized:
        rule = rules[module]
        scheme_keys.add((rule["mode"], rule["bits"], rule["group_size"]))
    if len(scheme_keys) == 1:
        rule = rules[quantized[0]]
        if rule["mode"] == "affine":
            source_dtype = "mlx-affine-%dbit-g%d" % (rule["bits"], rule["group_size"])
        else:
            source_dtype = "mlx-%s-g%d" % (rule["mode"], rule["group_size"])
    elif any_nvfp4:
        source_dtype = "mlx-nvfp4-mixed"
    elif any_mxfp:
        source_dtype = "mlx-mxfp-mixed"
    else:
        source_dtype = "mlx-affine-mixed"
    fmt = "mlx-nvfp4" if any_nvfp4 else ("mlx-mxfp" if any_mxfp else "mlx-affine")
    return {"model": model, "format": fmt, "mode": defaults["mode"],
            "default_bits": defaults["bits"], "default_group_size": defaults["group_size"],
            "default_global_scale": defaults["global_scale"], "source_dtype": source_dtype,
            "schemes": schemes, "counts": counts, "quantized_modules": len(quantized),
            "high_precision_modules": high_precision,
            "model_tensors": (413 if model == "gemma" else 320) + 2 * counts["affine"] + counts["mxfp"] +
                             counts["nvfp4"] + counts["nvfp4_global_scale"]}


def expected_weight_conversion(model, source_dtype):
    if model == "gemma":
        return source_dtype + "-to-coreml-fp16+bf16-embedding-table"
    if source_dtype.startswith("mlx-mxfp") or source_dtype.startswith("mlx-nvfp4"):
        return source_dtype + "-dequant-to-cpu-fp32-then-ane-fp16"
    return "mlx-affine-dequant-to-cpu-fp32-then-ane-fp16"


def expected_profile_fields(model, requested_quant="original"):
    profile = GEMMA_PROFILE if model == "gemma" else WEMM_PROFILE
    return {"requested_quant": requested_quant, "profile": profile, "effective_profile": profile}


def expected_index_preimage(model, weight_source_sha256, dimensions, source_dtype, requested_quant="original"):
    if model == "gemma":
        preimage = ("GhostAneEmbed|index-signature-v1|model=%s|dimensions=%d|normalization=%s|"
                    "weight_source_sha256=%s|profile=%s|compute_units=%s" % (
                        GEMMA_MODEL, dimensions, GEMMA_NORMALIZATION, weight_source_sha256,
                        GEMMA_PROFILE, GEMMA_COMPUTE_UNITS))
    elif model == "wemm":
        preimage = ("GhostAneEmbed|index-signature-v1|model=%s|dimensions=%d|normalization=%s|"
                    "weight_source_sha256=%s|profile=%s|compute_units=%s" % (
                        WEMM_MODEL, dimensions, WEMM_NORMALIZATION, weight_source_sha256,
                        WEMM_PROFILE, WEMM_COMPUTE_UNITS))
        if source_dtype != "bf16-safetensors":
            preimage += "|source_dtype=" + source_dtype
    else:
        raise ValueError("unknown model %r" % model)
    if requested_quant != "original":
        preimage += "|requested_quant=" + requested_quant
    return preimage


def expected_index_signatures(model, weight_source_sha256, dimensions, source_dtype, requested_quant="original"):
    result = {}
    for dim in dimensions:
        preimage = expected_index_preimage(model, weight_source_sha256, int(dim), source_dtype, requested_quant)
        result[str(dim)] = sha256_text(preimage)
    return result


def aggregate_weight_source_sha256(components):
    pairs = list(components.items()) if isinstance(components, dict) else list(components)
    preimage = "GhostAneEmbed|weight-source-v1"
    for name, digest in sorted(pairs):
        preimage += "|" + name + "=" + digest
    return sha256_text(preimage)


def coreml_source_fingerprint(files):
    material = "ghostane-embed-coreml-source-fingerprint/1\n"
    for item in files:
        material += "%s\0%d\0%s\n" % (item["path"], int(item["bytes"]), item["sha256"])
    return sha256_text(material)


def coreml_cache_key(source_fingerprint, config):
    ordered = {}
    for key in ("model_name", "function_name", "bucket_tokens", "compute_units", "profile",
                "requested_quant", "source_dtype", "converter_version", "os_version"):
        if key in config and config[key] not in (None, ""):
            ordered[key] = config[key]
    document = ("{\"format\":\"ghostane-embed-coreml-cache-key/1\",\"source_fingerprint\":\"%s\",\"config\":%s}" %
                (source_fingerprint, json.dumps(ordered, separators=(",", ":"), ensure_ascii=False)))
    return sha256_text(document)


def wemm_index_identity(canonical_model_dir, requested_quant, source_dtype):
    identity = canonical_model_dir + "\nrequested_quant=" + requested_quant
    if source_dtype:
        identity += "\nsource_dtype=" + source_dtype
    return identity


def wemm_index_path(cache_root, canonical_model_dir, requested_quant, source_dtype):
    identity = wemm_index_identity(canonical_model_dir, requested_quant, source_dtype)
    return str(Path(cache_root) / WEMM_CACHE_ROOT_NAME / ("index-" + sha256_text(identity) + ".json"))


def wemm_cache_key(manifest):
    key = (manifest["format_version"] + "\nconfig=" + manifest["config_sha256"] +
           "\nweights=" + manifest["weights_sha256"] +
           "\nbucket=" + str(int(manifest["bucket_tokens"])) +
           "\nprofile=" + manifest["profile"] +
           "\nrequested_quant=" + manifest["requested_quant"])
    source_dtype = manifest.get("source_dtype", "")
    if source_dtype:
        key += "\nsource_dtype=" + source_dtype
    key += "\n"
    return sha256_text(key)


def evaluate_embedding(reply, *, model, reference, dimension, expected_tokens, source_dtype,
                       requested_quant="original", expected_signature, official_embedding=None,
                       official_cosine_recorded=None, gate=COSINE_MIN):
    expected_model = GEMMA_MODEL if model == "gemma" else WEMM_MODEL
    expected_norm = GEMMA_NORMALIZATION if model == "gemma" else WEMM_NORMALIZATION
    profiles = expected_profile_fields(model, requested_quant)
    expected = {"model": expected_model, "dimensions": dimension, "normalization": expected_norm,
                "requested_quant": requested_quant, "source_dtype": source_dtype,
                "profile": profiles["profile"], "effective_profile": profiles["effective_profile"],
                "weight_conversion": expected_weight_conversion(model, source_dtype),
                "index_signature": expected_signature, "token_count": expected_tokens}
    embedding = reply.get("embedding") if isinstance(reply, dict) else None
    if not isinstance(embedding, list):
        embedding = []
    actual = {"status": reply.get("status") if isinstance(reply, dict) else None,
              "model": reply.get("model") if isinstance(reply, dict) else None,
              "dimensions": reply.get("dimensions") if isinstance(reply, dict) else None,
              "normalization": reply.get("normalization") if isinstance(reply, dict) else None,
              "requested_quant": reply.get("requested_quant") if isinstance(reply, dict) else None,
              "source_dtype": reply.get("source_dtype") if isinstance(reply, dict) else None,
              "profile": reply.get("profile") if isinstance(reply, dict) else None,
              "effective_profile": reply.get("effective_profile") if isinstance(reply, dict) else None,
              "weight_conversion": reply.get("weight_conversion") if isinstance(reply, dict) else None,
              "index_signature": reply.get("index_signature") if isinstance(reply, dict) else None}
    usage = reply.get("usage") if isinstance(reply, dict) else None
    if not isinstance(usage, dict):
        usage = {}
    actual["prompt_tokens"] = usage.get("prompt_tokens")
    actual["total_tokens"] = usage.get("total_tokens")
    actual["embedding_length"] = len(embedding)
    raw_preview = reply.get("raw_preview") if isinstance(reply, dict) else None
    if reply.get("status") != 200 if isinstance(reply, dict) else True:
        return {"status": reply.get("status") if isinstance(reply, dict) else None, "pass": False,
                "error": raw_preview, "expected": expected, "actual": actual}
    finite = bool(embedding) and all(is_finite_number(v) for v in embedding)
    norm = l2_norm(embedding) if finite else float("nan")
    ref_len_ok = isinstance(reference, list) and len(reference) == len(embedding)
    cos_ref = cosine(embedding, reference) if finite and ref_len_ok else -2.0
    max_abs = max((abs(float(a) - float(b)) for a, b in zip(embedding, reference)), default=None) if finite and ref_len_ok else None
    official_cos = official_cosine_recorded
    if official_cosine_recorded is None and official_embedding is not None and finite:
        official_cos = cosine(embedding, official_embedding)
    checks = {
        "status_200": True,
        "length": len(embedding) == dimension,
        "finite": finite,
        "l2_normalized": finite and abs(norm - 1.0) <= NORM_TOL,
        "same_source_cosine": cos_ref >= gate,
        "tokens_exact": actual["prompt_tokens"] == expected_tokens and actual["total_tokens"] == expected_tokens,
        "echoed_dimensions": reply.get("dimensions") == dimension,
        "model": reply.get("model") == expected_model,
        "normalization": reply.get("normalization") == expected_norm,
        "requested_quant": reply.get("requested_quant") == requested_quant,
        "source_dtype": reply.get("source_dtype") == source_dtype,
        "profile": reply.get("profile") == profiles["profile"],
        "effective_profile": reply.get("effective_profile") == profiles["effective_profile"],
        "weight_conversion": reply.get("weight_conversion") == expected["weight_conversion"],
        "index_signature": reply.get("index_signature") == expected_signature,
    }
    passed = all(checks.values())
    return {"status": 200, "model": model, "dimension": dimension, "length": len(embedding),
            "expected_length": dimension, "expected_tokens": expected_tokens,
            "tokens_actual": actual["prompt_tokens"], "finite": finite, "l2_norm": norm,
            "cosine_vs_same_source_fp32_dequant": cos_ref,
            "cosine_vs_official_high_precision_recorded": official_cos,
            "max_abs_diff_vs_same_source_fp32_dequant": max_abs,
            "expected": expected, "actual": actual, "checks": checks, "pass": passed,
            "raw_preview": raw_preview}


def audit_wemm_manifest(manifest, config, source_dtype, source_files, requested_quant="original"):
    issues = []
    defaults, modules, rules = derive_rules(config, "wemm")
    plan = summarize_plan("wemm", defaults, rules, modules)
    if plan["source_dtype"] != source_dtype:
        issues.append("derived source_dtype %s != expected %s" % (plan["source_dtype"], source_dtype))
    def expect(condition, message):
        if not condition:
            issues.append(message)
    expect(manifest.get("format_version") == WEMM_CACHE_FORMAT_VERSION, "format_version")
    expect(manifest.get("profile") == WEMM_CACHE_PROFILE, "profile")
    expect(manifest.get("requested_quant") == requested_quant, "requested_quant")
    expect(manifest.get("source_dtype") == source_dtype, "source_dtype")
    profiles = expected_profile_fields("wemm", requested_quant)
    expect(manifest.get("effective_profile") == profiles["effective_profile"], "effective_profile")
    expect(isinstance(manifest.get("weight_conversion"), str) and bool(manifest.get("weight_conversion")), "weight_conversion field")
    expect(manifest.get("weight_precision") == "fp16", "weight_precision")
    expect(manifest.get("activation_precision") == "fp16", "activation_precision")
    expect(manifest.get("weight_quantization") == "none", "weight_quantization")
    expect(manifest.get("bucket_tokens") == 64, "bucket_tokens")
    expect(manifest.get("layers") == 24, "layers")
    expect(manifest.get("gdn_layers") == 18, "gdn_layers")
    expect(manifest.get("full_attention_layers") == 6, "full_attention_layers")
    expect(manifest.get("kernel_count") == 96, "kernel_count")
    expect(manifest.get("config_sha256") == source_files.get("config.json"), "config_sha256")
    expect(manifest.get("weights_sha256") == source_files.get("model.safetensors"), "weights_sha256")
    expect(manifest.get("cache_key") == wemm_cache_key(manifest), "cache_key formula")
    kernels = manifest.get("kernels") if isinstance(manifest.get("kernels"), list) else []
    expect(len(kernels) == 96, "kernels length %d != 96" % len(kernels))
    if kernels:
        expect(len({k.get("tag") for k in kernels}) == len(kernels), "duplicate kernel tags")
        total_bytes = sum(int(k.get("bytes", -1)) for k in kernels)
        if "cached_weight_bytes" in manifest:
            expect(manifest["cached_weight_bytes"] == total_bytes, "cached_weight_bytes sum")
        expect(all(k.get("weight_precision") == "fp16" for k in kernels), "kernel weight_precision")
    quant = manifest.get("quantization")
    if not isinstance(quant, dict):
        issues.append("manifest quantization missing")
        return {"matches_config": False, "issues": issues, "expected": plan}
    expect(quant.get("format") == plan["format"], "quantization.format")
    expect(quant.get("mode") == defaults["mode"], "quantization.mode")
    expect(quant.get("source_dtype") == source_dtype, "quantization.source_dtype")
    expect(quant.get("default_bits") == defaults["bits"], "quantization.default_bits")
    expect(quant.get("default_group_size") == defaults["group_size"], "quantization.default_group_size")
    if plan["format"] == "mlx-nvfp4" or defaults["global_scale"]:
        expect(quant.get("default_global_scale") == defaults["global_scale"], "quantization.default_global_scale")
    expect(quant.get("quantized_modules") == plan["quantized_modules"], "quantization.quantized_modules")
    expect(sorted(quant.get("high_precision_modules") or []) == sorted(plan["high_precision_modules"]),
           "quantization.high_precision_modules")
    entries = quant.get("modules") if isinstance(quant.get("modules"), list) else []
    by_module = {e.get("module"): e for e in entries if isinstance(e, dict)}
    expect(len(entries) == len(by_module), "duplicate/malformed quantization modules")
    expect(set(by_module) == {m for m in modules if rules[m]["quantized"]}, "quantization modules set")
    for module in modules:
        rule = rules[module]
        if not rule["quantized"]:
            continue
        entry = by_module.get(module)
        if entry is None:
            issues.append("missing quantization module %s" % module)
            continue
        for key in ("mode", "bits", "group_size"):
            if entry.get(key) != rule[key]:
                issues.append("%s %s=%r != expected %r" % (module, key, entry.get(key), rule[key]))
        if rule["mode"] == "nvfp4":
            if entry.get("scale_encoding") != "e4m3fn":
                issues.append("%s scale_encoding" % module)
            if entry.get("global_scale") is not rule["global_scale"]:
                issues.append("%s global_scale=%r != expected %r" % (module, entry.get("global_scale"), rule["global_scale"]))
        else:
            if "scale_encoding" in entry:
                issues.append("%s unexpected scale_encoding for non-nvfp4" % module)
            if "global_scale" in entry:
                issues.append("%s unexpected global_scale for non-nvfp4" % module)
    actual = {"format": quant.get("format"), "mode": quant.get("mode"), "source_dtype": quant.get("source_dtype"),
              "default_bits": quant.get("default_bits"), "default_group_size": quant.get("default_group_size"),
              "default_global_scale": quant.get("default_global_scale"),
              "quantized_modules": quant.get("quantized_modules"), "schemes": plan["schemes"],
              "high_precision_modules": quant.get("high_precision_modules")}
    return {"matches_config": len(issues) == 0, "issues": issues, "expected": plan, "actual": actual}


def audit_gemma_report(report, config, raw_header, source_dtype, requested_quant="original"):
    issues = []
    defaults, modules, rules = derive_rules(config, "gemma")
    plan = summarize_plan("gemma", defaults, rules, modules)
    def expect(condition, message):
        if not condition:
            issues.append(message)
    if plan["source_dtype"] != source_dtype:
        issues.append("derived source_dtype %s != expected %s" % (plan["source_dtype"], source_dtype))
    kind = {"mlx-affine": "mlx-affine-directory", "mlx-mxfp": "mlx-mxfp-directory",
            "mlx-nvfp4": "mlx-nvfp4-directory"}[plan["format"]]
    expect(report.get("format") == "ghostane-embed-gemma-conversion-report/1", "report format")
    expect(report.get("model_name") == GEMMA_MODEL, "report model_name")
    expect(report.get("function_name") == "embed_64", "report function_name")
    expect(report.get("bucket_tokens") == 64, "report bucket_tokens")
    expect(report.get("profile") == GEMMA_PROFILE, "report profile")
    expect(report.get("target_compute_units") == GEMMA_COMPUTE_UNITS, "report target_compute_units")
    expect(report.get("source_kind") == kind, "report source_kind")
    expect(report.get("source_dtype") == source_dtype, "report source_dtype")
    expect(report.get("source_directory_is_read_only") is True, "report source_directory_is_read_only")
    sd = report.get("source_details")
    if not isinstance(sd, dict):
        issues.append("report source_details missing")
        return {"matches_config": False, "issues": issues, "expected": plan}
    expect(sd.get("format") == plan["format"], "source_details.format")
    expect(sd.get("mode") == defaults["mode"], "source_details.mode")
    expect(sd.get("source_dtype") == source_dtype, "source_details.source_dtype")
    expected_default = {"bits": defaults["bits"], "group_size": defaults["group_size"], "mode": defaults["mode"]}
    if defaults["mode"] == "nvfp4":
        expected_default["global_scale"] = defaults["global_scale"]
    expect(sd.get("default_rule") == expected_default,
           "source_details.default_rule %r != %r" % (sd.get("default_rule"), expected_default))
    # Gemma conversion report groups NVFP4 plain and global_scale modules under
    # the same "<mode>-g<group>" scheme label and records global_scale separately
    # in nvfp4_global_scale_modules and per-module has_global_scale.
    report_schemes = {}
    for module in modules:
        rule = rules[module]
        if not rule["quantized"]:
            continue
        label = ("%dbit-g%d" % (rule["bits"], rule["group_size"])) if rule["mode"] == "affine" else ("%s-g%d" % (rule["mode"], rule["group_size"]))
        report_schemes[label] = report_schemes.get(label, 0) + 1
    expect(sd.get("schemes") == report_schemes,
           "source_details.schemes %r != %r" % (sd.get("schemes"), report_schemes))
    expect(sd.get("quantized_modules") == plan["quantized_modules"], "source_details.quantized_modules")
    expect(sd.get("unquantized_quantizable_modules") == len(plan["high_precision_modules"]),
           "source_details.unquantized_quantizable_modules")
    expect(sd.get("canonical_text_tensors") == 413, "source_details.canonical_text_tensors")
    expect(sd.get("model_tensors") == plan["model_tensors"],
           "source_details.model_tensors %r != %r" % (sd.get("model_tensors"), plan["model_tensors"]))
    counter_keys = {"affine_quantized_modules": plan["counts"]["affine"],
                    "mxfp_quantized_modules": plan["counts"]["mxfp"],
                    "nvfp4_quantized_modules": plan["counts"]["nvfp4"],
                    "nvfp4_global_scale_modules": plan["counts"]["nvfp4_global_scale"]}
    for key, value in counter_keys.items():
        if key in sd and sd[key] != value:
            issues.append("source_details.%s=%r != expected %r" % (key, sd[key], value))
    entries = sd.get("modules") if isinstance(sd.get("modules"), list) else []
    by_module = {e.get("module"): e for e in entries if isinstance(e, dict)}
    expect(len(entries) == len(by_module), "duplicate/malformed report modules")
    expect(len(entries) == plan["quantized_modules"], "report modules length")
    expect(set(by_module) == {m for m in modules if rules[m]["quantized"]}, "report modules set")
    float_dtypes = ("F32", "F16", "BF16")
    dtype_size = {"F32": 4, "F16": 2, "BF16": 2, "U32": 4, "U8": 1}
    for module in modules:
        rule = rules[module]
        entry = by_module.get(module)
        if not rule["quantized"]:
            continue
        if entry is None:
            issues.append("missing report module %s" % module)
            continue
        for key in ("bits", "group_size", "mode"):
            if entry.get(key) != rule[key]:
                issues.append("%s report %s=%r != expected %r" % (module, key, entry.get(key), rule[key]))
        if entry.get("listed_override") is not rule["listed"]:
            issues.append("%s listed_override=%r != expected %r" % (module, entry.get("listed_override"), rule["listed"]))
        weight_info = raw_header.get(module + ".weight")
        if not isinstance(weight_info, dict):
            issues.append("%s missing raw weight tensor" % module)
            continue
        if weight_info.get("dtype") != "U32":
            issues.append("%s raw weight dtype %r != U32" % (module, weight_info.get("dtype")))
        weight_shape = weight_info.get("shape")
        if entry.get("weight_dtype") != "U32":
            issues.append("%s report weight_dtype != U32" % module)
        if entry.get("weight_shape") != weight_shape:
            issues.append("%s weight_shape %r != raw %r" % (module, entry.get("weight_shape"), weight_shape))
        if not isinstance(weight_shape, list) or len(weight_shape) != 2:
            issues.append("%s raw weight shape invalid" % module)
            continue
        rows, packed_cols = int(weight_shape[0]), int(weight_shape[1])
        if (packed_cols * 32) % rule["bits"] != 0:
            issues.append("%s packed cols not whole elements" % module)
            continue
        cols = packed_cols * 32 // rule["bits"]
        if cols % rule["group_size"] != 0:
            issues.append("%s logical cols %d not divisible by group_size %d" % (module, cols, rule["group_size"]))
            continue
        groups = cols // rule["group_size"]
        expected_stats_shape = [rows, groups]
        scales_info = raw_header.get(module + ".scales")
        if not isinstance(scales_info, dict):
            issues.append("%s missing raw scales tensor" % module)
        else:
            expected_scales_dtype = "U8" if rule["mode"] in ("mxfp4", "mxfp8", "nvfp4") else None
            if expected_scales_dtype is not None and scales_info.get("dtype") != expected_scales_dtype:
                issues.append("%s raw scales dtype %r != %s" % (module, scales_info.get("dtype"), expected_scales_dtype))
            if rule["mode"] == "affine" and scales_info.get("dtype") not in float_dtypes:
                issues.append("%s raw scales dtype %r not float" % (module, scales_info.get("dtype")))
            if scales_info.get("shape") != expected_stats_shape:
                issues.append("%s raw scales shape %r != %r" % (module, scales_info.get("shape"), expected_stats_shape))
            if entry.get("scales_dtype") != scales_info.get("dtype"):
                issues.append("%s report scales_dtype %r != raw %r" % (module, entry.get("scales_dtype"), scales_info.get("dtype")))
            if entry.get("scales_shape") != expected_stats_shape:
                issues.append("%s scales_shape %r != expected %r" % (module, entry.get("scales_shape"), expected_stats_shape))
            if entry.get("scales_shape") != scales_info.get("shape"):
                issues.append("%s scales_shape %r != raw %r" % (module, entry.get("scales_shape"), scales_info.get("shape")))
            size = dtype_size.get(scales_info.get("dtype"))
            if size is not None and _tensor_bytes(scales_info) != rows * groups * size:
                issues.append("%s raw scales byte size mismatch" % module)
        biases_info = raw_header.get(module + ".biases")
        global_info = raw_header.get(module + ".global_scale")
        if rule["mode"] == "affine":
            if not isinstance(biases_info, dict):
                issues.append("%s missing raw biases tensor" % module)
            else:
                if biases_info.get("dtype") not in float_dtypes:
                    issues.append("%s raw biases dtype %r not float" % (module, biases_info.get("dtype")))
                if biases_info.get("shape") != expected_stats_shape:
                    issues.append("%s raw biases shape %r != %r" % (module, biases_info.get("shape"), expected_stats_shape))
                if entry.get("biases_dtype") != biases_info.get("dtype"):
                    issues.append("%s report biases_dtype %r != raw %r" % (module, entry.get("biases_dtype"), biases_info.get("dtype")))
                if entry.get("biases_shape") != expected_stats_shape:
                    issues.append("%s report biases_shape %r != expected %r" % (module, entry.get("biases_shape"), expected_stats_shape))
            if global_info is not None:
                issues.append("%s unexpected raw global_scale for affine" % module)
        elif rule["mode"] in ("mxfp4", "mxfp8"):
            if entry.get("scale_encoding") != "ue8m0":
                issues.append("%s scale_encoding != ue8m0" % module)
            if entry.get("has_biases") is not False:
                issues.append("%s has_biases != false for mxfp" % module)
            if biases_info is not None or global_info is not None:
                issues.append("%s unexpected biases/global_scale raw tensor for mxfp" % module)
        else:
            if entry.get("scale_encoding") != "e4m3fn":
                issues.append("%s scale_encoding != e4m3fn" % module)
            if entry.get("has_biases") is not False:
                issues.append("%s has_biases != false for nvfp4" % module)
            if entry.get("has_global_scale") is not rule["global_scale"]:
                issues.append("%s has_global_scale=%r != expected %r" % (module, entry.get("has_global_scale"), rule["global_scale"]))
            if biases_info is not None:
                issues.append("%s unexpected raw biases tensor for nvfp4" % module)
            if rule["global_scale"]:
                if not isinstance(global_info, dict) or global_info.get("dtype") != "F32" or global_info.get("shape") != []:
                    issues.append("%s raw global_scale tensor missing or not F32 scalar" % module)
                if entry.get("global_scale_dtype") != "F32" or entry.get("global_scale_shape") != []:
                    issues.append("%s report global_scale dtype/shape mismatch" % module)
            else:
                if global_info is not None:
                    issues.append("%s unexpected raw global_scale tensor" % module)
                if entry.get("global_scale_dtype") is not None or entry.get("global_scale_shape") is not None:
                    issues.append("%s unexpected report global_scale fields" % module)
    hp_entries = sd.get("high_precision_modules") if isinstance(sd.get("high_precision_modules"), list) else []
    hp_by_module = {e.get("module"): e for e in hp_entries if isinstance(e, dict)}
    expect(set(hp_by_module) == set(plan["high_precision_modules"]), "report high_precision_modules set")
    expect(len(hp_entries) == len(hp_by_module), "duplicate high_precision_modules entries")
    for module in plan["high_precision_modules"]:
        entry = hp_by_module.get(module)
        if entry is None:
            continue
        if entry.get("listed_override") is not rules[module]["listed"]:
            issues.append("%s high-precision listed_override mismatch" % module)
        raw = raw_header.get(module + ".weight")
        if not isinstance(raw, dict):
            issues.append("%s missing raw high-precision weight" % module)
            continue
        if entry.get("weight_dtype") != raw.get("dtype") or entry.get("weight_shape") != raw.get("shape"):
            issues.append("%s high-precision dtype/shape mismatch" % module)
        if raw.get("dtype") not in ("BF16", "F32", "F16"):
            issues.append("%s high-precision raw dtype %r" % (module, raw.get("dtype")))
        if module + ".scales" in raw_header or module + ".biases" in raw_header:
            issues.append("%s high-precision module carries quantization stats" % module)
    expect(len(raw_header) == plan["model_tensors"],
           "raw header tensor count %d != expected %d" % (len(raw_header), plan["model_tensors"]))
    actual = {"format": sd.get("format"), "mode": sd.get("mode"), "source_dtype": sd.get("source_dtype"),
              "default_rule": sd.get("default_rule"), "schemes": sd.get("schemes"),
              "quantized_modules": sd.get("quantized_modules"),
              "unquantized_quantizable_modules": sd.get("unquantized_quantizable_modules"),
              "model_tensors": sd.get("model_tensors"), "raw_header_tensors": len(raw_header)}
    return {"matches_config": len(issues) == 0, "issues": issues, "expected": plan, "actual": actual}


def audit_gemma_manifest(manifest, source_files, source_dtype, requested_quant="original"):
    issues = []
    def expect(condition, message):
        if not condition:
            issues.append(message)
    expect(manifest.get("format") == "ghostane-embed-coreml-cache-manifest/1", "manifest format")
    expect(manifest.get("cache_key") == manifest.get("_directory_key", manifest.get("cache_key")), "cache directory key")
    config = manifest.get("config") if isinstance(manifest.get("config"), dict) else {}
    expected_config = {"model_name": GEMMA_MODEL, "function_name": "embed_64", "bucket_tokens": 64,
                       "compute_units": GEMMA_COMPUTE_UNITS, "profile": GEMMA_PROFILE,
                       "requested_quant": requested_quant, "source_dtype": source_dtype}
    for key, value in expected_config.items():
        if config.get(key) != value:
            issues.append("manifest.config.%s=%r != expected %r" % (key, config.get(key), value))
    expect(isinstance(config.get("os_version"), str) and bool(config.get("os_version")), "manifest.config.os_version")
    source = manifest.get("source") if isinstance(manifest.get("source"), dict) else {}
    files = source.get("files") if isinstance(source.get("files"), list) else []
    by_name = {f.get("path"): f for f in files if isinstance(f, dict)}
    for name in ("config.json", "model.safetensors", "tokenizer.json"):
        actual = source_files.get(name)
        item = by_name.get(name)
        if actual is None or item is None:
            issues.append("manifest.source.files missing %s" % name)
            continue
        if item.get("bytes") != actual.get("bytes") or item.get("sha256") != actual.get("sha256"):
            issues.append("manifest.source.files %s mismatch" % name)
    expect(sorted(by_name) == ["config.json", "model.safetensors", "tokenizer.json"], "manifest.source.files set")
    expect(source.get("sha256") == coreml_source_fingerprint(files), "manifest.source.sha256 formula")
    expect(manifest.get("cache_key") == coreml_cache_key(source.get("sha256", ""), config), "manifest.cache_key formula")
    generated = manifest.get("generated_files") if isinstance(manifest.get("generated_files"), list) else []
    names = {f.get("path") for f in generated if isinstance(f, dict)}
    for name in GEMMA_WEIGHT_SOURCE_FILES + ("conversion_report.json",):
        if name not in names:
            issues.append("manifest.generated_files missing %s" % name)
    return {"matches_config": len(issues) == 0, "issues": issues}
