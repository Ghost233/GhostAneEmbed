#!/usr/bin/env python3
"""External reference calibration generator for T30a Core ML W8A8.

Runtime ghost-ane-embed has zero Python dependency. This script uses the
official PyTorch FP32 forward pass over a fixed, checked-in raw-text corpus to
measure per-input-channel activation max-abs at every weight-int8 linear input,
then emits src/gemma_w8a8_calibration.h (fp16 symmetric int8 scales) for the
native converter plus a machine-readable audit record.

Usage:
  /path/to/reference-venv/bin/python tools/t30a_reference/calibrate_w8a8.py \
    --model-dir /readonly/google-embeddinggemma-2 \
    --header-out src/gemma_w8a8_calibration.h \
    --json-out tools/t30a_reference/reference_calibration.json
"""
import argparse, hashlib, json, math, os, platform, sys, time
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import torch
from transformers import AutoModel, AutoTokenizer

CALIBRATION_ID = "t30a-w8a8-calibration-v1"
MARGIN = 1.0
POOLED_MARGIN = 1.25
EXPECTED_MODEL_SHA256 = "197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79"

CALIBRATION_CORPUS = [
    "hello world",
    "The quick brown fox jumps over the lazy dog.",
    "北京今天的天气怎么样？",
    "def add(a, b):\n    return a + b\n",
    "GhostAneEmbed 是一个本地多模态嵌入服务，支持中文、English 和 日本語。",
    "task: search result | query: What is the capital of France?",
    "  Leading and trailing spaces, commas, semicolons; tabs\tok!  ",
    "title: none | text: A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector.",
    "A photograph of a red fox jumping in a snowy forest during winter morning.",
    "Large language models can retrieve relevant documents from a local corpus using dense vector representations.",
    "用户希望把图片和文字一起编码，以便按整份资料进行检索。",
    "SELECT id, name FROM users WHERE active = true ORDER BY created_at DESC LIMIT 20;",
    "The quarterly revenue increased by 12% year over year, driven by strong demand for cloud services.",
    "EmbeddingGemma 2 maps text into a shared vector space. Short requests are served by the embed_64 function, which pools every token and normalizes the result.",
    "A local embedding service should be predictable. It loads one model, reports its readiness honestly, and answers each request with a real vector, a real token count, and a clear error when an input cannot be served.",
    "Once upon a time in a small village by the sea, an old fisherman told stories about ships, storms, and the stars that guided sailors home.",
    "Explain the difference between precision and recall in information retrieval with a concise example.",
    "task: question answering | query: Which planet is known as the Red Planet?",
    "title: Introduction to Photosynthesis | text: Plants convert light energy into chemical energy using chlorophyll.",
    "Bonjour, je voudrais réserver une table pour deux personnes ce soir.",
    "Guten Morgen, wie geht es Ihnen heute? Ich hoffe, Sie hatten eine angenehme Reise.",
    "ローカル埋め込みサービスは、テキストと画像を同じベクトル空間で扱います。",
    "Краткий обзор архитектуры нейронных сетей и их применения в машинном обучении.",
    "{\"name\": \"example\", \"values\": [1, 2, 3], \"enabled\": true}",
    "search_query: best noise cancelling headphones under 200 dollars",
    "passage: The new firmware improves battery life and reduces startup latency on supported devices.",
    "How do I reset my password? I cannot sign in to my account after changing my phone.",
    "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n",
    "The meeting is scheduled for Monday, December 21, 2026 at 09:30 in conference room B.",
    "Climate change affects agriculture through shifting rainfall patterns, heat stress, and changing pest distributions.",
    "机器学习模型的量化可以减少内存占用并提升推理速度，但可能带来精度下降。",
    "Un chat noir dort paisiblement sur le canapé près de la fenêtre ensoleillée.",
    "El tren llegará a la estación central a las ocho y media de la mañana.",
    "Der schnelle braune Fuchs springt über den faulen Hund am Flussufer.",
    "Il était une fois un petit prince qui vivait sur une planète lointaine.",
    "A concise guide to home composting: choose a dry shady spot, mix greens and browns, turn regularly, and keep it moist like a wrung-out sponge.",
    "In quantum mechanics, superposition describes a system being in a combination of states until measured.",
    "The customer reported that the package arrived damaged, so we offered a replacement and a full refund.",
    "Please summarize the following article in three bullet points, preserving the main conclusions and key numbers.",
    "Translate the sentence 'The library opens at nine' into German, French, and Japanese.",
    "In the year 2025, global renewable energy capacity grew by nearly thirty percent according to the report.",
    "Photosynthesis converts carbon dioxide and water into glucose and oxygen using sunlight, water, and chlorophyll.",
    "El rápido zorro marrón salta sobre el perro perezoso bajo el sol de la mañana.",
    "这是一个用于验证量化精度的测试句子，包含数字 12345 和标点符号：你好，世界！",
    "The repository has three branches: main, develop, and feature/quantization; please open a pull request against main.",
    "A storm warning has been issued for coastal areas, with heavy rain and strong winds expected overnight.",
    "Using a local embedding model keeps sensitive documents on the device and avoids network latency.",
    "task: classification | text: The food was delicious and the service was excellent.",
    "title: Release notes | text: Version 2.4 adds faster cold start, native caching, and improved accuracy.",
    "List five practical ways to reduce energy consumption in a small apartment during winter.",
    "The algorithm processes each token independently, projects it into a lower-dimensional space, and normalizes the result.",
    "A very long passage about software engineering practices: write small tests, keep functions focused, review changes carefully, measure before optimizing, document decisions, and prefer simple designs that are easy to maintain over time.",
    "When reading a technical specification, identify the actors, inputs, outputs, constraints, failure modes, and acceptance criteria before starting implementation.",
    "The lighthouse keeper climbed the spiral staircase every evening, trimmed the lamp, and watched the horizon for ships returning to harbor.",
    "Healthy sleep habits include a regular schedule, limited screen time before bed, a cool dark room, and avoiding caffeine late in the day.",
    "A compact introduction to linear algebra covers vectors, matrices, determinants, eigenvalues, and orthogonal projections.",
    "The annual report notes that operating costs declined while research spending increased, leading to a modest improvement in margin.",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fp16_up(raw: float) -> int:
    half = torch.tensor(raw, dtype=torch.float32).half()
    half_bits = int(half.view(torch.int16).item()) & 0xffff
    if float(half) < raw:
        half_bits = (half_bits + 1) & 0xffff
    return half_bits


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--header-out", default="src/gemma_w8a8_calibration.h")
    p.add_argument("--json-out", default="tools/t30a_reference/reference_calibration.json")
    args = p.parse_args()
    model_dir = Path(args.model_dir)
    weight_sha = sha256_file(model_dir / "model.safetensors")
    if weight_sha != EXPECTED_MODEL_SHA256:
        raise SystemExit(f"unexpected model.safetensors sha256 {weight_sha}")
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModel.from_pretrained(str(model_dir), dtype=torch.float32, local_files_only=True)
    model.eval()
    base = model.language_model if hasattr(model, "language_model") else model
    layers = base.layers
    names = {}
    key_for = {}
    for i, layer in enumerate(layers):
        for attr in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            names[f"L{i}.{attr}"] = getattr(layer.self_attn, attr)
        for attr in ["gate_proj", "up_proj", "down_proj"]:
            names[f"L{i}.{attr}"] = getattr(layer.mlp, attr)
        names[f"L{i}.ple_gate"] = layer.ple_block.per_layer_input_gate
        names[f"L{i}.ple_proj"] = layer.ple_block.per_layer_input_gate  # placeholder overwritten below
    # rebuild exact module map
    names = {}
    for i, layer in enumerate(layers):
        for attr in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            names[f"L{i}.{attr}"] = getattr(layer.self_attn, attr)
        for attr in ["gate_proj", "up_proj", "down_proj"]:
            names[f"L{i}.{attr}"] = getattr(layer.mlp, attr)
        names[f"L{i}.ple_gate"] = layer.ple_block.per_layer_input_gate
        names[f"L{i}.ple_proj"] = layer.ple_block.per_layer_projection
    names["ple_model"] = base.ple.per_layer_model_projection
    names["embed_proj"] = base.embedding_projection
    for i, layer in enumerate(layers):
        for a in ["q_proj", "k_proj", "v_proj"]:
            key_for[f"L{i}.{a}"] = f"L{i}.h"
        key_for[f"L{i}.o_proj"] = f"L{i}.att"
        for a in ["gate_proj", "up_proj"]:
            key_for[f"L{i}.{a}"] = f"L{i}.h2"
        key_for[f"L{i}.down_proj"] = f"L{i}.gated"
        key_for[f"L{i}.ple_gate"] = f"L{i}.x2"
        key_for[f"L{i}.ple_proj"] = f"L{i}.gte"
    key_for["ple_model"] = "x0"
    key_for["embed_proj"] = "pooled"

    stats = {}
    handles = []

    def rec(key, t):
        a = t.detach().abs().reshape(-1, t.shape[-1])
        chmax = a.max(dim=0).values.float().cpu()
        st = stats.get(key)
        if st is None:
            stats[key] = {"chmax": chmax, "count": 1, "max": float(chmax.max())}
        else:
            st["chmax"] = torch.maximum(st["chmax"], chmax)
            st["count"] += 1
            st["max"] = float(st["chmax"].max())

    for nm, mod in names.items():
        key = key_for[nm]
        def make_pre(key):
            def pre(m, inp):
                x = inp[0]
                if key == "pooled":
                    x = x.mean(dim=1, keepdim=True)
                rec(key, x)
            return pre
        handles.append(mod.register_forward_pre_hook(make_pre(key)))

    sample_ids = []
    dropped = []
    for text in CALIBRATION_CORPUS:
        ids = [tok.bos_token_id] + tok(text, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        if len(ids) <= 64:
            sample_ids.append(ids)
        else:
            dropped.append({"text_sha256": hashlib.sha256(text.encode()).hexdigest(), "tokens": len(ids)})
    t0 = time.time()
    with torch.no_grad():
        for ids in sample_ids:
            base(input_ids=torch.tensor([ids], dtype=torch.long))
    for h in handles:
        h.remove()

    key_order = ["x0", "pooled"]
    for i in range(24):
        for suffix in ["h", "att", "h2", "gated", "x2", "gte"]:
            key_order.append(f"L{i}.{suffix}")
    assert set(key_order) == set(stats.keys()), (len(key_order), len(stats), set(key_order) ^ set(stats.keys()))

    tables = []
    audit = {}
    scale_bytes_all = bytearray()
    total_channels = 0
    zero_channels = 0
    for key in key_order:
        st = stats[key]
        chmax = st["chmax"]
        width = int(chmax.numel())
        margin = POOLED_MARGIN if key == "pooled" else MARGIN
        bits = []
        for v in chmax.tolist():
            if v <= 0.0:
                zero_channels += 1
                b = fp16_up((1.0e-6) / 127.0)
            else:
                b = fp16_up((v * margin) / 127.0)
                if (b & 0x7c00) == 0x7c00 or b == 0:
                    raise SystemExit(f"invalid fp16 scale for {key}")
            bits.append(b)
        raw = b"".join(int(b).to_bytes(2, "little") for b in bits)
        scale_bytes_all += raw
        tables.append((key, width, bits))
        audit[key] = {
            "width": width,
            "margin": margin,
            "calibration_max_abs": max(float(v) for v in chmax.tolist()),
            "min_scale": min(float(torch.tensor(b, dtype=torch.int16).view(torch.float16)) for b in bits),
            "max_scale": max(float(torch.tensor(b, dtype=torch.int16).view(torch.float16)) for b in bits),
            "scale_bits_sha256": hashlib.sha256(raw).hexdigest(),
        }
        total_channels += width
    corpus_text = json.dumps(CALIBRATION_CORPUS, ensure_ascii=False, separators=(",", ":"))
    corpus_sha = hashlib.sha256(corpus_text.encode("utf-8")).hexdigest()
    scale_sha = hashlib.sha256(bytes(scale_bytes_all)).hexdigest()

    # C++ header
    lines = []
    lines.append("#pragma once")
    lines.append("")
    lines.append("// GENERATED by tools/t30a_reference/calibrate_w8a8.py -- do not hand edit.")
    lines.append("// T30a Core ML W8A8 static per-input-channel symmetric int8 activation")
    lines.append("// calibration for EmbeddingGemma 2: official PyTorch FP32 forward over the")
    lines.append("// fixed calibration corpus below, per-channel max-abs * margin / 127, rounded")
    lines.append("// upward to the next finite fp16 value. Runtime has zero Python dependency.")
    lines.append("")
    lines.append("#include <cstddef>")
    lines.append("#include <cstdint>")
    lines.append("")
    lines.append("namespace ghostane {")
    lines.append("")
    lines.append("struct GemmaW8A8ScaleVector {")
    lines.append("  const std::uint16_t *bits;")
    lines.append("  std::size_t width;")
    lines.append("};")
    lines.append("")
    lines.append(f'inline constexpr const char *kGemmaW8A8CalibrationId = "{CALIBRATION_ID}";')
    lines.append(f"inline constexpr std::size_t kGemmaW8A8CalibrationSampleCount = {len(sample_ids)};")
    lines.append(f"inline constexpr double kGemmaW8A8CalibrationMargin = {MARGIN};")
    lines.append(f"inline constexpr double kGemmaW8A8PooledMargin = {POOLED_MARGIN};")
    lines.append(f'inline constexpr const char *kGemmaW8A8CalibrationCorpusSha256 = "{corpus_sha}";')
    lines.append(f'inline constexpr const char *kGemmaW8A8CalibrationScaleSha256 = "{scale_sha}";')
    lines.append(f"inline constexpr std::size_t kGemmaW8A8CalibrationChannelCount = {total_channels};")
    lines.append("")
    array_name = {}
    for key, width, bits in tables:
        name = "kGemmaW8A8" + key.replace(".", "") + "Scales"
        array_name[key] = name
        lines.append(f"inline constexpr std::uint16_t {name}[{width}] = {{")
        for i in range(0, width, 16):
            chunk = bits[i:i + 16]
            lines.append("    " + ", ".join(f"0x{b:04x}u" for b in chunk) + ",")
        lines.append("};")
        lines.append("")
    lines.append("inline constexpr GemmaW8A8ScaleVector kGemmaW8A8X0Scales = {")
    lines.append(f"    {array_name['x0']}, {audit['x0']['width']}}};")
    lines.append("inline constexpr GemmaW8A8ScaleVector kGemmaW8A8PooledScales = {")
    lines.append(f"    {array_name['pooled']}, {audit['pooled']['width']}}};")
    lines.append("")
    lines.append("struct GemmaW8A8LayerScaleSet {")
    lines.append("  GemmaW8A8ScaleVector h;")
    lines.append("  GemmaW8A8ScaleVector att;")
    lines.append("  GemmaW8A8ScaleVector h2;")
    lines.append("  GemmaW8A8ScaleVector gated;")
    lines.append("  GemmaW8A8ScaleVector x2;")
    lines.append("  GemmaW8A8ScaleVector gte;")
    lines.append("};")
    lines.append("")
    lines.append(f"inline constexpr GemmaW8A8LayerScaleSet kGemmaW8A8LayerScales[{len(layers)}] = {{")
    for i in range(len(layers)):
        parts = []
        for suffix in ["h", "att", "h2", "gated", "x2", "gte"]:
            key = f"L{i}.{suffix}"
            parts.append("{" + array_name[key] + ", " + str(audit[key]["width"]) + "}")
        lines.append("    {" + ", ".join(parts) + "},")
    lines.append("};")
    lines.append("")
    lines.append("}  // namespace ghostane")
    lines.append("")
    Path(args.header_out).write_text("\n".join(lines), encoding="utf-8")

    record = {
        "format": "ghostane-t30a-w8a8-calibration/1",
        "calibration_id": CALIBRATION_ID,
        "model_dir": str(model_dir),
        "input_hashes": {
            "model.safetensors": weight_sha,
            "config.json": sha256_file(model_dir / "config.json"),
            "tokenizer.json": sha256_file(model_dir / "tokenizer.json"),
        },
        "reference": {
            "profile": "official-pytorch-fp32-cpu",
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "precision": "FP32 compute over official BF16 checkpoint weights",
            "forward": "EmbeddingGemma2TextModel with bos/eos wrapped raw text token ids, no padding",
        },
        "scheme": {
            "activation": "signed int8 symmetric linear quantize/dequantize, zero_point 0",
            "granularity": "per-input-channel (last activation axis)",
            "scale": "fp16 round-nearest then round upward to next fp16 of max_abs*margin/127",
            "default_margin": MARGIN,
            "pooled_margin": POOLED_MARGIN,
            "zero_channel_scale": "fp16_up(1e-6/127)",
            "quantized_tensors": len(key_order),
            "covered_weight_linear_ops": 24 * 10 + 1,
            "quantize_dequantize_pairs": len(key_order),
            "calibrated_channels": total_channels,
            "zero_channels": zero_channels,
            "scale_bytes": len(scale_bytes_all),
        },
        "corpus": {
            "sha256": corpus_sha,
            "total_texts": len(CALIBRATION_CORPUS),
            "used_texts": len(sample_ids),
            "dropped_over_64_tokens": dropped,
            "note": "Padding rows beyond each text's token count are zeros in the native 64-token bucket and masked out; calibration records real-token activations.",
        },
        "scale_bits_sha256": scale_sha,
        "header_sha256": hashlib.sha256(Path(args.header_out).read_bytes()).hexdigest(),
        "activations": audit,
    }
    Path(args.json_out).write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.header_out} ({total_channels} channels, scales sha256 {scale_sha})")
    print(f"wrote {args.json_out} (samples={len(sample_ids)} dropped={len(dropped)} zero_channels={zero_channels})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
