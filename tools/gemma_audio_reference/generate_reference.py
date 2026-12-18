#!/usr/bin/env python3
"""Generate official FP32 PyTorch audio reference vectors for T36.

The engine runtime is native C++/Objective-C++ with zero Python dependency.
This external acceptance script runs google/embeddinggemma-2 FP32 on CPU via
AutoProcessor + AutoModel and records deterministic real-audio references.
"""
import argparse, hashlib, json, os, platform, time
from pathlib import Path
import numpy as np
import soundfile as sf

EXPECTED_MODEL_ID = "google/embeddinggemma-2"
EXPECTED_REVISION = "f9972ac22e696a105c482202646979e33e4b5a1e"
EXPECTED_FILES = {
    "model.safetensors": (1488915288, "197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79"),
    "tokenizer.json": (32170510, "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4"),
    "config.json": (4455, "b8f1e9931b57fbc054acdb445c41765d55b0074c58d145fa82839941ad1b5bb3"),
    "tokenizer_config.json": (1599, "17bd5d6e9364ca49a534e1502076593317c298d4a663623091ed45388f004874"),
}
CASES = [
    ("audio-tone440-only", "tone440_0.8s.wav", None),
    ("audio-chirp-only", "chirp_0.5s.wav", None),
    ("audio-tone1k-text", "tone1k_1.6s.wav", "a steady pure tone of one kilohertz"),
    ("audio-speech-only", "speech.wav", None),
    ("audio-speech-text", "speech.wav", "a spoken sentence about a quick brown fox"),
    ("audio-speech-explicit-placeholder", "speech.wav", "The spoken sentence: <|audio|> is a clear voice sample."),
]
AUDIO_PLACEHOLDER = "<|audio|>"

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def verify_sources(model_dir: Path) -> dict:
    source = {}
    for name, (size, sha) in EXPECTED_FILES.items():
        path = model_dir / name
        if not path.is_file(): raise SystemExit(f"missing official model file: {path}")
        actual_size, actual_sha = path.stat().st_size, sha256_file(path)
        if (actual_size, actual_sha) != (size, sha):
            raise SystemExit(f"official model hash/size mismatch for {name}: {actual_size} {actual_sha}")
        source[name] = {"size": actual_size, "sha256": actual_sha}
    return source

def prompt_for(text: str) -> str:
    if text is None or text.strip() == "":
        return AUDIO_PLACEHOLDER
    if AUDIO_PLACEHOLDER in text:
        if text.count(AUDIO_PLACEHOLDER) != 1:
            raise SystemExit(f"expected one audio placeholder: {text!r}")
        return text
    return text + " " + AUDIO_PLACEHOLDER

def main() -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True, help="Read-only official google/embeddinggemma-2 weights dir")
    ap.add_argument("--processor-dir", required=True, help="Read-only dir with official processor/preprocessor config JSONs")
    ap.add_argument("--audio-dir", default=str(here / "audio"))
    ap.add_argument("--out-dir", default=str(here / "references" / "google-embeddinggemma-2"))
    args = ap.parse_args()
    model_dir, processor_dir, audio_dir = map(lambda p: Path(p).resolve(), (args.model_dir, args.processor_dir, args.audio_dir))
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    source = verify_sources(model_dir)
    os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch, transformers
    from transformers import AutoModel, AutoProcessor
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    processor = AutoProcessor.from_pretrained(str(processor_dir), local_files_only=True)
    model = AutoModel.from_pretrained(str(model_dir), dtype=torch.float32, local_files_only=True)
    model.eval()
    cases = []
    for case_id, audio_rel, text in CASES:
        audio_path = audio_dir / audio_rel
        wave, sr = sf.read(str(audio_path), dtype="float32")
        if sr != 16000 or wave.ndim != 1:
            raise SystemExit(f"audio fixture must be mono 16 kHz: {audio_path} sr={sr} shape={wave.shape}")
        prompt = prompt_for(text)
        inputs = processor(text=prompt, audio=wave, sampling_rate=sr, return_tensors="pt")
        input_features = inputs["input_features"]
        mask = inputs["input_features_mask"]
        # Save raw official log-mel frames for native preprocessing comparison.
        mel_path = out_dir / f"{case_id}.mel.f32"
        np.asarray(input_features[0].numpy(), dtype="<f4").tofile(mel_path)
        started = time.perf_counter()
        with torch.no_grad():
            output = model(**inputs)
            hidden = output.last_hidden_state.float()
            attention = inputs["attention_mask"][0].bool()
            pooled = hidden[0][attention].mean(dim=0)
            emb = (pooled / torch.linalg.vector_norm(pooled)).detach().cpu().numpy().astype(np.float32)
            audio_mask = inputs["input_features_mask"][0].bool()
            tower = model.audio_tower(input_features, mask, return_dict=True)
            projected = model.embed_audio(inputs_embeds=tower.last_hidden_state)[0].detach().float().cpu().numpy()
            valid_tokens = int(tower.attention_mask.sum().item())
            soft = projected[:valid_tokens].astype(np.float32)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        tokens_path = None
        if case_id == "audio-tone440-only":
            tokens_path = out_dir / f"{case_id}.audio_tokens.f32"
            np.asarray(soft, dtype="<f4").tofile(tokens_path)
        tok = inputs["input_ids"][0].tolist()
        cases.append({
            "id": case_id,
            "audio_file": audio_rel,
            "audio_sha256": sha256_file(audio_path),
            "audio_samples": int(len(wave)),
            "audio_duration_s": round(len(wave) / sr, 6),
            "text": text,
            "prompt": prompt,
            "token_ids": tok,
            "token_count": len(tok),
            "mel_frames": int(input_features.shape[1]),
            "mel_sha256": sha256_file(mel_path),
            "audio_soft_tokens": valid_tokens,
            "audio_embedding_norm": float(np.linalg.norm(soft, axis=1).mean()),
            "embedding": [float(v) for v in emb],
            "embedding_norm": float(np.linalg.norm(emb)),
            "reference_ms": elapsed_ms,
        })
        if tokens_path is not None:
            cases[-1]["audio_tokens_file"] = tokens_path.name
            cases[-1]["audio_tokens_sha256"] = sha256_file(tokens_path)
        print(f"{case_id}: {len(wave)} samples {len(wave)/sr:.3f}s frames={input_features.shape[1]} soft={valid_tokens} tokens={len(tok)} ref_ms={elapsed_ms}")
    audio_manifest = []
    for p in sorted(audio_dir.glob("*.wav")):
        data, sr = sf.read(str(p), dtype="float32"); audio_manifest.append({"file": p.name, "bytes": p.stat().st_size, "sha256": sha256_file(p), "samples": int(len(data)), "sample_rate": sr, "subtype": "PCM_16"})
    doc = {
        "format": "gemma-audio-reference/1",
        "model": {"id": EXPECTED_MODEL_ID, "revision": EXPECTED_REVISION, "license": "Apache-2.0"},
        "input_hashes": source,
        "audio_fixtures": audio_manifest,
        "reference": {
            "profile": "official-pytorch-fp32-cpu",
            "precision": "FP32 compute over official BF16 checkpoint weights",
            "torch": torch.__version__, "transformers": transformers.__version__, "device": "cpu",
            "preprocessing": "Gemma4AudioFeatureExtractor: 16 kHz mono, frame_length=320, hop=160, periodic Hann, semicausal pad 160, rfft n=512 magnitude, 128 HTK mel filters 0-8000 Hz, log(mel+1e-3), no preemphasis/dither, scale=1.0",
            "sequence": "processor expands <|audio|> to <|audio> + ceil(mel_frames/4) audio soft tokens + <audio|> with BOS/EOS",
            "audio_tower": "Gemma4AudioModel (12 layers, hidden 1024, 8 heads, head_dim 128, chunk 12 local attention with 12-token left context, subsample conv 128/32, output_proj 1536) + embed_audio RMSNorm/projection to 512",
            "pooling": "mean over all real evaluated rows of last_hidden_state", "normalization": "L2", "dimensions": 768, "cosine_min": 0.999,
        },
        "cases": cases,
    }
    cases_path = out_dir / "audio_cases.json"
    cases_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {"format": "gemma-audio-reference-manifest/1", "generator": "tools/gemma_audio_reference/generate_reference.py", "model": doc["model"], "input_hashes": source, "audio_fixtures": audio_manifest, "reference": doc["reference"], "cases": [{k: c[k] for k in ("id","audio_file","audio_sha256","audio_samples","audio_duration_s","mel_frames","mel_sha256","audio_soft_tokens","token_count")} for c in cases], "cases_json": {"sha256": sha256_file(cases_path), "size": cases_path.stat().st_size}, "host": {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version()}}
    (out_dir / "audio_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {cases_path} ({len(cases)} cases, sha256 {manifest['cases_json']['sha256']})")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
