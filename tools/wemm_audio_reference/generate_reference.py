#!/usr/bin/env python3
"""External official PyTorch FP32 reference for T41 WeMM 0.9B audio.

Runs only in an external acceptance venv (torch + transformers==5.11.0 +
numpy + soundfile). The native engine never imports or launches Python.
Every sample is preprocessed by the checkpoint's own official WeMM processor
(WhisperFeatureExtractor + audio grouping/timestamp template) and the
reference forward is FP32 CPU over the read-only BF16 checkpoint.
"""
from __future__ import annotations
import argparse, hashlib, io, json, platform, re, time, wave, zipfile
from pathlib import Path
import numpy as np

CASES = [
    {"id": "audio-tone-short-only", "audio": "tone440_0.8s.wav",
     "http_input": {"audio": "tone440_0.8s.wav"}, "mode": "audio-only-short-single-group"},
    {"id": "audio-speech-only", "audio": "speech.wav",
     "http_input": {"audio": "speech.wav"}, "mode": "audio-only-real-speech"},
    {"id": "audio-text-then-appended", "audio": "chord_1.6s.wav",
     "http_input": {"audio": "chord_1.6s.wav", "text": "a two-note synthetic chord"},
     "mode": "joint-text-first-audio-appended"},
    {"id": "audio-array-first-then-text", "audio": "speech.wav",
     "http_input": [{"audio": "speech.wav"}, {"text": "a short spoken passage"}],
     "mode": "joint-audio-first-array"},
    {"id": "audio-explicit-middle", "audio": "tone440_0.8s.wav",
     "http_input": {"text": "before the tone <|audio|> after the tone", "audio": "tone440_0.8s.wav"},
     "mode": "joint-explicit-placeholder-middle"},
    {"id": "audio-boundary-exact-5s", "audio": "boundary_5.0s.wav",
     "http_input": {"audio": "boundary_5.0s.wav"}, "mode": "group-boundary-exact-5s"},
    {"id": "audio-boundary-5.2s", "audio": "boundary_5.2s.wav",
     "http_input": {"audio": "boundary_5.2s.wav"}, "mode": "group-boundary-split-5.2s"},
    {"id": "audio-boundary-10.2s", "audio": "boundary_10.2s.wav",
     "http_input": {"audio": "boundary_10.2s.wav"}, "mode": "group-boundary-three-groups-10.2s"},
    {"id": "audio-long-30.2s-two-chunks", "audio": "long_30.2s.wav",
     "http_input": {"audio": "long_30.2s.wav"}, "mode": "multi-chunk-30.2s"},
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_npz(path: Path, arrays: dict) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as z:
        for name, arr in arrays.items():
            arr = np.ascontiguousarray(arr, dtype="<f4")
            buf = io.BytesIO(); np.save(buf, arr, allow_pickle=False)
            z.writestr(name + ".npy", buf.getvalue())


def canonical_audio_prompt(parts: list[dict]) -> str:
    """Reproduce embedding_http canonical_audio_prompt for one flat sample."""
    def append_piece(prompt: str, piece: str) -> str:
        if not piece:
            return prompt
        if prompt and prompt[-1] != " ":
            prompt += " "
        return prompt + piece
    explicit = any("text" in p and "<|audio|>" in p.get("text", "") for p in parts)
    prompt = ""
    if explicit:
        for p in parts:
            if "text" in p:
                prompt = append_piece(prompt, p["text"])
        return prompt
    for p in parts:
        if "text" in p:
            prompt = append_piece(prompt, p["text"])
        if "audio" in p:
            prompt = append_piece(prompt, "<|audio|>")
    return prompt


def parse_official_groups(decoded: str):
    start = decoded.index("<|audio_start|>") + len("<|audio_start|>")
    end = decoded.index("<|audio_end|>", start)
    inner = decoded[start:end]
    tokens, timestamps = [], []
    pattern = re.compile(r"<(\d+\.\d) seconds>((?:<\|audio_pad\|>)*)")
    for m in pattern.finditer(inner):
        timestamps.append(float(m.group(1)))
        tokens.append(m.group(0).count("<|audio_pad|>"))
    consumed = "".join(m.group(0) for m in pattern.finditer(inner))
    assert consumed == inner, (consumed[:100], inner[:100])
    return tokens, timestamps


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--audio-dir", default=str(Path(__file__).resolve().parent / "audio"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--case", action="append", default=[])
    ap.add_argument("--stats-only", action="store_true")
    args = ap.parse_args()
    import torch
    from transformers import AutoProcessor, AutoModel
    import transformers
    model_dir = Path(args.model_dir).resolve()
    audio_dir = Path(args.audio_dir).resolve()
    out_dir = Path(args.out_dir).resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True,
                                     dtype=torch.float32, attn_implementation="sdpa").eval()
    model = model.float()
    load_s = time.time() - t0
    param_dtypes = sorted({str(p.dtype) for p in model.model.audio.parameters()})
    assert param_dtypes == ["torch.float32"], param_dtypes
    manifest = {
        "schema": "ghostane-wemm-audio-reference-v1",
        "tool": "tools/wemm_audio_reference/generate_reference.py",
        "model_id": "tencent/WeMM-Embedding-Omni-0.9B",
        "model_dir": str(model_dir),
        "reference_device": "cpu", "reference_dtype": "float32",
        "audio_tower_param_dtypes": param_dtypes,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "python": platform.python_version(), "platform": platform.platform(),
        "processor_class": type(processor).__name__,
        "pooling_normalization": "bf16_prefix",
        "audio_input": {"sampling_rate": 16000, "channels": 1, "chunk_seconds": 30,
                        "mel_bins": 80, "mel_frames_per_chunk": 3000, "n_fft": 400, "hop_length": 160,
                        "window": "hann_periodic", "stft_center": True, "stft_pad_mode": "reflect",
                        "mel_scale": "slaney", "mel_norm": "slaney", "log_mel": "log10 max-8 +4 /4",
                        "tokens_per_chunk": 150, "seconds_per_token": 0.2, "tokens_per_group": 25,
                        "whisper_layers": 12, "qformer_layers": 2, "qformer_query_length": 1,
                        "qformer_window_frames": 10},
        "load_s": load_s,
        "source_files": {name: {"bytes": (model_dir / name).stat().st_size, "sha256": sha256_file(model_dir / name)}
                         for name in ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                                      "preprocessor_config.json", "processor_config.json", "chat_template.jinja",
                                      "processing_wemm_embedding.py", "modeling_qwen3_5.py", "embedding_output.py",
                                      "h5_modeling_whisper.py", "h5_modeling_bert.py"]
                         if (model_dir / name).is_file()},
        "cases": [],
    }
    sel = set(args.case)
    for case in CASES:
        if sel and case["id"] not in sel:
            continue
        audio_path = audio_dir / case["audio"]
        http_input = case["http_input"]
        parts = [http_input] if isinstance(http_input, dict) else http_input
        canonical = canonical_audio_prompt(parts)
        official_text = canonical.replace("<|audio|>", "<audio>")
        sample = {"conversations": [{"from": "human", "value": official_text}],
                  "media": [{"type": "audio", "path": str(audio_path)}]}
        inputs, _trace = processor.prepare(sample, return_trace=True)
        moved = {k: v for k, v in inputs.items() if isinstance(v, torch.Tensor)}
        captured = {}
        def audio_hook(module, args_h, output):
            captured["audio_embeds"] = output.detach().float().cpu().numpy()
        h = model.model.audio.register_forward_hook(audio_hook)
        with torch.inference_mode():
            start = time.time()
            out = model(**moved, dimension=1024)
            fwd_s = time.time() - start
        h.remove()
        final = out.embeddings[0].detach().float().cpu().numpy().astype(np.float32)
        audio_embeds = captured["audio_embeds"].astype(np.float32)
        audio_features = inputs["audio_feature"].detach().float().cpu().numpy().astype(np.float32)
        input_ids = inputs["input_ids"][0].tolist()
        position_ids = inputs["position_ids"][:, 0, :].tolist()
        decoded = processor.tokenizer.decode(input_ids, skip_special_tokens=False)
        group_tokens, group_timestamps = parse_official_groups(decoded)
        with wave.open(str(audio_path), "rb") as w:
            assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2
            samples = w.getnframes()
        chunks = int(audio_features.shape[0]); audio_lengths = inputs["audio_lengths"].tolist()
        # The official processor returns one audio_lengths entry per audio
        # source: chunks * 30 s / 0.2 s = chunks * 150 audio soft tokens.
        assert audio_lengths == [chunks * 150], (chunks, audio_lengths)
        assert audio_features.shape == (chunks, 80, 3000), audio_features.shape
        assert audio_embeds.shape == (chunks, 150, 1024), audio_embeds.shape
        assert sum(group_tokens) == 150 * chunks and len(group_tokens) > 0
        stats = {"finite": bool(np.isfinite(final).all() and np.isfinite(audio_embeds).all() and np.isfinite(audio_features).all()),
                 "final_norm": float(np.linalg.norm(final.astype(np.float64))),
                 "audio_features_min": float(audio_features.min()), "audio_features_max": float(audio_features.max()),
                 "audio_features_mean": float(audio_features.mean()),
                 "audio_embed_norm_min": float(np.linalg.norm(audio_embeds.astype(np.float64), axis=-1).min()),
                 "audio_embed_norm_max": float(np.linalg.norm(audio_embeds.astype(np.float64), axis=-1).max())}
        print(f"{case['id']}: L={len(input_ids)} chunks={chunks} groups={group_tokens} ts={group_timestamps} fwd={fwd_s:.2f}s final_norm={stats['final_norm']:.8f} finite={stats['finite']}", flush=True)
        if not args.stats_only:
            entry = {"id": case["id"], "mode": case["mode"], "audio": case["audio"],
                     "audio_bytes": audio_path.stat().st_size, "audio_sha256": sha256_file(audio_path),
                     "samples": samples, "duration_seconds": samples / 16000.0,
                     "http_input": http_input, "canonical_text": canonical, "official_text": official_text,
                     "audio_chunks": chunks, "audio_lengths": audio_lengths, "audio_tokens": 150 * chunks,
                     "audio_group_tokens": group_tokens, "audio_group_timestamps": group_timestamps,
                     "token_count": len(input_ids), "input_ids": input_ids, "position_ids": position_ids,
                     "vector_file": case["id"] + ".npz", "stats": stats, "reference_forward_s": fwd_s}
            arrays = {"final": final, "audio_embeds": audio_embeds, "audio_features": audio_features,
                      "position_ids": np.asarray(position_ids, dtype=np.float32)}
            npz_path = out_dir / entry["vector_file"]
            write_npz(npz_path, arrays)
            entry["vector_bytes"] = npz_path.stat().st_size
            entry["vector_sha256"] = sha256_file(npz_path)
            manifest["cases"].append(entry)
    if not args.stats_only:
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print("load_s", load_s, "manifest cases", len(manifest["cases"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
