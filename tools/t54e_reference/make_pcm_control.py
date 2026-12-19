#!/usr/bin/env python3
"""Prepare a 16 kHz mono PCM control clip for the AAC 44.1 kHz stereo chord-gradient fixture.

External acceptance tooling only (never invoked by the native engine).
The control keeps the exact same compressed H.264 video stream (stream copy)
and writes the audio as PCM s16le 16 kHz mono. The waveform is the official
PyAV AudioResampler(format=fltp, layout=mono, rate=16000) output of the
original AAC track, quantized to s16le, so both official PyAV and native
AVFoundation/AudioToolbox consume an identical 16 kHz mono PCM track without
any 44.1 kHz -> 16 kHz resampling.

PCM control is ONLY for localizing the original AAC sample; it does not replace
the original AAC acceptance case or its 0.99882220 result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
import wave
from pathlib import Path

import av
import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pyav_mono16k(path: Path) -> np.ndarray:
    pieces = []
    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                pieces.append(out.to_ndarray().reshape(-1).astype(np.float32))
        for out in resampler.resample(None):
            pieces.append(out.to_ndarray().reshape(-1).astype(np.float32))
    return np.concatenate(pieces)


def pyav_video_frame_hashes(path: Path) -> list[str]:
    out = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            arr = frame.to_ndarray(format="rgb24")
            out.append(hashlib.sha256(arr.tobytes()).hexdigest())
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-video", required=True)
    ap.add_argument("--out-video", required=True)
    ap.add_argument("--out-meta", required=True)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    args = ap.parse_args()

    source = Path(args.source_video).resolve()
    out = Path(args.out_video).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    waveform = pyav_mono16k(source)
    src_hashes = pyav_video_frame_hashes(source)
    # s16le quantization matching existing PCM fixtures (make_videos.py)
    pcm16 = np.clip(np.rint(waveform * 32767.0), -32768, 32767).astype("<i2")
    with tempfile.TemporaryDirectory(prefix="t54e-pcm-") as td:
        wav = Path(td) / "chord_pcm16k_mono.wav"
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(pcm16.tobytes())
        # Single audio output: copy the original H.264 stream, encode PCM from the
        # official PyAV-resampled waveform (no AAC track in the output).
        cmd = [
            args.ffmpeg, "-y", "-loglevel", "error",
            "-i", str(source), "-i", str(wav),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "pcm_s16le",
            "-ar", "16000", "-ac", "1", "-shortest", "-movflags", "+faststart",
            str(out),
        ]
        subprocess.run(cmd, check=True)

    ctrl_hashes = pyav_video_frame_hashes(out)
    ctrl_wave = pyav_mono16k(out)
    # AudioToolbox/PyAV should see exact same s16 quantized waveform; compare
    n = min(len(ctrl_wave), len(pcm16))
    q = pcm16[:n].astype(np.float64) / 32768.0
    c = ctrl_wave[:n].astype(np.float64)
    cos = float(np.dot(q, c) / (np.linalg.norm(q) * np.linalg.norm(c)))
    meta = {
        "schema": "ghostane-t54e-pcm-control-fixture-v1",
        "source_video": str(source),
        "source_sha256": sha256_file(source),
        "source_video_frames": len(src_hashes),
        "out_video": str(out),
        "out_sha256": sha256_file(out),
        "out_bytes": out.stat().st_size,
        "video_frames_bit_exact_copy": src_hashes == ctrl_hashes,
        "audio_format": "pcm_s16le 16000 Hz mono",
        "audio_source": "official PyAV AudioResampler(fltp, mono, 16000) of original AAC track, quantized s16le",
        "official_pyav_waveform_samples": int(len(ctrl_wave)),
        "pcm16_samples": int(len(pcm16)),
        "pyav_decoded_pcm_vs_encoded_waveform_cos": cos,
        "pyav_decoded_pcm_vs_encoded_waveform_max_abs": float(np.max(np.abs(c - q))),
    }
    if len(ctrl_wave) != len(pcm16):
        meta["length_mismatch_note"] = f"decoded {len(ctrl_wave)} vs source {len(pcm16)} samples"
    Path(args.out_meta).write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
