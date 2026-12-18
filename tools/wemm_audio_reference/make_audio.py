#!/usr/bin/env python3
"""Deterministic 16 kHz mono PCM16 WAV fixtures for T41 WeMM audio.

External acceptance tooling only. The native engine never imports Python.
Every synthetic signal is a closed-form function of the sample index so the
fixture bytes (and the official references derived from them) are
reproducible. speech.wav is a static real-speech fixture copied from the
repository's existing T36 fixture tools/gemma_audio_reference/audio/speech.wav.
"""
from __future__ import annotations
import array, hashlib, json, math, sys, wave
from pathlib import Path

SR = 16000


def synth(seconds: float, kind: str) -> list[int]:
    n = int(round(seconds * SR))
    out = []
    for i in range(n):
        t = i / SR
        if kind == "tone440":
            v = 0.20 * math.sin(2.0 * math.pi * 440.0 * t)
        elif kind == "chord":
            v = (0.12 * math.sin(2.0 * math.pi * 440.0 * t) +
                 0.07 * math.sin(2.0 * math.pi * 1000.0 * t + 0.3) +
                 0.05 * math.sin(2.0 * math.pi * 2500.0 * t + 0.7))
        elif kind == "boundary":
            # Slowly sweeping two-component tone whose envelope marks every
            # second, so crossing the 5 s grouping boundary changes content.
            sweep = 440.0 + 160.0 * math.sin(2.0 * math.pi * 0.2 * t)
            phase = 2.0 * math.pi * (440.0 * t - (160.0 / (2.0 * math.pi * 0.2)) *
                                     (math.cos(2.0 * math.pi * 0.2 * t) - 1.0))
            del sweep
            env = 0.10 + 0.08 * math.sin(2.0 * math.pi * 0.5 * t) ** 2
            v = env * math.sin(phase) + 0.05 * math.sin(2.0 * math.pi * 1320.0 * t)
        else:
            raise ValueError(kind)
        v = max(-1.0, min(1.0, v))
        out.append(int(round(v * 32767.0)))
    return out


def write_wav(path: Path, samples: list[int]) -> None:
    data = array.array("h", samples)
    if sys.byteorder != "little":
        data.byteswap()
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1); f.setsampwidth(2); f.setframerate(SR)
        f.writeframes(data.tobytes())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


FIXTURES = [
    ("tone440_0.8s.wav", 0.8, "tone440"),
    ("chord_1.6s.wav", 1.6, "chord"),
    ("boundary_5.0s.wav", 5.0, "boundary"),
    ("boundary_5.2s.wav", 5.2, "boundary"),
    ("boundary_10.2s.wav", 10.2, "boundary"),
    ("long_30.2s.wav", 30.2, "boundary"),
]


def main() -> int:
    out_dir = Path(__file__).resolve().parent / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, seconds, kind in FIXTURES:
        samples = synth(seconds, kind)
        write_wav(out_dir / name, samples)
        print(f"{name}: samples={len(samples)} sha256={sha256(out_dir / name)}")
    speech = out_dir / "speech.wav"
    if not speech.is_file():
        src = Path(__file__).resolve().parents[1] / "gemma_audio_reference" / "audio" / "speech.wav"
        speech.write_bytes(src.read_bytes())
        print(f"speech.wav: copied from {src}")
    with wave.open(str(speech), "rb") as f:
        print(f"speech.wav: samples={f.getnframes()} sha256={sha256(speech)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
