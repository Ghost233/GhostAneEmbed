#!/usr/bin/env python3
"""Generate deterministic T43a WeMM joint video-audio fixtures (external only).

The native engine never runs Python or ffmpeg; these checked-in inputs are
read-only fixtures for the external official reference and black-box tests.
Audio is synthetic, finite and deterministic; no network or model is used.
"""
from __future__ import annotations
import math, subprocess, tempfile, wave
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent / "videos"


def frame(index: int, width: int, height: int) -> np.ndarray:
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    r = 127.5 + 110.0 * np.sin(2 * math.pi * (x / max(1, width) + 0.071 * index))
    g = 127.5 + 110.0 * np.sin(2 * math.pi * (y / max(1, height) + 0.113 * index + 0.2))
    b = 127.5 + 110.0 * np.sin(2 * math.pi * ((x + y) / max(1, width + height) + 0.057 * index + 0.4))
    img = np.stack([r, g, b], axis=-1)
    cx = int((index * 7 + 5) % max(1, width))
    cy = int((index * 11 + 3) % max(1, height))
    x0, x1 = max(0, cx - 3), min(width, cx + 4)
    y0, y1 = max(0, cy - 3), min(height, cy + 4)
    img[y0:y1, x0:x1, :] = 250.0 if (index % 2 == 0) else 5.0
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def tone(duration: float, rate: int, left: bool) -> np.ndarray:
    t = np.arange(int(round(duration * rate)), dtype=np.float64) / rate
    base = 440.0 if left else 660.0
    w = (0.32 * np.sin(2 * math.pi * base * t)
         + 0.20 * np.sin(2 * math.pi * (1.5 * base) * t + 0.3)
         + 0.12 * np.sin(2 * math.pi * (2.0 * base) * t + 0.7))
    # Chirp and slow amplitude envelope make ordering/timing audible to the tower.
    phase = 2 * math.pi * (180.0 * t + 25.0 * t * t)
    w += 0.18 * np.sin(phase)
    env = 0.55 + 0.35 * np.sin(2 * math.pi * 0.75 * t + 0.2)
    fade = np.minimum(1.0, np.minimum(t / 0.02, (duration - t) / 0.02))
    return np.clip(w * env * np.maximum(0.0, fade), -0.95, 0.95)


def write_wav(path: Path, samples: np.ndarray, rate: int, channels: int) -> None:
    assert samples.ndim == 2 and samples.shape[1] == channels
    pcm = np.clip(np.rint(samples * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels); w.setsampwidth(2); w.setframerate(rate)
        w.writeframes(pcm.tobytes())


def encode(name: str, width: int, height: int, fps: int, frames: int, codec: str,
           audio: str, audio_rate: int = 0, audio_channels: int = 1, seconds: float = 0.0) -> None:
    out = OUT / name
    with tempfile.TemporaryDirectory(prefix="wemm-t43a-make-") as td:
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-"]
        wav_path = None
        if audio != "none":
            wav_path = Path(td) / "audio.wav"
            L = tone(seconds, audio_rate, True)
            if audio_channels == 1:
                write_wav(wav_path, L[:, None], audio_rate, 1)
            else:
                R = tone(seconds, audio_rate, False)
                write_wav(wav_path, np.stack([L, R], axis=1), audio_rate, 2)
            cmd += ["-i", str(wav_path)]
        if codec == "h264":
            cmd += ["-pix_fmt", "yuv444p", "-c:v", "libx264", "-preset", "veryfast", "-qp", "0",
                    "-profile:v", "high444", "-r", str(fps)]
        elif codec == "prores":
            cmd += ["-pix_fmt", "yuva444p10le", "-c:v", "prores_ks", "-profile:v", "4",
                    "-vendor", "apl0", "-r", str(fps)]
        else:
            raise ValueError(codec)
        if audio == "pcm":
            cmd += ["-c:a", "pcm_s16le", "-ar", str(audio_rate), "-ac", str(audio_channels), "-shortest"]
        elif audio == "aac":
            cmd += ["-c:a", "aac", "-b:a", "96k", "-ar", str(audio_rate), "-ac", str(audio_channels), "-shortest"]
        elif audio != "none":
            raise ValueError(audio)
        cmd += ["-movflags", "+faststart", str(out)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for i in range(frames):
            proc.stdin.write(frame(i, width, height).tobytes())
        proc.stdin.close()
        if proc.wait() != 0:
            raise SystemExit(f"ffmpeg failed for {name}")
    print(f"{name}: {width}x{height} {fps} fps {frames} frames audio={audio} {out.stat().st_size} bytes")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    # 2 s: 10 frames @ 5 fps, joint samples 2 frames -> one temporal block, 150 audio pads in it.
    encode("video_motion_tone_2s.mov", 64, 64, 5, 10, "h264", "pcm", 16000, 1, 2.0)
    # 4 s: 32 frames @ 8 fps, joint samples 4 frames -> two temporal blocks [10,140] pads.
    # AAC 44.1 kHz stereo exercises native AudioToolbox decode/downmix/resample.
    encode("video_chord_gradient_4s.mp4", 64, 64, 8, 32, "h264", "aac", 44100, 2, 4.0)
    # 3 s: 90 frames @ 30 fps, joint samples 3 frames (odd -> padded 4); 96x64 -> 128x64.
    encode("video_resize_odd_3s.mov", 96, 64, 30, 90, "prores", "pcm", 16000, 1, 3.0)
    # 66 s: 66 frames @ 1 fps -> joint fps=64/66, frames=64, grid_t=32; 66 s -> 3 audio chunks.
    encode("video_long_66f_64x64.mp4", 64, 64, 1, 66, "h264", "aac", 16000, 1, 66.0)
    # Audio-less companion for use_audio_in_video=true rejection and visual-only boundary.
    encode("video_no_audio_2s.mp4", 64, 64, 5, 10, "h264", "none", 0, 1, 0.0)
    # Audio-only container: no video track.
    audio = OUT / "audio_only_2s.m4a"
    with tempfile.TemporaryDirectory(prefix="wemm-t43a-make-") as td:
        wav_path = Path(td) / "audio.wav"
        write_wav(wav_path, tone(2.0, 16000, True)[:, None], 16000, 1)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_path),
                        "-c:a", "aac", "-b:a", "64k", str(audio)], check=True)
    print(f"audio_only_2s.m4a: {audio.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
