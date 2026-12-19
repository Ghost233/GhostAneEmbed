#!/usr/bin/env python3
"""Generate deterministic T42 WeMM video fixtures (external tooling only).

The native engine never runs Python or ffmpeg; these small synthetic clips are
checked-in read-only inputs for official references and acceptance tests.
No clip contains an audio track (T42 is the audio-less video path; the audio
track toggle is T43a). The audio-only container is deliberately not a video
resource for the no-video rejection case.
"""
from __future__ import annotations
import math, subprocess, sys
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent / "videos"


def frame(index: int, width: int, height: int) -> np.ndarray:
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    # Smooth moving colour fields make cross-decoder RGB rounding small while
    # every frame is visibly distinct and temporal order is unambiguous.
    r = 127.5 + 110.0 * np.sin(2 * math.pi * (x / max(1, width) + 0.071 * index))
    g = 127.5 + 110.0 * np.sin(2 * math.pi * (y / max(1, height) + 0.113 * index + 0.2))
    b = 127.5 + 110.0 * np.sin(2 * math.pi * ((x + y) / max(1, width + height) + 0.057 * index + 0.4))
    img = np.stack([r, g, b], axis=-1)
    # High-contrast moving marker: position and colour identify frame order.
    cx = int((index * 7 + 5) % max(1, width))
    cy = int((index * 11 + 3) % max(1, height))
    x0, x1 = max(0, cx - 3), min(width, cx + 4)
    y0, y1 = max(0, cy - 3), min(height, cy + 4)
    img[y0:y1, x0:x1, :] = 250.0 if (index % 2 == 0) else 5.0
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def encode(name: str, width: int, height: int, fps: int, frames: int, codec: str) -> None:
    out = OUT / name
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
           "-an"]
    if codec == "h264":
        cmd += ["-pix_fmt", "yuv444p", "-c:v", "libx264", "-preset", "veryfast", "-qp", "0",
                "-profile:v", "high444", "-movflags", "+faststart", str(out)]
    elif codec == "prores":
        cmd += ["-pix_fmt", "yuva444p10le", "-c:v", "prores_ks", "-profile:v", "4",
                "-vendor", "apl0", "-movflags", "+faststart", str(out)]
    else:
        raise ValueError(codec)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(frames):
        proc.stdin.write(frame(i, width, height).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit(f"ffmpeg failed for {name}")
    print(f"{name}: {width}x{height} {fps} fps {frames} frames {out.stat().st_size} bytes")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    # 41 frames @ 5 fps -> sampled [0,5,...,40] (9 frames), grid_t=5, grid 4x4.
    encode("video_gradient_41f_64x64.mp4", 64, 64, 5, 41, "h264")
    # 63 frames @ 30 fps -> sampled [0,30,60] (3 frames, odd), resize 96x64 -> 128x64, grid_t=2 grid 4x8.
    encode("video_resize_3f_96x64.mov", 96, 64, 30, 63, "prores")
    # 48 frames @ 24 fps -> sampled [0,24] (2 frames), grid_t=1 grid 4x4.
    encode("video_short_2f_64x64.mp4", 64, 64, 24, 48, "h264")
    # 150 frames @ 2 fps -> 75 initial samples > max_frames=64 -> uniform 64 frames, grid_t=32 grid 4x4.
    encode("video_overflow_64f_64x64.mp4", 64, 64, 2, 150, "h264")
    # Audio-only container: no video track, used for explicit no-video rejection.
    audio = OUT / "audio_only_2s.m4a"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    "sine=frequency=440:duration=2", "-c:a", "aac", "-b:a", "64k", str(audio)], check=True)
    print(f"audio_only_2s.m4a: {audio.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
