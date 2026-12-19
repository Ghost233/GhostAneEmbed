#!/usr/bin/env python3
"""Generate deterministic T54h WeMM-Embedding-2B video fixtures (external tooling only).

The native engine never runs Python or ffmpeg; these small synthetic clips are
checked-in read-only inputs for the external official PyTorch reference and
native acceptance tests. Each visual fixture uses moving smooth color fields
plus a high-contrast moving marker so frame order is unambiguous and cross-
decoder RGB rounding stays small.
"""
from __future__ import annotations
import math, subprocess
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


def encode(name: str, width: int, height: int, fps: int, frames: int, codec: str,
           audio: bool = False) -> None:
    out = OUT / name
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-"]
    if audio:
        duration = frames / float(fps)
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={duration:.6f}"]
    else:
        cmd += ["-an"]
    if codec == "h264":
        cmd += ["-pix_fmt", "yuv444p", "-c:v", "libx264", "-preset", "veryfast", "-qp", "0",
                "-profile:v", "high444", "-bf", "0"]
    elif codec == "prores":
        cmd += ["-pix_fmt", "yuva444p10le", "-c:v", "prores_ks", "-profile:v", "4",
                "-vendor", "apl0", "-bf", "0"]
    else:
        raise ValueError(codec)
    if audio:
        cmd += ["-c:a", "aac", "-b:a", "64k", "-shortest"]
    cmd += ["-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(frames):
        proc.stdin.write(frame(i, width, height).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise SystemExit(f"ffmpeg failed for {name}")
    print(f"{name}: {width}x{height} {fps} fps {frames} frames audio={audio} {out.stat().st_size} bytes", flush=True)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    # 12 frames @ 6 fps -> smart_nframes = 4 sampled frames, grid_t=2; 64x64 -> 384x384 (grid 24x24, 144 merged tokens per temporal block, 288 video tokens).
    encode("video_gradient_12f_64x64.mp4", 64, 64, 6, 12, "h264")
    # Same visual frames plus a 2 s AAC audio track: the visual path must ignore the audio stream.
    encode("video_audio_track_12f_64x64.mp4", 64, 64, 6, 12, "h264", audio=True)
    # 10 frames @ 5 fps ProRes MOV 96x64 -> 4 sampled frames, non-square resize 320x448 (grid 20x28, 140 merged tokens/block, 280 video tokens).
    encode("video_resize_10f_96x64.mov", 96, 64, 5, 10, "prores")
    # 3 frames @ 24 fps -> total < min_frames: max_frames is floored to 2, giving 2 sampled frames, grid_t=1, single temporal pair.
    encode("video_tiny_3f_64x64.mp4", 64, 64, 24, 3, "h264")
    # 96 frames @ 8 fps -> 24 sampled frames (fps=2), grid_t=12, 12*144=1728 video tokens (within the 2048-token bracket).
    encode("video_24f_96source_64x64.mp4", 64, 64, 8, 96, "h264")
    # 800 frames @ 1 fps -> requested 1600 frames, capped to max_frames=768 (sampling-only fixture; never forwarded to the vision tower).
    encode("video_sampling_768cap_800f_64x64.mp4", 64, 64, 1, 800, "h264")
    # Audio-only container: no video track, used for explicit no-video-resource rejection.
    audio = OUT / "audio_only_2s.m4a"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    "sine=frequency=440:duration=2", "-c:a", "aac", "-b:a", "64k", str(audio)], check=True)
    print(f"audio_only_2s.m4a: {audio.stat().st_size} bytes", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
