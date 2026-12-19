#!/usr/bin/env python3
"""Prepare lossless PNG image fixtures and record PCM audio provenance for T52b Omni-5B media.

Runs only in the external reference venv (Pillow available). The engine never calls
This script. Original source fixtures remain untouched; non-PNG inputs are decoded with
Pillow and re-encoded losslessly as RGB PNG so encoder differences are separated from
tower numeric differences. Original JPG/WebP fixtures stay available for raw comparison.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import wave
from pathlib import Path

from PIL import Image


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    repo = Path(__file__).resolve().parent.parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument('--original-images', default=str(repo / 'tools' / 'wemm_vision_reference' / 'images'))
    ap.add_argument('--audio-dir', default=str(repo / 'tools' / 'wemm_audio_reference' / 'audio'))
    ap.add_argument('--out-images', required=True)
    ap.add_argument('--manifest', required=True)
    args = ap.parse_args()

    src = Path(args.original_images).resolve()
    dst = Path(args.out_images).resolve()
    dst.mkdir(parents=True, exist_ok=True)
    entries = []
    for p in sorted(src.iterdir()):
        if not p.is_file():
            continue
        with Image.open(p) as im:
            fmt = im.format
            mode = im.mode
            size = list(im.size)
            if fmt == 'PNG':
                out = dst / p.name
                shutil.copyfile(p, out)
                action = 'copied-png-lossless'
            else:
                out = dst / (p.stem + '.png')
                rgb = im.convert('RGB')
                rgb.save(out, format='PNG', optimize=False)
                action = 'pillow-lossless-to-rgb-png'
        entries.append({
            'original': p.name,
            'original_format': fmt,
            'original_mode': mode,
            'size': size,
            'original_sha256': sha256_file(p),
            'prepared': out.name,
            'prepared_sha256': sha256_file(out),
            'action': action,
        })
        print(f'[image] {p.name} ({fmt} {mode} {size[0]}x{size[1]}) -> {out.name} [{action}]', flush=True)

    audio_dir = Path(args.audio_dir).resolve()
    audio = []
    for p in sorted(audio_dir.glob('*.wav')):
        with wave.open(str(p), 'rb') as w:
            item = {
                'file': p.name,
                'sha256': sha256_file(p),
                'channels': w.getnchannels(),
                'sample_width_bytes': w.getsampwidth(),
                'sample_rate': w.getframerate(),
                'frames': w.getnframes(),
                'duration_seconds': w.getnframes() / float(w.getframerate()),
            }
        assert item['channels'] == 1 and item['sample_width_bytes'] == 2 and item['sample_rate'] == 16000, item
        audio.append(item)
        print(f"[audio] {p.name}: PCM16 mono 16 kHz frames={item['frames']} duration={item['duration_seconds']:.4f}s", flush=True)

    manifest = {
        'schema': 'ghostane-t52b-omni-5b-media-fixtures-v1',
        'original_images_dir': str(src),
        'prepared_images_dir': str(dst),
        'images': entries,
        'audio': audio,
    }
    out_manifest = Path(args.manifest).resolve()
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    print(f'Wrote {out_manifest}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
