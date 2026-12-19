#!/usr/bin/env python3
"""External official PyTorch FP32 reference for T43b WeMM 0.9B interleaved image/audio/text.

Runs only in the external acceptance venv (torch + transformers==5.11.0 +
Pillow + numpy + soundfile). The native engine never imports or launches
Python. Every case is prepared by the checkpoint's own official
WeMMEmbeddingOmniProcessor: one conversation value carries <image>/<audio>
markers in final order with the ordered media list. Mixed image+audio samples
use the official mixed processor path (enable_audio_timestamps=False); samples
whose media are all audio use the official standalone audio processor path
(timestamps + 5-second grouping per source). The model forward is FP32 CPU
over the read-only BF16 checkpoint.
"""
from __future__ import annotations
import argparse, hashlib, io, json, platform, re, time, zipfile
from pathlib import Path
import numpy as np

IMAGES = [
    'square_gradient_96x96.png',
    'wide_landscape_640x240.jpg',
]
AUDIO = [
    'tone440_0.8s.wav',
    'chord_1.6s.wav',
]

# HTTP ordered-part templates are expressed with the same canonical text used
# by embedding_http.cpp: text parts joined with single spaces and one marker
# per media item in part order.
def flat_parts(canonical: str):
    # Split canonical into text and markers, yielding ordered flat objects.
    parts = []
    pat = re.compile(r'<\|(image|audio)\|>')
    cur = 0
    for m in pat.finditer(canonical):
        chunk = canonical[cur:m.start()].strip()
        if chunk:
            parts.append({'text': chunk})
        parts.append({m.group(1): '__MEDIA__'})
        cur = m.end()
    tail = canonical[cur:].strip()
    if tail:
        parts.append({'text': tail})
    return parts

CASES = [
    {
        'id': 'interleave-image-text-audio',
        'mode': 'image-then-audio-ordered-flat-parts-mixed-processor',
        'canonical_text': 'before <|image|> between <|audio|> after',
        'media': [('image', 'square_gradient_96x96.png'), ('audio', 'tone440_0.8s.wav')],
    },
    {
        'id': 'interleave-audio-text-image',
        'mode': 'audio-then-image-position-swapped-mixed-processor',
        'canonical_text': 'before <|audio|> between <|image|> after',
        'media': [('audio', 'tone440_0.8s.wav'), ('image', 'square_gradient_96x96.png')],
    },
    {
        'id': 'interleave-multi-ab',
        'mode': 'two-images-two-audios-interleaved-starting-image',
        'canonical_text': 'start <|image|> middle one <|audio|> middle two <|image|> middle three <|audio|> finish',
        'media': [('image', 'square_gradient_96x96.png'), ('audio', 'tone440_0.8s.wav'),
                  ('image', 'wide_landscape_640x240.jpg'), ('audio', 'chord_1.6s.wav')],
    },
    {
        'id': 'interleave-multi-swap-images',
        'mode': 'same-skeleton-swap-image-positions-only',
        'canonical_text': 'start <|image|> middle one <|audio|> middle two <|image|> middle three <|audio|> finish',
        'media': [('image', 'wide_landscape_640x240.jpg'), ('audio', 'tone440_0.8s.wav'),
                  ('image', 'square_gradient_96x96.png'), ('audio', 'chord_1.6s.wav')],
    },
    {
        'id': 'interleave-multi-swap-audios',
        'mode': 'same-skeleton-swap-audio-positions-only',
        'canonical_text': 'start <|image|> middle one <|audio|> middle two <|image|> middle three <|audio|> finish',
        'media': [('image', 'square_gradient_96x96.png'), ('audio', 'chord_1.6s.wav'),
                  ('image', 'wide_landscape_640x240.jpg'), ('audio', 'tone440_0.8s.wav')],
    },
    {
        'id': 'interleave-two-images',
        'mode': 'multi-image-only-ordered-parts',
        'canonical_text': 'left <|image|> middle <|image|> right',
        'media': [('image', 'square_gradient_96x96.png'), ('image', 'wide_landscape_640x240.jpg')],
    },
    {
        'id': 'interleave-two-audios-standalone',
        'mode': 'multi-audio-only-standalone-timestamps-per-source',
        'canonical_text': 'begin <|audio|> between <|audio|> end',
        'media': [('audio', 'tone440_0.8s.wav'), ('audio', 'chord_1.6s.wav')],
    },
    {
        'id': 'text-plain-group',
        'mode': 'plain-text-group-for-nested-messages-batch',
        'canonical_text': 'between groups plain text',
        'media': [],
    },
]

SOURCE_FILES = [
    'config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json',
    'preprocessor_config.json', 'processor_config.json', 'video_preprocessor_config.json',
    'processing_wemm_embedding.py', 'media_loader.py', 'modeling_qwen3_5.py',
    'modeling_wemm_embedding.py', 'embedding_output.py', 'chat_template.jinja',
    'h5_modeling_whisper.py', 'h5_modeling_bert.py',
]

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def write_npz(path: Path, arrays: dict) -> None:
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_STORED) as z:
        for name, arr in arrays.items():
            arr = np.ascontiguousarray(arr, dtype='<f4')
            buf = io.BytesIO(); np.save(buf, arr, allow_pickle=False)
            z.writestr(name + '.npy', buf.getvalue())

def block_order(ids, tokenizer):
    dec = tokenizer.decode(ids, skip_special_tokens=False)
    order, pads, stamps = [], [], []
    # scan blocks in sequence order by their start markers
    positions = []
    for m in re.finditer(r'<\|vision_start\|>(<\|image_pad\|>)+<\|vision_end\|>', dec):
        positions.append((m.start(), 'image', m.group(0).count('<|image_pad|>'), 0))
    for m in re.finditer(r'<\|audio_start\|>(.*?)<\|audio_end\|>', dec, re.S):
        inner = m.group(1)
        positions.append((m.start(), 'audio', inner.count('<|audio_pad|>'), len(re.findall(r'<[0-9.]+ seconds>', inner))))
    positions.sort()
    return [(k, n, t) for _, k, n, t in positions], dec

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--images-dir', default=str(Path(__file__).resolve().parent.parent / 'wemm_vision_reference' / 'images'))
    ap.add_argument('--audio-dir', default=str(Path(__file__).resolve().parent.parent / 'wemm_audio_reference' / 'audio'))
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--case', action='append', default=[])
    args = ap.parse_args()
    import torch, transformers
    from transformers import AutoProcessor, AutoModel
    model_dir = Path(args.model_dir).resolve(); images_dir = Path(args.images_dir).resolve(); audio_dir = Path(args.audio_dir).resolve()
    out_dir = Path(args.out_dir).resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True,
                                     dtype=torch.float32, attn_implementation='sdpa').eval()
    model = model.float()
    assert sorted({str(p.dtype) for p in model.parameters()}) == ['torch.float32'], 'reference model must be pure FP32'
    load_s = time.time() - t0
    manifest = {
        'schema': 'ghostane-wemm-interleave-reference-v1',
        'tool': 'tools/wemm_interleave_reference/generate_reference.py',
        'model_id': 'tencent/WeMM-Embedding-Omni-0.9B',
        'model_dir': str(model_dir),
        'reference_device': 'cpu', 'reference_dtype': 'float32',
        'torch': torch.__version__, 'transformers': transformers.__version__,
        'python': platform.python_version(), 'platform': platform.platform(),
        'processor_class': type(processor).__name__,
        'pooling_normalization': 'bf16_prefix',
        'rules': {
            'mixed_image_audio': 'official self.processor: enable_audio_timestamps=False, audio_pad runs without timestamp tokens',
            'standalone_all_audio': 'official audio_processor: enable_audio_timestamps=True, default_audio_sample_fps=0.2, per-source 5-second grouping from 0.0',
            'mrope': 'official get_rope_index_qwen3_5: 3-D grid per image with temporal=1; text/audio tokens sequential 1-D',
            'image_min_pixels': 64 * 32 * 32, 'image_max_pixels': 8192 * 32 * 32,
            'audio_sample_rate': 16000, 'audio_chunk_seconds': 30, 'audio_tokens_per_chunk': 150,
        },
        'load_s': load_s,
        'source_files': {name: {'bytes': (model_dir / name).stat().st_size, 'sha256': sha256_file(model_dir / name)}
                         for name in SOURCE_FILES if (model_dir / name).is_file()},
        'cases': [],
    }
    sel = set(args.case)
    for case in CASES:
        if sel and case['id'] not in sel:
            continue
        canonical = case['canonical_text']
        official_text = canonical.replace('<|image|>', '<image>').replace('<|audio|>', '<audio>')
        media_specs, media_public = [], []
        for kind, filename in case['media']:
            path = (images_dir / filename) if kind == 'image' else (audio_dir / filename)
            if not path.is_file():
                raise FileNotFoundError(path)
            media_specs.append({'type': kind, 'path': str(path)})
            media_public.append({'type': kind, 'file': filename, 'bytes': path.stat().st_size, 'sha256': sha256_file(path)})
        sample = {'conversations': [{'from': 'human', 'value': official_text}], 'media': media_specs}
        inputs, trace = processor.prepare(sample, return_trace=True)
        moved = {k: v for k, v in inputs.items() if isinstance(v, torch.Tensor)}
        with torch.inference_mode():
            fwd_start = time.time()
            out = model(**moved, dimension=1024)
            fwd_s = time.time() - fwd_start
        final = out.embeddings[0].detach().float().cpu().numpy().astype(np.float32)
        input_ids = inputs['input_ids'][0].tolist()
        position_ids = inputs['position_ids'][:, 0, :].tolist()
        image_grid_thw = inputs['image_grid_thw'].tolist() if inputs.get('image_grid_thw') is not None else []
        audio_lengths = inputs['audio_lengths'].tolist() if inputs.get('audio_lengths') is not None else []
        audio_feature = inputs['audio_feature'].detach().float().cpu().numpy().astype(np.float32) if inputs.get('audio_feature') is not None else None
        order, decoded = block_order(input_ids, processor.tokenizer)
        expected_order = [k for k, _ in case['media']]
        actual_order = [k for k, _, _ in order]
        image_tokens_expected = [int(g[0] * g[1] * g[2] // 4) for g in image_grid_thw]
        expected_blocks = []
        for kind, filename in case['media']:
            if kind == 'image':
                idx = sum(1 for k2, _ in case['media'][:len(expected_blocks)] if k2 == 'image')
                expected_blocks.append(('image', image_tokens_expected[idx], 0))
            else:
                expected_blocks.append(('audio', None, None))
        assert actual_order == expected_order, (case['id'], actual_order, expected_order)
        # image block token counts exactly match image_grid_thw; audio pads sum audio_lengths
        img_actual = [n for k, n, _ in order if k == 'image']
        assert img_actual == image_tokens_expected, (case['id'], img_actual, image_tokens_expected)
        aud_actual = [n for k, n, _ in order if k == 'audio']
        assert aud_actual == audio_lengths, (case['id'], aud_actual, audio_lengths)
        # mixed image+audio has no timestamp tokens; standalone audio has one timestamp per group
        has_image = any(k == 'image' for k in expected_order)
        if has_image:
            assert all(t == 0 for _, _, t in order), (case['id'], order)
        if expected_order and not has_image:
            assert all(k == 'audio' and t > 0 for k, _, t in order), (case['id'], order)
        assert len(input_ids) == inputs['input_ids'].shape[1] and input_ids[-1] == 248077
        assert np.isfinite(final).all()
        if audio_feature is not None:
            assert audio_feature.shape[0] == sum(int(x) for x in audio_lengths) // 150
            assert audio_feature.shape == (sum(int(x) // 150 for x in audio_lengths), 80, 3000)
        stats = {'finite': bool(np.isfinite(final).all()), 'final_norm': float(np.linalg.norm(final.astype(np.float64)))}
        print(f"{case['id']}: L={len(input_ids)} grid={image_grid_thw} audio_lengths={audio_lengths} order={actual_order} fwd={fwd_s:.2f}s norm={stats['final_norm']:.8f}", flush=True)
        entry = {
            'id': case['id'], 'mode': case['mode'],
            'canonical_text': canonical, 'official_text': official_text,
            'http_input_kind': 'ordered-flat-parts' if case['media'] else 'plain-text-string',
            'http_input_template': flat_parts(canonical) if case['media'] else canonical,
            'media': media_public,
            'token_count': len(input_ids),
            'image_grid_thw': image_grid_thw,
            'image_tokens': img_actual,
            'audio_lengths': audio_lengths,
            'audio_tokens': sum(aud_actual),
            'audio_chunks': sum(int(x) // 150 for x in audio_lengths),
            'block_order': [{'kind': k, 'tokens': n, 'timestamps': t} for k, n, t in order],
            'input_ids': input_ids, 'position_ids': position_ids,
            'vector_file': case['id'] + '.npz',
            'stats': stats, 'reference_forward_s': fwd_s,
        }
        arrays = {'final': final}
        if audio_feature is not None:
            arrays['audio_features'] = audio_feature.reshape(-1)
        npz_path = out_dir / entry['vector_file']
        write_npz(npz_path, arrays)
        entry['vector_bytes'] = npz_path.stat().st_size
        entry['vector_sha256'] = sha256_file(npz_path)
        entry['input_ids_sha256'] = hashlib.sha256(json.dumps(input_ids).encode()).hexdigest()
        manifest['cases'].append(entry)
    if not sel:
        (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    print('load_s', load_s, 'manifest cases', len(manifest['cases']), 'total_s', time.time() - t0)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
