#!/usr/bin/env python3
"""External official PyTorch CPU FP32 reference collector for T52c Omni-9B media.

Runs ONLY in the external acceptance venv (e.g. /Volumes/cache/wemm-ref-venv/bin/python).
The native ghost-ane-embed binary never invokes or depends on Python.

Inputs: read-only official Omni-9B checkpoint + prepared PNG images + PCM16 audio.
Outputs: per-case NPZ vectors (final, MRL prefixes, tower embeds, features) + manifest.json.
--processor-only skips all weight loading and records only official processor
preprocessing outputs (pixel_values, audio_feature, input_ids, positions) for
offline native parity tests.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import re
import resource
import time
import wave
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent.parent

# Primary image cases use lossless PNG fixtures prepared by prepare_fixtures.py.
IMAGE_CASES = [
    {
        'id': 'image-square-only',
        'image': 'square_gradient_96x96.png',
        'http_input': {'image': 'square_gradient_96x96.png'},
        'mode': 'image-only',
    },
    {
        'id': 'image-wide-text-appended',
        'image': 'wide_landscape_640x240.png',
        'http_input': {
            'image': 'wide_landscape_640x240.png',
            'text': 'a wide mountain lake at sunrise with warm orange sky',
        },
        'mode': 'joint-text-then-image',
        'mrl': True,
    },
    {
        'id': 'image-portrait-array-first',
        'image': 'portrait_shapes_180x480.png',
        'http_input': [
            {'image': 'portrait_shapes_180x480.png'},
            {'text': 'a tall portrait of geometric shapes'},
        ],
        'mode': 'joint-image-then-text',
    },
    {
        'id': 'image-asymmetric-explicit-middle',
        'image': 'asymmetric_333x197.png',
        'http_input': {
            'text': 'left side <' + '|image|' + '> right side',
            'image': 'asymmetric_333x197.png',
        },
        'mode': 'joint-explicit-middle',
    },
    {
        'id': 'image-large-wide-1024x448-only',
        'image': 'large_wide_1024x448.png',
        'http_input': {'image': 'large_wide_1024x448.png'},
        'mode': 'image-only-high-resolution',
    },
]

# Supplemental raw-codec comparisons use the original JPG/WebP fixtures; they are
# recorded but not part of the primary PNG/PCM acceptance gate.
RAW_IMAGE_CASES = [
    {
        'id': 'raw-jpg-wide-text-appended',
        'image': 'wide_landscape_640x240.jpg',
        'http_input': {
            'image': 'wide_landscape_640x240.jpg',
            'text': 'a wide mountain lake at sunrise with warm orange sky',
        },
        'mode': 'raw-jpg-joint-text-then-image',
        'original_format': 'JPEG',
    },
    {
        'id': 'raw-webp-portrait-array-first',
        'image': 'portrait_shapes_180x480.webp',
        'http_input': [
            {'image': 'portrait_shapes_180x480.webp'},
            {'text': 'a tall portrait of geometric shapes'},
        ],
        'mode': 'raw-webp-joint-image-then-text',
        'original_format': 'WEBP',
    },
    {
        'id': 'raw-webp-asymmetric-explicit-middle',
        'image': 'asymmetric_333x197.webp',
        'http_input': {
            'text': 'left side <' + '|image|' + '> right side',
            'image': 'asymmetric_333x197.webp',
        },
        'mode': 'raw-webp-joint-explicit-middle',
        'original_format': 'WEBP',
    },
]

AUDIO_CASES = [
    {
        'id': 'audio-tone-short-only',
        'audio': 'tone440_0.8s.wav',
        'http_input': {'audio': 'tone440_0.8s.wav'},
        'mode': 'audio-only-short-single-group',
    },
    {
        'id': 'audio-speech-only',
        'audio': 'speech.wav',
        'http_input': {'audio': 'speech.wav'},
        'mode': 'audio-only-real-speech',
        'mrl': True,
    },
    {
        'id': 'audio-text-then-appended',
        'audio': 'chord_1.6s.wav',
        'http_input': {'audio': 'chord_1.6s.wav', 'text': 'a two-note synthetic chord'},
        'mode': 'joint-text-first-audio-appended',
    },
    {
        'id': 'audio-explicit-middle',
        'audio': 'tone440_0.8s.wav',
        'http_input': {
            'text': 'before the tone <' + '|audio|' + '> after the tone',
            'audio': 'tone440_0.8s.wav',
        },
        'mode': 'joint-explicit-placeholder-middle',
    },
    {
        'id': 'audio-boundary-5.2s',
        'audio': 'boundary_5.2s.wav',
        'http_input': {'audio': 'boundary_5.2s.wav'},
        'mode': 'group-boundary-split-5.2s',
    },
    {
        'id': 'audio-two-chunk-30.2s',
        'audio': 'long_30.2s.wav',
        'http_input': {'audio': 'long_30.2s.wav'},
        'mode': 'two-chunk-group-boundary-30.2s',
    },
]

INTERLEAVE_CASES = [
    {
        'id': 'interleave-image-audio-text',
        'http_input': [
            {'text': 'Look at'},
            {'image': 'square_gradient_96x96.png'},
            {'text': 'and listen to'},
            {'audio': 'tone440_0.8s.wav'},
            {'text': 'together.'},
        ],
        'images': ['square_gradient_96x96.png'],
        'audios': ['tone440_0.8s.wav'],
        'mode': 'interleaved-text-image-audio',
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def snapshot_dir(root: Path) -> dict:
    out = {}
    for p in sorted(root.iterdir()):
        if p.is_file():
            st = p.stat()
            out[p.name] = {'bytes': st.st_size, 'mtime_ns': st.st_mtime_ns}
    return out


def peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if platform.system() == 'Darwin' else rss / 1024.0


def write_npz(path: Path, arrays: dict) -> None:
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_STORED) as z:
        for name, arr in arrays.items():
            arr = np.ascontiguousarray(arr, dtype='<f4')
            buf = io.BytesIO()
            np.save(buf, arr, allow_pickle=False)
            z.writestr(name + '.npy', buf.getvalue())


def canonical_text_for(http_input, kind: str) -> tuple[str, str]:
    placeholder = '<|' + kind + '|>'
    official_ph = '<' + kind + '>'
    parts = [http_input] if isinstance(http_input, dict) else list(http_input)

    def append_piece(prompt: str, piece: str) -> str:
        if not piece:
            return prompt
        if prompt and not prompt.endswith(' '):
            prompt += ' '
        return prompt + piece

    explicit = any('text' in p and placeholder in p.get('text', '') for p in parts)
    prompt = ''
    if explicit:
        for p in parts:
            if 'text' in p:
                prompt = append_piece(prompt, p['text'])
        return prompt, prompt.replace(placeholder, official_ph)
    for p in parts:
        if 'text' in p:
            prompt = append_piece(prompt, p['text'])
        if kind in p:
            prompt = append_piece(prompt, placeholder)
    return prompt, prompt.replace(placeholder, official_ph)


def parse_official_groups(decoded: str):
    start = decoded.index('<|audio_start|>') + len('<|audio_start|>')
    end = decoded.index('<|audio_end|>', start)
    inner = decoded[start:end]
    tokens, timestamps = [], []
    pattern = re.compile(r'<(\d+\.\d) seconds>((?:<\|audio_pad\|>)*)')
    for m in pattern.finditer(inner):
        timestamps.append(float(m.group(1)))
        tokens.append(m.group(0).count('<|audio_pad|>'))
    consumed = ''.join(m.group(0) for m in pattern.finditer(inner))
    assert consumed == inner, (consumed[:100], inner[:100])
    return tokens, timestamps


def bf16_prefix_mrl(raw_vec_fp32, dim: int):
    import torch
    import torch.nn.functional as F

    v = raw_vec_fp32[..., :dim].to(torch.bfloat16)
    v = F.normalize(v, p=2, dim=-1).float()
    return v[0].detach().cpu().numpy().astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--images-dir', required=True)
    ap.add_argument('--original-images-dir', default=str(REPO / 'tools' / 'wemm_vision_reference' / 'images'))
    ap.add_argument('--audio-dir', default=str(REPO / 'tools' / 'wemm_audio_reference' / 'audio'))
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--only', choices=['all', 'vision', 'raw-vision', 'audio', 'interleave'], default='all')
    ap.add_argument('--case-ids', default='', help='comma-separated case ids; merges refreshed cases into existing manifest')
    ap.add_argument('--skip-weight-hashes', action='store_true')
    ap.add_argument('--processor-only', action='store_true',
                    help='Do not load model weights; collect official processor/tokenizer outputs only.')
    ap.add_argument('--dtype', choices=['float32', 'bfloat16'], default='float32',
                    help='Official model parameter/forward dtype for full reference collection (default float32).')
    args = ap.parse_args()
    selected_ids = {x.strip() for x in args.case_ids.split(',') if x.strip()}
    def selected(case_id: str) -> bool:
        return not selected_ids or case_id in selected_ids

    os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
    import torch
    import transformers
    from transformers import AutoModel, AutoProcessor

    model_dir = Path(args.model_dir).resolve()
    images_dir = Path(args.images_dir).resolve()
    original_images_dir = Path(args.original_images_dir).resolve()
    audio_dir = Path(args.audio_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    before_snap = snapshot_dir(model_dir)
    cfg = json.loads((model_dir / 'config.json').read_text())
    out_dim = int(cfg['embedding_dimension'])
    mel_bins = int(cfg['audio_config']['num_mel_bins'])
    mrl_dims = [int(x) for x in cfg.get('mrl_dimensions', [])]
    assert mrl_dims == [64, 128, 256, 512, 1024, 2048, 4096], mrl_dims
    max_source_positions = int(cfg['audio_config']['max_source_positions'])
    second_per_window = float(cfg['audio_config']['second_per_window'])
    second_stride = float(cfg['audio_config']['second_stride'])
    assert abs(second_per_window - second_stride) < 1e-12, (second_per_window, second_stride)
    win_frames = int(round(max_source_positions * second_per_window / 30.0))
    tokens_per_chunk = (max_source_positions - win_frames) // win_frames + 1
    audio_chunk_capacity = tokens_per_chunk * int(round(30.0 / second_per_window))
    assert tokens_per_chunk == int(round(30.0 / second_per_window)), (tokens_per_chunk, second_per_window)

    input_hashes = {}
    for name in [
        'config.json', 'preprocessor_config.json', 'processor_config.json',
        'video_preprocessor_config.json', 'tokenizer.json', 'tokenizer_config.json',
        'model.safetensors.index.json',
    ]:
        p = model_dir / name
        if p.is_file():
            input_hashes[name] = sha256_file(p)
    weight_shards = sorted(model_dir.glob('model-*.safetensors'))
    for p in weight_shards:
        if not args.skip_weight_hashes:
            t0 = time.time()
            input_hashes[p.name] = sha256_file(p)
            print(f'[hash] {p.name} sha256={input_hashes[p.name]} ({time.time() - t0:.1f}s)', flush=True)

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
    model = None
    load_s = 0.0
    if not args.processor_only:
        model_dtype = torch.float32 if args.dtype == 'float32' else torch.bfloat16
        model = AutoModel.from_pretrained(
            model_dir,
            trust_remote_code=True,
            local_files_only=True,
            dtype=model_dtype,
            attn_implementation='sdpa',
        ).eval()
        if model_dtype == torch.float32:
            model = model.float()
        load_s = time.time() - t0
        print(f'Loaded Omni-9B CPU {args.dtype} reference in {load_s:.2f}s (out_dim={out_dim}, mel_bins={mel_bins}, second_per_window={second_per_window}, tokens_per_chunk={tokens_per_chunk}, peak_rss_mb={peak_rss_mb():.1f})', flush=True)
    else:
        print(f'Processor-only mode: no weights loaded ({type(processor).__name__}, out_dim={out_dim}, mel_bins={mel_bins}, tokens_per_chunk={tokens_per_chunk})', flush=True)

    def run_with_mrl(moved: dict, want_mrl: bool):
        captured_hidden = {}
        orig_pool = None
        last_hidden_ref = {}

        def text_hook(module, _args, output):
            hs = output.last_hidden_state if hasattr(output, 'last_hidden_state') else output[0]
            last_hidden_ref['h'] = hs[:, -1, :].detach().float().cpu()

        th = model.model.language_model.register_forward_hook(text_hook)
        with torch.inference_mode():
            start = time.time()
            out = model(**moved, dimension=out_dim)
            fwd_s = time.time() - start
        th.remove()
        final = out.embeddings[0].detach().float().cpu().numpy().astype(np.float32)
        mrl = {}
        if want_mrl and 'h' in last_hidden_ref:
            raw_last = last_hidden_ref['h']
            for d in mrl_dims:
                mrl[d] = bf16_prefix_mrl(raw_last, d)
            cos_check = float(
                np.dot(mrl[out_dim].astype(np.float64), final.astype(np.float64))
                / (np.linalg.norm(mrl[out_dim]) * np.linalg.norm(final))
            )
            assert cos_check > 0.999999, f'MRL hook mismatch: cos={cos_check}'
        return final, mrl, fwd_s

    manifest = {
        'schema': 'ghostane-t52c-omni-9b-media-reference-v1',
        'tool': 'tools/t52c_reference/collect_official.py',
        'model_id': 'tencent/WeMM-Embedding-Omni-9B',
        'model_dir': str(model_dir),
        'reference_device': 'cpu',
        'reference_dtype': args.dtype,
        'torch': torch.__version__,
        'transformers': transformers.__version__,
        'python': platform.python_version(),
        'platform': platform.platform(),
        'processor_class': type(processor).__name__,
        'output_dimension': out_dim,
        'mrl_dimensions': mrl_dims,
        'input_hashes_sha256': input_hashes,
        'vision_config': {
            k: cfg['vision_config'][k]
            for k in [
                'depth', 'hidden_size', 'out_hidden_size', 'num_heads',
                'intermediate_size', 'patch_size', 'spatial_merge_size',
                'temporal_patch_size', 'num_position_embeddings', 'in_channels', 'hidden_act',
            ]
        },
        'audio_config': {
            k: cfg['audio_config'][k]
            for k in [
                'encoder_layers', 'd_model', 'encoder_attention_heads', 'encoder_ffn_dim',
                'num_mel_bins', 'max_source_positions', 'second_per_window', 'second_stride',
            ]
        },
        'qformer_config': {
            k: cfg['audio_config']['qformer_config'][k]
            for k in [
                'hidden_size', 'intermediate_size', 'num_attention_heads',
                'num_hidden_layers', 'encoder_width', 'out_hidden_size',
                'query_length', 'cross_attention_freq', 'hidden_act', 'layer_norm_eps',
            ]
        },
        'audio_mel_bins': mel_bins,
        'audio_window_frames': win_frames,
        'audio_tokens_per_chunk': tokens_per_chunk,
        'audio_chunk_capacity_tokens': audio_chunk_capacity,
        'audio_preprocessing': {
            'sample_rate': 16000, 'chunk_length_s': 30, 'mel_frames': 3000,
            'n_fft': 400, 'hop_length': 160, 'channels': 1,
        },
        'pooling_normalization': cfg.get('embedding_inference', {}).get('pooling_normalization'),
        'processor_only': bool(args.processor_only),
        'load_s': load_s,
        'peak_rss_mb_after_load': peak_rss_mb(),
        'image_cases': [],
        'raw_image_cases': [],
        'audio_cases': [],
        'interleave_cases': [],
    }

    def checkpoint():
        manifest['peak_rss_mb'] = peak_rss_mb()
        manifest['source_readonly_unchanged'] = (before_snap == snapshot_dir(model_dir))
        (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')

    def collect_image_case(case: dict, src_images_dir: Path, target_list: list, tag: str):
        image_path = src_images_dir / case['image']
        canonical, official_text = canonical_text_for(case['http_input'], 'image')
        sample = {
            'conversations': [{'from': 'human', 'value': official_text}],
            'media': [{'type': 'image', 'path': str(image_path)}],
        }
        inputs, _trace = processor.prepare(sample, return_trace=True)
        pixel_values = inputs['pixel_values'].detach().float().cpu().numpy().astype(np.float32)
        grid = inputs['image_grid_thw'][0].tolist()
        input_ids = inputs['input_ids'][0].tolist()
        position_ids = inputs['position_ids'][:, 0, :].tolist()
        expected_tokens = int(grid[1] * grid[2] // 4)
        if args.processor_only:
            mrl = {}
            fwd_s = 0.0
            image_embeds = None
            arrays = {
                'pixel_values': pixel_values,
                'position_ids': np.asarray(position_ids, dtype=np.float32),
            }
            npz_path = out_dir / f"{case['id']}.npz"
            write_npz(npz_path, arrays)
            finite = bool(np.isfinite(pixel_values).all())
            print(f"[{tag}/processor-only] {case['id']}: L={len(input_ids)} grid={grid} tokens={expected_tokens} patches={pixel_values.shape[0]} finite={finite}", flush=True)
            entry = {
                'id': case['id'],
                'image': case['image'],
                'image_sha256': sha256_file(image_path),
                'mode': case['mode'],
                'http_input': case['http_input'],
                'canonical_text': canonical,
                'official_text': official_text,
                'image_grid_thw': grid,
                'image_tokens': expected_tokens,
                'token_count': len(input_ids),
                'input_ids': input_ids,
                'vector_file': npz_path.name,
                'vector_sha256': sha256_file(npz_path),
                'finite': finite,
            }
            if 'original_format' in case:
                entry['original_format'] = case['original_format']
            target_list.append(entry)
            checkpoint()
            return
        moved = {k: v for k, v in inputs.items() if isinstance(v, torch.Tensor)}
        captured = {}

        def merger_hook(_module, _args, output):
            captured['image_embeds'] = output.detach().float().cpu().numpy()

        h = model.model.visual.merger.register_forward_hook(merger_hook)
        final, mrl, fwd_s = run_with_mrl(moved, bool(case.get('mrl')))
        h.remove()
        image_embeds = captured['image_embeds'].astype(np.float32)
        assert image_embeds.shape == (expected_tokens, out_dim), image_embeds.shape
        arrays = {
            'final': final,
            'image_embeds': image_embeds,
            'pixel_values': pixel_values,
            'position_ids': np.asarray(position_ids, dtype=np.float32),
        }
        for d, vec in mrl.items():
            arrays[f'mrl_{d}'] = vec
        npz_path = out_dir / f"{case['id']}.npz"
        write_npz(npz_path, arrays)
        norm = float(np.linalg.norm(final.astype(np.float64)))
        finite = bool(np.isfinite(final).all() and np.isfinite(image_embeds).all() and np.isfinite(pixel_values).all())
        print(f"[{tag}] {case['id']}: L={len(input_ids)} grid={grid} tokens={expected_tokens} fwd={fwd_s:.2f}s norm={norm:.8f} finite={finite} mrl={sorted(mrl.keys())}", flush=True)
        entry = {
            'id': case['id'],
            'image': case['image'],
            'image_sha256': sha256_file(image_path),
            'mode': case['mode'],
            'http_input': case['http_input'],
            'canonical_text': canonical,
            'official_text': official_text,
            'image_grid_thw': grid,
            'image_tokens': expected_tokens,
            'token_count': len(input_ids),
            'input_ids': input_ids,
            'mrl_dims': sorted(mrl.keys()),
            'vector_file': npz_path.name,
            'vector_sha256': sha256_file(npz_path),
            'final_norm': norm,
            'finite': finite,
            'reference_forward_s': fwd_s,
        }
        if 'original_format' in case:
            entry['original_format'] = case['original_format']
        target_list.append(entry)
        checkpoint()

    if args.only in ('all', 'vision'):
        for case in IMAGE_CASES:
            if selected(case['id']):
                collect_image_case(case, images_dir, manifest['image_cases'], 'vision-png')

    if args.only in ('all', 'raw-vision'):
        for case in RAW_IMAGE_CASES:
            if selected(case['id']):
                collect_image_case(case, original_images_dir, manifest['raw_image_cases'], 'vision-raw')

    if args.only in ('all', 'audio'):
        for case in AUDIO_CASES:
            if not selected(case['id']):
                continue
            audio_path = audio_dir / case['audio']
            canonical, official_text = canonical_text_for(case['http_input'], 'audio')
            sample = {
                'conversations': [{'from': 'human', 'value': official_text}],
                'media': [{'type': 'audio', 'path': str(audio_path)}],
            }
            inputs, _trace = processor.prepare(sample, return_trace=True)
            audio_features = inputs['audio_feature'].detach().float().cpu().numpy().astype(np.float32)
            input_ids = inputs['input_ids'][0].tolist()
            position_ids = inputs['position_ids'][:, 0, :].tolist()
            decoded = processor.tokenizer.decode(input_ids, skip_special_tokens=False)
            group_tokens, group_timestamps = parse_official_groups(decoded)
            with wave.open(str(audio_path), 'rb') as w:
                samples = w.getnframes()
            chunks = int(audio_features.shape[0])
            assert audio_features.shape == (chunks, mel_bins, 3000), audio_features.shape
            assert sum(group_tokens) == chunks * tokens_per_chunk, (group_tokens, chunks, tokens_per_chunk)
            if args.processor_only:
                mrl = {}
                fwd_s = 0.0
                npz_path = out_dir / f"{case['id']}.npz"
                write_npz(npz_path, {
                    'audio_features': audio_features,
                    'position_ids': np.asarray(position_ids, dtype=np.float32),
                })
                finite = bool(np.isfinite(audio_features).all())
                print(f"[audio/processor-only] {case['id']}: L={len(input_ids)} chunks={chunks} mel={audio_features.shape} groups={group_tokens} ts={group_timestamps} finite={finite}", flush=True)
                manifest['audio_cases'].append({
                    'id': case['id'],
                    'audio': case['audio'],
                    'audio_sha256': sha256_file(audio_path),
                    'samples': samples,
                    'duration_seconds': samples / 16000.0,
                    'mode': case['mode'],
                    'http_input': case['http_input'],
                    'canonical_text': canonical,
                    'official_text': official_text,
                    'audio_chunks': chunks,
                    'audio_tokens': chunks * tokens_per_chunk,
                    'audio_tokens_per_chunk': tokens_per_chunk,
                    'audio_mel_bins': mel_bins,
                    'audio_group_tokens': group_tokens,
                    'audio_group_timestamps': group_timestamps,
                    'token_count': len(input_ids),
                    'input_ids': input_ids,
                    'vector_file': npz_path.name,
                    'vector_sha256': sha256_file(npz_path),
                    'finite': finite,
                })
                checkpoint()
                continue
            moved = {k: v for k, v in inputs.items() if isinstance(v, torch.Tensor)}
            captured = {}

            def audio_hook(_module, _args, output):
                captured['audio_embeds'] = output.detach().float().cpu().numpy()

            h = model.model.audio.register_forward_hook(audio_hook)
            final, mrl, fwd_s = run_with_mrl(moved, bool(case.get('mrl')))
            h.remove()
            audio_embeds = captured['audio_embeds'].astype(np.float32)
            assert audio_embeds.shape == (chunks, tokens_per_chunk, out_dim), audio_embeds.shape
            arrays = {
                'final': final,
                'audio_embeds': audio_embeds,
                'audio_features': audio_features,
                'position_ids': np.asarray(position_ids, dtype=np.float32),
            }
            for d, vec in mrl.items():
                arrays[f'mrl_{d}'] = vec
            npz_path = out_dir / f"{case['id']}.npz"
            write_npz(npz_path, arrays)
            norm = float(np.linalg.norm(final.astype(np.float64)))
            finite = bool(np.isfinite(final).all() and np.isfinite(audio_embeds).all() and np.isfinite(audio_features).all())
            print(f"[audio] {case['id']}: L={len(input_ids)} chunks={chunks} mel={audio_features.shape} groups={group_tokens} ts={group_timestamps} fwd={fwd_s:.2f}s norm={norm:.8f} finite={finite} mrl={sorted(mrl.keys())}", flush=True)
            manifest['audio_cases'].append({
                'id': case['id'],
                'audio': case['audio'],
                'audio_sha256': sha256_file(audio_path),
                'samples': samples,
                'duration_seconds': samples / 16000.0,
                'mode': case['mode'],
                'http_input': case['http_input'],
                'canonical_text': canonical,
                'official_text': official_text,
                'audio_chunks': chunks,
                'audio_tokens': chunks * tokens_per_chunk,
                'audio_tokens_per_chunk': tokens_per_chunk,
                'audio_mel_bins': mel_bins,
                'audio_group_tokens': group_tokens,
                'audio_group_timestamps': group_timestamps,
                'token_count': len(input_ids),
                'input_ids': input_ids,
                'mrl_dims': sorted(mrl.keys()),
                'vector_file': npz_path.name,
                'vector_sha256': sha256_file(npz_path),
                'final_norm': norm,
                'finite': finite,
                'reference_forward_s': fwd_s,
            })
            checkpoint()

    if args.only in ('all', 'interleave'):
        for case in INTERLEAVE_CASES:
            if not selected(case['id']):
                continue
            official_parts = []
            media = []
            for p in case['http_input']:
                if 'text' in p:
                    official_parts.append(p['text'])
                elif 'image' in p:
                    official_parts.append('<image>')
                    media.append({'type': 'image', 'path': str(images_dir / p['image'])})
                elif 'audio' in p:
                    official_parts.append('<audio>')
                    media.append({'type': 'audio', 'path': str(audio_dir / p['audio'])})
            official_text = ' '.join(official_parts)
            sample = {'conversations': [{'from': 'human', 'value': official_text}], 'media': media}
            inputs, _trace = processor.prepare(sample, return_trace=True)
            input_ids = inputs['input_ids'][0].tolist()
            position_ids = inputs['position_ids'][:, 0, :].tolist()
            if args.processor_only:
                npz_path = out_dir / f"{case['id']}.npz"
                write_npz(npz_path, {'position_ids': np.asarray(position_ids, dtype=np.float32)})
                print(f"[interleave/processor-only] {case['id']}: L={len(input_ids)}", flush=True)
                manifest['interleave_cases'].append({
                    'id': case['id'],
                    'mode': case['mode'],
                    'http_input': case['http_input'],
                    'official_text': official_text,
                    'token_count': len(input_ids),
                    'input_ids': input_ids,
                    'vector_file': npz_path.name,
                    'vector_sha256': sha256_file(npz_path),
                })
                checkpoint()
                continue
            moved = {k: v for k, v in inputs.items() if isinstance(v, torch.Tensor)}
            final, _mrl, fwd_s = run_with_mrl(moved, False)
            npz_path = out_dir / f"{case['id']}.npz"
            write_npz(npz_path, {'final': final, 'position_ids': np.asarray(position_ids, dtype=np.float32)})
            norm = float(np.linalg.norm(final.astype(np.float64)))
            finite = bool(np.isfinite(final).all())
            print(f"[interleave] {case['id']}: L={len(input_ids)} fwd={fwd_s:.2f}s norm={norm:.8f} finite={finite}", flush=True)
            manifest['interleave_cases'].append({
                'id': case['id'],
                'mode': case['mode'],
                'http_input': case['http_input'],
                'official_text': official_text,
                'token_count': len(input_ids),
                'input_ids': input_ids,
                'vector_file': npz_path.name,
                'vector_sha256': sha256_file(npz_path),
                'final_norm': norm,
                'finite': finite,
                'reference_forward_s': fwd_s,
            })
            checkpoint()

    manifest_path = out_dir / 'manifest.json'
    if selected_ids and manifest_path.is_file():
        existing = json.loads(manifest_path.read_text())
        for key in ['image_cases', 'raw_image_cases', 'audio_cases', 'interleave_cases']:
            fresh = {c['id']: c for c in manifest[key]}
            merged = [fresh.pop(c['id'], c) for c in existing.get(key, [])]
            merged.extend(fresh.values())
            manifest[key] = merged
    after_snap = snapshot_dir(model_dir)
    manifest['source_readonly_unchanged'] = (before_snap == after_snap)
    assert manifest['source_readonly_unchanged'], 'source directory changed!'
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    print(f'Wrote {manifest_path}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
