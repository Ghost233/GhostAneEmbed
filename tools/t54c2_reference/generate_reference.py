#!/usr/bin/env python3
"""Generate same-source CPU FP32 dequantized references for MLX multi-tower sources (T54c2).

External evidence tooling only. Runs official google/embeddinggemma-2 in FP32
on CPU through the official AutoProcessor + AutoModel after replacing every
MLX affine-quantized tower weight with its CPU FP32 dequantized values
(q * scale + bias from the read-only source). High-precision BF16 media
weights are already identical to the official checkpoint. Sources are only
opened read-only; reference JSON files are written to --out-dir.
"""

import argparse
import hashlib
import json
import os
import platform
import struct
import time
from pathlib import Path

import numpy as np

EXPECTED = {
    'model.safetensors': (1488915288, '197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79'),
    'tokenizer.json': (32170510, '4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4'),
    'config.json': (4455, 'b8f1e9931b57fbc054acdb445c41765d55b0074c58d145fa82839941ad1b5bb3'),
}

VISION_CASES = [
    ('image-png-gradient-only', 'vision_gradient_96x96.png', None),
    ('image-text-jpeg-landscape', 'vision_landscape_320x180.jpg', 'snowy mountains under a bright sun in a blue sky'),
    ('image-text-jpeg-explicit-placeholder', 'vision_landscape_320x180.jpg', 'waterproof running shoes. <|image|> featuring a breathable mesh upper.'),
]
AUDIO_CASES = [
    ('audio-tone440-only', 'tone440_0.8s.wav', None),
    ('audio-tone1k-text', 'tone1k_1.6s.wav', 'a steady pure tone of one kilohertz'),
    ('audio-speech-text', 'speech.wav', 'a spoken sentence about a quick brown fox'),
]
DIMENSIONS = [128, 256, 512, 768]

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()

def read_header(path):
    with open(path, 'rb') as handle:
        header_len = struct.unpack('<Q', handle.read(8))[0]
        header = json.loads(handle.read(header_len))
        data_start = 8 + header_len
    return header, data_start

def read_bytes(handle, data_start, entry):
    handle.seek(data_start + entry['data_offsets'][0])
    return handle.read(entry['data_offsets'][1] - entry['data_offsets'][0])

def bf16_to_f32(raw):
    u16 = np.frombuffer(raw, dtype='<u2').astype(np.uint32)
    return (u16 << 16).astype('<u4').view('<f4').astype(np.float32)

def effective_rule(config, module):
    q = config.get('quantization') or config.get('quantization_config')
    if module in q:
        value = q[module]
        if value is False:
            return None
        if isinstance(value, dict):
            return (value['bits'], value['group_size'], value.get('mode', 'affine'))
    if isinstance(q.get('mode', 'affine'), str):
        return (q['bits'], q['group_size'], q.get('mode', 'affine'))
    raise SystemExit('invalid quantization config')

def dequantize_source(source_dir, needed_modules):
    config = json.loads((source_dir / 'config.json').read_text(encoding='utf-8'))
    header, data_start = read_header(source_dir / 'model.safetensors')
    names = [k for k in header if k != '__metadata__']
    dequant = {}
    summary = {}
    with open(source_dir / 'model.safetensors', 'rb') as handle:
        for name in names:
            if not name.endswith('.weight'):
                continue
            module = name[:-len('.weight')]
            if module not in needed_modules:
                continue
            scales_name = module + '.scales'
            biases_name = module + '.biases'
            if scales_name not in header:
                continue
            rule = effective_rule(config, module)
            if rule is None:
                continue
            bits, group_size, mode = rule
            if mode != 'affine':
                raise SystemExit('reference script supports affine MLX sources only')
            entry = header[name]
            if entry['dtype'] != 'U32':
                raise SystemExit('quantized module %s weight dtype %s' % (module, entry['dtype']))
            rows, cols = header[scales_name]['shape'][0], header[scales_name]['shape'][1] * group_size
            raw_w = read_bytes(handle, data_start, entry)
            raw_s = read_bytes(handle, data_start, header[scales_name])
            raw_b = read_bytes(handle, data_start, header[biases_name])
            scales = bf16_to_f32(raw_s).reshape(rows, -1)
            biases = bf16_to_f32(raw_b).reshape(rows, -1)
            bytes_per_row = len(raw_w) // rows
            raw_rows = np.frombuffer(raw_w, dtype=np.uint8).reshape(rows, bytes_per_row)
            unpacked = np.unpackbits(raw_rows, axis=1, bitorder='little')
            bit_positions = np.arange(cols, dtype=np.int64) * bits
            q = np.zeros((rows, cols), dtype=np.uint32)
            for b in range(bits):
                q |= unpacked[:, bit_positions + b].astype(np.uint32) << b
            values = q.astype(np.float32) * scales[:, np.arange(cols) // group_size] + biases[:, np.arange(cols) // group_size]
            if values.shape != (rows, cols) or not np.isfinite(values).all():
                raise SystemExit('invalid dequantized values for %s' % module)
            dequant[module] = values
            tower = 'vision' if module.startswith(('vision_tower.', 'embed_vision.')) else ('audio' if module.startswith(('audio_tower.', 'embed_audio.')) else 'text')
            key = '%s|%d|%d' % (tower, bits, group_size)
            summary[key] = summary.get(key, 0) + 1
    return config, dequant, summary

def prompt_for(text, placeholder, append=True):
    if text is None or text.strip() == '':
        return placeholder
    if placeholder in text:
        if text.count(placeholder) != 1:
            raise SystemExit('expected one placeholder: %r' % text)
        return text
    return text + ' ' + placeholder if append else text + placeholder

def normalize_dims(pooled):
    out = {}
    for dim in DIMENSIONS:
        leading = pooled[:dim]
        vector = (leading / torch.linalg.vector_norm(leading)).tolist()
        out[str(dim)] = vector
    return out

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official-dir', required=True)
    parser.add_argument('--processor-dir', required=True)
    parser.add_argument('--images-dir', required=True)
    parser.add_argument('--audio-dir', required=True)
    parser.add_argument('--source', action='append', required=True, help='MLX multi-tower source directory')
    parser.add_argument('--out-dir', required=True)
    args = parser.parse_args()
    official_dir = Path(args.official_dir).resolve()
    processor_dir = Path(args.processor_dir).resolve()
    images_dir = Path(args.images_dir).resolve()
    audio_dir = Path(args.audio_dir).resolve()
    out_root = Path(args.out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    for name, (size, sha) in EXPECTED.items():
        path = official_dir / name
        if path.stat().st_size != size or sha256_file(path) != sha:
            raise SystemExit('official source hash mismatch for %s' % name)
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    global torch
    import torch
    import transformers
    import soundfile as sf
    from PIL import Image
    from transformers import AutoModel, AutoProcessor
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    processor = AutoProcessor.from_pretrained(str(processor_dir), local_files_only=True)
    model = AutoModel.from_pretrained(str(official_dir), dtype=torch.float32, local_files_only=True)
    model.eval()
    parameter_names = {name[:-len('.weight')] for name, _ in model.named_parameters() if name.endswith('.weight')}
    for source_arg in args.source:
        source_dir = Path(source_arg).resolve()
        name = source_dir.name
        started = time.time()
        # Reload the official model for every source: a previous source's
        # dequantized weights must never leak into this reference.
        model = AutoModel.from_pretrained(str(official_dir), dtype=torch.float32, local_files_only=True)
        model.eval()
        config, dequant, summary = dequantize_source(source_dir, parameter_names)
        replaced = set()
        with torch.no_grad():
            for param_name, param in model.named_parameters():
                if not param_name.endswith('.weight'):
                    continue
                module = param_name[:-len('.weight')]
                if module in dequant:
                    arr = np.ascontiguousarray(dequant[module], dtype=np.float32)
                    if tuple(param.shape) != arr.shape:
                        raise SystemExit('shape mismatch for %s: model %s vs source %s' % (module, tuple(param.shape), arr.shape))
                    param.data.copy_(torch.from_numpy(arr))
                    replaced.add(module)
        missing = sorted(set(dequant) - replaced)
        if missing:
            raise SystemExit('dequantized modules not found as model parameters: %s' % missing[:5])
        print('%s: replaced %d quantized modules: %s' % (name, len(replaced), summary), flush=True)
        cases = []
        for case_id, image_rel, text in VISION_CASES:
            image_path = images_dir / image_rel
            image = Image.open(image_path).convert('RGB')
            prompt = prompt_for(text, '<|image|>', append=True)
            inputs = processor(text=prompt, images=[image], return_tensors='pt')
            token_ids = inputs['input_ids'][0].tolist()
            positions = inputs['image_position_ids'][0]
            valid_patches = int((positions != -1).all(dim=-1).sum().item())
            soft_tokens = valid_patches // 9
            t0 = time.perf_counter()
            with torch.no_grad():
                output = model(**inputs)
                hidden = output.last_hidden_state.float()
                mask = inputs['attention_mask'][0].bool()
                pooled = hidden[0][mask].mean(dim=0)
                mrl = normalize_dims(pooled)
            embed_768 = mrl['768']
            cases.append({
                'id': 'vision:' + case_id,
                'modality': 'image+text' if text else 'image-only',
                'input': {'image_file': image_rel, 'image_sha256': sha256_file(image_path), 'text': text, 'prompt': prompt},
                'token_count': len(token_ids), 'soft_tokens': soft_tokens,
                'embedding': embed_768, 'embedding_norm': float(np.linalg.norm(np.asarray(embed_768, dtype=np.float64))),
                'mrl_embeddings': mrl,
                'reference_ms': round((time.perf_counter() - t0) * 1000.0, 2),
            })
            print('  %s vision:%s tokens=%d soft=%d ref_ms=%.1f' % (name, case_id, len(token_ids), soft_tokens, cases[-1]['reference_ms']), flush=True)
        for case_id, audio_rel, text in AUDIO_CASES:
            audio_path = audio_dir / audio_rel
            wave, sr = sf.read(str(audio_path), dtype='float32')
            if sr != 16000 or wave.ndim != 1:
                raise SystemExit('audio fixture must be mono 16k: %s' % audio_path)
            prompt = prompt_for(text, '<|audio|>', append=True)
            inputs = processor(text=prompt, audio=wave, sampling_rate=sr, return_tensors='pt')
            token_ids = inputs['input_ids'][0].tolist()
            t0 = time.perf_counter()
            with torch.no_grad():
                output = model(**inputs)
                hidden = output.last_hidden_state.float()
                mask = inputs['attention_mask'][0].bool()
                pooled = hidden[0][mask].mean(dim=0)
                mrl = normalize_dims(pooled)
            embed_768 = mrl['768']
            cases.append({
                'id': 'audio:' + case_id,
                'modality': 'audio+text' if text else 'audio-only',
                'input': {'audio_file': audio_rel, 'audio_sha256': sha256_file(audio_path), 'text': text, 'prompt': prompt},
                'token_count': len(token_ids),
                'embedding': embed_768, 'embedding_norm': float(np.linalg.norm(np.asarray(embed_768, dtype=np.float64))),
                'mrl_embeddings': mrl,
                'reference_ms': round((time.perf_counter() - t0) * 1000.0, 2),
            })
            print('  %s audio:%s tokens=%d ref_ms=%.1f' % (name, case_id, len(token_ids), cases[-1]['reference_ms']), flush=True)
        out_dir = out_root / name
        out_dir.mkdir(parents=True, exist_ok=True)
        doc = {
            'format': 'ghostane-embed-gemma-mlx-multitower-reference/1',
            'model': {'id': 'google/embeddinggemma-2', 'revision': 'f9972ac22e696a105c482202646979e33e4b5a1e', 'license': 'Apache-2.0'},
            'source': {
                'name': name, 'path': str(source_dir),
                'config_sha256': sha256_file(source_dir / 'config.json'),
                'model_safetensors_sha256': sha256_file(source_dir / 'model.safetensors'),
                'tokenizer_sha256': sha256_file(source_dir / 'tokenizer.json'),
                'quantization': config.get('quantization'),
                'dequantized_modules': len(dequant), 'dequantized_summary': summary,
            },
            'reference': {
                'profile': 'same-source-cpu-fp32-dequantized',
                'precision': 'FP32 CPU compute over every MLX affine weight dequantized on CPU as q*scale+bias (FP32); unquantized media BF16 weights equal the official checkpoint widened exactly to FP32',
                'torch': torch.__version__, 'transformers': transformers.__version__, 'numpy': np.__version__, 'device': 'cpu',
                'pooling': 'mean over all real evaluated rows of last_hidden_state', 'normalization': 'L2', 'dimensions': DIMENSIONS,
                'cosine_min': 0.995,
                'note': 'Same-source reference for quantized MLX sources; high-precision media weights are identical to official BF16 but text trunk is MLX quantized.',
            },
            'cases': cases,
            'elapsed_seconds': round(time.time() - started, 2),
        }
        out_path = out_dir / 'reference_cases.json'
        out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print('wrote %s (%d cases, %.1fs)' % (out_path, len(cases), doc['elapsed_seconds']), flush=True)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
