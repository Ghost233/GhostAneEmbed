#!/usr/bin/env python3
"""Build read-only external MLX multi-tower EmbeddingGemma 2 sources (T54c2 evidence).

External reference tooling only: never part of the engine build or runtime. Run
with an MLX Python environment (for example the T17 MLX venv) against the
official read-only google/embeddinggemma-2 checkpoint. It quantizes language,
vision and audio 2-D linear/embedding weights with mlx.core.quantize following
each source's config.quantization group rules and writes read-only MLX
directories (config.json, model.safetensors, tokenizer.json). Derived
rejection fixtures are produced from the full affine source without modifying
the official or existing read-only inputs.
"""

import argparse
import copy
import hashlib
import json
import os
import shutil
import stat
import struct
import time
from pathlib import Path

OFFICIAL_CONFIG_SHA256 = 'b8f1e9931b57fbc054acdb445c41765d55b0074c58d145fa82839941ad1b5bb3'
OFFICIAL_MODEL_SHA256 = '197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79'
OFFICIAL_TOKENIZER_SHA256 = '4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4'

TEXT_GLOBAL = ['language_model.embed_tokens', 'language_model.embedding_projection', 'language_model.ple.per_layer_model_projection']
TEXT_LAYER = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj', 'ple_block.per_layer_input_gate', 'ple_block.per_layer_projection']

def text_modules():
    out = list(TEXT_GLOBAL)
    for layer in range(24):
        for suffix in TEXT_LAYER:
            out.append('language_model.layers.%d.%s' % (layer, suffix))
    return out

def read_header(path):
    with open(path, 'rb') as handle:
        header_len = struct.unpack('<Q', handle.read(8))[0]
        header = json.loads(handle.read(header_len))
        data_start = 8 + header_len
    return header, data_start

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()

def quantizable_media_modules(official_model):
    header, _ = read_header(official_model)
    vision, audio = [], []
    others = set(text_modules())
    for name in sorted(k for k in header if k != '__metadata__'):
        entry = header[name]
        if not name.endswith('.weight') or len(entry.get('shape', [])) != 2:
            continue
        module = name[:-len('.weight')]
        if name.startswith(('vision_tower.', 'embed_vision.')):
            vision.append(module)
        elif name.startswith(('audio_tower.', 'embed_audio.')):
            audio.append(module)
        elif name.startswith('language_model.'):
            others.discard(module)
    return vision, audio

def source_specs(vision_modules, audio_modules):
    per_tower_overrides = {}
    for module in vision_modules:
        per_tower_overrides[module] = {'group_size': 32, 'bits': 8, 'mode': 'affine'}
    for module in audio_modules:
        per_tower_overrides[module] = {'group_size': 128, 'bits': 4, 'mode': 'affine'}
    return [
        {
            'name': 'all-affine-4bit-g64',
            'description': 'all 219 language + 114 vision + 135 audio quantizable modules in MLX affine 4-bit group_size=64',
            'quantization': {'group_size': 64, 'bits': 4, 'mode': 'affine'},
            'overrides': {},
            'quantize_media': True,
            'expected': {
                'text': {'source_dtype': 'mlx-affine-4bit-g64', 'quantized': 219, 'high_precision': 0},
                'vision': {'source_dtype': 'mlx-affine-4bit-g64', 'quantized': 114, 'high_precision': 0},
                'audio': {'source_dtype': 'mlx-affine-4bit-g64', 'quantized': 135, 'high_precision': 0},
            },
        },
        {
            'name': 'per-tower-mixed',
            'description': 'per-tower group config: text affine 4-bit g64; vision affine 8-bit g32; audio affine 4-bit g128 via explicit per-module overrides',
            'quantization': {'group_size': 64, 'bits': 4, 'mode': 'affine'},
            'overrides': per_tower_overrides,
            'quantize_media': True,
            'expected': {
                'text': {'source_dtype': 'mlx-affine-4bit-g64', 'quantized': 219, 'high_precision': 0},
                'vision': {'source_dtype': 'mlx-affine-8bit-g32', 'quantized': 114, 'high_precision': 0},
                'audio': {'source_dtype': 'mlx-affine-4bit-g128', 'quantized': 135, 'high_precision': 0},
            },
        },
        {
            'name': 'media-high-precision',
            'description': 'text MLX affine 4-bit g64; vision and audio weights kept high-precision BF16 (unlisted media modules inferred from stored dtype)',
            'quantization': {'group_size': 64, 'bits': 4, 'mode': 'affine'},
            'overrides': {},
            'quantize_media': False,
            'expected': {
                'text': {'source_dtype': 'mlx-affine-4bit-g64', 'quantized': 219, 'high_precision': 0},
                'vision': {'source_dtype': 'mlx-bf16', 'quantized': 0, 'high_precision': 114},
                'audio': {'source_dtype': 'mlx-bf16', 'quantized': 0, 'high_precision': 135},
            },
        },
    ]

def write_readonly(path):
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

def make_writable_tree(root):
    if not root.exists():
        return
    os.chmod(root, 0o755)
    for current, dirs, files in os.walk(root):
        os.chmod(current, 0o755)
        for name in files:
            os.chmod(os.path.join(current, name), 0o644)

def build_full_source(mx, np, official_dir, out_root, spec, quantizable_media):
    dest = out_root / spec['name']
    if dest.exists():
        make_writable_tree(dest)
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    config = json.loads((official_dir / 'config.json').read_text(encoding='utf-8'))
    quantization = dict(spec['quantization'])
    for module, value in spec['overrides'].items():
        quantization[module] = copy.deepcopy(value)
    config['quantization'] = quantization
    config['quantization_config'] = copy.deepcopy(quantization)
    (dest / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    shutil.copyfile(official_dir / 'tokenizer.json', dest / 'tokenizer.json')
    header, data_start = read_header(official_dir / 'model.safetensors')
    all_quantizable = set(text_modules()) | set(quantizable_media)
    quantizable = set(text_modules())
    if spec['quantize_media']:
        quantizable |= quantizable_media
    overrides = spec['overrides']
    payload_path = dest / 'model.safetensors.payload.tmp'
    records = {}
    stats = {'quantized_modules': {}, 'high_precision_modules': {}, 'quantized': [], 'high_precision_media_weights': []}
    offset = 0
    started = time.time()
    with open(official_dir / 'model.safetensors', 'rb') as source, open(payload_path, 'wb') as payload:
        for name in sorted(k for k in header if k != '__metadata__'):
            entry = header[name]
            shape, dtype = entry['shape'], entry['dtype']
            source.seek(data_start + entry['data_offsets'][0])
            raw = source.read(entry['data_offsets'][1] - entry['data_offsets'][0])
            module = name[:-len('.weight')] if name.endswith('.weight') else None
            rule = None
            if module in quantizable:
                if module in overrides:
                    value = overrides[module]
                    rule = None if value is False else (value['bits'], value['group_size'], value.get('mode', 'affine'))
                else:
                    q = spec['quantization']
                    rule = (q['bits'], q['group_size'], q.get('mode', 'affine'))
            if rule is None:
                records[name] = (dtype, shape, offset, len(raw))
                payload.write(raw)
                offset += len(raw)
                if module is not None:
                    tower = 'vision' if name.startswith(('vision_tower.', 'embed_vision.')) else ('audio' if name.startswith(('audio_tower.', 'embed_audio.')) else 'text')
                    if module in all_quantizable:
                        stats['high_precision_modules'][tower] = stats['high_precision_modules'].get(tower, 0) + 1
                    if tower != 'text':
                        stats['high_precision_media_weights'].append(name)
                continue
            bits, group_size, mode = rule
            if mode != 'affine':
                raise SystemExit('only affine supported in T54c2 source builder')
            if dtype != 'BF16':
                raise SystemExit('expected official BF16 tensor, got %s for %s' % (dtype, name))
            rows, cols = shape
            if cols % group_size != 0:
                raise SystemExit('cols %d not divisible by group_size %d for %s' % (cols, group_size, module))
            x_np = np.frombuffer(raw, dtype=np.uint16).reshape(rows, cols)
            x = mx.array(x_np).view(mx.bfloat16)
            q, s, b = mx.quantize(x, group_size=group_size, bits=bits, mode=mode)
            mx.eval(q, s, b)
            qw = np.array(q)
            sw = np.array(s.view(mx.uint16))
            bw = np.array(b.view(mx.uint16))
            packed_cols = cols * bits // 32
            groups = cols // group_size
            if qw.shape != (rows, packed_cols) or qw.dtype != np.uint32:
                raise SystemExit('unexpected packed shape/dtype for %s: %s %s' % (module, qw.shape, qw.dtype))
            if sw.shape != (rows, groups) or bw.shape != (rows, groups):
                raise SystemExit('unexpected scales/biases shape for %s: %s %s' % (module, sw.shape, bw.shape))
            for suffix, arr, dt, shp in (('weight', qw, 'U32', [rows, packed_cols]),
                                         ('scales', sw, 'BF16', [rows, groups]),
                                         ('biases', bw, 'BF16', [rows, groups])):
                blob = arr.tobytes()
                records[module + '.' + suffix] = (dt, shp, offset, len(blob))
                payload.write(blob)
                offset += len(blob)
            tower = 'vision' if name.startswith(('vision_tower.', 'embed_vision.')) else ('audio' if name.startswith(('audio_tower.', 'embed_audio.')) else 'text')
            stats['quantized_modules'][tower] = stats['quantized_modules'].get(tower, 0) + 1
            stats['quantized'].append({'module': module, 'tower': tower, 'bits': bits, 'group_size': group_size, 'mode': mode,
                                       'weight_shape': [rows, packed_cols], 'scales_shape': [rows, groups],
                                       'override': module in overrides})
    header_out = {'__metadata__': {'format': 'mlx'}}
    for name in sorted(records):
        dtype_out, shape, toff, size = records[name]
        header_out[name] = {'dtype': dtype_out, 'shape': shape, 'data_offsets': [toff, toff + size]}
    header_bytes = json.dumps(header_out, separators=(',', ':')).encode('utf-8')
    with open(dest / 'model.safetensors', 'wb') as out, open(payload_path, 'rb') as payload:
        out.write(struct.pack('<Q', len(header_bytes)))
        out.write(header_bytes)
        shutil.copyfileobj(payload, out, 1 << 20)
    payload_path.unlink()
    for name in ('config.json', 'model.safetensors', 'tokenizer.json'):
        write_readonly(dest / name)
    os.chmod(dest, 0o555)
    record = {
        'name': spec['name'],
        'description': spec['description'],
        'path': str(dest),
        'expected': spec['expected'],
        'actual': {
            'quantized_modules': stats['quantized_modules'],
            'high_precision_modules': stats['high_precision_modules'],
            'tensor_count': len(records),
        },
        'quantization': spec['quantization'],
        'override_count': len(overrides),
        'files': {f: {'bytes': (dest / f).stat().st_size, 'sha256': sha256_file(dest / f)} for f in ('config.json', 'model.safetensors', 'tokenizer.json')},
        'quantized_modules': stats['quantized'],
        'high_precision_media_weight_count': len(stats['high_precision_media_weights']),
        'elapsed_seconds': round(time.time() - started, 3),
        'mlx_version': mx.__version__,
    }
    print('built %s: %d tensors, quantized=%s, high_precision=%s, %.1f MiB in %.1fs' % (
        spec['name'], len(records), stats['quantized_modules'], stats['high_precision_modules'],
        (dest / 'model.safetensors').stat().st_size / (1 << 20), record['elapsed_seconds']), flush=True)
    return record

def derive_source(out_root, source_name, dest_name, description, keep_prefixes=None, drop_names=(), patches=None, config_quant_patch=None):
    src = out_root / source_name
    dest = out_root / dest_name
    if dest.exists():
        make_writable_tree(dest)
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    config = json.loads((src / 'config.json').read_text(encoding='utf-8'))
    if config_quant_patch:
        config_quant_patch(config['quantization'])
        config['quantization_config'] = copy.deepcopy(config['quantization'])
    (dest / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    shutil.copyfile(src / 'tokenizer.json', dest / 'tokenizer.json')
    header, data_start = read_header(src / 'model.safetensors')
    selected = []
    for name in sorted(k for k in header if k != '__metadata__'):
        if keep_prefixes is not None and not name.startswith(tuple(keep_prefixes)):
            continue
        if name in drop_names:
            continue
        selected.append(name)
    records = {}
    offset = 0
    payload_path = dest / 'model.safetensors.payload.tmp'
    with open(src / 'model.safetensors', 'rb') as source, open(payload_path, 'wb') as payload:
        for name in selected:
            entry = header[name]
            source.seek(data_start + entry['data_offsets'][0])
            raw = source.read(entry['data_offsets'][1] - entry['data_offsets'][0])
            if patches and name in patches:
                raw = patches[name](raw)
            records[name] = (entry['dtype'], entry['shape'], offset, len(raw))
            payload.write(raw)
            offset += len(raw)
    header_out = {'__metadata__': {'format': 'mlx'}}
    for name in sorted(records):
        dtype_out, shape, toff, size = records[name]
        header_out[name] = {'dtype': dtype_out, 'shape': shape, 'data_offsets': [toff, toff + size]}
    header_bytes = json.dumps(header_out, separators=(',', ':')).encode('utf-8')
    with open(dest / 'model.safetensors', 'wb') as out, open(payload_path, 'rb') as payload:
        out.write(struct.pack('<Q', len(header_bytes)))
        out.write(header_bytes)
        shutil.copyfileobj(payload, out, 1 << 20)
    payload_path.unlink()
    for name in ('config.json', 'model.safetensors', 'tokenizer.json'):
        write_readonly(dest / name)
    os.chmod(dest, 0o555)
    record = {
        'name': dest_name,
        'description': description,
        'path': str(dest),
        'derived_from': source_name,
        'files': {f: {'bytes': (dest / f).stat().st_size, 'sha256': sha256_file(dest / f)} for f in ('config.json', 'model.safetensors', 'tokenizer.json')},
        'tensor_count': len(records),
    }
    print('derived %s from %s: %d tensors' % (dest_name, source_name, len(records)), flush=True)
    return record

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official-dir', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--only', action='append', default=[])
    args = parser.parse_args()
    official_dir = Path(args.official_dir).resolve()
    out_root = Path(args.out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    os.chmod(out_root, 0o755)
    if sha256_file(official_dir / 'config.json') != OFFICIAL_CONFIG_SHA256:
        raise SystemExit('official config.json hash mismatch')
    if sha256_file(official_dir / 'model.safetensors') != OFFICIAL_MODEL_SHA256:
        raise SystemExit('official model.safetensors hash mismatch')
    if sha256_file(official_dir / 'tokenizer.json') != OFFICIAL_TOKENIZER_SHA256:
        raise SystemExit('official tokenizer.json hash mismatch')
    import mlx.core as mx
    import numpy as np
    vision_modules, audio_modules = quantizable_media_modules(official_dir / 'model.safetensors')
    if len(vision_modules) != 114 or len(audio_modules) != 135:
        raise SystemExit('unexpected media quantizable inventory: vision=%d audio=%d' % (len(vision_modules), len(audio_modules)))
    specs = source_specs(vision_modules, audio_modules)
    manifest_path = out_root / 'manifest.json'
    manifest = {'format': 'ghostane-embed-gemma-mlx-multitower-sources/1', 'purpose': 'T54c2 read-only external MLX multi-tower test sources',
                'model': {'id': 'google/embeddinggemma-2', 'revision': 'f9972ac22e696a105c482202646979e33e4b5a1e', 'license': 'Apache-2.0'},
                'official': {'config.json': OFFICIAL_CONFIG_SHA256, 'model.safetensors': OFFICIAL_MODEL_SHA256, 'tokenizer.json': OFFICIAL_TOKENIZER_SHA256},
                'inventory': {'text_quantizable': 219, 'vision_quantizable': len(vision_modules), 'audio_quantizable': len(audio_modules), 'vision_modules': vision_modules, 'audio_modules': audio_modules},
                'sources': {}, 'derived': []}
    if manifest_path.exists():
        os.chmod(manifest_path, 0o644)
        old = json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest['sources'] = old.get('sources', {})
        manifest['derived'] = old.get('derived', [])
    quantizable_media = set(vision_modules) | set(audio_modules)
    for spec in specs:
        if args.only and spec['name'] not in args.only:
            continue
        manifest['sources'][spec['name']] = build_full_source(mx, np, official_dir, out_root, spec, quantizable_media)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    derived_specs = [
        {'name': 'vision-only-mlx', 'description': 'text+vision weights only (audio tower entirely absent; config has global default but no audio module overrides)', 'keep_prefixes': ['language_model.', 'vision_tower.', 'embed_vision.']},
        {'name': 'audio-only-mlx', 'description': 'text+audio weights only (vision tower entirely absent)', 'keep_prefixes': ['language_model.', 'audio_tower.', 'embed_audio.']},
        {'name': 'partial-vision-mlx', 'description': 'vision tower incomplete: one canonical vision biases tensor removed', 'drop_names': ['vision_tower.patch_embedder.input_proj.biases']},
        {'name': 'partial-audio-mlx', 'description': 'audio tower incomplete: one canonical clipped-linear biases tensor removed', 'drop_names': ['audio_tower.layers.0.self_attn.q_proj.linear.biases']},
        {'name': 'corrupt-vision-scales-mlx', 'description': 'vision affine scales contain a BF16 NaN in a header-valid tensor (lazy conversion must reject non-finite)',
         'patches': {'vision_tower.encoder.layers.0.self_attn.q_proj.linear.scales': lambda raw: struct.pack('<H', 0x7FC0) + raw[2:]}},
        {'name': 'mismatch-override-mlx', 'description': 'config explicitly disables quantization for a vision module whose stored tensors are packed U32/scales/biases',
         'config_quant_patch': lambda q: q.__setitem__('vision_tower.encoder.layers.0.self_attn.q_proj.linear', False)},
    ]
    if any(s['name'] in args.only for s in derived_specs) or not args.only:
        if 'all-affine-4bit-g64' not in manifest['sources']:
            raise SystemExit('derived fixtures require all-affine-4bit-g64 source')
        names = [d['name'] for d in manifest['derived']]
        for d in derived_specs:
            if args.only and d['name'] not in args.only:
                continue
            rec = derive_source(out_root, 'all-affine-4bit-g64', d['name'], d['description'], keep_prefixes=d.get('keep_prefixes'), drop_names=set(d.get('drop_names', [])), patches=d.get('patches'), config_quant_patch=d.get('config_quant_patch'))
            if d['name'] in names:
                manifest['derived'][names.index(d['name'])] = rec
            else:
                manifest['derived'].append(rec)
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    write_readonly(manifest_path)
    os.chmod(out_root, 0o555)
    print('wrote %s' % manifest_path)

if __name__ == '__main__':
    main()
