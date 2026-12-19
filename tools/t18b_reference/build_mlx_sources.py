#!/usr/bin/env python3
"""Build read-only MLX NVFP4 quantized EmbeddingGemma 2 text-trunk sources (T18b).

External reference tooling only: runs with an MLX Python environment (for example
/Volumes/外挂/cache/t17-mlx-venv/bin/python). Never part of the engine build or runtime.
Reads the official google/embeddinggemma-2 safetensors checkpoint read-only and applies
mlx.core.quantize(..., mode='nvfp4'|'mxfp4'|'mxfp8'|'affine') per module, writing read-only
config.json + model.safetensors + tokenizer.json directories under the external cache.
NVFP4 uses mode='nvfp4', bits=4, group_size=16, U32 packed FP4 E2M1 words, U8 FP8 E4M3FN
group scales and no biases. Optional per-module global_scale=true stores the tensor amax
as a scalar F32 "<module>.global_scale" tensor (mlx-lm NVFP4 convention) passed to
mx.quantize(..., global_scale=gs). Per-module overrides may mix nvfp4/mxfp4/mxfp8/affine
and false high-precision retention.
"""

import argparse
import hashlib
import json
import os
import shutil
import stat
import struct
import sys
import time
from pathlib import Path

OFFICIAL_CONFIG_SHA256 = 'b8f1e9931b57fbc054acdb445c41765d55b0074c58d145fa82839941ad1b5bb3'
OFFICIAL_MODEL_SHA256 = '197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79'
OFFICIAL_TOKENIZER_SHA256 = '4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4'

QUANTIZABLE_GLOBAL = ['language_model.embed_tokens', 'language_model.embedding_projection', 'language_model.ple.per_layer_model_projection']
QUANTIZABLE_LAYER = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj',
                     'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj',
                     'ple_block.per_layer_input_gate', 'ple_block.per_layer_projection']

def quantizable_modules():
    modules = list(QUANTIZABLE_GLOBAL)
    for layer in range(24):
        for suffix in QUANTIZABLE_LAYER:
            modules.append('language_model.layers.%d.%s' % (layer, suffix))
    return modules

# Default plain nvfp4-g16 with per-module overrides covering: false
# high-precision retention (embedding table and two linear modules), true
# explicit default, explicit nvfp4 object with global_scale=true, mxfp4/mxfp8
# switches and affine switches across group sizes 32/64/128 and bits 4/6/8.
MIXED_OVERRIDES = {
    'language_model.embed_tokens': False,
    'language_model.embedding_projection': {'group_size': 32, 'bits': 8, 'mode': 'mxfp8'},
    'language_model.ple.per_layer_model_projection': {'group_size': 64, 'bits': 6, 'mode': 'affine'},
    'language_model.layers.0.self_attn.q_proj': {'group_size': 16, 'bits': 4, 'mode': 'nvfp4', 'global_scale': True},
    'language_model.layers.0.self_attn.k_proj': {'group_size': 32, 'bits': 4, 'mode': 'mxfp4'},
    'language_model.layers.0.self_attn.v_proj': False,
    'language_model.layers.0.self_attn.o_proj': {'group_size': 32, 'bits': 4, 'mode': 'affine'},
    'language_model.layers.0.mlp.down_proj': {'group_size': 128, 'bits': 8, 'mode': 'affine'},
    'language_model.layers.1.mlp.gate_proj': {'group_size': 32, 'bits': 8, 'mode': 'mxfp8'},
    'language_model.layers.2.mlp.up_proj': True,
    'language_model.layers.5.self_attn.q_proj': {'group_size': 64, 'bits': 4, 'mode': 'affine'},
    'language_model.layers.5.self_attn.k_proj': {'group_size': 32, 'bits': 4, 'mode': 'mxfp4'},
    'language_model.layers.7.self_attn.q_proj': {'group_size': 32, 'bits': 8, 'mode': 'mxfp8'},
    'language_model.layers.23.self_attn.o_proj': False,
    'language_model.layers.23.mlp.down_proj': {'group_size': 128, 'bits': 4, 'mode': 'affine'},
}

def source_specs():
    return [
        {
            'name': 'uniform-nvfp4-g16',
            'description': 'uniform plain MLX nvfp4 (FP4 E2M1, FP8 E4M3FN group scales, group_size=16, no global_scale, no biases) on all 219 text-trunk quantizable modules',
            'quantization': {'group_size': 16, 'bits': 4, 'mode': 'nvfp4'},
            'overrides': {},
            'expected_source_dtype': 'mlx-nvfp4-g16',
        },
        {
            'name': 'uniform-nvfp4-g16-global-scale',
            'description': 'uniform MLX nvfp4 with per-module F32 global_scale=max|w| scalar tensor and FP8 E4M3FN group scales on all 219 text-trunk quantizable modules',
            'quantization': {'group_size': 16, 'bits': 4, 'mode': 'nvfp4', 'global_scale': True},
            'overrides': {},
            'expected_source_dtype': 'mlx-nvfp4-g16',
        },
        {
            'name': 'mixed-overrides',
            'description': 'default plain nvfp4-g16; embed_tokens/layer0 v_proj/layer23 o_proj kept BF16; layer0 q_proj nvfp4 with global_scale=true; mxfp4/mxfp8 overrides; affine g32/g64/g128 4/6/8-bit overrides; explicit true override',
            'quantization': {'group_size': 16, 'bits': 4, 'mode': 'nvfp4'},
            'overrides': MIXED_OVERRIDES,
            'expected_source_dtype': 'mlx-nvfp4-mixed',
        },
    ]

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()

def read_safetensors_header(path):
    with open(path, 'rb') as handle:
        header_len = struct.unpack('<Q', handle.read(8))[0]
        header = json.loads(handle.read(header_len))
        data_start = 8 + header_len
    return header, data_start

def read_tensor(handle, data_start, entry):
    handle.seek(data_start + entry['data_offsets'][0])
    return handle.read(entry['data_offsets'][1] - entry['data_offsets'][0])

def effective_rule(spec, module):
    overrides = spec['overrides']
    if module in overrides:
        value = overrides[module]
        if value is False:
            return None
        base = spec['quantization'] if value is True else value
    else:
        base = spec['quantization']
    rule = {
        'bits': base['bits'],
        'group_size': base['group_size'],
        'mode': base.get('mode', 'affine'),
        'global_scale': bool(base.get('global_scale', False)),
    }
    if rule['global_scale'] and rule['mode'] != 'nvfp4':
        raise SystemExit('global_scale=true is only valid for nvfp4 mode (%s)' % module)
    return rule

def scheme_key(mode, bits, group_size):
    if mode == 'affine':
        return '%dbit-g%d' % (bits, group_size)
    return '%s-g%d' % (mode, group_size)

def write_readonly(path):
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)

def build_source(mx, np, official_dir, out_root, spec):
    name = spec['name']
    dest = out_root / name
    if dest.exists():
        os.chmod(dest, 0o755)
        for root, dirs, files in os.walk(dest):
            os.chmod(root, 0o755)
            for f in files:
                os.chmod(os.path.join(root, f), 0o644)
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    config = json.loads((official_dir / 'config.json').read_text(encoding='utf-8'))
    quantization = dict(spec['quantization'])
    for module, value in spec['overrides'].items():
        quantization[module] = dict(value) if isinstance(value, dict) else value
    config['quantization'] = quantization
    config['quantization_config'] = json.loads(json.dumps(quantization))
    (dest / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    shutil.copyfile(official_dir / 'tokenizer.json', dest / 'tokenizer.json')

    header, data_start = read_safetensors_header(official_dir / 'model.safetensors')
    records = {}
    payload_path = dest / 'model.safetensors.payload.tmp'
    offset = 0
    quantized = []
    high_precision = []
    schemes = {}
    started = time.time()
    quantizable = set(quantizable_modules())
    with open(official_dir / 'model.safetensors', 'rb') as source, open(payload_path, 'wb') as payload:
        for tensor_name in sorted(k for k in header if k != '__metadata__' and k.startswith('language_model.')):
            entry = header[tensor_name]
            shape = entry['shape']
            dtype = entry['dtype']
            raw = read_tensor(source, data_start, entry)
            if tensor_name.endswith('.weight'):
                module = tensor_name[:-len('.weight')]
                rule = effective_rule(spec, module) if module in quantizable else None
            else:
                module = None
                rule = None
            if rule is None:
                records[tensor_name] = (dtype, shape, offset, len(raw))
                payload.write(raw)
                offset += len(raw)
                high_precision.append(tensor_name)
                continue
            bits, group_size, mode = rule['bits'], rule['group_size'], rule['mode']
            use_global_scale = rule['global_scale']
            if dtype != 'BF16':
                raise SystemExit('expected official BF16 text tensor, got %s for %s' % (dtype, tensor_name))
            rows, cols = shape
            if cols % group_size != 0:
                raise SystemExit('cols %d not divisible by group_size %d for %s' % (cols, group_size, module))
            x_np = np.frombuffer(raw, dtype=np.uint16).reshape(rows, cols)
            x = mx.array(x_np).view(mx.bfloat16)
            packed_cols = cols * bits // 32
            groups = cols // group_size
            schemes[scheme_key(mode, bits, group_size)] = schemes.get(scheme_key(mode, bits, group_size), 0) + 1
            if mode == 'affine':
                q, s, b = mx.quantize(x, group_size=group_size, bits=bits, mode='affine')
                mx.eval(q, s, b)
                mx.eval(s.view(mx.uint16), b.view(mx.uint16))
                qw = np.array(q)
                sw = np.array(s.view(mx.uint16))
                bw = np.array(b.view(mx.uint16))
                if qw.shape != (rows, packed_cols) or qw.dtype != np.uint32:
                    raise SystemExit('unexpected packed shape/dtype for %s: %s %s' % (module, qw.shape, qw.dtype))
                if sw.shape != (rows, groups) or bw.shape != (rows, groups):
                    raise SystemExit('unexpected scales/biases shape for %s: %s %s' % (module, sw.shape, bw.shape))
                tensor_specs = (('weight', qw, 'U32', [rows, packed_cols]),
                                ('scales', sw, 'BF16', [rows, groups]),
                                ('biases', bw, 'BF16', [rows, groups]))
                for suffix, arr, dt, shp in tensor_specs:
                    blob = arr.tobytes()
                    records[module + '.' + suffix] = (dt, shp, offset, len(blob))
                    payload.write(blob)
                    offset += len(blob)
                quantized.append({'module': module, 'bits': bits, 'group_size': group_size, 'mode': mode,
                                  'weight_shape': [rows, packed_cols], 'scales_shape': [rows, groups],
                                  'biases_shape': [rows, groups], 'weight_dtype': 'U32',
                                  'scales_dtype': 'BF16', 'biases_dtype': 'BF16', 'override': module in spec['overrides']})
            elif mode in ('mxfp4', 'mxfp8'):
                if (mode == 'mxfp4' and (bits != 4 or group_size != 32)) or (mode == 'mxfp8' and (bits != 8 or group_size != 32)):
                    raise SystemExit('invalid %s bits/group for %s' % (mode, module))
                q, s = mx.quantize(x, group_size=32, bits=bits, mode=mode)
                mx.eval(q, s)
                qw = np.array(q)
                sw = np.array(s)
                if qw.shape != (rows, packed_cols) or qw.dtype != np.uint32:
                    raise SystemExit('unexpected packed shape/dtype for %s: %s %s' % (module, qw.shape, qw.dtype))
                if sw.shape != (rows, groups) or sw.dtype != np.uint8:
                    raise SystemExit('unexpected scales shape/dtype for %s: %s %s' % (module, sw.shape, sw.dtype))
                if (sw == 0xFF).any():
                    raise SystemExit('MLX produced E8M0 NaN scale for %s' % module)
                tensor_specs = (('weight', qw, 'U32', [rows, packed_cols]),
                                ('scales', sw, 'U8', [rows, groups]))
                for suffix, arr, dt, shp in tensor_specs:
                    blob = arr.tobytes()
                    records[module + '.' + suffix] = (dt, shp, offset, len(blob))
                    payload.write(blob)
                    offset += len(blob)
                quantized.append({'module': module, 'bits': bits, 'group_size': group_size, 'mode': mode,
                                  'weight_shape': [rows, packed_cols], 'scales_shape': [rows, groups],
                                  'weight_dtype': 'U32', 'scales_dtype': 'U8', 'scale_encoding': 'ue8m0',
                                  'has_biases': False, 'override': module in spec['overrides']})
            elif mode == 'nvfp4':
                if bits != 4 or group_size != 16:
                    raise SystemExit('invalid nvfp4 bits/group for %s' % module)
                gs_value = None
                if use_global_scale:
                    gs = mx.max(mx.abs(x)).astype(mx.float32)
                    mx.eval(gs)
                    gs_value = float(gs)
                    q, s = mx.quantize(x, group_size=16, bits=4, mode='nvfp4', global_scale=gs)
                else:
                    q, s = mx.quantize(x, group_size=16, bits=4, mode='nvfp4')
                mx.eval(q, s)
                qw = np.array(q)
                sw = np.array(s)
                if qw.shape != (rows, packed_cols) or qw.dtype != np.uint32:
                    raise SystemExit('unexpected packed shape/dtype for %s: %s %s' % (module, qw.shape, qw.dtype))
                if sw.shape != (rows, groups) or sw.dtype != np.uint8:
                    raise SystemExit('unexpected scales shape/dtype for %s: %s %s' % (module, sw.shape, sw.dtype))
                if ((sw == 0x7F) | (sw == 0xFF)).any():
                    raise SystemExit('MLX produced E4M3FN NaN scale for %s' % module)
                tensor_specs = [('weight', qw, 'U32', [rows, packed_cols]),
                                ('scales', sw, 'U8', [rows, groups])]
                if use_global_scale:
                    gsw = np.asarray(gs_value, dtype=np.float32).reshape(())
                    tensor_specs.append(('global_scale', gsw, 'F32', []))
                for suffix, arr, dt, shp in tensor_specs:
                    blob = arr.tobytes()
                    records[module + '.' + suffix] = (dt, shp, offset, len(blob))
                    payload.write(blob)
                    offset += len(blob)
                entry = {'module': module, 'bits': bits, 'group_size': group_size, 'mode': mode,
                         'weight_shape': [rows, packed_cols], 'scales_shape': [rows, groups],
                         'weight_dtype': 'U32', 'scales_dtype': 'U8', 'scale_encoding': 'e4m3fn',
                         'has_biases': False, 'has_global_scale': use_global_scale,
                         'override': module in spec['overrides']}
                if use_global_scale:
                    entry['global_scale_dtype'] = 'F32'
                    entry['global_scale_shape'] = []
                    entry['global_scale_value'] = gs_value
                quantized.append(entry)
            else:
                raise SystemExit('unsupported mode %s in T18b generator' % mode)
    header_out = {'__metadata__': {'format': 'mlx'}}
    for tensor_name in sorted(records):
        dtype_out, shape, toff, size = records[tensor_name]
        header_out[tensor_name] = {'dtype': dtype_out, 'shape': shape, 'data_offsets': [toff, toff + size]}
    header_bytes = json.dumps(header_out, separators=(',', ':')).encode('utf-8')
    final_path = dest / 'model.safetensors'
    with open(final_path, 'wb') as out, open(payload_path, 'rb') as payload:
        out.write(struct.pack('<Q', len(header_bytes)))
        out.write(header_bytes)
        shutil.copyfileobj(payload, out, 1 << 20)
    payload_path.unlink()
    for f in ('config.json', 'model.safetensors', 'tokenizer.json'):
        write_readonly(dest / f)
    os.chmod(dest, 0o555)
    record = {
        'name': name,
        'description': spec['description'],
        'path': str(dest),
        'expected_source_dtype': spec['expected_source_dtype'],
        'quantization': spec['quantization'],
        'overrides': spec['overrides'],
        'schemes': schemes,
        'files': {f: {'bytes': (dest / f).stat().st_size, 'sha256': sha256_file(dest / f)} for f in ('config.json', 'model.safetensors', 'tokenizer.json')},
        'tensor_count': len(records),
        'quantized_tensor_count': len(quantized),
        'quantized_module_count': len(quantized),
        'quantized_modules': quantized,
        'high_precision_tensor_count': len(high_precision),
        'high_precision_weights': [t for t in high_precision if t.endswith('.weight')],
        'elapsed_seconds': round(time.time() - started, 3),
        'mlx_version': mx.__version__,
    }
    print('built %s: %d tensors, %d quantized modules, schemes=%s, %.1f MiB in %.1fs' % (
        name, len(records), len(quantized), schemes,
        (dest / 'model.safetensors').stat().st_size / (1 << 20), record['elapsed_seconds']), flush=True)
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
    if sha256_file(official_dir / 'config.json') != OFFICIAL_CONFIG_SHA256:
        raise SystemExit('official config.json hash mismatch')
    if sha256_file(official_dir / 'model.safetensors') != OFFICIAL_MODEL_SHA256:
        raise SystemExit('official model.safetensors hash mismatch')
    if sha256_file(official_dir / 'tokenizer.json') != OFFICIAL_TOKENIZER_SHA256:
        raise SystemExit('official tokenizer.json hash mismatch')
    import mlx.core as mx
    import numpy as np
    manifest_path = out_root / 'manifest.json'
    existing = {}
    if manifest_path.exists():
        prior = json.loads(manifest_path.read_text(encoding='utf-8'))
        existing = {s['name']: s for s in prior.get('sources', [])}
    for spec in source_specs():
        if args.only and spec['name'] not in args.only:
            continue
        existing[spec['name']] = build_source(mx, np, official_dir, out_root, spec)
    manifest = {
        'format': 'ghostane-t18b-mlx-nvfp4-sources/1',
        'generator': 'tools/t18b_reference/build_mlx_sources.py',
        'official_dir': str(official_dir),
        'official_hashes': {'config.json': OFFICIAL_CONFIG_SHA256, 'model.safetensors': OFFICIAL_MODEL_SHA256, 'tokenizer.json': OFFICIAL_TOKENIZER_SHA256},
        'mlx_version': mx.__version__,
        'python': sys.version,
        'sources': [existing[s['name']] for s in source_specs() if s['name'] in existing],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('wrote %s (%d sources)' % (manifest_path, len(manifest['sources'])))

if __name__ == '__main__':
    raise SystemExit(main())
