#!/usr/bin/env python3
"""Build read-only MLX NVFP4 quantized WeMM-Embedding-Omni-0.9B text packs (T53b2).

External reference tooling only: runs with an MLX Python environment (for example
/Volumes/外挂/cache/t17-mlx-venv/bin/python). Never part of the engine build or runtime.
Reads the official WeMM checkpoint read-only, applies mlx.core.quantize with
mode='nvfp4' (FP4 E2M1 packed U32 weights, FP8 E4M3FN U8 group scales every
group_size=16 columns, optional scalar F32 global_scale=max|w| stored as
"<module>.global_scale", no biases) or mxfp4/mxfp8/affine overrides to the
configured WeMM text-trunk modules (or keeps BF16 for per-module false
overrides), and writes text-only MLX directories (config.json,
config_sentence_transformers.json, model.safetensors, tokenizer.json).
Large generated weights stay under an external cache directory and are not committed.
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

OFFICIAL_CONFIG_SHA256 = '10311c0ed6d37e1f48528f5b16bcf23166bd9b26bbb0c1797747948bdf696939'
OFFICIAL_SENTENCE_CONFIG_SHA256 = 'e6b3f196dca5c86a1d19bf9b60c1171793bd383ce2b4587701228ac8c0d37e87'
OFFICIAL_MODEL_SHA256 = '31da1f3998c44fb90a5bcd4ae3be6c99ccfbaa96f36fb33f928cc52b91d93e34'
OFFICIAL_TOKENIZER_SHA256 = '40e444c744512f423da4c8443c47c21e22ff76056ba4e9796a81c04c13a9daf0'

MIXED_OVERRIDES = {
    'model.language_model.embed_tokens': False,
    'model.language_model.layers.0.linear_attn.in_proj_qkv': {'group_size': 32, 'bits': 8, 'mode': 'mxfp8'},
    'model.language_model.layers.0.linear_attn.in_proj_z': {'group_size': 128, 'bits': 8, 'mode': 'affine'},
    'model.language_model.layers.0.linear_attn.in_proj_b': {'group_size': 16, 'bits': 4, 'mode': 'nvfp4', 'global_scale': True},
    'model.language_model.layers.0.linear_attn.in_proj_a': False,
    'model.language_model.layers.0.linear_attn.out_proj': {'group_size': 32, 'bits': 4, 'mode': 'affine'},
    'model.language_model.layers.0.mlp.gate_proj': {'group_size': 64, 'bits': 4, 'mode': 'affine'},
    'model.language_model.layers.0.mlp.up_proj': {'group_size': 32, 'bits': 4, 'mode': 'mxfp4'},
    'model.language_model.layers.0.mlp.down_proj': {'group_size': 128, 'bits': 8, 'mode': 'affine'},
    'model.language_model.layers.1.mlp.gate_proj': {'group_size': 32, 'bits': 8, 'mode': 'mxfp8'},
    'model.language_model.layers.3.self_attn.q_proj': {'group_size': 16, 'bits': 4, 'mode': 'nvfp4', 'global_scale': True},
    'model.language_model.layers.3.self_attn.k_proj': {'group_size': 32, 'bits': 4, 'mode': 'mxfp4'},
    'model.language_model.layers.3.self_attn.v_proj': False,
    'model.language_model.layers.3.self_attn.o_proj': {'group_size': 32, 'bits': 4, 'mode': 'affine'},
    'model.language_model.layers.3.mlp.down_proj': {'group_size': 128, 'bits': 8, 'mode': 'affine'},
    'model.language_model.layers.7.self_attn.q_proj': True,
    'model.language_model.layers.23.self_attn.o_proj': False,
    'model.language_model.layers.23.mlp.down_proj': {'group_size': 128, 'bits': 4, 'mode': 'affine'},
}


def quantizable_modules(layer_types):
    modules = ['model.language_model.embed_tokens']
    for layer, layer_type in enumerate(layer_types):
        base = 'model.language_model.layers.%d.' % layer
        if layer_type == 'linear_attention':
            suffixes = ['linear_attn.in_proj_qkv', 'linear_attn.in_proj_z', 'linear_attn.in_proj_b',
                        'linear_attn.in_proj_a', 'linear_attn.out_proj']
        elif layer_type == 'full_attention':
            suffixes = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj']
        else:
            raise SystemExit('unsupported layer type %r' % layer_type)
        modules.extend(base + suffix for suffix in suffixes)
        modules.extend(base + suffix for suffix in ('mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj'))
    return modules


def source_specs():
    return [{
        'name': 'uniform-nvfp4-g16',
        'description': 'uniform plain MLX NVFP4 (FP4 E2M1 packed U32 weights, FP8 E4M3FN group scales every group_size=16 columns, no global_scale, no biases) on all 187 WeMM text-trunk quantizable modules',
        'quantization': {'group_size': 16, 'bits': 4, 'mode': 'nvfp4'},
        'overrides': {},
        'expected_source_dtype': 'mlx-nvfp4-g16',
    }, {
        'name': 'uniform-nvfp4-g16-global-scale',
        'description': 'uniform MLX NVFP4 with per-module scalar F32 global_scale=max|w| (mlx-lm NVFP4 convention) and FP8 E4M3FN group scales every group_size=16 columns on all 187 WeMM text-trunk quantizable modules',
        'quantization': {'group_size': 16, 'bits': 4, 'mode': 'nvfp4', 'global_scale': True},
        'overrides': {},
        'expected_source_dtype': 'mlx-nvfp4-g16',
    }, {
        'name': 'mixed-overrides',
        'description': 'default plain nvfp4-g16; BF16 kept for embed_tokens, layer0 in_proj_a, layer3 v_proj and layer23 o_proj; nvfp4 with global_scale=true for layer0 in_proj_b and layer3 q_proj; mxfp8 overrides for layer0 in_proj_qkv and layer1 gate_proj; mxfp4 overrides for layer0 up_proj and layer3 k_proj; affine g32/g64/g128 4/8-bit overrides; explicit true override for layer7 q_proj',
        'quantization': {'group_size': 16, 'bits': 4, 'mode': 'nvfp4'},
        'overrides': MIXED_OVERRIDES,
        'expected_source_dtype': 'mlx-nvfp4-mixed',
    }]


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


def remove_existing(dest):
    if not dest.exists():
        return
    os.chmod(dest, 0o755)
    for root, dirs, files in os.walk(dest):
        os.chmod(root, 0o755)
        for name in files:
            os.chmod(os.path.join(root, name), 0o644)
    shutil.rmtree(dest)


def build_source(mx, np, official_dir, out_root, spec):
    name = spec['name']
    dest = out_root / name
    remove_existing(dest)
    dest.mkdir(parents=True)
    config = json.loads((official_dir / 'config.json').read_text(encoding='utf-8'))
    layer_types = config['text_config']['layer_types']
    quantizable = set(quantizable_modules(layer_types))
    for key in spec['overrides']:
        if key not in quantizable:
            raise SystemExit('override %s is not a quantizable WeMM text module' % key)
    quantization = dict(spec['quantization'])
    for module, value in spec['overrides'].items():
        quantization[module] = dict(value) if isinstance(value, dict) else value
    config['quantization'] = quantization
    config['quantization_config'] = json.loads(json.dumps(quantization))
    (dest / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    shutil.copyfile(official_dir / 'tokenizer.json', dest / 'tokenizer.json')
    shutil.copyfile(official_dir / 'config_sentence_transformers.json', dest / 'config_sentence_transformers.json')

    header, data_start = read_safetensors_header(official_dir / 'model.safetensors')
    records = {}
    payload_path = dest / 'model.safetensors.payload.tmp'
    offset = 0
    quantized = []
    high_precision = []
    schemes = {}
    started = time.time()
    text_names = sorted(k for k in header if k != '__metadata__' and k.startswith('model.language_model.'))
    if len(text_names) != 320:
        raise SystemExit('expected 320 official WeMM text-trunk tensors, got %d' % len(text_names))
    with open(official_dir / 'model.safetensors', 'rb') as source, open(payload_path, 'wb') as payload:
        for tensor_name in text_names:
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
                for suffix, arr, dt, shp in (('weight', qw, 'U32', [rows, packed_cols]),
                                             ('scales', sw, 'BF16', [rows, groups]),
                                             ('biases', bw, 'BF16', [rows, groups])):
                    blob = arr.tobytes()
                    records[module + '.' + suffix] = (dt, shp, offset, len(blob))
                    payload.write(blob)
                    offset += len(blob)
                quantized.append({'module': module, 'bits': bits, 'group_size': group_size, 'mode': mode,
                                  'weight_shape': [rows, packed_cols], 'scales_shape': [rows, groups],
                                  'biases_shape': [rows, groups], 'weight_dtype': 'U32',
                                  'scales_dtype': 'BF16', 'biases_dtype': 'BF16',
                                  'override': module in spec['overrides']})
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
                for suffix, arr, dt, shp in (('weight', qw, 'U32', [rows, packed_cols]),
                                             ('scales', sw, 'U8', [rows, groups])):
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
                item = {'module': module, 'bits': bits, 'group_size': group_size, 'mode': mode,
                        'weight_shape': [rows, packed_cols], 'scales_shape': [rows, groups],
                        'weight_dtype': 'U32', 'scales_dtype': 'U8', 'scale_encoding': 'e4m3fn',
                        'has_biases': False, 'has_global_scale': use_global_scale,
                        'override': module in spec['overrides']}
                if use_global_scale:
                    item['global_scale_dtype'] = 'F32'
                    item['global_scale_shape'] = []
                    item['global_scale_value'] = gs_value
                quantized.append(item)
            else:
                raise SystemExit('unsupported mode %s in T53b2 generator' % mode)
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
    files = ('config.json', 'config_sentence_transformers.json', 'model.safetensors', 'tokenizer.json')
    for f in files:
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
        'files': {f: {'bytes': (dest / f).stat().st_size, 'sha256': sha256_file(dest / f)} for f in files},
        'tensor_count': len(records),
        'quantized_tensor_count': sum(3 if m.get('has_global_scale') and m['mode'] == 'nvfp4' else
                                      (3 if m['mode'] == 'affine' else 2) for m in quantized),
        'quantized_module_count': len(quantized),
        'nvfp4_global_scale_module_count': sum(1 for m in quantized if m['mode'] == 'nvfp4' and m.get('has_global_scale')),
        'quantized_modules': quantized,
        'high_precision_tensor_count': len(high_precision),
        'high_precision_weights': sorted(t for t in high_precision if t.endswith('.weight')),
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
    checks = {'config.json': OFFICIAL_CONFIG_SHA256,
              'config_sentence_transformers.json': OFFICIAL_SENTENCE_CONFIG_SHA256,
              'model.safetensors': OFFICIAL_MODEL_SHA256,
              'tokenizer.json': OFFICIAL_TOKENIZER_SHA256}
    for name, expected in checks.items():
        if sha256_file(official_dir / name) != expected:
            raise SystemExit('official %s hash mismatch' % name)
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
        'format': 'ghostane-t53b2-wemm-mlx-nvfp4-sources/1',
        'generator': 'tools/t53b2_reference/build_mlx_sources.py',
        'official_dir': str(official_dir),
        'official_revision': 'tencent/WeMM-Embedding-Omni-0.9B@027287f57de3d701f73361bfd35a141c997ebd81',
        'official_hashes': checks,
        'mlx_version': mx.__version__,
        'python': sys.version,
        'sources': [existing[s['name']] for s in source_specs() if s['name'] in existing],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('wrote %s (%d sources)' % (manifest_path, len(manifest['sources'])))


if __name__ == '__main__':
    raise SystemExit(main())
