#!/usr/bin/env python3
"""Generate read-only high-precision WeMM GGUF text-pack test sources (external).

Reads the official read-only tencent/WeMM-Embedding-Omni-0.9B BF16 safetensors
weights and an official WeMM GGUF language file as the metadata/tokenizer
template, emits F16 and BF16 GGUF v3 text packs with llama.cpp qwen35 tensor
names and the same per-tensor semantic transforms as official language files:
  - 2-D weights/embedding: BF16 direct (or F16 narrowing for --dtype f16)
  - Qwen3_5RMSNorm weights (final/attn/post_attention/q_norm/k_norm): F32 (1+w)
  - gated ssm_norm.weight / dt_bias: F32 direct
  - ssm_a: F32 -exp(A_log)
  - conv1d: F32 direct, GGUF dims [kernel, conv_dim]
The output files go to an external cache directory and are chmod a-w; they are
not part of the repository or engine runtime.
"""
import argparse
import hashlib
import json
import mmap
import os
import struct
from pathlib import Path

import numpy as np

TYPE_NAMES = {0: 'F32', 1: 'F16', 30: 'BF16'}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def scan_gguf_metadata(path):
    raw = Path(path).read_bytes()
    version, tensor_count, kv_count = struct.unpack_from('<IQQ', raw, 4)
    if version not in (2, 3):
        raise ValueError('unsupported GGUF version')
    scalar_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    pos = 24
    field_offsets = {}

    def read_string(offset):
        length = struct.unpack_from('<Q', raw, offset)[0]
        return raw[offset + 8:offset + 8 + length], offset + 8 + length

    def skip_value(offset, value_type):
        if value_type == 8:
            return read_string(offset)[1]
        if value_type == 9:
            element_type, count = struct.unpack_from('<IQ', raw, offset)
            offset += 12
            if element_type == 8:
                for _ in range(count):
                    offset = read_string(offset)[1]
                return offset
            if element_type not in scalar_sizes:
                raise ValueError('unsupported array element type %d' % element_type)
            return offset + count * scalar_sizes[element_type]
        if value_type not in scalar_sizes:
            raise ValueError('unsupported metadata type %d' % value_type)
        return offset + scalar_sizes[value_type]

    for _ in range(kv_count):
        key_raw, pos = read_string(pos)
        key = key_raw.decode('utf-8')
        value_type = struct.unpack_from('<I', raw, pos)[0]
        pos += 4
        value_start = pos
        pos = skip_value(pos, value_type)
        field_offsets[key] = (value_type, value_start, pos)
    tensors_start = pos
    return raw, version, tensor_count, field_offsets, tensors_start


def safetensors_reader(path):
    handle = open(path, 'rb')
    length = struct.unpack('<Q', handle.read(8))[0]
    header = json.loads(handle.read(length))
    data_start = 8 + length
    mm = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
    return header, mm, data_start


def read_tensor(header, mm, data_start, name):
    entry = header[name]
    raw = mm[data_start + entry['data_offsets'][0]:data_start + entry['data_offsets'][1]]
    if entry['dtype'] == 'BF16':
        return (np.frombuffer(raw, dtype='<u2').astype(np.uint32) << 16).view('<f4').reshape(entry['shape'])
    if entry['dtype'] == 'F32':
        return np.frombuffer(raw, dtype='<f4').reshape(entry['shape'])
    raise ValueError('unexpected official dtype %s for %s' % (entry['dtype'], name))


def tensor_mappings():
    H, I, V = 1024, 3584, 248078
    gdn_heads = 16
    key_dim = value_dim = 16 * 128
    conv_dim = key_dim * 2 + value_dim
    q_out = 8 * 256 * 2
    kv_out = 2 * 256
    q_stride = 8 * 256
    out = []
    def add(canonical, gguf, shape, kind):
        out.append({'canonical': canonical, 'gguf': gguf, 'shape': list(shape), 'kind': kind})
    add('model.language_model.embed_tokens.weight', 'token_embd.weight', (V, H), 'weight2d')
    add('model.language_model.norm.weight', 'output_norm.weight', (H,), 'plus_one')
    for layer in range(24):
        cbase = 'model.language_model.layers.%d.' % layer
        gbase = 'blk.%d.' % layer
        add(cbase + 'input_layernorm.weight', gbase + 'attn_norm.weight', (H,), 'plus_one')
        add(cbase + 'post_attention_layernorm.weight', gbase + 'post_attention_norm.weight', (H,), 'plus_one')
        add(cbase + 'mlp.gate_proj.weight', gbase + 'ffn_gate.weight', (I, H), 'weight2d')
        add(cbase + 'mlp.up_proj.weight', gbase + 'ffn_up.weight', (I, H), 'weight2d')
        add(cbase + 'mlp.down_proj.weight', gbase + 'ffn_down.weight', (H, I), 'weight2d')
        if layer % 4 != 3:
            ca = cbase + 'linear_attn.'
            add(ca + 'in_proj_qkv.weight', gbase + 'attn_qkv.weight', (conv_dim, H), 'weight2d')
            add(ca + 'in_proj_z.weight', gbase + 'attn_gate.weight', (value_dim, H), 'weight2d')
            add(ca + 'in_proj_b.weight', gbase + 'ssm_beta.weight', (gdn_heads, H), 'weight2d')
            add(ca + 'in_proj_a.weight', gbase + 'ssm_alpha.weight', (gdn_heads, H), 'weight2d')
            add(ca + 'out_proj.weight', gbase + 'ssm_out.weight', (H, value_dim), 'weight2d')
            add(ca + 'conv1d.weight', gbase + 'ssm_conv1d.weight', (conv_dim, 1, 4), 'conv1d')
            add(ca + 'A_log', gbase + 'ssm_a', (gdn_heads,), 'neg_exp_a_log')
            add(ca + 'dt_bias', gbase + 'ssm_dt.bias', (gdn_heads,), 'f32_direct')
            add(ca + 'norm.weight', gbase + 'ssm_norm.weight', (128,), 'f32_direct')
        else:
            ca = cbase + 'self_attn.'
            add(ca + 'q_proj.weight', gbase + 'attn_q.weight', (q_out, H), 'weight2d')
            add(ca + 'k_proj.weight', gbase + 'attn_k.weight', (kv_out, H), 'weight2d')
            add(ca + 'v_proj.weight', gbase + 'attn_v.weight', (kv_out, H), 'weight2d')
            add(ca + 'o_proj.weight', gbase + 'attn_output.weight', (H, q_stride), 'weight2d')
            add(ca + 'q_norm.weight', gbase + 'attn_q_norm.weight', (256,), 'plus_one')
            add(ca + 'k_norm.weight', gbase + 'attn_k_norm.weight', (256,), 'plus_one')
    return out


def gguf_dims(mapping):
    if mapping['kind'] == 'conv1d':
        return [4, 6144]
    return list(reversed(mapping['shape']))


def encode_payload(mapping, values, dtype):
    kind = mapping['kind']
    if kind == 'weight2d':
        flat = np.asarray(values, dtype=np.float32).reshape(-1)
        if dtype == 'bf16':
            bits = (flat.view(np.uint32) >> 16).astype('<u2')
            return 30, bits.tobytes()
        return 1, flat.astype('<f2').tobytes()
    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    if kind == 'plus_one':
        flat = (flat + np.float32(1.0)).astype(np.float32)
    elif kind == 'neg_exp_a_log':
        flat = (-np.exp(flat)).astype(np.float32)
    return 0, flat.astype('<f4').tobytes()


def write_source(template_path, official_dir, out_path, dtype):
    raw, version, old_tensor_count, fields, tensors_start = scan_gguf_metadata(template_path)
    metadata_end = tensors_start
    meta_bytes = bytearray(raw[24:metadata_end])
    # Patch general.file_type to BF16(32) or F16(1) for truthful high-precision metadata.
    type_info = fields.get('general.file_type')
    if type_info is None:
        raise SystemExit('template GGUF lacks general.file_type')
    value_type, value_start, value_end = type_info
    if value_type != 4 or value_end - value_start != 4:
        raise SystemExit('unexpected general.file_type encoding')
    file_type = 32 if dtype == 'bf16' else 1
    struct.pack_into('<I', meta_bytes, value_start - 24, file_type)
    official_dir = Path(official_dir)
    header, mm, data_start = safetensors_reader(str(official_dir / 'model.safetensors'))
    mappings = tensor_mappings()
    counts = {}
    encode_stats = {'plus_one': 0, 'neg_exp_a_log': 0, 'f32_direct': 0, 'weight2d': 0, 'conv1d': 0}
    payloads = []
    for mapping in mappings:
        values = read_tensor(header, mm, data_start, mapping['canonical'])
        if tuple(values.shape) != tuple(mapping['shape']):
            raise SystemExit('shape mismatch for %s: %s vs %s' % (mapping['canonical'], values.shape, mapping['shape']))
        ty, payload = encode_payload(mapping, values, dtype)
        encode_stats[mapping['kind']] += 1
        counts[TYPE_NAMES[ty]] = counts.get(TYPE_NAMES[ty], 0) + 1
        payloads.append((mapping['gguf'], gguf_dims(mapping), ty, payload))
    mm.close()
    # Build tensor info + aligned data.
    infos = bytearray()
    data_blob = bytearray()
    offset = 0
    out_infos = []
    for name, dims, ty, payload in payloads:
        while (len(data_blob) + offset) % 32 != 0:
            data_blob.append(0)
            offset += 1
        out_infos.append((name, dims, ty, offset, len(payload)))
        data_blob.extend(payload)
        offset += len(payload)
    header_bytes = bytearray()
    header_bytes.extend(b'GGUF')
    header_bytes.extend(struct.pack('<IQQ', version, len(payloads), struct.unpack_from('<Q', raw, 16)[0]))
    header_bytes.extend(meta_bytes)
    for name, dims, ty, rel, _ in out_infos:
        nb = name.encode('utf-8')
        header_bytes.extend(struct.pack('<Q', len(nb)))
        header_bytes.extend(nb)
        header_bytes.extend(struct.pack('<I', len(dims)))
        for d in dims:
            header_bytes.extend(struct.pack('<Q', d))
        header_bytes.extend(struct.pack('<IQ', ty, rel))
    while len(header_bytes) % 32 != 0:
        header_bytes.append(0)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'wb') as handle:
        handle.write(header_bytes)
        handle.write(data_blob)
    os.chmod(out_path, 0o444)
    return {'path': str(out_path), 'file_bytes': out_path.stat().st_size, 'type_counts': counts,
            'encode_stats': encode_stats, 'sha256': sha256_file(out_path), 'file_type': file_type}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official-dir', required=True)
    parser.add_argument('--template-gguf', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--dtypes', nargs='+', default=['bf16', 'f16'])
    args = parser.parse_args()
    results = []
    for dtype in args.dtypes:
        out_path = Path(args.out_dir) / ('language-%s.gguf' % dtype.upper())
        info = write_source(args.template_gguf, args.official_dir, out_path, dtype)
        info['dtype'] = dtype
        results.append(info)
        print(json.dumps(info), flush=True)
    print('DONE', json.dumps(results))


if __name__ == '__main__':
    main()
