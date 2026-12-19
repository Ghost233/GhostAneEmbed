#!/usr/bin/env python3
"""Generate T26 independent same-source CPU FP32 references for WeMM GGUF text packs.

External reference tooling only (numpy + official WeMM PyTorch CPU runtime); NOT
part of the engine build/runtime. For each read-only WeMM GGUF language file:
  1. Independently parses the GGUF v3 container (mmap read-only) and validates the
     qwen35 WeMM-0.9B metadata + tokenizer.ggml.* equivalence.
  2. Decodes each of the 320 text-trunk tensors in numpy float32 according to its
     actual per-tensor type: F32/F16/BF16 widening, Q8_0 blocks, and K-quant
     super-blocks Q2_K/Q3_K/Q4_K/Q5_K/Q6_K (same independent formulas as T16b).
  3. Maps llama.cpp qwen35 tensor names to canonical WeMM names and applies the
     official llama.cpp qwen35 semantic transforms: Qwen3_5RMSNorm weights stored
     as (1 + weight) are restored by subtracting 1; ssm_a = -exp(A_log) is
     inverted with log(-ssm_a); gated ssm_norm stays direct.
  4. Loads the official tencent/WeMM-Embedding-Omni-0.9B PyTorch model in FP32,
     replaces every text-trunk parameter with the decoded same-source values,
     runs the official forward for the three T19 inputs and emits bf16_prefix
     MRL vectors for 64/128/256/512/1024.
  5. Records cosine against the pinned official high-precision T19 vectors as an
     informational comparison; the acceptance gate is the same-source CPU FP32
     dequantized reference cosine >= 0.995 (>= 0.999 for high-precision sources).
"""

import argparse
import gc
import hashlib
import json
import mmap
import os
import platform
import struct
import time
from pathlib import Path

import numpy as np

DIMENSIONS = (64, 128, 256, 512, 1024)
TYPE_NAMES = {0: 'F32', 1: 'F16', 8: 'Q8_0', 10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 30: 'BF16'}
K_BLOCK_BYTES = {10: 84, 11: 110, 12: 144, 13: 176, 14: 210}
QUANT_TYPES = (8, 10, 11, 12, 13, 14)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def cosine(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else -2.0


def parse_gguf(path):
    with open(path, 'rb') as handle:
        size = os.fstat(handle.fileno()).st_size
        mapping = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
    if mapping[:4] != b'GGUF':
        raise ValueError('not GGUF')
    version, tensor_count, kv_count = struct.unpack_from('<IQQ', mapping, 4)
    if version not in (2, 3):
        raise ValueError('unsupported GGUF version %d' % version)
    scalar = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    pos = 24

    def read_string(offset):
        length = struct.unpack_from('<Q', mapping, offset)[0]
        return mapping[offset + 8:offset + 8 + length], offset + 8 + length

    def read_value(offset, value_type):
        if value_type == 8:
            raw, offset = read_string(offset)
            return raw.decode('utf-8'), offset
        if value_type == 9:
            element_type, count = struct.unpack_from('<IQ', mapping, offset)
            offset += 12
            if element_type == 8:
                values = []
                for _ in range(count):
                    raw, offset = read_string(offset)
                    values.append(raw.decode('utf-8'))
                return values, offset
            if element_type not in scalar:
                raise ValueError('unsupported array element type %d' % element_type)
            fmt = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<?', 10: '<Q', 11: '<q', 12: '<d'}[element_type]
            size = scalar[element_type]
            raw = mapping[offset:offset + count * size]
            return list(struct.unpack_from('<' + str(count) + fmt[1], raw, 0)), offset + count * size
        if value_type not in scalar:
            raise ValueError('unsupported metadata value type %d' % value_type)
        raw = mapping[offset:offset + scalar[value_type]]
        fmt = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<?', 10: '<Q', 11: '<q', 12: '<d'}[value_type]
        return struct.unpack(fmt, raw)[0], offset + scalar[value_type]

    metadata = {}
    alignment = 32
    for _ in range(kv_count):
        key_raw, pos = read_string(pos)
        key = key_raw.decode('utf-8')
        value_type = struct.unpack_from('<I', mapping, pos)[0]
        pos += 4
        value, pos = read_value(pos, value_type)
        metadata[key] = value
        if key == 'general.alignment':
            alignment = int(value)
    metadata_end = pos
    tensors = []
    for _ in range(tensor_count):
        name_raw, pos = read_string(pos)
        name = name_raw.decode('utf-8')
        ndims = struct.unpack_from('<I', mapping, pos)[0]
        pos += 4
        dims = list(struct.unpack_from('<' + 'Q' * ndims, mapping, pos))
        pos += 8 * ndims
        ggml_type, offset = struct.unpack_from('<IQ', mapping, pos)
        pos += 12
        tensors.append({'name': name, 'dims': dims, 'type': ggml_type, 'offset': offset})
    info_end = pos
    data_start = (info_end + alignment - 1) // alignment * alignment
    for tensor in tensors:
        if tensor['offset'] % alignment != 0:
            raise ValueError('unaligned tensor %s' % tensor['name'])
        tensor['absolute_offset'] = data_start + tensor['offset']
        elements = 1
        for dim in tensor['dims']:
            elements *= dim
        tensor['elements'] = elements
        ty = tensor['type']
        if ty in (0, 1, 30):
            nbytes = elements * {0: 4, 1: 2, 30: 2}[ty]
        elif ty == 8:
            nbytes = elements // 32 * 34
        elif ty in K_BLOCK_BYTES:
            nbytes = elements // 256 * K_BLOCK_BYTES[ty]
        else:
            raise ValueError('unsupported tensor type %d for %s' % (ty, tensor['name']))
        if tensor['absolute_offset'] + nbytes > size:
            raise ValueError('truncated tensor %s' % tensor['name'])
        tensor['nbytes'] = nbytes
    return {'mapping': mapping, 'size': size, 'version': version, 'metadata': metadata, 'tensors': tensors,
            'data_start': data_start, 'alignment': alignment}


# --- Independent GGML block dequantizers (mirror T16b reference formulas) ---
def _get_scale_min_k4(j, q):
    if j < 4:
        return (q[:, j] & 63), (q[:, j + 4] & 63)
    d = ((q[:, j + 4] & 0xF) | ((q[:, j - 4] >> 6) << 4)).astype(np.uint8)
    m = ((q[:, j + 4] >> 4) | ((q[:, j] >> 6) << 4)).astype(np.uint8)
    return d, m


def _fp16_pair(raw, offset, blocks):
    values = raw[:, offset:offset + 2].copy().view('<f2').astype(np.float32).reshape(blocks)
    if not np.all(np.isfinite(values)):
        raise ValueError('non-finite FP16 super-scale at byte offset %d' % offset)
    return values


def dequantize_q2_k(raw):
    blocks = raw.shape[0]
    scales, qs = raw[:, 0:16], raw[:, 16:80]
    d = _fp16_pair(raw, 80, blocks)
    dmin = _fp16_pair(raw, 82, blocks)
    out = np.empty((blocks, 256), dtype=np.float32)
    for n in range(2):
        q = qs[:, 32 * n:32 * (n + 1)]
        for j in range(4):
            shift = 2 * j
            for half in range(2):
                sc = scales[:, 8 * n + 2 * j + half]
                dl = (d * (sc & 15).astype(np.float32)).astype(np.float32)
                ml = (dmin * (sc >> 4).astype(np.float32)).astype(np.float32)
                qv = ((q[:, half * 16:(half + 1) * 16] >> shift) & 3).astype(np.float32)
                start = n * 128 + j * 32 + half * 16
                out[:, start:start + 16] = dl[:, None] * qv - ml[:, None]
    return out


def dequantize_q3_k(raw):
    blocks = raw.shape[0]
    hmask, qs = raw[:, 0:32], raw[:, 32:96]
    b16 = np.zeros((blocks, 16), dtype=np.uint8)
    b16[:, :12] = raw[:, 96:108]

    def le32(k):
        return (b16[:, k].astype(np.uint32) | (b16[:, k + 1].astype(np.uint32) << 8) |
                (b16[:, k + 2].astype(np.uint32) << 16) | (b16[:, k + 3].astype(np.uint32) << 24))

    kmask1 = np.uint32(0x03030303)
    kmask2 = np.uint32(0x0f0f0f0f)
    a0, a1, a2 = le32(0), le32(4), le32(8)
    tmp = a2.copy()
    a2 = ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4)
    a3 = ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4)
    a0 = (a0 & kmask2) | (((tmp >> 0) & kmask1) << 4)
    a1 = (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4)
    aux = np.stack([a0, a1, a2, a3], axis=1)
    sc_bytes = np.empty((blocks, 16), dtype=np.uint8)
    for k in range(4):
        for q in range(4):
            sc_bytes[:, 4 * k + q] = ((aux[:, k] >> (8 * q)) & 0xff).astype(np.uint8)
    sc_int = sc_bytes.view(np.int8).astype(np.int32)
    d = _fp16_pair(raw, 108, blocks)
    out = np.empty((blocks, 256), dtype=np.float32)
    for n in range(2):
        q = qs[:, 32 * n:32 * (n + 1)]
        for j in range(4):
            shift = 2 * j
            m = 1 << (4 * n + j)
            for half in range(2):
                sc = sc_int[:, 8 * n + 2 * j + half]
                dl = (d * (sc - 32).astype(np.float32)).astype(np.float32)
                qv = ((q[:, half * 16:(half + 1) * 16] >> shift) & 3).astype(np.float32)
                has_hbit = (hmask[:, half * 16:(half + 1) * 16] & m) != 0
                qv = qv - np.where(has_hbit, 0.0, 4.0).astype(np.float32)
                start = n * 128 + j * 32 + half * 16
                out[:, start:start + 16] = dl[:, None] * qv
    return out


def dequantize_q4_k(raw):
    blocks = raw.shape[0]
    d = _fp16_pair(raw, 0, blocks)
    dmin = _fp16_pair(raw, 2, blocks)
    scales, qs = raw[:, 4:16], raw[:, 16:144]
    out = np.empty((blocks, 256), dtype=np.float32)
    for g in range(4):
        q = qs[:, 32 * g:32 * (g + 1)]
        for half in range(2):
            j = 2 * g + half
            sc, m = _get_scale_min_k4(j, scales)
            d1 = (d * sc.astype(np.float32)).astype(np.float32)
            m1 = (dmin * m.astype(np.float32)).astype(np.float32)
            qv = ((q & 15) if half == 0 else (q >> 4)).astype(np.float32)
            out[:, j * 32:j * 32 + 32] = d1[:, None] * qv - m1[:, None]
    return out


def dequantize_q5_k(raw):
    blocks = raw.shape[0]
    d = _fp16_pair(raw, 0, blocks)
    dmin = _fp16_pair(raw, 2, blocks)
    scales, qh, qs = raw[:, 4:16], raw[:, 16:48], raw[:, 48:176]
    out = np.empty((blocks, 256), dtype=np.float32)
    for g in range(4):
        q = qs[:, 32 * g:32 * (g + 1)]
        for half in range(2):
            j = 2 * g + half
            sc, m = _get_scale_min_k4(j, scales)
            d1 = (d * sc.astype(np.float32)).astype(np.float32)
            m1 = (dmin * m.astype(np.float32)).astype(np.float32)
            mask = (1 << (2 * g)) if half == 0 else (2 << (2 * g))
            nibble = (q & 15) if half == 0 else (q >> 4)
            high = ((qh & np.uint8(mask)) != 0).astype(np.uint8) * 16
            qv = (nibble + high).astype(np.float32)
            out[:, j * 32:j * 32 + 32] = d1[:, None] * qv - m1[:, None]
    return out


def dequantize_q6_k(raw):
    blocks = raw.shape[0]
    ql, qh = raw[:, 0:128], raw[:, 128:192]
    scales = raw[:, 192:208].view(np.int8).astype(np.float32)
    d = _fp16_pair(raw, 208, blocks)
    out = np.empty((blocks, 256), dtype=np.float32)
    idx = np.array([l // 16 for l in range(32)], dtype=np.int64)
    for n in range(2):
        ql_c = ql[:, 64 * n:64 * (n + 1)]
        qh_c = qh[:, 32 * n:32 * (n + 1)]
        sc_c = scales[:, 8 * n:8 * (n + 1)]
        lo, hi = ql_c[:, 0:32], ql_c[:, 32:64]
        q1 = ((lo & 15) | (((qh_c >> 0) & 3) << 4)).astype(np.float32) - 32.0
        q2 = ((hi & 15) | (((qh_c >> 2) & 3) << 4)).astype(np.float32) - 32.0
        q3 = ((lo >> 4) | (((qh_c >> 4) & 3) << 4)).astype(np.float32) - 32.0
        q4 = ((hi >> 4) | (((qh_c >> 6) & 3) << 4)).astype(np.float32) - 32.0
        base = n * 128
        for offset, qv, si in ((0, q1, 0), (32, q2, 2), (64, q3, 4), (96, q4, 6)):
            dsc = (d[:, None] * sc_c[:, idx + si]).astype(np.float32)
            out[:, base + offset:base + offset + 32] = dsc * qv
    return out


DEQUANTIZERS = {10: dequantize_q2_k, 11: dequantize_q3_k, 12: dequantize_q4_k,
                13: dequantize_q5_k, 14: dequantize_q6_k}


def dequantize_tensor(gg, tensor, stats):
    mapping = gg['mapping']
    ty = tensor['type']
    elements = tensor['elements']
    offset = tensor['absolute_offset']
    type_name = TYPE_NAMES[ty]
    stats['type_counts'][type_name] = stats['type_counts'].get(type_name, 0) + 1
    if ty == 8:
        blocks = elements // 32
        raw = np.frombuffer(mapping, dtype=np.uint8, count=blocks * 34, offset=offset).reshape(blocks, 34)
        scale_bits = raw[:, :2].copy().view('<f2').reshape(-1)
        if not np.all(np.isfinite(scale_bits)):
            raise ValueError('non-finite Q8_0 scale in %s' % tensor['name'])
        scales = scale_bits.astype(np.float32)
        quants = raw[:, 2:].view(np.int8).astype(np.float32)
        values = (scales[:, None] * quants).reshape(-1)
        stats['blocks']['Q8_0'] = stats['blocks'].get('Q8_0', 0) + blocks
    elif ty in K_BLOCK_BYTES:
        block_bytes = K_BLOCK_BYTES[ty]
        blocks = elements // 256
        raw = np.frombuffer(mapping, dtype=np.uint8, count=blocks * block_bytes, offset=offset).reshape(blocks, block_bytes)
        values = DEQUANTIZERS[ty](raw).reshape(-1)
        stats['blocks'][type_name] = stats['blocks'].get(type_name, 0) + blocks
    elif ty == 1:
        values = np.frombuffer(mapping, dtype='<f2', count=elements, offset=offset).astype(np.float32)
    elif ty == 0:
        values = np.frombuffer(mapping, dtype='<f4', count=elements, offset=offset).astype(np.float32)
    elif ty == 30:
        bits = np.frombuffer(mapping, dtype='<u2', count=elements, offset=offset).astype(np.uint32) << 16
        values = bits.view(np.float32)
    else:
        raise ValueError('unsupported tensor type %d' % ty)
    if not np.all(np.isfinite(values)):
        raise ValueError('non-finite values in tensor %s' % tensor['name'])
    stats['decoded_elements'] += int(elements)
    return values.astype(np.float32, copy=False)


def tensor_mappings():
    H, I, V = 1024, 3584, 248078
    gdn_heads = 16
    key_dim = value_dim = 16 * 128
    conv_dim = key_dim * 2 + value_dim
    q_out = 8 * 256 * 2
    kv_out = 2 * 256
    q_stride = 8 * 256
    attn_head_dim = 256
    out = []
    def add(canonical, gguf, shape, transform='none'):
        out.append({'canonical': canonical, 'gguf': gguf, 'canonical_shape': list(shape), 'transform': transform})
    add('model.language_model.embed_tokens.weight', 'token_embd.weight', (V, H))
    add('model.language_model.norm.weight', 'output_norm.weight', (H,), 'plus_one_subtract')
    for layer in range(24):
        cbase = 'model.language_model.layers.%d.' % layer
        gbase = 'blk.%d.' % layer
        add(cbase + 'input_layernorm.weight', gbase + 'attn_norm.weight', (H,), 'plus_one_subtract')
        add(cbase + 'post_attention_layernorm.weight', gbase + 'post_attention_norm.weight', (H,), 'plus_one_subtract')
        add(cbase + 'mlp.gate_proj.weight', gbase + 'ffn_gate.weight', (I, H))
        add(cbase + 'mlp.up_proj.weight', gbase + 'ffn_up.weight', (I, H))
        add(cbase + 'mlp.down_proj.weight', gbase + 'ffn_down.weight', (H, I))
        if layer % 4 != 3:
            ca = cbase + 'linear_attn.'
            add(ca + 'in_proj_qkv.weight', gbase + 'attn_qkv.weight', (conv_dim, H))
            add(ca + 'in_proj_z.weight', gbase + 'attn_gate.weight', (value_dim, H))
            add(ca + 'in_proj_b.weight', gbase + 'ssm_beta.weight', (gdn_heads, H))
            add(ca + 'in_proj_a.weight', gbase + 'ssm_alpha.weight', (gdn_heads, H))
            add(ca + 'out_proj.weight', gbase + 'ssm_out.weight', (H, value_dim))
            add(ca + 'conv1d.weight', gbase + 'ssm_conv1d.weight', (conv_dim, 1, 4))
            add(ca + 'A_log', gbase + 'ssm_a', (gdn_heads,), 'neg_exp_a_log_to_log')
            add(ca + 'dt_bias', gbase + 'ssm_dt.bias', (gdn_heads,))
            add(ca + 'norm.weight', gbase + 'ssm_norm.weight', (128,))
        else:
            ca = cbase + 'self_attn.'
            add(ca + 'q_proj.weight', gbase + 'attn_q.weight', (q_out, H))
            add(ca + 'k_proj.weight', gbase + 'attn_k.weight', (kv_out, H))
            add(ca + 'v_proj.weight', gbase + 'attn_v.weight', (kv_out, H))
            add(ca + 'o_proj.weight', gbase + 'attn_output.weight', (H, q_stride))
            add(ca + 'q_norm.weight', gbase + 'attn_q_norm.weight', (attn_head_dim,), 'plus_one_subtract')
            add(ca + 'k_norm.weight', gbase + 'attn_k_norm.weight', (attn_head_dim,), 'plus_one_subtract')
    return out


def source_dtype_from_counts(type_counts):
    quantized = [TYPE_NAMES[t] for t in QUANT_TYPES if TYPE_NAMES[t] in type_counts]
    if quantized:
        return '+'.join(n.lower() for n in quantized) + '-gguf'
    has_f16 = 'F16' in type_counts
    has_bf16 = 'BF16' in type_counts
    if has_f16 and has_bf16:
        return 'f16+bf16-gguf'
    if has_f16:
        return 'f16-gguf'
    if has_bf16:
        return 'bf16-gguf'
    return 'f32-gguf'


def verify_source(path, record):
    gg = parse_gguf(path)
    meta = gg['metadata']
    if meta.get('general.architecture') != 'qwen35':
        raise SystemExit('source %s architecture is not qwen35' % path)
    for key, expected in [('general.architecture', 'qwen35'), ('wemm.embedding_token_id', 248077),
                          ('qwen35.block_count', 24), ('qwen35.embedding_length', 1024),
                          ('qwen35.feed_forward_length', 3584), ('qwen35.attention.head_count', 8),
                          ('qwen35.attention.head_count_kv', 2), ('qwen35.vocab_size', 248078),
                          ('tokenizer.ggml.model', 'gpt2'), ('tokenizer.ggml.pre', 'qwen35'),
                          ('tokenizer.ggml.eos_token_id', 248077)]:
        if meta.get(key) != expected:
            raise SystemExit('source %s metadata %s=%r != %r' % (path, key, meta.get(key), expected))
    tokens = meta.get('tokenizer.ggml.tokens') or []
    types = meta.get('tokenizer.ggml.token_type') or []
    merges = meta.get('tokenizer.ggml.merges') or []
    if len(tokens) != 248078 or len(types) != len(tokens) or not merges or tokens[248077] != '<embedding>':
        raise SystemExit('source %s tokenizer metadata invalid' % path)
    mappings = tensor_mappings()
    by_gguf = {m['gguf']: m for m in mappings}
    tensors = {t['name']: t for t in gg['tensors']}
    if len(tensors) != len(gg['tensors']) or set(tensors) != set(by_gguf):
        extra = sorted(set(tensors) - set(by_gguf))
        missing = sorted(set(by_gguf) - set(tensors))
        raise SystemExit('source %s tensor inventory mismatch extra=%s missing=%s' % (path, extra[:5], missing[:5]))
    decoded = {}
    stats = {'type_counts': {}, 'blocks': {'Q8_0': 0, 'Q2_K': 0, 'Q3_K': 0, 'Q4_K': 0, 'Q5_K': 0, 'Q6_K': 0},
             'transforms': {'none': 0, 'plus_one_subtract': 0, 'neg_exp_a_log_to_log': 0}, 'decoded_elements': 0}
    started = time.time()
    for m in mappings:
        tensor = tensors[m['gguf']]
        values = dequantize_tensor(gg, tensor, stats)
        canonical_shape = tuple(m['canonical_shape'])
        if int(np.prod(canonical_shape)) != len(values):
            raise SystemExit('shape mismatch for %s: %d vs %s' % (m['gguf'], len(values), canonical_shape))
        values = values.reshape(canonical_shape)
        if m['transform'] == 'plus_one_subtract':
            values = (values - np.float32(1.0)).astype(np.float32)
            stats['transforms']['plus_one_subtract'] += 1
        elif m['transform'] == 'neg_exp_a_log_to_log':
            if not np.all(values < 0):
                raise SystemExit('ssm_a non-negative in %s' % m['gguf'])
            values = np.log(-values).astype(np.float32)
            stats['transforms']['neg_exp_a_log_to_log'] += 1
        else:
            stats['transforms']['none'] += 1
        decoded[m['canonical']] = values
    stats['type_counts'] = {TYPE_NAMES[t]: sum(1 for x in gg['tensors'] if x['type'] == t) for t in sorted(set(x['type'] for x in gg['tensors']))}
    stats['decode_ms'] = (time.time() - started) * 1000.0
    source_dtype = source_dtype_from_counts(stats['type_counts'])
    if record.get('expected_source_dtype') and source_dtype != record['expected_source_dtype']:
        raise SystemExit('source_dtype mismatch for %s: %s vs %s' % (path, source_dtype, record['expected_source_dtype']))
    return gg, decoded, stats, source_dtype


def pool_bf16_prefix(hidden, dimension=None, output_dimension=1024, normalization='bf16_prefix'):
    import torch
    import torch.nn.functional as F
    if normalization != 'bf16_prefix':
        raise ValueError('unsupported normalization %r' % normalization)
    value = torch.as_tensor(hidden, dtype=torch.float32)[..., :output_dimension].to(torch.bfloat16)
    if dimension is not None:
        value = value[..., :dimension]
    return F.normalize(value, p=2, dim=-1).float().cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--official-dir', required=True)
    parser.add_argument('--sources-manifest', required=True)
    parser.add_argument('--official-reference-dir', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--only', action='append', default=[])
    args = parser.parse_args()
    official_dir = Path(args.official_dir).resolve()
    manifest = json.loads(Path(args.sources_manifest).read_text(encoding='utf-8'))
    ref_dir = Path(args.official_reference_dir).resolve()
    official_manifest = json.loads((ref_dir / 'manifest.json').read_text(encoding='utf-8'))
    official_vectors = np.load(ref_dir / 'vectors.npz')
    official_cases = official_manifest['cases']

    import torch
    import transformers
    from transformers import AutoModel, AutoProcessor
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))

    def load_model():
        model = AutoModel.from_pretrained(str(official_dir), trust_remote_code=True, local_files_only=True,
                                          dtype=torch.float32, attn_implementation='sdpa').eval()
        return model

    processor = AutoProcessor.from_pretrained(str(official_dir), trust_remote_code=True, local_files_only=True)

    def run_cases(model):
        out_cases = []
        for case in official_cases:
            inputs = processor.prepare({'text': case['text']})
            moved = {k: v for k, v in inputs.items() if isinstance(v, torch.Tensor)}
            captured = {}
            text_model = model.model.language_model
            handle = text_model.norm.register_forward_hook(
                lambda module, args, output: captured.__setitem__('norm', output.detach().float().cpu().clone()))
            try:
                with torch.inference_mode():
                    output = model(**moved, dimension=1024)
            finally:
                handle.remove()
            embedding = output.embeddings[0].float().cpu().numpy()
            mask = moved['attention_mask']
            last = int(mask.sum(dim=1)[0].item()) - 1
            hidden = captured['norm'][0, last].numpy()
            vectors = {}
            for dim in DIMENSIONS:
                vectors[dim] = pool_bf16_prefix(hidden, dim, 1024)
            native_diff = float(np.max(np.abs(vectors[1024] - embedding)))
            if native_diff > 1e-5:
                raise SystemExit('independent bf16_prefix pool disagrees with official native output: %g' % native_diff)
            out_cases.append({
                'id': case['id'], 'input': case['text'],
                'token_ids': moved['input_ids'][0].tolist(),
                'token_count': int(moved['input_ids'].shape[1]),
                'embeddings': {str(d): [float(x) for x in vectors[d]] for d in DIMENSIONS},
                'native_pool_max_abs_diff_vs_official': native_diff,
            })
        return out_cases

    model = load_model()
    sanity_cases = run_cases(model)
    sanity_min = {}
    for case in sanity_cases:
        for dim in DIMENSIONS:
            stored = official_vectors['%s__%d' % (case['id'], dim)]
            sanity_min['%s__%d' % (case['id'], dim)] = cosine(case['embeddings'][str(dim)], stored)
    if min(sanity_min.values()) < 0.99999:
        raise SystemExit('official FP32 reference sanity failed: %s' % sanity_min)
    del model
    gc.collect()

    output_sources = []
    for record in manifest['sources']:
        if args.only and record['name'] not in args.only:
            continue
        started = time.time()
        path = Path(record['path']).resolve()
        gg, decoded, stats, source_dtype = verify_source(path, record)
        model = load_model()
        params = dict(model.named_parameters())
        replaced = 0
        for canonical, values in decoded.items():
            if canonical not in params:
                raise SystemExit('PyTorch model has no parameter named ' + canonical)
            param = params[canonical]
            if tuple(param.shape) != tuple(values.shape):
                raise SystemExit('shape mismatch for %s: torch %s vs decoded %s' % (
                    canonical, tuple(param.shape), tuple(values.shape)))
            with torch.no_grad():
                param.copy_(torch.from_numpy(values))
            replaced += 1
        del decoded
        cases = run_cases(model)
        min_official = 1.0
        for case in cases:
            case['official_cosines'] = {}
            for dim in DIMENSIONS:
                stored = official_vectors['%s__%d' % (case['id'], dim)]
                c = cosine(case['embeddings'][str(dim)], stored)
                case['official_cosines'][str(dim)] = c
                min_official = min(min_official, c)
        del model
        gc.collect()
        file_sha = sha256_file(path)
        gg['mapping'].close()
        output_sources.append({
            'name': record['name'], 'path': str(path), 'file_sha256': file_sha,
            'file_bytes': os.path.getsize(path), 'source_dtype': source_dtype,
            'expected_source_dtype': record.get('expected_source_dtype'),
            'tensor_count': len(gg['tensors']), 'tensor_type_counts': stats['type_counts'],
            'quantized_blocks': stats['blocks'], 'transforms': stats['transforms'],
            'decoded_parameter_count': replaced, 'decode_ms': stats['decode_ms'],
            'official_min_cosine': min_official, 'elapsed_seconds': time.time() - started,
            'cases': cases,
        })
        print('reference %-28s dtype=%-22s replaced=%d min_official_cosine=%.9f elapsed=%.1fs' % (
            record['name'], source_dtype, replaced, min_official, time.time() - started), flush=True)

    out = {
        'format': 'ghostane-t26-wemm-gguf-reference/1',
        'generator': 'tools/t26_reference/generate_reference.py',
        'model': {'id': 'tencent/WeMM-Embedding-Omni-0.9B',
                  'revision': '027287f57de3d701f73361bfd35a141c997ebd81',
                  'directory': str(official_dir)},
        'reference': {
            'profile': 'cpu-fp32', 'precision': 'float32',
            'dequantization': 'numpy per-tensor GGML F32/F16/BF16/Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K + qwen35 semantic transforms',
            'dimensions': list(DIMENSIONS), 'pooling': 'bf16_prefix truncate then bf16 L2 normalize',
            'device': 'cpu', 'torch': torch.__version__, 'transformers': transformers.__version__,
            'cosine_min_official_sanity': min(sanity_min.values()),
            'official_sanity_cases': len(sanity_cases),
        },
        'host': {'platform': platform.platform(), 'machine': platform.machine(), 'python': platform.python_version()},
        'sources': output_sources,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('wrote', out_path, 'sources', len(output_sources), flush=True)


if __name__ == '__main__':
    main()
