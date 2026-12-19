#!/usr/bin/env python3
"""Independent same-source CPU FP32 reference for read-only GGUF UD mixed-precision sources (T16c).

External verification harness only; the native engine has zero Python runtime
dependency. This script independently parses the GGUF container, dequantizes
GGML K-quant super-blocks (Q2_K/Q3_K/Q4_K/Q5_K/Q6_K), IQ4_NL/IQ4_XS
non-linear blocks and mixed Q8_0/F16/BF16/F32 with NumPy, maps llama.cpp gemma-embedding2 names to the official Hugging Face
EmbeddingGemma 2 text model and computes FP32 reference vectors on CPU. It also
records the comparison against the pinned official BF16-checkpoint reference."""
import argparse
import hashlib
import json
import math
import mmap
import os
import platform
import struct
import time
from pathlib import Path

import numpy as np

EXPECTED_MODEL_ID = 'google/embeddinggemma-2'
EXPECTED_REVISION = 'f9972ac22e696a105c482202646979e33e4b5a1e'

GLOBAL_MAP = {
    'token_embd.weight': 'embed_tokens.weight',
    'output.weight': 'embedding_projection.weight',
    'output_norm.weight': 'norm.weight',
    'per_layer_model_proj.weight': 'ple.per_layer_model_projection.weight',
    'per_layer_proj_norm.weight': 'ple.per_layer_projection_norm.weight',
}
LAYER_SUFFIX_MAP = {
    'attn_norm.weight': 'input_layernorm.weight',
    'post_attention_norm.weight': 'post_attention_layernorm.weight',
    'ffn_norm.weight': 'pre_feedforward_layernorm.weight',
    'post_ffw_norm.weight': 'post_feedforward_layernorm.weight',
    'post_norm.weight': 'ple_block.post_per_layer_input_norm.weight',
    'inp_gate.weight': 'ple_block.per_layer_input_gate.weight',
    'proj.weight': 'ple_block.per_layer_projection.weight',
    'layer_output_scale.weight': 'layer_scalar',
    'attn_q.weight': 'self_attn.q_proj.weight',
    'attn_k.weight': 'self_attn.k_proj.weight',
    'attn_v.weight': 'self_attn.v_proj.weight',
    'attn_output.weight': 'self_attn.o_proj.weight',
    'attn_q_norm.weight': 'self_attn.q_norm.weight',
    'attn_k_norm.weight': 'self_attn.k_norm.weight',
    'ffn_gate.weight': 'mlp.gate_proj.weight',
    'ffn_up.weight': 'mlp.up_proj.weight',
    'ffn_down.weight': 'mlp.down_proj.weight',
}
TYPE_NAMES = {0: 'F32', 1: 'F16', 8: 'Q8_0', 10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 20: 'IQ4_NL', 23: 'IQ4_XS', 30: 'BF16'}
K_BLOCK_BYTES = {10: 84, 11: 110, 12: 144, 13: 176, 14: 210}
K_TYPES = ('Q2_K', 'Q3_K', 'Q4_K', 'Q5_K', 'Q6_K')
ALL_TYPES = ('F32', 'F16', 'BF16', 'Q8_0', 'IQ4_NL', 'IQ4_XS') + K_TYPES
COMPOSITION_ORDER = ('F32', 'F16', 'BF16') + K_TYPES + ('IQ4_NL', 'IQ4_XS', 'Q8_0')
IQ4_NL_VALUES = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def model_key_for_gguf(name: str) -> str:
    if name in GLOBAL_MAP:
        return GLOBAL_MAP[name]
    if name.startswith('blk.'):
        parts = name.split('.')
        if len(parts) == 4 and parts[1].isdigit():
            layer = int(parts[1])
            suffix = parts[2] + '.' + parts[3]
            if 0 <= layer < 24 and suffix in LAYER_SUFFIX_MAP:
                return f'layers.{layer}.' + LAYER_SUFFIX_MAP[suffix]
    raise ValueError(f'no independent reference mapping for GGUF tensor {name}')


def parse_gguf(mapping, path: Path):
    version, tensor_count, kv_count = struct.unpack_from('<IQQ', mapping, 4)
    pos = 24
    scalar = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def read_string(offset):
        length = struct.unpack_from('<Q', mapping, offset)[0]
        return mapping[offset + 8:offset + 8 + length], offset + 8 + length

    def skip_value(offset, value_type):
        if value_type == 8:
            return read_string(offset)[1]
        if value_type == 9:
            element_type, count = struct.unpack_from('<IQ', mapping, offset)
            offset += 12
            if element_type == 8:
                for _ in range(count):
                    offset = read_string(offset)[1]
                return offset
            if element_type == 9:
                for _ in range(count):
                    offset = skip_value(offset, 9)
                return offset
            if element_type not in scalar:
                raise ValueError(f'unsupported GGUF array element type {element_type}')
            return offset + count * scalar[element_type]
        if value_type not in scalar:
            raise ValueError(f'unsupported GGUF value type {value_type}')
        return offset + scalar[value_type]

    alignment = 32
    architecture = ''
    imatrix_recipe = False
    for _ in range(kv_count):
        key, pos = read_string(pos)
        value_type = struct.unpack_from('<I', mapping, pos)[0]
        pos += 4
        if key == b'general.architecture':
            length = struct.unpack_from('<Q', mapping, pos)[0]
            architecture = mapping[pos + 8:pos + 8 + length].decode('utf-8')
        if key == b'general.alignment':
            alignment = struct.unpack_from('<I', mapping, pos)[0]
        if key.startswith(b'quantize.imatrix.'):
            imatrix_recipe = True
        pos = skip_value(pos, value_type)
    tensors = []
    for _ in range(tensor_count):
        name, pos = read_string(pos)
        ndims = struct.unpack_from('<I', mapping, pos)[0]
        dims = list(struct.unpack_from('<' + 'Q' * ndims, mapping, pos + 4))
        pos += 4 + 8 * ndims
        ggml_type, offset = struct.unpack_from('<IQ', mapping, pos)
        pos += 12
        tensors.append({'name': name.decode('utf-8'), 'dims': dims, 'type': ggml_type, 'offset': offset})
    data_start = (pos + alignment - 1) // alignment * alignment
    if architecture != 'gemma-embedding2':
        raise ValueError(f'unexpected GGUF architecture {architecture!r}')
    file_size = os.path.getsize(path)
    for tensor in tensors:
        if tensor['offset'] % alignment != 0:
            raise ValueError(f"tensor {tensor['name']} offset not aligned")
        if tensor['offset'] > file_size - data_start:
            raise ValueError(f"tensor {tensor['name']} offset out of bounds")
        elements = 1
        for dim in tensor['dims']:
            elements *= dim
        ty = tensor['type']
        if ty == 8:
            if tensor['dims'][0] % 32 != 0:
                raise ValueError(f"Q8_0 tensor {tensor['name']} ne[0] not multiple of 32")
            tensor['byte_size'] = (elements // 32) * 34
        elif ty in K_BLOCK_BYTES:
            if tensor['dims'][0] % 256 != 0:
                raise ValueError(f"{TYPE_NAMES[ty]} tensor {tensor['name']} ne[0] not multiple of 256")
            tensor['byte_size'] = (elements // 256) * K_BLOCK_BYTES[ty]
        elif ty == 0:
            tensor['byte_size'] = elements * 4
        elif ty == 20:
            if tensor['dims'][0] % 32 != 0:
                raise ValueError(f"IQ4_NL tensor {tensor['name']} ne[0] not multiple of 32")
            tensor['byte_size'] = (elements // 32) * 18
        elif ty == 23:
            if tensor['dims'][0] % 256 != 0:
                raise ValueError(f"IQ4_XS tensor {tensor['name']} ne[0] not multiple of 256")
            tensor['byte_size'] = (elements // 256) * 136
        elif ty in (1, 30):
            tensor['byte_size'] = elements * 2
        else:
            raise ValueError(f"unsupported ggml type {ty} for {tensor['name']}")
        tensor['absolute_offset'] = data_start + tensor['offset']
        if tensor['absolute_offset'] + tensor['byte_size'] > file_size:
            raise ValueError(f"tensor {tensor['name']} exceeds file size")
    return {'version': version, 'tensor_count': tensor_count, 'kv_count': kv_count,
            'alignment': alignment, 'data_start': data_start, 'tensors': tensors,
            'imatrix_recipe': imatrix_recipe}


def _get_scale_min_k4(j, q):
    if j < 4:
        return (q[:, j] & 63), (q[:, j + 4] & 63)
    d = ((q[:, j + 4] & 0xF) | ((q[:, j - 4] >> 6) << 4)).astype(np.uint8)
    m = ((q[:, j + 4] >> 4) | ((q[:, j] >> 6) << 4)).astype(np.uint8)
    return d, m


def _fp16_pair(raw, offset, blocks):
    values = raw[:, offset:offset + 2].copy().view('<f2').astype(np.float32).reshape(blocks)
    if not np.all(np.isfinite(values)):
        raise ValueError(f'non-finite FP16 super-scale at byte offset {offset}')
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


def dequantize_iq4_nl(raw):
    blocks = raw.shape[0]
    d = _fp16_pair(raw, 0, blocks)
    qs = raw[:, 2:18]
    out = np.empty((blocks, 32), dtype=np.float32)
    for j in range(16):
        out[:, j] = (d * IQ4_NL_VALUES[qs[:, j] & 15]).astype(np.float32)
        out[:, j + 16] = (d * IQ4_NL_VALUES[qs[:, j] >> 4]).astype(np.float32)
    return out


def dequantize_iq4_xs(raw):
    blocks = raw.shape[0]
    d = _fp16_pair(raw, 0, blocks)
    scales_h = raw[:, 2:4].copy().view('<u2').reshape(blocks)
    scales_l = raw[:, 4:8]
    qs = raw[:, 8:136]
    out = np.empty((blocks, 256), dtype=np.float32)
    for ib in range(8):
        ls = (((scales_l[:, ib // 2] >> (4 * (ib % 2))) & 15) |
              (((scales_h >> (2 * ib)) & 3) << 4)).astype(np.int32)
        dl = (d * (ls - 32).astype(np.float32)).astype(np.float32)
        q = qs[:, 16 * ib:16 * (ib + 1)]
        for j in range(16):
            out[:, 32 * ib + j] = dl * IQ4_NL_VALUES[q[:, j] & 15]
            out[:, 32 * ib + j + 16] = dl * IQ4_NL_VALUES[q[:, j] >> 4]
    return out


DEQUANTIZERS = {10: dequantize_q2_k, 11: dequantize_q3_k, 12: dequantize_q4_k,
                13: dequantize_q5_k, 14: dequantize_q6_k,
                20: dequantize_iq4_nl, 23: dequantize_iq4_xs}


def dequantize_tensor(mapping, tensor, stats):
    dims = tensor['dims']
    name = tensor['name']
    ty = tensor['type']
    elements = 1
    for dim in dims:
        elements *= dim
    offset = tensor['absolute_offset']
    type_name = TYPE_NAMES[ty]
    stats['types'][type_name] += 1
    if ty == 8:
        blocks = elements // 32
        raw = np.frombuffer(mapping, dtype=np.uint8, count=blocks * 34, offset=offset).reshape(blocks, 34)
        scale_bits = raw[:, :2].copy().view('<f2').reshape(-1)
        if not np.all(np.isfinite(scale_bits)):
            raise ValueError(f'non-finite Q8_0 scale in {name}')
        scales = scale_bits.astype(np.float32)
        quants = raw[:, 2:].view(np.int8).astype(np.float32)
        values = scales[:, None] * quants
        stats['blocks']['Q8_0'] += blocks
    elif ty == 20:
        blocks = elements // 32
        raw = np.frombuffer(mapping, dtype=np.uint8, count=blocks * 18, offset=offset).reshape(blocks, 18)
        try:
            values = DEQUANTIZERS[ty](raw)
        except ValueError as exc:
            raise ValueError(f'{exc} in {name}') from None
        stats['blocks']['IQ4_NL'] += blocks
    elif ty == 23:
        blocks = elements // 256
        raw = np.frombuffer(mapping, dtype=np.uint8, count=blocks * 136, offset=offset).reshape(blocks, 136)
        try:
            values = DEQUANTIZERS[ty](raw)
        except ValueError as exc:
            raise ValueError(f'{exc} in {name}') from None
        stats['blocks']['IQ4_XS'] += blocks
    elif ty in K_BLOCK_BYTES:
        block_bytes = K_BLOCK_BYTES[ty]
        blocks = elements // 256
        raw = np.frombuffer(mapping, dtype=np.uint8, count=blocks * block_bytes, offset=offset).reshape(blocks, block_bytes)
        try:
            values = DEQUANTIZERS[ty](raw)
        except ValueError as exc:
            raise ValueError(f'{exc} in {name}') from None
        stats['blocks'][type_name] += blocks
    elif ty == 1:
        values = np.frombuffer(mapping, dtype='<f2', count=elements, offset=offset).astype(np.float32)
    elif ty == 0:
        values = np.frombuffer(mapping, dtype='<f4', count=elements, offset=offset).astype(np.float32)
    elif ty == 30:
        bits = np.frombuffer(mapping, dtype='<u2', count=elements, offset=offset).astype(np.uint32) << 16
        values = bits.view(np.float32)
    else:
        raise ValueError(f'unsupported tensor type {ty}')
    values = values.reshape(-1).astype(np.float32, copy=False)
    return values.reshape(tuple(reversed(dims)))


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a)
    nb = sum(y * y for y in b)
    return dot / math.sqrt(na * nb) if na > 0 and nb > 0 else -2.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gguf', required=True, help='Read-only EmbeddingGemma 2 K-quant GGUF source')
    parser.add_argument('--model-dir', required=True, help='Read-only official google/embeddinggemma-2 directory')
    parser.add_argument('--cases', default='tools/gemma_embedding_reference/references/google-embeddinggemma-2/cases.json')
    parser.add_argument('--mrl-cases', default='tools/gemma_embedding_reference/references/google-embeddinggemma-2/mrl_cases.json')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--label', default='')
    args = parser.parse_args()
    gguf_path = Path(args.gguf).resolve()
    model_dir = Path(args.model_dir).resolve()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    official_cases = json.loads(Path(args.cases).read_text())
    official_mrl = json.loads(Path(args.mrl_cases).read_text())
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    import torch
    import transformers
    from transformers import AutoConfig, AutoTokenizer, EmbeddingGemma2TextModel
    started = time.perf_counter()
    with gguf_path.open('rb') as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mapping:
        header = parse_gguf(mapping, gguf_path)
        stats = {'types': {name: 0 for name in ALL_TYPES},
                 'blocks': {name: 0 for name in ('Q8_0', 'IQ4_NL', 'IQ4_XS') + K_TYPES}}
        state = {}
        embedding_table_type = ''
        for tensor in header['tensors']:
            key = model_key_for_gguf(tensor['name'])
            if tensor['name'] == 'token_embd.weight':
                embedding_table_type = TYPE_NAMES[tensor['type']]
            array = dequantize_tensor(mapping, tensor, stats)
            state[key] = torch.from_numpy(np.ascontiguousarray(array))
        header_bytes = header['data_start']
    if embedding_table_type not in ALL_TYPES:
        raise SystemExit(f'unsupported source embedding type {embedding_table_type}')
    if header['imatrix_recipe']:
        present = [name for name in COMPOSITION_ORDER if stats['types'].get(name, 0) > 0]
        expected_source_dtype = 'ud-mixed-' + '+'.join(name.lower() for name in present) + '-gguf'
    else:
        expected_source_dtype = embedding_table_type.lower() + '-gguf'
    label = args.label or (gguf_path.stem.split('embeddinggemma-2-', 1)[-1])
    config = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    text_config = config.text_config
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    torch.set_default_dtype(torch.float32)
    model = EmbeddingGemma2TextModel(text_config)
    model.eval()
    expected = model.state_dict()
    missing = sorted(set(expected.keys()) - set(state.keys()))
    extra = sorted(set(state.keys()) - set(expected.keys()))
    if missing or extra:
        raise SystemExit(f'state key mismatch: missing={missing[:8]} extra={extra[:8]}')
    for key, value in expected.items():
        if tuple(state[key].shape) != tuple(value.shape):
            raise SystemExit(f'shape mismatch for {key}: {tuple(state[key].shape)} vs {tuple(value.shape)}')
    model.load_state_dict(state, strict=True)
    del state
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    bos_id, eos_id = tokenizer.bos_token_id, tokenizer.eos_token_id
    if (bos_id, eos_id) != (2, 1):
        raise SystemExit(f'unexpected special token ids: bos={bos_id} eos={eos_id}')
    official_by_id = {c['id']: c for c in official_cases['cases']}
    official_mrl_by_id = {c['id']: c for c in official_mrl['cases']}
    cases, mrl_cases, timings = [], [], {}
    official_cosines = {}
    official_mrl_cosines = {str(dim): [] for dim in (128, 256, 512, 768)}
    for case in official_cases['cases']:
        case_id, text = case['id'], case['input']
        content_ids = tokenizer(text, add_special_tokens=False)['input_ids']
        token_ids = [bos_id] + content_ids + [eos_id]
        if len(token_ids) != int(case.get('token_count', -1)) or token_ids != case.get('token_ids', token_ids):
            raise SystemExit(f'tokenization mismatch for {case_id}')
        if len(token_ids) > 64:
            raise SystemExit(f'case {case_id} exceeds 64-token bucket')
        case_start = time.perf_counter()
        with torch.no_grad():
            hidden = model(input_ids=torch.tensor([token_ids], dtype=torch.long)).last_hidden_state.float()
            pooled = hidden[0].mean(dim=0)
            embedding = (pooled / torch.linalg.vector_norm(pooled)).tolist()
            mrl = {}
            for dim in (128, 256, 512, 768):
                leading = pooled[:dim]
                mrl[str(dim)] = (leading / torch.linalg.vector_norm(leading)).tolist()
        timings[case_id] = round((time.perf_counter() - case_start) * 1000.0, 2)
        if len(embedding) != 768 or not all(isinstance(v, float) and math.isfinite(v) for v in embedding):
            raise SystemExit(f'invalid {embedding_table_type} reference embedding for {case_id}')
        official_embedding = official_by_id[case_id]['embedding']
        official_cos = cosine(embedding, official_embedding)
        official_max_diff = max(abs(a - b) for a, b in zip(embedding, official_embedding))
        official_cosines[case_id] = official_cos
        cases.append({'id': case_id, 'input': text, 'input_type': 'raw', 'token_ids': token_ids,
                      'token_count': len(token_ids), 'embedding': embedding,
                      'official_cosine': official_cos, 'official_max_abs_diff': official_max_diff})
        mrl_entry = {'id': case_id, 'input': text, 'token_ids': token_ids, 'token_count': len(token_ids), 'mrl_embeddings': mrl}
        for dim in (128, 256, 512, 768):
            official_cosines[f'{case_id}:mrl{dim}'] = cosine(mrl[str(dim)], official_mrl_by_id[case_id]['mrl_embeddings'][str(dim)])
            official_mrl_cosines[str(dim)].append(official_cosines[f'{case_id}:mrl{dim}'])
        mrl_cases.append(mrl_entry)
    overflow = official_cases['overflow']
    k_blocks = {name: stats['blocks'][name] for name in K_TYPES}
    k_elements = {name: stats['blocks'][name] * 256 for name in K_TYPES}
    q8_blocks = stats['blocks']['Q8_0']
    iq4_blocks = {name: stats['blocks'][name] for name in ('IQ4_NL', 'IQ4_XS')}
    tensor_names_by_type = {name: sorted(t['name'] for t in header['tensors'] if TYPE_NAMES.get(t['type']) == name) for name in ALL_TYPES}
    source_info = {'path': str(gguf_path), 'basename': gguf_path.name, 'bytes': gguf_path.stat().st_size,
                   'sha256': sha256_file(gguf_path), 'gguf_version': header['version'],
                   'tensor_count': header['tensor_count'], 'kv_count': header['kv_count'],
                   'alignment_bytes': header['alignment'], 'tensor_data_offset': header_bytes,
                   'tensor_type_counts': stats['types'], 'embedding_table_type': embedding_table_type,
                   'tensor_names_by_type': tensor_names_by_type,
                   'imatrix_recipe': header['imatrix_recipe'],
                   'k_quant_blocks': k_blocks, 'k_quant_elements': k_elements,
                   'iq4_blocks': iq4_blocks,
                   'iq4_elements': {name: iq4_blocks[name] * (32 if name == 'IQ4_NL' else 256) for name in iq4_blocks},
                   'q8_0_blocks': q8_blocks, 'q8_0_elements': q8_blocks * 32,
                   'k_super_block_elements': 256,
                   'k_block_bytes': {name: K_BLOCK_BYTES[code] for code, name in TYPE_NAMES.items() if name in K_TYPES},
                   'dequantization': 'GGML K-quant super-blocks (QK_K=256) with finite little-endian FP16 d/dmin where present; IQ4_NL/IQ4_XS non-linear 4-bit blocks (finite FP16 d, 16-value iq4nl table); low/high-bit scaled quants per official ggml dequantize_row_* layouts'}
    if sum(k_blocks.values()) == 0:
        raise SystemExit('source contains no K-quant tensors')
    reference_meta = {
        'profile': f'same-source-{expected_source_dtype}-dequant-cpu-fp32',
        'precision': f'FP32 compute over weights independently dequantized from the {expected_source_dtype} GGUF source',
        'torch': torch.__version__, 'transformers': transformers.__version__, 'device': 'cpu',
        'tokenization': '[<bos>] + tokenizer.encode(text, add_special_tokens=False) + [<eos>]',
        'pooling': 'mean over all real input tokens (attention mask all ones)',
        'normalization': 'L2', 'cosine_min': 0.995}
    cases_doc = {'format': 'gemma-ud-mixed-dequant-reference/1',
                 'model': {'id': EXPECTED_MODEL_ID, 'revision': EXPECTED_REVISION, 'license': 'Apache-2.0'},
                 'source': source_info, 'reference': reference_meta, 'cases': cases, 'overflow': overflow,
                 'official_reference_comparison': {'cases': official_cosines,
                    'native_min_cosine': min(official_cosines.values()),
                    'mrl_min_cosine_by_dim': {d: min(v) for d, v in official_mrl_cosines.items()}}}
    cases_path = out_dir / 'cases.json'
    cases_path.write_text(json.dumps(cases_doc, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    mrl_doc = {'format': 'gemma-ud-mixed-dequant-mrl-reference/1', 'model': cases_doc['model'],
               'source': source_info, 'reference': reference_meta,
               'mrl_rule': 'keep the leading d dimensions of the pooled FP32 projected vector, then L2-normalize again',
               'cases': mrl_cases, 'official_reference_comparison': {'mrl_min_cosine_by_dim': {d: min(v) for d, v in official_mrl_cosines.items()}}}
    mrl_path = out_dir / 'mrl_cases.json'
    mrl_path.write_text(json.dumps(mrl_doc, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    manifest = {'format': 'gemma-ud-mixed-dequant-reference-manifest/1',
                'generator': 'tools/t16c_reference/generate_ud_reference.py',
                'label': label, 'expected_source_dtype': expected_source_dtype,
                'model': cases_doc['model'], 'source': source_info, 'reference': reference_meta,
                'official_cases_sha256': sha256_file(Path(args.cases)),
                'official_mrl_cases_sha256': sha256_file(Path(args.mrl_cases)),
                'cases': [{'id': c['id'], 'token_count': c['token_count'], 'official_cosine': official_cosines[c['id']]} for c in cases],
                'mrl_min_cosine_by_dim_official': {d: min(v) for d, v in official_mrl_cosines.items()},
                'cases_json': {'sha256': sha256_file(cases_path), 'size': cases_path.stat().st_size},
                'mrl_cases_json': {'sha256': sha256_file(mrl_path), 'size': mrl_path.stat().st_size},
                'timings_ms': timings, 'total_seconds': round(time.perf_counter() - started, 2),
                'host': {'platform': platform.platform(), 'machine': platform.machine(), 'python': platform.python_version()}}
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'wrote {cases_path} ({len(cases)} cases, sha256 {manifest["cases_json"]["sha256"]})')
    print('source label=' + label + ' source_dtype=' + expected_source_dtype + ' tensor_types=' + json.dumps(stats['types'], sort_keys=True))
    print('blocks=' + json.dumps(k_blocks, sort_keys=True) + ' q8_0_blocks=' + str(q8_blocks))
    print(f'vs official high-precision reference: native_min_cosine={min(official_cosines[c["id"]] for c in cases):.9f}')
    print('official mrl_min_cosine_by_dim=' + json.dumps({d: round(min(v), 9) for d, v in official_mrl_cosines.items()}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
