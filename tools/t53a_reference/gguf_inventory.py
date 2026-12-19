#!/usr/bin/env python3
"""Independent read-only GGUF v2/v3 inventory and scale statistics (T53a).

External reference/evidence helper only. The native engine has zero Python
dependency. This parser does not import or call engine code: it walks the
GGUF metadata/tensor-info regions directly with struct/mmap and scans the
quantized block scale fields to record observed scale ranges, zero/subnormal
counts and finiteness for every GGML tensor type used by T53a sources.
"""
import mmap
import os
import struct

TYPE_NAMES = {0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 9: 'Q8_1',
              10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 15: 'Q8_K',
              20: 'IQ4_NL', 23: 'IQ4_XS', 30: 'BF16'}
K_BLOCK_BYTES = {10: 84, 11: 110, 12: 144, 13: 176, 14: 210}
IQ4_BLOCK_BYTES = {20: 18, 23: 136}
BLOCK_ELEMENTS = {8: 32, 10: 256, 11: 256, 12: 256, 13: 256, 14: 256, 20: 32, 23: 256}
BLOCK_BYTES = {8: 34, **K_BLOCK_BYTES, **IQ4_BLOCK_BYTES}
SCALE_OFFSETS = {
    8: [('d', 0)],
    10: [('d', 80), ('dmin', 82)],
    11: [('d', 108)],
    12: [('d', 0), ('dmin', 2)],
    13: [('d', 0), ('dmin', 2)],
    14: [('d', 208)],
    20: [('d', 0)],
    23: [('d', 0)],
}
TYPE_LAYOUT = {
    'F32': {'ggml_code': 0, 'block_elements': 1, 'block_bytes': 4, 'scale_fields': 'none (unquantized FP32)',
            'dequant': 'y = x (IEEE FP32 value bytes)'},
    'F16': {'ggml_code': 1, 'block_elements': 1, 'block_bytes': 2, 'scale_fields': 'none (unquantized FP16)',
            'dequant': 'y = fp16(x)'},
    'BF16': {'ggml_code': 30, 'block_elements': 1, 'block_bytes': 2, 'scale_fields': 'none (unquantized BF16)',
             'dequant': 'y = bf16(x) (upper 16 bits of FP32)'},
    'Q8_0': {'ggml_code': 8, 'block_elements': 32, 'block_bytes': 34,
             'scale_fields': 'd: FP16 at block byte 0',
             'dequant': 'y[i] = float(fp16(d)) * float(int8(qs[i]))'},
    'Q2_K': {'ggml_code': 10, 'block_elements': 256, 'block_bytes': 84,
             'scale_fields': 'd: FP16 at 80; dmin: FP16 at 82; scales[16] 4-bit sc/ml',
             'dequant': 'dl=d*(sc&15); ml=dmin*(sc>>4); y=dl*(2-bit q)-ml'},
    'Q3_K': {'ggml_code': 11, 'block_elements': 256, 'block_bytes': 110,
             'scale_fields': 'd: FP16 at 108; 6-bit int8 scales in 12-byte packed field',
             'dequant': 'y=d*(signed_6bit_scale-32)*(2-bit q - (hmask bit?0:4))'},
    'Q4_K': {'ggml_code': 12, 'block_elements': 256, 'block_bytes': 144,
             'scale_fields': 'd: FP16 at 0; dmin: FP16 at 2; get_scale_min_k4 6-bit sc/m',
             'dequant': 'dl=d*sc; ml=dmin*m; y=dl*q4-m'},
    'Q5_K': {'ggml_code': 13, 'block_elements': 256, 'block_bytes': 176,
             'scale_fields': 'd: FP16 at 0; dmin: FP16 at 2; get_scale_min_k4 6-bit sc/m; qh high bits',
             'dequant': 'dl=d*sc; ml=dmin*m; y=dl*(q4 + 16*qh_bit)-ml'},
    'Q6_K': {'ggml_code': 14, 'block_elements': 256, 'block_bytes': 210,
             'scale_fields': 'd: FP16 at 208; 16 signed int8 sub-scales',
             'dequant': 'y=d*scales[j]*(6-bit q-32)'},
    'IQ4_NL': {'ggml_code': 20, 'block_elements': 32, 'block_bytes': 18,
               'scale_fields': 'd: FP16 at 0; 16 packed nibble bytes',
               'dequant': 'y=d*kvalues_iq4nl[nibble] (low nibbles first 16, high nibbles last 16)'},
    'IQ4_XS': {'ggml_code': 23, 'block_elements': 256, 'block_bytes': 136,
               'scale_fields': 'd: FP16 at 0; scales_h: u16 at 2 (2 bits/32-elem group); scales_l: 4 bytes at 4 (4 bits/group)',
               'dequant': 'dl=d*((((scales_h>>(2*g))&3)<<4 | 4-bit scales_l[g])-32); y=dl*kvalues_iq4nl[nibble]'},
}
SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


class GGUFParseError(ValueError):
    pass


def _read_string(data, pos, size):
    if pos + 8 > size:
        raise GGUFParseError('truncated string length')
    length = struct.unpack_from('<Q', data, pos)[0]
    start = pos + 8
    if start + length > size:
        raise GGUFParseError('truncated string value')
    return bytes(data[start:start + length]), start + length


def _skip_value(data, pos, value_type, size):
    if value_type == 8:
        return _read_string(data, pos, size)[1]
    if value_type == 9:
        if pos + 12 > size:
            raise GGUFParseError('truncated array header')
        element_type, count = struct.unpack_from('<IQ', data, pos)
        pos += 12
        if element_type == 8:
            for _ in range(count):
                pos = _read_string(data, pos, size)[1]
            return pos
        if element_type == 9:
            for _ in range(count):
                pos = _skip_value(data, pos, 9, size)
            return pos
        if element_type not in SCALAR_SIZES:
            raise GGUFParseError('unknown array element type %d' % element_type)
        return pos + count * SCALAR_SIZES[element_type]
    if value_type not in SCALAR_SIZES:
        raise GGUFParseError('unknown metadata value type %d' % value_type)
    return pos + SCALAR_SIZES[value_type]


def _payload_bytes(dims, ggml_type):
    elements = 1
    for dim in dims:
        elements *= dim
    if ggml_type == 0:
        return elements * 4
    if ggml_type in (1, 30):
        return elements * 2
    if ggml_type in BLOCK_ELEMENTS:
        if dims[0] % BLOCK_ELEMENTS[ggml_type] != 0:
            raise GGUFParseError('%s ne[0] not block-aligned' % TYPE_NAMES[ggml_type])
        return (elements // BLOCK_ELEMENTS[ggml_type]) * BLOCK_BYTES[ggml_type]
    raise GGUFParseError('unsupported ggml type %d' % ggml_type)


def _new_fp16_stat():
    return {'blocks': 0, 'finite_blocks': 0, 'nonfinite_blocks': 0, 'zero_blocks': 0,
            'subnormal_blocks': 0, 'negative_blocks': 0, 'min': None, 'max': None,
            'max_abs': 0.0, 'first_nonfinite_raw_bits': None}


def _add_fp16_bits(stat, bits):
    stat['blocks'] += 1
    sign = (bits >> 15) & 1
    exponent = (bits >> 10) & 0x1f
    mantissa = bits & 0x3ff
    if exponent == 0x1f:
        stat['nonfinite_blocks'] += 1
        if stat['first_nonfinite_raw_bits'] is None:
            stat['first_nonfinite_raw_bits'] = '0x%04x' % bits
        return
    stat['finite_blocks'] += 1
    if exponent == 0 and mantissa == 0:
        stat['zero_blocks'] += 1
    elif exponent == 0:
        stat['subnormal_blocks'] += 1
    value = struct.unpack('<e', struct.pack('<H', bits))[0]
    if sign and not (exponent == 0 and mantissa == 0):
        stat['negative_blocks'] += 1
    stat['min'] = value if stat['min'] is None else min(stat['min'], value)
    stat['max'] = value if stat['max'] is None else max(stat['max'], value)
    stat['max_abs'] = max(stat['max_abs'], abs(value))


def parse_gguf(path, compute_scales=True):
    """Return an independent inventory of a read-only GGUF file."""
    size = os.path.getsize(path)
    if size < 24:
        raise GGUFParseError('file too short')
    with open(path, 'rb') as handle:
        mm = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            if bytes(mm[:4]) != b'GGUF':
                raise GGUFParseError('not GGUF')
            version, tensor_count, kv_count = struct.unpack_from('<IQQ', mm, 4)
            if version not in (2, 3):
                raise GGUFParseError('unsupported GGUF version %d' % version)
            pos = 24
            kv = {}
            kv_offsets = {}
            architecture = ''
            alignment = 32
            file_type = None
            imatrix_keys = []
            for _ in range(kv_count):
                key_bytes, pos = _read_string(mm, pos, size)
                key = key_bytes.decode('utf-8', 'replace')
                if pos + 4 > size:
                    raise GGUFParseError('truncated metadata value type')
                value_type = struct.unpack_from('<I', mm, pos)[0]
                pos += 4
                value_start = pos
                if value_type == 8:
                    value_bytes, pos = _read_string(mm, pos, size)
                    kv[key] = value_bytes.decode('utf-8', 'replace')
                elif value_type in (4, 5):
                    kv[key] = struct.unpack_from('<i' if value_type == 5 else '<I', mm, pos)[0]
                    pos += 4
                elif value_type in (10, 11):
                    kv[key] = struct.unpack_from('<q' if value_type == 11 else '<Q', mm, pos)[0]
                    pos += 8
                elif value_type == 6:
                    kv[key] = struct.unpack_from('<f', mm, pos)[0]
                    pos += 4
                elif value_type == 7:
                    kv[key] = bool(mm[pos])
                    pos += 1
                elif value_type in (0, 1, 2, 3):
                    kv[key] = None
                    pos += SCALAR_SIZES[value_type]
                elif value_type == 12:
                    kv[key] = struct.unpack_from('<d', mm, pos)[0]
                    pos += 8
                else:
                    kv[key] = '<array-or-skipped>'
                    pos = _skip_value(mm, pos, value_type, size)
                kv_offsets[key] = {'type': value_type, 'value_offset': value_start, 'value_end': pos}
                if key == 'general.architecture':
                    architecture = kv[key] if isinstance(kv[key], str) else ''
                if key == 'general.alignment' and isinstance(kv[key], int):
                    alignment = kv[key]
                if key == 'general.file_type' and isinstance(kv[key], int):
                    file_type = kv[key]
                if key.startswith('quantize.imatrix.'):
                    imatrix_keys.append(key)
            tensors = []
            for index in range(tensor_count):
                name_bytes, pos = _read_string(mm, pos, size)
                name = name_bytes.decode('utf-8')
                if pos + 4 > size:
                    raise GGUFParseError('truncated tensor rank')
                ndims = struct.unpack_from('<I', mm, pos)[0]
                dims_offset = pos + 4
                if ndims == 0 or ndims > 8 or dims_offset + 8 * ndims + 12 > size:
                    raise GGUFParseError('invalid tensor descriptor for %s' % name)
                dims = list(struct.unpack_from('<' + 'Q' * ndims, mm, dims_offset))
                pos = dims_offset + 8 * ndims
                type_offset = pos
                ggml_type = struct.unpack_from('<I', mm, type_offset)[0]
                offset_offset = pos + 4
                offset = struct.unpack_from('<Q', mm, offset_offset)[0]
                pos += 12
                payload = _payload_bytes(dims, ggml_type)
                elements = 1
                for dim in dims:
                    elements *= dim
                tensors.append({
                    'index': index, 'name': name, 'dims': dims, 'elements': elements,
                    'ggml_type': ggml_type, 'type_name': TYPE_NAMES.get(ggml_type, 'type_%d' % ggml_type),
                    'offset': offset, 'byte_size': payload,
                    'dims_offset': dims_offset, 'type_offset': type_offset, 'offset_offset': offset_offset,
                })
            info_end = pos
            if alignment <= 0 or (alignment & (alignment - 1)) != 0:
                raise GGUFParseError('invalid alignment')
            data_start = (info_end + alignment - 1) // alignment * alignment
            for tensor in tensors:
                tensor['absolute_offset'] = data_start + tensor['offset']
                if tensor['absolute_offset'] + tensor['byte_size'] > size:
                    raise GGUFParseError('tensor %s exceeds file size' % tensor['name'])
            type_counts = {}
            type_payload = {}
            for tensor in tensors:
                name = tensor['type_name']
                type_counts[name] = type_counts.get(name, 0) + 1
                type_payload[name] = type_payload.get(name, 0) + tensor['byte_size']
            inventory = {
                'path': str(path), 'basename': os.path.basename(str(path)), 'bytes': size,
                'version': version, 'tensor_count': tensor_count, 'kv_count': kv_count,
                'general_architecture': architecture, 'general_file_type': file_type,
                'alignment': alignment, 'info_end': info_end, 'data_start': data_start,
                'has_dynamic_imatrix_recipe': bool(imatrix_keys), 'imatrix_keys': sorted(imatrix_keys),
                'kv_names': sorted(kv_offsets.keys()), 'kv_offsets': kv_offsets,
                'kv_scalars': {k: v for k, v in kv.items()
                               if isinstance(v, (str, int, bool, float)) and len(k) < 120
                               and not k.startswith('tokenizer.ggml.')},
                'tensor_type_counts': dict(sorted(type_counts.items())),
                'tensor_payload_bytes_by_type': dict(sorted(type_payload.items())),
                'embedding_table_type': next((t['type_name'] for t in tensors if t['name'] == 'token_embd.weight'), None),
                'tensors': [{k: t[k] for k in ('index', 'name', 'dims', 'elements', 'ggml_type', 'type_name', 'offset', 'absolute_offset', 'byte_size', 'dims_offset', 'type_offset', 'offset_offset')} for t in tensors],
            }
            stats = {}
            if compute_scales:
                for type_name in sorted(type_counts):
                    stats[type_name] = {
                        'tensor_count': type_counts[type_name],
                        'elements': sum(t['elements'] for t in tensors if t['type_name'] == type_name),
                        'payload_bytes': type_payload[type_name],
                    }
                for tensor in tensors:
                    ggml_type = tensor['ggml_type']
                    if ggml_type not in SCALE_OFFSETS:
                        continue
                    entry = stats[tensor['type_name']]
                    block_elements = BLOCK_ELEMENTS[ggml_type]
                    block_bytes = BLOCK_BYTES[ggml_type]
                    blocks = tensor['elements'] // block_elements
                    entry['blocks'] = entry.get('blocks', 0) + blocks
                    fields = SCALE_OFFSETS[ggml_type]
                    for field_name, _ in fields:
                        entry.setdefault(field_name, _new_fp16_stat())
                    if ggml_type == 23:
                        entry.setdefault('scales_h', {'min': None, 'max': None, 'values': 0})
                        entry.setdefault('scales_l', {'min': None, 'max': None, 'values': 0})
                    base = tensor['absolute_offset']
                    unpack_h = struct.unpack_from
                    for block in range(blocks):
                        block_base = base + block * block_bytes
                        for field_name, field_offset in fields:
                            bits = unpack_h('<H', mm, block_base + field_offset)[0]
                            _add_fp16_bits(entry[field_name], bits)
                        if ggml_type == 23:
                            scales_h = unpack_h('<H', mm, block_base + 2)[0]
                            sh = entry['scales_h']
                            sh['min'] = scales_h if sh['min'] is None else min(sh['min'], scales_h)
                            sh['max'] = scales_h if sh['max'] is None else max(sh['max'], scales_h)
                            sh['values'] += 1
                            for byte_index in range(4):
                                byte = mm[block_base + 4 + byte_index]
                                for nibble in (byte & 0x0f, byte >> 4):
                                    sl = entry['scales_l']
                                    sl['min'] = nibble if sl['min'] is None else min(sl['min'], nibble)
                                    sl['max'] = nibble if sl['max'] is None else max(sl['max'], nibble)
                                    sl['values'] += 1
            inventory['type_scale_stats'] = stats
            return inventory
        finally:
            mm.close()


if __name__ == '__main__':
    import json
    import sys
    for source_path in sys.argv[1:]:
        result = parse_gguf(source_path)
        print(json.dumps({'path': result['path'], 'bytes': result['bytes'],
                          'architecture': result['general_architecture'],
                          'type_counts': result['tensor_type_counts'],
                          'embedding_table_type': result['embedding_table_type'],
                          'type_scale_stats': result['type_scale_stats']}, sort_keys=True))
