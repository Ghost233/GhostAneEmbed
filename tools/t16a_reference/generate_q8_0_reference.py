#!/usr/bin/env python3
"""Independent same-source CPU FP32 reference for a read-only GGUF Q8_0 source (T16a).

External verification harness only; the native engine has zero Python runtime
dependency. This script independently parses the GGUF container, dequantizes
Q8_0 blocks (FP16 scale d + 32 x int8 qs -> d * qs), maps llama.cpp
gemma-embedding2 names to the official Hugging Face EmbeddingGemma 2 text
model and computes FP32 reference vectors on CPU. It also records the
comparison against the pinned official BF16-checkpoint reference.
"""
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

EXPECTED_MODEL_ID = 'google/embeddinggemma-2'
EXPECTED_REVISION = 'f9972ac22e696a105c482202646979e33e4b5a1e'

# Independent GGUF gemma-embedding2 -> EmbeddingGemma2TextModel state key map.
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
        if len(parts) == 4 and parts[1].isdigit() and parts[2] == 'blk':
            raise ValueError(f'unexpected GGUF tensor name: {name}')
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
    for _ in range(kv_count):
        key, pos = read_string(pos)
        value_type = struct.unpack_from('<I', mapping, pos)[0]
        pos += 4
        if key == b'general.architecture':
            length = struct.unpack_from('<Q', mapping, pos)[0]
            architecture = mapping[pos + 8:pos + 8 + length].decode('utf-8')
        if key == b'general.alignment':
            alignment = struct.unpack_from('<I', mapping, pos)[0]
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
        if tensor['type'] == 8:
            if tensor['dims'][0] % 32 != 0:
                raise ValueError(f"Q8_0 tensor {tensor['name']} ne[0] not multiple of 32")
            blocks = elements // 32
            tensor['byte_size'] = blocks * 34
        elif tensor['type'] in (0, 1):
            tensor['byte_size'] = elements * (4 if tensor['type'] == 0 else 2)
        else:
            raise ValueError(f"unsupported ggml type {tensor['type']} for {tensor['name']}")
        tensor['absolute_offset'] = data_start + tensor['offset']
        if tensor['absolute_offset'] + tensor['byte_size'] > file_size:
            raise ValueError(f"tensor {tensor['name']} exceeds file size")
    return {'version': version, 'tensor_count': tensor_count, 'kv_count': kv_count,
            'alignment': alignment, 'data_start': data_start, 'tensors': tensors}


def dequantize_tensor(mapping, tensor, stats):
    import numpy as np
    dims = tensor['dims']
    name = tensor['name']
    elements = 1
    for dim in dims:
        elements *= dim
    offset = tensor['absolute_offset']
    if tensor['type'] == 8:
        blocks = elements // 32
        raw = np.frombuffer(mapping, dtype=np.uint8, count=blocks * 34, offset=offset).reshape(blocks, 34)
        scale_bits = raw[:, :2].copy().view('<f2').reshape(-1)
        if not np.all(np.isfinite(scale_bits)):
            raise ValueError(f"non-finite Q8_0 scale in {name}")
        scales = scale_bits.astype(np.float32)
        quants = raw[:, 2:].view(np.int8).astype(np.float32)
        values = scales[:, None] * quants
        stats['q8_0_blocks'] += blocks
        stats['q8_0_elements'] += elements
        stats['types']['Q8_0'] += 1
    elif tensor['type'] == 1:
        values = np.frombuffer(mapping, dtype='<f2', count=elements, offset=offset).astype(np.float32)
        stats['types']['F16'] += 1
    elif tensor['type'] == 0:
        values = np.frombuffer(mapping, dtype='<f4', count=elements, offset=offset).astype(np.float32)
        stats['types']['F32'] += 1
    else:
        raise ValueError(f'unsupported tensor type {tensor["type"]}')
    values = values.reshape(-1).astype(np.float32, copy=False)
    return values.reshape(tuple(reversed(dims)))


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a)
    nb = sum(y * y for y in b)
    return dot / math.sqrt(na * nb) if na > 0 and nb > 0 else -2.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gguf', required=True, help='Read-only EmbeddingGemma 2 Q8_0 GGUF source')
    parser.add_argument('--model-dir', required=True, help='Read-only official google/embeddinggemma-2 directory')
    parser.add_argument('--cases', default='tools/gemma_embedding_reference/references/google-embeddinggemma-2/cases.json')
    parser.add_argument('--mrl-cases', default='tools/gemma_embedding_reference/references/google-embeddinggemma-2/mrl_cases.json')
    parser.add_argument('--out-dir', default='tools/t16a_reference/references/q8_0')
    args = parser.parse_args()
    gguf_path = Path(args.gguf).resolve()
    model_dir = Path(args.model_dir).resolve()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    official_cases = json.loads(Path(args.cases).read_text())
    official_mrl = json.loads(Path(args.mrl_cases).read_text())
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    import numpy as np
    import torch
    import transformers
    from transformers import AutoConfig, AutoTokenizer, EmbeddingGemma2TextModel

    started = time.perf_counter()
    with gguf_path.open('rb') as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mapping:
        header = parse_gguf(mapping, gguf_path)
        stats = {'types': {'F32': 0, 'F16': 0, 'BF16': 0, 'Q8_0': 0}, 'q8_0_blocks': 0, 'q8_0_elements': 0}
        state = {}
        for tensor in header['tensors']:
            key = model_key_for_gguf(tensor['name'])
            array = dequantize_tensor(mapping, tensor, stats)
            state[key] = torch.from_numpy(np.ascontiguousarray(array))
        header_bytes = header['data_start']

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
    cases = []
    mrl_cases = []
    timings = {}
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
            raise SystemExit(f'invalid Q8_0 reference embedding for {case_id}')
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
    source_info = {'path': str(gguf_path), 'basename': gguf_path.name, 'bytes': gguf_path.stat().st_size,
                   'sha256': sha256_file(gguf_path), 'gguf_version': header['version'],
                   'tensor_count': header['tensor_count'], 'kv_count': header['kv_count'],
                   'alignment_bytes': header['alignment'], 'tensor_data_offset': header['data_start'],
                   'tensor_type_counts': stats['types'], 'q8_0_blocks': stats['q8_0_blocks'],
                   'q8_0_elements': stats['q8_0_elements'], 'dequantization': 'x[i] = float(fp16(d)) * int8(qs[i]) per 32-element block'}
    if stats['types']['Q8_0'] == 0:
        raise SystemExit('source contains no Q8_0 tensors')
    reference_meta = {
        'profile': 'same-source-q8_0-dequant-cpu-fp32',
        'precision': 'FP32 compute over weights dequantized from the Q8_0 GGUF source (d * qs)',
        'torch': torch.__version__, 'transformers': transformers.__version__, 'device': 'cpu',
        'tokenization': '[<bos>] + tokenizer.encode(text, add_special_tokens=False) + [<eos>]',
        'pooling': 'mean over all real input tokens (attention mask all ones)',
        'normalization': 'L2', 'cosine_min': 0.995}
    cases_doc = {'format': 'gemma-q8-0-dequant-reference/1',
                 'model': {'id': EXPECTED_MODEL_ID, 'revision': EXPECTED_REVISION, 'license': 'Apache-2.0'},
                 'source': source_info, 'reference': reference_meta, 'cases': cases, 'overflow': overflow,
                 'official_reference_comparison': {'cases': official_cosines,
                    'native_min_cosine': min(official_cosines.values()),
                    'mrl_min_cosine_by_dim': {d: min(v) for d, v in official_mrl_cosines.items()}}}
    cases_path = out_dir / 'cases.json'
    cases_path.write_text(json.dumps(cases_doc, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    mrl_doc = {'format': 'gemma-q8-0-dequant-mrl-reference/1', 'model': cases_doc['model'],
               'source': source_info, 'reference': reference_meta,
               'mrl_rule': 'keep the leading d dimensions of the pooled FP32 projected vector, then L2-normalize again',
               'cases': mrl_cases, 'official_reference_comparison': {'mrl_min_cosine_by_dim': {d: min(v) for d, v in official_mrl_cosines.items()}}}
    mrl_path = out_dir / 'mrl_cases.json'
    mrl_path.write_text(json.dumps(mrl_doc, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    manifest = {'format': 'gemma-q8-0-dequant-reference-manifest/1',
                'generator': 'tools/t16a_reference/generate_q8_0_reference.py',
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
    print(f'source q8_0_tensors={stats["types"]["Q8_0"]} blocks={stats["q8_0_blocks"]} f16_tensors={stats["types"]["F16"]} f32_tensors={stats["types"]["F32"]}')
    print(f'vs official high-precision reference: native_min_cosine={min(official_cosines[c["id"]] for c in cases):.9f}')
    print('official mrl_min_cosine_by_dim=' + json.dumps({d: round(min(v), 9) for d, v in official_mrl_cosines.items()}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
