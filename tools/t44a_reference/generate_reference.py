#!/usr/bin/env python3
"""External same-source CPU FP32 references for T44a WeMM GGUF vision resources.

Runs only in an external acceptance venv (torch + transformers==5.11.0 + numpy).
The native engine never imports or launches Python.

For each (text pack, vision mmproj) pair in the read-only sources manifest:
  1. Independently parses each read-only GGUF (numpy/mmap) and decodes every
     tensor by its actual GGML type (F32/F16/BF16/Q8_0/Q2_K..Q6_K), reusing the
     T26 independent dequantizers; text qwen35 transforms are applied by the
     T26 verifier. Vision clip/qwen3vl_merger tensors are mapped onto the 153
     canonical model.visual.* names and the two GGUF patch temporal slices are
     interleaved into canonical [768,3,2,16,16].
  2. Loads the official tencent/WeMM-Embedding-Omni-0.9B PyTorch model in FP32
     CPU, replaces every text-trunk and vision parameter with the decoded
     same-source values, and runs the official processor/forward for all 5
     T40 vision cases (image-only and image+text joint samples).
  3. Stores CPU FP32 final bf16_prefix vectors and projected image_embeds, and
     records informational cosine against the official checkpoint reference.
"""
from __future__ import annotations
import argparse, gc, hashlib, importlib.util, io, json, os, platform, time, zipfile
from pathlib import Path
import numpy as np

DIMENSIONS = (64, 128, 256, 512, 1024)
TYPE_NAMES = {0: 'F32', 1: 'F16', 8: 'Q8_0', 10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 30: 'BF16'}

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()

def cosine(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if a.size != b.size or a.size == 0: return -2.0
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else -2.0

def write_npz(path, arrays):
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_STORED) as z:
        for name, arr in arrays.items():
            arr = np.ascontiguousarray(arr, dtype='<f4')
            buf = io.BytesIO(); np.save(buf, arr, allow_pickle=False)
            z.writestr(name + '.npy', buf.getvalue())

def load_t26():
    path = Path(__file__).resolve().parent.parent / 't26_reference' / 'generate_reference.py'
    spec = importlib.util.spec_from_file_location('t26_generate_reference', str(path))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

def vision_mappings():
    H, I, O = 768, 3072, 1024
    out = []
    def add(canonical, gguf, shape, kind, secondary=None):
        out.append({'canonical': canonical, 'gguf': gguf, 'secondary': secondary, 'kind': kind,
                    'canonical_shape': list(shape), 'quantizable': kind == 'matrix'})
    for layer in range(12):
        c = 'model.visual.blocks.%d.' % layer
        g = 'v.blk.%d.' % layer
        add(c + 'norm1.weight', g + 'ln1.weight', (H,), 'aux')
        add(c + 'norm1.bias', g + 'ln1.bias', (H,), 'aux')
        add(c + 'attn.qkv.weight', g + 'attn_qkv.weight', (3 * H, H), 'matrix')
        add(c + 'attn.qkv.bias', g + 'attn_qkv.bias', (3 * H,), 'aux')
        add(c + 'attn.proj.weight', g + 'attn_out.weight', (H, H), 'matrix')
        add(c + 'attn.proj.bias', g + 'attn_out.bias', (H,), 'aux')
        add(c + 'norm2.weight', g + 'ln2.weight', (H,), 'aux')
        add(c + 'norm2.bias', g + 'ln2.bias', (H,), 'aux')
        add(c + 'mlp.linear_fc1.weight', g + 'ffn_up.weight', (I, H), 'matrix')
        add(c + 'mlp.linear_fc1.bias', g + 'ffn_up.bias', (I,), 'aux')
        add(c + 'mlp.linear_fc2.weight', g + 'ffn_down.weight', (H, I), 'matrix')
        add(c + 'mlp.linear_fc2.bias', g + 'ffn_down.bias', (H,), 'aux')
    add('model.visual.patch_embed.proj.weight', 'v.patch_embd.weight', (768, 3, 2, 16, 16), 'patch_conv', 'v.patch_embd.weight.1')
    add('model.visual.patch_embed.proj.bias', 'v.patch_embd.bias', (768,), 'aux')
    add('model.visual.pos_embed.weight', 'v.position_embd.weight', (2304, 768), 'position')
    add('model.visual.merger.norm.weight', 'v.post_ln.weight', (768,), 'aux')
    add('model.visual.merger.norm.bias', 'v.post_ln.bias', (768,), 'aux')
    add('model.visual.merger.linear_fc1.weight', 'mm.0.weight', (3072, 3072), 'matrix')
    add('model.visual.merger.linear_fc1.bias', 'mm.0.bias', (3072,), 'aux')
    add('model.visual.merger.linear_fc2.weight', 'mm.2.weight', (1024, 3072), 'matrix')
    add('model.visual.merger.linear_fc2.bias', 'mm.2.bias', (1024,), 'aux')
    return out

def vision_source_dtype(type_counts):
    quant = [TYPE_NAMES[t].lower() for t in (8, 10, 11, 12, 13, 14) if TYPE_NAMES[t] in type_counts]
    high = [n for n in ('F16', 'BF16', 'F32') if n in type_counts]
    return '+'.join(quant + [n.lower() for n in high]) + '-mmproj'

def decode_vision(t26, path, expected_dtype):
    gg = t26.parse_gguf(path)
    md = gg['metadata']
    if md.get('general.architecture') != 'clip' or md.get('general.type') != 'mmproj' or md.get('clip.has_vision_encoder') is not True:
        raise SystemExit('mmproj is not a clip vision mmproj: %s' % path)
    expected = {'clip.vision.projection_dim': 1024, 'clip.vision.image_size': 768, 'clip.vision.patch_size': 16,
                'clip.vision.embedding_length': 768, 'clip.vision.feed_forward_length': 3072, 'clip.vision.block_count': 12,
                'clip.vision.attention.head_count': 12, 'clip.vision.spatial_merge_size': 2}
    for key, value in expected.items():
        if md.get(key) != value: raise SystemExit('mmproj metadata %s=%r != %r' % (key, md.get(key), value))
    if md.get('clip.projector_type') != 'qwen3vl_merger' or md.get('clip.use_gelu') is not True:
        raise SystemExit('mmproj projector/gelu mismatch: %s' % path)
    if list(md.get('clip.vision.is_deepstack_layers', [])) != [False] * 12:
        raise SystemExit('mmproj deepstack layers unsupported: %s' % path)
    if list(md.get('clip.vision.image_mean', [])) != [0.5, 0.5, 0.5] or list(md.get('clip.vision.image_std', [])) != [0.5, 0.5, 0.5]:
        raise SystemExit('mmproj image normalization mismatch: %s' % path)
    mappings = vision_mappings()
    by_gguf = {}
    for m in mappings:
        by_gguf[m['gguf']] = m
        if m['secondary']: by_gguf[m['secondary']] = m
    tensors = {t['name']: t for t in gg['tensors']}
    if len(tensors) != len(gg['tensors']) or set(tensors) != set(by_gguf):
        raise SystemExit('mmproj tensor inventory mismatch extra=%s missing=%s' % (
            sorted(set(tensors) - set(by_gguf))[:5], sorted(set(by_gguf) - set(tensors))[:5]))
    stats = {'type_counts': {}, 'blocks': {'Q8_0': 0, 'Q2_K': 0, 'Q3_K': 0, 'Q4_K': 0, 'Q5_K': 0, 'Q6_K': 0},
             'decoded_elements': 0}
    started = time.time(); decoded = {}
    for m in mappings:
        if m['kind'] == 'patch_conv':
            first = t26.dequantize_tensor(gg, tensors[m['gguf']], stats)
            second = t26.dequantize_tensor(gg, tensors[m['secondary']], stats)
            first = first.reshape(768, 3, 16, 16); second = second.reshape(768, 3, 16, 16)
            out = np.empty((768, 3, 2, 16, 16), dtype=np.float32)
            out[:, :, 0, :, :] = first; out[:, :, 1, :, :] = second
            decoded[m['canonical']] = out
        else:
            values = t26.dequantize_tensor(gg, tensors[m['gguf']], stats)
            decoded[m['canonical']] = values.reshape(tuple(m['canonical_shape']))
    type_counts = {TYPE_NAMES[t]: sum(1 for x in gg['tensors'] if x['type'] == t) for t in sorted(set(x['type'] for x in gg['tensors']))}
    stats['type_counts'] = type_counts
    dtype = vision_source_dtype(type_counts)
    if expected_dtype and dtype != expected_dtype:
        raise SystemExit('mmproj source_dtype mismatch: %s vs %s' % (dtype, expected_dtype))
    gg['mapping'].close()
    return decoded, {'path': str(path), 'bytes': os.path.getsize(path), 'sha256': sha256_file(path),
                     'source_dtype': dtype, 'tensor_type_counts': type_counts, 'gguf_tensors': len(gg['tensors']),
                     'canonical_tensors': len(mappings), 'quantized_blocks': {k: v for k, v in stats['blocks'].items() if v},
                     'decoded_elements': stats['decoded_elements'], 'decode_ms': (time.time() - started) * 1000.0}

def case_request_text(case):
    return case['canonical_text'], case.get('official_text', case['canonical_text'].replace('<|image|>', '<image>'))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--official-dir', required=True)
    ap.add_argument('--vision-manifest', required=True)
    ap.add_argument('--official-vision-reference-dir', required=True)
    ap.add_argument('--images-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--only', action='append', default=[])
    args = ap.parse_args()
    t26 = load_t26()
    import torch, transformers
    from transformers import AutoModel, AutoProcessor
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    official_dir = Path(args.official_dir).resolve()
    manifest = json.loads(Path(args.vision_manifest).read_text(encoding='utf-8'))
    official_ref = Path(args.official_vision_reference_dir).resolve()
    official_manifest = json.loads((official_ref / 'manifest.json').read_text(encoding='utf-8'))
    images_dir = Path(args.images_dir).resolve()
    out_dir = Path(args.out_dir).resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    text_packs = {p['name']: p for p in manifest['text_packs']}
    vision_sources = {p['name']: p for p in manifest['vision_sources']}
    processor = AutoProcessor.from_pretrained(str(official_dir), trust_remote_code=True, local_files_only=True)
    def load_model():
        return AutoModel.from_pretrained(str(official_dir), trust_remote_code=True, local_files_only=True,
                                         dtype=torch.float32, attn_implementation='sdpa').eval()
    output_pairs = []
    for pair in manifest['pairs']:
        if args.only and pair['name'] not in args.only: continue
        started = time.time()
        text_record = dict(text_packs[pair['text_pack']])
        vision_record = dict(vision_sources[pair['mmproj']])
        model = load_model()
        params = dict(model.named_parameters())
        # Decode and replace the text trunk first, then free it before decoding the vision tower.
        text_gg, text_decoded, text_stats, text_dtype = t26.verify_source(text_record['path'], {'expected_source_dtype': text_record.get('expected_source_dtype')})
        text_replaced = 0
        for canonical, values in text_decoded.items():
            if canonical not in params: raise SystemExit('PyTorch model has no text parameter ' + canonical)
            param = params[canonical]
            if tuple(param.shape) != tuple(values.shape): raise SystemExit('text shape mismatch ' + canonical)
            with torch.no_grad(): param.copy_(torch.from_numpy(values))
            text_replaced += 1
        del text_decoded; text_gg['mapping'].close(); gc.collect()
        vision_decoded, vision_stats = decode_vision(t26, vision_record['path'], vision_record.get('expected_source_dtype'))
        vision_replaced = 0
        for canonical, values in vision_decoded.items():
            if canonical not in params: raise SystemExit('PyTorch model has no vision parameter ' + canonical)
            param = params[canonical]
            if tuple(param.shape) != tuple(values.shape): raise SystemExit('vision shape mismatch %s: torch %s vs decoded %s' % (canonical, tuple(param.shape), tuple(values.shape)))
            with torch.no_grad(): param.copy_(torch.from_numpy(values))
            vision_replaced += 1
        del vision_decoded; gc.collect()
        pair_cases = []
        for case in official_manifest['cases']:
            official_npz = np.load(official_ref / case['vector_file'])
            official_final = official_npz['final'].astype(np.float32); official_embeds = official_npz['image_embeds'].astype(np.float32)
            canonical, official_text = case_request_text(case)
            image_path = images_dir / case['image']
            sample = {'conversations': [{'from': 'human', 'value': official_text}], 'media': [{'type': 'image', 'path': str(image_path)}]}
            inputs, _trace = processor.prepare(sample, return_trace=True)
            moved = {k: v for k, v in inputs.items() if isinstance(v, torch.Tensor)}
            captured = {}
            hook = model.model.visual.merger.register_forward_hook(lambda module, a, output: captured.__setitem__('image_embeds', output.detach().float().cpu().numpy()))
            with torch.inference_mode():
                start = time.time(); out = model(**moved, dimension=1024); forward_s = time.time() - start
            hook.remove()
            final = out.embeddings[0].detach().float().cpu().numpy().astype(np.float32)
            image_embeds = captured['image_embeds'].astype(np.float32)
            if list(final.shape) != [1024] or image_embeds.shape != official_embeds.shape:
                raise SystemExit('reference output shape mismatch for %s: final=%s image_embeds=%s' % (case['id'], final.shape, image_embeds.shape))
            token_cos = [cosine(image_embeds[r], official_embeds[r]) for r in range(image_embeds.shape[0])]
            vector_name = '%s__%s.npz' % (pair['name'], case['id'])
            write_npz(out_dir / vector_name, {'final': final, 'image_embeds': image_embeds})
            entry = {'id': case['id'], 'image': case['image'], 'image_sha256': sha256_file(image_path),
                     'http_input': case['http_input'], 'canonical_text': canonical, 'official_text': official_text,
                     'image_grid_thw': case['image_grid_thw'], 'image_tokens': case['image_tokens'],
                     'token_count': case['token_count'], 'vector_file': vector_name,
                     'vector_bytes': (out_dir / vector_name).stat().st_size, 'vector_sha256': sha256_file(out_dir / vector_name),
                     'final_norm': float(np.linalg.norm(final.astype(np.float64))), 'final_finite': bool(np.isfinite(final).all()),
                     'image_embeds_finite': bool(np.isfinite(image_embeds).all()),
                     'final_cosine_vs_official': cosine(final, official_final),
                     'image_embed_flat_cosine_vs_official': cosine(image_embeds, official_embeds),
                     'image_embed_token_min_cosine_vs_official': min(token_cos), 'reference_forward_s': forward_s}
            pair_cases.append(entry)
            print('pair %-32s case %-34s final_cos_official=%.9f image_cos_official=%.9f tokens=%d' % (
                pair['name'], case['id'], entry['final_cosine_vs_official'], entry['image_embed_flat_cosine_vs_official'], case['token_count']), flush=True)
        output_pairs.append({'name': pair['name'], 'gate_cos': pair.get('gate_cos', 0.995), 'gate_kind': pair.get('gate_kind', ''),
                             'text_pack': {'name': pair['text_pack'], 'path': str(Path(text_record['path']).resolve()),
                                           'bytes': os.path.getsize(text_record['path']), 'sha256': sha256_file(text_record['path']),
                                           'source_dtype': text_dtype, 'tensor_type_counts': text_stats['type_counts'],
                                           'decoded_parameters': text_replaced, 'qwen35_transforms': text_stats['transforms']},
                             'mmproj': vision_stats, 'vision_decoded_parameters': vision_replaced,
                             'cases': pair_cases, 'elapsed_seconds': time.time() - started})
        del model; gc.collect()
    out = {'format': 'ghostane-t44a-wemm-gguf-vision-reference/1',
           'generator': 'tools/t44a_reference/generate_reference.py',
           'model': {'id': 'tencent/WeMM-Embedding-Omni-0.9B', 'revision': '027287f57de3d701f73361bfd35a141c997ebd81', 'directory': str(official_dir)},
           'reference': {'profile': 'cpu-fp32', 'precision': 'float32', 'device': 'cpu', 'pooling': 'bf16_prefix truncate then bf16 L2 normalize',
                         'dequantization': 'numpy per-tensor GGML F32/F16/BF16/Q8_0/Q2_K..Q6_K; llama.cpp qwen35 and clip/qwen3vl_merger mapping',
                         'torch': torch.__version__, 'transformers': transformers.__version__},
           'host': {'platform': platform.platform(), 'machine': platform.machine(), 'python': platform.python_version()},
           'official_vision_reference_dir': str(official_ref), 'pairs': output_pairs}
    (out_dir / 'manifest.json').write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('wrote', out_dir / 'manifest.json', 'pairs', len(output_pairs), flush=True)

if __name__ == '__main__': main()
