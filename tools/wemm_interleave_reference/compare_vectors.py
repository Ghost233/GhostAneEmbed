#!/usr/bin/env python3
"""Independent external numpy re-check for T43b WeMM interleaved evidence."""
import argparse, json, sys
from pathlib import Path
import numpy as np


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def emb(response_body):
    d = json.loads(response_body)
    return d, np.asarray(d['data'][0]['embedding'], dtype=np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--responses', required=True); ap.add_argument('--reference-dir', required=True)
    ap.add_argument('--report', default='')
    args = ap.parse_args()
    responses = json.loads(Path(args.responses).read_text())
    ref_dir = Path(args.reference_dir)
    manifest = json.loads((ref_dir / 'manifest.json').read_text())
    cases = {c['id']: c for c in manifest['cases']}
    refs = {c['id']: np.load(ref_dir / c['vector_file'])['final'].astype(np.float64) for c in manifest['cases']}
    rows = []; ok = True
    for c in manifest['cases']:
        cid = c['id']; saved = responses['cold']['cases'][cid]
        local, uri = saved['local_response'], saved['data_uri_response']
        d, v = emb(local)
        ref = refs[cid]; cos = cosine(v, ref); norm = float(np.linalg.norm(v)); finite = bool(np.isfinite(v).all())
        same = local == uri
        usage_ok = (d.get('usage', {}).get('prompt_tokens') == c['token_count']
                    and d['usage'].get('total_tokens') == c['token_count'])
        passed = bool(finite and len(v) == 1024 and cos >= 0.999 and abs(norm - 1.0) <= 0.005 and same and usage_ok)
        ok = ok and passed
        rows.append({'case': cid, 'mode': c['mode'], 'expected_tokens': c['token_count'],
                     'actual_prompt_tokens': d['usage'].get('prompt_tokens'), 'dimensions': len(v), 'finite': finite,
                     'l2_norm': norm, 'cosine_vs_official_fp32': cos, 'max_abs_vs_official': float(np.max(np.abs(v - ref))),
                     'path_and_data_uri_byte_identical': same, 'threshold': 0.999, 'passed': passed})
        print(f"{cid}: tokens={d['usage']['prompt_tokens']} dim={len(v)} finite={finite} norm={norm:.8f} "
              f"cos={cos:.9f} max_abs={float(np.max(np.abs(v - ref))):.6f} path==data:{same} {'PASS' if passed else 'FAIL'}")
    # MRL: direction cosine against official 1024 final leading d dims; 1024 body equals base case
    mrl_rows = []
    cid0 = manifest['cases'][0]['id']; base = responses['cold']['cases'][cid0]['local_response']
    for dim_s, saved in responses.get('mrl', {}).items():
        dim = int(dim_s); d, v = emb(saved['response']); lead = refs[cid0][:dim]; lead = lead / np.linalg.norm(lead)
        cos = cosine(v, lead); passed = bool(len(v) == dim and np.isfinite(v).all() and cos >= 0.999
                                               and abs(np.linalg.norm(v) - 1.0) <= 0.005 and d['dimensions'] == dim
                                               and d['usage']['prompt_tokens'] == cases[cid0]['token_count'])
        if dim == 1024: passed = passed and saved['response'] == base
        ok = ok and passed
        mrl_rows.append({'case': cid0, 'dimensions': dim, 'cosine_vs_official_leading_d': cos,
                         'l2_norm': float(np.linalg.norm(v)), 'passed': passed})
        print(f"MRL {cid0} d={dim}: cos={cos:.9f} norm={np.linalg.norm(v):.8f} {'PASS' if passed else 'FAIL'}")
    # Messages single groups must equal flat responses byte-identically
    msg_map = {'single-group-image-text-audio-native-parts': 'interleave-image-text-audio',
               'single-group-audio-text-image-openai-input-audio-and-image-url': 'interleave-audio-text-image'}
    msg_rows = []
    for name, saved in responses.get('messages', {}).items():
        expected_cid = msg_map.get(name); expected_body = responses['cold']['cases'][expected_cid]['local_response']
        passed = saved['response'] == expected_body; ok = ok and passed
        msg_rows.append({'name': name, 'expected_case': expected_cid, 'byte_identical': passed})
        print(f"messages {name}: byte_identical_to_{expected_cid}={passed} {'PASS' if passed else 'FAIL'}")
    # Nested batches: one vector per group, each matching its own official reference
    nested_map = {'three-groups': ['interleave-image-text-audio', 'text-plain-group', 'interleave-audio-text-image'],
                  'two-groups-audio-text': ['interleave-two-audios-standalone', 'text-plain-group']}
    nested_rows = []
    for name, saved in responses.get('nested_batches', {}).items():
        d = json.loads(saved['response']); group_ids = nested_map[name]; items = d['data']
        passed = len(items) == len(group_ids); group_details = []
        expected_tokens = sum(cases[cid]['token_count'] for cid in group_ids)
        passed = passed and d['usage']['prompt_tokens'] == expected_tokens and d['usage']['total_tokens'] == expected_tokens
        for g, (cid, item) in enumerate(zip(group_ids, items)):
            v = np.asarray(item['embedding'], dtype=np.float64); cos = cosine(v, refs[cid])
            single = np.asarray(json.loads(responses['cold']['cases'][cid]['local_response'])['data'][0]['embedding'], dtype=np.float64)
            max_diff = float(np.max(np.abs(v - single))) if single.size == v.size else float('inf')
            row_ok = bool(item['index'] == g and len(v) == 1024 and np.isfinite(v).all() and cos >= 0.999 and max_diff <= 1e-6)
            passed = passed and row_ok; group_details.append({'group': g, 'case': cid, 'index': item['index'], 'cosine': cos, 'max_abs_vs_single': max_diff, 'passed': row_ok})
            print(f"nested {name} g{g} {cid}: index={item['index']} cos={cos:.9f} max_abs_vs_single={max_diff:.2e} {'PASS' if row_ok else 'FAIL'}")
        ok = ok and passed
        nested_rows.append({'name': name, 'groups': group_ids, 'usage': d['usage'], 'expected_token_count_sum': expected_tokens, 'rows': group_details, 'passed': passed})
    warm_ok = bool(responses.get('warm', {}).get('first_response') == base); ok = ok and warm_ok
    if args.report:
        Path(args.report).write_text(json.dumps({'ok': ok, 'cases': rows, 'mrl': mrl_rows, 'messages': msg_rows,
                                                 'nested_batches': nested_rows, 'warm_first_response_byte_identical': warm_ok}, indent=2) + '\n')
    print('ALL_PASSED=' + str(ok))
    sys.exit(0 if ok else 1)

if __name__ == '__main__':
    main()
