#!/usr/bin/env python3
"""Independent numpy-only recheck of T54b Omni companion-resource evidence.

Recomputes finite checks, vector widths, L2 norms, official-reference cosines
(BF16 text + official vision mmproj + official audio.gguf >= 0.999; Q6_K text
pack >= 0.995), token usage, path/data-URI byte identity, MRL prefix direction,
video audio-track switch distinctness and explicit false equality from the raw
saved HTTP responses; does not trust collector metrics.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def embedding_of(body):
    d = json.loads(body)
    v = np.asarray(d['data'][0]['embedding'], dtype=np.float64)
    return d, v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--responses', required=True)
    ap.add_argument('--report', default='')
    args = ap.parse_args()
    responses = json.loads(Path(args.responses).read_text())
    rows = []; ok = True
    by_key = {}
    for e in responses.get('suites', []):
        key = (e.get('suite'), e.get('key'))
        by_key[key] = e
        kind = e.get('kind')
        if kind == 'equivalence':
            same = e.get('local_response') == e.get('equals_local_response')
            row = {'suite': e.get('suite'), 'key': e.get('key'), 'kind': kind,
                   'byte_identical_to_omitted_visual': same, 'passed': bool(same)}
            rows.append(row); ok = ok and row['passed']
            continue
        try:
            d, v = embedding_of(e['local_response'])
        except Exception as exc:
            row = {'suite': e.get('suite'), 'key': e.get('key'), 'kind': kind, 'error': repr(exc), 'passed': False}
            rows.append(row); ok = False; continue
        ref = np.load(e['reference_file'])[e.get('reference_key', 'final')].astype(np.float64)
        dim = e.get('dimensions') or 0
        target = ref[:dim] if dim else ref
        target = target / np.linalg.norm(target)
        cos = cosine(v, target)
        norm = float(np.linalg.norm(v))
        finite = bool(np.isfinite(v).all())
        tokens = d.get('usage', {}).get('prompt_tokens')
        expected_tokens = e.get('expected_tokens')
        gate = float(e.get('gate', 0.995))
        same = True
        if 'data_response' in e:
            same = e['data_response'] == e['local_response']
        extra_ok = True
        if kind == 'mrl':
            extra_ok = d.get('dimensions') == dim
        passed = bool(finite and len(v) == (dim or 1024) and cos >= gate and abs(norm - 1.0) <= 0.005 and
                      (expected_tokens is None or tokens == expected_tokens) and same and extra_ok)
        row = {'suite': e.get('suite'), 'key': e.get('key'), 'kind': kind,
               'dimensions': len(v), 'finite': finite, 'l2_norm': norm,
               'cosine_vs_official_fp32': cos, 'cosine_threshold': gate,
               'usage': d.get('usage'), 'expected_tokens': expected_tokens,
               'path_and_data_uri_byte_identical': same,
               'max_abs_vs_official': float(np.max(np.abs(v - target))),
               'passed': passed}
        rows.append(row); ok = ok and passed
    # Video audio-track switch: each joint/visual pair must be distinct and each match its own reference.
    video_ids = sorted({k[1][len('video:'):].rsplit(':', 1)[0] for k in by_key if k[0] and k[1].startswith('video:') and k[1].endswith(':joint')})
    switches = []
    for suite in ('bf16', 'q6k'):
        for cid in video_ids:
            j = by_key.get((suite, f'video:{cid}:joint')); v = by_key.get((suite, f'video:{cid}:visual'))
            if not j or not v:
                continue
            try:
                _, jv = embedding_of(j['local_response']); _, vv = embedding_of(v['local_response'])
                c = cosine(jv, vv); distinct = j['local_response'] != v['local_response']
                passed = bool(distinct and c < 0.95)
                switches.append({'suite': suite, 'case': cid, 'joint_vs_visual_cosine': c,
                                 'distinct_responses': distinct, 'passed': passed})
                ok = ok and passed
            except Exception as exc:
                switches.append({'suite': suite, 'case': cid, 'error': repr(exc), 'passed': False}); ok = False
    extras_checks = []
    extras = responses.get('extras', {})
    def add_extra(name, cond, detail=''):
        nonlocal ok
        extras_checks.append({'name': name, 'passed': bool(cond), 'detail': detail}); ok = ok and bool(cond)
    # Warm cache response byte-identical to cold first audio response.
    warm = extras.get('warm:audio-tone-short-only'); cold = by_key.get(('bf16', 'audio:audio-tone-short-only'))
    add_extra('warm_audio_byte_identical_to_cold', bool(warm and cold and warm['response'] == cold['local_response']))
    # Messages single group byte-identical to flat ordered-parts interleave response.
    msgs = extras.get('bf16:messages_single'); inter = by_key.get(('bf16', 'interleave:interleave-image-text-audio'))
    add_extra('messages_single_group_matches_flat_interleave', bool(msgs and inter and msgs['response'] == inter['local_response']))
    # Nested messages batch: 3 indexed vectors matching their own official references and summed tokens.
    mb = extras.get('bf16:messages_batch')
    try:
        parsed = json.loads(mb['response']); items = parsed['data']
        refs_cases = [('interleave', 'interleave-image-text-audio'), ('interleave', 'text-plain-group'), ('interleave', 'interleave-audio-text-image')]
        cos_list = []; tokens = 0; all_ok = len(items) == 3 and [i['index'] for i in items] == [0, 1, 2]
        inter_dir = next(Path(e2['reference_file']).parent for e2 in responses['suites'] if e2.get('kind') == 'interleave')
        for g, (_, cid) in enumerate(refs_cases):
            # locate reference by scanning suite entries for this interleave case
            ref_path = None
            for e2 in responses['suites']:
                if e2.get('kind') == 'interleave' and e2.get('key') == f'interleave:{cid}':
                    ref_path = e2['reference_file']; break
            if ref_path is None:
                # text-plain-group is not part of positive cases; use checked-in manifest reference path
                ref_path = str(inter_dir / ('text-plain-group.npz' if cid == 'text-plain-group' else f'{cid}.npz'))
            ref = np.load(ref_path)['final'].astype(np.float64)
            vec = np.asarray(items[g]['embedding'], dtype=np.float64); c = cosine(vec, ref); cos_list.append(c)
            all_ok = all_ok and abs(np.linalg.norm(vec) - 1.0) <= 0.005 and c >= 0.999
        add_extra('nested_messages_batch_three_vectors', all_ok, str(cos_list))
    except Exception as exc:
        add_extra('nested_messages_batch_three_vectors', False, repr(exc))
    # Mixed string/object batch: text+image+audio vectors.
    try:
        mixed = json.loads(extras['bf16:mixed_batch']['response']); items = mixed['data']
        img_entry = by_key.get(('bf16', 'vision:image-square-only')); aud_entry = by_key.get(('bf16', 'audio:audio-tone-short-only'))
        ic = cosine(np.asarray(items[1]['embedding'], dtype=np.float64), np.load(img_entry['reference_file'])['final'].astype(np.float64))
        ac = cosine(np.asarray(items[2]['embedding'], dtype=np.float64), np.load(aud_entry['reference_file'])['final'].astype(np.float64))
        add_extra('mixed_batch_image_audio_vectors', len(items) == 3 and ic >= 0.999 and ac >= 0.999, f'img={ic} aud={ac}')
    except Exception as exc:
        add_extra('mixed_batch_image_audio_vectors', False, repr(exc))
    summary = {'ok': bool(ok), 'thresholds': {'bf16_high_precision': 0.999, 'q6k_quantized': 0.995},
               'vector_entries': len(rows), 'vector_entries_passed': sum(1 for r in rows if r['passed']),
               'video_switches': switches, 'extra_checks': extras_checks, 'cases': rows}
    if args.report:
        Path(args.report).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    print(f'vector entries: {summary["vector_entries_passed"]}/{summary["vector_entries"]} passed; switches: '
          f'{sum(1 for s in switches if s["passed"])}/{len(switches)}; extras: {sum(1 for s in extras_checks if s["passed"])}/{len(extras_checks)}')
    print('ALL_PASSED=' + str(ok))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
