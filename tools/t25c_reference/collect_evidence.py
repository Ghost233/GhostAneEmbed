#!/usr/bin/env python3
'''External acceptance evidence collector for T25c WeMM batch isolation.

This is an external harness, never imported by the native engine runtime. It
starts the real ghost-ane-embed process through its public CLI, drives only
public HTTP endpoints over loopback, compares every batch item with its
same-request single-text baseline and independent T19 official reference
vectors, and records per-item input / expected / actual results. Python/numpy
are used only for external acceptance collection; the service has zero Python
runtime dependency. Shared ANE resource contention is diagnosed and the child
service is always terminated by its exact process handle.'''
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# Reuse the T25b external HTTP/process/file helpers by explicit file path so
# this script can also be imported for offline smoke tests without a name clash.
_EXT_PATH = Path(__file__).resolve().parents[1] / 't25b_reference' / 'collect_evidence.py'
_EXT_SPEC = importlib.util.spec_from_file_location('t25b_collect_evidence_ext', _EXT_PATH)
ext = importlib.util.module_from_spec(_EXT_SPEC)
_EXT_SPEC.loader.exec_module(ext)

DIMS = [64, 128, 256, 512, 1024]
MODEL_ID = 'wemm-embedding-omni-0.9b'
PROFILE = 'ane-fp16+cpu-fp32'
COMPUTE_UNITS = 'privateANE+CPU'
REQUESTED_QUANT = 'original'
OVERFLOW_TEXT = ('word ' * 80).strip()


def single_body(text, dim=None):
    payload = {'input': text}
    if dim is not None:
        payload['dimensions'] = int(dim)
    return json.dumps(payload, ensure_ascii=False)


def batch_body(texts, dim=None):
    payload = {'input': list(texts)}
    if dim is not None:
        payload['dimensions'] = int(dim)
    return json.dumps(payload, ensure_ascii=False)


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def valid_vector(vec, width):
    return isinstance(vec, list) and len(vec) == width and all(is_number(v) and np.isfinite(float(v)) for v in vec)


def entry_from(obj, index=0):
    if not isinstance(obj, dict):
        return None
    data = obj.get('data')
    if not isinstance(data, list) or len(data) <= index or not isinstance(data[index], dict):
        return None
    return data[index]


def expected_signature(weight_aggregate, dim):
    fixtures = ext.expected_signatures(weight_aggregate, 'bf16_prefix', PROFILE, COMPUTE_UNITS, REQUESTED_QUANT)
    return fixtures[int(dim)]['sha256']


def expected_preimage(weight_aggregate, dim):
    fixtures = ext.expected_signatures(weight_aggregate, 'bf16_prefix', PROFILE, COMPUTE_UNITS, REQUESTED_QUANT)
    return fixtures[int(dim)]['preimage']


def parse_engine_lines(text):
    out = {'requests': [], 'batches': [], 'rejected': [], 'errors': []}
    for line in text.splitlines():
        if 'wemm request ok:' in line:
            kv = ext.parse_kv_line(line, 'wemm request ok:')
            if kv is not None:
                out['requests'].append(kv)
        elif 'wemm batch ok:' in line:
            kv = ext.parse_kv_line(line, 'wemm batch ok:')
            if kv is not None:
                out['batches'].append(kv)
        elif 'wemm batch rejected:' in line:
            kv = ext.parse_kv_line(line, 'wemm batch rejected:')
            if kv is not None:
                out['rejected'].append(kv)
        elif 'wemm batch element error:' in line:
            out['errors'].append(line.strip())
    return out


class EngineClient:
    def __init__(self, port, log_path):
        self.port = port
        self.log_path = log_path
        self.log_text = ''

    def read_log(self):
        try:
            return self.log_path.read_text(encoding='utf-8', errors='replace')
        except OSError:
            return ''

    def drain(self):
        text = self.read_log()
        new = text[len(self.log_text):] if len(text) >= len(self.log_text) else text
        self.log_text = text
        return parse_engine_lines(new)

    def post(self, label, body):
        self.drain()
        status, raw, wall_ms = ext.http_request(self.port, 'POST', '/v1/embeddings', body, timeout=180.0)
        engine = self.drain()
        return {'label': label, 'request_body': body, 'http': status, 'wall_ms': wall_ms,
                'response': ext.parse_json(raw), 'raw': raw, 'engine': engine}


def record_call(client, label, body, raw_store):
    rec = client.post(label, body)
    raw_store.append({'label': label, 'request_body': body, 'http': rec['http'], 'wall_ms': rec['wall_ms'],
                      'raw_response': rec['raw']})
    return rec


def evaluate_single(case, dim, rec, expected_sig):
    obj = rec['response']
    entry = entry_from(obj, 0)
    vec = entry.get('embedding') if entry else None
    width_ok = valid_vector(vec, dim)
    finite = bool(width_ok and all(np.isfinite(float(x)) for x in vec))
    norm = ext.l2_norm(vec) if width_ok else None
    norm_error = abs(norm - 1.0) if norm is not None else None
    bf16 = ext.bf16_representable(vec) if width_ok else False
    official = case['vectors'][int(dim)]
    cosine_official = ext.cosine(vec, official) if width_ok else None
    max_abs_official = ext.max_abs(vec, official) if width_ok else None
    tokens = len(case['token_ids'])
    usage = obj.get('usage', {}) if isinstance(obj, dict) else {}
    usage_ok = isinstance(usage, dict) and usage.get('prompt_tokens') == tokens and usage.get('total_tokens') == tokens
    fields_ok = (isinstance(obj, dict) and obj.get('model') == MODEL_ID and obj.get('object') == 'list' and
                 obj.get('dimensions') == dim and obj.get('normalization') == 'bf16_prefix' and
                 obj.get('index_signature') == expected_sig)
    entry_ok = bool(entry and entry.get('index') == 0 and entry.get('object') == 'embedding' and
                    'encoding_format' not in entry and width_ok)
    passed = bool(rec['http'] == 200 and entry_ok and finite and bf16 and norm_error is not None and
                  norm_error <= 0.005 and cosine_official is not None and cosine_official >= 0.999 and
                  usage_ok and fields_ok)
    metrics = {'case': case['id'], 'input': case['text'], 'requested_dimensions': dim, 'dimensions': dim if width_ok else None,
               'http': rec['http'], 'wall_ms': rec['wall_ms'], 'width_ok': width_ok, 'finite': finite,
               'bf16_representable': bool(bf16), 'l2_norm': norm, 'l2_norm_error': norm_error,
               'cosine_vs_official': cosine_official, 'max_abs_diff_vs_official': max_abs_official,
               'expected_tokens': tokens, 'usage_prompt_tokens': usage.get('prompt_tokens') if isinstance(usage, dict) else None,
               'usage_total_tokens': usage.get('total_tokens') if isinstance(usage, dict) else None, 'usage_ok': bool(usage_ok),
               'fields_ok': bool(fields_ok), 'entry_ok': entry_ok, 'expected_index_signature': expected_sig,
               'response_index_signature': obj.get('index_signature') if isinstance(obj, dict) else None,
               'pass': passed}
    return (vec if width_ok else None), metrics


def evaluate_batch(label, rec, inputs, case_ids, expected_vectors, dim, expected_tokens, expected_sig):
    obj = rec['response']
    data = obj.get('data') if isinstance(obj, dict) else None
    n = len(expected_vectors)
    data_ok = isinstance(data, list) and len(data) == n
    items = []
    worst_diff = None
    all_items_ok = bool(data_ok)
    for i in range(n):
        entry = data[i] if data_ok and isinstance(data[i], dict) else None
        vec = entry.get('embedding') if entry else None
        width_ok = valid_vector(vec, dim)
        finite = bool(width_ok and all(np.isfinite(float(x)) for x in vec))
        bf16 = ext.bf16_representable(vec) if width_ok else False
        norm = ext.l2_norm(vec) if width_ok else None
        norm_error = abs(norm - 1.0) if norm is not None else None
        diff = ext.max_abs(vec, expected_vectors[i]) if width_ok and len(expected_vectors[i]) == len(vec) else float('inf')
        exact_equal = bool(width_ok and vec == expected_vectors[i])
        cosine_official = None
        if case_ids[i] is not None and width_ok:
            cosine_official = ext.cosine(vec, case_ids[i]['vectors'][int(dim)])
        item = {'position': i, 'input_id': case_ids[i]['id'] if case_ids[i] else None, 'input': inputs[i],
                'expected': {'embedding': 'same as single request baseline for this input at this dimension',
                             'tokens': len(case_ids[i]['token_ids']) if case_ids[i] else None},
                'actual': {'index': entry.get('index') if entry else None, 'object': entry.get('object') if entry else None,
                           'has_encoding_format_field': bool(entry and 'encoding_format' in entry),
                           'width': len(vec) if isinstance(vec, list) else None, 'finite': finite,
                           'bf16_representable': bool(bf16), 'l2_norm': norm, 'l2_norm_error': norm_error,
                           'cosine_vs_official': cosine_official,
                           'max_abs_diff_vs_single': diff if np.isfinite(diff) else None, 'exact_equal_single': exact_equal},
                'ok': bool(entry and entry.get('index') == i and entry.get('object') == 'embedding' and
                           'encoding_format' not in entry and width_ok and finite and bf16 and
                           norm_error is not None and norm_error <= 0.005 and exact_equal and diff == 0.0 and
                           (cosine_official is None or cosine_official >= 0.999))}
        items.append(item)
        if not item['ok']:
            all_items_ok = False
        if np.isfinite(diff):
            worst_diff = diff if worst_diff is None else max(worst_diff, diff)
    usage = obj.get('usage', {}) if isinstance(obj, dict) else {}
    usage_ok = isinstance(usage, dict) and usage.get('prompt_tokens') == expected_tokens and usage.get('total_tokens') == expected_tokens
    fields_ok = (isinstance(obj, dict) and obj.get('model') == MODEL_ID and obj.get('object') == 'list' and
                 obj.get('dimensions') == dim and obj.get('normalization') == 'bf16_prefix' and
                 obj.get('index_signature') == expected_sig)
    passed = bool(rec['http'] == 200 and data_ok and all_items_ok and usage_ok and fields_ok)
    return {'label': label, 'request_body': rec['request_body'], 'inputs': inputs, 'input_ids': [c['id'] if c else None for c in case_ids],
            'requested_dimensions': 'omitted' if '"dimensions"' not in rec['request_body'] else dim,
            'effective_dimensions': dim, 'expected_tokens': expected_tokens, 'expected_index_signature': expected_sig,
            'http': rec['http'], 'wall_ms': rec['wall_ms'], 'data_length': len(data) if isinstance(data, list) else 0,
            'fields_ok': bool(fields_ok), 'usage_ok': bool(usage_ok), 'usage_prompt_tokens': usage.get('prompt_tokens') if isinstance(usage, dict) else None,
            'usage_total_tokens': usage.get('total_tokens') if isinstance(usage, dict) else None,
            'max_abs_diff_vs_single': worst_diff, 'items': items, 'engine': rec.get('engine', {}), 'pass': passed}


def evaluate_reject(case, rec):
    obj = rec['response']
    err = obj.get('error') if isinstance(obj, dict) else None
    has_data = isinstance(obj, dict) and 'data' in obj
    raw_has_data = '"data"' in rec['raw']
    needles_ok = isinstance(err, str) and all(needle in err for needle in case['needles'])
    tokens = None
    token_ok = True
    if case.get('kind') == 'overlong':
        m = re.search(r'([0-9]+) tokens', err or '')
        tokens = int(m.group(1)) if m else None
        token_ok = tokens is not None and tokens > 64
    passed = bool(rec['http'] == 400 and isinstance(err, str) and needles_ok and not has_data and not raw_has_data and token_ok)
    return {'label': case['label'], 'request_body': rec['request_body'], 'expected': case['expected'], 'http': rec['http'],
            'error': err, 'actual_token_count': tokens, 'needles_ok': bool(needles_ok), 'has_data_field': bool(has_data or raw_has_data),
            'engine_rejected_log': rec.get('engine', {}).get('rejected', []), 'wall_ms': rec['wall_ms'], 'pass': passed}


def marker(ok):
    return 'PASS' if ok else 'FAIL'


def percentile(values, p):
    return float(np.percentile(np.asarray(values, dtype=np.float64), p)) if values else None


def collect(args):
    exe = str(Path(args.exe).resolve())
    model_dir = Path(args.model_dir).resolve()
    reference_dir = Path(args.reference_dir).resolve()
    evidence_dir = Path(args.evidence_dir).resolve()
    evidence_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix
    manifest_path = reference_dir / 'manifest.json'
    vectors_path = reference_dir / 'vectors.npz'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    npz = np.load(vectors_path)
    cases = []
    for entry in manifest['cases']:
        case_npz = np.load(reference_dir / (entry['id'] + '.npz'))
        token_ids = [int(round(float(x))) for x in case_npz['tokenization/input_ids'].reshape(-1)]
        cases.append({'id': entry['id'], 'text': entry['text'], 'token_ids': token_ids,
                      'vectors': {dim: npz[f"{entry['id']}__{dim}"].astype(np.float64) for dim in DIMS}})
    case_by_id = {c['id']: c for c in cases}
    c0, c1, c2 = cases[0], cases[1], cases[2]
    before_snapshot = ext.snapshot_dir(model_dir)
    files = {name: ext.sha256_file(model_dir / name) for name in ('config.json', 'model.safetensors', 'tokenizer.json')}
    aggregate_preimage = 'GhostAneEmbed|weight-source-v1'
    for name in sorted(files):
        aggregate_preimage += '|' + name + '=' + files[name]
    weight_aggregate = hashlib.sha256(aggregate_preimage.encode()).hexdigest()
    report = {
        'tool': 'ghost-ane-embed', 'task': 'T25c WeMM batch isolation', 'generated_at': datetime.now(timezone.utc).isoformat(),
        'workdir': str(Path.cwd()), 'exe': exe, 'binary_sha256': ext.sha256_file(Path(exe)),
        'host': {'platform': platform.platform(), 'machine': platform.machine(),
                 'macos': subprocess.run(['sw_vers', '-productVersion'], capture_output=True, text=True).stdout.strip()},
        'model': {'id': manifest.get('model', {}).get('id'), 'revision': manifest.get('model', {}).get('revision'),
                  'dir': str(model_dir), 'config_sha256': files['config.json'], 'tokenizer_sha256': files['tokenizer.json'],
                  'weights_sha256': files['model.safetensors']},
        'reference': {'dir': str(reference_dir), 'manifest_sha256': ext.sha256_file(manifest_path),
                      'vectors_sha256': ext.sha256_file(vectors_path), 'profile': manifest.get('profile', {})},
        'source': {'files': files, 'weight_source_sha256': weight_aggregate, 'weight_source_preimage': aggregate_preimage,
                   'snapshot_before': before_snapshot},
        'runtime': {'cache_dir': str(Path(args.cache_dir).resolve())},
    }
    help_proc = subprocess.run([exe, '--help'], capture_output=True, text=True, timeout=30)
    help_text = help_proc.stdout + help_proc.stderr
    (evidence_dir / f'{prefix}.help.txt').write_text(help_text, encoding='utf-8')
    report['help_exit_code'] = help_proc.returncode
    report['help_mentions_batch_contract'] = all(s in help_text for s in ('array of raw strings', 'fresh zero-', '24-layer GDN/attention state'))
    raw_store = []
    log_path = evidence_dir / f'{prefix}.service.log'
    proc, port, started, log_file, cmd = ext.start_service(exe, str(model_dir), str(Path(args.cache_dir).resolve()), log_path)
    report['command'] = cmd
    report['port'] = port
    ready = ext.wait_ready(proc, port, args.wait_seconds)
    report['loading'] = ready
    exit_code = None
    try:
        if not (ready.get('ready_health_status') == 200 and 'ok' in str(ready.get('ready_health_body'))):
            exit_code = ext.stop_service(proc, log_file)
            report['exit_code'] = exit_code
            report['error'] = 'service did not become ready inside the wait window (diagnose shared ANE contention from service log)'
            report['log_text_tail'] = log_path.read_text(encoding='utf-8', errors='replace')[-4000:]
            report['ok'] = False
            return finish(report, raw_store, evidence_dir, prefix)
        client = EngineClient(port, log_path)
        props_status, props_raw, props_ms = ext.http_request(port, 'GET', '/props', None, timeout=30.0)
        props = ext.parse_json(props_raw) or {}
        report['props'] = {'http': props_status, 'wall_ms': props_ms, 'body': props}
        report['props_checks'] = {
            'model_id': props.get('id') == MODEL_ID and props.get('model') == MODEL_ID and props.get('underlying_model') == MODEL_ID,
            'profile_fields': props.get('normalization') == 'bf16_prefix' and props.get('profile') == PROFILE and
                             props.get('effective_profile') == PROFILE and props.get('compute_units') == COMPUTE_UNITS and
                             props.get('requested_quant') == REQUESTED_QUANT and props.get('source_dtype') == 'bf16-safetensors',
            'mrl_dimensions': props.get('mrl_dimensions') == DIMS and props.get('output_dimensions') == 1024,
            'weight_source_files': props.get('weight_source_files') == files,
            'weight_source_aggregate': props.get('weight_source_sha256') == weight_aggregate,
            'index_signatures': props.get('index_signatures') == {str(d): expected_signature(weight_aggregate, d) for d in DIMS},
        }
        singles = {'default': {}, 'dims': {dim: {} for dim in DIMS}}
        single_records = []
        for case in cases:
            rec = record_call(client, f'single-default:{case["id"]}', single_body(case['text']), raw_store)
            vec, metrics = evaluate_single(case, 1024, rec, expected_signature(weight_aggregate, 1024))
            singles['default'][case['id']] = vec
            single_records.append({**metrics, 'kind': 'single-default', 'engine': rec.get('engine', {})})
            for dim in DIMS:
                rec = record_call(client, f'single-dim{dim}:{case["id"]}', single_body(case['text'], dim), raw_store)
                vec, metrics = evaluate_single(case, dim, rec, expected_signature(weight_aggregate, dim))
                singles['dims'][dim][case['id']] = vec
                single_records.append({**metrics, 'kind': f'single-dim{dim}', 'engine': rec.get('engine', {})})
        report['single_records'] = single_records
        batches = []
        # One-element array must be byte-identical to the single-string response.
        single_default_en_raw = next(
            item['raw_response'] for item in raw_store if item['label'] == f'single-default:{c0["id"]}')
        rec = record_call(client, 'batch-one-element', batch_body([c0['text']]), raw_store)
        one = evaluate_batch('one-element array equals single string', rec, [c0['text']], [c0], [singles['default'][c0['id']]], 1024,
                             len(c0['token_ids']), expected_signature(weight_aggregate, 1024))
        one['byte_identical_to_single'] = rec['raw'] == single_default_en_raw
        one['pass'] = bool(one['pass'] and one['byte_identical_to_single'])
        batches.append(one)
        # Mixed lengths + duplicate, default 1024 (7 + 11 + 24 + 7 = 49 tokens).
        ids = [c0, c1, c2, c0]
        rec = record_call(client, 'batch-mixed-duplicate-default', batch_body([c['text'] for c in ids]), raw_store)
        batches.append(evaluate_batch('mixed lengths 7/11/24 + duplicate en at 0,3 (default 1024)', rec,
                                      [c['text'] for c in ids], ids, [singles['default'][c['id']] for c in ids], 1024,
                                      sum(len(c['token_ids']) for c in ids), expected_signature(weight_aggregate, 1024)))
        # Official trio at default.
        ids = [c0, c1, c2]
        rec = record_call(client, 'batch-official-trio-default', batch_body([c['text'] for c in ids]), raw_store)
        batches.append(evaluate_batch('official mixed-length trio (7+11+24=42 tokens, default)', rec,
                                      [c['text'] for c in ids], ids, [singles['default'][c['id']] for c in ids], 1024,
                                      sum(len(c['token_ids']) for c in ids), expected_signature(weight_aggregate, 1024)))
        # Replacement / reorder / duplicate neighbour batches.
        neighbour_specs = [
            ('target last, replaced neighbour', [c1, c0]),
            ('target middle, mixed-length neighbours', [c2, c0, c1]),
            ('target first, replaced long neighbour', [c0, c2]),
            ('duplicates at 0,1,3 with zh neighbour', [c0, c0, c1, c0]),
        ]
        for label, ids in neighbour_specs:
            rec = record_call(client, 'batch-neighbour-' + label, batch_body([c['text'] for c in ids]), raw_store)
            batches.append(evaluate_batch('replacement/reorder/duplicate: ' + label, rec, [c['text'] for c in ids], ids,
                                          [singles['default'][c['id']] for c in ids], 1024, sum(len(c['token_ids']) for c in ids),
                                          expected_signature(weight_aggregate, 1024)))
        # T25b MRL dimensions: every supported d batches natively at d.
        explicit_1024_raw = None
        omitted_1024_rec = None
        for dim in DIMS:
            ids = [c0, c1, c2, c0]
            rec = record_call(client, f'batch-dim{dim}', batch_body([c['text'] for c in ids], dim), raw_store)
            if dim == 1024:
                explicit_1024_raw = rec['raw']
            batches.append(evaluate_batch(f'dimensions={dim} batch [en,zh,mixed,en]', rec, [c['text'] for c in ids], ids,
                                          [singles['dims'][dim][c['id']] for c in ids], dim, sum(len(c['token_ids']) for c in ids),
                                          expected_signature(weight_aggregate, dim)))
        ids = [c0, c1, c2, c0]
        rec = record_call(client, 'batch-omitted-1024', batch_body([c['text'] for c in ids]), raw_store)
        omitted_ev = evaluate_batch('omitted dimensions batch [en,zh,mixed,en] equals explicit 1024', rec, [c['text'] for c in ids], ids,
                                    [singles['dims'][1024][c['id']] for c in ids], 1024, sum(len(c['token_ids']) for c in ids),
                                    expected_signature(weight_aggregate, 1024))
        omitted_ev['byte_identical_to_explicit_1024'] = rec['raw'] == explicit_1024_raw
        omitted_ev['pass'] = bool(omitted_ev['pass'] and omitted_ev['byte_identical_to_explicit_1024'])
        batches.append(omitted_ev)
        report['batches'] = batches
        # Whole-batch rejection cases, each immediately followed by a valid batch recovery probe.
        rejects = [
            {'label': 'overlong at index 0 (default)', 'kind': 'overlong', 'body': batch_body([OVERFLOW_TEXT]),
             'needles': ['batch element at index 0', 'too long', '64'], 'expected': 'HTTP 400 JSON error naming index 0, real >64 token count and 64-token limit; no data field' },
            {'label': 'overlong at index 1 (default)', 'kind': 'overlong',
             'body': batch_body([c0['text'], OVERFLOW_TEXT, c1['text']]),
             'needles': ['batch element at index 1', 'too long', '64'], 'expected': 'HTTP 400 JSON error naming index 1, real >64 token count and 64-token limit; no data field' },
            {'label': 'overlong at index 2 (default)', 'kind': 'overlong',
             'body': batch_body([c0['text'], c1['text'], OVERFLOW_TEXT]),
             'needles': ['batch element at index 2', 'too long', '64'], 'expected': 'HTTP 400 JSON error naming index 2, real >64 token count and 64-token limit; no data field' },
            {'label': 'overlong at index 2 (dimensions=64)', 'kind': 'overlong',
             'body': batch_body([c0['text'], c1['text'], OVERFLOW_TEXT], 64),
             'needles': ['batch element at index 2', 'too long', '64'], 'expected': 'HTTP 400 JSON error naming index 2, real >64 token count and 64-token limit; no data field' },
            {'label': 'non-string number at index 1', 'kind': 'malformed', 'body': json.dumps({'input': ['hello world', 42]}, ensure_ascii=False),
             'needles': ['string batch element at index 1'], 'expected': 'HTTP 400 JSON error naming string batch element index 1; no data field' },
            {'label': 'null at index 2', 'kind': 'malformed', 'body': json.dumps({'input': ['hello world', c1['text'], None]}, ensure_ascii=False),
             'needles': ['string batch element at index 2'], 'expected': 'HTTP 400 JSON error naming string batch element index 2; no data field' },
            {'label': 'object at index 3', 'kind': 'malformed', 'body': json.dumps({'input': ['hello world', c1['text'], 'x', {}]}, ensure_ascii=False),
             'needles': ['string batch element at index 3'], 'expected': 'HTTP 400 JSON error naming string batch element index 3; no data field' },
            {'label': 'empty array', 'kind': 'malformed', 'body': json.dumps({'input': []}),
             'needles': ['empty array'], 'expected': 'HTTP 400 JSON error mentioning empty array; no data field' },
            {'label': 'invalid batch dimensions=384', 'kind': 'malformed',
             'body': batch_body([c0['text'], c1['text']], 384), 'needles': ['dimensions', '[64, 128, 256, 512, 1024]'],
             'expected': 'HTTP 400 JSON error naming dimensions and supported set; no data field' },
            {'label': 'invalid batch input_type=query', 'kind': 'malformed',
             'body': json.dumps({'input': [c0['text'], c1['text']], 'input_type': 'query'}, ensure_ascii=False),
             'needles': ['batch element at index 0', 'raw'], 'expected': 'HTTP 400 JSON error naming batch element index 0 and raw-only task support; no data field' },
            {'label': 'invalid batch prompt_name=query', 'kind': 'malformed',
             'body': json.dumps({'input': [c0['text'], c1['text']], 'prompt_name': 'query'}, ensure_ascii=False),
             'needles': ['batch element at index 0', 'prompt_name'], 'expected': 'HTTP 400 JSON error naming batch element index 0 and prompt_name; no data field' },
            {'label': 'invalid batch encoding_format=base64', 'kind': 'malformed',
             'body': json.dumps({'input': [c0['text']], 'encoding_format': 'base64'}, ensure_ascii=False),
             'needles': ["only 'float'"], 'expected': 'HTTP 400 JSON error naming only float encoding; no data field' },
            {'label': 'malformed JSON batch', 'kind': 'malformed', 'body': '{not json', 'needles': ['invalid JSON'],
             'expected': 'HTTP 400 JSON error naming invalid JSON; no data field' },
        ]
        reject_records = []
        for case in rejects:
            rec = record_call(client, 'reject:' + case['label'], case['body'], raw_store)
            row = evaluate_reject(case, rec)
            recovery_dim = 64 if 'dimensions=64' in case['label'] else None
            rec_labels = f'recovery-after:{case["label"]}'
            rec2 = record_call(client, rec_labels, batch_body([c0['text'], c1['text']], recovery_dim), raw_store)
            rdim = recovery_dim if recovery_dim is not None else 1024
            expected_vecs = [singles['dims'][rdim][c0['id']] if recovery_dim is not None else singles['default'][c0['id']],
                             singles['dims'][rdim][c1['id']] if recovery_dim is not None else singles['default'][c1['id']]]
            ev = evaluate_batch(rec_labels, rec2, [c0['text'], c1['text']], [c0, c1], expected_vecs, rdim,
                                len(c0['token_ids']) + len(c1['token_ids']), expected_signature(weight_aggregate, rdim))
            row['recovery'] = {'label': rec_labels, 'request_body': rec2['request_body'], 'http': rec2['http'], 'dimensions': rdim,
                               'max_abs_diff_vs_single': ev['max_abs_diff_vs_single'], 'usage_ok': ev['usage_ok'],
                               'data_length': ev['data_length'], 'engine': rec2.get('engine', {}), 'wall_ms': rec2['wall_ms'],
                               'pass': ev['pass']}
            row['pass'] = bool(row['pass'] and ev['pass'])
            reject_records.append(row)
            batches.append(ev)  # recovery batch participates in throughput/latency tables
        report['rejections'] = reject_records
        report['batches'] = batches
        # Final single request recovery check after every rejection.
        rec = record_call(client, 'final-single-default', single_body(c0['text']), raw_store)
        _, final_metrics = evaluate_single(c0, 1024, rec, expected_signature(weight_aggregate, 1024))
        final_metrics['exact_equal_single_baseline'] = rec['response'].get('data', [{}])[0].get('embedding') == singles['default'][c0['id']] if isinstance(rec['response'], dict) else False
        report['final_single_recovery'] = final_metrics
        report['ioreg'] = ext.collect_ioreg(proc.pid, evidence_dir, prefix)
        exit_code = ext.stop_service(proc, log_file)
    finally:
        if proc.poll() is None:
            exit_code = ext.stop_service(proc, log_file)
    report['exit_code'] = exit_code
    full_log_text = log_path.read_text(encoding='utf-8', errors='replace')
    parsed_log = parse_engine_lines(full_log_text)
    prepared_line = next((line.strip() for line in full_log_text.splitlines() if 'wemm ANE trunk prepared:' in line), None)
    prepared = ext.parse_kv_line(prepared_line or '', 'wemm ANE trunk prepared:')
    report['service_log'] = {'prepared_line': prepared_line, 'prepared': prepared, 'requests': parsed_log['requests'],
                             'batches': parsed_log['batches'], 'rejected': parsed_log['rejected'], 'errors': parsed_log['errors']}
    batch_summaries = parsed_log['batches']
    report['log_checks'] = {
        'prepared_line_present': prepared is not None and isinstance(prepared, dict),
        'per_item_fresh_state_marker': any(b.get('isolation') == 'fresh_zero_state_per_item' and b.get('gdn_layers') == 18 and b.get('attention_layers') == 6 for b in batch_summaries),
        'all_dims_batch_logged': all(any(int(b.get('dim', -1)) == d for b in batch_summaries) for d in DIMS),
        'official_trio_summary_logged': any(b.get('samples') == 3 and b.get('total_tokens') == 42 and b.get('dim') == 1024 for b in batch_summaries),
        'every_forward_24_layers_96_kernels': bool(parsed_log['requests']) and all(int(r.get('ane_layers', 0)) == 24 and int(r.get('ane_kernels', 0)) == 96 for r in parsed_log['requests']),
        'rejected_indices_logged': {int(r.get('index', -1)) for r in parsed_log['rejected']} >= {0, 1, 2},
        'rejected_real_token_counts_gt64_limit64': bool(parsed_log['rejected']) and all(int(r.get('tokens', 0)) > 64 and int(r.get('limit', 0)) == 64 for r in parsed_log['rejected']),
        'peak_rss_logged': any('peak_rss_mb' in b for b in batch_summaries),
    }
    after_snapshot = ext.snapshot_dir(model_dir)
    report['source']['snapshot_after'] = after_snapshot
    report['source']['unchanged_after_service'] = before_snapshot == after_snapshot
    # Performance: preparation/cache startup, batch effective throughput, item latency distribution.
    perf_batches = []
    batch_item_fwd, batch_item_total, single_item_fwd, single_item_total = [], [], [], []
    for row in report['single_records']:
        for r in row.get('engine', {}).get('requests', []):
            single_item_fwd.append(float(r.get('forward_ms', 0.0)))
            single_item_total.append(float(r.get('total_ms', 0.0)))
    for row in batches:
        eng = row.get('engine', {})
        for r in eng.get('requests', []):
            batch_item_fwd.append(float(r.get('forward_ms', 0.0)))
            batch_item_total.append(float(r.get('total_ms', 0.0)))
        for b in eng.get('batches', []):
            samples = int(b.get('samples', 0)); tokens = int(b.get('total_tokens', 0)); total_ms = float(b.get('total_ms', 0.0))
            perf_batches.append({'label': row['label'], 'samples': samples, 'total_tokens': tokens, 'dimensions': int(b.get('dim', 0)),
                                 'service_batch_total_ms': total_ms, 'http_wall_ms': row.get('wall_ms'),
                                 'effective_tokens_per_s': (tokens / (total_ms / 1000.0)) if total_ms > 0 else None,
                                 'effective_samples_per_s': (samples / (total_ms / 1000.0)) if total_ms > 0 else None,
                                 'item_forward_ms': [float(r.get('forward_ms', 0.0)) for r in eng.get('requests', [])],
                                 'item_tokens': [int(r.get('tokens', 0)) for r in eng.get('requests', [])]})
    def dist(vals):
        return {'count': len(vals), 'min': min(vals) if vals else None, 'mean': (sum(vals) / len(vals)) if vals else None,
                'p50': percentile(vals, 50), 'p95': percentile(vals, 95), 'max': max(vals) if vals else None}
    report['performance'] = {'preparation': prepared, 'ready_wall_ms': ready.get('ready_wall_ms'),
                             'cache_hit': prepared.get('cache_hit') if isinstance(prepared, dict) else None,
                             'service_batch_effective_throughput': perf_batches,
                             'batch_item_forward_ms': dist(batch_item_fwd), 'batch_item_total_ms': dist(batch_item_total),
                             'single_item_forward_ms': dist(single_item_fwd), 'single_item_total_ms': dist(single_item_total),
                             'peak_rss_mb_from_batches': max([float(b.get('peak_rss_mb', 0.0)) for b in batch_summaries] or [0.0]),
                             'long_text_media_note': 'T25c batch isolation only; long-context serving is T24, media tower timing is T40/T23 evidence, not re-measured here.'}
    report['outputs'] = report.get('outputs', {})
    report['outputs'].update({'json': f'{prefix}.json', 'markdown': f'{prefix}.md', 'responses': f'{prefix}.responses.json',
                              'service_log': f'{prefix}.service.log', 'help': f'{prefix}.help.txt',
                              'io_reg_during': f'{prefix}.ane-ioreg-during.txt' if report.get('ioreg', {}).get('matched_pid_process') else None})
    checks = [
        report.get('help_exit_code') == 0 and report.get('help_mentions_batch_contract'),
        all(report.get('props_checks', {}).values()),
        all(row['pass'] for row in report['single_records']),
        all(row['pass'] for row in report['batches']),
        all(row['pass'] for row in report['rejections']),
        report.get('final_single_recovery', {}).get('pass') and report.get('final_single_recovery', {}).get('exact_equal_single_baseline'),
        report.get('source', {}).get('unchanged_after_service'),
        all(report.get('log_checks', {}).values()),
        report.get('exit_code') == 0,
        report.get('ioreg', {}).get('matched_pid_process'),
    ]
    report['ok'] = all(bool(x) for x in checks)
    return finish(report, raw_store, evidence_dir, prefix)


def finish(report, raw_store, evidence_dir, prefix):
    (evidence_dir / f'{prefix}.responses.json').write_text(json.dumps(raw_store, ensure_ascii=False, indent=2), encoding='utf-8')
    (evidence_dir / f'{prefix}.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    (evidence_dir / f'{prefix}.md').write_text(render_markdown(report, prefix) + chr(10), encoding='utf-8')
    print(json.dumps({'ok': report.get('ok'), 'error': report.get('error'), 'single_records': len(report.get('single_records', [])),
                      'batches': len(report.get('batches', [])), 'rejections': len(report.get('rejections', [])),
                      'source_unchanged': report.get('source', {}).get('unchanged_after_service'),
                      'log_checks': report.get('log_checks'), 'performance_batches': len(report.get('performance', {}).get('service_batch_effective_throughput', []))},
                     ensure_ascii=False, indent=2))
    return report


def fnum(value, digits=9):
    if value is None:
        return '-'
    if isinstance(value, bool):
        return 'True' if value else 'False'
    if isinstance(value, (int, float)):
        return f'{float(value):.{digits}f}' if isinstance(value, float) else str(value)
    return str(value)


def render_markdown(report, prefix):
    lines = []
    host = report.get('host', {})
    lines += [
        '# T25c WeMM 批量隔离证据（真实引擎进程）', '',
        '- 工单：GhostAneEmbed #33 [T25c] WeMM 批量隔离（父项 Home Repo #13，用户故事 3）',
        '- 采集时间（UTC）：' + str(report.get('generated_at')),
        '- 工作目录：`' + str(report.get('workdir')) + '`',
        '- 主机：' + str(host.get('platform')) + ' / ' + str(host.get('machine')) + ' / macOS ' + str(host.get('macos')),
        '- 原生二进制：`' + str(report.get('binary_sha256')) + '`（`' + str(report.get('exe')) + '`，C++/ObjC++ 引擎，运行时零 Python 依赖）',
        '- 模型：`' + str(report.get('model', {}).get('id')) + '` @ `' + str(report.get('model', {}).get('revision')) + '`；只读源目录 `' + str(report.get('model', {}).get('dir')) + '`',
        '- 官方参考：`' + str(report.get('reference', {}).get('dir')) + '`，manifest sha256 `' + str(report.get('reference', {}).get('manifest_sha256')) + '`，vectors.npz sha256 `' + str(report.get('reference', {}).get('vectors_sha256')) + '`（外部 PyTorch 独立采集的 WeMM bf16_prefix 逐维参考）',
        '- 外部环境：仅采集脚本使用 Python/numpy；`ghost-ane-embed` 运行时零 Python 依赖',
        '- 机器可读主结果：`docs/evidence/' + prefix + '.json`；原始 HTTP 请求/响应：`' + prefix + '.responses.json`；服务日志：`' + prefix + '.service.log`',
        '',
    ]
    if report.get('error'):
        lines += ['## 采集未完成（服务未在等待窗口内就绪）', '',
                  '- 错误：' + str(report.get('error')),
                  '- 加载观测：`' + json.dumps(report.get('loading', {}), ensure_ascii=False, default=str) + '`',
                  '- 退出码：`' + str(report.get('exit_code')) + '`；服务子进程已按精确 PID 终止。',
                  '- 最近服务日志：', '', '```', str(report.get('log_text_tail', '')), '```', '']
        return chr(10).join(lines)
    lines += ['## 输入版本、只读源指纹与配置', '', '| 只读源文件 | 独立 SHA-256（标准库 hashlib） | /props 实际 | 结果 |', '| --- | --- | --- | --- |']
    props = report.get('props', {}).get('body', {})
    for name, digest in report.get('source', {}).get('files', {}).items():
        actual = props.get('weight_source_files', {}).get(name) if isinstance(props.get('weight_source_files'), dict) else None
        lines.append('| `' + name + '` | `' + digest + '` | `' + str(actual) + '` | ' + marker(actual == digest) + ' |')
    lines += ['',
        '- 权重源聚合指纹（独立 hashlib `GhostAneEmbed|weight-source-v1`）：`' + str(report.get('source', {}).get('weight_source_sha256')) + '`；/props 实际 `' + str(props.get('weight_source_sha256')) + '`',
        '- 只读源目录快照（条目/大小/mtime）服务前后一致：' + marker(report.get('source', {}).get('unchanged_after_service')),
        '- 实际档位：`requested_quant=' + REQUESTED_QUANT + '`、`profile/effective_profile=' + PROFILE + '`、`compute_units=' + COMPUTE_UNITS + '`、`source_dtype=bf16-safetensors`、固定 64-token 短桶；单进程只服务 wemm-embedding-omni-0.9b',
        '- /props 检查：' + ', '.join(k + '=' + marker(v) for k, v in report.get('props_checks', {}).items()),
        '- 实际准备/缓存启动：`' + str(report.get('service_log', {}).get('prepared_line')) + '`',
        '- 加载观测：首次 /health ' + str(report.get('loading', {}).get('first_health_status')) + '，loading 采样 ' + str(report.get('loading', {}).get('loading_health_samples')) + ' 次，就绪耗时 ' + fnum(report.get('loading', {}).get('ready_wall_ms'), 1) + ' ms；SIGTERM 退出码 ' + str(report.get('exit_code')),
        '',
        '## 契约与实现', '',
        '- 真实引擎通过公开 CLI/HTTP 入口运行：`' + ' '.join(report.get('command', [])) + '`',
        '- 复用：T08/Gemma 的 `EmbeddingBackend::embed_raw_text_batch` 批量 HTTP 解析/保序/usage 求和/逐项输出校验框架；T25b 的 `dimensions` 校验与 bf16_prefix 响应透传；T23/T25b 的 WeMM 短桶分词、24 层主干与 `forward_short` 池化。',
        '- 新增/调整：`embed_raw_text_batch` 透传已校验 MRL 维度；`WemmEmbeddingEngine` 声明支持字符串数组批量并覆写批量方法：整批持有单一推理互斥锁，先分词/校验全部样本（任一项超长/拒绝即整批拒绝并带失败下标，不进入任何前向、不返回部分向量），再逐条调用 `forward_short`；每次前向只使用本次调用新分配的 hidden/GDN conv+recurrence/attention 局部状态，18 层 GDN 与 6 层全注意力从零状态开始，24 层有状态计算不跨样本复用。HTTP 响应 `data[i].index=i`，`usage.prompt_tokens/total_tokens` 由后端逐条真实 token 数相加。',
        '',
        '## 正例总览（真实 HTTP，逐项输入/预期/实际）', '',
        '| case | 输入 | 请求维度 | HTTP | data 条数 | 期望真实 tokens | 实际 usage prompt/total | 与单条 max_abs_diff | 显式=1024 字节一致 | 结果 |',
        '| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- | --- |',
    ]
    for row in report.get('batches', []):
        if row.get('label', '').startswith('recovery-after:'):
            continue
        inputs = ' / '.join(x if len(x) <= 28 else x[:25] + '...' for x in row.get('inputs', []))
        dim_label = row.get('requested_dimensions')
        extra = ''
        if 'byte_identical_to_single' in row:
            extra = '（单元素响应与单条逐字节一致：' + marker(row['byte_identical_to_single']) + '）'
        if 'byte_identical_to_explicit_1024' in row:
            extra = '（与显式 dimensions=1024 批次逐字节一致：' + marker(row['byte_identical_to_explicit_1024']) + '）'
        lines.append('| ' + ' | '.join([row['label'], '`' + inputs + '`', str(dim_label), str(row['http']), str(row['data_length']),
                                         str(row['expected_tokens']), str(row.get('usage_prompt_tokens')) + '/' + str(row.get('usage_total_tokens')),
                                         fnum(row.get('max_abs_diff_vs_single')), marker(row['pass']) + extra, marker(row['pass'])]) + ' |')
    lines += ['', '### 逐样本明细（输入/预期/实际）', '',
              '| batch | position | input id | input text | 预期单条基线与 tokens | 实际 index/object | 实际宽度 | 有限 | bf16 | L2 范数误差 | 官方余弦 | 与单条 max_abs_diff | 逐值相等 | 结果 |',
              '| --- | ---: | --- | --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | --- | --- |']
    for row in report.get('batches', []):
        if row.get('label', '').startswith('recovery-after:'):
            continue
        for item in row.get('items', []):
            a = item['actual']
            exp = item['expected']
            lines.append('| ' + ' | '.join([row['label'], str(item['position']), str(item['input_id']) or '-',
                '`' + str(item['input']).replace('|', chr(92) + '|') + '`',
                'same single-request vector at d=' + str(row['effective_dimensions']) + ' / ' + str(exp.get('tokens')),
                str(a.get('index')) + '/' + str(a.get('object')), str(a.get('width')), fnum(a.get('finite')), fnum(a.get('bf16_representable')),
                fnum(a.get('l2_norm_error')), fnum(a.get('cosine_vs_official')), fnum(a.get('max_abs_diff_vs_single')),
                fnum(a.get('exact_equal_single')), marker(item['ok'])]) + ' |')
    lines += ['', '## T25b 维度协同：五维逐样本基线与批次', '',
              '| 维度 | 预期响应签名（独立 hashlib 前16位） | 批次数量 | 每项均等于该维度单条基线（max_abs_diff=0） | 每项 bf16 可表示/官方余弦≥0.999/范数误差≤0.005 | 结果 |',
              '| ---: | --- | ---: | --- | --- | --- |']
    for dim in DIMS:
        rows = [r for r in report['batches'] if r.get('effective_dimensions') == dim and r['label'].startswith('dimensions=')]
        ok = bool(rows) and all(r['pass'] for r in rows)
        lines.append('| ' + ' | '.join([str(dim), '`' + expected_signature(report['source']['weight_source_sha256'], dim)[:16] + '`',
            str(sum(r['data_length'] for r in rows)), marker(ok), marker(ok), marker(ok)]) + ' |')
    lines += ['', '## 单条基线（与 T25b 一致，逐项输入/预期/实际）', '',
              '| case | 请求维度 | HTTP | 宽度 | 有限 | bf16 | L2 范数误差 | 官方余弦 | 期望/实际 tokens | 签名一致 | 结果 |',
              '| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | --- | --- | --- |']
    for row in report.get('single_records', []):
        lines.append('| ' + ' | '.join([row['case'], str(row['requested_dimensions']), str(row['http']), str(row.get('dimensions')), fnum(row['finite']), fnum(row['bf16_representable']), fnum(row.get('l2_norm_error')), fnum(row.get('cosine_vs_official')), str(row.get('expected_tokens')) + '/' + str(row.get('usage_prompt_tokens')), marker(row.get('fields_ok')), marker(row['pass'])]) + ' |')
    lines += ['', '## 整批拒绝、失败下标与立即恢复（逐项输入/预期/实际）', '',
              '| 拒绝输入 | HTTP | 实际 error | 实际 token 数 | 含 data 字段 | 拒绝日志（index/tokens/limit） | 立即发送合法批次恢复 | 恢复 HTTP | 恢复 max_abs_diff | 结果 |',
              '| --- | ---: | --- | ---: | --- | --- | --- | ---: | ---: | --- |']
    for row in report.get('rejections', []):
        logs = '; '.join('index=' + str(x.get('index')) + ',tokens=' + str(x.get('tokens')) + ',limit=' + str(x.get('limit')) for x in row.get('engine_rejected_log', [])) or '-'
        rec = row.get('recovery', {})
        err = str(row.get('error') or '').replace('|', chr(92) + '|')
        lines.append('| ' + ' | '.join(['`' + row['label'] + '`', str(row['http']), '`' + err + '`', str(row.get('actual_token_count') or '-'),
            fnum(row.get('has_data_field')), logs or '-', str(rec.get('label')), str(rec.get('http')), fnum(rec.get('max_abs_diff_vs_single')), marker(row['pass'])]) + ' |')
    final = report.get('final_single_recovery', {})
    lines += ['', '- 全部拒绝后最终单条请求恢复：HTTP ' + str(final.get('http')) + '，等于拒绝前单条基线：' + marker(final.get('exact_equal_single_baseline')) + '，通过：' + marker(final.get('pass')) + '。',
              '- 失败下标由服务日志确认：' + ', '.join(str(x) for x in report.get('service_log', {}).get('rejected', [])), '',
              '## 执行日志与隔离证据', '',
              '- 日志检查：' + ', '.join(k + '=' + marker(v) for k, v in report.get('log_checks', {}).items()),
              '- 每条成功前向日志确认 `ane_layers=24 ane_kernels=96` 且输出宽度为请求维度；批摘要确认 `isolation=fresh_zero_state_per_item gdn_layers=18 attention_layers=6`。',
              '- 实际批次摘要日志（来自真实服务日志）：', '', '```']
    for row in report.get('service_log', {}).get('batches', []):
        lines.append('wemm batch ok: ' + ' '.join(f'{k}={v}' for k, v in row.items()))
    lines += ['```', '', '## 性能 / 设备记录（同条件实测）', '',
              '- 准备与缓存启动：`' + str(report.get('service_log', {}).get('prepared_line')) + '`；就绪墙钟 ' + fnum(report.get('loading', {}).get('ready_wall_ms'), 1) + ' ms。',
              '- 峰值内存：prepared `peak_rss_mb=' + str(report.get('performance', {}).get('preparation', {}).get('peak_rss_mb') if isinstance(report.get('performance', {}).get('preparation'), dict) else None) + '`；批摘要最大 `peak_rss_mb=' + fnum(report.get('performance', {}).get('peak_rss_mb_from_batches'), 1) + '`。',
              '- 逐项 forward_ms / total_ms 分布（真实 `wemm request ok` 日志）：单条与批量逐项分别统计。',
              '', '| 类别 | 指标 | 数量 | min | mean | p50 | p95 | max |', '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for cls, key in [('batch item', 'batch_item_forward_ms'), ('batch item', 'batch_item_total_ms'), ('single', 'single_item_forward_ms'), ('single', 'single_item_total_ms')]:
        d = report.get('performance', {}).get(key, {})
        lines.append('| ' + ' | '.join([cls, key.replace('_ms', ''), str(d.get('count', 0)), fnum(d.get('min'), 3), fnum(d.get('mean'), 3), fnum(d.get('p50'), 3), fnum(d.get('p95'), 3), fnum(d.get('max'), 3)]) + ' |')
    lines += ['', '| 批次 | 样本 | 真实 tokens | 维度 | 服务 batch total_ms | HTTP wall_ms | 有效 tokens/s | 有效 samples/s | 每项 forward_ms | 每项 tokens |', '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |']
    for row in report.get('performance', {}).get('service_batch_effective_throughput', []):
        lines.append('| ' + ' | '.join([row['label'], str(row['samples']), str(row['total_tokens']), str(row['dimensions']), fnum(row['service_batch_total_ms'], 3), fnum(row['http_wall_ms'], 3), fnum(row['effective_tokens_per_s'], 1), fnum(row['effective_samples_per_s'], 2), ', '.join(fnum(x, 3) for x in row['item_forward_ms']), ', '.join(str(x) for x in row['item_tokens'])]) + ' |')
    ioreg = report.get('ioreg', {})
    lines += ['', '## 硬件/执行分布与外部采集状态', '',
              '- 24 层私有 ANE 主干保持 96 个常驻 FP16 kernel；每次真实请求日志记录 `ane_layers=24 ane_kernels=96 dim=<d>`；原始输出 `' + prefix + '.ane-ioreg-during.txt`（H1xANELoadBalancer），`' + prefix + '.ane-ioreg-H11ANEIn.txt`（设备属性）。',
              '- ioreg 匹配服务 PID=' + str(ioreg.get('pid')) + '：`' + str(ioreg.get('client_creator')) + '`；matched=' + marker(ioreg.get('matched_pid_process')) + '；H11ANEIn=' + json.dumps(ioreg.get('h11ane', {}), ensure_ascii=False) + '。',
              '- 说明：`collect_evidence.py` 与 `tools/t25b_reference/collect_evidence.py` 共用外部 HTTP/进程工具；仅在 ANE 资源空闲时可重放，采集器失败时按精确 PID 回收子进程并写诊断。',
              '- 未在 T25c 重复测量：长上下文（T24）与媒体塔（T40/T23）耗时不在本单范围；显式 --ane-quant fp16 档位、实际档位/精度与签名隔离由 T25b/T28 证据覆盖，本单验证默认 original（实际 profile=ane-fp16+cpu-fp32）并记录实际档位。',
              '', '## 验证命令与退出码', '',
              '- 采集命令：`HOME=/tmp/ghostane-t25c-home CFFIXED_USER_HOME=/tmp/ghostane-t25c-home TMPDIR=/tmp/ghostane-t25c-tmp /Volumes/外挂/cache/wemm-ref-venv/bin/python -B tools/t25c_reference/collect_evidence.py --exe ./build/ghost-ane-embed --model-dir /Volumes/外挂/cache/wemm-embedding-omni-0.9B-official --reference-dir tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B --cache-dir /tmp/ghostane-t25c-cache --evidence-dir docs/evidence --prefix ' + prefix + '`',
              '- 采集器退出码：本报告 `ok=' + str(report.get('ok')) + '`；服务 SIGTERM 退出码 `' + str(report.get('exit_code')) + '`。',
              '- 配套验证原始输出如随本次采集保存：`' + prefix + '.serving-blackbox.txt`（真实进程黑盒）、`' + prefix + '.embedding-http-tests.txt`（纯单测）、`' + prefix + '.unit-tests.txt`（秒级回归）、`' + prefix + '.ctest.txt`（CTest）。', '']
    return chr(10).join(lines)


def main():
    parser = argparse.ArgumentParser(description='Collect T25c WeMM batch isolation evidence from the real service process')
    parser.add_argument('--exe', default='./build/ghost-ane-embed')
    parser.add_argument('--model-dir', required=True)
    parser.add_argument('--reference-dir', default='tools/wemm_reference/references/WeMM-Embedding-Omni-0.9B')
    parser.add_argument('--cache-dir', required=True)
    parser.add_argument('--evidence-dir', default='docs/evidence')
    parser.add_argument('--prefix', default='t25c-wemm-batch-isolation')
    parser.add_argument('--wait-seconds', type=float, default=240.0)
    args = parser.parse_args()
    report = collect(args)
    return 0 if report.get('ok') else 1


if __name__ == '__main__':
    sys.exit(main())
