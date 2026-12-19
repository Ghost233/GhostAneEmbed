#!/usr/bin/env python3
"""Collect reproducible T26 WeMM GGUF text-pack evidence from the real engine.

External evidence tooling only (standard-library Python); never part of the
engine build/runtime. For every read-only WeMM GGUF text-pack source in the
manifest this collector spawns the real ghost-ane-embed process, drives
/health /props /v1/models /v1/embeddings, compares cold/warm vectors against
the independent same-source CPU FP32 dequantized PyTorch reference, audits the
prepared private-ANE FP16 cache manifest/index/96 blobs, records IOReg private
ANE ownership during a warm workload, snapshots the read-only GGUF before/after,
and exercises real CLI rejection cases on sparse derived inputs in /tmp.
Processes are terminated strictly by their exact Popen PID (SIGTERM, then
SIGKILL only for that PID on timeout); no broad process-name kills are used.
"""

import argparse
import atexit
import hashlib
import http.client
import json
import math
import os
import platform
import re
import shutil
import signal
import socket
import statistics
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

DIMENSIONS = (64, 128, 256, 512, 1024)
KW_WEMM_CONVERSION = 'gguf-per-tensor-source-dequant-to-cpu-fp32-then-ane-fp16'
HIGH_PRECISION_DTYPES = ('f16-gguf', 'bf16-gguf', 'f32-gguf', 'f16+bf16-gguf')


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def file_stat(path):
    st = os.stat(path)
    return {'inode': st.st_ino, 'bytes': st.st_size, 'mode': oct(st.st_mode & 0o7777),
            'mtime_ns': st.st_mtime_ns, 'sha256': sha256_file(path)}


def aggregate_source_sha(basename, sha):
    # compute_weight_source_sha256: scheme + sorted |path=sha256 pairs.
    return sha256_text('GhostAneEmbed|weight-source-v1|' + basename + '=' + sha)


def free_port():
    s = socket.socket()
    s.bind(('127.0.0.1', 0))
    port = s.getsockname()[1]
    s.close()
    return port


def http_request(port, method, path, body=None, timeout=180.0):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        headers = {'Content-Type': 'application/json'} if body is not None else {}
        payload = body.encode('utf-8') if isinstance(body, str) else body
        conn.request(method, path, body=payload, headers=headers)
        response = conn.getresponse()
        data = response.read().decode('utf-8', errors='replace')
        return response.status, data
    finally:
        conn.close()


def engine_env(home, tmpdir):
    env = dict(os.environ)
    for key in ('HOME', 'CFFIXED_USER_HOME', 'TMPDIR', 'GHOST_ANE_EMBED_CACHE_DIR', 'HF_HOME'):
        env.pop(key, None)
    env['HOME'] = str(home)
    env['CFFIXED_USER_HOME'] = str(home)
    env['TMPDIR'] = str(tmpdir)
    return env


_ACTIVE_ENGINES = set()


def _cleanup_engines():
    for engine in list(_ACTIVE_ENGINES):
        try:
            engine.stop()
        except Exception:
            pass


def _signal_cleanup(signum, _frame):
    _cleanup_engines()
    os._exit(128 + signum)


atexit.register(_cleanup_engines)
signal.signal(signal.SIGTERM, _signal_cleanup)
signal.signal(signal.SIGINT, _signal_cleanup)


class Engine:
    def __init__(self, exe, model_path, cache_dir, home, tmpdir, log_path, extra_args=None):
        self.port = free_port()
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        args = [str(exe), '-m', str(model_path), '--host', '127.0.0.1', '--port', str(self.port),
                '--cache-dir', str(cache_dir)] + list(extra_args or [])
        self.args = args
        self._handle = open(self.log_path, 'wb')
        self.stopped = False
        self.proc = subprocess.Popen(args, stdout=self._handle, stderr=subprocess.STDOUT,
                                     env=engine_env(home, tmpdir))
        _ACTIVE_ENGINES.add(self)

    def wait_ready(self, timeout=600.0):
        started = time.perf_counter()
        loading = 0
        while time.perf_counter() - started < timeout:
            if self.proc.poll() is not None:
                return {'ready': False, 'exited_early': True, 'exit_code': self.proc.returncode,
                        'ready_ms': None, 'loading_503_count': loading}
            try:
                status, body = http_request(self.port, 'GET', '/health', timeout=1.0)
            except Exception:
                time.sleep(0.01)
                continue
            if status == 503:
                loading += 1
            if status == 200 and 'ok' in body:
                ready_ms = round((time.perf_counter() - started) * 1000.0, 3)
                deadline = time.perf_counter() + 3.0
                while time.perf_counter() < deadline:
                    if 'wemm ane quant:' in self.log():
                        break
                    time.sleep(0.01)
                return {'ready': True, 'exited_early': False, 'exit_code': None,
                        'ready_ms': ready_ms, 'loading_503_count': loading}
            time.sleep(0.02)
        return {'ready': False, 'exited_early': False, 'exit_code': None, 'ready_ms': None,
                'loading_503_count': loading}

    def log(self):
        try:
            self._handle.flush()
        except Exception:
            pass
        return self.log_path.read_text(encoding='utf-8', errors='replace')

    def stop(self):
        if self.stopped:
            return self.proc.returncode
        self.stopped = True
        _ACTIVE_ENGINES.discard(self)
        try:
            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=10)
        finally:
            try:
                self._handle.close()
            except Exception:
                pass
        return self.proc.returncode


def parse_kv_line(log, marker):
    for line in log.splitlines():
        if marker in line:
            return dict(re.findall(r'([A-Za-z0-9_]+)=([^\s]+)', line))
    return {}


def l2_norm(values):
    return math.sqrt(sum(v * v for v in values))


def cosine(a, b):
    if len(a) != len(b) or not a:
        return -2.0
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a)
    nb = sum(y * y for y in b)
    if na <= 0 or nb <= 0:
        return -2.0
    return dot / math.sqrt(na * nb)


def expected_preimage(aggregate_sha, dim, source_dtype):
    return ('GhostAneEmbed|index-signature-v1|model=wemm-embedding-omni-0.9b|dimensions=%d|normalization=bf16_prefix'
            '|weight_source_sha256=%s|profile=ane-fp16+cpu-fp32|compute_units=privateANE+CPU|source_dtype=%s') % (
                dim, aggregate_sha, source_dtype)


def expected_signature(aggregate_sha, dim, source_dtype):
    return sha256_text(expected_preimage(aggregate_sha, dim, source_dtype))


def request_embedding(port, text, dimensions):
    body = json.dumps({'input': text, 'encoding_format': 'float', 'dimensions': dimensions}, ensure_ascii=False)
    started = time.perf_counter()
    status, raw = http_request(port, 'POST', '/v1/embeddings', body=body)
    elapsed = (time.perf_counter() - started) * 1000.0
    result = {'status': status, 'elapsed_ms': elapsed, 'raw_body': raw}
    try:
        doc = json.loads(raw)
    except Exception:
        doc = None
    result['doc'] = doc
    if status == 200 and isinstance(doc, dict) and doc.get('data'):
        first = doc['data'][0]
        result['embedding'] = first.get('embedding', [])
        result['index'] = first.get('index')
        result['object'] = first.get('object')
    return result


def eval_vectors(port, source, ref_source, aggregate_sha, detailed_vectors):
    high = source['expected_source_dtype'].startswith(('f16', 'bf16', 'f32'))
    threshold = 0.999 if high else 0.995
    rows = []
    for case in ref_source['cases']:
        for dim in DIMENSIONS:
            ref_values = case['embeddings'][str(dim)]
            reply = request_embedding(port, case['input'], dim)
            row = {'case': case['id'], 'dimension': dim, 'input': case['input'],
                   'expected_reference_token_count': case['token_count'],
                   'expected_same_source_cosine_gate': threshold,
                   'expected_official_cosine_recorded': case.get('official_cosines', {}).get(str(dim))}
            if reply['status'] != 200:
                row.update({'status': reply['status'], 'pass': False, 'error': reply['raw_body'][:500],
                            'expected': 'HTTP 200 embedding vector', 'actual': 'HTTP %d' % reply['status']})
                rows.append(row)
                continue
            doc = reply['doc'] or {}
            usage = doc.get('usage') or {}
            vec = reply.get('embedding') or []
            norm = l2_norm(vec) if vec else 0.0
            finite = bool(vec) and all(math.isfinite(x) for x in vec)
            cos = cosine(vec, ref_values)
            exp_sig = expected_signature(aggregate_sha, dim, source['expected_source_dtype'])
            checks = {
                'http_200': reply['status'] == 200,
                'index_0_embedding': reply.get('index') == 0 and reply.get('object') == 'embedding',
                'width': len(vec) == dim,
                'finite': finite,
                'l2_normalized': abs(norm - 1.0) <= 0.005,
                'cosine_gate': cos >= threshold,
                'prompt_tokens': usage.get('prompt_tokens') == case['token_count'],
                'reporting_fields': doc.get('requested_quant') == 'original' and
                                    doc.get('source_dtype') == source['expected_source_dtype'] and
                                    doc.get('effective_profile') == 'ane-fp16+cpu-fp32' and
                                    doc.get('profile') == 'ane-fp16+cpu-fp32',
                'dimensions_echo': doc.get('dimensions') == dim,
                'index_signature': doc.get('index_signature') == exp_sig,
            }
            row.update({
                'status': reply['status'], 'elapsed_ms': round(reply['elapsed_ms'], 3),
                'actual_vector_length': len(vec), 'actual_prompt_tokens': usage.get('prompt_tokens'),
                'actual_dimensions_echo': doc.get('dimensions'),
                'actual_norm': norm, 'actual_cosine_vs_same_source_cpu_fp32_dequant': cos,
                'actual_cosine_vs_official_high_precision_recorded': case.get('official_cosines', {}).get(str(dim)),
                'expected_index_signature': exp_sig, 'actual_index_signature': doc.get('index_signature'),
                'actual_source_dtype': doc.get('source_dtype'), 'actual_requested_quant': doc.get('requested_quant'),
                'actual_effective_profile': doc.get('effective_profile'), 'actual_profile': doc.get('profile'),
                'checks': checks, 'pass': all(checks.values()),
            })
            detailed_vectors['%s__%s__%d' % (source['name'], case['id'], dim)] = {
                'input': case['input'], 'dimension': dim,
                'reference_same_source_cpu_fp32': ref_values,
                'actual_cold_or_warm': reply.get('embedding', []),
                'raw_response': reply['doc'],
            }
            rows.append(row)
    return rows


def extract_props(port, source, aggregate_sha):
    status, raw = http_request(port, 'GET', '/props')
    status_models, raw_models = http_request(port, 'GET', '/v1/models')
    try:
        props = json.loads(raw)
    except Exception:
        props = None
    try:
        models = json.loads(raw_models)
    except Exception:
        models = None
    exp_sigs = {str(d): expected_signature(aggregate_sha, d, source['expected_source_dtype']) for d in DIMENSIONS}
    fields = {}
    checks = {'props_status_200': status == 200, 'models_status_200': status_models == 200}
    if isinstance(props, dict):
        for key in ('underlying_model', 'model', 'requested_quant', 'source_dtype', 'effective_profile', 'profile',
                    'compute_units', 'weight_conversion', 'weight_precision', 'activation_precision', 'weight_storage',
                    'normalization', 'pooling', 'pooling_normalization', 'pooling_marker', 'pooling_marker_token_id',
                    'context_length', 'output_dimensions', 'mrl_dimensions', 'modalities', 'modality_towers',
                    'weight_source_sha256', 'weight_source_files', 'index_signature', 'index_signature_preimage',
                    'index_signatures', 'bucket_tokens', 'requested_quant'):
            fields[key] = props.get(key)
        checks.update({
            'model_identity': props.get('underlying_model') == 'wemm-embedding-omni-0.9b' and props.get('model') == 'wemm-embedding-omni-0.9b',
            'quant_and_source': props.get('requested_quant') == 'original' and props.get('source_dtype') == source['expected_source_dtype'] and props.get('effective_profile') == 'ane-fp16+cpu-fp32' and props.get('profile') == 'ane-fp16+cpu-fp32',
            'compute_units': props.get('compute_units') == 'privateANE+CPU',
            'conversion_and_precision': props.get('weight_conversion') == KW_WEMM_CONVERSION and props.get('weight_precision') == 'fp16' and props.get('activation_precision') == 'fp16',
            'pooling_mrl': props.get('normalization') == 'bf16_prefix' and props.get('pooling') == 'last' and props.get('pooling_marker') == '<embedding>' and props.get('pooling_marker_token_id') == 248077 and props.get('output_dimensions') == 1024 and props.get('mrl_dimensions') == list(DIMENSIONS) and props.get('context_length') == 64,
            'text_only_modalities': props.get('modalities') == ['text'],
            'modality_towers_honest': props.get('modality_towers') == {
                'text': {'available': True, 'loaded': True, 'state': 'loaded'},
                'vision': {'available': False, 'loaded': False, 'state': 'unavailable'},
                'audio': {'available': False, 'loaded': False, 'state': 'unavailable'}},
            'weight_source_files_single_gguf': props.get('weight_source_files') == {Path(source['path']).name: sha256_file(source['path'])},
            'aggregate_source_sha': props.get('weight_source_sha256') == aggregate_sha,
            'five_index_signatures': props.get('index_signatures') == exp_sigs,
            'default_preimage': props.get('index_signature_preimage') == expected_preimage(aggregate_sha, 1024, source['expected_source_dtype']),
            'default_signature': props.get('index_signature') == exp_sigs['1024'],
        })
    if isinstance(models, dict) and isinstance(models.get('data'), list) and models['data'] and isinstance(models['data'][0], dict):
        entry = models['data'][0]
        checks['models_mirror'] = (entry.get('source_dtype') == source['expected_source_dtype'] and
                                   entry.get('weight_source_sha256') == aggregate_sha and
                                   entry.get('index_signatures') == exp_sigs and
                                   entry.get('underlying_model') == 'wemm-embedding-omni-0.9b')
    else:
        checks['models_mirror'] = False
    return {'fields': fields, 'checks': checks, 'pass': all(checks.values()),
            'props_raw': props, 'models_raw': models}


def audit_cache(cache_dir, cold_log, source, file_sha, ref_source):
    cache_key = (parse_kv_line(cold_log, 'wemm ANE trunk prepared:').get('cache_key') or '')
    entry_dir = Path(cache_dir) / 'wemm-ane-fp16' / cache_key
    manifest_path = entry_dir / 'manifest.json'
    canonical = str(Path(source['path']).resolve())
    identity = canonical + '\nrequested_quant=original\nsource_dtype=' + source['expected_source_dtype']
    index_path = Path(cache_dir) / 'wemm-ane-fp16' / ('index-' + sha256_text(identity) + '.json')
    manifest_text = manifest_path.read_text(encoding='utf-8') if manifest_path.is_file() else None
    index_text = index_path.read_text(encoding='utf-8') if index_path.is_file() else None
    try:
        manifest = json.loads(manifest_text) if manifest_text else None
    except Exception:
        manifest = None
    try:
        index = json.loads(index_text) if index_text else None
    except Exception:
        index = None
    checks = {'manifest_present': isinstance(manifest, dict), 'index_present': isinstance(index, dict)}
    blobs = []
    if isinstance(manifest, dict):
        checks.update({
            'manifest_identity': manifest.get('format_version') == 'wemm-ane-fp16-repack-v3' and manifest.get('profile') == 'ane-fp16' and manifest.get('requested_quant') == 'original' and manifest.get('source_kind') == 'gguf' and manifest.get('source_dtype') == source['expected_source_dtype'] and manifest.get('cache_key') == cache_key,
            'manifest_input_hashes': manifest.get('config_sha256') == file_sha and manifest.get('weights_sha256') == file_sha and manifest.get('weights_bytes') == file_stat(source['path'])['bytes'],
            'manifest_layers_kernels': manifest.get('layers') == 24 and manifest.get('gdn_layers') == 18 and manifest.get('full_attention_layers') == 6 and manifest.get('kernel_count') == 96 and manifest.get('bucket_tokens') == 64,
        })
        gguf = manifest.get('gguf_source') or {}
        checks['gguf_source_counts'] = (gguf.get('format') == 'gguf' and gguf.get('general_architecture') == 'qwen35' and gguf.get('source_dtype') == source['expected_source_dtype'] and gguf.get('tensor_count') == 320 and gguf.get('text_tensor_count') == 320 and gguf.get('tensor_type_counts') == ref_source.get('tensor_type_counts'))
        tensors = gguf.get('tensors') or []
        by_c = {t.get('canonical'): t for t in tensors if isinstance(t, dict)}
        checks['mapping_320'] = (len(tensors) == 320 and
                                 by_c.get('model.language_model.embed_tokens.weight', {}).get('gguf') == 'token_embd.weight' and
                                 by_c.get('model.language_model.layers.0.input_layernorm.weight', {}).get('gguf') == 'blk.0.attn_norm.weight' and
                                 by_c.get('model.language_model.layers.0.input_layernorm.weight', {}).get('transform') == 'plus_one_subtract' and
                                 by_c.get('model.language_model.layers.0.linear_attn.A_log', {}).get('gguf') == 'blk.0.ssm_a' and
                                 by_c.get('model.language_model.layers.0.linear_attn.A_log', {}).get('transform') == 'neg_exp_a_log_to_log' and
                                 by_c.get('model.language_model.layers.0.linear_attn.norm.weight', {}).get('gguf') == 'blk.0.ssm_norm.weight' and
                                 by_c.get('model.language_model.layers.0.linear_attn.norm.weight', {}).get('transform') == 'none' and
                                 by_c.get('model.language_model.layers.0.mlp.gate_proj.weight', {}).get('gguf') == 'blk.0.ffn_gate.weight' and
                                 by_c.get('model.language_model.layers.3.self_attn.q_proj.weight', {}).get('gguf') == 'blk.3.attn_q.weight' and
                                 by_c.get('model.language_model.layers.3.self_attn.q_norm.weight', {}).get('transform') == 'plus_one_subtract' and
                                 by_c.get('model.language_model.layers.0.linear_attn.conv1d.weight', {}).get('gguf') == 'blk.0.ssm_conv1d.weight' and
                                 by_c.get('model.language_model.layers.0.linear_attn.conv1d.weight', {}).get('gguf_shape') == [4, 6144] and
                                 by_c.get('model.language_model.layers.0.linear_attn.conv1d.weight', {}).get('canonical_shape') == [6144, 1, 4])
        kernels = manifest.get('kernels') or []
        blobs_ok = len(kernels) == 96
        total = 0
        for k in kernels:
            blob = entry_dir / (str(k.get('tag')) + '.fp16')
            expected_bytes = int(k.get('input_features', 0)) * int(k.get('output_features', 0)) * 2
            ok = blob.is_file() and blob.stat().st_size == expected_bytes and k.get('bytes') == expected_bytes and k.get('weight_precision') == 'fp16' and k.get('cached_weight_bytes') == expected_bytes
            blobs_ok = blobs_ok and ok
            total += expected_bytes
            blobs.append({'tag': k.get('tag'), 'input_features': k.get('input_features'), 'output_features': k.get('output_features'), 'bytes': expected_bytes, 'exists_size_ok': ok})
        checks['kernel_blobs_96'] = blobs_ok and total == manifest.get('cached_weight_bytes')
    if isinstance(index, dict):
        checks.update({
            'index_identity': index.get('format_version') == 'wemm-ane-fp16-repack-v3' and index.get('profile') == 'ane-fp16' and index.get('requested_quant') == 'original' and index.get('source_kind') == 'gguf' and index.get('source_dtype') == source['expected_source_dtype'] and index.get('cache_key') == cache_key,
            'index_paths_hashes': index.get('model_dir') == canonical and index.get('weights_sha256') == file_sha and index.get('config_sha256') == file_sha and index.get('kernel_count') == 96,
        })
    return {'cache_key': cache_key, 'entry_dir': str(entry_dir), 'manifest_path': str(manifest_path),
            'index_path': str(index_path), 'manifest': manifest, 'index': index, 'kernel_blobs': blobs,
            'checks': checks, 'pass': all(checks.values())}


def ioreg_workload(port, pid, ref_source, source, out_path, requests=30):
    snapshots = []
    stop_event = threading.Event()

    def poll():
        while not stop_event.is_set():
            try:
                proc = subprocess.run(['ioreg', '-l', '-w0', '-r', '-c', 'H1xANELoadBalancer'],
                                      capture_output=True, text=True, timeout=10)
                snapshots.append(proc.stdout)
            except Exception:
                pass
            time.sleep(0.03)
    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    latencies = []
    all_ok = True
    case_docs = {}
    cases = ref_source['cases']
    for index in range(requests):
        dim = DIMENSIONS[index % len(DIMENSIONS)]
        case = cases[index % len(cases)]
        reply = request_embedding(port, case['input'], dim)
        latencies.append(reply['elapsed_ms'])
        ok = reply['status'] == 200 and len(reply.get('embedding', [])) == dim
        all_ok = all_ok and ok
        case_docs['%s__%d' % (case['id'], dim)] = reply.get('doc')
    stop_event.set()
    thread.join(timeout=5)
    needle = 'pid %d, ghost-ane-embed' % pid
    matched = [s for s in snapshots if needle in s]
    chosen = matched[0] if matched else (snapshots[-1] if snapshots else '')
    Path(out_path).write_text(chosen, encoding='utf-8')
    ordered = sorted(latencies)

    def quantile(q):
        i = min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))
        return round(ordered[i], 4)
    return {'service_pid': pid, 'requests': requests, 'all_http_200_and_width_ok': all_ok,
            'ioreg_class': 'H1xANELoadBalancerDirectPathClient', 'ioreg_polls': len(snapshots),
            'ioreg_exact_pid_needle': needle, 'ioreg_pid_match': bool(matched),
            'snapshot_path': str(out_path),
            'latency_ms': {'mean': round(statistics.mean(latencies), 4), 'p50': quantile(0.50),
                           'p95': quantile(0.95), 'max': round(max(latencies), 4),
                           'total': round(sum(latencies), 4)}}


def collect_source(exe, source, ref_source, home, tmpdir, cache_root, out_dir, prefix, trace=True):
    # try/finally guarantees every engine child spawned below is stopped by its
    # exact Popen PID even if any HTTP/JSON/IO step raises.
    try:
        return _collect_source_body(exe, source, ref_source, home, tmpdir, cache_root, out_dir, prefix, trace)
    finally:
        _cleanup_engines()


def _collect_source_body(exe, source, ref_source, home, tmpdir, cache_root, out_dir, prefix, trace=True):
    name = source['name']
    path = source['path']
    before = file_stat(path)
    basename = Path(path).name
    aggregate_sha = aggregate_source_sha(basename, before['sha256'])
    expected_dtype = source['expected_source_dtype']
    cache_dir = Path(cache_root) / (name + '-original')
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True)
    log_cold = out_dir / ('%s.%s.cold.log' % (prefix, name))
    engine = Engine(exe, path, cache_dir, home, tmpdir, log_cold)
    cold_ready = engine.wait_ready(timeout=900.0)
    record = {'name': name, 'tier': source.get('tier', ''), 'input': {
        'path': path, 'file_state_before': before, 'basename': basename,
        'aggregate_weight_source_sha256': aggregate_sha, 'expected_source_dtype': expected_dtype,
        'expected_reference_profile': 'same-source CPU FP32 dequantized official PyTorch model',
        'reference_source_dtype': ref_source['source_dtype'],
        'reference_tensor_type_counts': ref_source.get('tensor_type_counts'),
        'reference_transforms': ref_source.get('transforms'),
        'reference_official_min_cosine': ref_source.get('official_min_cosine'),
        'expected_output': 'finite, L2-normalized, correct width/prompt_tokens/reporting fields; cosine >= %s' % (
            '0.999 (high-precision source)' if expected_dtype.startswith(('f16', 'bf16', 'f32')) else '0.995 (quantized source)')},
        'cold': {'ready': cold_ready, 'log_path': str(log_cold), 'command': engine.args}}
    detailed = {'source': name, 'cold': {}, 'warm': {}}
    if not cold_ready.get('ready'):
        record['cold']['failed'] = True
        record['cold']['exit_code'] = engine.stop()
        record['input']['file_state_after'] = file_stat(path)
        return record, detailed
    cold_props = extract_props(engine.port, source, aggregate_sha)
    cold_vectors = eval_vectors(engine.port, source, ref_source, aggregate_sha, detailed['cold'])
    cold_log = engine.log()
    cold_audit = audit_cache(cache_dir, cold_log, source, before['sha256'], ref_source)
    exit_cold = engine.stop()
    cold_log = log_cold.read_text(encoding='utf-8', errors='replace')
    prepare_fields = parse_kv_line(cold_log, 'wemm ANE trunk prepared:')
    kernel_lines = [line for line in cold_log.splitlines() if 'wemm kernel ' in line]
    cold_checks = {
        'ready': True, 'sigterm_exit_0': exit_cold == 0,
        'loading_503_observed': cold_ready.get('loading_503_count', 0) > 0,
        'log_layers_kernels_cache_miss': ('wemm ANE trunk prepared: layers=24 (gdn=18 full_attention=6) kernels=96' in cold_log and prepare_fields.get('cache_hit') == 'false' and prepare_fields.get('cache_status') == 'miss_prepared'),
        'log_source_dtype_conversion': ('source_dtype=' + expected_dtype in cold_log and 'requested_quant=original source_dtype=' + expected_dtype + ' effective_profile=ane-fp16+cpu-fp32' in cold_log and 'weight_conversion=' + KW_WEMM_CONVERSION in cold_log and 'source_weights_sha256=' + before['sha256'] in cold_log),
        'log_96_kernel_lines_fp16': len(kernel_lines) == 96 and all('weight_precision=fp16' in line for line in kernel_lines),
        'log_real_ane_and_missing_media': ('device=ane+cpu' in cold_log and 'formal_ane_success=true' in cold_log and 'vision tower: state=unavailable available=no' in cold_log and 'audio tower: state=unavailable available=no' in cold_log),
        'props_all_pass': cold_props['pass'], 'vectors_all_pass': all(r['pass'] for r in cold_vectors),
        'cache_audit_all_pass': cold_audit['pass'],
    }
    max_ref_diff = 0.0
    for row in cold_vectors:
        if row.get('status') != 200:
            continue
        detail = detailed['cold'].get('%s__%s__%d' % (name, row['case'], row['dimension']), {})
        a = detail.get('actual_cold_or_warm', [])
        b = detail.get('reference_same_source_cpu_fp32', [])
        if len(a) == len(b):
            max_ref_diff = max(max_ref_diff, max((abs(x - y) for x, y in zip(a, b)), default=0.0))
        else:
            max_ref_diff = float('inf')
    record['cold'].update({
        'exit_code': exit_cold, 'prepare_log_fields': prepare_fields,
        'kernel_line_count': len(kernel_lines), 'props_checks': cold_props['checks'],
        'props_fields': cold_props['fields'],
        'vectors': [{k: v for k, v in row.items() if k not in ('input',)} for row in cold_vectors],
        'min_same_source_cosine': min((r.get('actual_cosine_vs_same_source_cpu_fp32_dequant', -2.0) for r in cold_vectors if r.get('status') == 200), default=None),
        'min_official_cosine_recorded': min((r.get('actual_cosine_vs_official_high_precision_recorded', 1.0) for r in cold_vectors if r.get('actual_cosine_vs_official_high_precision_recorded') is not None), default=None),
        'max_abs_diff_vs_reference': max_ref_diff,
        'cache': {k: cold_audit[k] for k in ('cache_key', 'entry_dir', 'manifest_path', 'index_path', 'checks', 'pass')},
        'prepare_log': cold_log, 'checks': cold_checks, 'all_pass': all(cold_checks.values()),
    })
    # save manifest/index copies
    if cold_audit['manifest'] is not None:
        shutil.copyfile(cold_audit['manifest_path'], out_dir / ('%s.%s.cold.manifest.json' % (prefix, name)))
    if cold_audit['index'] is not None:
        shutil.copyfile(cold_audit['index_path'], out_dir / ('%s.%s.cold.index.json' % (prefix, name)))
    manifest_sha_before = sha256_file(cold_audit['manifest_path']) if Path(cold_audit['manifest_path']).is_file() else None
    index_sha_before = sha256_file(cold_audit['index_path']) if Path(cold_audit['index_path']).is_file() else None
    record['input']['file_state_after_cold'] = file_stat(path)

    # Warm run
    log_warm = out_dir / ('%s.%s.warm.log' % (prefix, name))
    engine = Engine(exe, path, cache_dir, home, tmpdir, log_warm)
    warm_ready = engine.wait_ready(timeout=600.0)
    record['warm'] = {'ready': warm_ready, 'log_path': str(log_warm), 'command': engine.args}
    if warm_ready.get('ready'):
        warm_props = extract_props(engine.port, source, aggregate_sha)
        warm_vectors = eval_vectors(engine.port, source, ref_source, aggregate_sha, detailed['warm'])
        trace_record = None
        if trace:
            trace_record = ioreg_workload(engine.port, engine.proc.pid, ref_source, source,
                                          out_dir / ('%s.ane-ioreg-during.%s.txt' % (prefix, name)))
            detailed['warm_ioreg_workload'] = trace_record
        warm_log = engine.log()
        exit_warm = engine.stop()
        warm_log = log_warm.read_text(encoding='utf-8', errors='replace')
        warm_prepare = parse_kv_line(warm_log, 'wemm ANE trunk prepared:')
        warm_kernel_lines = [line for line in warm_log.splitlines() if 'wemm kernel ' in line]
        manifest_sha_after = sha256_file(cold_audit['manifest_path']) if Path(cold_audit['manifest_path']).is_file() else None
        index_sha_after = sha256_file(cold_audit['index_path']) if Path(cold_audit['index_path']).is_file() else None
        max_diff = 0.0
        for row in warm_vectors:
            if row.get('status') != 200:
                continue
            key = (row['case'], row['dimension'])
            cold_row = next((r for r in cold_vectors if (r['case'], r['dimension']) == key and r.get('status') == 200), None)
            if cold_row is None:
                max_diff = float('inf')
                continue
            cvec = detailed['cold'].get('%s__%s__%d' % (name, row['case'], row['dimension']), {}).get('actual_cold_or_warm', [])
            wvec = detailed['warm'].get('%s__%s__%d' % (name, row['case'], row['dimension']), {}).get('actual_cold_or_warm', [])
            if len(cvec) != len(wvec):
                max_diff = float('inf')
                continue
            max_diff = max(max_diff, max((abs(a - b) for a, b in zip(cvec, wvec)), default=0.0))
        warm_checks = {
            'ready': True, 'sigterm_exit_0': exit_warm == 0,
            'log_layers_kernels_cache_hit': ('wemm ANE trunk prepared: layers=24 (gdn=18 full_attention=6) kernels=96' in warm_log and warm_prepare.get('cache_hit') == 'true' and warm_prepare.get('cache_status') == 'hit'),
            'log_no_weights_rehash': warm_prepare.get('weights_hash_ms') in ('0', '0.0', '0.000'),
            'log_source_dtype': 'source_dtype=' + expected_dtype in warm_log,
            'log_96_kernel_lines_fp16': len(warm_kernel_lines) == 96 and all('weight_precision=fp16' in line for line in warm_kernel_lines),
            'props_all_pass': warm_props['pass'], 'vectors_all_pass': all(r['pass'] for r in warm_vectors),
            'cold_warm_consistent': max_diff <= 1e-6,
            'manifest_bytes_unchanged': manifest_sha_before == manifest_sha_after,
            'index_bytes_unchanged': index_sha_before == index_sha_after,
        }
        if trace_record is not None:
            warm_checks['ioreg_pid_attribution'] = trace_record['ioreg_pid_match'] and trace_record['all_http_200_and_width_ok']
        record['warm'].update({
            'exit_code': exit_warm, 'prepare_log_fields': warm_prepare,
            'kernel_line_count': len(warm_kernel_lines), 'props_checks': warm_props['checks'],
            'props_fields': warm_props['fields'],
            'vectors': [{k: v for k, v in row.items() if k not in ('input',)} for row in warm_vectors],
            'min_same_source_cosine': min((r.get('actual_cosine_vs_same_source_cpu_fp32_dequant', -2.0) for r in warm_vectors if r.get('status') == 200), default=None),
            'min_official_cosine_recorded': min((r.get('actual_cosine_vs_official_high_precision_recorded', 1.0) for r in warm_vectors if r.get('actual_cosine_vs_official_high_precision_recorded') is not None), default=None),
            'max_abs_diff_cold_vs_warm': max_diff,
            'manifest_sha256_before': manifest_sha_before, 'manifest_sha256_after': manifest_sha_after,
            'index_sha256_before': index_sha_before, 'index_sha256_after': index_sha_after,
            'ane_ioreg_workload': trace_record,
            'prepare_log': warm_log, 'checks': warm_checks, 'all_pass': all(warm_checks.values()),
        })
    else:
        record['warm']['exit_code'] = engine.stop()
    after = file_stat(path)
    record['input']['file_state_after'] = after
    record['inputs_unchanged'] = (before == after)
    record['pass'] = bool(record.get('inputs_unchanged') and record.get('cold', {}).get('all_pass') and record.get('warm', {}).get('all_pass'))
    return record, detailed


# --- CLI rejection evidence on sparse derived inputs in /tmp ---
def scan_layout(path):
    raw = Path(path).read_bytes()[:48 << 20]
    version, tensor_count, kv_count = struct.unpack_from('<IQQ', raw, 4)
    pos = 24
    scalar = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def read_string(offset):
        length = struct.unpack_from('<Q', raw, offset)[0]
        return raw[offset + 8:offset + 8 + length], offset + 8 + length

    def skip_value(offset, value_type):
        if value_type == 8:
            return read_string(offset)[1]
        if value_type == 9:
            et, count = struct.unpack_from('<IQ', raw, offset)
            offset += 12
            if et == 8:
                for _ in range(count):
                    offset = read_string(offset)[1]
                return offset
            return offset + count * scalar[et]
        return offset + scalar[value_type]

    for _ in range(kv_count):
        _, pos = read_string(pos)
        vt = struct.unpack_from('<I', raw, pos)[0]
        pos += 4
        pos = skip_value(pos, vt)
    metadata_end = pos
    tensors = []
    for _ in range(tensor_count):
        name, pos = read_string(pos)
        name = name.decode('utf-8')
        nd = struct.unpack_from('<I', raw, pos)[0]
        pos += 4
        dims = list(struct.unpack_from('<' + 'Q' * nd, raw, pos))
        pos += 8 * nd
        type_off = pos
        ty, off = struct.unpack_from('<IQ', raw, pos)
        pos += 12
        elements = 1
        for d in dims:
            elements *= d
        bs = {0: elements * 4, 1: elements * 2, 30: elements * 2, 8: elements // 32 * 34,
              10: elements // 256 * 84, 11: elements // 256 * 110, 12: elements // 256 * 144,
              13: elements // 256 * 176, 14: elements // 256 * 210}.get(ty, 0)
        tensors.append({'name': name, 'type_off': type_off, 'offset': off, 'end': off + bs})
    info_end = pos
    data_start = (info_end + 31) // 32 * 32
    return {'raw': raw, 'version': version, 'tensor_count': tensor_count, 'metadata_end': metadata_end,
            'tensors': tensors, 'info_end': info_end, 'data_start': data_start,
            'max_tensor_end': max(t['end'] for t in tensors)}


def write_sparse(dest, prefix, total_size, patch_writes=()):
    with open(dest, 'wb') as f:
        f.write(prefix)
        f.truncate(total_size)
    if patch_writes:
        with open(dest, 'r+b') as f:
            for offset, data in patch_writes:
                f.seek(offset)
                f.write(data)


def run_rejections(exe, source, home, tmpdir, out_dir, prefix):
    scratch = Path(tmpdir) / 't26-rejects'
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    layout = scan_layout(source['path'])
    raw = layout['raw']
    header = bytearray(raw[:layout['data_start']])
    file_size = os.path.getsize(source['path'])
    results = []
    cache = scratch / 'cache'

    def run_case(slug, path, needles, expected, label):
        proc = subprocess.run([str(exe), '--pack-only', '-m', str(path), '--cache-dir', str(cache)],
                              capture_output=True, text=True, env=engine_env(home, tmpdir), timeout=120)
        log = proc.stdout + proc.stderr
        ok = proc.returncode == 1 and all(n in log for n in needles)
        results.append({'slug': slug, 'input': str(path), 'expected': expected, 'expected_diagnostics': needles,
                        'actual_exit_code': proc.returncode, 'actual_diagnostics_excerpt': log[-1600:],
                        'pass': ok, 'label': label})
        print('reject %-24s exit=%s pass=%s' % (slug, proc.returncode, ok), flush=True)

    run_case('nonexistent', scratch / 'does-not-exist.gguf', ['cannot open', 'does-not-exist.gguf'],
             'exit 1 naming the missing path', 'nonexistent GGUF path rejected')
    not_gguf = scratch / 'not-gguf.gguf'
    not_gguf.write_text('this is not a GGUF file\n', encoding='utf-8')
    run_case('non-gguf-text', not_gguf, ['not a GGUF', 'bad magic'],
             'exit 1 with GGUF format diagnostic', 'non-GGUF file rejected')
    truncated = scratch / 'truncated.gguf'
    truncated.write_bytes(b'GGUF\x03\x00\x00')
    run_case('truncated-header', truncated, ['unexpected end of file', 'GGUF'],
             'exit 1 with truncated GGUF header diagnostic', 'truncated GGUF header rejected')

    # bad magic
    h = bytearray(header); h[0] = ord('X')
    p = scratch / 'bad-magic.gguf'; write_sparse(p, h, file_size)
    run_case('bad-magic', p, ['not a GGUF', 'bad magic'], 'exit 1 bad magic diagnostic', 'bad GGUF magic rejected')
    # wrong architecture
    h = bytearray(header); i = h.find(b'qwen35', 0, 1000); h[i:i + 6] = b'qwen36'
    p = scratch / 'wrong-architecture.gguf'; write_sparse(p, h, file_size)
    run_case('wrong-architecture', p, ['qwen36', 'architecture'], 'exit 1 naming non-WeMM architecture', 'non-WeMM GGUF architecture rejected')
    # missing wemm key
    h = bytearray(header); i = h.find(b'wemm.embedding_token_id'); h[i:i + 1] = b'x'
    p = scratch / 'missing-wemm-key.gguf'; write_sparse(p, h, file_size)
    run_case('missing-wemm-key', p, ['wemm.embedding_token_id', 'missing'], 'exit 1 naming missing wemm.embedding_token_id', 'WeMM GGUF missing wemm.embedding_token_id rejected')
    # missing tensor by decrementing tensor count (319 parsed; last tensor becomes absent)
    h = bytearray(header); struct.pack_into('<Q', h, 8, 319)
    p = scratch / 'missing-tensor.gguf'; write_sparse(p, h, file_size)
    run_case('missing-tensor', p, ['missing tensor', 'blk.23.post_attention_norm.weight'], 'exit 1 naming missing tensor', 'WeMM GGUF with missing tensor rejected')
    # unsupported type on blk.0.ssm_dt.bias -> Q4_0 (2)
    h = bytearray(header)
    for t in layout['tensors']:
        if t['name'] == 'blk.0.ssm_dt.bias':
            struct.pack_into('<I', h, t['type_off'], 2)
    p = scratch / 'unsupported-type.gguf'; write_sparse(p, h, file_size)
    run_case('unsupported-type', p, ['blk.0.ssm_dt.bias', 'unsupported ggml type', 'Q4_0'], 'exit 1 naming tensor and unsupported type', 'WeMM GGUF unsupported tensor type rejected')
    # extra non-text tensor appended
    prefix = bytearray(header[:layout['info_end']])
    struct.pack_into('<Q', prefix, 8, layout['tensor_count'] + 1)
    extra_name = b'model.visual.blocks.0.attn.qkv.weight'
    prefix += struct.pack('<Q', len(extra_name)) + extra_name + struct.pack('<I', 2) + struct.pack('<QQ', 16, 16) + struct.pack('<I', 30)
    extra_offset = (layout['max_tensor_end'] + 31) // 32 * 32
    prefix += struct.pack('<Q', extra_offset)
    while len(prefix) % 32:
        prefix.append(0)
    total_size = len(prefix) + extra_offset + 16 * 16 * 2
    p = scratch / 'extra-non-text-tensor.gguf'; write_sparse(p, prefix, total_size)
    run_case('extra-non-text-tensor', p, ['model.visual.blocks.0.attn.qkv.weight', 'non-text', 'text-trunk'], 'exit 1 rejecting non-text/media tensor', 'WeMM GGUF with extra vision/media tensor rejected')
    shutil.rmtree(scratch, ignore_errors=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', required=True)
    parser.add_argument('--sources-manifest', required=True)
    parser.add_argument('--reference', required=True)
    parser.add_argument('--cache-dir', required=True)
    parser.add_argument('--home-dir', required=True)
    parser.add_argument('--tmp-dir', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--prefix', default='t26-wemm-gguf-text-pack')
    parser.add_argument('--skip-warm', action='store_true')
    parser.add_argument('--skip-rejections', action='store_true')
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    home = Path(args.home_dir); home.mkdir(parents=True, exist_ok=True)
    tmpdir = Path(args.tmp_dir); tmpdir.mkdir(parents=True, exist_ok=True)
    cache_root = Path(args.cache_dir); cache_root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(args.sources_manifest).read_text(encoding='utf-8'))
    reference = json.loads(Path(args.reference).read_text(encoding='utf-8'))
    ref_by_name = {s['name']: s for s in reference['sources']}
    records = []
    detailed_all = {'format': 'ghostane-t26-wemm-gguf-responses/1', 'sources': {}}
    for source in manifest['sources']:
        ref_source = ref_by_name.get(source['name'])
        if ref_source is None:
            records.append({'name': source['name'], 'pass': False, 'error': 'reference missing'})
            continue
        print('== source %s (%s)' % (source['name'], source['path']), flush=True)
        try:
            record, detailed = collect_source(args.exe, source, ref_source, home, tmpdir, cache_root, out_dir,
                                              args.prefix, trace=True)
        except Exception as exc:
            _cleanup_engines()
            record = {'name': source['name'], 'pass': False, 'error': repr(exc)}
            detailed = {}
        records.append(record)
        detailed_all['sources'][source['name']] = detailed
        print('   pass=%s cold_cos=%s warm_cos=%s cold_ms=%s warm_ms=%s' % (
            record.get('pass'), record.get('cold', {}).get('min_same_source_cosine'),
            record.get('warm', {}).get('min_same_source_cosine'),
            record.get('cold', {}).get('ready', {}).get('ready_ms'),
            record.get('warm', {}).get('ready', {}).get('ready_ms')), flush=True)
    rejections = [] if args.skip_rejections else run_rejections(
        args.exe, manifest['sources'][0], home, tmpdir, out_dir, args.prefix)
    report = {
        'format': 'ghostane-t26-wemm-gguf-evidence/1',
        'collector': 'tools/t26_reference/collect_evidence.py',
        'engine': {'path': str(Path(args.exe).resolve()), 'sha256': sha256_file(args.exe),
                   'otool_L_contains_python': 'Python' in subprocess.run(['otool', '-L', args.exe], capture_output=True, text=True).stdout},
        'host': {'platform': platform.platform(), 'machine': platform.machine(), 'python': platform.python_version(),
                 'darwin': platform.mac_ver()[0]},
        'manifest_path': str(Path(args.sources_manifest).resolve()),
        'reference_path': str(Path(args.reference).resolve()),
        'reference_summary': reference.get('reference'),
        'sources': records,
        'rejections': rejections,
        'all_pass': all(r.get('pass') for r in records) and all(r.get('pass') for r in rejections),
        'inputs_unchanged': all(r.get('inputs_unchanged') for r in records),
    }
    out_json = out_dir / (args.prefix + '.json')
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    (out_dir / (args.prefix + '.responses.json')).write_text(
        json.dumps(detailed_all, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print('wrote', out_json, 'all_pass=', report['all_pass'], 'inputs_unchanged=', report['inputs_unchanged'], flush=True)


if __name__ == '__main__':
    main()
