#!/usr/bin/env python3
"""External evidence collector for T53a GGUF cross-backend fidelity and rejections.

Drives real ghost-ane-embed processes through CLI/HTTP only. The native engine
has zero Python runtime dependency; this script is external evidence tooling.
It reads read-only GGUF sources, compares engine outputs with independent
same-source/official CPU FP32 references, audits per-tensor manifests,
source_dtype/cache/IndexSignature isolation, hardware attribution, rejections
on sparse derived copies, and post-rejection recovery.
"""
import argparse
import ctypes
import datetime
import hashlib
import http.client
import json
import math
import os
import platform
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_inventory as gi  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
PREFIX = 't53a-gguf-cross-backend-fidelity'
GEMMA_DIMS = (128, 256, 512, 768)
WEMM_DIMS = (64, 128, 256, 512, 1024)
G2 = str(REPO / 'tools/gemma_embedding_reference/references/google-embeddinggemma-2')
GEMMA_SOURCES = [
    {'backend': 'gemma', 'slug': 'gemma_f16', 'label': 'F16', 'origin': 'official read-only unsloth/embeddinggemma-2-GGUF F16.gguf',
     'path': '/Volumes/外挂/lmstudio/models/unsloth/embeddinggemma-2-GGUF/embeddinggemma-2-F16.gguf',
     'expected_source_dtype': 'f16-gguf', 'reference_dir': G2, 'reference_kind': 'official_high_precision', 'threshold': 0.999},
    {'backend': 'gemma', 'slug': 'gemma_bf16', 'label': 'BF16', 'origin': 'official upstream unsloth/embeddinggemma-2-GGUF BF16.gguf',
     'path': '/Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-BF16.gguf',
     'expected_source_dtype': 'bf16-gguf', 'reference_dir': G2, 'reference_kind': 'official_high_precision', 'threshold': 0.999},
    {'backend': 'gemma', 'slug': 'gemma_f32', 'label': 'F32', 'origin': 'derived read-only test source: external llama-quantize --allow-requantize F16 -> F32 (no upstream F32 file)',
     'path': '/Volumes/外挂/cache/ghostane-t53a-gguf/embeddinggemma-2-F32.gguf',
     'expected_source_dtype': 'f32-gguf', 'reference_dir': G2, 'reference_kind': 'official_high_precision', 'threshold': 0.999},
    {'backend': 'gemma', 'slug': 'gemma_q8_0', 'label': 'Q8_0', 'origin': 'external llama-quantize Q8_0 from F16 source',
     'path': '/Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q8_0.gguf',
     'expected_source_dtype': 'q8_0-gguf', 'reference_dir': str(REPO / 'tools/t16a_reference/references/q8_0'),
     'reference_kind': 'same_source_cpu_fp32', 'threshold': 0.995},
    {'backend': 'gemma', 'slug': 'gemma_q2_k', 'label': 'Q2_K', 'origin': 'external llama-quantize Q2_K from F16 source',
     'path': '/Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q2_K.gguf',
     'expected_source_dtype': 'q2_k-gguf', 'reference_dir': str(REPO / 'tools/t16b_reference/references/q2_k'),
     'reference_kind': 'same_source_cpu_fp32', 'threshold': 0.995},
    {'backend': 'gemma', 'slug': 'gemma_q3_k_m', 'label': 'Q3_K_M', 'origin': 'external llama-quantize Q3_K_M from F16 source',
     'path': '/Volumes/外挂/cache/gemma-gguf/embeddinggemma-2-Q3_K_M.gguf',
     'expected_source_dtype': 'q3_k-gguf', 'reference_dir': str(REPO / 'tools/t16b_reference/references/q3_k_m'),
     'reference_kind': 'same_source_cpu_fp32', 'threshold': 0.995},
    {'backend': 'gemma', 'slug': 'gemma_ud_iq4_k_xl', 'label': 'UD-IQ4_K_XL', 'origin': 'external llama-quantize UD-style mixed IQ4_NL/IQ4_XS source (imatrix recipe marker)',
     'path': '/Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-IQ4_K_XL.gguf',
     'expected_source_dtype': 'ud-mixed-f32+f16+q4_k+q6_k+iq4_nl+iq4_xs-gguf',
     'reference_dir': str(REPO / 'tools/t16c_reference/references/ud_iq4_k_xl'),
     'reference_kind': 'same_source_cpu_fp32', 'threshold': 0.995},
    {'backend': 'gemma', 'slug': 'gemma_ud_q6_k_xl', 'label': 'UD-Q6_K_XL', 'origin': 'official Unsloth UD mixed precision GGUF (BF16 graph tensor + Q6_K/Q8_0/F32)',
     'path': '/Volumes/外挂/cache/gemma-gguf-ud/embeddinggemma-2-UD-Q6_K_XL.gguf',
     'expected_source_dtype': 'ud-mixed-f32+bf16+q6_k+q8_0-gguf',
     'reference_dir': str(REPO / 'tools/t16c_reference/references/ud_q6_k_xl'),
     'reference_kind': 'same_source_cpu_fp32', 'threshold': 0.995},
]
WEMM_MANIFEST = '/Volumes/外挂/cache/wemm-gguf/manifest.json'
WEMM_REFERENCE = str(REPO / 'tools/t26_reference/references/WeMM-Embedding-Omni-0.9B/gguf_cases.json')
WEMM_SELECTED = ['official-q6-k', 'official-q8-0', 'generated-bf16', 'generated-f16',
                 'generated-q2-k', 'generated-q4-k-m', 'generated-q5-k-m']


def sha256_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def file_snapshot(path):
    st = os.stat(path)
    return {'path': str(path), 'basename': os.path.basename(str(path)), 'bytes': st.st_size,
            'inode': st.st_ino, 'mode': oct(st.st_mode & 0o777), 'mtime_ns': st.st_mtime_ns,
            'sha256': sha256_file(path)}


def write_snapshot_files(out_dir, prefix, tag, snapshots):
    lines = ['%s  %s' % (s['sha256'], s['path']) for s in snapshots]
    (Path(out_dir) / (prefix + '.source-sha256-' + tag + '.txt')).write_text('\n'.join(lines) + '\n')
    stat_lines = ['%s bytes=%s inode=%s mode=%s mtime_ns=%s %s' % (
        s['path'], s['bytes'], s['inode'], s['mode'], s['mtime_ns'], s['sha256']) for s in snapshots]
    (Path(out_dir) / (prefix + '.source-stat-' + tag + '.txt')).write_text('\n'.join(stat_lines) + '\n')


def reserve_port():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def http_request(port, method, path, body=None, timeout=180.0):
    started = time.perf_counter()
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    payload = body.encode('utf-8') if body is not None else None
    headers = {'Content-Type': 'application/json'} if payload is not None else {}
    try:
        connection.request(method, path, body=payload, headers=headers)
        response = connection.getresponse()
        raw = response.read().decode('utf-8', 'replace')
        status = response.status
    except OSError as exc:
        status, raw = 0, json.dumps({'client_error': str(exc)})
    finally:
        connection.close()
    return status, raw, (time.perf_counter() - started) * 1000.0


def try_json(text):
    try:
        return json.loads(text)
    except Exception:
        return None


def child_env(home, tmpdir):
    env = dict(os.environ)
    env.pop('GHOST_ANE_EMBED_CACHE_DIR', None)
    env.pop('GHOSTANE_GGUF_F32', None)
    env['HOME'] = str(home)
    env['CFFIXED_USER_HOME'] = str(home)
    env['TMPDIR'] = str(tmpdir)
    return env


def run_command(args, timeout=120.0, env=None):
    try:
        proc = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout, env=env)
        return proc.returncode, proc.stdout
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or ''
        return None, out if isinstance(out, str) else out.decode('utf-8', 'replace')
    except OSError as exc:
        return None, str(exc)


class _RusageV0(ctypes.Structure):
    _fields_ = [('ri_uuid', ctypes.c_ubyte * 16), ('ri_user_time', ctypes.c_uint64),
                ('ri_system_time', ctypes.c_uint64), ('ri_pkg_idle_wkups', ctypes.c_uint64),
                ('ri_interrupt_wkups', ctypes.c_uint64), ('ri_pageins', ctypes.c_uint64),
                ('ri_wired_size', ctypes.c_uint64), ('ri_resident_size', ctypes.c_uint64),
                ('ri_phys_footprint', ctypes.c_uint64), ('ri_proc_start_abstime', ctypes.c_uint64),
                ('ri_proc_exit_abstime', ctypes.c_uint64)]


def process_memory(pid):
    resident_kib = None
    footprint_kib = None
    source = ''
    rc, output = run_command(['ps', '-o', 'rss=', '-p', str(pid)], timeout=5)
    if rc == 0:
        try:
            resident_kib = int(output.strip().split()[0])
            source = 'ps -o rss='
        except Exception:
            pass
    try:
        lib = ctypes.CDLL('/usr/lib/libproc.dylib')
        lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.proc_pid_rusage.restype = ctypes.c_int
        rusage = _RusageV0()
        if lib.proc_pid_rusage(pid, 0, ctypes.byref(rusage)) == 0:
            if resident_kib is None and rusage.ri_resident_size > 0:
                resident_kib = int(rusage.ri_resident_size // 1024)
                source = 'libproc proc_pid_rusage(RUSAGE_INFO_V0).ri_resident_size (ps unavailable)'
            if rusage.ri_phys_footprint > 0:
                footprint_kib = int(rusage.ri_phys_footprint // 1024)
                if not source:
                    source = 'libproc proc_pid_rusage(RUSAGE_INFO_V0)'
    except Exception:
        pass
    return {'resident_kib': resident_kib, 'phys_footprint_kib': footprint_kib, 'source': source}


class Service:
    def __init__(self, exe, model_path, cache_dir, home, tmpdir, log_path):
        self.port = reserve_port()
        self.log_path = Path(log_path)
        self._log_handle = open(self.log_path, 'wb')
        self.tmpdir = tmpdir
        self.home = home
        self.args = [str(exe), '-m', str(model_path), '--host', '127.0.0.1', '--port', str(self.port),
                     '--cache-dir', str(cache_dir)]
        self.started = time.perf_counter()
        self.proc = subprocess.Popen(self.args, stdout=self._log_handle, stderr=subprocess.STDOUT,
                                     env=child_env(home, tmpdir))
        self.peak_rss_kib = None
        self.peak_footprint_kib = None
        self.memory_source = ''

    def sample_memory(self):
        memory = process_memory(self.proc.pid)
        if memory['resident_kib'] is not None:
            self.peak_rss_kib = memory['resident_kib'] if self.peak_rss_kib is None else max(self.peak_rss_kib, memory['resident_kib'])
        if memory['phys_footprint_kib'] is not None:
            self.peak_footprint_kib = memory['phys_footprint_kib'] if self.peak_footprint_kib is None else max(self.peak_footprint_kib, memory['phys_footprint_kib'])
        if memory['source']:
            self.memory_source = memory['source']

    def wait_ready(self, timeout=420.0):
        loading_samples = 0
        ready = False
        last = (0, '')
        next_memory = 0.0
        while time.perf_counter() - self.started < timeout:
            if self.proc.poll() is not None:
                break
            status, raw, _ = http_request(self.port, 'GET', '/health', timeout=5.0)
            last = (status, raw)
            if status == 503 and 'loading' in raw:
                loading_samples += 1
            if status == 200 and '"ok"' in raw:
                ready = True
                break
            if time.perf_counter() >= next_memory:
                self.sample_memory()
                next_memory = time.perf_counter() + 0.5
            time.sleep(0.02)
        ready_ms = (time.perf_counter() - self.started) * 1000.0
        self.sample_memory()
        time.sleep(0.12)
        return {'ready': ready, 'ready_ms': ready_ms, 'loading_samples': loading_samples,
                'last_health': {'status': last[0], 'body': last[1]}, 'pid': self.proc.pid,
                'peak_rss_kib_during_ready': self.peak_rss_kib,
                'peak_footprint_kib_during_ready': self.peak_footprint_kib,
                'memory_source': self.memory_source}

    def log(self):
        return self.log_path.read_text(errors='replace')

    def stop(self):
        try:
            self.proc.terminate()
            self.proc.wait(timeout=15)
        except Exception:
            self.proc.kill()
            self.proc.wait(timeout=5)
        self._log_handle.close()
        return {'exit_code': self.proc.returncode, 'clean_sigterm_exit_zero': self.proc.returncode == 0}


def find_log_line(log, needle):
    for line in log.splitlines():
        if needle in line:
            return line
    return ''


def field(line, key):
    match = re.search(r'(?:^| )' + re.escape(key) + r'=([^ ]+)', line)
    return match.group(1) if match else ''


def cos_sim(a, b):
    if len(a) != len(b) or not a:
        return -2.0
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a)
    nb = sum(y * y for y in b)
    return dot / math.sqrt(na * nb) if na > 0 and nb > 0 else -2.0


def l2_norm(values):
    return math.sqrt(sum(x * x for x in values)) if values else 0.0


def request_embedding(port, text, dimensions=None):
    body = {'input': text, 'encoding_format': 'float'}
    if dimensions is not None:
        body['dimensions'] = dimensions
    status, raw, elapsed_ms = http_request(port, 'POST', '/v1/embeddings', json.dumps(body, ensure_ascii=False))
    parsed = try_json(raw)
    vector, prompt_tokens, model = [], 0, ''
    if isinstance(parsed, dict):
        model = parsed.get('model', '')
        prompt_tokens = int(parsed.get('usage', {}).get('prompt_tokens', 0))
        data = parsed.get('data', [])
        if isinstance(data, list) and len(data) == 1:
            vector = data[0].get('embedding', [])
    return {'status': status, 'raw': raw, 'doc': parsed, 'elapsed_ms': elapsed_ms, 'vector': vector,
            'prompt_tokens': prompt_tokens, 'model': model}


def verify_gemma_vectors(port, reference_dir, threshold, label):
    cases_doc = json.loads((Path(reference_dir) / 'cases.json').read_text())
    mrl_doc = json.loads((Path(reference_dir) / 'mrl_cases.json').read_text())
    native_rows = []
    first_vector = []
    for case in cases_doc['cases']:
        reply = request_embedding(port, case['input'])
        vector = reply['vector']
        finite = bool(vector) and all(math.isfinite(x) for x in vector)
        norm = l2_norm(vector)
        cos = cos_sim(vector, case['embedding'])
        max_diff = max((abs(x - y) for x, y in zip(vector, case['embedding'])), default=-1.0)
        expected_tokens = int(case.get('token_count', -1))
        ok = (reply['status'] == 200 and len(vector) == 768 and finite and abs(norm - 1.0) <= 0.005 and
              cos >= threshold and reply['prompt_tokens'] == expected_tokens and reply['model'] == 'embeddinggemma-2')
        if not first_vector and vector:
            first_vector = vector
        native_rows.append({
            'id': case['id'], 'input': case['input'], 'dimensions': 768, '_vector': vector,
            'expected': {'cosine_min': threshold, 'prompt_tokens': expected_tokens, 'length': 768},
            'actual': {'http_status': reply['status'], 'prompt_tokens': reply['prompt_tokens'],
                       'length': len(vector), 'model': reply['model'], 'finite': finite,
                       'l2_norm': norm, 'cosine': cos, 'max_abs_diff': max_diff,
                       'elapsed_ms': reply['elapsed_ms'], 'source_dtype': (reply['doc'] or {}).get('source_dtype'),
                       'index_signature': (reply['doc'] or {}).get('index_signature')},
            'result': 'PASS' if ok else 'FAIL'})
    mrl_rows = []
    for case in mrl_doc['cases']:
        for dim in GEMMA_DIMS:
            expected = case['mrl_embeddings'][str(dim)]
            reply = request_embedding(port, case['input'], dim)
            vector = reply['vector']
            finite = bool(vector) and all(math.isfinite(x) for x in vector)
            norm = l2_norm(vector)
            cos = cos_sim(vector, expected)
            max_diff = max((abs(x - y) for x, y in zip(vector, expected)), default=-1.0)
            ok = (reply['status'] == 200 and len(vector) == dim and finite and abs(norm - 1.0) <= 0.005 and
                  cos >= threshold and (reply['doc'] or {}).get('dimensions') == dim)
            mrl_rows.append({
                'id': case['id'], 'input': case['input'], 'dimensions': dim,
                'expected': {'cosine_min': threshold, 'length': dim},
                'actual': {'http_status': reply['status'], 'returned_dimensions': len(vector),
                           'finite': finite, 'l2_norm': norm, 'cosine': cos, 'max_abs_diff': max_diff,
                           'elapsed_ms': reply['elapsed_ms']},
                'result': 'PASS' if ok else 'FAIL'})
    overflow_input = cases_doc.get('overflow', {}).get('input', '')
    status, raw, _ = http_request(port, 'POST', '/v1/embeddings', json.dumps({'input': overflow_input}))
    overflow_ok = status == 400 and '77 tokens' in raw and 'exceeds' in raw and '64-token' in raw
    summary = {
        'reference_kind': cases_doc.get('reference', {}).get('profile', ''),
        'native_count': len(native_rows),
        'native_all_pass': all(r['result'] == 'PASS' for r in native_rows) and len(native_rows) == 9,
        'native_min_cosine': min(r['actual']['cosine'] for r in native_rows),
        'native_max_abs_diff': max(r['actual']['max_abs_diff'] for r in native_rows),
        'native_all_finite': all(r['actual']['finite'] for r in native_rows),
        'native_max_abs_l2_error': max(abs(r['actual']['l2_norm'] - 1.0) for r in native_rows),
        'mrl_count': len(mrl_rows),
        'mrl_all_pass': all(r['result'] == 'PASS' for r in mrl_rows),
        'mrl_all_finite': all(r['actual']['finite'] for r in mrl_rows),
        'mrl_min_cosine_by_dim': {str(d): min(r['actual']['cosine'] for r in mrl_rows if r['dimensions'] == d) for d in GEMMA_DIMS},
        'mrl_max_abs_l2_error': max(abs(r['actual']['l2_norm'] - 1.0) for r in mrl_rows),
        'overflow_result': 'PASS' if overflow_ok else 'FAIL',
    }
    summary['all_pass'] = bool(summary['native_all_pass'] and summary['mrl_all_pass'] and overflow_ok)
    vectors = {row['id']: row.get('_vector', []) for row in native_rows}
    return {'summary': summary, 'native': [{k: v for k, v in row.items() if k != '_vector'} for row in native_rows],
            'mrl': mrl_rows, 'vectors': vectors,
            'overflow': {'input': overflow_input, 'expected_status': 400, 'http_status': status,
                         'actual_body_excerpt': raw[:500], 'result': 'PASS' if overflow_ok else 'FAIL'},
            'first_vector': first_vector}


def expected_wemm_preimage(aggregate_sha, dim, source_dtype):
    return ('GhostAneEmbed|index-signature-v1|model=wemm-embedding-omni-0.9b|dimensions=%d|normalization=bf16_prefix'
            '|weight_source_sha256=%s|profile=ane-fp16+cpu-fp32|compute_units=privateANE+CPU|source_dtype=%s') % (
                dim, aggregate_sha, source_dtype)


def expected_gemma_preimage(metadata, dim):
    return ('GhostAneEmbed|index-signature-v1|model=%s|dimensions=%d|normalization=%s|weight_source_sha256=%s'
            '|profile=%s|compute_units=%s' % (metadata['model'], dim, metadata['normalization'],
            metadata['weight_source_sha256'], metadata['profile'], metadata['compute_units'])) + (
                '|source_dtype=' + metadata['source_dtype'])


def verify_wemm_vectors(port, ref_source, source_dtype, aggregate_sha, threshold):
    rows = []
    first_vector = []
    for case in ref_source['cases']:
        for dim in WEMM_DIMS:
            expected = case['embeddings'][str(dim)]
            reply = request_embedding(port, case['input'], dim)
            vector = reply['vector']
            finite = bool(vector) and all(math.isfinite(x) for x in vector)
            norm = l2_norm(vector)
            cos = cos_sim(vector, expected)
            exp_sig = sha256_text(expected_wemm_preimage(aggregate_sha, dim, source_dtype))
            doc = reply['doc'] or {}
            usage = doc.get('usage') or {}
            checks = {
                'http_200': reply['status'] == 200,
                'index_0_embedding': isinstance(doc.get('data'), list) and len(doc['data']) == 1 and
                                     doc['data'][0].get('index') == 0 and doc['data'][0].get('object') == 'embedding',
                'width': len(vector) == dim,
                'finite': finite,
                'l2_normalized': abs(norm - 1.0) <= 0.005,
                'cosine_gate': cos >= threshold,
                'prompt_tokens': usage.get('prompt_tokens') == case['token_count'],
                'reporting_fields': (doc.get('requested_quant') == 'original' and doc.get('source_dtype') == source_dtype and
                                     doc.get('effective_profile') == 'ane-fp16+cpu-fp32' and doc.get('profile') == 'ane-fp16+cpu-fp32'),
                'dimensions_echo': doc.get('dimensions') == dim,
                'index_signature': doc.get('index_signature') == exp_sig,
            }
            ok = all(checks.values())
            if not first_vector and vector:
                first_vector = vector
            rows.append({
                'case': case['id'], 'dimension': dim, 'input': case['input'], '_vector': vector,
                'expected': {'cosine_min': threshold, 'prompt_tokens': case['token_count'], 'length': dim,
                             'index_signature': exp_sig},
                'actual': {'http_status': reply['status'], 'length': len(vector), 'prompt_tokens': usage.get('prompt_tokens'),
                           'finite': finite, 'l2_norm': norm, 'cosine_vs_same_source_cpu_fp32': cos,
                           'cosine_official_high_precision_recorded': case.get('official_cosines', {}).get(str(dim)),
                           'elapsed_ms': reply['elapsed_ms'], 'source_dtype': doc.get('source_dtype'),
                           'requested_quant': doc.get('requested_quant'), 'effective_profile': doc.get('effective_profile'),
                           'dimensions_echo': doc.get('dimensions'), 'index_signature': doc.get('index_signature'),
                           'checks': checks},
                'result': 'PASS' if ok else 'FAIL'})
    summary = {
        'count': len(rows), 'all_pass': all(r['result'] == 'PASS' for r in rows),
        'min_same_source_cosine': min(r['actual']['cosine_vs_same_source_cpu_fp32'] for r in rows),
        'min_official_cosine_recorded': min((r['actual']['cosine_official_high_precision_recorded'] for r in rows
                                             if r['actual']['cosine_official_high_precision_recorded'] is not None), default=None),
        'max_abs_diff_cold_vs_warm': None,
    }
    vectors = {'%s:%d' % (r['case'], r['dimension']): r.get('_vector', []) for r in rows}
    clean_rows = [{k: v for k, v in r.items() if k != '_vector'} for r in rows]
    return {'summary': summary, 'rows': clean_rows, 'first_vector': first_vector, 'vectors': vectors}


def compute_expected_source_dtype_gemma(inv):
    order = ['F32', 'F16', 'BF16', 'Q2_K', 'Q3_K', 'Q4_K', 'Q5_K', 'Q6_K', 'IQ4_NL', 'IQ4_XS', 'Q8_0']
    if inv['has_dynamic_imatrix_recipe']:
        return 'ud-mixed-' + '+'.join(t.lower() for t in order if t in inv['tensor_type_counts']) + '-gguf'
    return (inv['embedding_table_type'] or '').lower() + '-gguf'


def compute_expected_source_dtype_wemm(inv):
    counts = inv['tensor_type_counts']
    qtypes = [t for code, t in sorted(gi.TYPE_NAMES.items()) if code in (8, 10, 11, 12, 13, 14) and t in counts]
    if qtypes:
        return '+'.join(t.lower() for t in qtypes) + '-gguf'
    f16 = 'F16' in counts
    bf16 = 'BF16' in counts
    if f16 and bf16:
        return 'f16+bf16-gguf'
    if f16:
        return 'f16-gguf'
    if bf16:
        return 'bf16-gguf'
    return 'f32-gguf'


def expected_blocks(inv, type_name):
    layout = gi.TYPE_LAYOUT.get(type_name)
    if not layout or layout.get('block_elements', 1) <= 1:
        return 0
    block_elements = layout['block_elements']
    elements = sum(t['elements'] for t in inv['tensors'] if t['type_name'] == type_name)
    return elements // block_elements


def inventory_digest(tensors):
    normalized = [{'name': t['name'], 'dtype': t.get('type_name', t.get('dtype')),
                   'elements': t['elements'], 'byte_size': t['byte_size'],
                   'dimensions': t.get('dims', t.get('dimensions'))} for t in tensors]
    return sha256_text(json.dumps(normalized, sort_keys=True, separators=(',', ':')))


def aggregate_weight_source(files):
    preimage = 'GhostAneEmbed|weight-source-v1'
    for name, digest in sorted(files.items()):
        preimage += '|' + name + '=' + digest
    return sha256_text(preimage)


def read_props(port, out_dir, stem, backend, source, inv):
    status_p, raw_p, _ = http_request(port, 'GET', '/props')
    status_m, raw_m, _ = http_request(port, 'GET', '/v1/models')
    (Path(out_dir) / (stem + '.props.json')).write_text(raw_p)
    (Path(out_dir) / (stem + '.models.json')).write_text(raw_m)
    props = try_json(raw_p)
    models = try_json(raw_m)
    checks = {'props_http_200': status_p == 200, 'models_http_200': status_m == 200,
              'props_valid_json': isinstance(props, dict), 'models_valid_json': isinstance(models, dict)}
    fields = {}
    expected_source_dtype = source['expected_source_dtype']
    if isinstance(props, dict):
        keys = ['id', 'model', 'underlying_model', 'function', 'bucket_tokens', 'profile', 'effective_profile',
                'compute_units', 'requested_quant', 'source_dtype', 'weight_conversion', 'normalization', 'pooling',
                'pooling_normalization', 'pooling_marker', 'pooling_marker_token_id', 'output_dimensions', 'mrl_dimensions', 'modalities', 'modality_towers',
                'weight_source_sha256', 'weight_source_files', 'index_signature', 'index_signature_preimage',
                'index_signatures', 'context_length', 'weight_precision', 'activation_precision']
        for key in keys:
            if key in props:
                fields[key] = props[key]
        if backend == 'gemma':
            checks.update({
                'model_identity': props.get('id') == 'embeddinggemma-2' and props.get('model') == 'embeddinggemma-2',
                'function_bucket': props.get('function') == 'embed_64' and props.get('bucket_tokens') == 64,
                'profile_compute': props.get('profile') == 'fp16' and props.get('effective_profile') == 'fp16' and
                                   props.get('compute_units') == 'cpuAndNeuralEngine',
                'requested_quant_original': props.get('requested_quant') == 'original',
                'source_dtype_actual': props.get('source_dtype') == expected_source_dtype,
                'weight_conversion': props.get('weight_conversion') == expected_source_dtype + '-to-coreml-fp16+bf16-embedding-table',
                'mrl_and_dims': props.get('output_dimensions') == 768 and props.get('mrl_dimensions') == list(GEMMA_DIMS) and
                                props.get('normalization') == 'l2',
                'text_only_modalities': props.get('modalities') == ['text'],
            })
            dims = GEMMA_DIMS
        else:
            checks.update({
                'model_identity': props.get('underlying_model') == 'wemm-embedding-omni-0.9b' and
                                  props.get('model') == 'wemm-embedding-omni-0.9b',
                'quant_and_source': props.get('requested_quant') == 'original' and
                                    props.get('source_dtype') == expected_source_dtype and
                                    props.get('effective_profile') == 'ane-fp16+cpu-fp32' and
                                    props.get('profile') == 'ane-fp16+cpu-fp32',
                'compute_units': props.get('compute_units') == 'privateANE+CPU',
                'conversion_and_precision': props.get('weight_conversion') == 'gguf-per-tensor-source-dequant-to-cpu-fp32-then-ane-fp16' and
                                            props.get('weight_precision') == 'fp16' and props.get('activation_precision') == 'fp16',
                'pooling_mrl': props.get('normalization') == 'bf16_prefix' and props.get('pooling') == 'last' and
                               props.get('pooling_normalization') == 'bf16_prefix' and
                               props.get('pooling_marker') == '<embedding>' and props.get('pooling_marker_token_id') == 248077 and
                               props.get('output_dimensions') == 1024 and props.get('mrl_dimensions') == list(WEMM_DIMS) and
                               props.get('context_length') == 32768 and props.get('bucket_tokens') == 64,
                'text_only_modalities': props.get('modalities') == ['text'] and props.get('modality_towers') == {
                    'text': {'available': True, 'loaded': True, 'state': 'loaded'},
                    'vision': {'available': False, 'loaded': False, 'state': 'unavailable'},
                    'audio': {'available': False, 'loaded': False, 'state': 'unavailable'}},
            })
            dims = WEMM_DIMS
        files = props.get('weight_source_files') or {}
        if isinstance(files, dict):
            recomputed = aggregate_weight_source(files)
            checks['weight_source_aggregate_recomputed'] = props.get('weight_source_sha256') == recomputed
            if backend == 'wemm':
                checks['weight_source_files_single_gguf'] = files == {Path(source['path']).name: inv['sha256']}
        if backend == 'gemma':
            exp_sigs = {str(d): sha256_text(expected_gemma_preimage(props, d)) for d in dims}
            checks['four_index_signatures'] = props.get('index_signatures') == exp_sigs
            checks['default_preimage'] = props.get('index_signature_preimage') == expected_gemma_preimage(props, 768)
            checks['default_signature'] = props.get('index_signature') == exp_sigs['768']
        else:
            aggregate = props.get('weight_source_sha256', '')
            exp_sigs = {str(d): sha256_text(expected_wemm_preimage(aggregate, d, expected_source_dtype)) for d in dims}
            checks['five_index_signatures'] = props.get('index_signatures') == exp_sigs
            checks['default_preimage'] = props.get('index_signature_preimage') == expected_wemm_preimage(aggregate, 1024, expected_source_dtype)
            checks['default_signature'] = props.get('index_signature') == exp_sigs['1024']
        if isinstance(models, dict) and isinstance(models.get('data'), list) and models['data']:
            entry = models['data'][0]
            checks['models_mirror'] = (entry.get('source_dtype') == expected_source_dtype and
                                       entry.get('weight_source_sha256') == props.get('weight_source_sha256') and
                                       entry.get('index_signatures') == exp_sigs)
        else:
            checks['models_mirror'] = False
    return {'fields': fields, 'checks': checks, 'pass': all(checks.values()),
            'props_raw': props, 'models_raw': models, 'expected_index_signatures': exp_sigs if isinstance(props, dict) else {}}


def capture_ioreg(class_name='H1xANELoadBalancer'):
    rc, output = run_command(['ioreg', '-l', '-w0', '-r', '-c', class_name], timeout=30)
    return {'class': class_name, 'exit_code': rc, 'output': output}


def run_workload(port, pid, backend, sample_input):
    service_dims = GEMMA_DIMS if backend == 'gemma' else WEMM_DIMS
    count = 60 if backend == 'gemma' else 30
    hits = {'polls': 0, 'matched': 0, 'samples': []}
    stop_event = threading.Event()
    raw_holder = {'output': ''}

    def poll():
        needle = 'pid %d, ghost-ane-embed' % pid
        while not stop_event.is_set():
            capture = capture_ioreg()
            hits['polls'] += 1
            raw_holder['output'] = capture['output']
            if needle in capture['output']:
                hits['matched'] += 1
                hits['samples'].append(hits['polls'])
            time.sleep(0.05)

    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    statuses, latencies, tokens = [], [], []
    first_memory = process_memory(pid)
    peak_rss = first_memory['resident_kib']
    peak_footprint = first_memory['phys_footprint_kib']
    memory_source = first_memory['source']
    started = time.perf_counter()
    for index in range(count):
        dim = (None,) + service_dims if backend == 'gemma' else service_dims
        chosen = dim[index % len(dim)]
        reply = request_embedding(port, sample_input, chosen)
        statuses.append(reply['status'])
        latencies.append(reply['elapsed_ms'])
        tokens.append(reply['prompt_tokens'])
        memory = process_memory(pid)
        if memory['resident_kib'] is not None:
            peak_rss = memory['resident_kib'] if peak_rss is None else max(peak_rss, memory['resident_kib'])
        if memory['phys_footprint_kib'] is not None:
            peak_footprint = memory['phys_footprint_kib'] if peak_footprint is None else max(peak_footprint, memory['phys_footprint_kib'])
        if memory['source']:
            memory_source = memory['source']
    elapsed_s = max(time.perf_counter() - started, 1e-9)
    stop_event.set()
    thread.join(timeout=5)
    ordered = sorted(latencies)
    total_tokens = sum(tokens)
    return {'requests': len(statuses), 'all_http_200': all(x == 200 for x in statuses),
            'dims_schedule': ([None] + list(service_dims)) if backend == 'gemma' else list(service_dims),
            'total_ms': sum(latencies), 'mean_ms': sum(latencies) / len(latencies),
            'p50_ms': ordered[len(ordered) // 2], 'p95_ms': ordered[max(0, int(len(ordered) * 0.95) - 1)],
            'p99_ms': ordered[max(0, int(len(ordered) * 0.99) - 1)], 'max_ms': max(ordered),
            'statuses': statuses, 'prompt_tokens_per_request': tokens, 'total_prompt_tokens': total_tokens,
            'wall_seconds': elapsed_s, 'effective_requests_per_sec': len(statuses) / elapsed_s,
            'effective_prompt_tokens_per_sec': total_tokens / elapsed_s,
            'peak_rss_kib': peak_rss, 'peak_phys_footprint_kib': peak_footprint,
            'memory_observation_source': memory_source,
            'ane_ioreg': {'class': 'H1xANELoadBalancer', 'polls': hits['polls'], 'matched_polls': hits['matched'],
                          'matched_poll_indices': hits['samples'][:10],
                          'pid_attribution': hits['matched'] > 0, 'raw_output': raw_holder['output']}}

# --- PART2 ---
def copy_text(source_path, destination_path):
    data = Path(source_path).read_text(encoding='utf-8')
    Path(destination_path).write_text(data, encoding='utf-8')
    return data


def verify_gemma_artifacts(out_dir, base, log, source, inv):
    cache_line = find_log_line(log, 'coreml cache decision=')
    convert_line = find_log_line(log, 'gemma gguf conversion decision=')
    plan_line = find_log_line(log, 'compute plan: function=embed_64')
    ready_line = find_log_line(log, 'embedding engine ready:')
    quant_line = find_log_line(log, 'ane quant: requested_quant=')
    manifest_path = field(cache_line, 'manifest')
    report_path = field(convert_line, 'report')
    entry_dir = str(Path(manifest_path).parent) if manifest_path else ''
    cache_key = field(cache_line, 'key')
    expected_dtype = source['expected_source_dtype']
    log_checks = {
        'cold_miss_compile': ('decision=miss' in cache_line and 'action=compile' in cache_line and 'compile_calls=1' in cache_line),
        'cold_conversion_generated': ('decision=generated' in convert_line and 'calls=1' in convert_line and
                                      'overflow=0' in convert_line and 'nonfinite=0' in convert_line and
                                      'source_dtype=' + expected_dtype in convert_line and
                                      'source_gguf_sha256=' + inv['sha256'] in convert_line),
        'compute_plan_ane_weight_1': ('ops=4784' in plan_line and 'neural_engine ops=4322 weight=1.000000' in plan_line),
        'ready_profile_compute_bucket': ('compute_units=cpuAndNeuralEngine' in ready_line and 'profile=fp16' in ready_line and
                                         'bucket=64 tokens' in ready_line and 'model=embeddinggemma-2' in ready_line),
        'ane_quant_original_actual': ('requested_quant=original' in quant_line and 'source_dtype=' + expected_dtype in quant_line and
                                      'effective_profile=fp16' in quant_line and
                                      'weight_conversion=' + expected_dtype + '-to-coreml-fp16+bf16-embedding-table' in quant_line),
    }
    report = None
    manifest = None
    report_checks = {}
    manifest_checks = {}
    if report_path and Path(report_path).is_file():
        copy_text(report_path, Path(out_dir) / (base + '.conversion-report.json'))
        report = json.loads(Path(report_path).read_text())
    if manifest_path and Path(manifest_path).is_file():
        copy_text(manifest_path, Path(out_dir) / (base + '.manifest.json'))
        manifest = json.loads(Path(manifest_path).read_text())
    if isinstance(report, dict):
        details = report.get('source_details', {})
        weights = report.get('weights', {})
        package = report.get('package', {})
        table = report.get('embedding_table', {})
        engine_tensors = details.get('tensors', [])
        independent_tensors = [{'name': t['name'], 'dtype': t['type_name'], 'elements': t['elements'],
                                'byte_size': t['byte_size'], 'dimensions': t['dims']} for t in inv['tensors']]
        expected_counts = {key: inv['tensor_type_counts'].get(key, 0) for key in
                           ['F32', 'F16', 'BF16', 'Q8_0', 'IQ4_NL', 'IQ4_XS', 'Q2_K', 'Q3_K', 'Q4_K', 'Q5_K', 'Q6_K']}
        expected_weight_counts = {}
        for key in ['F32', 'F16', 'BF16', 'Q8_0', 'IQ4_NL', 'IQ4_XS', 'Q2_K', 'Q3_K', 'Q4_K', 'Q5_K', 'Q6_K']:
            count = expected_counts[key]
            if key == inv['embedding_table_type']:
                count -= 1
            expected_weight_counts[key.lower() + '_tensors'] = count
        expected_weight_counts['tensors'] = 412
        expected_weight_counts['elements'] = 136784920
        expected_k_blocks = {key: expected_blocks(inv, key) for key in ['Q2_K', 'Q3_K', 'Q4_K', 'Q5_K', 'Q6_K']}
        expected_iq_blocks = {key: expected_blocks(inv, key) for key in ['IQ4_NL', 'IQ4_XS']}
        report_checks = {
            'source_kind': report.get('source_kind') == 'gguf-file',
            'source_dtype': report.get('source_dtype') == expected_dtype and details.get('source_dtype') == expected_dtype,
            'tensor_type_counts': details.get('tensor_type_counts') == expected_counts,
            'per_tensor_inventory_exact': engine_tensors == independent_tensors and len(engine_tensors) == inv['tensor_count'],
            'weights_counts': all(weights.get(k) == v for k, v in expected_weight_counts.items()),
            'weights_overflow_nonfinite_zero': weights.get('overflow_count') == 0 and weights.get('nonfinite_count') == 0,
            'q8_blocks': details.get('q8_0_blocks') == expected_blocks(inv, 'Q8_0'),
            'k_quant_blocks': details.get('k_quant_blocks') == expected_k_blocks,
            'k_quant_elements': details.get('k_quant_elements') == {k: v * 256 for k, v in expected_k_blocks.items()},
            'iq4_blocks': details.get('iq4_blocks') == expected_iq_blocks,
            'iq4_elements': details.get('iq4_elements') == {k: v * (32 if k == 'IQ4_NL' else 256) for k, v in expected_iq_blocks.items()},
            'embedding_table_source_dtype': table.get('source_dtype') == inv['embedding_table_type'] and table.get('dtype') == 'bfloat16' and table.get('nonfinite_count') == 0,
            'package_ops_blobs': package.get('operations') == 4784 and package.get('weight_blobs') == 401,
            'dynamic_recipe': details.get('dynamic_imatrix_recipe') == inv['has_dynamic_imatrix_recipe'] and
                              details.get('recipe') == ('unsloth-ud-dynamic' if inv['has_dynamic_imatrix_recipe'] else 'llama-quantize-nominal'),
        }
    if isinstance(manifest, dict):
        config = manifest.get('config', {})
        src = manifest.get('source', {})
        files = src.get('files', [])
        manifest_checks = {
            'format': manifest.get('format') == 'ghostane-embed-coreml-cache-manifest/1',
            'cache_key': manifest.get('cache_key') == cache_key and bool(cache_key),
            'source_file': len(files) == 1 and files[0].get('path') == inv['basename'] and
                           files[0].get('bytes') == inv['bytes'] and files[0].get('sha256') == inv['sha256'],
            'config_identity': config.get('model_name') == 'embeddinggemma-2' and config.get('function_name') == 'embed_64' and
                               config.get('bucket_tokens') == 64 and config.get('compute_units') == 'cpuAndNeuralEngine' and
                               config.get('profile') == 'fp16' and config.get('requested_quant') == 'original' and
                               config.get('source_dtype') == expected_dtype,
            'compiled_artifact_count': manifest.get('artifact', {}).get('file_count') == 4,
        }
    inventory_checks = {
        'source_dtype_expected': compute_expected_source_dtype_gemma(inv) == expected_dtype,
        'independent_type_counts': inv['tensor_type_counts'],
    }
    return {'entry_dir': entry_dir, 'cache_key': cache_key, 'manifest_path': manifest_path,
            'report_path': report_path,
            'manifest_sha256': sha256_file(manifest_path) if manifest_path and Path(manifest_path).is_file() else None,
            'report_sha256': sha256_file(report_path) if report_path and Path(report_path).is_file() else None,
            'log_checks': log_checks, 'report_checks': report_checks, 'manifest_checks': manifest_checks,
            'inventory_checks': inventory_checks,
            'pass': bool(all(log_checks.values()) and report_checks and all(report_checks.values()) and
                         manifest_checks and all(manifest_checks.values()) and
                         compute_expected_source_dtype_gemma(inv) == expected_dtype)}


def verify_wemm_artifacts(out_dir, base, log, cache_root, source, inv):
    prepared_line = find_log_line(log, 'wemm ANE trunk prepared:')
    kernels_line = find_log_line(log, 'wemm ANE kernels:')
    quant_line = find_log_line(log, 'wemm ane quant:')
    ready_line = find_log_line(log, 'embedding engine ready:')
    cache_key = field(prepared_line, 'cache_key')
    expected_dtype = source['expected_source_dtype']
    kernel_lines = [line for line in log.splitlines() if 'wemm kernel ' in line]
    log_checks = {
        'prepared_profile_kernels': ('layers=24 (gdn=18 full_attention=6) kernels=96' in prepared_line and
                                     'profile=ane-fp16+cpu-fp32 bucket=64 output_dim=1024' in prepared_line),
        'source_sha_matches': field(prepared_line, 'source_weights_sha256') == inv['sha256'],
        'cache_hit_flag': field(prepared_line, 'cache_hit') in ('true', 'false'),
        'ane_kernels_formal': ('device=ane+cpu profile=ane-fp16+cpu-fp32' in kernels_line and
                               'formal_ane_success=true' in kernels_line and 'trunk_ane=24_layers_all_linear_mlp' in kernels_line and
                               len(kernel_lines) == 96),
        'wemm_quant_original_actual': ('requested_quant=original' in quant_line and 'source_dtype=' + expected_dtype in quant_line and
                                       'effective_profile=ane-fp16+cpu-fp32' in quant_line and
                                       'weight_conversion=gguf-per-tensor-source-dequant-to-cpu-fp32-then-ane-fp16' in quant_line),
        'ready_identity': ('model=wemm-embedding-omni-0.9b' in ready_line and 'compute_units=privateANE+CPU' in ready_line and
                           'bucket=64 tokens output_dim=1024 ane_trunk_layers=24 ane_kernels=96' in ready_line),
    }
    manifest_path = str(Path(cache_root) / 'wemm-ane-fp16' / cache_key / 'manifest.json') if cache_key else ''
    canonical = str(Path(source['path']).resolve())
    identity = canonical + '\nrequested_quant=original\nsource_dtype=' + expected_dtype
    index_path = str(Path(cache_root) / 'wemm-ane-fp16' / ('index-' + sha256_text(identity) + '.json'))
    manifest = None
    index = None
    if manifest_path and Path(manifest_path).is_file():
        copy_text(manifest_path, Path(out_dir) / (base + '.cold.manifest.json'))
        manifest = json.loads(Path(manifest_path).read_text())
    if index_path and Path(index_path).is_file():
        copy_text(index_path, Path(out_dir) / (base + '.cold.index.json'))
        index = json.loads(Path(index_path).read_text())
    manifest_checks = {}
    index_checks = {}
    if isinstance(manifest, dict):
        gguf = manifest.get('gguf_source', {})
        tensors = gguf.get('tensors', [])
        by_gguf = {t.get('gguf'): t for t in tensors if isinstance(t, dict)}
        independent_by_name = {t['name']: t for t in inv['tensors']}
        all_present = len(tensors) == inv['tensor_count'] and len(by_gguf) == inv['tensor_count']
        mismatch = []
        if all_present:
            for name, tensor in independent_by_name.items():
                item = by_gguf.get(name)
                if item is None or item.get('gguf_type') != tensor['type_name'] or item.get('gguf_shape') != tensor['dims']:
                    mismatch.append(name)
        canonical_names = [t.get('canonical') for t in tensors]
        transform_counts = {}
        for item in tensors:
            transform_counts[item.get('transform')] = transform_counts.get(item.get('transform'), 0) + 1
        manifest_checks = {
            'format_profile_quant': manifest.get('format_version') == 'wemm-ane-fp16-repack-v3' and
                                    manifest.get('profile') == 'ane-fp16' and manifest.get('requested_quant') == 'original' and
                                    manifest.get('source_kind') == 'gguf',
            'source_dtype': manifest.get('source_dtype') == expected_dtype and gguf.get('source_dtype') == expected_dtype,
            'source_hashes': manifest.get('config_sha256') == inv['sha256'] and manifest.get('weights_sha256') == inv['sha256'] and
                             manifest.get('weights_bytes') == inv['bytes'] and manifest.get('cache_key') == cache_key,
            'layers_kernels': manifest.get('layers') == 24 and manifest.get('gdn_layers') == 18 and
                              manifest.get('full_attention_layers') == 6 and manifest.get('kernel_count') == 96 and
                              manifest.get('bucket_tokens') == 64,
            'gguf_header_counts': gguf.get('format') == 'gguf' and gguf.get('general_architecture') == inv['general_architecture'] and
                                  gguf.get('tensor_count') == inv['tensor_count'] and gguf.get('text_tensor_count') == inv['tensor_count'] and
                                  gguf.get('tensor_type_counts') == inv['tensor_type_counts'],
            'per_tensor_inventory_exact': all_present and not mismatch,
            'canonical_mapping_unique': len(set(canonical_names)) == len(canonical_names) and len(set(by_gguf)) == len(by_gguf),
            'transform_counts': transform_counts == {'none': 241, 'plus_one_subtract': 61, 'neg_exp_a_log_to_log': 18},
        }
    if isinstance(index, dict):
        index_checks = {
            'index_identity': index.get('source_dtype') == expected_dtype and index.get('requested_quant') == 'original' and
                              index.get('profile') == 'ane-fp16' and index.get('source_kind') == 'gguf' and
                              index.get('cache_key') == cache_key and index.get('model_dir') == canonical and
                              index.get('config_sha256') == inv['sha256'] and index.get('weights_sha256') == inv['sha256'] and
                              index.get('weights_bytes') == inv['bytes'] and index.get('kernel_count') == 96,
        }
    return {'entry_dir': str(Path(cache_root) / 'wemm-ane-fp16' / cache_key) if cache_key else '',
            'cache_key': cache_key, 'manifest_path': manifest_path, 'index_path': index_path,
            'manifest_sha256': sha256_file(manifest_path) if manifest_path and Path(manifest_path).is_file() else None,
            'index_sha256': sha256_file(index_path) if index_path and Path(index_path).is_file() else None,
            'log_checks': log_checks, 'manifest_checks': manifest_checks, 'index_checks': index_checks,
            'inventory_checks': {'source_dtype_expected': compute_expected_source_dtype_wemm(inv) == expected_dtype,
                                 'independent_type_counts': inv['tensor_type_counts']},
            'pass': bool(all(log_checks.values()) and manifest_checks and all(manifest_checks.values()) and
                         index_checks and all(index_checks.values()) and
                         compute_expected_source_dtype_wemm(inv) == expected_dtype)}


def http_rejection_recovery(port, backend, baseline_vector, overflow_input, dimensions=None):
    rows = []
    if backend == 'gemma':
        probes = [
            ('overlong-text', {'input': overflow_input}, 400),
            ('invalid-dimensions', {'input': 'hello world', 'dimensions': 999}, 400),
            ('malformed-json', None, 400),
        ]
        valid_body = {'input': 'hello world', 'model': 'embeddinggemma-2', 'encoding_format': 'float'}
    else:
        # T24 raised the WeMM context limit to 32768 tokens, so a short string is
        # no longer overlong here; use deterministic request-shape rejections.
        probes = [
            ('missing-input', {}, 400),
            ('invalid-dimensions', {'input': 'hello world', 'dimensions': 999}, 400),
            ('malformed-json', None, 400),
        ]
        valid_body = {'input': 'hello world', 'encoding_format': 'float'}
    for name, body, expected_status in probes:
        raw_body = '{not-json' if body is None else json.dumps(body, ensure_ascii=False)
        status, raw, elapsed = http_request(port, 'POST', '/v1/embeddings', raw_body)
        rows.append({'probe': name, 'expected_status': expected_status, 'actual_status': status,
                     'actual_body_excerpt': raw[:400], 'elapsed_ms': elapsed,
                     'result': 'PASS' if status == expected_status else 'FAIL'})
    valid = request_embedding(port, 'hello world', dimensions)
    vec = valid['vector']
    max_diff = max((abs(x - y) for x, y in zip(vec, baseline_vector)), default=-1.0) if vec and baseline_vector else -1.0
    identical = bool(vec) and vec == baseline_vector
    return {'probes': rows, 'after_rejections_valid_status': valid['status'],
            'after_rejections_valid_max_abs_diff_vs_baseline': max_diff,
            'after_rejections_valid_vector_identical': identical,
            'pass': all(r['result'] == 'PASS' for r in rows) and valid['status'] == 200 and identical}


def run_source(exe, spec, inv, cache_root, home, tmpdir, out_dir, prefix, reference):
    backend = spec['backend']
    slug = spec['slug']
    base = '%s.%s' % (prefix, slug)
    record = {'slug': slug, 'label': spec['label'], 'backend': backend, 'origin': spec['origin'],
              'input': {'path': spec['path'], 'expected_source_dtype': spec['expected_source_dtype'],
                        'independent_inventory_file': base + '.independent-inventory.json',
                        'bytes': inv['bytes'], 'sha256': inv['sha256'],
                        'tensor_count': inv['tensor_count'], 'tensor_type_counts': inv['tensor_type_counts'],
                        'embedding_table_type': inv['embedding_table_type'],
                        'has_dynamic_imatrix_recipe': inv['has_dynamic_imatrix_recipe']},
              'reference': {'kind': spec['reference_kind'], 'path': spec.get('reference_dir') or spec.get('reference_path'),
                            'threshold': spec['threshold']}}
    (Path(out_dir) / (base + '.independent-inventory.json')).write_text(json.dumps({
        'source': {k: v for k, v in inv.items() if k not in ('kv_offsets',)},
    }, indent=1))

    artifacts = {}
    cold = Service(exe, spec['path'], cache_root, home, tmpdir, Path(out_dir) / (base + '.cold.log'))
    cold_run = cold.wait_ready(420.0 if backend == 'gemma' else 240.0)
    cold_log = cold.log()
    record['cold'] = {'ready': cold_run['ready'], 'ready_ms': cold_run['ready_ms'],
                      'loading_samples': cold_run['loading_samples'], 'last_health': cold_run['last_health'],
                      'peak_rss_kib_during_ready': cold_run['peak_rss_kib_during_ready'],
                      'peak_footprint_kib_during_ready': cold_run['peak_footprint_kib_during_ready'],
                      'memory_source': cold_run['memory_source'], 'pid': cold_run['pid']}
    if cold_run['ready']:
        props = read_props(cold.port, out_dir, base + '.cold', backend, spec, inv)
        record['cold']['props'] = {k: v for k, v in props.items() if k not in ('props_raw', 'models_raw')}
        if backend == 'gemma':
            vectors = verify_gemma_vectors(cold.port, spec['reference_dir'], spec['threshold'], slug + '/cold')
            artifacts = verify_gemma_artifacts(out_dir, base, cold_log, spec, inv)
        else:
            vectors = verify_wemm_vectors(cold.port, reference, spec['expected_source_dtype'],
                                          props['fields'].get('weight_source_sha256', ''), spec['threshold'])
            artifacts = verify_wemm_artifacts(out_dir, base, cold_log, cache_root, spec, inv)
        record['cold']['vectors'] = vectors
        record['artifacts'] = artifacts
        baseline_vector = list(vectors['first_vector'])
    else:
        baseline_vector = []
        record['cold']['log_tail'] = cold_log[-3000:]
    stop_cold = cold.stop()
    record['cold']['exit'] = stop_cold

    warm = Service(exe, spec['path'], cache_root, home, tmpdir, Path(out_dir) / (base + '.warm.log'))
    warm_run = warm.wait_ready(240.0 if backend == 'gemma' else 120.0)
    warm_log = warm.log()
    record['warm'] = {'ready': warm_run['ready'], 'ready_ms': warm_run['ready_ms'],
                      'loading_samples': warm_run['loading_samples'], 'last_health': warm_run['last_health'],
                      'pid': warm_run['pid']}
    if warm_run['ready'] and cold_run['ready']:
        warm_props = read_props(warm.port, out_dir, base + '.warm', backend, spec, inv)
        record['warm']['props'] = {k: v for k, v in warm_props.items() if k not in ('props_raw', 'models_raw')}
        if backend == 'gemma':
            warm_vectors = verify_gemma_vectors(warm.port, spec['reference_dir'], spec['threshold'], slug + '/warm')
            cache_line = find_log_line(warm_log, 'coreml cache decision=')
            conv_line = find_log_line(warm_log, 'gemma gguf conversion decision=')
            record['warm']['cache_checks'] = {
                'hit_load': 'decision=hit' in cache_line and 'action=load' in cache_line and 'compile_calls=0' in cache_line,
                'conversion_cache_hit': 'decision=cache-hit' in conv_line and 'calls=0' in conv_line,
                'same_cache_key': field(cache_line, 'key') == artifacts['cache_key'],
            }
        else:
            warm_vectors = verify_wemm_vectors(warm.port, reference, spec['expected_source_dtype'],
                                               warm_props['fields'].get('weight_source_sha256', ''), spec['threshold'])
            prepared = find_log_line(warm_log, 'wemm ANE trunk prepared:')
            record['warm']['cache_checks'] = {
                'hit': field(prepared, 'cache_hit') == 'true' and field(prepared, 'cache_status') == 'hit',
                'same_cache_key': field(prepared, 'cache_key') == artifacts['cache_key'],
                'weights_hash_ms_zero': field(prepared, 'weights_hash_ms') in ('0.0', '0.000'),
            }
        cold_vectors = record['cold']['vectors'].get('vectors', {})
        warm_vectors_map = warm_vectors.get('vectors', {})
        diffs = []
        for key, value in cold_vectors.items():
            other = warm_vectors_map.get(key)
            if other is not None and len(other) == len(value):
                diffs.append(max((abs(x - y) for x, y in zip(value, other)), default=0.0))
            else:
                diffs.append(1.0)
        record['warm']['vectors'] = warm_vectors
        record['cold_warm_max_abs_diff'] = max(diffs) if diffs else None
        record['cold_warm_vectors_identical'] = (not diffs) or max(diffs) == 0.0
        if isinstance(artifacts.get('manifest_path'), str) and artifacts.get('manifest_path'):
            record['manifest_bytes_unchanged_after_warm'] = (sha256_file(artifacts['manifest_path']) == artifacts.get('manifest_sha256'))
        else:
            record['manifest_bytes_unchanged_after_warm'] = False
        # representative single-stream warm workload + memory + external IOReg attribution
        sample_input = reference['cases'][0]['input'] if backend == 'wemm' else json.loads(
            (Path(spec['reference_dir']) / 'cases.json').read_text())['cases'][0]['input']
        workload = run_workload(warm.port, warm_run['pid'], backend, sample_input)
        (Path(out_dir) / (base + '.ane-ioreg-during.txt')).write_text(workload['ane_ioreg'].pop('raw_output'))
        record['warm']['workload'] = workload
        if backend == 'gemma':
            overflow_input = json.loads((Path(spec['reference_dir']) / 'cases.json').read_text()).get('overflow', {}).get('input', 'a' * 400)
        else:
            overflow_input = 'a' * 400
        recovery = http_rejection_recovery(warm.port, backend, warm_vectors['first_vector'], overflow_input,
                                           None if backend == 'gemma' else 64)
        (Path(out_dir) / (base + '.http-recovery.json')).write_text(json.dumps(recovery, indent=1))
        record['warm']['http_rejection_recovery'] = recovery
        # re-hash cache metadata after workload/recovery
        if backend == 'gemma':
            record['cache_bytes_unchanged'] = (sha256_file(artifacts['manifest_path']) == artifacts.get('manifest_sha256') and
                                               sha256_file(artifacts['report_path']) == artifacts.get('report_sha256'))
        else:
            record['cache_bytes_unchanged'] = (sha256_file(artifacts['manifest_path']) == artifacts.get('manifest_sha256') and
                                               sha256_file(artifacts['index_path']) == artifacts.get('index_sha256'))
    else:
        if not warm_run['ready']:
            record['warm']['log_tail'] = warm_log[-3000:]
        if not cold_run['ready']:
            record['warm']['skipped_due_to_cold_failure'] = True
    stop_warm = warm.stop()
    record['warm']['exit'] = stop_warm
    record['pass'] = bool(cold_run['ready'] and warm_run['ready'] and
                          record['cold'].get('props', {}).get('pass') and record['warm'].get('props', {}).get('pass') and
                          record['cold'].get('vectors', {}).get('summary', {}).get('all_pass') and
                          record['cold'].get('vectors', {}).get('summary', {}).get('native_all_pass', True) and
                          record['warm'].get('vectors', {}).get('summary', {}).get('all_pass') and
                          record['warm'].get('vectors', {}).get('summary', {}).get('native_all_pass', True) and
                          artifacts.get('pass') and all(record['warm'].get('cache_checks', {}).values()) and
                          record.get('cache_bytes_unchanged') and record.get('manifest_bytes_unchanged_after_warm') and
                          record.get('cold_warm_vectors_identical') and
                          record['warm'].get('workload', {}).get('all_http_200') and
                          record['warm'].get('workload', {}).get('ane_ioreg', {}).get('pid_attribution') and
                          record['warm'].get('http_rejection_recovery', {}).get('pass'))
    return record

# --- PART3 ---
K_BLOCK_BYTES = gi.K_BLOCK_BYTES
IQ4_BLOCK_BYTES = gi.IQ4_BLOCK_BYTES
K_SCALE_LAYOUT = {10: (80, 82), 11: (108, -1), 12: (0, 2), 13: (0, 2), 14: (208, -1)}


def parse_layout(path):
    return gi.parse_gguf(path, compute_scales=False)


def tensor_map(layout):
    return {t['name']: t for t in layout['tensors']}


def replace_bytes(header, old, new):
    if len(old) != len(new):
        raise ValueError('replacement length mismatch')
    pos = header.find(old)
    if pos < 0:
        raise ValueError('bytes not found for derived mutation: %r' % old)
    header[pos:pos + len(old)] = new


def replace_kv_string(header, layout, key, replacement):
    meta = layout['kv_offsets'][key]
    start = meta['value_offset']
    length = struct.unpack_from('<Q', header, start)[0]
    data_start = start + 8
    if meta['type'] != 8 or length != len(replacement):
        raise ValueError('kv string replacement length mismatch for ' + key)
    header[data_start:data_start + length] = replacement


def write_derived(source_path, layout, out_path, header_mutate, payload_writes=(), new_size=None):
    with open(source_path, 'rb') as handle:
        header = bytearray(handle.read(layout['data_start']))
    header_mutate(header, layout)
    with open(out_path, 'wb') as handle:
        handle.write(header)
        handle.truncate(os.path.getsize(source_path))
    if payload_writes:
        with open(out_path, 'r+b') as handle:
            for offset, data in payload_writes:
                handle.seek(offset)
                handle.write(data)
    if new_size is not None:
        os.truncate(out_path, new_size)
    return str(out_path)


def run_cli_reject(exe, path, cache_root, home, tmpdir, out_dir, prefix, slug, name, needles, expected, mutation):
    try:
        proc = subprocess.run([str(exe), '--pack-only', '-m', str(path), '--cache-dir', str(cache_root)],
                              capture_output=True, text=True, env=child_env(home, tmpdir), timeout=180)
        rc = proc.returncode
        log = proc.stdout + proc.stderr
    except subprocess.TimeoutExpired as exc:
        rc = None
        log = ((exc.stdout or '') + (exc.stderr or '')) if isinstance(exc.stdout, str) else str(exc.stdout or '')
    log_name = '%s.%s.reject-%s.log' % (prefix, slug, name)
    (Path(out_dir) / log_name).write_text(log, encoding='utf-8')
    ok = rc == 1 and all(needle in log for needle in needles)
    return {'backend': 'gemma' if slug.startswith('gemma_') else 'wemm', 'slug': slug, 'scenario': name,
            'input': mutation, 'expected': expected, 'expected_diagnostics': needles,
            'actual_exit_code': rc, 'actual_diagnostics_excerpt': log.strip()[-1200:],
            'log_file': log_name, 'result': 'PASS' if ok else 'FAIL'}


def run_derived_reject(exe, source_path, layout, cache_root, scratch, home, tmpdir, out_dir, prefix, slug,
                       name, mutate, needles, expected, mutation, payload_writes=(), new_size=None,
                       remove=True):
    path = Path(scratch) / ('%s-%s.gguf' % (slug, name))
    write_derived(source_path, layout, path, mutate, payload_writes=payload_writes, new_size=new_size)
    row = run_cli_reject(exe, path, cache_root, home, tmpdir, out_dir, prefix, slug, name, needles, expected, mutation)
    if remove:
        try:
            path.unlink()
        except OSError:
            pass
    return row


def find_last_tensor(layout):
    size = os.path.getsize(layout['path'])
    candidates = [t for t in layout['tensors'] if t['absolute_offset'] + t['byte_size'] == size]
    return candidates[-1] if candidates else None


def gemma_generic_rejections(exe, spec, layout, cache_root, scratch, home, tmpdir, out_dir, prefix):
    source = spec['path']
    size = os.path.getsize(source)
    tm = tensor_map(layout)
    rows = []

    def derive(name, mutate, needles, expected, mutation, payload_writes=()):
        return run_derived_reject(exe, source, layout, cache_root, scratch, home, tmpdir, out_dir, prefix,
                                  spec['slug'], name, mutate, needles, expected, mutation, payload_writes)

    rows.append(derive('missing-tensor',
        lambda h, l: replace_bytes(h, b'blk.0.proj.weight', b'blk.0.pr0j.weight'),
        ['blk.0.proj.weight', 'language_model.layers.0.ple_block.per_layer_projection.weight', 'missing tensor'],
        'missing tensor named with GGUF name and canonical slot; exit 1',
        'rename blk.0.proj.weight -> blk.0.pr0j.weight'))
    rows.append(derive('wrong-shape',
        lambda h, l: struct.pack_into('<Q', h, tm['blk.0.ffn_down.weight']['dims_offset'], 1024),
        ['blk.0.ffn_down.weight', '[1024, 512]', '[2048, 512]', 'expected'],
        'wrong tensor shape named with actual [1024, 512] and expected [2048, 512]; exit 1',
        'blk.0.ffn_down.weight ne[0] 2048 -> 1024'))
    rows.append(derive('unsupported-type-q4-0',
        lambda h, l: struct.pack_into('<I', h, tm['blk.0.attn_v.weight']['type_offset'], 2),
        ['blk.0.attn_v.weight', 'Q4_0', 'code 2', 'unsupported ggml type', 'IQ4_NL', 'IQ4_XS'],
        'unsupported graph tensor type Q4_0 explicitly rejected naming tensor/type/code/support set; exit 1',
        'blk.0.attn_v.weight type -> Q4_0(2)'))
    rows.append(derive('unsupported-q8-1',
        lambda h, l: struct.pack_into('<I', h, tm['blk.0.attn_k.weight']['type_offset'], 9),
        ['blk.0.attn_k.weight', 'Q8_1', 'code 9', 'F32, F16, BF16, Q8_0 and K-quant Q2_K, Q3_K, Q4_K, Q5_K, Q6_K', 'IQ4_NL', 'IQ4_XS'],
        'unsupported quantized type Q8_1 explicitly rejected naming tensor/code/support set; exit 1',
        'blk.0.attn_k.weight type -> Q8_1(9)'))
    rows.append(derive('unsupported-iq2-xxs',
        lambda h, l: struct.pack_into('<I', h, tm['blk.0.attn_k.weight']['type_offset'], 16),
        ['blk.0.attn_k.weight', 'IQ2_XXS', 'code 16', 'unsupported ggml type'],
        'unsupported low-bit type IQ2_XXS explicitly rejected naming tensor/type/code (unknown type does not degrade); exit 1',
        'blk.0.attn_k.weight type -> IQ2_XXS(16)'))
    rows.append(derive('misaligned-offset',
        lambda h, l: struct.pack_into('<Q', h, tm['blk.0.attn_k.weight']['offset_offset'], tm['blk.0.attn_k.weight']['offset'] + 1),
        ['blk.0.attn_k.weight', 'not aligned to 32 bytes'],
        'misaligned tensor data offset named with tensor and alignment rule; exit 1',
        'blk.0.attn_k.weight data offset + 1'))
    rows.append(derive('out-of-bounds-offset',
        lambda h, l: struct.pack_into('<Q', h, tm['blk.0.attn_k.weight']['offset_offset'], (size // 32 + 16) * 32),
        ['blk.0.attn_k.weight', 'out of bounds'],
        'out-of-bounds tensor data offset named with tensor and file size; exit 1',
        'blk.0.attn_k.weight offset beyond file size'))
    rows.append(derive('architecture-mismatch',
        lambda h, l: replace_kv_string(h, l, 'general.architecture', b'gemma-embeddingX'),
        ['general.architecture', 'gemma-embeddingX', 'gemma-embedding2'],
        'architecture metadata mismatch named with actual and expected architecture; exit 1',
        'general.architecture gemma-embedding2 -> gemma-embeddingX'))
    rows.append(derive('duplicate-tensor-name',
        lambda h, l: replace_bytes(h, b'blk.0.attn_k.weight', b'blk.0.attn_q.weight'),
        ['duplicate GGUF tensor name', 'blk.0.attn_q.weight'],
        'duplicate GGUF tensor name rejected naming the tensor; exit 1',
        'rename blk.0.attn_k.weight -> blk.0.attn_q.weight'))
    truncated = Path(scratch) / (spec['slug'] + '-truncated-header.gguf')
    with open(source, 'rb') as handle:
        truncated.write_bytes(handle.read(32))
    rows.append(run_cli_reject(exe, truncated, cache_root, home, tmpdir, out_dir, prefix, spec['slug'],
                               'truncated-header', ['unexpected end of file', 'GGUF'],
                               'truncated GGUF header rejected; exit 1', 'first 32 bytes only'))
    truncated.unlink()
    plain = Path(scratch) / (spec['slug'] + '-not-gguf.bin')
    plain.write_text('this is not a gguf file\n')
    rows.append(run_cli_reject(exe, plain, cache_root, home, tmpdir, out_dir, prefix, spec['slug'],
                               'non-gguf', ['not a GGUF file', 'bad magic'],
                               'non-GGUF file rejected with bad magic; exit 1', 'plain text file'))
    plain.unlink()
    return rows


def gemma_type_rejections(exe, spec, layout, cache_root, scratch, home, tmpdir, out_dir, prefix):
    source = spec['path']
    tm = tensor_map(layout)
    size = os.path.getsize(source)
    rows = []

    def derive(name, mutate, needles, expected, mutation, payload_writes=(), new_size=None):
        return run_derived_reject(exe, source, layout, cache_root, scratch, home, tmpdir, out_dir, prefix,
                                  spec['slug'], name, mutate, needles, expected, mutation, payload_writes, new_size)

    if spec['slug'] == 'gemma_f32':
        target = tm['output_norm.weight']
        rows.append(derive('nonfinite-f32-graph-weight',
            lambda h, l: None,
            ['language_model.norm.weight', 'non-finite'],
            'non-finite FP32 graph weight (NaN) rejected naming canonical tensor; exit 1',
            'sparse derived copy with output_norm.weight first FP32 value bits 0x7fc00000 (NaN)',
            payload_writes=[(target['absolute_offset'], struct.pack('<I', 0x7fc00000))]))
        return rows
    if spec['slug'] == 'gemma_q8_0':
        name = 'blk.0.attn_q.weight'
        target = tm[name]
        rows.append(derive('q8-block-alignment',
            lambda h, l: struct.pack_into('<Q', h, target['dims_offset'], 500),
            [name, 'Q8_0 block alignment', 'ne[0]=500', 'multiple of 32'],
            'Q8_0 block alignment violation named with tensor and ne[0]; exit 1',
            name + ' ne[0] -> 500 (not multiple of 32)'))
        rows.append(derive('q8-nonfinite-scale',
            lambda h, l: None,
            [name, 'non-finite Q8_0 scale', 'raw fp16 0x7c00', 'block 0'],
            'non-finite Q8_0 FP16 scale (+inf) rejected naming tensor and block 0; exit 1',
            'sparse derived copy with block-0 scale float16 bits 0x7c00 (+inf)',
            payload_writes=[(target['absolute_offset'], b'\x00\x7c')]))
    elif spec['slug'] == 'gemma_ud_iq4_k_xl':
        for type_code, type_name, label in ((20, 'IQ4_NL', 'iq4_nl'), (23, 'IQ4_XS', 'iq4_xs')):
            matches = [t for t in layout['tensors'] if t['ggml_type'] == type_code]
            if not matches:
                continue
            target = matches[0]
            name = target['name']
            block_elements = gi.BLOCK_ELEMENTS[type_code]
            block_bytes = gi.BLOCK_BYTES[type_code]
            bad_ne0 = 31 if type_code == 20 else 255
            rows.append(derive(label + '-block-alignment',
                lambda h, l, target=target, bad_ne0=bad_ne0: struct.pack_into('<Q', h, target['dims_offset'], bad_ne0),
                [name, type_name, 'block alignment', 'ne[0]=%d' % bad_ne0, 'multiple of %d' % block_elements],
                '%s block alignment violation named with tensor, type and ne[0]; exit 1' % type_name,
                '%s ne[0] -> %d (not multiple of %d)' % (name, bad_ne0, block_elements)))
            rows.append(derive(label + '-nonfinite-d',
                lambda h, l: None,
                [name, type_name, 'non-finite %s scale d' % type_name, 'raw fp16 0x7c00', 'block 0'],
                '%s non-finite FP16 d scale (+inf) rejected naming tensor, type, field and block 0; exit 1' % type_name,
                'sparse derived copy with %s block-0 d bits 0x7c00 (+inf)' % name,
                payload_writes=[(target['absolute_offset'], b'\x00\x7c')]))
            rows.append(derive(label + '-nan-d-block1',
                lambda h, l: None,
                [name, type_name, 'non-finite %s scale d' % type_name, 'raw fp16 0x7e01', 'block 1'],
                '%s non-finite FP16 d scale (NaN) in block 1 rejected naming tensor, type, field and block 1; exit 1' % type_name,
                'sparse derived copy with %s block-1 d bits 0x7e01 (NaN)' % name,
                payload_writes=[(target['absolute_offset'] + block_bytes, b'\x01\x7e')]))
    else:
        matches = [t for t in layout['tensors'] if gguf_is_k(t['ggml_type'])]
        if not matches:
            return rows
        preferred = tm.get('blk.0.attn_q.weight')
        target = preferred if preferred is not None and gguf_is_k(preferred['ggml_type']) else matches[0]
        name = target['name']
        type_code = target['ggml_type']
        type_name = target['type_name']
        block_bytes = gi.BLOCK_BYTES[type_code]
        d_offset, dmin_offset = K_SCALE_LAYOUT[type_code]
        rows.append(derive('k-super-block-alignment',
            lambda h, l, target=target: struct.pack_into('<Q', h, target['dims_offset'], 128),
            [name, type_name, 'super-block alignment', 'ne[0]=128', 'multiple of 256'],
            '%s super-block alignment violation named with tensor, type and ne[0]; exit 1' % type_name,
            '%s ne[0] -> 128 (not multiple of 256)' % name))
        rows.append(derive('k-nonfinite-d',
            lambda h, l: None,
            [name, type_name, 'non-finite %s scale d' % type_name, 'raw fp16 0x7c00', 'block 0'],
            '%s non-finite FP16 d super-scale (+inf) rejected naming tensor, type, field and block 0; exit 1' % type_name,
            'sparse derived copy with %s block-0 d bytes 0x7c00 (+inf)' % name,
            payload_writes=[(target['absolute_offset'] + d_offset, b'\x00\x7c')]))
        if dmin_offset >= 0:
            rows.append(derive('k-nonfinite-dmin',
                lambda h, l: None,
                [name, type_name, 'non-finite %s scale dmin' % type_name, 'raw fp16 0x7e01', 'block 1'],
                '%s non-finite FP16 dmin super-scale (NaN) rejected naming tensor, type, field and block 1; exit 1' % type_name,
                'sparse derived copy with %s block-1 dmin bytes 0x7e01 (NaN)' % name,
                payload_writes=[(target['absolute_offset'] + block_bytes + dmin_offset, b'\x01\x7e')]))
    last = find_last_tensor(layout)
    if last is not None:
        rows.append(derive('truncated-final-block',
            lambda h, l: None,
            [last['name'], 'exceeds file size'],
            'tensor whose final block byte is truncated rejected with file bounds diagnostic; exit 1',
            'sparse derived copy truncated to %d bytes (final tensor %s)' % (size - 1, last['name']),
            new_size=size - 1))
    return rows


def gguf_is_k(code):
    return code in K_BLOCK_BYTES


def wemm_rejections(exe, specs, layouts, references, cache_root, scratch, home, tmpdir, out_dir, prefix):
    rows = []
    base_spec = specs['w-q6']
    source = base_spec['path']
    layout = layouts['w-q6']
    tm = tensor_map(layout)
    size = os.path.getsize(source)

    def derive(slug, layout_obj, source_obj, name, mutate, needles, expected, mutation, payload_writes=(), new_size=None):
        return run_derived_reject(exe, source_obj, layout_obj, cache_root, scratch, home, tmpdir, out_dir, prefix,
                                  slug, name, mutate, needles, expected, mutation, payload_writes, new_size)

    rows.append(run_cli_reject(exe, Path(scratch) / 'does-not-exist.gguf', cache_root, home, tmpdir, out_dir, prefix,
                               base_spec['slug'], 'nonexistent', ['cannot open', 'does-not-exist.gguf'],
                               'missing GGUF path rejected naming the path; exit 1', 'nonexistent path'))
    plain = Path(scratch) / 'wemm-not-gguf.gguf'
    plain.write_text('this is not a gguf file\n')
    rows.append(run_cli_reject(exe, plain, cache_root, home, tmpdir, out_dir, prefix, base_spec['slug'],
                               'non-gguf-text', ['not a GGUF', 'bad magic'],
                               'non-GGUF file rejected with format diagnostic; exit 1', 'plain text file'))
    plain.unlink()
    trunc = Path(scratch) / 'wemm-truncated-header.gguf'
    trunc.write_bytes(b'GGUF\x03\x00\x00')
    rows.append(run_cli_reject(exe, trunc, cache_root, home, tmpdir, out_dir, prefix, base_spec['slug'],
                               'truncated-header', ['unexpected end of file', 'GGUF'],
                               'truncated GGUF header rejected; exit 1', '7-byte GGUF prefix'))
    trunc.unlink()
    rows.append(derive(base_spec['slug'], layout, source, 'bad-magic',
        lambda h, l: h.__setitem__(0, ord('X')), ['not a GGUF', 'bad magic'],
        'bad GGUF magic rejected; exit 1', 'magic GGUF -> XGUF'))
    rows.append(derive(base_spec['slug'], layout, source, 'wrong-architecture',
        lambda h, l: replace_kv_string(h, l, 'general.architecture', b'qwen36'),
        ['qwen36', 'architecture'], 'non-WeMM qwen35 architecture rejected; exit 1', 'general.architecture qwen35 -> qwen36'))
    rows.append(derive(base_spec['slug'], layout, source, 'missing-wemm-key',
        lambda h, l: h.__setitem__(h.find(b'wemm.embedding_token_id'), ord('x')),
        ['wemm.embedding_token_id', 'missing'], 'missing wemm.embedding_token_id rejected; exit 1',
        'rename wemm.embedding_token_id -> xemm.embedding_token_id'))
    last_name = layout['tensors'][-1]['name']
    rows.append(derive(base_spec['slug'], layout, source, 'missing-tensor',
        lambda h, l: struct.pack_into('<Q', h, 8, len(l['tensors']) - 1),
        [last_name, 'missing tensor'], 'WeMM GGUF missing tensor rejected naming the tensor; exit 1',
        'tensor_count %d -> %d (drops %s)' % (len(layout['tensors']), len(layout['tensors']) - 1, last_name)))
    rows.append(derive(base_spec['slug'], layout, source, 'wrong-shape',
        lambda h, l: struct.pack_into('<Q', h, tm['blk.0.ffn_down.weight']['dims_offset'],
                                      tm['blk.0.ffn_down.weight']['dims'][0] // 2),
        ['blk.0.ffn_down.weight', 'has shape', 'expected'], 'wrong tensor shape rejected naming tensor, actual and expected; exit 1',
        'blk.0.ffn_down.weight ne[0] halved'))
    extra_path = Path(scratch) / (base_spec['slug'] + '-extra-non-text.gguf')
    with open(source, 'rb') as handle:
        header = bytearray(handle.read(layout['data_start']))
    prefix_arr = bytearray(header[:layout['info_end']])
    struct.pack_into('<Q', prefix_arr, 8, len(layout['tensors']) + 1)
    extra_name = b'model.visual.blocks.0.attn.qkv.weight'
    prefix_arr += struct.pack('<Q', len(extra_name)) + extra_name + struct.pack('<I', 2) + struct.pack('<QQ', 16, 16) + struct.pack('<I', 30)
    max_end = max(t['offset'] + t['byte_size'] for t in layout['tensors'])
    extra_offset = (max_end + 31) // 32 * 32
    prefix_arr += struct.pack('<Q', extra_offset)
    while len(prefix_arr) % 32:
        prefix_arr.append(0)
    with open(extra_path, 'wb') as handle:
        handle.write(prefix_arr)
        handle.truncate(len(prefix_arr) + extra_offset + 16 * 16 * 2)
    rows.append(run_cli_reject(exe, extra_path, cache_root, home, tmpdir, out_dir, prefix, base_spec['slug'],
                               'extra-non-text-tensor', [extra_name.decode(), 'non-text', 'text-trunk'],
                               'extra vision/media tensor rejected naming tensor and text-trunk scope; exit 1',
                               'append extra BF16 tensor model.visual.blocks.0.attn.qkv.weight'))
    extra_path.unlink()
    rows.append(derive(base_spec['slug'], layout, source, 'duplicate-tensor-name',
        lambda h, l: replace_bytes(h, b'blk.3.attn_k.weight', b'blk.3.attn_q.weight'),
        ['duplicate GGUF tensor name', 'blk.3.attn_q.weight'],
        'duplicate GGUF tensor name rejected naming the tensor; exit 1',
        'rename blk.3.attn_k.weight -> blk.3.attn_q.weight'))
    rows.append(derive(base_spec['slug'], layout, source, 'misaligned-offset',
        lambda h, l: struct.pack_into('<Q', h, tm['blk.0.ffn_down.weight']['offset_offset'], tm['blk.0.ffn_down.weight']['offset'] + 1),
        ['blk.0.ffn_down.weight', 'not aligned to 32 bytes'],
        'misaligned tensor data offset rejected naming tensor and alignment; exit 1',
        'blk.0.ffn_down.weight data offset + 1'))
    rows.append(derive(base_spec['slug'], layout, source, 'out-of-bounds-offset',
        lambda h, l: struct.pack_into('<Q', h, tm['blk.0.ffn_down.weight']['offset_offset'], (size // 32 + 16) * 32),
        ['blk.0.ffn_down.weight', 'out of bounds'],
        'out-of-bounds tensor data offset rejected naming tensor and file size; exit 1',
        'blk.0.ffn_down.weight offset beyond file size'))
    rows.append(derive(base_spec['slug'], layout, source, 'unsupported-type-q4-0',
        lambda h, l: struct.pack_into('<I', h, tm['blk.0.ssm_dt.bias']['type_offset'], 2),
        ['blk.0.ssm_dt.bias', 'Q4_0', 'code 2', 'unsupported ggml type'],
        'unsupported type Q4_0 rejected naming tensor/type/code; exit 1',
        'blk.0.ssm_dt.bias type F32 -> Q4_0(2)'))
    # shared-decoder IQ4_NL/IQ4_XS are not accepted by the WeMM text-pack importer
    for type_code, type_name, label in ((20, 'IQ4_NL', 'iq4_nl'), (23, 'IQ4_XS', 'iq4_xs')):
        target = tm['blk.0.ssm_beta.weight']
        elements = target['elements']
        if target['dims'][0] % gi.BLOCK_ELEMENTS[type_code] != 0:
            continue
        payload_len = elements // gi.BLOCK_ELEMENTS[type_code] * gi.BLOCK_BYTES[type_code]
        rows.append(derive(base_spec['slug'], layout, source, 'unsupported-%s-weight' % label,
            lambda h, l, target=target, type_code=type_code: struct.pack_into('<I', h, target['type_offset'], type_code),
            [target['name'], type_name, 'unsupported type'],
            'WeMM 2-D weight with %s rejected naming tensor and unsupported type; exit 1' % type_name,
            '%s type -> %s(%d) with zeroed derived payload' % (target['name'], type_name, type_code),
            payload_writes=[(target['absolute_offset'], b'\x00' * payload_len)]))
    for label, target_name, type_code, type_name in (('iq4_nl', 'blk.0.ssm_norm.weight', 20, 'IQ4_NL'),
                                                      ('iq4_xs', 'blk.0.attn_norm.weight', 23, 'IQ4_XS'),
                                                      ('q8_0', 'blk.0.ssm_norm.weight', 8, 'Q8_0')):
        target = tm[target_name]
        payload_len = target['elements'] // gi.BLOCK_ELEMENTS[type_code] * gi.BLOCK_BYTES[type_code]
        rows.append(derive(base_spec['slug'], layout, source, 'aux-%s-high-precision' % label,
            lambda h, l, target=target, type_code=type_code: struct.pack_into('<I', h, target['type_offset'], type_code),
            [target_name, type_name, 'high precision'],
            'auxiliary/norm tensor with %s rejected at validation as non-high-precision naming tensor and type; exit 1' % type_name,
            '%s type -> %s(%d) with zeroed derived payload' % (target_name, type_name, type_code),
            payload_writes=[(target['absolute_offset'], b'\x00' * payload_len)]))
    # non-finite high-precision BF16 weight (generated-bf16)
    bf_spec = specs['w-bf16']
    bf_layout = layouts['w-bf16']
    bf_tm = tensor_map(bf_layout)
    bf_target = bf_tm.get('blk.0.ffn_gate.weight')
    if bf_target is not None:
        # Value-level rejection needs every other tensor payload intact (the
        # ssm_a transform runs before/around MLP decode), so use an APFS
        # copy-on-write clone of the read-only source rather than a sparse copy.
        clone_path = Path(scratch) / (bf_spec['slug'] + '-nonfinite-bf16-weight.gguf')
        clone_ok = subprocess.run(['cp', '-c', bf_spec['path'], str(clone_path)], capture_output=True, text=True).returncode == 0
        if not clone_ok:
            shutil.copyfile(bf_spec['path'], clone_path)
        os.chmod(clone_path, 0o644)
        with open(clone_path, 'r+b') as handle:
            handle.seek(bf_target['absolute_offset'])
            handle.write(b'\xc0\x7f')
        rows.append(run_cli_reject(exe, clone_path, cache_root, home, tmpdir, out_dir, prefix,
                                   bf_spec['slug'], 'nonfinite-bf16-weight',
                                   ['blk.0.ffn_gate.weight', 'non-finite'],
                                   'non-finite BF16 weight value (NaN) rejected naming tensor; exit 1',
                                   'APFS-clone derived copy with blk.0.ffn_gate.weight first BF16 value bits 0x7fc0 (NaN)'))
        clone_path.unlink()
    # per-quant-type boundary rejections on selected WeMM sources
    for slug, wanted_type in (('w-q8', 8), ('w-q2', 10), ('w-q4', 12), ('w-q5', 13), ('w-q6', 14)):
        spec = specs[slug]
        layout_obj = layouts[slug]
        tm_obj = tensor_map(layout_obj)
        matches = [t for t in layout_obj['tensors'] if t['ggml_type'] == wanted_type]
        if not matches:
            continue
        target = matches[0]
        name = target['name']
        type_name = target['type_name']
        if wanted_type == 8:
            rows.append(derive(spec['slug'], layout_obj, spec['path'], 'q8-block-alignment',
                lambda h, l, target=target: struct.pack_into('<Q', h, target['dims_offset'], 500),
                [name, 'Q8_0 block alignment', 'ne[0]=500', 'multiple of 32'],
                'WeMM Q8_0 block alignment violation named with tensor and ne[0]; exit 1',
                '%s ne[0] -> 500 (not multiple of 32)' % name))
            rows.append(derive(spec['slug'], layout_obj, spec['path'], 'q8-nonfinite-scale',
                lambda h, l: None, [name, 'non-finite Q8_0 scale', 'raw fp16 0x7c00', 'block 0'],
                'WeMM non-finite Q8_0 FP16 scale (+inf) rejected naming tensor and block 0; exit 1',
                'sparse derived copy with %s block-0 scale bits 0x7c00 (+inf)' % name,
                payload_writes=[(target['absolute_offset'], b'\x00\x7c')]))
        else:
            block_bytes = gi.BLOCK_BYTES[wanted_type]
            d_offset, dmin_offset = K_SCALE_LAYOUT[wanted_type]
            rows.append(derive(spec['slug'], layout_obj, spec['path'], 'k-super-block-alignment',
                lambda h, l, target=target: struct.pack_into('<Q', h, target['dims_offset'], 128),
                [name, type_name, 'super-block alignment', 'ne[0]=128', 'multiple of 256'],
                'WeMM %s super-block alignment violation named with tensor, type and ne[0]; exit 1' % type_name,
                '%s ne[0] -> 128 (not multiple of 256)' % name))
            rows.append(derive(spec['slug'], layout_obj, spec['path'], 'k-nonfinite-d',
                lambda h, l: None, [name, type_name, 'non-finite %s scale d' % type_name, 'raw fp16 0x7c00', 'block 0'],
                'WeMM %s non-finite FP16 d super-scale (+inf) rejected naming tensor, type, field and block 0; exit 1' % type_name,
                'sparse derived copy with %s block-0 d bytes 0x7c00 (+inf)' % name,
                payload_writes=[(target['absolute_offset'] + d_offset, b'\x00\x7c')]))
            if dmin_offset >= 0:
                rows.append(derive(spec['slug'], layout_obj, spec['path'], 'k-nonfinite-dmin',
                    lambda h, l: None, [name, type_name, 'non-finite %s scale dmin' % type_name, 'raw fp16 0x7e01', 'block 1'],
                    'WeMM %s non-finite FP16 dmin super-scale (NaN) rejected naming tensor, type, field and block 1; exit 1' % type_name,
                    'sparse derived copy with %s block-1 dmin bytes 0x7e01 (NaN)' % name,
                    payload_writes=[(target['absolute_offset'] + block_bytes + dmin_offset, b'\x01\x7e')]))
        last = find_last_tensor(layout_obj)
        if last is not None:
            rows.append(derive(spec['slug'], layout_obj, spec['path'], 'truncated-final-block',
                lambda h, l: None, [last['name'], 'exceeds file size'],
                'WeMM tensor whose final block byte is truncated rejected with file bounds diagnostic; exit 1',
                'sparse derived copy truncated to %d bytes (final tensor %s)' % (os.path.getsize(spec['path']) - 1, last['name']),
                new_size=os.path.getsize(spec['path']) - 1))
    return rows


def recovery_run(exe, spec, cache_root, home, tmpdir, out_dir, prefix, baseline_vector, dimensions):
    base = '%s.%s.recovery' % (prefix, spec['slug'])
    service = Service(exe, spec['path'], cache_root, home, tmpdir, Path(out_dir) / (base + '.log'))
    run = service.wait_ready(240.0 if spec['backend'] == 'gemma' else 120.0)
    record = {'backend': spec['backend'], 'slug': spec['slug'], 'mode': 'warm-after-rejections',
              'input': {'path': spec['path'], 'dimensions': dimensions or 'default'},
              'ready': run['ready'], 'ready_ms': run['ready_ms'], 'pid': run['pid']}
    if run['ready']:
        reply = request_embedding(service.port, 'hello world', dimensions)
        vec = reply['vector']
        max_diff = max((abs(x - y) for x, y in zip(vec, baseline_vector)), default=-1.0) if vec and baseline_vector else -1.0
        record.update({'http_status': reply['status'], 'vector_length': len(vec), 'finite': bool(vec) and all(math.isfinite(x) for x in vec),
                       'max_abs_diff_vs_initial_baseline_vector': max_diff,
                       'vector_exactly_identical_to_baseline': bool(vec) and vec == baseline_vector,
                       'expected': 'HTTP 200 and vector exactly identical to pre-rejection baseline',
                       'result': 'PASS' if reply['status'] == 200 and vec == baseline_vector else 'FAIL'})
        if spec['backend'] == 'gemma':
            line = find_log_line(service.log(), 'coreml cache decision=')
            record['cache_hit_after_rejections'] = ('decision=hit' in line and 'compile_calls=0' in line)
        else:
            line = find_log_line(service.log(), 'wemm ANE trunk prepared:')
            record['cache_hit_after_rejections'] = (field(line, 'cache_hit') == 'true' and field(line, 'cache_status') == 'hit')
        record['result'] = 'PASS' if (record['result'] == 'PASS' and record['cache_hit_after_rejections']) else 'FAIL'
    else:
        record['log_tail'] = service.log()[-2000:]
        record['result'] = 'FAIL'
    record['exit'] = service.stop()
    return record

# --- PART4 ---
def load_reference(spec):
    if spec['backend'] == 'gemma':
        ref_dir = Path(spec['reference_dir'])
        cases = json.loads((ref_dir / 'cases.json').read_text())
        mrl = json.loads((ref_dir / 'mrl_cases.json').read_text())
        info = {'kind': spec['reference_kind'], 'dir': str(ref_dir), 'cases': len(cases.get('cases', [])),
                'mrl_cases': len(mrl.get('cases', [])), 'profile': cases.get('reference', {}).get('profile', '')}
        if 'source' in cases and 'sha256' in cases['source']:
            info['source_sha256'] = cases['source']['sha256']
            info['source_dtype'] = cases['source'].get('expected_source_dtype') or cases['source'].get('source_dtype')
        if spec['reference_kind'] == 'same_source_cpu_fp32' and (ref_dir / 'manifest.json').is_file():
            manifest = json.loads((ref_dir / 'manifest.json').read_text())
            info['manifest_expected_source_dtype'] = manifest.get('expected_source_dtype')
            info['manifest_source_sha256'] = manifest.get('source', {}).get('sha256')
            counts = manifest.get('source', {}).get('tensor_type_counts')
            if isinstance(counts, dict):
                info['manifest_source_type_counts'] = {k: v for k, v in counts.items() if v}
        return info
    refs = json.loads(Path(WEMM_REFERENCE).read_text())
    return next(s for s in refs['sources'] if s['name'] == spec['wemm_name'])


def build_type_table(inventories_by_slug, specs):
    table = []
    for type_name in ['F32', 'F16', 'BF16', 'Q8_0', 'Q2_K', 'Q3_K', 'Q4_K', 'Q5_K', 'Q6_K', 'IQ4_NL', 'IQ4_XS']:
        layout = gi.TYPE_LAYOUT[type_name]
        entry = dict(layout)
        entry['type_name'] = type_name
        entry['sources'] = []
        entry['backends'] = []
        entry['tensor_count'] = 0
        entry['elements'] = 0
        entry['payload_bytes'] = 0
        entry['blocks'] = 0
        observed = {}
        for slug, inv in inventories_by_slug.items():
            stats = inv.get('type_scale_stats', {}).get(type_name)
            if not stats:
                continue
            entry['sources'].append(slug)
            backend = specs[slug]['backend']
            if backend not in entry['backends']:
                entry['backends'].append(backend)
            entry['tensor_count'] += stats.get('tensor_count', 0)
            entry['elements'] += stats.get('elements', 0)
            entry['payload_bytes'] += stats.get('payload_bytes', 0)
            entry['blocks'] += stats.get('blocks', 0)
            for field_name in ('d', 'dmin'):
                if field_name in stats:
                    dst = observed.setdefault(field_name, {'blocks': 0, 'finite_blocks': 0, 'nonfinite_blocks': 0,
                                                           'zero_blocks': 0, 'subnormal_blocks': 0, 'negative_blocks': 0,
                                                           'min': None, 'max': None, 'max_abs': 0.0})
                    src = stats[field_name]
                    for key in ('blocks', 'finite_blocks', 'nonfinite_blocks', 'zero_blocks', 'subnormal_blocks', 'negative_blocks'):
                        dst[key] += src.get(key, 0)
                    if src.get('min') is not None:
                        dst['min'] = src['min'] if dst['min'] is None else min(dst['min'], src['min'])
                    if src.get('max') is not None:
                        dst['max'] = src['max'] if dst['max'] is None else max(dst['max'], src['max'])
                    dst['max_abs'] = max(dst['max_abs'], src.get('max_abs', 0.0))
            if type_name == 'IQ4_XS' and 'scales_h' in stats:
                for field in ('scales_h', 'scales_l'):
                    dst = observed.setdefault(field, {'values': 0, 'min': None, 'max': None})
                    src = stats[field]
                    dst['values'] += src.get('values', 0)
                    if src.get('min') is not None:
                        dst['min'] = src['min'] if dst['min'] is None else min(dst['min'], src['min'])
                    if src.get('max') is not None:
                        dst['max'] = src['max'] if dst['max'] is None else max(dst['max'], src['max'])
        entry['observed_scale_fields'] = observed
        entry['all_observed_scales_finite'] = all(v.get('nonfinite_blocks', 0) == 0 for v in observed.values() if 'nonfinite_blocks' in v)
        table.append(entry)
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', required=True)
    parser.add_argument('--cache-root', required=True)
    parser.add_argument('--home-dir', required=True)
    parser.add_argument('--tmp-dir', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--prefix', default=PREFIX)
    parser.add_argument('--offline-only', action='store_true')
    parser.add_argument('--clean-cache', action='store_true')
    args = parser.parse_args()
    exe = str(Path(args.exe).resolve())
    cache_root = str(Path(args.cache_root).resolve())
    home = str(Path(args.home_dir).resolve())
    tmpdir = str(Path(args.tmp_dir).resolve())
    out_dir = str(Path(args.out_dir).resolve())
    prefix = args.prefix
    for directory in (home, tmpdir, out_dir):
        os.makedirs(directory, exist_ok=True)
    if args.clean_cache:
        allowed = '/Volumes/外挂/cache/ghostane-t53a-cache'
        if not cache_root.startswith(allowed):
            print('refusing --clean-cache outside ' + allowed, file=sys.stderr)
            return 2
        if os.path.isdir(cache_root):
            shutil.rmtree(cache_root)
    os.makedirs(cache_root, exist_ok=True)

    # Build source specs for both backends.
    gemma_specs = {s['slug']: dict(s) for s in GEMMA_SOURCES}
    wemm_manifest = json.loads(Path(WEMM_MANIFEST).read_text())
    wemm_entries = {e['name']: e for e in wemm_manifest['sources']}
    wemm_refs = {s['name']: s for s in json.loads(Path(WEMM_REFERENCE).read_text())['sources']}
    wemm_keys = {'official-q6-k': 'w-q6', 'official-q8-0': 'w-q8', 'generated-bf16': 'w-bf16',
                 'generated-f16': 'w-f16', 'generated-q2-k': 'w-q2', 'generated-q4-k-m': 'w-q4',
                 'generated-q5-k-m': 'w-q5'}
    wemm_specs = {}
    for name in WEMM_SELECTED:
        entry = wemm_entries[name]
        dtype = entry['expected_source_dtype']
        threshold = 0.999 if dtype.startswith(('f16', 'bf16', 'f32')) else 0.995
        key = wemm_keys[name]
        wemm_specs[key] = {
            'backend': 'wemm', 'slug': 'wemm_' + name.replace('-', '_'), 'label': name, 'wemm_name': name,
            'origin': entry.get('tier', 'WeMM GGUF text pack'), 'path': entry['path'],
            'expected_source_dtype': dtype, 'reference_kind': 'same_source_cpu_fp32',
            'reference_path': WEMM_REFERENCE, 'threshold': threshold,
        }
    all_specs = list(gemma_specs.values()) + [wemm_specs[k] for k in ['w-q6', 'w-q8', 'w-bf16', 'w-f16', 'w-q2', 'w-q4', 'w-q5']]
    specs_by_slug = {s['slug']: s for s in all_specs}

    # Parse independent inventories (read-only) and references before any engine process.
    inventories = {}
    references = {}
    offline_ok = True
    offline_rows = []
    for spec in all_specs:
        snap = file_snapshot(spec['path'])
        inv = gi.parse_gguf(spec['path'], compute_scales=True)
        inv['sha256'] = snap['sha256']
        inventories[spec['slug']] = inv
        if spec['backend'] == 'gemma':
            expected_dtype = compute_expected_source_dtype_gemma(inv)
            ref = load_reference(spec)
            ref_hash_ok = True
            if spec['reference_kind'] == 'same_source_cpu_fp32':
                manifest_dtype = ref.get('manifest_expected_source_dtype')
                dtype_ok = (manifest_dtype == expected_dtype) if manifest_dtype is not None else (
                    ref.get('manifest_source_type_counts') == inv['tensor_type_counts']
                    and expected_dtype.removesuffix('-gguf') in ref.get('profile', ''))
                ref_hash_ok = (ref.get('source_sha256') == inv['sha256'] and
                               dtype_ok and
                               ref.get('manifest_source_sha256') == inv['sha256'])
            else:
                ref_hash_ok = (Path(spec['reference_dir']) / 'cases.json').is_file() and (Path(spec['reference_dir']) / 'mrl_cases.json').is_file()
        else:
            expected_dtype = compute_expected_source_dtype_wemm(inv)
            ref = wemm_refs[spec['wemm_name']]
            ref_hash_ok = (ref.get('file_sha256') == inv['sha256'] and ref.get('expected_source_dtype') == expected_dtype and
                           ref.get('tensor_type_counts') == inv['tensor_type_counts'] and ref.get('tensor_count') == inv['tensor_count'])
        references[spec['slug']] = ref
        expected_ok = expected_dtype == spec['expected_source_dtype']
        row_ok = expected_ok and ref_hash_ok
        offline_ok = offline_ok and row_ok
        offline_rows.append({'slug': spec['slug'], 'backend': spec['backend'], 'tensor_count': inv['tensor_count'],
                             'tensor_type_counts': inv['tensor_type_counts'],
                             'embedding_table_type': inv['embedding_table_type'],
                             'computed_source_dtype': expected_dtype, 'expected_source_dtype': spec['expected_source_dtype'],
                             'source_dtype_match': expected_ok, 'reference_hash_match': ref_hash_ok, 'pass': row_ok})
    if args.offline_only:
        print(json.dumps({'offline_ok': offline_ok, 'rows': offline_rows}, ensure_ascii=False, indent=1))
        return 0 if offline_ok else 1

    # Binary/host identity and dependency audit.
    binary_sha = sha256_file(exe)
    otool_rc, otool_out = run_command(['otool', '-L', exe], timeout=30)
    (Path(out_dir) / (prefix + '.otool-L.txt')).write_text(otool_out)
    contains_python = 'python' in otool_out.lower()
    links_private_ane = 'AppleNeuralEngine' in otool_out
    sw_rc, sw_out = run_command(['sw_vers'], timeout=15)
    uname_rc, uname_out = run_command(['uname', '-a'], timeout=15)
    hw_capture = capture_ioreg('H11ANEIn')
    (Path(out_dir) / (prefix + '.ane-ioreg-H11ANEIn.txt')).write_text(hw_capture['output'])
    host = {'platform': platform.platform(), 'machine': platform.machine(), 'python': platform.python_version(),
            'sw_vers': sw_out.strip(), 'uname': uname_out.strip(),
            'ane_hardware_node_class': 'H11ANEIn', 'ane_hardware_node_present': bool(hw_capture['output'].strip()),
            'otool_L_contains_python': contains_python, 'otool_L_links_private_AppleNeuralEngine': links_private_ane,
            'otool_L_exit_code': otool_rc}

    snapshots_before = [file_snapshot(spec['path']) for spec in all_specs]
    write_snapshot_files(out_dir, prefix, 'before', snapshots_before)

    records = []
    records_by_slug = {}
    for spec in all_specs:
        inv = inventories[spec['slug']]
        ref = references[spec['slug']]
        print('replay %-24s %s' % (spec['slug'], spec['path']), flush=True)
        rec = run_source(exe, spec, inv, cache_root, home, tmpdir, out_dir, prefix, ref)
        records.append(rec)
        records_by_slug[spec['slug']] = rec
        print('  pass=%s cold_ready_ms=%.1f warm_ready_ms=%.1f' % (rec['pass'], rec.get('cold', {}).get('ready_ms', -1),
                                                                rec.get('warm', {}).get('ready_ms', -1)), flush=True)

    # Cross-backend CLI rejections on sparse derived copies sharing the cache root.
    scratch = Path(tmpdir) / 't53a-rejects'
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    rejections = []
    layouts = {}
    for key in ['gemma_f16', 'gemma_f32', 'gemma_q8_0', 'gemma_q2_k', 'gemma_q3_k_m', 'gemma_ud_iq4_k_xl', 'gemma_ud_q6_k_xl',
                'w-q6', 'w-bf16', 'w-q8', 'w-q2', 'w-q4', 'w-q5']:
        path = specs_by_slug[key]['path'] if key in specs_by_slug else wemm_specs[key]['path']
        layouts[key] = parse_layout(path)
        layouts[key]['path'] = path
    print('rejections gemma generic', flush=True)
    rejections.extend(gemma_generic_rejections(exe, specs_by_slug['gemma_f16'], layouts['gemma_f16'], cache_root, scratch, home, tmpdir, out_dir, prefix))
    print('rejections gemma f32 non-finite', flush=True)
    rejections.extend(gemma_type_rejections(exe, specs_by_slug['gemma_f32'], layouts['gemma_f32'], cache_root, scratch, home, tmpdir, out_dir, prefix))
    for slug in ['gemma_q8_0', 'gemma_q2_k', 'gemma_q3_k_m', 'gemma_ud_iq4_k_xl', 'gemma_ud_q6_k_xl']:
        print('rejections ' + slug, flush=True)
        rejections.extend(gemma_type_rejections(exe, specs_by_slug[slug], layouts[slug], cache_root, scratch, home, tmpdir, out_dir, prefix))
    print('rejections wemm', flush=True)
    rejections.extend(wemm_rejections(exe, wemm_specs, layouts, references, cache_root, scratch, home, tmpdir, out_dir, prefix))

    # Cross-backend recovery after rejections using same cache root.
    recovery = []
    gemma_baseline = records_by_slug['gemma_f16']['cold']['vectors']['first_vector']
    recovery.append(recovery_run(exe, specs_by_slug['gemma_f16'], cache_root, home, tmpdir, out_dir, prefix, gemma_baseline, None))
    weMM_record = records_by_slug[wemm_specs['w-q6']['slug']]
    weMM_baseline = weMM_record['cold']['vectors']['first_vector']
    recovery.append(recovery_run(exe, wemm_specs['w-q6'], cache_root, home, tmpdir, out_dir, prefix, weMM_baseline, 64))
    shutil.rmtree(scratch, ignore_errors=True)

    snapshots_after = [file_snapshot(spec['path']) for spec in all_specs]
    write_snapshot_files(out_dir, prefix, 'after', snapshots_after)
    inputs_unchanged = all(a == b for a, b in zip(snapshots_before, snapshots_after))
    for rec in records:
        rec['input']['file_state_before'] = next(s for s in snapshots_before if s['path'] == rec['input']['path'])
        rec['input']['file_state_after'] = next(s for s in snapshots_after if s['path'] == rec['input']['path'])
        rec['input']['unchanged'] = rec['input']['file_state_before'] == rec['input']['file_state_after']

    # Signature uniqueness across every source/dimension.
    signature_entries = []
    shared_weight_sources = {}
    for rec in records:
        backend = rec['backend']
        fields = rec['cold'].get('props', {}).get('fields', {})
        model = fields.get('model') or fields.get('underlying_model')
        if not model:
            continue
        weight_sha = fields.get('weight_source_sha256', '')
        shared_weight_sources.setdefault(weight_sha, []).append(rec['slug'])
        sigs = fields.get('index_signatures', {})
        dims = GEMMA_DIMS if backend == 'gemma' else WEMM_DIMS
        for dim in dims:
            if backend == 'gemma':
                preimage = expected_gemma_preimage(fields, dim)
            else:
                preimage = expected_wemm_preimage(weight_sha, dim, rec['input']['expected_source_dtype'])
            expected_sig = sha256_text(preimage)
            signature_entries.append({
                'slug': rec['slug'], 'backend': backend, 'model': model, 'dimensions': dim,
                'source_dtype': rec['input']['expected_source_dtype'], 'weight_source_sha256': weight_sha,
                'index_signature_preimage': preimage, 'expected_signature': expected_sig,
                'actual_signature': sigs.get(str(dim)), 'match': sigs.get(str(dim)) == expected_sig,
            })
    signature_values = [e['actual_signature'] for e in signature_entries]
    signature_uniqueness = {
        'total_entries': len(signature_entries), 'unique_signatures': len(set(signature_values)),
        'all_unique': len(set(signature_values)) == len(signature_entries) and len(signature_values) > 0,
        'all_match_recomputed_sha256': all(e['match'] for e in signature_entries),
        'shared_weight_source_sha256_groups': {k: v for k, v in shared_weight_sources.items() if len(v) > 1},
        'entries': signature_entries,
    }
    signature_uniqueness['pass'] = signature_uniqueness['all_unique'] and signature_uniqueness['all_match_recomputed_sha256']

    # Cache isolation across shared cache root.
    cache_entries = []
    for rec in records:
        art = rec.get('artifacts', {})
        cold_log_path = Path(out_dir) / (prefix + '.' + rec['slug'] + '.cold.log')
        cold_log = cold_log_path.read_text(errors='replace') if cold_log_path.is_file() else ''
        if rec['backend'] == 'gemma':
            cold_line = find_log_line(cold_log, 'coreml cache decision=')
            cold_miss = 'decision=miss' in cold_line and 'action=compile' in cold_line
            warm_hit = all(rec.get('warm', {}).get('cache_checks', {}).get(k, False) for k in ('hit_load', 'conversion_cache_hit', 'same_cache_key'))
        else:
            cold_line = find_log_line(cold_log, 'wemm ANE trunk prepared:')
            cold_miss = field(cold_line, 'cache_hit') == 'false' and field(cold_line, 'cache_status') == 'miss_prepared'
            warm_hit = all(rec.get('warm', {}).get('cache_checks', {}).get(k, False) for k in ('hit', 'same_cache_key', 'weights_hash_ms_zero'))
        cache_entries.append({'slug': rec['slug'], 'backend': rec['backend'], 'cache_key': art.get('cache_key'),
                              'entry_dir': art.get('entry_dir'), 'cold_miss': cold_miss, 'warm_hit_same_key': warm_hit,
                              'cache_bytes_unchanged': rec.get('cache_bytes_unchanged'),
                              'manifest_bytes_unchanged': rec.get('manifest_bytes_unchanged_after_warm')})
    cache_keys = [e['cache_key'] for e in cache_entries]
    cache_isolation = {
        'shared_cache_root': cache_root,
        'entries': cache_entries,
        'unique_cache_keys': len(set(cache_keys)),
        'total_sources': len(cache_entries),
        'all_cold_miss': all(e['cold_miss'] for e in cache_entries),
        'all_warm_hit_same_key': all(e['warm_hit_same_key'] for e in cache_entries),
        'all_cache_keys_unique': len(set(cache_keys)) == len(cache_entries) and all(cache_keys),
        'backend_cache_roots_separate': all(('/coreml/' in (e['entry_dir'] or '')) if e['backend'] == 'gemma' else ('/wemm-ane-fp16/' in (e['entry_dir'] or '')) for e in cache_entries),
        'pass': False,
    }
    cache_isolation['pass'] = bool(cache_isolation['all_cold_miss'] and cache_isolation['all_warm_hit_same_key'] and
                                    cache_isolation['all_cache_keys_unique'] and cache_isolation['backend_cache_roots_separate'] and
                                    all(e['cache_bytes_unchanged'] and e['manifest_bytes_unchanged'] for e in cache_entries))

    type_table = build_type_table(inventories, specs_by_slug)
    for entry in type_table:
        mapped = []
        for slug in entry['sources']:
            rec = records_by_slug[slug]
            fields = rec['cold'].get('props', {}).get('fields', {})
            vec_summary = rec['cold'].get('vectors', {}).get('summary', {})
            mapped.append({
                'slug': slug, 'backend': rec['backend'], 'source_dtype': rec['input']['expected_source_dtype'],
                'default_index_signature': fields.get('index_signature'),
                'index_signature_dimensions': list(GEMMA_DIMS if rec['backend'] == 'gemma' else WEMM_DIMS),
                'primary_reference_kind': rec['reference']['kind'],
                'primary_reference_min_cosine': (vec_summary.get('native_min_cosine') if rec['backend'] == 'gemma'
                                                  else vec_summary.get('min_same_source_cosine')),
                'primary_reference_max_abs_diff': (vec_summary.get('native_max_abs_diff') if rec['backend'] == 'gemma' else None),
            })
        entry['mapped_sources'] = mapped
    rejection_summary = {'total': len(rejections), 'passed': sum(1 for r in rejections if r['result'] == 'PASS'),
                         'failed': sum(1 for r in rejections if r['result'] != 'PASS'),
                         'gemma_passed': sum(1 for r in rejections if r['backend'] == 'gemma' and r['result'] == 'PASS'),
                         'gemma_total': sum(1 for r in rejections if r['backend'] == 'gemma'),
                         'wemm_passed': sum(1 for r in rejections if r['backend'] == 'wemm' and r['result'] == 'PASS'),
                         'wemm_total': sum(1 for r in rejections if r['backend'] == 'wemm'),
                         'pass': all(r['result'] == 'PASS' for r in rejections)}
    recovery_summary = {'total': len(recovery), 'passed': sum(1 for r in recovery if r['result'] == 'PASS'),
                        'pass': all(r['result'] == 'PASS' for r in recovery), 'rows': recovery}

    # Strip raw vector arrays from evidence JSON (row-level cosines/norms are retained; inventory files hold tensors).
    for rec in records:
        for phase in ('cold', 'warm'):
            v = rec.get(phase, {}).get('vectors')
            if isinstance(v, dict):
                v.pop('vectors', None)
                v.pop('first_vector', None)

    all_pass = bool(all(r['pass'] for r in records) and inputs_unchanged and signature_uniqueness['pass'] and
                    cache_isolation['pass'] and rejection_summary['pass'] and recovery_summary['pass'] and
                    not contains_python and not links_private_ane)
    evidence = {
        'format': 't53a-gguf-cross-backend-fidelity/1',
        'collector': 'tools/t53a_reference/collect_evidence.py',
        'generated_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'scope': 'EmbeddingGemma 2 Core ML/ANE + WeMM-Embedding-Omni-0.9B private ANE/CPU GGUF original fidelity and rejection replay',
        'binary': {'path': exe, 'sha256': binary_sha},
        'host': host,
        'cache_root': cache_root,
        'home_dir': home, 'tmp_dir': tmpdir,
        'sources': records,
        'offline_inventory_checks': offline_rows,
        'type_table': type_table,
        'signature_uniqueness': signature_uniqueness,
        'cache_isolation': cache_isolation,
        'rejections': rejections,
        'rejection_summary': rejection_summary,
        'recovery': recovery_summary,
        'inputs_before': snapshots_before,
        'inputs_after': snapshots_after,
        'inputs_unchanged': inputs_unchanged,
        'all_pass': all_pass,
    }
    (Path(out_dir) / (prefix + '.json')).write_text(json.dumps(evidence, ensure_ascii=False, indent=1))
    print('WROTE %s all_pass=%s sources=%d/%d rejections=%d/%d recovery=%d/%d inputs_unchanged=%s' % (
        prefix + '.json', all_pass, sum(1 for r in records if r['pass']), len(records),
        rejection_summary['passed'], rejection_summary['total'], recovery_summary['passed'], recovery_summary['total'],
        inputs_unchanged), flush=True)
    return 0 if all_pass else 1


if __name__ == '__main__':
    sys.exit(main())
