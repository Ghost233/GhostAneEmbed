#!/usr/bin/env python3
"""Collect reproducible T53b3 MLX cross-backend fidelity evidence from real engines.

External evidence tooling only: Python standard library, never part of the
engine build/runtime. Spawns the real ghost-ane-embed process serially for each
read-only MLX source of both static backends (Core ML EmbeddingGemma 2 and
private-ANE WeMM-Embedding-Omni-0.9B), drives public CLI/HTTP endpoints,
audits grouping/scales/actual profile/signatures/cache isolation against an
independent config derivation and source safetensors header, compares cold and
warm vectors against each model's own same-source CPU FP32 dequantized
reference, and replays the per-family rejection and pure unit suites.
"""
import argparse
import hashlib
import http.client
import json
import math
import os
import platform
import re
import shutil
import socket
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import verify_checks as vc

CACHE_VOL = Path('/Volumes/外挂/cache')
OFFICIAL_GEMMA_CASES_PATH = REPO / 'tools/gemma_embedding_reference/references/google-embeddinggemma-2/cases.json'

FAMILY_SPECS = [
    {
        'model': 'gemma', 'backend': 'coreml', 'family': 'affine',
        'manifest': str(CACHE_VOL / 'gemma-mlx-affine/manifest.json'),
        'reference': str(REPO / 'tools/t17_reference/references/google-embeddinggemma-2/mlx_affine_cases.json'),
        'prior_evidence': 't17-mlx-affine-import',
        'reference_generator': 'tools/t17_reference/generate_reference.py',
    },
    {
        'model': 'gemma', 'backend': 'coreml', 'family': 'mxfp',
        'manifest': str(CACHE_VOL / 'gemma-mlx-mxfp/manifest.json'),
        'reference': str(REPO / 'tools/t18a_reference/references/google-embeddinggemma-2/mlx_mxfp_cases.json'),
        'prior_evidence': 't18a-mlx-mxfp-import',
        'reference_generator': 'tools/t18a_reference/generate_reference.py',
    },
    {
        'model': 'gemma', 'backend': 'coreml', 'family': 'nvfp4',
        'manifest': str(CACHE_VOL / 'gemma-mlx-nvfp4/manifest.json'),
        'reference': str(REPO / 'tools/t18b_reference/references/google-embeddinggemma-2/mlx_nvfp4_cases.json'),
        'prior_evidence': 't18b-mlx-nvfp4-import',
        'reference_generator': 'tools/t18b_reference/generate_reference.py',
    },
    {
        'model': 'wemm', 'backend': 'private-ane', 'family': 'affine',
        'manifest': str(CACHE_VOL / 'wemm-mlx-affine/manifest.json'),
        'reference': str(REPO / 'tools/t27_reference/references/WeMM-Embedding-Omni-0.9B/mlx_affine_cases.json'),
        'prior_evidence': 't27-wemm-mlx-text-pack',
        'reference_generator': 'tools/t27_reference/generate_reference.py',
    },
    {
        'model': 'wemm', 'backend': 'private-ane', 'family': 'mxfp',
        'manifest': str(CACHE_VOL / 'wemm-mlx-mxfp/manifest.json'),
        'reference': str(REPO / 'tools/t53b1_reference/references/WeMM-Embedding-Omni-0.9B/mlx_mxfp_cases.json'),
        'prior_evidence': 't53b1-wemm-mxfp-import',
        'reference_generator': 'tools/t53b1_reference/generate_reference.py',
    },
    {
        'model': 'wemm', 'backend': 'private-ane', 'family': 'nvfp4',
        'manifest': str(CACHE_VOL / 'wemm-mlx-nvfp4/manifest.json'),
        'reference': str(REPO / 'tools/t53b2_reference/references/WeMM-Embedding-Omni-0.9B/mlx_nvfp4_cases.json'),
        'prior_evidence': 't53b2-wemm-nvfp4-import',
        'reference_generator': 'tools/t53b2_reference/generate_reference.py',
    },
]

FP16_CHECK_KEYS = ('gemma-nvfp4-mixed-overrides', 'wemm-nvfp4-mixed-overrides')
IOREG_KEYS = (
    'gemma-affine-mixed-overrides', 'gemma-mxfp-mixed-overrides', 'gemma-nvfp4-mixed-overrides',
    'wemm-affine-mixed-overrides', 'wemm-mxfp-mixed-overrides', 'wemm-nvfp4-mixed-overrides',
)
UNIFORM_AFFINE_WEMM_DIAGNOSTIC = 'wemm-affine-uniform-2bit-g64'

GEMMA_METADATA_KEYS = (
    'object', 'id', 'model', 'alias', 'underlying_model', 'context_length', 'max_context_length',
    'output_dimensions', 'mrl_dimensions', 'normalization', 'pooling', 'pooling_normalization',
    'profile', 'compute_units', 'requested_quant', 'source_dtype', 'effective_profile',
    'weight_conversion', 'weight_precision', 'activation_precision', 'weight_quantization',
    'function', 'bucket_tokens', 'allow_truncate', 'truncation_policy', 'modalities',
    'modality_towers', 'weight_source_sha256', 'weight_source_files', 'index_signature_algorithm',
    'index_signature_scheme', 'index_signature', 'index_signature_preimage', 'index_signatures',
)
WEMM_METADATA_KEYS = (
    'object', 'id', 'model', 'underlying_model', 'context_length', 'max_context_length',
    'output_dimensions', 'mrl_dimensions', 'normalization', 'pooling', 'pooling_normalization',
    'profile', 'compute_units', 'requested_quant', 'source_dtype', 'effective_profile',
    'weight_conversion', 'weight_precision', 'activation_precision', 'weight_quantization',
    'function', 'bucket_tokens', 'allow_truncate', 'truncation_policy', 'modalities',
    'modality_towers', 'weight_source_sha256', 'weight_source_files', 'index_signature_algorithm',
    'index_signature_scheme', 'index_signature', 'index_signature_preimage', 'index_signatures',
)
WEMM_WEIGHT_SOURCE_FILE_NAMES = ('config.json', 'model.safetensors', 'tokenizer.json')


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def file_stat(path):
    st = os.stat(path)
    return {'bytes': st.st_size, 'inode': st.st_ino, 'mode': oct(st.st_mode & 0o7777),
            'mtime_ns': st.st_mtime_ns, 'sha256': sha256_file(path)}


def snapshot_dir(root, reuse=None):
    root = Path(root)
    result = {}
    for path in sorted(root.iterdir()):
        if not path.is_file():
            continue
        st = os.stat(path)
        previous = (reuse or {}).get(path.name)
        if previous is not None and previous['bytes'] == st.st_size and previous['inode'] == st.st_ino and previous['mode'] == oct(st.st_mode & 0o7777) and previous['mtime_ns'] == st.st_mtime_ns:
            result[path.name] = dict(previous)
        else:
            result[path.name] = file_stat(path)
    return result


def snapshot_text(snapshot):
    lines = []
    for name in sorted(snapshot):
        item = snapshot[name]
        lines.append('%s bytes=%d inode=%d mode=%s mtime_ns=%d sha256=%s' % (
            name, item['bytes'], item['inode'], item['mode'], item['mtime_ns'], item['sha256']))
    return '\n'.join(lines) + '\n'


def free_port():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def http_request(port, method, path, body=None, timeout=180.0):
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        headers = {'Content-Type': 'application/json'} if body is not None else {}
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        raw = response.read().decode('utf-8', errors='replace')
        return response.status, raw
    finally:
        connection.close()


def engine_env(home, tmp_dir):
    env = dict(os.environ)
    for key in ('HOME', 'CFFIXED_USER_HOME', 'TMPDIR', 'GHOST_ANE_EMBED_CACHE_DIR', 'HF_HOME'):
        env.pop(key, None)
    env['HOME'] = str(home)
    env['CFFIXED_USER_HOME'] = str(home)
    env['TMPDIR'] = str(tmp_dir)
    return env


class Engine:
    def __init__(self, exe, model_dir, cache_dir, home, tmp_dir, log_path, extra_args=None):
        self.port = free_port()
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        args = [str(exe), '-m', str(model_dir), '--host', '127.0.0.1', '--port', str(self.port),
                '--cache-dir', str(cache_dir)] + list(extra_args or [])
        self.command = args
        self._handle = open(self.log_path, 'wb')
        self.proc = subprocess.Popen(args, stdout=self._handle, stderr=subprocess.STDOUT,
                                     env=engine_env(home, tmp_dir))

    def wait_ready(self, markers, timeout=900.0):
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
                deadline = time.perf_counter() + 8.0
                while time.perf_counter() < deadline:
                    text = self.log()
                    if all(marker in text for marker in markers):
                        break
                    time.sleep(0.01)
                return {'ready': True, 'exited_early': False, 'exit_code': None,
                        'ready_ms': ready_ms, 'loading_503_count': loading, 'markers_seen': all(m in self.log() for m in markers)}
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
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        try:
            self._handle.close()
        except Exception:
            pass
        return self.proc.returncode

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop()
        return False


def find_line(log, needle):
    for line in log.splitlines():
        if needle in line:
            return line.strip()
    return ''


def parse_kv(line):
    return dict(re.findall(r'([A-Za-z0-9_]+)=([^\s]+)', line))


def request_embedding(port, model, text, dimensions=None):
    payload = {'input': text, 'encoding_format': 'float'}
    if model == 'gemma':
        payload['model'] = vc.GEMMA_MODEL
    if dimensions is not None:
        payload['dimensions'] = dimensions
    status, raw = http_request(port, 'POST', '/v1/embeddings', json.dumps(payload))
    result = {'status': status, 'raw_preview': raw[:500]}
    if status != 200:
        return result
    body = json.loads(raw)
    result.update({
        'model': body.get('model'), 'dimensions': body.get('dimensions'),
        'normalization': body.get('normalization'), 'usage': body.get('usage'),
        'embedding': body['data'][0].get('embedding'),
        'requested_quant': body.get('requested_quant'), 'source_dtype': body.get('source_dtype'),
        'effective_profile': body.get('effective_profile'), 'profile': body.get('profile'),
        'weight_conversion': body.get('weight_conversion'), 'index_signature': body.get('index_signature'),
        'function': body.get('function'), 'bucket_tokens': body.get('bucket_tokens'),
    })
    return result


def select_metadata(raw):
    return {key: raw.get(key) for key in raw if key in (GEMMA_METADATA_KEYS if raw.get('model') == vc.GEMMA_MODEL else WEMM_METADATA_KEYS)}


def audit_gemma_metadata(props, models_entry, source_dtype, requested_quant, generated_files):
    generated_map = {item['path']: item for item in generated_files}
    expected_wsfiles = {name: generated_map[name]['sha256'] for name in vc.GEMMA_WEIGHT_SOURCE_FILES}
    expected_wsha = vc.aggregate_weight_source_sha256(expected_wsfiles)
    expected_sigs = vc.expected_index_signatures('gemma', expected_wsha, vc.GEMMA_DIMS, source_dtype, requested_quant)
    expected_preimage = vc.expected_index_preimage('gemma', expected_wsha, 768, source_dtype, requested_quant)
    profiles = vc.expected_profile_fields('gemma', requested_quant)
    expected = {
        'object': 'model', 'id': vc.GEMMA_MODEL, 'model': vc.GEMMA_MODEL, 'underlying_model': vc.GEMMA_MODEL,
        'context_length': 64, 'max_context_length': 64, 'output_dimensions': 768,
        'mrl_dimensions': list(vc.GEMMA_DIMS), 'normalization': vc.GEMMA_NORMALIZATION,
        'pooling': 'mean', 'pooling_normalization': 'l2', 'profile': profiles['profile'],
        'effective_profile': profiles['effective_profile'], 'compute_units': vc.GEMMA_COMPUTE_UNITS,
        'requested_quant': requested_quant, 'source_dtype': source_dtype,
        'weight_conversion': vc.expected_weight_conversion('gemma', source_dtype),
        'weight_precision': 'fp16', 'activation_precision': 'fp16', 'weight_quantization': 'none',
        'function': 'embed_64', 'bucket_tokens': 64, 'allow_truncate': False,
        'truncation_policy': 'reject-overlong', 'modalities': ['text'],
        'weight_source_sha256': expected_wsha, 'weight_source_files': expected_wsfiles,
        'index_signature_algorithm': 'sha256', 'index_signature_scheme': 'GhostAneEmbed|index-signature-v1',
        'index_signature': expected_sigs['768'], 'index_signature_preimage': expected_preimage,
        'index_signatures': expected_sigs,
    }
    checks = {}
    for key in ('object', 'id', 'model', 'underlying_model', 'context_length', 'max_context_length',
                'output_dimensions', 'mrl_dimensions', 'normalization', 'pooling', 'pooling_normalization',
                'profile', 'effective_profile', 'compute_units', 'requested_quant', 'source_dtype',
                'weight_conversion', 'weight_precision', 'activation_precision', 'weight_quantization',
                'function', 'bucket_tokens', 'allow_truncate', 'truncation_policy', 'modalities',
                'weight_source_sha256', 'weight_source_files', 'index_signature_algorithm',
                'index_signature_scheme', 'index_signature', 'index_signature_preimage', 'index_signatures'):
        checks['props.' + key] = props.get(key) == expected[key]
        checks['models.' + key] = models_entry.get(key) == expected[key]
    towers = props.get('modality_towers') if isinstance(props.get('modality_towers'), dict) else {}
    expected_towers = {'text': {'available': True, 'loaded': True, 'state': 'loaded'},
                       'vision': {'available': False, 'loaded': False, 'state': 'unavailable'},
                       'audio': {'available': False, 'loaded': False, 'state': 'unavailable'}}
    checks['props.modality_towers'] = towers == expected_towers
    checks['models.modality_towers'] = models_entry.get('modality_towers') == expected_towers
    issues = [k for k, v in checks.items() if not v]
    return {'expected': expected, 'actual': select_metadata(props), 'models_entry': select_metadata(models_entry),
            'checks': checks, 'issues': issues, 'pass': len(issues) == 0}


def audit_wemm_metadata(props, models_entry, source_snapshot, source_dtype, requested_quant):
    expected_files = {name: source_snapshot[name]['sha256'] for name in WEMM_WEIGHT_SOURCE_FILE_NAMES}
    expected_wsha = vc.aggregate_weight_source_sha256(expected_files)
    expected_sigs = vc.expected_index_signatures('wemm', expected_wsha, vc.WEMM_DIMS, source_dtype, requested_quant)
    expected_preimage = vc.expected_index_preimage('wemm', expected_wsha, 1024, source_dtype, requested_quant)
    profiles = vc.expected_profile_fields('wemm', requested_quant)
    expected = {
        'object': 'model', 'model': vc.WEMM_MODEL, 'output_dimensions': 1024,
        'mrl_dimensions': list(vc.WEMM_DIMS), 'normalization': vc.WEMM_NORMALIZATION, 'pooling': 'last',
        'pooling_normalization': 'bf16_prefix', 'profile': profiles['profile'],
        'effective_profile': profiles['effective_profile'], 'compute_units': vc.WEMM_COMPUTE_UNITS,
        'requested_quant': requested_quant, 'source_dtype': source_dtype,
        'weight_conversion': vc.expected_weight_conversion('wemm', source_dtype),
        'weight_precision': 'fp16', 'activation_precision': 'fp16', 'weight_quantization': 'none',
        'function': 'wemm_ane_24l_64', 'bucket_tokens': 64, 'allow_truncate': False,
        'truncation_policy': 'reject-overlong', 'modalities': ['text'],
        'weight_source_sha256': expected_wsha, 'weight_source_files': expected_files,
        'index_signature_algorithm': 'sha256', 'index_signature_scheme': 'GhostAneEmbed|index-signature-v1',
        'index_signature': expected_sigs['1024'], 'index_signature_preimage': expected_preimage,
        'index_signatures': expected_sigs,
    }
    checks = {}
    for key in ('object', 'model', 'output_dimensions', 'mrl_dimensions', 'normalization', 'pooling',
                'pooling_normalization', 'profile', 'effective_profile', 'compute_units', 'requested_quant',
                'source_dtype', 'weight_conversion', 'weight_precision', 'activation_precision',
                'weight_quantization', 'function', 'bucket_tokens', 'allow_truncate', 'truncation_policy',
                'modalities', 'weight_source_sha256', 'weight_source_files', 'index_signature_algorithm',
                'index_signature_scheme', 'index_signature', 'index_signature_preimage', 'index_signatures'):
        checks['props.' + key] = props.get(key) == expected[key]
        checks['models.' + key] = models_entry.get(key) == expected[key]
    towers = props.get('modality_towers') if isinstance(props.get('modality_towers'), dict) else {}
    expected_towers = {'text': {'available': True, 'loaded': True, 'state': 'loaded'},
                       'vision': {'available': False, 'loaded': False, 'state': 'unavailable'},
                       'audio': {'available': False, 'loaded': False, 'state': 'unavailable'}}
    checks['props.modality_towers'] = towers == expected_towers
    checks['models.modality_towers'] = models_entry.get('modality_towers') == expected_towers
    issues = [k for k, v in checks.items() if not v]
    return {'expected': expected, 'actual': select_metadata(props), 'models_entry': select_metadata(models_entry),
            'checks': checks, 'issues': issues, 'pass': len(issues) == 0}


def get_metadata(port):
    p_status, p_raw = http_request(port, 'GET', '/props')
    m_status, m_raw = http_request(port, 'GET', '/v1/models')
    props = json.loads(p_raw) if p_status == 200 else {'raw': p_raw}
    models = json.loads(m_raw) if m_status == 200 else {'raw': m_raw}
    entry = (models.get('data') or [{}])[0] if isinstance(models, dict) else {}
    return props, entry, p_status, m_status


def collect_gemma_vectors(port, ref, official_cases, expected_sigs, source_dtype, requested_quant):
    rows = []
    for case in ref['cases']:
        official = official_cases.get(case['id'], {}).get('embedding')
        reply = request_embedding(port, 'gemma', case['input'])
        row = vc.evaluate_embedding(reply, model='gemma', reference=case['embedding'], dimension=768,
                                    expected_tokens=case['token_count'], source_dtype=source_dtype,
                                    requested_quant=requested_quant, expected_signature=expected_sigs['768'],
                                    official_embedding=official)
        row.update({'case': case['id'], 'input': case['input'], 'kind': 'native',
                    'official_cosine_stored_reference': case.get('official_cosine'),
                    'actual_embedding': reply.get('embedding')})
        rows.append(row)
    for case in ref['cases']:
        for dim in vc.GEMMA_DIMS:
            reference_slice = list(case['embedding'][:dim])
            norm = vc.l2_norm(reference_slice)
            expected = [value / norm for value in reference_slice]
            reply = request_embedding(port, 'gemma', case['input'], dimensions=dim)
            row = vc.evaluate_embedding(reply, model='gemma', reference=expected, dimension=dim,
                                        expected_tokens=case['token_count'], source_dtype=source_dtype,
                                        requested_quant=requested_quant,
                                        expected_signature=expected_sigs[str(dim)])
            row.update({'case': case['id'], 'input': case['input'], 'kind': 'mrl',
                        'actual_embedding': reply.get('embedding')})
            rows.append(row)
    return rows


def collect_wemm_vectors(port, ref, expected_sigs, source_dtype, requested_quant):
    rows = []
    for case in ref['cases']:
        for dim in vc.WEMM_DIMS:
            explicit = None if dim == 1024 else dim
            reply = request_embedding(port, 'wemm', case['input'], dimensions=explicit)
            row = vc.evaluate_embedding(reply, model='wemm', reference=case['embeddings'][str(dim)],
                                        dimension=dim, expected_tokens=case['token_count'],
                                        source_dtype=source_dtype, requested_quant=requested_quant,
                                        expected_signature=expected_sigs[str(dim)],
                                        official_cosine_recorded=case.get('official_cosines', {}).get(str(dim)))
            row.update({'case': case['id'], 'input': case['input'], 'kind': 'mrl',
                        'requested_dimensions': explicit, 'actual_embedding': reply.get('embedding')})
            rows.append(row)
    return rows


def summarize_vectors(rows):
    scored = [r for r in rows if r.get('status') == 200 and 'cosine_vs_same_source_fp32_dequant' in r]
    official = [r.get('cosine_vs_official_high_precision_recorded') for r in rows
                if r.get('cosine_vs_official_high_precision_recorded') is not None]
    return {
        'requests': len(rows), 'passed': sum(1 for r in rows if r.get('pass')),
        'all_pass': bool(rows) and all(r.get('pass') for r in rows),
        'min_cosine_vs_same_source_fp32_dequant': min((r['cosine_vs_same_source_fp32_dequant'] for r in scored), default=None),
        'max_abs_diff_vs_same_source_fp32_dequant': max((r['max_abs_diff_vs_same_source_fp32_dequant'] for r in scored if r.get('max_abs_diff_vs_same_source_fp32_dequant') is not None), default=None),
        'min_cosine_vs_official_high_precision_recorded': min(official, default=None),
        'failed': [{'case': r.get('case'), 'dimension': r.get('dimension'), 'checks': r.get('checks'), 'error': r.get('error')} for r in rows if not r.get('pass')][:10],
    }


def ioreg_workload(port, pid, model, ref, out_path):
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
    count = 30
    for index in range(count):
        started = time.perf_counter()
        if model == 'gemma':
            dim = vc.GEMMA_DIMS[index % len(vc.GEMMA_DIMS)]
            text = ref['cases'][index % len(ref['cases'])]['input']
            reply = request_embedding(port, 'gemma', text, dimensions=dim)
        else:
            dim = vc.WEMM_DIMS[index % len(vc.WEMM_DIMS)]
            text = ref['cases'][index % len(ref['cases'])]['input']
            reply = request_embedding(port, 'wemm', text, dimensions=None if dim == 1024 else dim)
        latencies.append((time.perf_counter() - started) * 1000.0)
        all_ok = all_ok and reply.get('status') == 200 and len(reply.get('embedding', [])) == dim
    stop_event.set()
    thread.join(timeout=5)
    needle = 'pid %d, ghost-ane-embed' % pid
    matched = [s for s in snapshots if needle in s]
    chosen = matched[0] if matched else (snapshots[-1] if snapshots else '')
    Path(out_path).write_text(chosen, encoding='utf-8')
    ordered = sorted(latencies)

    def quantile(q):
        idx = min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))
        return round(ordered[idx], 4)

    return {'service_pid': pid, 'requests': len(latencies), 'all_http_200': all_ok,
            'ioreg_polls': len(snapshots), 'ioreg_pid_match': bool(matched),
            'snapshot_path': str(out_path),
            'latency_ms': {'mean': round(statistics.mean(latencies), 4), 'p50': quantile(0.50),
                           'p95': quantile(0.95), 'max': round(max(latencies), 4),
                           'total': round(sum(latencies), 4)}}


def verify_gemma_entry_files(entry_dir, manifest):
    issues = []
    verified = {}
    for item in manifest.get('generated_files', []):
        path = entry_dir / item['path']
        if not path.is_file():
            issues.append('generated file missing: ' + item['path'])
            continue
        actual_bytes = path.stat().st_size
        actual_sha = sha256_file(path)
        if actual_bytes != item['bytes'] or actual_sha != item['sha256']:
            issues.append('generated file changed: ' + item['path'])
        verified[item['path']] = {'bytes': actual_bytes, 'sha256': actual_sha,
                                  'matches_manifest': actual_bytes == item['bytes'] and actual_sha == item['sha256']}
    artifact = manifest.get('artifact', {})
    for item in artifact.get('files', []):
        path = entry_dir / artifact.get('directory', '') / item['path']
        if not path.is_file():
            issues.append('artifact file missing: ' + item['path'])
            continue
        actual_bytes = path.stat().st_size
        if actual_bytes != item['bytes']:
            issues.append('artifact file size mismatch: ' + item['path'])
    return {'verified': verified, 'issues': issues, 'pass': len(issues) == 0}


def run_gemma_cold(entry, reference, official_cases, exe, cache_root, home, tmp_dir, out_dir, prefix, expected_plan, header):
    key = entry['key']
    source = Path(entry['path'])
    source_dtype = expected_plan['source_dtype']
    requested_quant = 'original'
    log_path = out_dir / ('%s.%s.cold.log' % (prefix, key))
    before_entries = set(p.name for p in (cache_root / 'coreml').iterdir() if p.is_dir()) if (cache_root / 'coreml').is_dir() else set()
    engine = Engine(exe, source, cache_root, home, tmp_dir, log_path, ['--ane-quant', requested_quant])
    try:
        ready = engine.wait_ready(('embedding engine ready:', 'ane quant:'), timeout=900.0)
        if not ready.get('ready'):
            return {'ready': ready, 'log_path': str(log_path), 'failed': True, 'log_tail': engine.log()[-4000:]}
        log = engine.log()
        lines = {
            'cache': find_line(log, 'coreml cache decision='),
            'conversion': find_line(log, 'gemma mlx conversion decision='),
            'compute_plan': find_line(log, 'compute plan: function=embed_64'),
            'ready': find_line(log, 'embedding engine ready:'),
            'ane_quant': find_line(log, 'ane quant: requested_quant='),
        }
        parsed = {name: parse_kv(line) for name, line in lines.items()}
        after_entries = set(p.name for p in (cache_root / 'coreml').iterdir() if p.is_dir())
        new_entries = sorted(after_entries - before_entries)
        audit_issues = []
        if len(new_entries) != 1:
            audit_issues.append('expected exactly one new Core ML cache entry, got %r' % (new_entries,))
        entry_dir = (cache_root / 'coreml' / new_entries[0]) if new_entries else None
        manifest = {}
        report = {}
        manifest_audit = {'matches_config': False, 'issues': ['no new cache entry']}
        report_audit = {'matches_config': False, 'issues': ['no new cache entry']}
        file_audit = {'pass': False, 'issues': ['no new cache entry']}
        manifest_copy = report_copy = None
        if entry_dir is not None:
            manifest_src = entry_dir / 'manifest.json'
            report_src = entry_dir / 'conversion_report.json'
            manifest = json.loads(manifest_src.read_text(encoding='utf-8'))
            report = json.loads(report_src.read_text(encoding='utf-8'))
            manifest_copy = out_dir / ('%s.%s.manifest.json' % (prefix, key))
            report_copy = out_dir / ('%s.%s.conversion-report.json' % (prefix, key))
            shutil.copyfile(manifest_src, manifest_copy)
            shutil.copyfile(report_src, report_copy)
            actual_sources = {name: {'bytes': entry['_snapshot'][name]['bytes'], 'sha256': entry['_snapshot'][name]['sha256']} for name in ('config.json', 'model.safetensors', 'tokenizer.json')}
            manifest_with_dir = dict(manifest)
            manifest_with_dir['_directory_key'] = entry_dir.name
            manifest_audit = vc.audit_gemma_manifest(manifest_with_dir, actual_sources, source_dtype, requested_quant)
            report_audit = vc.audit_gemma_report(report, entry['_config'], header, source_dtype, requested_quant)
            file_audit = verify_gemma_entry_files(entry_dir, manifest)
        props, models_entry, props_status, models_status = get_metadata(engine.port)
        metadata_audit = audit_gemma_metadata(props, models_entry, source_dtype, requested_quant,
                                              manifest.get('generated_files', [])) if manifest else {'pass': False, 'issues': ['no manifest']}
        expected_sigs = metadata_audit.get('expected', {}).get('index_signatures', {})
        vectors = collect_gemma_vectors(engine.port, reference, official_cases, expected_sigs, source_dtype, requested_quant) if expected_sigs else []
        vector_summary = summarize_vectors(vectors)
        overflow_status, overflow_body = http_request(engine.port, 'POST', '/v1/embeddings', json.dumps({'input': 'a' * 600, 'model': vc.GEMMA_MODEL}))
        overflow = {'status': overflow_status, 'body': overflow_body[:500],
                    'pass': overflow_status == 400 and '77 tokens' in overflow_body and 'exceeds' in overflow_body and '64-token' in overflow_body}
        ioreg = None
        if key in IOREG_KEYS:
            ioreg = ioreg_workload(engine.port, engine.proc.pid, 'gemma', reference,
                                   out_dir / ('%s.%s.ane-ioreg-during.txt' % (prefix, key)))
        cold_exit = engine.stop()
        log_parsed = {
            'cache_decision': parsed['cache'].get('decision'), 'cache_action': parsed['cache'].get('action'),
            'cache_key': parsed['cache'].get('key'), 'source_fingerprint': parsed['cache'].get('source_fingerprint'),
            'compile_calls': parsed['cache'].get('compile_calls'), 'compile_ms': parsed['cache'].get('compile_ms'),
            'load_ms': parsed['cache'].get('load_ms'), 'total_ms': parsed['cache'].get('total_ms'),
            'conversion_decision': parsed['conversion'].get('decision'),
            'conversion_calls': parsed['conversion'].get('calls'), 'conversion_ms': parsed['conversion'].get('conversion_ms'),
            'quantized_modules': parsed['conversion'].get('quantized_modules'),
            'weight_tensors': parsed['conversion'].get('weight_tensors'),
            'weight_elements': parsed['conversion'].get('weight_elements'),
            'overflow': parsed['conversion'].get('overflow'), 'nonfinite': parsed['conversion'].get('nonfinite'),
            'max_abs': parsed['conversion'].get('max_abs'), 'conversion_source_dtype': parsed['conversion'].get('source_dtype'),
            'ane_requested_quant': parsed['ane_quant'].get('requested_quant'),
            'ane_source_dtype': parsed['ane_quant'].get('source_dtype'),
            'ane_effective_profile': parsed['ane_quant'].get('effective_profile'),
            'ane_profile': parsed['ane_quant'].get('profile'),
            'ane_weight_conversion': parsed['ane_quant'].get('weight_conversion'),
        }
        log_checks = {
            'cold_cache_miss_compile': log_parsed['cache_decision'] == 'miss' and log_parsed['cache_action'] == 'compile' and log_parsed['compile_calls'] == '1',
            'cold_conversion_generated': log_parsed['conversion_decision'] == 'generated' and log_parsed['conversion_calls'] == '1',
            'cold_conversion_source_dtype': log_parsed['conversion_source_dtype'] == source_dtype,
            'cold_conversion_clean': log_parsed['overflow'] == '0' and log_parsed['nonfinite'] == '0',
            'compute_plan_function_embed_64': bool(lines['compute_plan']) and 'neural_engine' in lines['compute_plan'],
            'ane_quant_fields': (log_parsed['ane_requested_quant'] == requested_quant and
                                 log_parsed['ane_source_dtype'] == source_dtype and
                                 log_parsed['ane_effective_profile'] == 'fp16' and
                                 log_parsed['ane_profile'] == 'fp16' and
                                 log_parsed['ane_weight_conversion'] == vc.expected_weight_conversion('gemma', source_dtype)),
            'new_entry_key_matches_log': bool(new_entries) and parsed['cache'].get('key') == new_entries[0],
            'manifest_key_matches_dir': bool(manifest) and manifest.get('cache_key') == (entry_dir.name if entry_dir else None),
        }
        audit_issues += [k for k, v in log_checks.items() if not v]
        return {
            'ready': ready, 'exit_code': cold_exit,
            'log_path': str(log_path), 'log_lines': lines, 'log_parsed': log_parsed, 'log_checks': log_checks,
            'cache': {
                'root': str(cache_root), 'entry_dir': str(entry_dir) if entry_dir else None,
                'cache_key': manifest.get('cache_key') or log_parsed['cache_key'],
                'manifest_path': str(entry_dir / 'manifest.json') if entry_dir else None,
                'manifest_copy': str(manifest_copy) if manifest_copy else None,
                'report_copy': str(report_copy) if report_copy else None,
                'new_entries': new_entries,
            },
            'manifest_audit': manifest_audit, 'report_audit': report_audit, 'file_audit': file_audit,
            'metadata_audit': metadata_audit, 'props_status': props_status, 'models_status': models_status,
            'vectors': vectors, 'vector_summary': vector_summary,
            'overflow': overflow, 'ioreg': ioreg, 'audit_issues': audit_issues,
            'all_pass': (ready.get('ready') and not audit_issues and manifest_audit.get('matches_config') and
                         report_audit.get('matches_config') and file_audit.get('pass') and metadata_audit.get('pass') and
                         vector_summary['all_pass'] and overflow['pass']),
        }
    finally:
        engine.stop()


def run_gemma_warm(entry, reference, official_cases, exe, cache_root, home, tmp_dir, out_dir, prefix, expected_plan, cold):
    key = entry['key']
    source = Path(entry['path'])
    source_dtype = expected_plan['source_dtype']
    requested_quant = 'original'
    log_path = out_dir / ('%s.%s.warm.log' % (prefix, key))
    entry_dir = Path(cold['cache']['entry_dir'])
    manifest_path = entry_dir / 'manifest.json'
    report_path = entry_dir / 'conversion_report.json'
    manifest_before = manifest_path.read_bytes() if manifest_path.is_file() else None
    report_before = report_path.read_bytes() if report_path.is_file() else None
    entries_before = set(p.name for p in (cache_root / 'coreml').iterdir() if p.is_dir())
    engine = Engine(exe, source, cache_root, home, tmp_dir, log_path, ['--ane-quant', requested_quant])
    try:
        ready = engine.wait_ready(('embedding engine ready:', 'ane quant:'), timeout=900.0)
        if not ready.get('ready'):
            return {'ready': ready, 'log_path': str(log_path), 'failed': True, 'log_tail': engine.log()[-4000:]}
        log = engine.log()
        lines = {
            'cache': find_line(log, 'coreml cache decision='),
            'conversion': find_line(log, 'gemma mlx conversion decision='),
            'ane_quant': find_line(log, 'ane quant: requested_quant='),
        }
        parsed = {name: parse_kv(line) for name, line in lines.items()}
        entries_after = set(p.name for p in (cache_root / 'coreml').iterdir() if p.is_dir())
        manifest_after = manifest_path.read_bytes() if manifest_path.is_file() else None
        report_after = report_path.read_bytes() if report_path.is_file() else None
        props, models_entry, props_status, models_status = get_metadata(engine.port)
        manifest = json.loads(manifest_before.decode('utf-8')) if manifest_before else {}
        metadata_audit = audit_gemma_metadata(props, models_entry, source_dtype, requested_quant,
                                              manifest.get('generated_files', [])) if manifest else {'pass': False, 'issues': ['no manifest']}
        expected_sigs = metadata_audit.get('expected', {}).get('index_signatures', {})
        vectors = collect_gemma_vectors(engine.port, reference, official_cases, expected_sigs, source_dtype, requested_quant) if expected_sigs else []
        vector_summary = summarize_vectors(vectors)
        cold_by = {(r['case'], r['dimension'], r['kind']): r.get('actual_embedding') for r in cold.get('vectors', []) if r.get('actual_embedding')}
        max_diff = 0.0
        for row in vectors:
            prev = cold_by.get((row['case'], row['dimension'], row['kind']))
            current = row.get('actual_embedding') or []
            if prev is None or len(prev) != len(current):
                max_diff = 1.0
            else:
                max_diff = max(max_diff, max((abs(a - b) for a, b in zip(prev, current)), default=0.0))
        engine.stop()
        log_checks = {
            'warm_cache_hit_load': parsed['cache'].get('decision') == 'hit' and parsed['cache'].get('action') == 'load' and parsed['cache'].get('compile_calls') == '0',
            'warm_conversion_cache_hit': parsed['conversion'].get('decision') == 'cache-hit' and parsed['conversion'].get('calls') == '0',
            'warm_no_new_entries': entries_after == entries_before,
            'warm_cache_key_same': parsed['cache'].get('key') == cold['cache']['cache_key'],
            'manifest_unchanged': manifest_before == manifest_after,
            'report_unchanged': report_before == report_after,
        }
        audit_issues = [k for k, v in log_checks.items() if not v]
        return {
            'ready': ready, 'exit_code': engine.proc.returncode, 'log_path': str(log_path),
            'log_lines': lines, 'log_parsed': {k: parsed['cache'].get(k) for k in ('decision', 'action', 'key', 'compile_calls', 'compile_ms', 'load_ms', 'total_ms')},
            'conversion_parsed': {'decision': parsed['conversion'].get('decision'), 'calls': parsed['conversion'].get('calls'), 'conversion_ms': parsed['conversion'].get('conversion_ms')},
            'log_checks': log_checks, 'metadata_audit': metadata_audit, 'props_status': props_status, 'models_status': models_status,
            'vectors': vectors, 'vector_summary': vector_summary, 'max_abs_diff_cold_vs_warm': max_diff,
            'manifest_unchanged': manifest_before == manifest_after, 'report_unchanged': report_before == report_after,
            'audit_issues': audit_issues,
            'all_pass': (ready.get('ready') and not audit_issues and metadata_audit.get('pass') and
                         vector_summary['all_pass'] and max_diff == 0.0),
        }
    finally:
        engine.stop()


def run_gemma_fp16(entry, reference, official_cases, exe, cache_root, home, tmp_dir, out_dir, prefix, expected_plan, cold):
    key = entry['key']
    source = Path(entry['path'])
    source_dtype = expected_plan['source_dtype']
    requested_quant = 'fp16'
    log_path = out_dir / ('%s.%s.fp16.log' % (prefix, key))
    original_entry = Path(cold['cache']['entry_dir'])
    original_manifest_before = (original_entry / 'manifest.json').read_bytes()
    before_entries = set(p.name for p in (cache_root / 'coreml').iterdir() if p.is_dir())
    engine = Engine(exe, source, cache_root, home, tmp_dir, log_path, ['--ane-quant', 'fp16'])
    try:
        ready = engine.wait_ready(('embedding engine ready:', 'ane quant:'), timeout=900.0)
        if not ready.get('ready'):
            return {'ready': ready, 'log_path': str(log_path), 'failed': True, 'log_tail': engine.log()[-4000:]}
        log = engine.log()
        lines = {'cache': find_line(log, 'coreml cache decision='), 'conversion': find_line(log, 'gemma mlx conversion decision='),
                 'ane_quant': find_line(log, 'ane quant: requested_quant=')}
        parsed = {name: parse_kv(line) for name, line in lines.items()}
        after_entries = set(p.name for p in (cache_root / 'coreml').iterdir() if p.is_dir())
        new_entries = sorted(after_entries - before_entries)
        entry_dir = (cache_root / 'coreml' / new_entries[0]) if len(new_entries) == 1 else None
        manifest = json.loads((entry_dir / 'manifest.json').read_text(encoding='utf-8')) if entry_dir else {}
        report = json.loads((entry_dir / 'conversion_report.json').read_text(encoding='utf-8')) if entry_dir and (entry_dir / 'conversion_report.json').is_file() else {}
        if entry_dir is not None:
            shutil.copyfile(entry_dir / 'manifest.json', out_dir / ('%s.%s.fp16.manifest.json' % (prefix, key)))
            shutil.copyfile(entry_dir / 'conversion_report.json', out_dir / ('%s.%s.fp16.conversion-report.json' % (prefix, key)))
        props, models_entry, props_status, models_status = get_metadata(engine.port)
        metadata_audit = audit_gemma_metadata(props, models_entry, source_dtype, requested_quant,
                                              manifest.get('generated_files', [])) if manifest else {'pass': False, 'issues': ['no manifest']}
        expected_sigs = metadata_audit.get('expected', {}).get('index_signatures', {})
        vectors = collect_gemma_vectors(engine.port, reference, official_cases, expected_sigs, source_dtype, requested_quant) if expected_sigs else []
        vector_summary = summarize_vectors(vectors)
        original_by = {(r['case'], r['dimension'], r['kind']): r.get('actual_embedding') for r in cold.get('vectors', []) if r.get('actual_embedding')}
        max_diff = 0.0
        for row in vectors:
            prev = original_by.get((row['case'], row['dimension'], row['kind']))
            current = row.get('actual_embedding') or []
            if prev is None or len(prev) != len(current):
                max_diff = 1.0
            else:
                max_diff = max(max_diff, max((abs(a - b) for a, b in zip(prev, current)), default=0.0))
        original_manifest_after = (original_entry / 'manifest.json').read_bytes()
        engine.stop()
        manifest_audit = None
        report_audit = None
        if entry_dir is not None:
            actual_sources = {name: {'bytes': entry['_snapshot'][name]['bytes'], 'sha256': entry['_snapshot'][name]['sha256']} for name in ('config.json', 'model.safetensors', 'tokenizer.json')}
            manifest_with_dir = dict(manifest)
            manifest_with_dir['_directory_key'] = entry_dir.name
            manifest_audit = vc.audit_gemma_manifest(manifest_with_dir, actual_sources, source_dtype, requested_quant)
            if report:
                report_audit = vc.audit_gemma_report(report, entry['_config'], entry['_header'], source_dtype, requested_quant)
        isolation_checks = {
            'new_cache_entry_created': len(new_entries) == 1,
            'distinct_key_and_dir': bool(entry_dir) and entry_dir.name != original_entry.name and manifest.get('cache_key') != cold['cache']['cache_key'],
            'manifest_requested_quant_fp16': manifest.get('config', {}).get('requested_quant') == 'fp16',
            'manifest_source_dtype_unchanged': manifest.get('config', {}).get('source_dtype') == source_dtype,
            'original_manifest_bytes_unchanged': original_manifest_after == original_manifest_before,
            'original_entry_not_replaced': original_entry.is_dir(),
            'log_cache_miss_compile': parsed['cache'].get('decision') == 'miss' and parsed['cache'].get('action') == 'compile',
            'log_conversion_generated': parsed['conversion'].get('decision') == 'generated',
            'log_requested_quant_fp16': parsed['ane_quant'].get('requested_quant') == 'fp16',
            'manifest_audit_pass': bool(manifest_audit and manifest_audit.get('matches_config')),
            'report_audit_pass': bool(report_audit and report_audit.get('matches_config')),
            'metadata_audit_pass': bool(metadata_audit.get('pass')),
            'vectors_pass': vector_summary['all_pass'],
            'outputs_identical_to_original': max_diff == 0.0,
        }
        issues = [k for k, v in isolation_checks.items() if not v]
        if manifest_audit and not manifest_audit.get('matches_config'):
            issues += ['manifest: ' + x for x in manifest_audit.get('issues', [])]
        if report_audit and not report_audit.get('matches_config'):
            issues += ['report: ' + x for x in report_audit.get('issues', [])]
        return {
            'requested_quant': 'fp16', 'ready': ready, 'exit_code': engine.proc.returncode,
            'log_path': str(log_path), 'log_lines': lines, 'log_parsed': {k: parsed['cache'].get(k) for k in ('decision', 'action', 'key', 'compile_calls')},
            'entry_dir': str(entry_dir) if entry_dir else None, 'cache_key': manifest.get('cache_key'),
            'original_entry_dir': str(original_entry), 'original_cache_key': cold['cache']['cache_key'],
            'manifest_audit': manifest_audit, 'report_audit': report_audit, 'metadata_audit': metadata_audit,
            'vectors': vectors, 'vector_summary': vector_summary, 'max_abs_diff_vs_original': max_diff,
            'checks': isolation_checks, 'issues': issues, 'all_pass': len(issues) == 0,
        }
    finally:
        engine.stop()


def run_wemm_cold(entry, reference, exe, cache_root, home, tmp_dir, out_dir, prefix, expected_plan, header):
    key = entry['key']
    source = Path(entry['path'])
    source_dtype = expected_plan['source_dtype']
    requested_quant = 'original'
    log_path = out_dir / ('%s.%s.cold.log' % (prefix, key))
    weights_sha = entry['_snapshot']['model.safetensors']['sha256']
    config_sha = entry['_snapshot']['config.json']['sha256']
    tokenizer_sha = entry['_snapshot']['tokenizer.json']['sha256']
    expected_cache_key = vc.wemm_cache_key({
        'format_version': vc.WEMM_CACHE_FORMAT_VERSION, 'config_sha256': config_sha,
        'weights_sha256': weights_sha, 'bucket_tokens': 64, 'profile': vc.WEMM_CACHE_PROFILE,
        'requested_quant': requested_quant, 'source_dtype': source_dtype})
    wemm_root = cache_root / vc.WEMM_CACHE_ROOT_NAME
    expected_dir = wemm_root / expected_cache_key
    expected_index = Path(vc.wemm_index_path(cache_root, os.path.realpath(str(source)), requested_quant, source_dtype))
    dir_existed_before = expected_dir.exists()
    index_existed_before = expected_index.exists()
    engine = Engine(exe, source, cache_root, home, tmp_dir, log_path, ['--ane-quant', requested_quant])
    try:
        ready = engine.wait_ready(('wemm ane quant:', 'embedding engine ready:'), timeout=900.0)
        if not ready.get('ready'):
            return {'ready': ready, 'log_path': str(log_path), 'failed': True, 'log_tail': engine.log()[-4000:]}
        log = engine.log()
        lines = {
            'prepared': find_line(log, 'wemm ANE trunk prepared:'),
            'kernels_summary': find_line(log, 'wemm ANE kernels:'),
            'quant': find_line(log, 'wemm ane quant: requested_quant='),
            'ready': find_line(log, 'embedding engine ready:'),
        }
        prepared = parse_kv(lines['prepared'])
        kernels_summary = parse_kv(lines['kernels_summary'])
        parsed = {'prepared': prepared, 'kernels_summary': kernels_summary, 'quant': parse_kv(lines['quant'])}
        kernel_lines = [line.strip() for line in log.splitlines() if 'wemm kernel ' in line]
        manifest_path = expected_dir / 'manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.is_file() else {}
        manifest_copy = out_dir / ('%s.%s.cold.manifest.json' % (prefix, key))
        if manifest_path.is_file():
            shutil.copyfile(manifest_path, manifest_copy)
        manifest_audit = vc.audit_wemm_manifest(manifest, entry['_config'], source_dtype,
                                                {'config.json': config_sha, 'model.safetensors': weights_sha, 'tokenizer.json': tokenizer_sha},
                                                requested_quant) if manifest else {'matches_config': False, 'issues': ['manifest missing'], 'expected': expected_plan}
        index = json.loads(expected_index.read_text(encoding='utf-8')) if expected_index.is_file() else {}
        kernel_blob_issues = []
        if manifest:
            for item in manifest.get('kernels', []):
                blob = expected_dir / (item['tag'] + '.fp16')
                if not blob.is_file():
                    kernel_blob_issues.append('missing kernel blob ' + item['tag'])
                elif blob.stat().st_size != item['bytes']:
                    kernel_blob_issues.append('kernel blob size mismatch ' + item['tag'])
        index_checks = {
            'index_file_exists': expected_index.is_file(),
            'format_version': index.get('format_version') == vc.WEMM_CACHE_FORMAT_VERSION,
            'profile': index.get('profile') == vc.WEMM_CACHE_PROFILE,
            'requested_quant': index.get('requested_quant') == requested_quant,
            'source_dtype': index.get('source_dtype') == source_dtype,
            'model_dir': index.get('model_dir') == os.path.realpath(str(source)),
            'cache_key': index.get('cache_key') == expected_cache_key,
            'weights_sha256': index.get('weights_sha256') == weights_sha,
            'config_sha256': index.get('config_sha256') == config_sha,
            'kernel_count_96': index.get('kernel_count') == 96,
        }
        log_checks = {
            'cold_cache_miss_prepared': prepared.get('cache_hit') == 'false' and prepared.get('cache_status') == 'miss_prepared',
            'cache_key_matches_formula': prepared.get('cache_key') == expected_cache_key,
            'expected_dir_created': expected_dir.is_dir() and not dir_existed_before,
            'expected_index_created': expected_index.is_file() and not index_existed_before,
            'kernel_count_96_lines': len(kernel_lines) == 96,
            'prepared_kernels_96': prepared.get('kernels') == '96',
            'prepared_layers': prepared.get('layers') == '24' and '(gdn=18' in lines['prepared'] and 'full_attention=6)' in lines['prepared'],
            'device_ane_evidence': kernels_summary.get('device') == 'ane+cpu' and kernels_summary.get('formal_ane_success') == 'true' and kernels_summary.get('trunk_ane') == '24_layers_all_linear_mlp',
            'quant_fields': (parsed['quant'].get('requested_quant') == requested_quant and
                             parsed['quant'].get('source_dtype') == source_dtype and
                             parsed['quant'].get('effective_profile') == 'ane-fp16+cpu-fp32' and
                             parsed['quant'].get('profile') == 'ane-fp16+cpu-fp32' and
                             parsed['quant'].get('weight_conversion') == vc.expected_weight_conversion('wemm', source_dtype)),
        }
        props, models_entry, props_status, models_status = get_metadata(engine.port)
        metadata_audit = audit_wemm_metadata(props, models_entry, entry['_snapshot'], source_dtype, requested_quant)
        expected_sigs = metadata_audit.get('expected', {}).get('index_signatures', {})
        vectors = collect_wemm_vectors(engine.port, reference, expected_sigs, source_dtype, requested_quant) if expected_sigs else []
        vector_summary = summarize_vectors(vectors)
        ioreg = None
        if key in IOREG_KEYS:
            ioreg = ioreg_workload(engine.port, engine.proc.pid, 'wemm', reference,
                                   out_dir / ('%s.%s.ane-ioreg-during.txt' % (prefix, key)))
        engine.stop()
        audit_issues = []
        for name, checks in (('manifest', {'matches_config': manifest_audit.get('matches_config')}), ('index', index_checks)):
            if name == 'manifest':
                if not checks['matches_config']:
                    audit_issues += ['manifest: ' + x for x in manifest_audit.get('issues', [])]
            else:
                audit_issues += ['index.' + k for k, v in checks.items() if not v]
        audit_issues += ['kernel_blob: ' + x for x in kernel_blob_issues]
        audit_issues += ['log.' + k for k, v in log_checks.items() if not v]
        return {
            'ready': ready, 'exit_code': engine.proc.returncode, 'log_path': str(log_path),
            'log_lines': lines, 'log_parsed': {
                'prepared': {k: prepared.get(k) for k in ('layers', 'kernels', 'profile', 'bucket', 'output_dim',
                                                          'weight_prepare_ms', 'ane_compile_ms', 'ane_load_ms',
                                                          'total_prepare_ms', 'peak_rss_mb', 'cache_hit', 'cache_status',
                                                          'cache_key', 'source_weights_sha256', 'weight_precision',
                                                          'activation_precision', 'weight_quantization', 'weight_storage') if k in prepared},
                'kernels_summary': {k: kernels_summary.get(k) for k in ('device', 'profile', 'trunk_ane', 'gdn_state_dtype', 'cpu_aux', 'formal_ane_success', 'weight_precision', 'activation_precision') if k in kernels_summary},
                'quant': parsed['quant'],
                'kernel_lines_count': len(kernel_lines),
            },
            'log_checks': log_checks, 'index_checks': index_checks, 'index': {k: index.get(k) for k in ('format_version', 'profile', 'requested_quant', 'source_dtype', 'model_dir', 'cache_key', 'config_sha256', 'weights_sha256', 'bucket_tokens', 'kernel_count')},
            'cache': {'root': str(cache_root), 'entry_dir': str(expected_dir), 'cache_key': expected_cache_key,
                      'manifest_path': str(manifest_path), 'manifest_copy': str(manifest_copy),
                      'index_path': str(expected_index), 'expected_key_formula_match': prepared.get('cache_key') == expected_cache_key},
            'manifest_audit': manifest_audit, 'kernel_blobs_ok': len(kernel_blob_issues) == 0,
            'kernel_blob_issues': kernel_blob_issues, 'metadata_audit': metadata_audit,
            'props_status': props_status, 'models_status': models_status, 'vectors': vectors,
            'vector_summary': vector_summary, 'ioreg': ioreg, 'audit_issues': audit_issues,
            'all_pass': (ready.get('ready') and not audit_issues and manifest_audit.get('matches_config') and
                         metadata_audit.get('pass') and vector_summary['all_pass']),
        }
    finally:
        engine.stop()


def run_wemm_warm(entry, reference, exe, cache_root, home, tmp_dir, out_dir, prefix, expected_plan, cold):
    key = entry['key']
    source = Path(entry['path'])
    source_dtype = expected_plan['source_dtype']
    requested_quant = 'original'
    log_path = out_dir / ('%s.%s.warm.log' % (prefix, key))
    manifest_path = Path(cold['cache']['manifest_path'])
    index_path = Path(cold['cache']['index_path'])
    manifest_before = manifest_path.read_bytes() if manifest_path.is_file() else None
    index_before = index_path.read_bytes() if index_path.is_file() else None
    engine = Engine(exe, source, cache_root, home, tmp_dir, log_path, ['--ane-quant', requested_quant])
    try:
        ready = engine.wait_ready(('wemm ane quant:', 'embedding engine ready:'), timeout=900.0)
        if not ready.get('ready'):
            return {'ready': ready, 'log_path': str(log_path), 'failed': True, 'log_tail': engine.log()[-4000:]}
        log = engine.log()
        lines = {'prepared': find_line(log, 'wemm ANE trunk prepared:'), 'quant': find_line(log, 'wemm ane quant: requested_quant=')}
        prepared = parse_kv(lines['prepared'])
        manifest_after = manifest_path.read_bytes() if manifest_path.is_file() else None
        index_after = index_path.read_bytes() if index_path.is_file() else None
        props, models_entry, props_status, models_status = get_metadata(engine.port)
        metadata_audit = audit_wemm_metadata(props, models_entry, entry['_snapshot'], source_dtype, requested_quant)
        expected_sigs = metadata_audit.get('expected', {}).get('index_signatures', {})
        vectors = collect_wemm_vectors(engine.port, reference, expected_sigs, source_dtype, requested_quant) if expected_sigs else []
        vector_summary = summarize_vectors(vectors)
        cold_by = {(r['case'], r['dimension']): r.get('actual_embedding') for r in cold.get('vectors', []) if r.get('actual_embedding')}
        max_diff = 0.0
        for row in vectors:
            prev = cold_by.get((row['case'], row['dimension']))
            current = row.get('actual_embedding') or []
            if prev is None or len(prev) != len(current):
                max_diff = 1.0
            else:
                max_diff = max(max_diff, max((abs(a - b) for a, b in zip(prev, current)), default=0.0))
        engine.stop()
        log_checks = {
            'warm_cache_hit': prepared.get('cache_hit') == 'true' and prepared.get('cache_status') == 'hit',
            'warm_same_cache_key': prepared.get('cache_key') == cold['cache']['cache_key'],
            'warm_weights_hash_zero': prepared.get('weights_hash_ms') in ('0.0', '0'),
            'manifest_unchanged': manifest_before == manifest_after,
            'index_unchanged': index_before == index_after,
        }
        audit_issues = [k for k, v in log_checks.items() if not v]
        return {
            'ready': ready, 'exit_code': engine.proc.returncode, 'log_path': str(log_path),
            'log_lines': lines, 'log_parsed': {k: prepared.get(k) for k in ('layers', 'kernels', 'profile', 'bucket', 'output_dim',
                                                                          'weight_prepare_ms', 'ane_compile_ms', 'ane_load_ms',
                                                                          'total_prepare_ms', 'peak_rss_mb', 'cache_hit', 'cache_status',
                                                                          'cache_key', 'weights_hash_ms', 'cache_read_ms') if k in prepared},
            'log_checks': log_checks, 'metadata_audit': metadata_audit, 'props_status': props_status, 'models_status': models_status,
            'vectors': vectors, 'vector_summary': vector_summary, 'max_abs_diff_cold_vs_warm': max_diff,
            'manifest_unchanged': manifest_before == manifest_after, 'index_unchanged': index_before == index_after,
            'audit_issues': audit_issues,
            'all_pass': (ready.get('ready') and not audit_issues and metadata_audit.get('pass') and
                         vector_summary['all_pass'] and max_diff == 0.0),
        }
    finally:
        engine.stop()


def run_wemm_fp16(entry, reference, exe, cache_root, home, tmp_dir, out_dir, prefix, expected_plan, cold):
    key = entry['key']
    source = Path(entry['path'])
    source_dtype = expected_plan['source_dtype']
    requested_quant = 'fp16'
    log_path = out_dir / ('%s.%s.fp16.log' % (prefix, key))
    original_manifest = Path(cold['cache']['manifest_path'])
    original_index = Path(cold['cache']['index_path'])
    original_manifest_before = original_manifest.read_bytes()
    original_index_before = original_index.read_bytes()
    weights_sha = entry['_snapshot']['model.safetensors']['sha256']
    config_sha = entry['_snapshot']['config.json']['sha256']
    expected_cache_key = vc.wemm_cache_key({
        'format_version': vc.WEMM_CACHE_FORMAT_VERSION, 'config_sha256': config_sha,
        'weights_sha256': weights_sha, 'bucket_tokens': 64, 'profile': vc.WEMM_CACHE_PROFILE,
        'requested_quant': requested_quant, 'source_dtype': source_dtype})
    expected_index = Path(vc.wemm_index_path(cache_root, os.path.realpath(str(source)), requested_quant, source_dtype))
    expected_dir = cache_root / vc.WEMM_CACHE_ROOT_NAME / expected_cache_key
    engine = Engine(exe, source, cache_root, home, tmp_dir, log_path, ['--ane-quant', 'fp16'])
    try:
        ready = engine.wait_ready(('wemm ane quant:', 'embedding engine ready:'), timeout=900.0)
        if not ready.get('ready'):
            return {'ready': ready, 'log_path': str(log_path), 'failed': True, 'log_tail': engine.log()[-4000:]}
        log = engine.log()
        lines = {'prepared': find_line(log, 'wemm ANE trunk prepared:'), 'quant': find_line(log, 'wemm ane quant: requested_quant=')}
        prepared = parse_kv(lines['prepared'])
        manifest = json.loads((expected_dir / 'manifest.json').read_text(encoding='utf-8')) if (expected_dir / 'manifest.json').is_file() else {}
        if (expected_dir / 'manifest.json').is_file():
            shutil.copyfile(expected_dir / 'manifest.json', out_dir / ('%s.%s.fp16.manifest.json' % (prefix, key)))
        index = json.loads(expected_index.read_text(encoding='utf-8')) if expected_index.is_file() else {}
        props, models_entry, props_status, models_status = get_metadata(engine.port)
        metadata_audit = audit_wemm_metadata(props, models_entry, entry['_snapshot'], source_dtype, requested_quant)
        expected_sigs = metadata_audit.get('expected', {}).get('index_signatures', {})
        vectors = collect_wemm_vectors(engine.port, reference, expected_sigs, source_dtype, requested_quant) if expected_sigs else []
        vector_summary = summarize_vectors(vectors)
        original_by = {(r['case'], r['dimension']): r.get('actual_embedding') for r in cold.get('vectors', []) if r.get('actual_embedding')}
        max_diff = 0.0
        for row in vectors:
            prev = original_by.get((row['case'], row['dimension']))
            current = row.get('actual_embedding') or []
            if prev is None or len(prev) != len(current):
                max_diff = 1.0
            else:
                max_diff = max(max_diff, max((abs(a - b) for a, b in zip(prev, current)), default=0.0))
        engine.stop()
        manifest_audit = vc.audit_wemm_manifest(manifest, entry['_config'], source_dtype,
                                                {'config.json': config_sha, 'model.safetensors': weights_sha, 'tokenizer.json': entry['_snapshot']['tokenizer.json']['sha256']},
                                                requested_quant) if manifest else {'matches_config': False, 'issues': ['manifest missing']}
        checks = {
            'new_cache_dir': expected_dir.is_dir() and str(expected_dir) != cold['cache']['entry_dir'],
            'distinct_cache_key': expected_cache_key != cold['cache']['cache_key'],
            'new_index_path': expected_index.is_file() and str(expected_index) != cold['cache']['index_path'],
            'manifest_requested_quant_fp16': manifest.get('requested_quant') == 'fp16',
            'manifest_source_dtype_unchanged': manifest.get('source_dtype') == source_dtype,
            'manifest_matches_config': bool(manifest_audit.get('matches_config')),
            'index_requested_quant_fp16': index.get('requested_quant') == 'fp16',
            'index_source_dtype_unchanged': index.get('source_dtype') == source_dtype,
            'original_manifest_bytes_unchanged': original_manifest.read_bytes() == original_manifest_before,
            'original_index_bytes_unchanged': original_index.read_bytes() == original_index_before,
            'log_cache_hit_false': prepared.get('cache_hit') == 'false',
            'log_requested_quant_fp16': parse_kv(lines['quant']).get('requested_quant') == 'fp16',
            'metadata_audit_pass': bool(metadata_audit.get('pass')),
            'vectors_pass': vector_summary['all_pass'],
            'outputs_identical_to_original': max_diff == 0.0,
        }
        issues = [k for k, v in checks.items() if not v]
        if manifest_audit and not manifest_audit.get('matches_config'):
            issues += ['manifest: ' + x for x in manifest_audit.get('issues', [])]
        return {
            'requested_quant': 'fp16', 'ready': ready, 'exit_code': engine.proc.returncode,
            'log_path': str(log_path), 'log_lines': lines, 'log_parsed': {k: prepared.get(k) for k in ('cache_hit', 'cache_status', 'cache_key', 'effective_profile', 'weight_conversion') if k in prepared},
            'entry_dir': str(expected_dir), 'cache_key': expected_cache_key,
            'index_path': str(expected_index), 'original_entry_dir': cold['cache']['entry_dir'],
            'original_cache_key': cold['cache']['cache_key'], 'manifest_audit': manifest_audit,
            'metadata_audit': metadata_audit, 'vectors': vectors, 'vector_summary': vector_summary,
            'max_abs_diff_vs_original': max_diff, 'checks': checks, 'issues': issues,
            'all_pass': len(issues) == 0,
        }
    finally:
        engine.stop()


def preflight_entry(entry, ref_source):
    source = Path(entry['path'])
    issues = []
    snapshot = snapshot_dir(source)
    manifest_files = entry['manifest_source'].get('files', {})
    for filename, item in manifest_files.items():
        actual = snapshot.get(filename)
        if actual is None:
            issues.append('source file missing: ' + filename)
        elif actual['bytes'] != item.get('bytes') or actual['sha256'] != item.get('sha256'):
            issues.append('source file hash differs from manifest: ' + filename)
    config = json.loads((source / 'config.json').read_text(encoding='utf-8'))
    defaults, modules, rules = vc.derive_rules(config, entry['model'])
    plan = vc.summarize_plan(entry['model'], defaults, rules, modules)
    if plan['source_dtype'] != entry['manifest_source'].get('expected_source_dtype'):
        issues.append('derived source_dtype %s != manifest %s' % (plan['source_dtype'], entry['manifest_source'].get('expected_source_dtype')))
    if plan['source_dtype'] != ref_source.get('source_dtype'):
        issues.append('derived source_dtype %s != reference %s' % (plan['source_dtype'], ref_source.get('source_dtype')))
    if plan['quantized_modules'] != ref_source.get('quantized_module_count'):
        issues.append('derived quantized modules %d != reference %s' % (plan['quantized_modules'], ref_source.get('quantized_module_count')))
    normalized_schemes = {}
    for label, count in plan['schemes'].items():
        base = label.replace('+global_scale', '')
        normalized_schemes[base] = normalized_schemes.get(base, 0) + count
    if ref_source.get('schemes') != normalized_schemes:
        issues.append('derived schemes %r != reference %r' % (normalized_schemes, ref_source.get('schemes')))
    header = vc.read_safetensors_header(source / 'model.safetensors')
    if len(header) != plan['model_tensors']:
        issues.append('safetensors tensor count %d != expected %d' % (len(header), plan['model_tensors']))
    for module in modules:
        rule = rules[module]
        weight = header.get(module + '.weight')
        if not isinstance(weight, dict):
            issues.append('missing weight tensor ' + module)
            continue
        if rule['quantized']:
            if weight.get('dtype') != 'U32':
                issues.append('quantized weight dtype %r for %s' % (weight.get('dtype'), module))
            if rule['mode'] == 'affine':
                if module + '.scales' not in header or module + '.biases' not in header:
                    issues.append('missing affine scales/biases for ' + module)
            elif rule['mode'] in ('mxfp4', 'mxfp8'):
                if module + '.scales' not in header or module + '.biases' in header:
                    issues.append('bad MXFP scales/biases for ' + module)
            else:
                if module + '.scales' not in header or module + '.biases' in header:
                    issues.append('bad NVFP4 scales/biases for ' + module)
                has_gs = module + '.global_scale' in header
                if has_gs != rule['global_scale']:
                    issues.append('NVFP4 global_scale presence mismatch for ' + module)
        else:
            if weight.get('dtype') not in ('BF16', 'F32', 'F16'):
                issues.append('unexpected high precision dtype %r for %s' % (weight.get('dtype'), module))
            if module + '.scales' in header or module + '.biases' in header:
                issues.append('high precision module carries stats: ' + module)
    return {'snapshot': snapshot, 'config': config, 'plan': plan, 'header': header, 'issues': issues}


def cleanup_source_cache(entry, cache_dir):
    snap = entry['_snapshot']
    src = Path(entry['path'])
    source_dtype = entry['_plan']['source_dtype']
    if entry['model'] == 'gemma':
        root = cache_dir / 'gemma' / 'coreml'
        if not root.is_dir():
            return
        files = [{'path': n, 'bytes': snap[n]['bytes'], 'sha256': snap[n]['sha256']} for n in ('config.json', 'model.safetensors', 'tokenizer.json')]
        fingerprint = vc.coreml_source_fingerprint(files)
        for directory in root.iterdir():
            manifest_path = directory / 'manifest.json'
            if not directory.is_dir() or not manifest_path.is_file():
                continue
            try:
                manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            except Exception:
                continue
            if manifest.get('source', {}).get('sha256') == fingerprint:
                shutil.rmtree(directory)
    else:
        root = cache_dir / 'wemm'
        weights_sha = snap['model.safetensors']['sha256']
        config_sha = snap['config.json']['sha256']
        for requested_quant in ('original', 'fp16'):
            cache_key = vc.wemm_cache_key({'format_version': vc.WEMM_CACHE_FORMAT_VERSION, 'config_sha256': config_sha,
                                           'weights_sha256': weights_sha, 'bucket_tokens': 64,
                                           'profile': vc.WEMM_CACHE_PROFILE, 'requested_quant': requested_quant,
                                           'source_dtype': source_dtype})
            directory = root / vc.WEMM_CACHE_ROOT_NAME / cache_key
            if directory.is_dir():
                shutil.rmtree(directory)
            index_path = Path(vc.wemm_index_path(root, os.path.realpath(str(src)), requested_quant, source_dtype))
            if index_path.is_file():
                index_path.unlink()


def run_rejections(exe, args, out_dir, prefix):
    suites = []
    env = engine_env(args.home_dir, args.tmp_dir)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    for spec in FAMILY_SPECS:
        manifest = spec['manifest']
        reference = spec['reference']
        model = spec['model']
        family = spec['family']
        if model == 'gemma':
            binary = 'gemma_mlx_blackbox_tests' if family == 'affine' else ('gemma_mlx_mxfp_blackbox_tests' if family == 'mxfp' else 'gemma_mlx_nvfp4_blackbox_tests')
            command = [str(Path(args.exe).resolve()), manifest, reference, '--rejections-only']
        else:
            binary = 'wemm_mlx_blackbox_tests' if family == 'affine' else ('wemm_mlx_mxfp_blackbox_tests' if family == 'mxfp' else 'wemm_mlx_nvfp4_blackbox_tests')
            command = [str(Path(args.exe).resolve()), manifest, reference, '--rejections-only']
        exe_path = REPO / 'build' / binary
        if not exe_path.is_file():
            suites.append({'name': model + '-' + family + '-rejections', 'binary': str(exe_path), 'missing': True,
                           'exit_code': None, 'checks': 0, 'failures': None, 'pass': False})
            continue
        started = time.perf_counter()
        try:
            proc = subprocess.run([str(exe_path)] + command, capture_output=True, text=True, timeout=600, env=env, cwd=str(REPO))
            output = proc.stdout + proc.stderr
            exit_code = proc.returncode
        except subprocess.TimeoutExpired as exc:
            output = (exc.stdout or '') + (exc.stderr or '') + '\nTIMEOUT\n'
            exit_code = None
        elapsed = round(time.perf_counter() - started, 3)
        log_path = out_dir / ('%s.%s-%s.rejections.txt' % (prefix, model, family))
        log_path.write_text(output, encoding='utf-8')
        checks = 0
        failures = None
        for line in reversed(output.splitlines()):
            match = re.search(r'(\d+) checks, (\d+) failures', line)
            if match:
                checks = int(match.group(1))
                failures = int(match.group(2))
                break
        suites.append({'name': model + '-' + family + '-rejections', 'binary': str(exe_path), 'command': [str(exe_path)] + command,
                       'exit_code': exit_code, 'checks': checks, 'failures': failures, 'elapsed_seconds': elapsed,
                       'log_path': str(log_path), 'pass': exit_code == 0 and failures == 0 and checks > 0})
    return suites


def run_automation(args, out_dir, prefix):
    env = engine_env(args.home_dir, args.tmp_dir)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    specs = [
        ('verify_checks_tests', 'python', [sys.executable, '-B', str(HERE / 'test_verify_checks.py')]),
        ('gemma_mlx_converter_tests', 'cpp', [str(REPO / 'build/gemma_mlx_converter_tests')]),
        ('model_metadata_tests', 'cpp', [str(REPO / 'build/model_metadata_tests')]),
        ('ane_quant_tests', 'cpp', [str(REPO / 'build/ane_quant_tests')]),
        ('wemm_mlx_source_tests', 'cpp', [str(REPO / 'build/wemm_mlx_source_tests')]),
        ('wemm_mlx_mxfp_source_tests', 'cpp', [str(REPO / 'build/wemm_mlx_mxfp_source_tests')]),
        ('wemm_mlx_nvfp4_source_tests', 'cpp', [str(REPO / 'build/wemm_mlx_nvfp4_source_tests')]),
    ]
    results = []
    for name, kind, command in specs:
        started = time.perf_counter()
        if not Path(command[0]).is_file() and command[0].endswith('_tests') and kind == 'cpp':
            results.append({'name': name, 'kind': kind, 'missing': True, 'exit_code': None, 'checks': 0, 'failures': None, 'pass': False, 'log_path': None})
            continue
        try:
            proc = subprocess.run(command, capture_output=True, text=True, timeout=600, env=env, cwd=str(REPO))
            output = proc.stdout + proc.stderr
            exit_code = proc.returncode
        except subprocess.TimeoutExpired as exc:
            output = (exc.stdout or '') + (exc.stderr or '') + '\nTIMEOUT\n'
            exit_code = None
        elapsed = round(time.perf_counter() - started, 3)
        log_path = out_dir / ('%s.%s.txt' % (prefix, name))
        log_path.write_text(output, encoding='utf-8')
        checks = 0
        failures = None
        for line in reversed(output.splitlines()):
            match = re.search(r'(\d+) checks, (\d+) failures', line)
            if match:
                checks = int(match.group(1))
                failures = int(match.group(2))
                break
        if kind == 'python':
            match = re.search(r'Ran (\d+) tests', output)
            checks = int(match.group(1)) if match else 0
            last_line = output.splitlines()[-1].strip() if output.splitlines() else ''
            if last_line == 'OK':
                failures = 0
            else:
                match_fail = re.search(r'failures=(\d+)', output)
                failures = int(match_fail.group(1)) if match_fail else 1
            if 'skipped=' in output:
                match_skip = re.search(r'skipped=(\d+)', output)
                if match_skip:
                    checks -= int(match_skip.group(1))
        results.append({'name': name, 'kind': kind, 'command': command, 'exit_code': exit_code,
                        'checks': checks, 'failures': failures, 'elapsed_seconds': elapsed,
                        'log_path': str(log_path), 'pass': exit_code == 0 and failures == 0 and checks > 0})
    return results


def build_entries(scope, only):
    entries = []
    families = []
    for spec in FAMILY_SPECS:
        manifest_path = Path(spec['manifest'])
        reference_path = Path(spec['reference'])
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        reference = json.loads(reference_path.read_text(encoding='utf-8'))
        ref_by_name = {s['name']: s for s in reference['sources']}
        family_record = {
            'model': spec['model'], 'backend': spec['backend'], 'family': spec['family'],
            'manifest_path': str(manifest_path), 'manifest_sha256': sha256_file(manifest_path),
            'manifest_size': manifest_path.stat().st_size,
            'reference_path': str(reference_path), 'reference_sha256': sha256_file(reference_path),
            'reference_generator': spec['reference_generator'], 'prior_evidence': spec['prior_evidence'],
            'reference_profile': reference['reference'].get('profile'),
            'reference_cosine_min': reference['reference'].get('cosine_min'),
            'official_sanity': reference.get('official_sanity'),
            'formal_names': [s['name'] for s in manifest['sources']],
            'diagnostic_names': [s['name'] for s in manifest.get('diagnostic_sources', [])],
        }
        families.append(family_record)
        chosen = []
        if scope in ('all', 'formal', 'core', 'mixed'):
            for source in manifest['sources']:
                is_mixed = source['name'] == 'mixed-overrides'
                is_nvfp4_family = spec['family'] == 'nvfp4'
                if scope == 'core' and not (is_mixed or is_nvfp4_family):
                    continue
                if scope == 'mixed' and not is_mixed:
                    continue
                chosen.append(('formal', source))
        if scope in ('all', 'diagnostics'):
            for source in manifest.get('diagnostic_sources', []):
                chosen.append(('diagnostic', source))
        for role, source in chosen:
            name = source['name']
            key = '%s-%s-%s' % (spec['model'], spec['family'], name)
            if only and not any(key == item or key.endswith(item) or name == item for item in only):
                continue
            ref_source = ref_by_name.get(name)
            if ref_source is None:
                raise SystemExit('reference missing source %s in %s' % (name, reference_path))
            entries.append({
                'key': key, 'name': name, 'model': spec['model'], 'backend': spec['backend'], 'family': spec['family'],
                'role': role, 'path': source['path'], 'description': source.get('description', ''),
                'expected_source_dtype': source['expected_source_dtype'],
                'manifest_source': source, 'reference_source': ref_source, 'family_spec': spec,
            })
    return families, entries


def compute_cache_isolation(evidence):
    result = {}
    for backend in evidence['backends']:
        model = backend['model']
        records = [r for r in backend['sources'] if r.get('cold', {}).get('cache', {}).get('cache_key')]
        keys = [r['cold']['cache']['cache_key'] for r in records]
        signature_map = {}
        signature_collisions = []
        for record in records:
            sigs = record['cold'].get('metadata_audit', {}).get('expected', {}).get('index_signatures', {})
            for dim, sig in sigs.items():
                signature_map.setdefault(dim, {}).setdefault(sig, []).append(record['key'])
        for dim, mapping in signature_map.items():
            for sig, owners in mapping.items():
                if len(owners) > 1:
                    signature_collisions.append({'dimension': dim, 'signature': sig, 'owners': owners})
        source_dtype_collisions = []
        dtype_owners = {}
        for record in records:
            dtype = record['cold'].get('metadata_audit', {}).get('expected', {}).get('source_dtype')
            dtype_owners.setdefault(dtype, []).append(record['key'])
        # same source_dtype across different quantizations is allowed; signatures must still differ
        result[model] = {
            'backend': backend['backend'], 'cache_root': backend['cache_root'],
            'entries': [{'key': r['key'], 'name': r['name'], 'source_dtype': r['cold']['metadata_audit']['expected']['source_dtype'],
                         'cache_key': r['cold']['cache']['cache_key'], 'entry_dir': r['cold']['cache']['entry_dir'],
                         'manifest_path': r['cold']['cache']['manifest_path']} for r in records],
            'cache_key_count': len(keys), 'cache_key_unique': len(set(keys)) == len(keys),
            'source_dtypes': sorted(set(dtype_owners)),
            'source_dtype_to_entries': dtype_owners,
            'signature_dimensions': sorted(signature_map, key=lambda x: int(x)),
            'signature_count': sum(len(m) for m in signature_map.values()),
            'signature_unique_per_dimension': not signature_collisions and bool(signature_map),
            'signature_collisions': signature_collisions,
        }
    gemma_keys = {e['cache_key'] for e in result.get('gemma', {}).get('entries', [])}
    wemm_keys = {e['cache_key'] for e in result.get('wemm', {}).get('entries', [])}
    result['cross_backend'] = {
        'gemma_cache_root': result.get('gemma', {}).get('cache_root'),
        'wemm_cache_root': result.get('wemm', {}).get('cache_root'),
        'distinct_cache_roots': result.get('gemma', {}).get('cache_root') != result.get('wemm', {}).get('cache_root'),
        'cache_key_overlap': sorted(gemma_keys & wemm_keys),
        'gemma_index_signature_dimensions': result.get('gemma', {}).get('signature_dimensions'),
        'wemm_index_signature_dimensions': result.get('wemm', {}).get('signature_dimensions'),
        'gemma_profiles': sorted({e for b in evidence['backends'] if b['model'] == 'gemma' for e in b.get('profiles', [])}),
        'wemm_profiles': sorted({e for b in evidence['backends'] if b['model'] == 'wemm' for e in b.get('profiles', [])}),
    }
    return result


def compute_summary(evidence):
    formal = []
    diagnostics = []
    for backend in evidence['backends']:
        for record in backend['sources']:
            (diagnostics if record.get('role') == 'diagnostic' else formal).append(record)
    for record in evidence.get('diagnostic_sources', []):
        if record not in diagnostics:
            diagnostics.append(record)
    cold_ready = [r for r in formal if r.get('cold', {}).get('ready', {}).get('ready')]
    warm_ready = [r for r in formal if r.get('warm', {}).get('ready', {}).get('ready')]
    all_vectors_cold = [row for r in cold_ready for row in r['cold'].get('vectors', [])]
    all_vectors_warm = [row for r in warm_ready for row in r['warm'].get('vectors', [])]
    scored_cold = [row for row in all_vectors_cold if row.get('status') == 200 and 'cosine_vs_same_source_fp32_dequant' in row]
    scored_warm = [row for row in all_vectors_warm if row.get('status') == 200 and 'cosine_vs_same_source_fp32_dequant' in row]
    official = [row.get('cosine_vs_official_high_precision_recorded') for row in all_vectors_cold if row.get('cosine_vs_official_high_precision_recorded') is not None]
    return {
        'formal_sources_total': len(formal),
        'formal_sources_cold_ready': len(cold_ready),
        'formal_sources_warm_ready': len(warm_ready),
        'formal_sources_all_pass': bool(formal) and all(r['cold'].get('all_pass') and r.get('warm', {}).get('all_pass') for r in formal),
        'formal_sources_with_failures': [r['key'] for r in formal if not (r['cold'].get('all_pass') and r.get('warm', {}).get('all_pass'))],
        'diagnostic_sources_total': len(diagnostics),
        'diagnostic_sources_recorded': [r['key'] for r in diagnostics],
        'cold_vectors_total': len(all_vectors_cold), 'cold_vectors_passed': sum(1 for r in all_vectors_cold if r.get('pass')),
        'warm_vectors_total': len(all_vectors_warm), 'warm_vectors_passed': sum(1 for r in all_vectors_warm if r.get('pass')),
        'min_cosine_vs_same_source_fp32_dequant_cold': min((r['cosine_vs_same_source_fp32_dequant'] for r in scored_cold), default=None),
        'min_cosine_vs_same_source_fp32_dequant_warm': min((r['cosine_vs_same_source_fp32_dequant'] for r in scored_warm), default=None),
        'max_cold_warm_abs_diff': max((r['warm'].get('max_abs_diff_cold_vs_warm', 1.0) for r in formal if r.get('warm')), default=None),
        'min_official_cosine_recorded': min(official, default=None),
        'readonly_sources_unchanged': all(r.get('source_unchanged_after_runs') for r in formal + diagnostics),
        'all_gemma_manifest_report_cache_audits_pass': all(r['cold'].get('manifest_audit', {}).get('matches_config') and r['cold'].get('report_audit', {}).get('matches_config') and r['cold'].get('file_audit', {}).get('pass') and r['cold'].get('metadata_audit', {}).get('pass') for b in evidence['backends'] if b['model'] == 'gemma' for r in b['sources'] if r.get('role') == 'formal'),
        'all_wemm_manifest_index_cache_audits_pass': all(r['cold'].get('manifest_audit', {}).get('matches_config') and all(r['cold'].get('index_checks', {}).values()) and r['cold'].get('kernel_blobs_ok') and r['cold'].get('metadata_audit', {}).get('pass') for b in evidence['backends'] if b['model'] == 'wemm' for r in b['sources'] if r.get('role') == 'formal'),
        'cache_key_unique_gemma': evidence.get('cache_isolation', {}).get('gemma', {}).get('cache_key_unique'),
        'cache_key_unique_wemm': evidence.get('cache_isolation', {}).get('wemm', {}).get('cache_key_unique'),
        'signature_unique_gemma': evidence.get('cache_isolation', {}).get('gemma', {}).get('signature_unique_per_dimension'),
        'signature_unique_wemm': evidence.get('cache_isolation', {}).get('wemm', {}).get('signature_unique_per_dimension'),
        'requested_quant_isolation_all_pass': all(item.get('all_pass') for item in evidence.get('requested_quant_isolation', [])) if evidence.get('requested_quant_isolation') else None,
        'rejections_all_pass': all(s.get('pass') for s in evidence.get('rejections', {}).get('suites', [])) if evidence.get('rejections', {}).get('suites') else None,
        'automation_all_pass': all(t.get('pass') for t in evidence.get('automation', {}).get('tests', [])) if evidence.get('automation', {}).get('tests') else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--prefix', default='t53b3-mlx-cross-backend-fidelity')
    parser.add_argument('--cache-dir', required=True)
    parser.add_argument('--home-dir', required=True)
    parser.add_argument('--tmp-dir', required=True)
    parser.add_argument('--scope', choices=('all', 'formal', 'core', 'mixed', 'diagnostics'), default='all')
    parser.add_argument('--only', action='append', default=[])
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--skip-rejections', action='store_true')
    parser.add_argument('--skip-automation', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--no-fp16-checks', action='store_true')
    args = parser.parse_args()
    exe = Path(args.exe).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    home = Path(args.home_dir).resolve()
    tmp_dir = Path(args.tmp_dir).resolve()
    home.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir).resolve()
    if cache_dir == Path('/') or 'ghostane-t53b3' not in cache_dir.name:
        raise SystemExit('refusing cache dir outside ghostane-t53b3 namespace: %s' % cache_dir)
    started_at = time.time()
    families, entries = build_entries(args.scope, args.only)
    preflight = {}
    preflight_issues = []
    for entry in entries:
        result = preflight_entry(entry, entry['reference_source'])
        entry['_snapshot'] = result['snapshot']
        entry['_config'] = result['config']
        entry['_plan'] = result['plan']
        entry['_header'] = result['header']
        preflight[entry['key']] = {'issues': result['issues'], 'source_dtype': result['plan']['source_dtype'],
                                   'schemes': result['plan']['schemes'], 'quantized_modules': result['plan']['quantized_modules'],
                                   'model_tensors': result['plan']['model_tensors'], 'saw_header_tensors': len(result['header']),
                                   'source_files': result['snapshot']}
        preflight_issues += ['%s: %s' % (entry['key'], issue) for issue in result['issues']]
        print('preflight %-52s dtype=%-20s q=%-3d tensors=%-4d issues=%d' % (
            entry['key'], result['plan']['source_dtype'], result['plan']['quantized_modules'], len(result['header']), len(result['issues'])), flush=True)
    if preflight_issues:
        print('PREFLIGHT ISSUES:')
        for issue in preflight_issues:
            print('  ' + issue)
        return 1
    if args.preflight_only:
        print('PREFLIGHT OK: %d sources' % len(entries))
        return 0

    if not args.resume:
        for sub in ('gemma', 'wemm'):
            target = cache_dir / sub
            if target.exists():
                shutil.rmtree(target)
            target.mkdir(parents=True, exist_ok=True)
    else:
        for sub in ('gemma', 'wemm'):
            (cache_dir / sub).mkdir(parents=True, exist_ok=True)

    gemma_official = {}
    if OFFICIAL_GEMMA_CASES_PATH.is_file():
        official_doc = json.loads(OFFICIAL_GEMMA_CASES_PATH.read_text(encoding='utf-8'))
        gemma_official = {case['id']: case for case in official_doc['cases']}

    binary_sha = sha256_file(exe)
    otool = subprocess.run(['otool', '-L', str(exe)], capture_output=True, text=True, timeout=30)
    otool_path = out_dir / ('%s.otool-L.txt' % args.prefix)
    otool_path.write_text(otool.stdout, encoding='utf-8')
    otool_libs = [line.strip().split(' ')[0] for line in otool.stdout.splitlines()[1:] if line.strip()]
    otool_text = otool.stdout.lower()
    hw = subprocess.run(['sysctl', '-n', 'hw.machine', 'hw.memsize', 'kern.osproductversion', 'hw.model'], capture_output=True, text=True, timeout=10)
    hw_lines = hw.stdout.strip().splitlines()
    ioreg_hw = subprocess.run(['ioreg', '-l', '-w0', '-r', '-c', 'H11ANEIn'], capture_output=True, text=True, timeout=30)
    ioreg_hw_path = out_dir / ('%s.ane-ioreg-H11ANEIn.txt' % args.prefix)
    ioreg_hw_path.write_text(ioreg_hw.stdout, encoding='utf-8')

    existing = None
    existing_json = out_dir / ('%s.json' % args.prefix)
    if args.resume and existing_json.is_file():
        existing = json.loads(existing_json.read_text(encoding='utf-8'))
    existing_records = {}
    existing_diagnostics = {}
    existing_isolation = []
    if existing:
        for backend in existing.get('backends', []):
            for record in backend.get('sources', []):
                existing_records[record['key']] = record
        for record in existing.get('diagnostic_sources', []):
            existing_diagnostics[record['key']] = record
        existing_isolation = list(existing.get('requested_quant_isolation', []))

    backends = [
        {'model': 'gemma', 'display_name': 'EmbeddingGemma 2', 'backend': 'Core ML ML Program',
         'device': 'ANE via CoreML (compute_units=cpuAndNeuralEngine); external IOReg H1xANELoadBalancer attribution',
         'cache_root': str(cache_dir / 'gemma'), 'dimensions': list(vc.GEMMA_DIMS),
         'profile': vc.GEMMA_PROFILE, 'compute_units': vc.GEMMA_COMPUTE_UNITS, 'sources': []},
        {'model': 'wemm', 'display_name': 'WeMM-Embedding-Omni-0.9B', 'backend': 'private ANE MIL/IOSurface trunk (24 layers) + CPU FP32 aux',
         'device': 'private _ANEClient ANE fp16 kernel x96/request + CPU FP32 GDN/softmax/RoPE/RMSNorm/pooling; external IOReg H1xANELoadBalancer attribution',
         'cache_root': str(cache_dir / 'wemm'), 'dimensions': list(vc.WEMM_DIMS),
         'profile': vc.WEMM_PROFILE, 'compute_units': vc.WEMM_COMPUTE_UNITS, 'sources': []},
    ]
    backend_by_model = {b['model']: b for b in backends}
    for record in existing_records.values():
        if record.get('model') in backend_by_model:
            backend_by_model[record['model']]['sources'].append(record)
    diagnostic_records = dict(existing_diagnostics)
    isolation_records = {item['key']: item for item in existing_isolation}
    merged_preflight = {}
    if existing:
        merged_preflight.update(existing.get('inputs', {}).get('preflight', {}))
    merged_preflight.update(preflight)

    for index, entry in enumerate(entries, 1):
        key = entry['key']
        if existing and key in existing_records and existing_records[key].get('cold', {}).get('all_pass') and existing_records[key].get('warm', {}).get('all_pass'):
            print('[%d/%d] resume skip %s' % (index, len(entries), key), flush=True)
            continue
        if existing and key in existing_diagnostics and existing_diagnostics[key].get('cold', {}).get('ready', {}).get('ready'):
            print('[%d/%d] resume skip diagnostic %s' % (index, len(entries), key), flush=True)
            continue
        cleanup_source_cache(entry, cache_dir)
        print('[%d/%d] collecting %s (%s)' % (index, len(entries), key, entry['_plan']['source_dtype']), flush=True)
        spec = entry['family_spec']
        reference = json.loads(Path(spec['reference']).read_text(encoding='utf-8'))
        ref_source = entry['reference_source']
        before_snapshot = entry['_snapshot']
        base_record = {
            'key': key, 'name': entry['name'], 'model': entry['model'], 'backend': entry['backend'],
            'family': entry['family'], 'role': entry['role'], 'priority': 'core' if (entry['name'] == 'uniform-nvfp4-g16' or entry['name'] == 'uniform-nvfp4-g16-global-scale' or entry['name'] == 'mixed-overrides') else 'uniform',
            'input': {
                'path': entry['path'], 'description': entry['description'],
                'expected_source_dtype_from_manifest': entry['expected_source_dtype'],
                'source_files_before': before_snapshot,
                'quantization': entry['manifest_source'].get('quantization'),
                'overrides': entry['manifest_source'].get('overrides'),
                'manifest_source_entry': {k: entry['manifest_source'].get(k) for k in ('name', 'description', 'path', 'expected_source_dtype', 'quantization', 'overrides', 'files', 'tensor_count', 'quantized_tensor_count', 'quantized_module_count', 'high_precision_tensor_count', 'high_precision_weights') if k in entry['manifest_source']},
                'derived_plan': entry['_plan'],
                'source_manifest': {'path': spec['manifest'], 'sha256': sha256_file(spec['manifest'])},
            },
            'reference': {
                'path': spec['reference'], 'sha256': sha256_file(spec['reference']),
                'generator': spec['reference_generator'], 'prior_evidence': spec['prior_evidence'],
                'profile': reference['reference'].get('profile'), 'cosine_min': reference['reference'].get('cosine_min'),
                'precision': reference['reference'].get('precision'), 'dequantization': reference['reference'].get('dequantization'),
                'official_sanity': reference.get('official_sanity'),
                'source_dtype': ref_source.get('source_dtype'), 'expected_source_dtype': ref_source.get('expected_source_dtype'),
                'schemes': ref_source.get('schemes'), 'quantized_module_count': ref_source.get('quantized_module_count'),
                'min_official_cosine': ref_source.get('min_official_cosine'),
                'case_count': len(ref_source['cases']), 'dimensions': list(vc.GEMMA_DIMS if entry['model'] == 'gemma' else vc.WEMM_DIMS),
                'case_ids': [c['id'] for c in ref_source['cases']],
            },
        }
        cache_root = cache_dir / entry['model']
        if entry['model'] == 'gemma':
            cold = run_gemma_cold(entry, ref_source, gemma_official, exe, cache_root, home, tmp_dir, out_dir, args.prefix, entry['_plan'], entry['_header'])
            record = dict(base_record)
            record['cold'] = cold
            if entry['role'] == 'formal' and cold.get('ready', {}).get('ready'):
                warm = run_gemma_warm(entry, ref_source, gemma_official, exe, cache_root, home, tmp_dir, out_dir, args.prefix, entry['_plan'], cold)
                record['warm'] = warm
                if key in FP16_CHECK_KEYS and not args.no_fp16_checks:
                    fp16 = run_gemma_fp16(entry, ref_source, gemma_official, exe, cache_root, home, tmp_dir, out_dir, args.prefix, entry['_plan'], cold)
                    record['requested_quant_isolation'] = fp16
                    isolation_records[key] = dict(fp16, key=key, name=entry['name'], model='gemma', source_dtype=entry['_plan']['source_dtype'])
        else:
            cold = run_wemm_cold(entry, ref_source, exe, cache_root, home, tmp_dir, out_dir, args.prefix, entry['_plan'], entry['_header'])
            record = dict(base_record)
            record['cold'] = cold
            if entry['role'] == 'formal' and cold.get('ready', {}).get('ready'):
                warm = run_wemm_warm(entry, ref_source, exe, cache_root, home, tmp_dir, out_dir, args.prefix, entry['_plan'], cold)
                record['warm'] = warm
                if key in FP16_CHECK_KEYS and not args.no_fp16_checks:
                    fp16 = run_wemm_fp16(entry, ref_source, exe, cache_root, home, tmp_dir, out_dir, args.prefix, entry['_plan'], cold)
                    record['requested_quant_isolation'] = fp16
                    isolation_records[key] = dict(fp16, key=key, name=entry['name'], model='wemm', source_dtype=entry['_plan']['source_dtype'])
        if entry['role'] == 'diagnostic':
            # diagnostic sources are cold-only and never counted as formal acceptance
            after_snapshot = snapshot_dir(Path(entry['path']), before_snapshot)
            record['input']['source_files_after'] = after_snapshot
            record['source_unchanged_after_runs'] = before_snapshot == after_snapshot
            diagnostic_records[key] = record
        else:
            after_snapshot = snapshot_dir(Path(entry['path']), before_snapshot)
            record['input']['source_files_after'] = after_snapshot
            record['source_unchanged_after_runs'] = before_snapshot == after_snapshot
            backend_sources = backend_by_model[entry['model']]['sources']
            backend_sources[:] = [r for r in backend_sources if r.get('key') != key]
            backend_sources.append(record)
        cold_summary = cold.get('vector_summary', {})
        warm_summary = record.get('warm', {}).get('vector_summary', {})
        print('  cold_pass=%s warm_pass=%s min_cos_cold=%s min_cos_warm=%s audit_issues=%s' % (
            cold.get('all_pass'), record.get('warm', {}).get('all_pass'),
            cold_summary.get('min_cosine_vs_same_source_fp32_dequant'),
            warm_summary.get('min_cosine_vs_same_source_fp32_dequant'),
            len(cold.get('audit_issues', []))), flush=True)
        # persist incremental evidence so an interrupted window does not lose completed sources
        for backend in backends:
            backend['sources'].sort(key=lambda r: r['key'])
        interim = {
            'format': 'ghostane-t53b3-mlx-cross-backend-fidelity-evidence/1',
            'issue': 'GhostAneEmbed #74 [T53b3] MLX 跨后端保真联验',
            'collected_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(started_at)),
            'elapsed_seconds': round(time.time() - started_at, 3),
            'host': {'platform': platform.platform(), 'machine': hw_lines[0] if len(hw_lines) > 0 else '', 'memsize': hw_lines[1] if len(hw_lines) > 1 else '', 'os_product_version': hw_lines[2] if len(hw_lines) > 2 else '', 'hw_model': hw_lines[3] if len(hw_lines) > 3 else ''},
            'engine': {'exe': str(exe), 'sha256': binary_sha, 'otool_L_path': str(otool_path), 'otool_libraries': otool_libs, 'contains_python': 'python' in otool_text, 'links_AppleNeuralEngine': 'appleneuralengine' in otool_text},
            'inputs': {'families': families, 'cache_root': str(cache_dir), 'home_dir': str(home), 'tmp_dir': str(tmp_dir), 'official_gemma_cases': str(OFFICIAL_GEMMA_CASES_PATH),
                       'preflight': merged_preflight},
            'backends': backends, 'diagnostic_sources': [diagnostic_records[k] for k in sorted(diagnostic_records)],
            'requested_quant_isolation': [isolation_records[k] for k in sorted(isolation_records)],
            'rejections': {'suites': []}, 'automation': {'tests': []},
        }
        interim['backends'][0]['profiles'] = [interim['backends'][0]['profile']]
        interim['backends'][1]['profiles'] = [interim['backends'][1]['profile']]
        interim['cache_isolation'] = compute_cache_isolation(interim)
        interim['summary'] = compute_summary(interim)
        existing_json.write_text(json.dumps(interim, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf-8')

    # finalize after all selected sources collected (load incremental or resume state)
    evidence = json.loads(existing_json.read_text(encoding='utf-8')) if existing_json.is_file() else None
    if evidence is None:
        evidence = {'format': 'ghostane-t53b3-mlx-cross-backend-fidelity-evidence/1', 'issue': 'GhostAneEmbed #74 [T53b3] MLX 跨后端保真联验',
                    'inputs': {'families': families, 'cache_root': str(cache_dir), 'home_dir': str(home), 'tmp_dir': str(tmp_dir), 'official_gemma_cases': str(OFFICIAL_GEMMA_CASES_PATH), 'preflight': preflight},
                    'backends': backends, 'diagnostic_sources': [diagnostic_records[k] for k in sorted(diagnostic_records)], 'requested_quant_isolation': []}
    # ensure current backends/records are reflected
    evidence['backends'] = backends
    evidence['diagnostic_sources'] = [diagnostic_records[k] for k in sorted(diagnostic_records)]
    evidence['requested_quant_isolation'] = [isolation_records[k] for k in sorted(isolation_records)]
    for backend in evidence['backends']:
        backend['sources'].sort(key=lambda r: r['key'])
        backend['profiles'] = [backend['profile']]
    evidence['format'] = 'ghostane-t53b3-mlx-cross-backend-fidelity-evidence/1'
    evidence['issue'] = 'GhostAneEmbed #74 [T53b3] MLX 跨后端保真联验'
    evidence['collected_at_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(started_at))
    evidence['elapsed_seconds'] = round(time.time() - started_at, 3)
    evidence['host'] = {'platform': platform.platform(), 'machine': hw_lines[0] if len(hw_lines) > 0 else '', 'memsize': hw_lines[1] if len(hw_lines) > 1 else '', 'os_product_version': hw_lines[2] if len(hw_lines) > 2 else '', 'hw_model': hw_lines[3] if len(hw_lines) > 3 else ''}
    evidence['engine'] = {'exe': str(exe), 'sha256': binary_sha, 'otool_L_path': str(otool_path), 'otool_libraries': otool_libs, 'contains_python': 'python' in otool_text, 'links_AppleNeuralEngine': 'appleneuralengine' in otool_text}
    evidence['inputs'] = {'families': families, 'cache_root': str(cache_dir), 'home_dir': str(home), 'tmp_dir': str(tmp_dir), 'official_gemma_cases': str(OFFICIAL_GEMMA_CASES_PATH), 'ane_hardware_ioreg': str(ioreg_hw_path), 'preflight': merged_preflight}
    evidence['cache_isolation'] = compute_cache_isolation(evidence)
    if not args.skip_rejections:
        print('running rejection suites...', flush=True)
        evidence['rejections'] = {'suites': run_rejections(exe, args, out_dir, args.prefix)}
    elif 'rejections' not in evidence:
        evidence['rejections'] = {'suites': []}
    if not args.skip_automation:
        print('running pure automation suites...', flush=True)
        evidence['automation'] = {'tests': run_automation(args, out_dir, args.prefix)}
    elif 'automation' not in evidence:
        evidence['automation'] = {'tests': []}
    automation_json = {
        'rejections': {s['name']: {'checks': s.get('checks'), 'failures': s.get('failures'), 'exit_code': s.get('exit_code'), 'log': Path(s['log_path']).name if s.get('log_path') else None, 'pass': s.get('pass')} for s in evidence['rejections'].get('suites', [])},
        'tests': {t['name']: {'checks': t.get('checks'), 'failures': t.get('failures'), 'exit_code': t.get('exit_code'), 'log': Path(t['log_path']).name if t.get('log_path') else None, 'pass': t.get('pass')} for t in evidence['automation'].get('tests', [])},
    }
    (out_dir / ('%s.automation.json' % args.prefix)).write_text(json.dumps(automation_json, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    evidence['summary'] = compute_summary(evidence)
    evidence_path = out_dir / ('%s.json' % args.prefix)
    evidence_path.write_text(json.dumps(evidence, ensure_ascii=False, separators=(',', ':')) + '\n', encoding='utf-8')
    print('wrote %s (%d bytes)' % (evidence_path, evidence_path.stat().st_size))
    print(json.dumps(evidence['summary'], ensure_ascii=False, indent=2))
    return 0 if (evidence['summary']['formal_sources_all_pass'] and evidence['summary']['formal_sources_total'] > 0 and
                 evidence['summary']['readonly_sources_unchanged'] and
                 evidence['summary']['all_gemma_manifest_report_cache_audits_pass'] and
                 evidence['summary']['all_wemm_manifest_index_cache_audits_pass'] and
                 evidence['summary']['rejections_all_pass'] is not False and
                 evidence['summary']['automation_all_pass'] is not False) else 1


if __name__ == '__main__':
    raise SystemExit(main())
