#!/usr/bin/env python3
"""Collect reproducible T18b MLX NVFP4 import evidence from real engine processes.

External evidence collector: Python standard library only (no MLX/PyTorch needed
here). Launches the native ghost-ane-embed process per read-only MLX source,
exercises public CLI/HTTP endpoints, records cold conversion/compile/load and
warm cache-hit flow, checks same-source CPU FP32 dequantized reference vectors
and MRL dimensions, captures ANE compute plan and IOKit attribution, saves
derived-copy rejection logs and verifies the source directories stayed read-only.
"""
import argparse
import hashlib
import http.client
import json
import os
import platform
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_CASES = REPO_ROOT / 'tools' / 'gemma_embedding_reference' / 'references' / 'google-embeddinggemma-2' / 'cases.json'

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()

def stat_file(path):
    st = os.stat(path)
    return {'path': str(path), 'inode': st.st_ino, 'mtime_ns': st.st_mtime_ns, 'bytes': st.st_size, 'sha256': sha256_file(path)}

def snapshot_source(path):
    return {name: stat_file(os.path.join(path, name)) for name in ('config.json', 'model.safetensors', 'tokenizer.json')}

def snapshot_text(snapshot):
    lines = []
    for name in sorted(snapshot):
        item = snapshot[name]
        lines.append('%s  bytes=%d inode=%d mtime_ns=%d sha256=%s' % (name, item['bytes'], item['inode'], item['mtime_ns'], item['sha256']))
    return '\n'.join(lines) + '\n'

def free_port():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
    sock.close()
    return port

def http_request(port, method, path, body=None, timeout=180):
    connection = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        headers = {'Content-Type': 'application/json'} if body is not None else {}
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        raw = response.read()
        return response.status, raw.decode('utf-8', errors='replace')
    finally:
        connection.close()

def parse_field(line, key):
    needle = ' ' + key + '='
    position = line.find(needle)
    if position < 0:
        return ''
    start = position + len(needle)
    end = line.find(' ', start)
    return line[start:end if end >= 0 else len(line)]

def find_line(log, needle):
    for line in log.splitlines():
        if needle in line:
            return line.strip()
    return ''

def engine_env(home):
    env = dict(os.environ)
    for key in ('HOME', 'CFFIXED_USER_HOME', 'TMPDIR', 'GHOST_ANE_EMBED_CACHE_DIR'):
        env.pop(key, None)
    env['HOME'] = str(home)
    env['CFFIXED_USER_HOME'] = str(home)
    env['TMPDIR'] = str(home)
    return env

class EngineProcess:
    def __init__(self, exe, model_dir, cache_dir, home, log_path, extra_args=None):
        self.port = free_port()
        self.log_path = Path(log_path)
        args = [str(exe), '-m', str(model_dir), '--host', '127.0.0.1', '--port', str(self.port), '--cache-dir', str(cache_dir)]
        if extra_args:
            args.extend(extra_args)
        self.log_handle = open(self.log_path, 'wb')
        self.proc = subprocess.Popen(args, stdout=self.log_handle, stderr=subprocess.STDOUT, env=engine_env(home))

    def wait_ready(self, timeout=360.0):
        started = time.perf_counter()
        loading_responses = 0
        while time.perf_counter() - started < timeout:
            if self.proc.poll() is not None:
                return {'ready': False, 'exited_early': True, 'exit_code': self.proc.returncode, 'ready_ms': None, 'loading_503_count': loading_responses}
            try:
                status, body = http_request(self.port, 'GET', '/health', timeout=1.0)
            except Exception:
                time.sleep(0.01)
                continue
            if status == 503:
                loading_responses += 1
            if status == 200 and 'ok' in body:
                ready_ms = round((time.perf_counter() - started) * 1000.0, 3)
                log_deadline = time.perf_counter() + 3.0
                while time.perf_counter() < log_deadline:
                    text = self.log()
                    if 'embedding engine ready:' in text and 'ane quant:' in text:
                        break
                    time.sleep(0.01)
                return {'ready': True, 'exited_early': False, 'exit_code': None, 'ready_ms': ready_ms, 'loading_503_count': loading_responses}
            time.sleep(0.02)
        return {'ready': False, 'exited_early': False, 'exit_code': None, 'ready_ms': None, 'loading_503_count': loading_responses}

    def log(self):
        self.log_handle.flush()
        return self.log_path.read_text(encoding='utf-8', errors='replace')

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        self.log_handle.close()
        return self.proc.returncode

def l2_norm(values):
    return sum(v * v for v in values) ** 0.5

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a)
    nb = sum(y * y for y in b)
    if na <= 0 or nb <= 0:
        return -2.0
    return dot / (na * nb) ** 0.5

def request_embedding(port, text, dimensions=None):
    payload = {'input': text, 'model': 'embeddinggemma-2', 'encoding_format': 'float'}
    if dimensions is not None:
        payload['dimensions'] = dimensions
    status, raw = http_request(port, 'POST', '/v1/embeddings', json.dumps(payload))
    result = {'status': status, 'raw_preview': raw[:240]}
    if status != 200:
        return result
    body = json.loads(raw)
    result['model'] = body.get('model')
    result['dimensions'] = body.get('dimensions')
    result['usage'] = body.get('usage')
    result['embedding'] = body['data'][0]['embedding']
    result['requested_quant'] = body.get('requested_quant')
    result['source_dtype'] = body.get('source_dtype')
    result['effective_profile'] = body.get('effective_profile')
    return result

def evaluate_vector(embedding, reference_embedding, official_embedding, expected_tokens, usage, dims):
    finite = all(isinstance(v, (int, float)) and abs(v) < 1e6 for v in embedding)
    norm = l2_norm(embedding)
    cos_ref = cosine(embedding, reference_embedding)
    cos_official = cosine(embedding, official_embedding) if official_embedding is not None else None
    max_abs = max(abs(a - b) for a, b in zip(embedding, reference_embedding))
    tokens_actual = usage.get('prompt_tokens') if isinstance(usage, dict) else None
    return {
        'length': len(embedding), 'expected_length': dims, 'finite': finite, 'l2_norm': norm,
        'cosine_vs_same_source_fp32_dequant': cos_ref, 'cosine_vs_official_high_precision': cos_official,
        'max_abs_diff_vs_same_source_fp32_dequant': max_abs, 'prompt_tokens_expected': expected_tokens,
        'prompt_tokens_actual': tokens_actual, 'exact_token_count': tokens_actual == expected_tokens,
        'pass': finite and abs(norm - 1.0) <= 0.005 and cos_ref >= 0.995 and len(embedding) == dims and tokens_actual == expected_tokens,
    }

def evaluate_source(port, reference_source, official_cases, include_mrl=True):
    native = []
    min_cos = 1.0
    min_official = 1.0
    for case in reference_source['cases']:
        reply = request_embedding(port, case['input'])
        official = official_cases.get(case['id'], {}).get('embedding')
        if reply['status'] != 200:
            native.append({'id': case['id'], 'input': case['input'], 'status': reply['status'], 'pass': False, 'raw_preview': reply['raw_preview']})
            min_cos = -2.0
            continue
        metrics = evaluate_vector(reply['embedding'], case['embedding'], official, case['token_count'], reply.get('usage'), 768)
        min_cos = min(min_cos, metrics['cosine_vs_same_source_fp32_dequant'])
        if metrics['cosine_vs_official_high_precision'] is not None:
            min_official = min(min_official, metrics['cosine_vs_official_high_precision'])
        native.append({**{'id': case['id'], 'input': case['input'], 'status': reply['status'], 'model': reply.get('model'), 'expected_token_ids': case.get('token_ids'), 'expected_token_count': case['token_count'], 'reference_embedding': case['embedding'], 'actual_embedding': reply['embedding'], 'requested_quant': reply.get('requested_quant'), 'source_dtype': reply.get('source_dtype'), 'effective_profile': reply.get('effective_profile')}, **metrics})
    mrl = []
    mrl_summary = {}
    if include_mrl:
        for case in reference_source['cases']:
            for dim in (128, 256, 512, 768):
                sliced = list(case['embedding'][:dim])
                norm = l2_norm(sliced)
                expected = [v / norm for v in sliced]
                reply = request_embedding(port, case['input'], dimensions=dim)
                if reply['status'] != 200:
                    mrl.append({'id': case['id'], 'dimensions': dim, 'status': reply['status'], 'pass': False, 'raw_preview': reply['raw_preview']})
                    continue
                metrics = evaluate_vector(reply['embedding'], expected, None, case['token_count'], reply.get('usage'), dim)
                metrics['status'] = reply['status']
                metrics['echoed_dimensions'] = reply.get('dimensions')
                metrics['pass'] = metrics['pass'] and reply.get('dimensions') == dim
                mrl.append({'id': case['id'], 'dimensions': dim, 'input': case['input'], **metrics})
        for dim in (128, 256, 512, 768):
            rows = [r for r in mrl if r['dimensions'] == dim and 'cosine_vs_same_source_fp32_dequant' in r]
            mrl_summary[str(dim)] = {'count': len(rows), 'min_cosine': min((r['cosine_vs_same_source_fp32_dequant'] for r in rows), default=None), 'all_pass': len(rows) == len(reference_source['cases']) and all(r['pass'] for r in rows)}
    return {'native': native, 'native_min_cosine_vs_same_source_fp32_dequant': min_cos, 'native_min_cosine_vs_official_high_precision_recorded': min_official, 'native_all_pass': bool(native) and all(row.get('pass') for row in native), 'mrl': mrl, 'mrl_summary': mrl_summary, 'mrl_all_pass': all(v['all_pass'] for v in mrl_summary.values()) if mrl_summary else None}

def collect_ioreg_during_requests(port, pid, reference_cases, work_dir, out_path):
    snapshots = []
    stop_event = threading.Event()
    def poll():
        while not stop_event.is_set():
            try:
                proc = subprocess.run(['ioreg', '-l', '-w0', '-r', '-c', 'H1xANELoadBalancer'], capture_output=True, text=True, timeout=10)
                snapshots.append(proc.stdout)
            except Exception:
                pass
            time.sleep(0.03)
    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    latencies = []
    all_ok = True
    for index in range(60):
        dim = (128, 256, 512, 768)[index % 4]
        text = reference_cases[index % len(reference_cases)]['input']
        started = time.perf_counter()
        reply = request_embedding(port, text, dimensions=dim)
        latencies.append((time.perf_counter() - started) * 1000.0)
        all_ok = all_ok and reply['status'] == 200 and len(reply.get('embedding', [])) == dim
    stop_event.set()
    thread.join(timeout=5)
    needle = 'pid %d, ghost-ane-embed' % pid
    matched = [s for s in snapshots if needle in s]
    chosen = matched[0] if matched else (snapshots[-1] if snapshots else '')
    Path(out_path).write_text(chosen, encoding='utf-8')
    ordered = sorted(latencies)
    def quantile(q):
        index = min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))
        return round(ordered[index], 4)
    return {
        'requests': len(latencies), 'all_http_200': all_ok, 'ioreg_polls': len(snapshots),
        'ioreg_pid_match': bool(matched), 'ioreg_pid_attributed': bool(matched), 'service_pid': pid,
        'snapshot_path': str(out_path), 'latency_ms': {'mean': round(statistics.mean(latencies), 4), 'p50': quantile(0.50), 'p95': quantile(0.95), 'max': round(max(latencies), 4), 'total': round(sum(latencies), 4)},
    }

def copy_evidence_file(src, dst):
    shutil.copyfile(src, dst)
    return {'path': str(dst), 'bytes': Path(dst).stat().st_size, 'sha256': sha256_file(dst)}

def run_rejections(exe, sources, home, tmp_root, out_dir, prefix):
    base = next((s for s in sources if s['name'] == 'uniform-nvfp4-g16'),
                next((s for s in sources if s['expected_source_dtype'] == 'mlx-nvfp4-g16' and not any(m.get('has_global_scale') for m in s.get('quantized_modules', []))), sources[0]))
    base_gs = next((s for s in sources if s['name'] == 'uniform-nvfp4-g16-global-scale'),
                   next((s for s in sources if s['expected_source_dtype'] == 'mlx-nvfp4-g16' and s.get('quantized_modules') and all(m.get('has_global_scale') for m in s['quantized_modules'] if m.get('mode') == 'nvfp4')), base))
    base_config = json.loads((Path(base['path']) / 'config.json').read_text(encoding='utf-8'))
    base_gs_config = json.loads((Path(base_gs['path']) / 'config.json').read_text(encoding='utf-8'))
    scratch = Path(tmp_root) / 'rejects'
    if scratch.exists():
        shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True, exist_ok=True)
    results = []

    def write_config(dirpath, config_base, bits, group_size, mode, extra=None, remove_quantization=False, global_scale=False):
        config = json.loads(json.dumps(config_base))
        if remove_quantization:
            config.pop('quantization', None)
            config.pop('quantization_config', None)
        else:
            quantization = {'group_size': group_size, 'bits': bits, 'mode': mode}
            if global_scale:
                quantization['global_scale'] = True
            if extra:
                quantization.update(extra)
            config['quantization'] = quantization
            config['quantization_config'] = json.loads(json.dumps(quantization))
        target = dirpath / 'config.json'
        target.write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        os.chmod(target, 0o644)

    def make_dir(name, source=None):
        source = source or base
        dirpath = scratch / name
        if dirpath.exists():
            shutil.rmtree(dirpath)
        dirpath.mkdir()
        os.symlink(Path(source['path']) / 'tokenizer.json', dirpath / 'tokenizer.json')
        os.symlink(Path(source['path']) / 'model.safetensors', dirpath / 'model.safetensors')
        return dirpath

    def make_materialized(name, source=None):
        source = source or base
        dirpath = scratch / name
        if dirpath.exists():
            shutil.rmtree(dirpath)
        dirpath.mkdir()
        shutil.copyfile(Path(source['path']) / 'tokenizer.json', dirpath / 'tokenizer.json')
        shutil.copyfile(Path(source['path']) / 'config.json', dirpath / 'config.json')
        os.chmod(dirpath / 'config.json', 0o644)
        return dirpath

    def write_mutated_sparse(dirpath, source, mutate=None, patches=None):
        model_path = Path(source['path']) / 'model.safetensors'
        with open(model_path, 'rb') as handle:
            header_len = int.from_bytes(handle.read(8), 'little')
            header = json.loads(handle.read(header_len))
        payload_size = model_path.stat().st_size - 8 - header_len
        if mutate is not None:
            mutate(header)
        mutated = json.dumps(header, separators=(',', ':')).encode('utf-8')
        out_path = dirpath / 'model.safetensors'
        if out_path.is_symlink() or out_path.exists():
            out_path.unlink()
        with open(out_path, 'wb') as out:
            out.write(len(mutated).to_bytes(8, 'little'))
            out.write(mutated)
            out.truncate(8 + len(mutated) + payload_size)
            for tensor, offset, data in (patches or []):
                entry = header[tensor]
                out.seek(8 + len(mutated) + entry['data_offsets'][0] + offset)
                out.write(data)

    def run_case(label, dirpath, needles, input_description):
        cache = scratch / 'cache'
        port = free_port()
        log_path = Path(out_dir) / ('%s.reject-%s.log' % (prefix, label))
        log_handle = open(log_path, 'wb')
        proc = subprocess.Popen([str(exe), '-m', str(dirpath), '--host', '127.0.0.1', '--port', str(port), '--cache-dir', str(cache)], stdout=log_handle, stderr=subprocess.STDOUT, env=engine_env(home))
        try:
            returncode = proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
            returncode = -999
        log_handle.close()
        log_text = log_path.read_text(encoding='utf-8', errors='replace')
        found = {needle: (needle in log_text) for needle in needles}
        results.append({'scenario': label, 'input': input_description, 'expected': {'exit_nonzero': True, 'diagnostic_contains': needles}, 'actual': {'exit_code': returncode, 'exit_nonzero': returncode != 0, 'diagnostic_contains': found, 'log_path': str(log_path)}, 'pass': returncode != 0 and all(found.values())})
        print('reject %s: exit=%s needles_ok=%s' % (label, returncode, all(found.values())), flush=True)

    def override(group_size, bits, mode, global_scale=False):
        value = {'group_size': group_size, 'bits': bits, 'mode': mode}
        if global_scale:
            value['global_scale'] = True
        return value

    def add_header_tensor(header, name, dtype, shape, start, end):
        header[name] = {'dtype': dtype, 'shape': shape, 'data_offsets': [start, end]}

    with open(Path(base['path']) / 'model.safetensors', 'rb') as handle:
        header_len = int.from_bytes(handle.read(8), 'little')
        base_header = json.loads(handle.read(header_len))
    down = 'language_model.layers.0.mlp.down_proj'
    embed = 'language_model.embed_tokens'
    down_weight_shape = list(base_header[down + '.weight']['shape'])
    down_scales_shape = list(base_header[down + '.scales']['shape'])

    # Config-derived rejections (symlinks to read-only source model/tokenizer).
    config_cases = [
        ('nvfp4-bits-8', 8, 16, 'nvfp4', None, False, ['nvfp4', 'bits=8', 'nvfp4 requires bits=4', 'got bits=8']),
        ('nvfp4-group-32', 4, 32, 'nvfp4', None, False, ['nvfp4', 'group_size=32', 'nvfp4 requires group_size=16', 'got group_size=32']),
        ('mode-mxfp3', 4, 16, 'mxfp3', None, False, ["mode 'mxfp3'", 'supported modes: affine, mxfp4, mxfp8, nvfp4']),
        ('unknown-module-override', 4, 16, 'nvfp4', {'language_model.layers.0.self_attn.typo_proj': False}, False, ['typo_proj', 'not an EmbeddingGemma 2 text-trunk quantizable module']),
        ('override-nvfp4-bits-8', 4, 16, 'nvfp4', {'language_model.layers.0.self_attn.q_proj': override(16, 8, 'nvfp4')}, False, ['layers.0.self_attn.q_proj', 'nvfp4', 'bits=4', 'got bits=8']),
        ('override-nvfp4-group-32', 4, 16, 'nvfp4', {'language_model.layers.0.self_attn.q_proj': override(32, 4, 'nvfp4')}, False, ['layers.0.self_attn.q_proj', 'nvfp4', 'group_size=16', 'got group_size=32']),
        ('override-affine-global-scale', 4, 16, 'nvfp4', {'language_model.layers.0.self_attn.q_proj': {'group_size': 32, 'bits': 4, 'mode': 'affine', 'global_scale': True}}, False, ['layers.0.self_attn.q_proj.global_scale', 'global_scale=true is only supported for MLX nvfp4']),
    ]
    for label, bits, group_size, mode, extra, gs, needles in config_cases:
        dirpath = make_dir(label)
        write_config(dirpath, base_config, bits, group_size, mode, extra, global_scale=gs)
        run_case(label, dirpath, needles, 'derived config.json with quantization bits=%s group_size=%s mode=%s%s%s' % (bits, group_size, mode, ' global_scale=true' if gs else '', (' override=' + json.dumps(extra)) if extra else ''))

    # Missing required files / missing quantization config.
    dirpath = make_dir('missing-tokenizer')
    (dirpath / 'tokenizer.json').unlink()
    write_config(dirpath, base_config, 4, 16, 'nvfp4')
    run_case('missing-tokenizer', dirpath, ["missing 'tokenizer.json'", 'MLX NVFP4 source'], 'MLX NVFP4 directory without tokenizer.json')
    dirpath = make_dir('missing-model')
    (dirpath / 'model.safetensors').unlink()
    write_config(dirpath, base_config, 4, 16, 'nvfp4')
    run_case('missing-model', dirpath, ["missing 'model.safetensors'", 'MLX NVFP4 source'], 'MLX NVFP4 directory without model.safetensors')
    dirpath = make_dir('missing-quantization-config')
    write_config(dirpath, base_config, 4, 16, 'nvfp4', remove_quantization=True)
    run_case('missing-quantization-config', dirpath, ['unsupported dtype', 'U32', 'expected BF16 or F32'], 'derived MLX NVFP4 model.safetensors with config.quantization/quantization_config removed (raw safetensors path explicitly rejects U32 packed weights)')
    dirpath = make_dir('missing-global-scale')
    write_config(dirpath, base_config, 4, 16, 'nvfp4', global_scale=True)
    run_case('missing-global-scale', dirpath, [embed + '.global_scale', 'missing tensor', 'F32 scalar global_scale', 'global_scale=true', embed], 'derived config.json with global_scale=true over the plain NVFP4 source (missing per-module F32 scalar global_scale tensor)')

    # Tensor-header-derived rejections on sparse derived model.safetensors.
    wrong_scale_shape = [down_scales_shape[0], down_scales_shape[1] * 2]
    wrong_weight_shape = [down_weight_shape[0], down_weight_shape[1] * 2]

    def run_header_case(label, source, config_base, gs, mutate, need, description):
        dirpath = make_materialized(label, source)
        write_config(dirpath, config_base, 4, 16, 'nvfp4', global_scale=gs)
        write_mutated_sparse(dirpath, source, mutate=mutate)
        run_case(label, dirpath, need, description)

    run_header_case('missing-scales', base, base_config, False, lambda h: h.pop(down + '.scales'),
                    [down + '.scales', 'missing tensor', down, 'group_size=16', 'U8 FP8 E4M3FN'],
                    'derived model.safetensors header without %s.scales (NVFP4 U8 FP8 E4M3FN group scales required)' % down)
    run_header_case('missing-weight', base, base_config, False, lambda h: h.pop(down + '.weight'),
                    [down + '.weight', 'missing tensor', down], 'derived model.safetensors header without %s.weight' % down)
    run_header_case('wrong-scales-shape-group-32', base, base_config, False, lambda h: h[down + '.scales'].__setitem__('shape', wrong_scale_shape),
                    [down + '.scales', 'has shape', 'expected %s' % down_scales_shape, 'group_size=16'],
                    'derived %s.scales shape %s -> %s (group_size 32 grouping for an nvfp4 group_size=16 module)' % (down, down_scales_shape, wrong_scale_shape))
    run_header_case('wrong-weight-shape', base, base_config, False, lambda h: h[down + '.weight'].__setitem__('shape', wrong_weight_shape),
                    [down + '.weight', 'has shape', 'expected %s' % down_weight_shape, 'group_size=16'],
                    'derived %s.weight packed shape %s -> %s' % (down, down_weight_shape, wrong_weight_shape))
    run_header_case('wrong-scales-dtype', base, base_config, False, lambda h: h[down + '.scales'].__setitem__('dtype', 'F32'),
                    [down + '.scales', "dtype 'F32'", 'expected U8 FP8 E4M3FN', 'group_size=16', down],
                    'derived %s.scales dtype U8 -> F32 (FP8 E4M3FN group scale bytes required)' % down)
    run_header_case('wrong-weight-dtype', base, base_config, False, lambda h: h[down + '.weight'].__setitem__('dtype', 'U16'),
                    [down + '.weight', 'U16', 'expected U32 packed uint32', down], 'derived %s.weight dtype U32 -> U16' % down)
    run_header_case('unexpected-biases', base, base_config, False,
                    lambda h: add_header_tensor(h, down + '.biases', 'U8', down_scales_shape, 0, down_scales_shape[0] * down_scales_shape[1]),
                    [down + '.biases', 'unexpected tensor', 'nvfp4 mode carries no biases', down],
                    'derived %s.biases U8 %s added to an nvfp4 module (nvfp4 mode carries no biases)' % (down, down_scales_shape))
    run_header_case('unexpected-global-scale', base, base_config, False,
                    lambda h: add_header_tensor(h, down + '.global_scale', 'F32', [], 0, 4),
                    [down + '.global_scale', 'unexpected tensor', 'does not enable global_scale', down],
                    'derived %s.global_scale F32 [] added to a plain NVFP4 module whose config does not enable global_scale' % down)
    down_gs_extra = {'language_model.layers.0.mlp.down_proj': override(16, 4, 'nvfp4', global_scale=True)}
    dirpath = make_materialized('wrong-global-scale-dtype', base)
    write_config(dirpath, base_config, 4, 16, 'nvfp4', down_gs_extra)
    write_mutated_sparse(dirpath, base, mutate=lambda h: add_header_tensor(h, down + '.global_scale', 'F16', [], 0, 4))
    run_case('wrong-global-scale-dtype', dirpath, [down + '.global_scale', "dtype 'F16'", 'expected F32 scalar global_scale', down],
             'derived %s.global_scale F16 [] added under per-module nvfp4 global_scale=true' % down)
    dirpath = make_materialized('wrong-global-scale-shape', base)
    write_config(dirpath, base_config, 4, 16, 'nvfp4', down_gs_extra)
    write_mutated_sparse(dirpath, base, mutate=lambda h: add_header_tensor(h, down + '.global_scale', 'F32', [1], 0, 4))
    run_case('wrong-global-scale-shape', dirpath, [down + '.global_scale', 'has shape [1]', 'expected [] scalar F32', down],
             'derived %s.global_scale F32 [1] added under per-module nvfp4 global_scale=true' % down)

    # Payload-derived invalid global_scale and E4M3FN NaN rejections: materialized
    # copies (regular config/tokenizer + sparse model) so the read-only source
    # fingerprint step is reached and the native decoder rejects mutated bytes.
    dirpath = make_materialized('invalid-global-scale-nan', base)
    write_config(dirpath, base_config, 4, 16, 'nvfp4', down_gs_extra)
    write_mutated_sparse(dirpath, base, mutate=lambda h: add_header_tensor(h, down + '.global_scale', 'F32', [], 0, 4),
                         patches=[(down + '.global_scale', 0, bytes([0x00, 0x00, 0xC0, 0x7F]))])
    run_case('invalid-global-scale-nan', dirpath, [down + '.global_scale', 'finite positive float32 scalar', 'nan'], 'derived sparse NVFP4 source: %s.global_scale bytes patched to float32 NaN' % down)
    dirpath = make_materialized('invalid-global-scale-zero', base)
    write_config(dirpath, base_config, 4, 16, 'nvfp4', down_gs_extra)
    write_mutated_sparse(dirpath, base, mutate=lambda h: add_header_tensor(h, down + '.global_scale', 'F32', [], 0, 4),
                         patches=[(down + '.global_scale', 0, bytes([0, 0, 0, 0]))])
    run_case('invalid-global-scale-zero', dirpath, [down + '.global_scale', 'finite positive float32 scalar', '(got 0)'], 'derived sparse NVFP4 source: %s.global_scale bytes patched to zero' % down)
    dirpath = make_materialized('invalid-e4m3fn-nan-7f', base)
    write_config(dirpath, base_config, 4, 16, 'nvfp4')
    write_mutated_sparse(dirpath, base, patches=[(embed + '.scales', 0, b'\x7f')])
    run_case('invalid-e4m3fn-nan-7f', dirpath, [embed + '.scales', 'E4M3FN NaN scale code 0x7F', 'row 0 group 0', embed], 'derived sparse nvfp4 source: first %s.scales byte set to 0x7F (E4M3FN NaN)' % embed)
    dirpath = make_materialized('invalid-e4m3fn-nan-ff', base)
    write_config(dirpath, base_config, 4, 16, 'nvfp4')
    write_mutated_sparse(dirpath, base, patches=[(embed + '.scales', 0, b'\xff')])
    run_case('invalid-e4m3fn-nan-ff', dirpath, [embed + '.scales', 'E4M3FN NaN scale code 0xFF', 'row 0 group 0', embed], 'derived sparse nvfp4 source: first %s.scales byte set to 0xFF (E4M3FN NaN)' % embed)
    return results

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', required=True)
    parser.add_argument('--sources-manifest', required=True)
    parser.add_argument('--reference', required=True)
    parser.add_argument('--official-cases', default=str(OFFICIAL_CASES))
    parser.add_argument('--cache-dir', required=True)
    parser.add_argument('--home-dir', required=True)
    parser.add_argument('--tmp-dir', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--prefix', default='t18b-mlx-nvfp4-import')
    parser.add_argument('--only', action='append', default=[])
    parser.add_argument('--skip-rejections', action='store_true')
    args = parser.parse_args()
    exe = Path(args.exe).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    home = Path(args.home_dir).resolve()
    work_tmp = Path(args.tmp_dir).resolve()
    home.mkdir(parents=True, exist_ok=True)
    work_tmp.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir).resolve()
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(args.sources_manifest).read_text(encoding='utf-8'))
    reference = json.loads(Path(args.reference).read_text(encoding='utf-8'))
    ref_by_name = {s['name']: s for s in reference['sources']}
    official = json.loads(Path(args.official_cases).read_text(encoding='utf-8'))
    official_cases = {c['id']: c for c in official['cases']}
    prefix = args.prefix
    started_at = time.time()
    binary_sha = sha256_file(exe)
    otool = subprocess.run(['otool', '-L', str(exe)], capture_output=True, text=True, timeout=30)
    (out_dir / ('%s.otool-L.txt' % prefix)).write_text(otool.stdout, encoding='utf-8')
    otool_libs = [line.strip().split(' ')[0] for line in otool.stdout.splitlines()[1:] if line.strip()]
    otool_text = otool.stdout.lower()
    contains_python = 'python' in otool_text
    hw = subprocess.run(['sysctl', '-n', 'hw.machine', 'hw.memsize', 'kern.osproductversion'], capture_output=True, text=True, timeout=10)
    hw_lines = hw.stdout.strip().splitlines()
    ioreg_hw = subprocess.run(['ioreg', '-l', '-w0', '-r', '-c', 'H11ANEIn'], capture_output=True, text=True, timeout=30)
    ioreg_hw_path = out_dir / ('%s.ane-ioreg-H11ANEIn.txt' % prefix)
    ioreg_hw_path.write_text(ioreg_hw.stdout, encoding='utf-8')

    sources = [s for s in manifest['sources'] if not args.only or s['name'] in args.only]
    before = {s['name']: snapshot_source(s['path']) for s in sources if Path(s['path']).is_dir()}
    (out_dir / ('%s.source-stat-before.txt' % prefix)).write_text('\n\n'.join('%s\n%s' % (n, snapshot_text(v)) for n, v in before.items()), encoding='utf-8')
    (out_dir / ('%s.source-sha256-before.txt' % prefix)).write_text('\n'.join('%s  %s' % (v[k]['sha256'], os.path.join(s['path'], k)) for s in sources if Path(s['path']).is_dir() for k, v in [(s['name'], before[s['name']])] for k in sorted(v)) + '\n', encoding='utf-8')

    evidence_sources = []
    known_entries = set()
    for source in sources:
        if not Path(source['path']).is_dir():
            print('skip absent source', source['path']); continue
        ref = ref_by_name[source['name']]
        print('collecting %s (%s)' % (source['name'], source['expected_source_dtype']), flush=True)
        record = {'name': source['name'], 'input': {'path': source['path'], 'description': source['description'], 'expected_source_dtype': source['expected_source_dtype'], 'quantization': source['quantization'], 'overrides': source['overrides'], 'files': source['files'], 'tensor_count': source['tensor_count'], 'quantized_module_count': source['quantized_module_count'], 'quantized_modules': source['quantized_modules'], 'high_precision_weights': source['high_precision_weights'], 'source_snapshot_before': before[source['name']]}, 'reference': {'source_dtype': ref['source_dtype'], 'schemes': ref['schemes'], 'min_official_cosine': ref['min_official_cosine'], 'cosine_min_gate': reference['reference']['cosine_min'], 'reference_profile': reference['reference']['profile']}}
        log_cold = out_dir / ('%s.%s.cold.log' % (prefix, source['name']))
        cold = EngineProcess(exe, source['path'], cache_dir, home, log_cold)
        cold_ready = cold.wait_ready(900)
        cold_log = cold.log()
        record['cold'] = {'ready': cold_ready, 'log_path': str(log_cold)}
        if not cold_ready['ready']:
            print(cold_log[-3000:])
        else:
            props_status, props_body = http_request(cold.port, 'GET', '/props')
            models_status, models_body = http_request(cold.port, 'GET', '/v1/models')
            cache_line = find_line(cold_log, 'coreml cache decision=')
            convert_line = find_line(cold_log, 'gemma mlx conversion decision=')
            plan_line = find_line(cold_log, 'compute plan: function=embed_64')
            ready_line = find_line(cold_log, 'embedding engine ready:')
            quant_line = find_line(cold_log, 'ane quant: requested_quant=')
            entry_dir = None
            for entry in (cache_dir / 'coreml').iterdir():
                if entry.is_dir() and str(entry) not in known_entries and (entry / 'manifest.json').is_file() and (entry / 'conversion_report.json').is_file():
                    entry_dir = entry
            if entry_dir is None:
                raise SystemExit('new cache entry not found for ' + source['name'])
            known_entries.add(str(entry_dir))
            manifest_copy = copy_evidence_file(entry_dir / 'manifest.json', out_dir / ('%s.%s.manifest.json' % (prefix, source['name'])))
            report_copy = copy_evidence_file(entry_dir / 'conversion_report.json', out_dir / ('%s.%s.conversion-report.json' % (prefix, source['name'])))
            report_json = json.loads((entry_dir / 'conversion_report.json').read_text(encoding='utf-8'))
            manifest_json = json.loads((entry_dir / 'manifest.json').read_text(encoding='utf-8'))
            ioreg_path = out_dir / ('%s.%s.ane-ioreg-during.txt' % (prefix, source['name']))
            load_metrics = collect_ioreg_during_requests(cold.port, cold.proc.pid, ref['cases'], work_tmp, ioreg_path)
            vectors = evaluate_source(cold.port, ref, official_cases, include_mrl=True)
            overflow_status, overflow_body = http_request(cold.port, 'POST', '/v1/embeddings', json.dumps({'input': 'a' * 600}))
            record['cold'].update({'ready_ms': cold_ready['ready_ms'], 'loading_503_count': cold_ready['loading_503_count'], 'cache_entry_dir': str(entry_dir), 'cache_line': cache_line, 'conversion_line': convert_line, 'compute_plan_line': plan_line, 'ready_line': ready_line, 'ane_quant_line': quant_line, 'parse': {'cache_decision': parse_field(cache_line, 'decision'), 'cache_action': parse_field(cache_line, 'action'), 'cache_key': parse_field(cache_line, 'key'), 'source_fingerprint': parse_field(cache_line, 'source_fingerprint'), 'compile_calls': parse_field(cache_line, 'compile_calls'), 'compile_ms': parse_field(cache_line, 'compile_ms'), 'load_ms': parse_field(cache_line, 'load_ms'), 'total_ms': parse_field(cache_line, 'total_ms'), 'conversion_decision': parse_field(convert_line, 'decision'), 'conversion_calls': parse_field(convert_line, 'calls'), 'conversion_ms': parse_field(convert_line, 'conversion_ms'), 'weight_tensors': parse_field(convert_line, 'weight_tensors'), 'weight_elements': parse_field(convert_line, 'weight_elements'), 'overflow': parse_field(convert_line, 'overflow'), 'nonfinite': parse_field(convert_line, 'nonfinite'), 'max_abs': parse_field(convert_line, 'max_abs'), 'quantized_modules': parse_field(convert_line, 'quantized_modules'), 'source_dtype': parse_field(convert_line, 'source_dtype'), 'source_model_sha256': parse_field(convert_line, 'source_model_sha256')}, 'manifest_path': manifest_copy['path'], 'manifest_sha256': manifest_copy['sha256'], 'manifest': manifest_json, 'report_path': report_copy['path'], 'report_sha256': report_copy['sha256'], 'report': report_json, 'props_status': props_status, 'props': json.loads(props_body) if props_status == 200 else {'raw': props_body}, 'models_status': models_status, 'models': json.loads(models_body) if models_status == 200 else {'raw': models_body}, 'vectors': vectors, 'load': load_metrics, 'overflow': {'status': overflow_status, 'body': overflow_body, 'pass': overflow_status == 400 and '77 tokens' in overflow_body and 'exceeds' in overflow_body and '64-token' in overflow_body}})
        cold_exit = cold.stop()
        record['cold']['exit_code'] = cold_exit
        if cold_ready['ready']:
            entry_dir = Path(record['cold']['cache_entry_dir'])
            manifest_before = (entry_dir / 'manifest.json').read_bytes()
            log_warm = out_dir / ('%s.%s.warm.log' % (prefix, source['name']))
            warm = EngineProcess(exe, source['path'], cache_dir, home, log_warm)
            warm_ready = warm.wait_ready(900)
            warm_log = warm.log()
            record['warm'] = {'ready': warm_ready, 'log_path': str(log_warm)}
            if warm_ready['ready']:
                warm_cache_line = find_line(warm_log, 'coreml cache decision=')
                warm_convert_line = find_line(warm_log, 'gemma mlx conversion decision=')
                warm_vectors = evaluate_source(warm.port, ref, official_cases, include_mrl=False)
                cold_actual = {r['id']: r['actual_embedding'] for r in record['cold']['vectors']['native'] if 'actual_embedding' in r}
                max_cold_warm = 0.0
                for row in warm_vectors['native']:
                    if row['id'] in cold_actual and 'actual_embedding' in row:
                        max_cold_warm = max(max_cold_warm, max(abs(a - b) for a, b in zip(row['actual_embedding'], cold_actual[row['id']])))
                    else:
                        max_cold_warm = 1.0
                record['warm'].update({'ready_ms': warm_ready['ready_ms'], 'loading_503_count': warm_ready['loading_503_count'], 'cache_line': warm_cache_line, 'conversion_line': warm_convert_line, 'parse': {'cache_decision': parse_field(warm_cache_line, 'decision'), 'cache_action': parse_field(warm_cache_line, 'action'), 'compile_calls': parse_field(warm_cache_line, 'compile_calls'), 'compile_ms': parse_field(warm_cache_line, 'compile_ms'), 'load_ms': parse_field(warm_cache_line, 'load_ms'), 'total_ms': parse_field(warm_cache_line, 'total_ms'), 'conversion_decision': parse_field(warm_convert_line, 'decision'), 'conversion_calls': parse_field(warm_convert_line, 'calls'), 'conversion_ms': parse_field(warm_convert_line, 'conversion_ms')}, 'vectors': warm_vectors, 'max_abs_diff_cold_warm': max_cold_warm, 'manifest_unchanged': (entry_dir / 'manifest.json').read_bytes() == manifest_before})
            warm_exit = warm.stop()
            record['warm']['exit_code'] = warm_exit
        evidence_sources.append(record)

    after = {s['name']: snapshot_source(s['path']) for s in sources if Path(s['path']).is_dir()}
    (out_dir / ('%s.source-stat-after.txt' % prefix)).write_text('\n\n'.join('%s\n%s' % (n, snapshot_text(v)) for n, v in after.items()), encoding='utf-8')
    (out_dir / ('%s.source-sha256-after.txt' % prefix)).write_text('\n'.join('%s  %s' % (v[k]['sha256'], os.path.join(s['path'], k)) for s in sources if Path(s['path']).is_dir() for k, v in [(s['name'], after[s['name']])] for k in sorted(v)) + '\n', encoding='utf-8')
    for record in evidence_sources:
        record['input']['source_unchanged_after_runs'] = before[record['name']] == after[record['name']]
    rejections = []
    if not args.skip_rejections and sources:
        rejections = run_rejections(exe, sources, home, work_tmp, out_dir, prefix)
    # Unit tests (fast, synthetic) recorded alongside real-service evidence.
    unit = subprocess.run([str(REPO_ROOT / 'build' / 'gemma_mlx_converter_tests')], capture_output=True, text=True, timeout=300)
    unit_path = out_dir / ('%s.unit-tests.txt' % prefix)
    unit_path.write_text(unit.stdout + unit.stderr, encoding='utf-8')
    evidence = {
        'format': 'ghostane-t18b-mlx-nvfp4-evidence/1',
        'issue': 'GhostAneEmbed #24 [T18b] MLX NVFP4 import',
        'collected_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(started_at)),
        'host': {'platform': platform.platform(), 'machine': hw_lines[0] if len(hw_lines) > 0 else '', 'memsize': hw_lines[1] if len(hw_lines) > 1 else '', 'os_product_version': hw_lines[2] if len(hw_lines) > 2 else '', 'python_external_reference': platform.python_version()},
        'engine': {'exe': str(exe), 'sha256': binary_sha, 'otool_L_path': str(out_dir / ('%s.otool-L.txt' % prefix)), 'otool_libraries': otool_libs, 'contains_python': contains_python},
        'inputs': {'sources_manifest': str(Path(args.sources_manifest).resolve()), 'reference': str(Path(args.reference).resolve()), 'reference_sha256': sha256_file(args.reference), 'official_cases': str(Path(args.official_cases).resolve()), 'mlx_sources_manifest_sha256': sha256_file(args.sources_manifest), 'source_stat_before': str(out_dir / ('%s.source-stat-before.txt' % prefix)), 'source_stat_after': str(out_dir / ('%s.source-stat-after.txt' % prefix)), 'source_sha256_before': str(out_dir / ('%s.source-sha256-before.txt' % prefix)), 'source_sha256_after': str(out_dir / ('%s.source-sha256-after.txt' % prefix)), 'ane_hardware_ioreg': str(ioreg_hw_path)},
        'reference_generator': {'official_sanity': reference['official_sanity'], 'reference': reference['reference'], 'unit_fixture': 'tests/fixtures/gemma_mlx_nvfp4_reference.json'},
        'cache_dir': str(cache_dir), 'home_dir': str(home),
        'sources': evidence_sources,
        'rejections': rejections,
        'unit_tests': {'exit_code': unit.returncode, 'output_path': str(unit_path), 'summary': (unit.stdout.strip().splitlines()[-1] if unit.stdout.strip() else '')},
    }
    summary = {'sources_collected': len(evidence_sources), 'sources_all_cold_ready': all(r.get('cold', {}).get('ready', {}).get('ready') for r in evidence_sources), 'sources_all_warm_ready': all(r.get('warm', {}).get('ready', {}).get('ready') for r in evidence_sources), 'sources_all_native_pass': all(r.get('cold', {}).get('vectors', {}).get('native_all_pass') for r in evidence_sources), 'sources_all_mrl_pass': all(r.get('cold', {}).get('vectors', {}).get('mrl_all_pass') for r in evidence_sources), 'sources_all_warm_native_pass': all(r.get('warm', {}).get('vectors', {}).get('native_all_pass', True) for r in evidence_sources), 'sources_all_overflow_rejected': all(r.get('cold', {}).get('overflow', {}).get('pass') for r in evidence_sources), 'sources_all_unchanged': all(r['input'].get('source_unchanged_after_runs') for r in evidence_sources), 'rejections_total': len(rejections), 'rejections_all_pass': all(r['pass'] for r in rejections) if rejections else None, 'unit_tests_exit_code': unit.returncode, 'engine_contains_python': contains_python}
    evidence['summary'] = summary
    json_path = out_dir / ('%s.json' % prefix)
    # Compact reference/vector blobs are large; keep JSON readable with indent 1.
    json_path.write_text(json.dumps(evidence, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print('wrote %s (%d bytes)' % (json_path, json_path.stat().st_size))
    print(json.dumps(summary, indent=2))
    return 0 if (summary['sources_all_cold_ready'] and summary['sources_all_native_pass'] and summary['sources_all_mrl_pass'] and summary['sources_all_warm_native_pass'] and summary['sources_all_overflow_rejected'] and summary['sources_all_unchanged'] and (summary['rejections_all_pass'] is not False) and unit.returncode == 0) else 1

if __name__ == '__main__':
    raise SystemExit(main())
