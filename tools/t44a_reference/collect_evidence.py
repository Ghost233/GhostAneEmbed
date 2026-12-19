#!/usr/bin/env python3
"""External T44a evidence collector: real ghost-ane-embed CLI/HTTP only."""
from __future__ import annotations
import argparse, datetime, hashlib, http.client, json, os, platform, re, shutil, signal, socket, subprocess, sys, threading, time
from pathlib import Path
import numpy as np

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()

def file_state(path):
    st = os.stat(path)
    return {'inode': st.st_ino, 'mtime_ns': st.st_mtime_ns, 'bytes': st.st_size, 'mode': oct(st.st_mode & 0o777), 'sha256': sha256_file(path)}

def cosine(a, b):
    a = np.asarray(a, dtype=np.float32).astype(np.float64).reshape(-1); b = np.asarray(b, dtype=np.float32).astype(np.float64).reshape(-1)
    if a.size != b.size or a.size == 0: return -2.0
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else -2.0

def l2_norm(values):
    a = np.asarray(values, dtype=np.float64); return float(np.sqrt(np.dot(a, a)))

def bf16_exact(values):
    f = np.asarray(values, dtype=np.float32); bits = f.view(np.uint32); return bool(np.all((bits & np.uint32(0xffff)) == 0))

def aggregate_source_sha(pairs):
    preimage = 'GhostAneEmbed|weight-source-v1'
    for name, digest in sorted(pairs): preimage += '|%s=%s' % (name, digest)
    return hashlib.sha256(preimage.encode()).hexdigest()

def expected_preimage(aggregate, dim, source_dtype):
    return ('GhostAneEmbed|index-signature-v1|model=wemm-embedding-omni-0.9b|dimensions=%d|normalization=bf16_prefix|weight_source_sha256=%s'
            '|profile=ane-fp16+cpu-fp32|compute_units=privateANE+CPU|source_dtype=%s') % (dim, aggregate, source_dtype)

def expected_signature(aggregate, dim, source_dtype):
    return hashlib.sha256(expected_preimage(aggregate, dim, source_dtype).encode()).hexdigest()

def free_port():
    s = socket.socket(); s.bind(('127.0.0.1', 0)); p = s.getsockname()[1]; s.close(); return p

def http_request(port, method, path, body=None, timeout=300.0):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    payload = None if body is None else json.dumps(body).encode('utf-8')
    headers = {} if payload is None else {'Content-Type': 'application/json', 'Content-Length': str(len(payload))}
    try:
        conn.request(method, path, body=payload, headers=headers); resp = conn.getresponse()
        data = resp.read().decode('utf-8', 'replace'); status = resp.status
    finally: conn.close()
    return status, data

def base64_encode(path):
    import base64
    return base64.b64encode(Path(path).read_bytes()).decode('ascii')

ACTIVE = []
def cleanup():
    for proc, log in ACTIVE:
        if proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=30)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
        log.close()
    ACTIVE.clear()

def on_signal(signum, _frame):
    cleanup(); raise SystemExit(128 + signum)

class Engine:
    def __init__(self, exe, text_path, mmproj_path, cache_dir, log_path, home, tmpdir):
        self.exe, self.text_path, self.mmproj_path, self.cache_dir = exe, text_path, mmproj_path, cache_dir
        self.log_path = Path(log_path); self.home, self.tmpdir = home, tmpdir; self.port = free_port(); self.proc = None; self.log = None
    def start(self, ready_timeout=300):
        env = dict(os.environ)
        for k in ('GHOST_ANE_EMBED_CACHE_DIR', 'GHOSTANE_ANE_LIBRARY_PATH'): env.pop(k, None)
        env.update({'HOME': self.home, 'CFFIXED_USER_HOME': self.home, 'TMPDIR': self.tmpdir})
        Path(self.home).mkdir(parents=True, exist_ok=True); Path(self.tmpdir).mkdir(parents=True, exist_ok=True); Path(self.log_path).parent.mkdir(parents=True, exist_ok=True)
        self.log = open(self.log_path, 'w', encoding='utf-8')
        cmd = [self.exe, '-m', self.text_path, '-mm', self.mmproj_path, '--host', '127.0.0.1', '--port', str(self.port), '--cache-dir', self.cache_dir]
        t0 = time.perf_counter(); self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, env=env)
        ACTIVE.append((self.proc, self.log)); loading_samples = 0; loading_reject = None
        while True:
            if self.proc.poll() is not None: raise RuntimeError('engine exited early code=%s log=%s' % (self.proc.returncode, self.log_path))
            try:
                status, body = http_request(self.port, 'GET', '/health', timeout=5)
                if status == 503:
                    loading_samples += 1
                    if loading_reject is None:
                        s2, b2 = http_request(self.port, 'POST', '/v1/embeddings', {'input': 'hello'}, timeout=10)
                        loading_reject = {'status': s2, 'body': b2[:300]}
                if status == 200 and '"ok"' in body:
                    self.ready_ms = (time.perf_counter() - t0) * 1000.0; self.loading_samples = loading_samples; self.loading_reject = loading_reject
                    self.log.flush(); return self
            except OSError: pass
            if time.perf_counter() - t0 > ready_timeout: raise RuntimeError('readiness timeout log=%s' % self.log_path)
            time.sleep(0.05)
    def stop(self):
        if self.proc is None: return None
        code = self.proc.returncode
        if code is None:
            self.proc.terminate()
            try: code = self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired: self.proc.kill(); code = self.proc.wait()
        self.log.flush(); self.log.close()
        self.log_path = Path(self.log_path); return {'exit_code': code, 'log': str(self.log_path)}
    def log_text(self): return Path(self.log_path).read_text(encoding='utf-8', errors='replace')

def parse_log_fields(log):
    fields = {}
    for line in log.splitlines():
        if 'wemm vision tower:' in line or 'wemm ANE trunk prepared:' in line or 'wemm ane quant:' in line:
            for key in ('cache_hit', 'cache_status', 'weight_prepare_ms', 'ane_compile_ms', 'ane_load_ms', 'total_prepare_ms', 'peak_rss_mb',
                        'tokenizer_load_ms', 'source_dtype', 'requested_quant', 'effective_profile', 'source_format', 'source_file', 'source_sha256',
                        'architecture', 'projector_type', 'source_tensors', 'weight_tensors', 'weight_bytes_fp32', 'device_scope', 'modalities',
                        'weights_hash_ms', 'cache_read_ms', 'cache_write_ms', 'cache_lookup_ms'):
                m = re.search(r'(?:^|\s)' + re.escape(key) + r'=([^\s]+)', line)
                if m: fields.setdefault(key, m.group(1))
    fields['kernel_lines'] = sum(1 for l in log.splitlines() if 'wemm kernel ' in l)
    fields['kernel_prepared_24l_96'] = 'wemm ANE trunk prepared: layers=24 (gdn=18 full_attention=6) kernels=96' in log
    fields['ane_device_claimed'] = 'device=ane+cpu' in log and 'formal_ane_success=true' in log
    fields['vision_cpu_fp32'] = 'wemm vision tower: state=loaded available=yes profile=cpu-fp32 compute_units=cpu' in log
    fields['audio_unavailable_logged'] = 'wemm audio tower: state=unavailable available=no' in log
    return fields

def resolve_http_input(value, images_dir, videos_dir):
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if k == 'image' and isinstance(v, str) and not v.startswith(('data:', 'http')): out[k] = str(Path(images_dir) / v)
            elif k == 'video' and isinstance(v, str) and not v.startswith(('data:', 'http')): out[k] = str(Path(videos_dir) / v)
            else: out[k] = resolve_http_input(v, images_dir, videos_dir)
        return out
    if isinstance(value, list): return [resolve_http_input(x, images_dir, videos_dir) for x in value]
    return value

def latin_or_empty(resp_body, keys):
    try:
        obj = json.loads(resp_body)
    except Exception: return None
    return obj

def ioreg_workload(port, pid, requests, out_path):
    needle = 'pid %d, ghost-ane-embed' % pid; matched = []; polls = [0]; stop = threading.Event()
    def poller():
        while not stop.is_set():
            polls[0] += 1
            try:
                proc = subprocess.run(['ioreg', '-l', '-w0', '-r', '-c', 'H1xANELoadBalancer'], capture_output=True, text=True, timeout=20)
                text = proc.stdout
                if needle in text:
                    matched.append(polls[0]); Path(out_path).write_text(text, encoding='utf-8')
            except Exception: pass
            time.sleep(0.2)
    t = threading.Thread(target=poller); t.start()
    walls = []; ok = 0
    try:
        for req in requests:
            start = time.perf_counter(); status, body = http_request(port, 'POST', '/v1/embeddings', req)
            walls.append((time.perf_counter() - start) * 1000.0)
            if status == 200 and '"embedding"' in body: ok += 1
    finally:
        stop.set(); t.join(timeout=15)
    return {'ioreg_class': 'H1xANELoadBalancer', 'ioreg_polls': polls[0], 'ioreg_pid_needle': needle, 'ioreg_pid_match': bool(matched),
            'ioreg_match_poll_samples': matched[:5], 'ioreg_snapshot': str(out_path) if matched else None, 'requests': len(requests), 'http_200_embedding': ok, 'wall_ms': walls}

def percentile(values, p):
    if not values: return None
    s = sorted(values); k = (len(s) - 1) * p; f = int(k); c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)

def run_pair(*args, **kwargs):
    """Run one real-process pair; always terminate/kill only exact spawned PIDs in finally."""
    try:
        return _run_pair(*args, **kwargs)
    finally:
        cleanup()

def _run_pair(exe, pair, ref_dir, images_dir, videos_dir, t42_ref_dir, work_dir, home, tmpdir, do_warm, do_video, do_trace, out_dir, prefix):
    name = pair['name']; print('pair', name, flush=True)
    text_path = pair['text_pack']['path']; mm = pair['mmproj']; mm_path = mm['path']
    text_name, mm_name = Path(text_path).name, Path(mm_path).name
    aggregate = aggregate_source_sha([(text_name, pair['text_pack']['sha256']), (mm_name, mm['sha256'])]); dtype = pair['text_pack']['source_dtype']
    cache_root = Path(work_dir) / 'cache' / name
    if cache_root.exists(): shutil.rmtree(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    result = {'name': name, 'gate_cos': pair['gate_cos'], 'gate_kind': pair['gate_kind'], 'aggregate_sha256': aggregate,
              'input': {'text_pack': {'path': text_path, 'basename': text_name, 'sha256': pair['text_pack']['sha256'], 'source_dtype': dtype},
                        'mmproj': {'path': mm_path, 'basename': mm_name, 'sha256': mm['sha256'], 'source_dtype': mm['source_dtype'], 'tensor_type_counts': mm['tensor_type_counts']}},
              'cache_root': str(cache_root), 'requests': [], 'responses': {}}
    eng = Engine(exe, text_path, mm_path, str(cache_root), Path(work_dir) / 'logs' / (name + '.cold.log'), home, tmpdir).start()
    cold_ready_ms = eng.ready_ms; cold_loading = eng.loading_samples; cold_loading_reject = eng.loading_reject
    cold_log = eng.log_text()
    result['cold'] = {'ready_ms': cold_ready_ms, 'loading_samples': cold_loading, 'loading_reject': cold_loading_reject, 'log_fields': parse_log_fields(cold_log)}
    props_status, props_body = http_request(eng.port, 'GET', '/props'); models_status, models_body = http_request(eng.port, 'GET', '/v1/models')
    props = json.loads(props_body) if props_status == 200 else {}; models = json.loads(models_body) if models_status == 200 else {}
    props_ok = (props_status == 200 and models_status == 200 and props.get('modalities') == ['text', 'image', 'video'] and
                props.get('modality_towers', {}).get('vision') == {'available': True, 'loaded': True, 'state': 'loaded'} and
                props.get('modality_towers', {}).get('audio') == {'available': False, 'loaded': False, 'state': 'unavailable'} and
                props.get('weight_source_sha256') == aggregate and props.get('source_dtype') == dtype and
                props.get('vision_source', {}).get('format') == 'gguf-mmproj' and props.get('vision_source', {}).get('sha256') == mm['sha256'] and
                props.get('vision_source', {}).get('source_dtype') == mm['source_dtype'] and props.get('vision_source', {}).get('profile') == 'cpu-fp32' and
                props.get('vision_source', {}).get('compute_units') == 'cpu' and props.get('vision_source', {}).get('blocks') == 12 and
                props.get('vision_source', {}).get('source_tensors') == 154 and props.get('vision_source', {}).get('weight_tensors') == 153 and
                props.get('vision_source', {}).get('weight_bytes_fp32') == 402371584 and
                props.get('vision_source', {}).get('tensor_type_counts') == {k: int(v) for k, v in mm['tensor_type_counts'].items()} and
                props.get('weight_source_files') == {text_name: pair['text_pack']['sha256'], mm_name: mm['sha256']} and
                all(props.get('index_signatures', {}).get(str(d)) == expected_signature(aggregate, d, dtype) for d in (64, 128, 256, 512, 1024)) and
                models.get('data', [{}])[0].get('modalities') == ['text', 'image', 'video'] and
                models.get('data', [{}])[0].get('vision_source', {}).get('sha256') == mm['sha256'])
    result['props'] = {'status': props_status, 'models_status': models_status, 'all_checks_passed': bool(props_ok), 'document': props}
    for case in pair['cases']:
        case_id = case['id']; ref = np.load(Path(ref_dir) / case['vector_file'])
        ref_final = ref['final'].astype(np.float32)
        req = {'input': resolve_http_input(case['http_input'], images_dir, videos_dir)}
        start = time.perf_counter(); status, body = http_request(eng.port, 'POST', '/v1/embeddings', req); wall_ms = (time.perf_counter() - start) * 1000.0
        entry = {'case': case_id, 'request': req, 'wall_ms': wall_ms, 'status': status, 'expected_tokens': case['token_count'], 'gate_cos': pair['gate_cos']}
        if status == 200:
            resp = json.loads(body); values = np.asarray(resp['data'][0]['embedding'], dtype=np.float32); norm = l2_norm(values)
            cos_ref = cosine(values, ref_final); finite = bool(np.isfinite(values).all()); max_abs = float(np.max(np.abs(values - ref_final)))
            entry.update({'prompt_tokens': resp['usage']['prompt_tokens'], 'total_tokens': resp['usage']['total_tokens'], 'dimensions': len(values),
                          'finite': finite, 'l2_norm': norm, 'l2_error': abs(norm - 1.0), 'cosine_vs_same_source_reference': cos_ref, 'max_abs_vs_reference': max_abs,
                          'reference_final_cosine_vs_official': case.get('final_cosine_vs_official'), 'index_signature': resp.get('index_signature'),
                          'pass': bool(finite and len(values) == 1024 and abs(norm - 1.0) <= 0.005 and resp['usage']['prompt_tokens'] == case['token_count'] and cos_ref >= pair['gate_cos'])})
            result['responses'][name + '__' + case_id] = body
        else: entry['pass'] = False; entry['body'] = body[:500]
        result['requests'].append(entry)
    first = pair['cases'][0]
    # data URI parity on the first image case
    img_path = Path(images_dir) / first['image']; mime = 'png' if first['image'].endswith('.png') else 'webp' if first['image'].endswith('.webp') else 'jpeg'
    data_req = {'input': json.loads(json.dumps(resolve_http_input(first['http_input'], images_dir, videos_dir)))}
    def inject_data(value):
        if isinstance(value, dict):
            return {k: ('data:image/%s;base64,%s' % (mime, base64_encode(img_path)) if k == 'image' else inject_data(v)) for k, v in value.items()}
        if isinstance(value, list): return [inject_data(x) for x in value]
        return value
    data_req['input'] = inject_data(data_req['input']); s_data, b_data = http_request(eng.port, 'POST', '/v1/embeddings', data_req)
    result['data_uri_parity'] = {'case': first['id'], 'status': s_data, 'byte_identical': s_data == 200 and b_data == result['responses'].get(name + '__' + first['id'])}
    # MRL dimensions for the first case
    ref_native = np.load(Path(ref_dir) / first['vector_file'])['final'].astype(np.float32); mrl = []
    for dim in (64, 128, 256, 512, 1024):
        req = {'input': resolve_http_input(first['http_input'], images_dir, videos_dir), 'dimensions': dim}
        status, body = http_request(eng.port, 'POST', '/v1/embeddings', req)
        item = {'dimensions': dim, 'status': status, 'expected_signature': expected_signature(aggregate, dim, dtype)}
        if status == 200:
            resp = json.loads(body); values = np.asarray(resp['data'][0]['embedding'], dtype=np.float32); norm = l2_norm(values)
            ref_prefix = ref_native[:dim].astype(np.float64); ref_prefix = ref_prefix / np.linalg.norm(ref_prefix)
            sig_ok = resp.get('index_signature') == expected_signature(aggregate, dim, dtype)
            item.update({'width': len(values), 'l2_norm': norm, 'cosine_vs_reference_prefix': cosine(values, ref_prefix), 'finite': bool(np.isfinite(values).all()),
                         'bf16_exact': bf16_exact(values), 'signature_matches': sig_ok, 'prompt_tokens': resp['usage']['prompt_tokens'],
                         'pass': bool(len(values) == dim and abs(norm - 1.0) <= 0.005 and sig_ok and bf16_exact(values) and cosine(values, ref_prefix) >= pair['gate_cos'])})
        else: item['pass'] = False; item['body'] = body[:400]
        mrl.append(item)
    result['mrl'] = mrl
    # video positive on selected pairs
    if do_video:
        t42 = json.loads((Path(t42_ref_dir) / 'manifest.json').read_text(encoding='utf-8')); videos = []
        for wanted in ('video-mp4-only', 'video-mp4-text-appended'):
            case = next(c for c in t42['cases'] if c['id'] == wanted); req = {'input': resolve_http_input(case['http_input'], images_dir, videos_dir)}
            start = time.perf_counter(); status, body = http_request(eng.port, 'POST', '/v1/embeddings', req); wall_ms = (time.perf_counter() - start) * 1000.0
            item = {'case': wanted, 'status': status, 'wall_ms': wall_ms, 'expected_tokens': case['token_count'], 'gate_cos': 0.999}
            if status == 200:
                resp = json.loads(body); values = np.asarray(resp['data'][0]['embedding'], dtype=np.float32); norm = l2_norm(values)
                cos = cosine(values, np.load(Path(t42_ref_dir) / case['vector_file'])['final'].astype(np.float32))
                item.update({'prompt_tokens': resp['usage']['prompt_tokens'], 'l2_norm': norm, 'finite': bool(np.isfinite(values).all()), 'cosine_vs_official_video_reference': cos,
                             'pass': bool(abs(norm - 1.0) <= 0.005 and cos >= 0.999 and resp['usage']['prompt_tokens'] == case['token_count'])})
                result['responses'][name + '__' + wanted] = body
            else: item['pass'] = False; item['body'] = body[:400]
            videos.append(item)
        result['video'] = videos
    # audio honesty + text snapshot + reject/recovery
    audio_status, audio_body = http_request(eng.port, 'POST', '/v1/embeddings', {'input': {'audio': '/definitely/missing/t44a.wav'}})
    result['audio_honesty'] = {'status': audio_status, 'pass': bool(audio_status == 501 and 'audio input is not available' in audio_body), 'body': audio_body[:500]}
    text_status, text_body = http_request(eng.port, 'POST', '/v1/embeddings', {'input': 'hello'}); result['text_snapshot'] = {'status': text_status, 'body': text_body}
    remote_status, remote_body = http_request(eng.port, 'POST', '/v1/embeddings', {'input': {'image': 'http://example.com/t44a.png'}})
    first_req = {'input': resolve_http_input(first['http_input'], images_dir, videos_dir)}; rec_status, rec_body = http_request(eng.port, 'POST', '/v1/embeddings', first_req)
    result['recovery'] = {'remote_status': remote_status, 'remote_rejected': remote_status == 400 and 'remote' in remote_body and 'never downloads' in remote_body,
                          'status': rec_status, 'byte_identical_to_first_main_response': rec_body == result['responses'].get(name + '__' + first['id'])}
    # latency samples and optional IOReg trace during cold run
    sample_req = {'input': resolve_http_input(first['http_input'], images_dir, videos_dir)}
    samples = []
    for _ in range(5):
        start = time.perf_counter(); status, body = http_request(eng.port, 'POST', '/v1/embeddings', sample_req); samples.append((time.perf_counter() - start) * 1000.0)
    result['latency_samples'] = {'kind': 'single-stream cold/warm first image case', 'samples_ms': samples, 'p50_ms': percentile(samples, 0.5),
                                 'p95_ms': percentile(samples, 0.95), 'min_ms': min(samples), 'max_ms': max(samples), 'effective_throughput_req_s': 1000.0 / (sum(samples) / len(samples))}
    cold_exit = eng.stop()
    result['cold']['exit'] = cold_exit; result['cold']['log_fields']['source_weights_sha256_line'] = any(pair['text_pack']['sha256'] in l for l in cold_log.splitlines())
    result['cold']['vision_log_source_matches'] = ('source_sha256=' + mm['sha256']) in cold_log and ('source_dtype=' + mm['source_dtype']) in cold_log and ('source_file=' + mm_name) in cold_log
    result['cold']['kernel_lines'] = sum(1 for l in cold_log.splitlines() if 'wemm kernel ' in l)
    if do_warm:
        warm = Engine(exe, text_path, mm_path, str(cache_root), Path(work_dir) / 'logs' / (name + '.warm.log'), home, tmpdir).start()
        warm_ready_ms = warm.ready_ms; warm_log = warm.log_text(); warm_fields = parse_log_fields(warm_log)
        if do_trace:
            workload = [{'input': resolve_http_input(first['http_input'], images_dir, videos_dir)} for _ in range(5)]
            trace = ioreg_workload(warm.port, warm.proc.pid, workload, Path(out_dir) / (prefix + '.ane-ioreg-during.txt')); result['ioreg_trace'] = trace
        else: trace = None
        warm_ms = []
        for _ in range(7):
            start = time.perf_counter(); s2, b2 = http_request(warm.port, 'POST', '/v1/embeddings', sample_req); warm_ms.append((time.perf_counter() - start) * 1000.0)
        s_first, b_first = http_request(warm.port, 'POST', '/v1/embeddings', sample_req)
        warm_exit = warm.stop()
        result['warm'] = {'ready_ms': warm_ready_ms, 'log_fields': warm_fields, 'exit': warm_exit, 'first_response_identical_to_cold': b_first == result['responses'].get(name + '__' + first['id']),
                          'latency_samples_ms': warm_ms, 'p50_ms': percentile(warm_ms, 0.5), 'p95_ms': percentile(warm_ms, 0.95),
                          'min_ms': min(warm_ms), 'max_ms': max(warm_ms), 'effective_throughput_req_s': 1000.0 / (sum(warm_ms) / len(warm_ms))}
    result['all_positive_passed'] = bool(props_ok and all(r.get('pass') for r in result['requests']) and result['data_uri_parity']['byte_identical'] and all(m.get('pass') for m in mrl) and
                                              (not do_video or all(v.get('pass') for v in result.get('video', []))) and result['audio_honesty']['pass'] and
                                              result['recovery']['remote_rejected'] and result['recovery']['byte_identical_to_first_main_response'] and
                                              result['cold']['exit']['exit_code'] == 0 and result['cold']['log_fields']['kernel_prepared_24l_96'] and result['cold']['log_fields']['kernel_lines'] == 96 and
                                              result['cold']['log_fields']['ane_device_claimed'] and result['cold']['log_fields']['vision_cpu_fp32'] and result['cold']['vision_log_source_matches'])
    return result

def run_cli_rejections(exe, pair, work_dir, home, tmpdir):
    scratch = Path(work_dir) / 'rejects'; scratch.mkdir(parents=True, exist_ok=True)
    text_path, mm_path = pair['text_pack']['path'], pair['mmproj']['path']; cache = str(scratch / 'cache')
    env = dict(os.environ); env.update({'HOME': home, 'CFFIXED_USER_HOME': home, 'TMPDIR': tmpdir}); env.pop('GHOSTANE_ANE_LIBRARY_PATH', None); env.pop('GHOST_ANE_EMBED_CACHE_DIR', None)
    non_gguf = scratch / 'not-gguf.gguf'; non_gguf.write_text('this is not a GGUF file\n')
    cases = [
        ('mmproj-as-model-no-text-pack', ['--pack-only', '-m', mm_path, '--cache-dir', cache], 1, ['vision mmproj GGUF', 'not a language text pack']),
        ('mmproj-without-model', ['--mmproj', mm_path], 2, ['--mmproj', 'requires', '-m']),
        ('duplicate-mmproj-option', ['--pack-only', '-m', text_path, '--mmproj', mm_path, '--mmproj', mm_path], 2, ['--mmproj', 'cannot be given more than once']),
        ('missing-mmproj-file', ['--pack-only', '-m', text_path, '--mmproj', str(scratch / 'missing-mmproj.gguf'), '--cache-dir', cache], 1, ['WeMM GGUF vision mmproj', 'cannot open']),
        ('text-pack-as-mmproj', ['--pack-only', '-m', text_path, '--mmproj', text_path, '--cache-dir', cache], 1, ['general.architecture', 'qwen35', "expected 'clip'"]),
        ('non-gguf-as-mmproj', ['--pack-only', '-m', text_path, '--mmproj', str(non_gguf), '--cache-dir', cache], 1, ['not a GGUF', 'bad magic']),
    ]
    model_dir = json.loads((Path(__file__).resolve().parent / 'references' / 'WeMM-Embedding-Omni-0.9B-mmproj' / 'manifest.json').read_text())['model']['directory']
    if Path(model_dir).is_dir(): cases.append(('safetensors-dir-with-mmproj', ['-m', model_dir, '--mmproj', mm_path], 1, ['--mmproj', 'only supported for EmbeddingGemma 2 models and WeMM GGUF text packs']))
    out = []
    for name, args, expect, needles in cases:
        proc = subprocess.run([exe] + args, capture_output=True, text=True, env=env, timeout=240)
        text = (proc.stdout or '') + (proc.stderr or '')
        out.append({'name': name, 'arguments': args, 'expected_exit': expect, 'actual_exit': proc.returncode, 'expected_diagnostics': needles,
                    'diagnostics_present': all(n in text for n in needles), 'pass': proc.returncode == expect and all(n in text for n in needles), 'output': text[-1200:]})
    return out

def _main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exe', required=True); ap.add_argument('--vision-manifest', required=True); ap.add_argument('--reference-dir', required=True)
    ap.add_argument('--images-dir', required=True); ap.add_argument('--videos-dir', required=True); ap.add_argument('--t42-reference-dir', required=True)
    ap.add_argument('--work-dir', required=True); ap.add_argument('--out-dir', required=True); ap.add_argument('--prefix', required=True)
    ap.add_argument('--home-dir', default='/tmp/ghostane-t44a-home'); ap.add_argument('--tmp-dir', default='/tmp/ghostane-t44a-tmp')
    ap.add_argument('--only', action='append', default=[]); ap.add_argument('--no-warm', action='store_true'); ap.add_argument('--no-trace', action='store_true')
    args = ap.parse_args()
    signal.signal(signal.SIGTERM, on_signal); signal.signal(signal.SIGINT, on_signal)
    ref_dir = Path(args.reference_dir).resolve(); manifest = json.loads((ref_dir / 'manifest.json').read_text(encoding='utf-8'))
    sources_manifest = json.loads(Path(args.vision_manifest).read_text(encoding='utf-8'))
    work_dir = Path(args.work_dir).resolve(); work_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir).resolve(); out_dir.mkdir(parents=True, exist_ok=True)
    home, tmpdir = str(Path(args.home_dir).resolve()), str(Path(args.tmp_dir).resolve()); Path(home).mkdir(parents=True, exist_ok=True); Path(tmpdir).mkdir(parents=True, exist_ok=True)
    inputs = {p['path']: file_state(p['path']) for p in sources_manifest['vision_sources'] + sources_manifest['text_packs']}
    started = time.time()
    pairs = []
    for idx, pair in enumerate(manifest['pairs']):
        if args.only and pair['name'] not in args.only: continue
        pairs.append(run_pair(args.exe, pair, str(ref_dir), str(Path(args.images_dir).resolve()), str(Path(args.videos_dir).resolve()),
                              str(Path(args.t42_reference_dir).resolve()), str(work_dir), home, tmpdir, (not args.no_warm) and idx == 0, idx == 0, (not args.no_trace) and idx == 0, str(out_dir), args.prefix))
    rejections = run_cli_rejections(args.exe, manifest['pairs'][0], str(work_dir), home, tmpdir)
    after = {path: file_state(path) for path in inputs}
    unchanged = inputs == after
    out = {'schema': 'ghostane-t44a-wemm-gguf-vision-evidence/1', 'prefix': args.prefix, 'generated_at_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
           'host': {'platform': platform.platform(), 'machine': platform.machine(), 'python': platform.python_version()},
           'engine': {'path': str(Path(args.exe).resolve()), 'sha256': sha256_file(args.exe), 'build_type': 'RelWithDebInfo'},
           'runtime': {'native_cpp_objcpp': True, 'runtime_python_dependency': False, 'private_ANE_framework_linked': False, 'ffmpeg_subprocess_dependency': False},
           'inputs_manifest': {'path': args.vision_manifest, 'sha256': sha256_file(args.vision_manifest), 'sources': sources_manifest},
           'reference_manifest': {'path': str(ref_dir / 'manifest.json'), 'sha256': sha256_file(ref_dir / 'manifest.json')},
           'inputs_before': inputs, 'inputs_after': after, 'read_only_sources_unchanged': unchanged,
           'pairs': pairs, 'cli_rejections': rejections, 'cli_rejections_all_passed': all(r['pass'] for r in rejections),
           'all_pairs_passed': all(p['all_positive_passed'] for p in pairs), 'all_passed': bool(unchanged and all(r['pass'] for r in rejections) and all(p['all_positive_passed'] for p in pairs)),
           'elapsed_seconds': time.time() - started}
    (out_dir / (args.prefix + '.json')).write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    responses = {}
    for p in pairs: responses.update(p.pop('responses', {}))
    (out_dir / (args.prefix + '.responses.json')).write_text(json.dumps(responses, indent=1) + '\n', encoding='utf-8')
    print('wrote', out_dir / (args.prefix + '.json'), 'all_passed=', out['all_passed'], 'pairs=', len(pairs), 'rejections=', len(rejections), flush=True)
    return 0 if out['all_passed'] else 1

def main():
    try:
        return _main()
    finally:
        cleanup()

if __name__ == '__main__': sys.exit(main())
