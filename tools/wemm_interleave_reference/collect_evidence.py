#!/usr/bin/env python3
"""Collect reproducible T43b WeMM 0.9B interleaved image/audio/text evidence.

External acceptance tooling only (never imported by ghost-ane-embed). Starts
the real native binary through its public CLI, drives only HTTP /health,
/props, /v1/models and POST /v1/embeddings, records cold+warm cache starts,
ordered flat parts, messages content parts (incl. OpenAI input_audio/image_url),
nested message batches, path/data-URI equality, official PyTorch FP32 cosine,
MRL 64..1024, explicit 400 rejections and recovery, latency samples, per-request
device/timing logs and hashes into --out-dir/--prefix.*.
"""
from __future__ import annotations
import argparse, base64, datetime, hashlib, json, os, platform, re, signal, socket, subprocess, sys, tempfile, time, urllib.error, urllib.request
from pathlib import Path
import numpy as np


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def free_port():
    s = socket.socket(); s.bind(('127.0.0.1', 0)); p = s.getsockname()[1]; s.close(); return p

def read_tail(path, offset=0):
    with open(path, 'rb') as f:
        f.seek(offset); data = f.read(); return data.decode('utf-8', 'replace'), offset + len(data)

class Service:
    def __init__(self, args, cache_dir, home, log_path, port):
        self.args = args; self.cache_dir = cache_dir; self.home = home; self.log_path = log_path; self.port = port
        self.proc = None; self.offset = 0
    def start(self):
        os.makedirs(self.home, exist_ok=True)
        env = dict(os.environ); env.update(HOME=self.home, CFFIXED_USER_HOME=self.home, TMPDIR=self.home)
        env.pop('GHOSTANE_ANE_LIBRARY_PATH', None)
        self.out = open(str(self.log_path).replace('.log', '.stdout'), 'wb')
        self.err = open(self.log_path, 'wb')
        cmd = [self.args.binary, '-m', self.args.model_dir, '--host', '127.0.0.1', '--port', str(self.port), '--cache-dir', self.cache_dir]
        self.command = cmd
        self.proc = subprocess.Popen(cmd, stdout=self.out, stderr=self.err, env=env)
        self.t0 = time.monotonic()
    def request(self, method, path, body=None, timeout=600):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(f'http://127.0.0.1:{self.port}{path}', data=data, method=method,
                                     headers={'Content-Type': 'application/json'} if data is not None else {})
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read(); status = r.status
        except urllib.error.HTTPError as e:
            raw = e.read(); status = e.code
        except Exception as e:
            return {'status': 0, 'body': '', 'error': repr(e), 'wall_ms': (time.monotonic() - t0) * 1000}
        return {'status': status, 'body': raw.decode('utf-8'), 'wall_ms': (time.monotonic() - t0) * 1000}
    def new_log_text(self):
        text, self.offset = read_tail(self.log_path, self.offset); return text
    def stop(self):
        if self.proc is None: return None
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try: self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired: self.proc.kill(); self.proc.wait()
        self.out.close(); self.err.close()
        return self.proc.returncode


def start_ready(args, cache_dir, home_dir, log_path, max_attempts=5, max_ready_seconds=480):
    attempts = []
    for attempt in range(1, max_attempts + 1):
        svc = Service(args, cache_dir, os.path.join(home_dir, f'home-{attempt}'), log_path, free_port())
        svc.start(); loading_samples = 0; ready = False; first_loading = None; loading_reject = None
        while time.monotonic() - svc.t0 < max_ready_seconds:
            if svc.proc.poll() is not None: break
            r = svc.request('GET', '/health', timeout=5)
            if r['status'] == 503:
                loading_samples += 1
                if first_loading is None:
                    first_loading = {'http_status': r['status'], 'body': r['body']}
                    loading_reject = svc.request('POST', '/v1/embeddings', {'input': 'hello'}, timeout=30)
            elif r['status'] == 200:
                ready = True; break
            time.sleep(0.025)
        ready_ms = (time.monotonic() - svc.t0) * 1000.0
        if ready:
            return svc, {'attempt': attempt, 'ready_ms': ready_ms, 'loading_samples': loading_samples,
                         'first_loading': first_loading, 'loading_embed_reject': loading_reject}
        rc = svc.stop(); log = Path(log_path).read_text(errors='replace')
        attempts.append({'attempt': attempt, 'exit_code': rc, 'ready_ms': ready_ms, 'reason': log[-800:]})
        if 'no ANE resources' not in log and 'ANECCompile' not in log: break
        time.sleep(3)
    raise RuntimeError(f'service failed to become ready: {attempts}')


def mime_for(name):
    n = name.lower()
    if n.endswith('.png'): return 'image/png'
    if n.endswith(('.jpg', '.jpeg')): return 'image/jpeg'
    if n.endswith('.webp'): return 'image/webp'
    return 'audio/wav'

def source_for(media_item, images_dir, audio_dir, data_uri=False):
    kind = media_item['type']; file = media_item['file']
    full = (Path(images_dir if kind == 'image' else audio_dir) / file).resolve()
    if not data_uri: return str(full)
    raw = full.read_bytes()
    return 'data:' + mime_for(file) + ';base64,' + base64.b64encode(raw).decode('ascii')

def resolve_input(case, images_dir, audio_dir, data_uri=False):
    tmpl = case['http_input_template']
    if isinstance(tmpl, str): return tmpl
    media = case['media']; cursor = 0; out = []
    for part in tmpl:
        obj = {}
        for k, v in part.items():
            if k in ('image', 'audio') and v == '__MEDIA__':
                obj[k] = source_for(media[cursor], images_dir, audio_dir, data_uri); cursor += 1
            else:
                obj[k] = v
        out.append(obj)
    assert cursor == len(media)
    return out

def request_body(case, images_dir, audio_dir, data_uri=False, dimensions=0):
    body = {'input': resolve_input(case, images_dir, audio_dir, data_uri)}
    if dimensions: body['dimensions'] = dimensions
    return body

def build_messages_group(case, images_dir, audio_dir, openai_audio=False, openai_image=False):
    media = case['media']; cursor = 0; content = []
    for part in case['http_input_template']:
        if 'text' in part:
            content.append({'type': 'text', 'text': part['text']})
        elif 'image' in part:
            src = source_for(media[cursor], images_dir, audio_dir, True); cursor += 1
            if openai_image: content.append({'type': 'image_url', 'image_url': {'url': src}})
            else: content.append({'type': 'image', 'image': src})
        elif 'audio' in part:
            m = media[cursor]; cursor += 1
            if openai_audio:
                raw = (Path(audio_dir) / m['file']).read_bytes()
                content.append({'type': 'input_audio', 'input_audio': {'data': base64.b64encode(raw).decode('ascii'), 'format': 'wav'}})
            else:
                content.append({'type': 'audio', 'audio': source_for(m, images_dir, audio_dir, True)})
    return [{'role': 'user', 'content': content}]

def parse_kv(text):
    out = {}
    for m in re.finditer(r'([A-Za-z0-9_]+)=("[^"]*"|\S+)', text):
        value = m.group(2).strip('"')
        try: out[m.group(1)] = float(value) if ('.' in value or 'e' in value.lower()) else int(value)
        except ValueError: out[m.group(1)] = value
    return out

def extract_log_fields(text):
    out = {}
    def last(pattern):
        found = re.findall(pattern, text); return found[-1] if found else None
    for key, pattern in (
        ('ane_trunk_prepared', r'wemm ANE trunk prepared: (.*)'),
        ('vision_tower', r'wemm vision tower: (.*)'),
        ('audio_tower', r'wemm audio tower: (.*)'),
        ('ane_quant', r'wemm ane quant: (.*)'),
    ):
        line = last(pattern)
        if line: out[key] = parse_kv(line)
    images = re.findall(r'wemm interleave image ok: (.*)', text)
    audios = re.findall(r'wemm interleave audio ok: (.*)', text)
    reqs = re.findall(r'wemm interleave request ok: (.*)', text)
    out['interleave_image_lines'] = [parse_kv(x) for x in images]
    out['interleave_audio_lines'] = [parse_kv(x) for x in audios]
    out['interleave_request_lines'] = [parse_kv(x) for x in reqs]
    if images: out['last_interleave_image_ok'] = parse_kv(images[-1]); out['last_interleave_image_ok_raw'] = images[-1]
    if audios: out['last_interleave_audio_ok'] = parse_kv(audios[-1]); out['last_interleave_audio_ok_raw'] = audios[-1]
    if reqs: out['last_interleave_request_ok'] = parse_kv(reqs[-1]); out['last_interleave_request_ok_raw'] = reqs[-1]
    text_reqs = re.findall(r'wemm request ok: (.*)', text)
    if text_reqs: out['last_text_request_ok'] = parse_kv(text_reqs[-1]); out['last_text_request_ok_raw'] = text_reqs[-1]
    return out

def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def params(values):
    a = np.asarray(values, dtype=np.float64)
    return {'samples': int(len(a)), 'min': float(a.min()), 'p50': float(np.percentile(a, 50)),
            'p95': float(np.percentile(a, 95)), 'p99': float(np.percentile(a, 99)), 'mean': float(a.mean()),
            'max': float(a.max()), 'single_stream_effective_rps': float(1.0 / (a.mean() / 1000.0))}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--binary', required=True); ap.add_argument('--model-dir', required=True)
    ap.add_argument('--reference-dir', required=True); ap.add_argument('--images-dir', required=True)
    ap.add_argument('--audio-dir', required=True); ap.add_argument('--work-dir', required=True)
    ap.add_argument('--out-dir', required=True); ap.add_argument('--prefix', default='t43b-wemm-omni-interleave')
    ap.add_argument('--samples', type=int, default=5); ap.add_argument('--long-samples', type=int, default=2)
    ap.add_argument('--cache-dir', default=''); ap.add_argument('--max-ready-seconds', type=int, default=480)
    ap.add_argument('--without-audio-model-dir', default=''); ap.add_argument('--without-vision-model-dir', default='')
    args = ap.parse_args()
    now = datetime.datetime.now(datetime.timezone.utc); stamp = now.strftime('%Y%m%dT%H%M%SZ')
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir); work_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir or str(work_dir / ('cache-' + stamp))
    if not args.cache_dir and os.path.exists(cache_dir): raise RuntimeError(f'cold cache directory already exists: {cache_dir}')
    home_dir = os.path.join(tempfile.gettempdir(), 'ghostane-t43b-evidence-home-' + stamp); os.makedirs(home_dir, exist_ok=True)
    manifest = json.loads((Path(args.reference_dir) / 'manifest.json').read_text())
    cases = {c['id']: c for c in manifest['cases']}
    ref_vectors = {c['id']: np.load(Path(args.reference_dir) / c['vector_file']) for c in manifest['cases']}
    report = {
        'task': 'GhostAneEmbed #57 [T43b] Omni 图音文交错', 'tree': 'tree-612fa460725aa93b', 'issue_task': 'issue-57',
        'collected_at_utc': now.isoformat(), 'host': platform.platform(), 'machine': platform.machine(),
        'python_external_only': platform.python_version(), 'binary': str(Path(args.binary).resolve()),
        'binary_sha256': sha256_file(Path(args.binary)), 'model_dir': args.model_dir, 'cache_dir': cache_dir,
        'reference_dir': args.reference_dir, 'reference_manifest_sha256': sha256_file(Path(args.reference_dir) / 'manifest.json'),
        'images_dir': args.images_dir, 'audio_dir': args.audio_dir, 'samples_per_case': args.samples,
        'long_samples_per_multi_audio_case': args.long_samples,
        'reference_summary': {
            'model_id': manifest['model_id'], 'reference_device': manifest['reference_device'],
            'reference_dtype': manifest['reference_dtype'], 'torch': manifest['torch'],
            'transformers': manifest['transformers'], 'cases': len(manifest['cases']),
            'rules': manifest['rules'], 'source_files': manifest['source_files'],
            'cases': {c['id']: {k: c[k] for k in ('mode', 'canonical_text', 'official_text', 'token_count',
                         'image_grid_thw', 'image_tokens', 'audio_lengths', 'audio_tokens', 'audio_chunks',
                         'block_order', 'media', 'vector_sha256', 'input_ids_sha256')} for c in manifest['cases']},
        },
    }
    responses = {'cold': {'cases': {}}, 'messages': {}, 'nested_batches': {}, 'mrl': {}, 'warm': {}}
    # ---- cold run: brand-new prepared cache directory ----
    log_cold = out_dir / (args.prefix + '.service-cold.log')
    svc, cold_info = start_ready(args, cache_dir, home_dir, str(log_cold), max_ready_seconds=args.max_ready_seconds)
    cold_started = time.monotonic()
    report['cold_start'] = cold_info; report['cold_start']['command'] = svc.command
    cold_log = log_cold.read_text(errors='replace'); report['cold_start']['log_fields'] = extract_log_fields(cold_log)
    props = svc.request('GET', '/props'); props_again = svc.request('GET', '/props'); models = svc.request('GET', '/v1/models')
    report['capabilities'] = {'props_status': props['status'], 'props': json.loads(props['body']),
                              'props_repeat_byte_identical': props['body'] == props_again['body'],
                              'models_status': models['status'], 'models': json.loads(models['body'])}
    text_before = svc.request('POST', '/v1/embeddings', {'input': 'hello'})
    report['text_only_before'] = {'status': text_before['status'], 'sha256': hashlib.sha256(text_before['body'].encode()).hexdigest()}
    first_case_body = None; body_by_id = {}
    for case in manifest['cases']:
        cid = case['id']; local_req = request_body(case, args.images_dir, args.audio_dir, False)
        svc.new_log_text()  # drain previous case URI/latency logs so per-request counts are exact
        local = svc.request('POST', '/v1/embeddings', local_req)
        if local['status'] != 200: raise RuntimeError(f'{cid} local failed {local["status"]} {local["body"][:300]}')
        logs = extract_log_fields(svc.new_log_text())
        body_by_id[cid] = local['body']; body_by_id[cid + '::request'] = local_req
        d = json.loads(local['body']); v = np.asarray(d['data'][0]['embedding'], dtype=np.float64)
        ref = ref_vectors[cid]['final'].astype(np.float64)
        cos = cosine(v, ref); norm = float(np.linalg.norm(v)); finite = bool(np.isfinite(v).all())
        exp_images = sum(1 for m in case['media'] if m['type'] == 'image')
        exp_audios = sum(1 for m in case['media'] if m['type'] == 'audio')
        standalone = exp_audios > 0 and exp_images == 0
        metrics = {
            'status': local['status'], 'dimensions': len(v), 'finite': finite, 'l2_norm': norm,
            'l2_norm_error': abs(norm - 1.0), 'cosine_vs_official_fp32': cos,
            'max_abs_vs_official': float(np.max(np.abs(v - ref))) if len(v) == len(ref) else None,
            'cosine_threshold': 0.999, 'usage': d['usage'], 'expected_token_count': case['token_count'],
            'expected_image_grid_thw': case['image_grid_thw'], 'expected_image_tokens': case['image_tokens'],
            'expected_audio_lengths': case['audio_lengths'], 'expected_audio_tokens': case['audio_tokens'],
            'expected_block_order': case['block_order'], 'wall_ms': local['wall_ms'], 'server_log': logs,
        }
        req_ok = False
        if exp_images == 0 and exp_audios == 0:
            tk = logs.get('last_text_request_ok') or {}
            req_ok = int(tk.get('tokens', -1)) == case['token_count'] and int(tk.get('dim', -1)) == 1024
            metrics['server_text_request_ok'] = tk
        elif logs.get('last_interleave_request_ok'):
            rk = logs['last_interleave_request_ok']
            req_ok = (int(rk.get('tokens', -1)) == case['token_count'] and int(rk.get('images', -1)) == exp_images
                      and int(rk.get('audios', -1)) == exp_audios
                      and int(rk.get('image_tokens', -1)) == sum(case['image_tokens'])
                      and int(rk.get('audio_tokens', -1)) == sum(case['audio_lengths'])
                      and str(rk.get('standalone_audio', '')) == ('true' if standalone else 'false')
                      and rk.get('text_trunk_device') == 'privateANE+CPU'
                      and rk.get('vision_device') == 'cpu' and rk.get('audio_device') == 'cpu'
                      and rk.get('text_profile') == 'ane-fp16+cpu-fp32')
            metrics['server_devices'] = {'text_trunk_device': rk.get('text_trunk_device'), 'text_profile': rk.get('text_profile'),
                                        'vision_device': rk.get('vision_device'), 'vision_profile': rk.get('vision_profile'),
                                        'audio_device': rk.get('audio_device'), 'audio_profile': rk.get('audio_profile'),
                                        'images': rk.get('images'), 'audios': rk.get('audios'),
                                        'image_tokens': rk.get('image_tokens'), 'audio_tokens': rk.get('audio_tokens'),
                                        'standalone_audio': rk.get('standalone_audio'), 'chunks': rk.get('chunks'),
                                        'ane_layers': rk.get('ane_layers'), 'ane_kernels': rk.get('ane_kernels')}
        metrics['server_request_fields_match_expected'] = req_ok
        metrics['server_image_log_count'] = len(logs.get('interleave_image_lines', []))
        metrics['server_audio_log_count'] = len(logs.get('interleave_audio_lines', []))
        metrics['passed'] = bool(finite and len(v) == 1024 and cos >= 0.999 and abs(norm - 1.0) <= 0.005
                                 and d['usage']['prompt_tokens'] == case['token_count']
                                 and d['usage']['total_tokens'] == case['token_count']
                                 and req_ok and metrics['server_image_log_count'] == exp_images
                                 and metrics['server_audio_log_count'] == exp_audios)
        if first_case_body is None: first_case_body = local['body']
        uri_req = request_body(case, args.images_dir, args.audio_dir, True)
        other = svc.request('POST', '/v1/embeddings', uri_req)
        metrics['data_uri_status'] = other['status']
        metrics['path_and_data_uri_byte_identical'] = other['body'] == local['body']
        metrics['data_uri_wall_ms'] = other['wall_ms']
        metrics['passed'] = bool(metrics['passed'] and other['status'] == 200 and other['body'] == local['body'])
        responses['cold']['cases'][cid] = {'local_request': local_req, 'local_response': local['body'],
                                            'data_uri_request': uri_req, 'data_uri_response': other['body']}
        count = args.long_samples if case['audio_tokens'] >= 300 else args.samples
        wall = []
        for _ in range(count):
            r = svc.request('POST', '/v1/embeddings', local_req)
            if r['status'] != 200 or r['body'] != local['body']: raise RuntimeError(f'{cid} latency sample mismatch status={r["status"]}')
            wall.append(r['wall_ms'])
        metrics['latency_ms'] = params(wall)
        report.setdefault('cases', []).append({'id': cid, 'mode': case['mode'], 'media': case['media'],
            'canonical_text': case['canonical_text'], 'token_count': case['token_count'],
            'image_grid_thw': case['image_grid_thw'], 'image_tokens': case['image_tokens'],
            'audio_lengths': case['audio_lengths'], 'audio_tokens': case['audio_tokens'],
            'block_order': case['block_order'], 'metrics': metrics})
    # MRL dims on the first interleaved image+audio case
    first = manifest['cases'][0]; ref = ref_vectors[first['id']]['final'].astype(np.float64)
    mrl_rows = []
    for dim in (64, 128, 256, 512, 1024):
        req = request_body(first, args.images_dir, args.audio_dir, False, dim)
        r = svc.request('POST', '/v1/embeddings', req); d = json.loads(r['body'])
        v = np.asarray(d['data'][0]['embedding'], dtype=np.float64); lead = ref[:dim]; lead = lead / np.linalg.norm(lead)
        cos_d = cosine(v, lead)
        ok = bool(r['status'] == 200 and len(v) == dim and np.isfinite(v).all() and cos_d >= 0.999
                  and abs(np.linalg.norm(v) - 1.0) <= 0.005 and d['usage']['prompt_tokens'] == first['token_count'] and d['dimensions'] == dim)
        if dim == 1024: ok = ok and r['body'] == body_by_id[first['id']]
        mrl_rows.append({'case': first['id'], 'dimensions': dim, 'status': r['status'], 'response_dimensions': len(v),
                         'cosine_vs_official_leading_d': cos_d, 'l2_norm': float(np.linalg.norm(v)), 'passed': ok})
        responses['mrl'][str(dim)] = {'request': req, 'response': r['body']}
    report['mrl'] = {'rows': mrl_rows, 'passed': all(x['passed'] for x in mrl_rows)}

    # Messages single groups and OpenAI-style parts
    messages_checks = []
    def record_message(name, expected_case, body):
        r = svc.request('POST', '/v1/embeddings', body)
        ok = r['status'] == 200 and r['body'] == body_by_id[expected_case]
        messages_checks.append({'name': name, 'request': body, 'expected_case': expected_case,
                                'expected': {'http_status': 200, 'byte_identical_to_flat_case': expected_case},
                                'actual': {'http_status': r['status'], 'response': r['body']},
                                'passed': bool(ok)})
        responses['messages'][name] = {'request': body, 'response': r['body']}
        return ok
    c1 = cases['interleave-image-text-audio']; c2 = cases['interleave-audio-text-image']
    msg_c1 = {'messages': [build_messages_group(c1, args.images_dir, args.audio_dir, False, False)]}
    msg_c2_openai = {'messages': [build_messages_group(c2, args.images_dir, args.audio_dir, True, True)]}
    messages_ok = record_message('single-group-image-text-audio-native-parts', c1['id'], msg_c1)
    messages_ok = record_message('single-group-audio-text-image-openai-input-audio-and-image-url', c2['id'], msg_c2_openai) and messages_ok

    # Nested message batches: each group is one independent vector
    nested_checks = []
    text_case = cases['text-plain-group']
    text_group = [{'role': 'user', 'content': text_case['canonical_text']}]
    nested_body = {'messages': [build_messages_group(c1, args.images_dir, args.audio_dir, False, False),
                                 text_group, build_messages_group(c2, args.images_dir, args.audio_dir, False, False)]}
    nr = svc.request('POST', '/v1/embeddings', nested_body); nok = nr['status'] == 200
    detail = {'groups': [c1['id'], text_case['id'], c2['id']], 'rows': []}
    if nok:
        d = json.loads(nr['body']); items = d['data']; nok = len(items) == 3
        expected_tokens = c1['token_count'] + text_case['token_count'] + c2['token_count']
        for g, (cid, item) in enumerate(zip(detail['groups'], items)):
            v = np.asarray(item['embedding'], dtype=np.float64)
            ref = ref_vectors[cid]['final'].astype(np.float64); cos = cosine(v, ref)
            single = json.loads(body_by_id[cid]); sv = np.asarray(single['data'][0]['embedding'], dtype=np.float64)
            max_diff = float(np.max(np.abs(v - sv))) if len(v) == len(sv) else None
            row_ok = bool(item['index'] == g and len(v) == 1024 and np.isfinite(v).all()
                          and abs(np.linalg.norm(v) - 1.0) <= 0.005 and cos >= 0.999 and max_diff is not None and max_diff <= 1e-6)
            nok = nok and row_ok
            detail['rows'].append({'group': g, 'case': cid, 'index': item['index'], 'cosine_vs_official': cos,
                                   'max_abs_vs_single_request': max_diff, 'l2_norm': float(np.linalg.norm(v)), 'passed': row_ok})
        nok = nok and d['usage']['prompt_tokens'] == expected_tokens and d['usage']['total_tokens'] == expected_tokens
        detail['expected_token_count_sum'] = expected_tokens; detail['actual_usage'] = d['usage']
    nested_checks.append({'name': 'nested-three-groups-interleaved-text-swapped', 'request': nested_body,
                          'expected': {'http_status': 200, 'samples': 3, 'one_vector_per_group': True},
                          'actual': {'http_status': nr['status'], 'detail': detail}, 'passed': bool(nok)})
    responses['nested_batches']['three-groups'] = {'request': nested_body, 'response': nr['body']}
    aud_case = cases['interleave-two-audios-standalone']
    nested2 = {'messages': [build_messages_group(aud_case, args.images_dir, args.audio_dir, False, False),
                            text_group]}
    nr2 = svc.request('POST', '/v1/embeddings', nested2); nok2 = nr2['status'] == 200; detail2 = {'groups': [aud_case['id'], text_case['id']], 'rows': []}
    if nok2:
        d = json.loads(nr2['body']); items = d['data']; nok2 = len(items) == 2
        for g, (cid, item) in enumerate(zip(detail2['groups'], items)):
            v = np.asarray(item['embedding'], dtype=np.float64); ref = ref_vectors[cid]['final'].astype(np.float64); cos = cosine(v, ref)
            row_ok = bool(item['index'] == g and cos >= 0.999 and np.isfinite(v).all())
            nok2 = nok2 and row_ok; detail2['rows'].append({'group': g, 'case': cid, 'cosine_vs_official': cos, 'passed': row_ok})
        exp = aud_case['token_count'] + text_case['token_count']
        nok2 = nok2 and d['usage']['prompt_tokens'] == exp; detail2['actual_usage'] = d['usage']; detail2['expected_token_count_sum'] = exp
    nested_checks.append({'name': 'nested-two-groups-standalone-two-audio-and-text', 'request': nested2,
                          'expected': {'http_status': 200, 'samples': 2, 'one_vector_per_group': True},
                          'actual': {'http_status': nr2['status'], 'detail': detail2}, 'passed': bool(nok2)})
    responses['nested_batches']['two-groups-audio-text'] = {'request': nested2, 'response': nr2['body']}

    # Rejections matrix
    img1 = str((Path(args.images_dir) / 'square_gradient_96x96.png').resolve())
    aud1 = str((Path(args.audio_dir) / 'tone440_0.8s.wav').resolve())
    aud2 = str((Path(args.audio_dir) / 'chord_1.6s.wav').resolve())
    corrupt_audio = work_dir / 'corrupt_audio.wav'; corrupt_audio.write_bytes(b'not a valid audio file')
    corrupt_image = work_dir / 'corrupt_image.png'; corrupt_image.write_bytes(b'not a valid image file')
    rejections = []
    def reject(name, req, needles, status=400):
        r = svc.request('POST', '/v1/embeddings', req)
        body = r['body']; ok = r['status'] == status and '"data"' not in body and all(n in body for n in needles)
        rejections.append({'name': name, 'request': req, 'expected': {'http_status': status, 'body_contains': needles, 'no_data': True},
                           'actual': {'http_status': r['status'], 'body': body}, 'passed': bool(ok)})
    reject('remote-image-http', {'input': [{'image': 'http://example.com/a.png'}, {'audio': aud1}]}, ['remote', 'never downloads'])
    reject('remote-image-https', {'input': [{'image': 'https://example.com/a.png'}, {'audio': aud1}]}, ['remote', 'never downloads'])
    reject('remote-audio-https', {'input': [{'image': img1}, {'audio': 'https://example.com/a.wav'}]}, ['remote', 'never downloads'])
    reject('missing-image', {'input': [{'image': '/definitely/missing/t43b.png'}, {'audio': aud1}]}, ['image input rejected', 'not found'])
    reject('missing-audio', {'input': [{'image': img1}, {'audio': '/definitely/missing/t43b.wav'}]}, ['audio input rejected', 'not found'])
    reject('corrupt-image-file', {'input': [{'image': str(corrupt_image)}, {'audio': aud1}]}, ['image input rejected'])
    reject('corrupt-audio-file', {'input': [{'image': img1}, {'audio': str(corrupt_audio)}]}, ['audio input rejected'])
    reject('corrupt-image-data-uri', {'input': [{'image': 'data:image/png;base64,bm90IGFuIGltYWdl'}, {'audio': aud1}]}, ['image input rejected'])
    reject('corrupt-audio-data-uri', {'input': [{'image': img1}, {'audio': 'data:audio/wav;base64,bm90IGFuIGF1ZGlv'}]}, ['audio input rejected'])
    reject('unsupported-audio-scheme', {'input': [{'image': img1}, {'audio': 'file:///tmp/t43b.wav'}]}, ['scheme'])
    reject('unsupported-image-scheme', {'input': [{'image': 'file:///tmp/t43b.png'}, {'audio': aud1}]}, ['scheme'])
    reject('empty-audio-source', {'input': [{'image': img1}, {'audio': ''}]}, ['empty'])
    reject('empty-image-source', {'input': [{'image': ''}, {'audio': aud1}]}, ['empty'])
    reject('explicit-image-placeholder-mismatch', {'input': [{'text': 'only one <|image|>'}, {'image': img1}, {'image': img1}]}, ['placeholder', '1', '2'])
    reject('explicit-audio-placeholder-mismatch', {'input': [{'text': 'one <|audio|> only'}, {'audio': aud1}, {'audio': aud2}]}, ['placeholder', '1', '2'])
    reject('placeholder-without-audio-source', {'input': [{'text': 'missing <|audio|>'}, {'image': img1}]}, ['placeholder', 'audio'])
    reject('placeholder-without-image-source', {'input': [{'text': 'missing <|image|>'}, {'audio': aud1}]}, ['placeholder', 'image'])
    reject('array-valued-single-image-field', {'input': {'image': [img1, img1], 'audio': aud1}}, ['multiple images'])
    reject('array-valued-single-audio-field', {'input': {'audio': [aud1, aud2], 'image': img1}}, ['multiple audio'])
    reject('non-raw-input-type-interleaved', {'input': [{'image': img1}, {'audio': aud1}], 'input_type': 'query'}, ['text-only'])
    reject('prompt-name-interleaved', {'input': [{'image': img1}, {'audio': aud1}], 'prompt_name': 'STS'}, ['text-only'])
    reject('messages-remote-audio', {'messages': [{'role': 'user', 'content': [{'type': 'audio', 'audio': 'https://example.com/a.wav'}]}]}, ['remote', 'never downloads'])
    reject('messages-missing-audio', {'messages': [{'role': 'user', 'content': [{'type': 'audio', 'audio': '/definitely/missing/t43b.wav'}]}]}, ['audio input rejected', 'not found'])
    reject('messages-missing-image', {'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 'x'}, {'type': 'image', 'image': '/definitely/missing/t43b.png'}]}]}, ['image input rejected', 'not found'])
    reject('messages-audio-missing-source', {'messages': [{'role': 'user', 'content': [{'type': 'audio'}]}]}, ['audio', 'requires'])
    reject('messages-input-audio-missing-format', {'messages': [{'role': 'user', 'content': [{'type': 'input_audio', 'input_audio': {'data': 'AA=='}}]}]}, ['format'])
    reject('messages-input-audio-unsafe-format', {'messages': [{'role': 'user', 'content': [{'type': 'input_audio', 'input_audio': {'data': 'AA==', 'format': 'wav;x'}}]}]}, ['unsupported characters'])
    reject('messages-placeholder-mismatch', {'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 'one <|image|>'}, {'type': 'image', 'image': img1}, {'type': 'image', 'image': img1}]}]}, ['placeholder', '1', '2'])
    reject('messages-video-part', {'messages': [{'role': 'user', 'content': [{'type': 'video', 'video': '/tmp/a.mp4'}]}]}, ["unsupported content part type 'video'"])
    reject('messages-file-part', {'messages': [{'role': 'user', 'content': [{'type': 'file', 'file': '/tmp/a.pdf'}]}]}, ["unsupported content part type 'file'"])
    reject('overlong-interleaved-input', {'input': [{'image': img1}, {'image': img1}, {'text': 'word ' * 40000}]}, ['too long', '32768'])
    report['rejections'] = rejections
    rec = svc.request('POST', '/v1/embeddings', body_by_id[first['id'] + '::request'])
    report['recovery'] = {'status': rec['status'], 'byte_identical_to_first_cold_response': rec['body'] == first_case_body}
    text_after = svc.request('POST', '/v1/embeddings', {'input': 'hello'})
    report['text_only_after'] = {'status': text_after['status'], 'byte_identical_to_before': text_after['body'] == text_before['body']}
    cold_rc = svc.stop(); report['cold_start']['exit_code'] = cold_rc
    report['cold_start']['total_run_ms'] = (time.monotonic() - cold_started) * 1000.0
    report['cold_start']['log_fields_after_requests'] = extract_log_fields(log_cold.read_text(errors='replace'))
    report['messages_single_groups'] = messages_checks; report['nested_batches'] = nested_checks

    # ---- warm hit run (same prepared-weight cache) ----
    log_warm = out_dir / (args.prefix + '.service-warm.log')
    warm_svc, warm_info = start_ready(args, cache_dir, home_dir, str(log_warm), max_attempts=3, max_ready_seconds=args.max_ready_seconds)
    report['warm_start'] = warm_info; report['warm_start']['command'] = warm_svc.command
    warm_log = log_warm.read_text(errors='replace'); report['warm_start']['log_fields'] = extract_log_fields(warm_log)
    wr = warm_svc.request('POST', '/v1/embeddings', body_by_id[first['id'] + '::request'])
    report['warm_start']['first_request_status'] = wr['status']; report['warm_start']['first_request_wall_ms'] = wr['wall_ms']
    report['warm_start']['first_request_byte_identical_to_cold'] = wr['body'] == first_case_body
    report['warm_start']['cache_hit_field'] = ('cache_hit=true' in warm_log)
    report['warm_start']['log_fields_after_first_request'] = extract_log_fields(warm_log + warm_svc.new_log_text())
    warm_rc = warm_svc.stop(); report['warm_start']['exit_code'] = warm_rc
    responses['warm'] = {'first_request': body_by_id[first['id'] + '::request'], 'first_response': wr['body']}
    # ---- optional missing-modality 501 probes on external read-only-source CoW clones ----
    report['missing_tower_probes'] = []
    responses['missing_tower'] = {}
    def missing_probe(label, mutated_model_dir, expected_error, expected_modalities, recovery_req, recovery_kind):
        if not mutated_model_dir: return True
        log_path = out_dir / (args.prefix + '.service-' + label + '.log')
        cache = str(work_dir / ('cache-' + label + '-' + stamp))
        probe_args = argparse.Namespace(**vars(args))
        probe_args.model_dir = mutated_model_dir
        svc_m, info = start_ready(probe_args, cache, home_dir, str(log_path), max_attempts=3)
        log_m = log_path.read_text(errors='replace')
        props_m = svc_m.request('GET', '/props')
        mods = json.loads(props_m['body']).get('modalities', []) if props_m['status'] == 200 else []
        mixed_req = {'input': [{'text': 'before'}, {'image': img1}, {'text': 'between'}, {'audio': aud1}, {'text': 'after'}]}
        mr = svc_m.request('POST', '/v1/embeddings', mixed_req)
        mixed_ok = mr['status'] == 501 and expected_error in mr['body'] and '"data"' not in mr['body']
        rr = svc_m.request('POST', '/v1/embeddings', recovery_req)
        recovery_ok = rr['status'] == 200 and '"embedding"' in rr['body']
        rc = svc_m.stop(); info['exit_code'] = rc
        passed = bool(props_m['status'] == 200 and mods == expected_modalities and mixed_ok and recovery_ok and rc == 0)
        report['missing_tower_probes'].append({
            'label': label, 'model_dir': mutated_model_dir, 'expected': {'modalities': expected_modalities, 'mixed_http_status': 501,
            'mixed_error_contains': expected_error, 'recovery_http_status': 200}, 'actual': {'modalities': mods, 'mixed_http_status': mr['status'],
            'mixed_body': mr['body'], 'recovery_http_status': rr['status'], 'recovery_kind': recovery_kind, 'service_exit_code': rc,
            'start': info, 'startup_log_fields': extract_log_fields(log_m)}, 'request': mixed_req, 'recovery_request': recovery_req, 'passed': passed})
        responses['missing_tower'][label] = {'mixed_request': mixed_req, 'mixed_response': mr['body'], 'recovery_request': recovery_req, 'recovery_response': rr['body']}
        print(f'missing-tower probe {label}: modalities={mods} mixed={mr["status"]} recovery={rr["status"]} exit={rc} passed={passed}')
        return passed
    missing_ok = True
    missing_ok = missing_probe('without-audio', args.without_audio_model_dir, 'audio input is not available', ['text', 'image', 'video'],
                               {'input': [{'text': 'look'}, {'image': img1}]}, 'image-only ordered part') and missing_ok
    missing_ok = missing_probe('without-vision', args.without_vision_model_dir, 'image input is not available', ['text', 'audio'],
                               {'input': {'audio': aud1, 'text': 'a pure tone'}}, 'audio+text') and missing_ok
    report['missing_tower_passed'] = missing_ok
    out_json = out_dir / (args.prefix + '.json'); out_resp = out_dir / (args.prefix + '.responses.json')
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    out_resp.write_text(json.dumps(responses, indent=2, ensure_ascii=False) + '\n')
    summary = {
        'cases': [(c['id'], c['metrics']['cosine_vs_official_fp32'], c['metrics']['path_and_data_uri_byte_identical'], c['metrics']['passed']) for c in report['cases']],
        'rejections_passed': all(r['passed'] for r in rejections), 'mrl_passed': report['mrl']['passed'],
        'messages_ok': messages_ok, 'nested_ok': all(n['passed'] for n in nested_checks), 'missing_tower_ok': missing_ok,
        'recovery': report['recovery'], 'text_after_identical': report['text_only_after']['byte_identical_to_before'],
        'cold_ready_ms': cold_info['ready_ms'], 'cold_exit_code': cold_rc, 'cold_total_run_ms': report['cold_start']['total_run_ms'],
        'warm_ready_ms': warm_info['ready_ms'], 'warm_cache_hit': report['warm_start']['cache_hit_field'],
        'warm_byte_identical': report['warm_start']['first_request_byte_identical_to_cold'],
    }
    print(json.dumps(summary, indent=2))
    all_ok = (all(c['metrics']['passed'] for c in report['cases']) and all(r['passed'] for r in rejections)
              and report['mrl']['passed'] and messages_ok and all(n['passed'] for n in nested_checks)
              and report['recovery']['status'] == 200 and report['recovery']['byte_identical_to_first_cold_response']
              and report['text_only_before']['status'] == 200 and report['text_only_after']['byte_identical_to_before']
              and report['warm_start']['cache_hit_field'] and report['warm_start']['first_request_byte_identical_to_cold']
              and report['capabilities']['props_repeat_byte_identical'] and missing_ok and cold_rc == 0 and warm_rc == 0)
    sys.exit(0 if all_ok else 1)

if __name__ == '__main__':
    main()
