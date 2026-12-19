#!/usr/bin/env python3
"""Collect reproducible T54b Omni companion-resource evidence from the real engine.

External acceptance tooling only (never imported by ghost-ane-embed). Drives
only public CLI/HTTP of the real native binary and records inputs, expected
and actual results for:
- WeMM GGUF dual companion mounting (`-m language.gguf -mm mmproj.gguf
  --audio-mmproj audio.gguf`), BF16 and Q6_K text packs;
- vision (all T40 images), audio (all T41 fixtures), interleaved image+audio+text
  (all T43b media cases), video use_audio_in_video switch (all T43a cases);
- MRL 64/128/256/512/1024, messages single group + nested batch, mixed batch;
- missing-tower honesty (text-only, vision-only, audio-only via --audio-mmproj);
- CLI mismatch/duplicate/corrupt companion rejections and request rejections/recovery;
- cold + warm cache startup, --pack-only, source read-only audit and logs.
"""
from __future__ import annotations
import argparse, base64, datetime, hashlib, json, os, platform, re, signal, socket, subprocess, sys, tempfile, time, urllib.error, urllib.request
from pathlib import Path
import numpy as np


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def file_state(p):
    st = os.stat(p)
    return {'path': str(p), 'size': st.st_size, 'mode': oct(st.st_mode & 0o777), 'mtime_ns': st.st_mtime_ns,
            'inode': st.st_ino, 'sha256': sha256_file(p)}


def free_port():
    s = socket.socket(); s.bind(('127.0.0.1', 0)); p = s.getsockname()[1]; s.close(); return p


class Service:
    def __init__(self, args, model_path, cache_dir, home, log_path, port, companion_flags):
        self.args = args; self.model_path = model_path; self.cache_dir = cache_dir; self.home = home; self.log_path = log_path
        self.port = port; self.companion_flags = list(companion_flags)
        self.proc = None; self.offset = 0

    def start(self):
        os.makedirs(self.home, exist_ok=True)
        env = dict(os.environ); env.update(HOME=self.home, CFFIXED_USER_HOME=self.home, TMPDIR=self.home)
        env.pop('GHOSTANE_ANE_LIBRARY_PATH', None)
        self.out = open(str(self.log_path).replace('.log', '.stdout'), 'wb')
        self.err = open(self.log_path, 'wb')
        cmd = [self.args.binary, '-m', self.model_path] + self.companion_flags + [
            '--host', '127.0.0.1', '--port', str(self.port), '--cache-dir', self.cache_dir]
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

    def stop(self):
        if self.proc is None:
            return None
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.proc.kill(); self.proc.wait()
        self.out.close(); self.err.close()
        return self.proc.returncode


def start_ready(args, model_path, cache_dir, home_dir, log_path, companion_flags, max_attempts=4, max_ready_seconds=420):
    attempts = []
    for attempt in range(1, max_attempts + 1):
        svc = Service(args, model_path, cache_dir, os.path.join(home_dir, f'home-{attempt}'), log_path, free_port(), companion_flags)
        svc.start(); loading_samples = 0; ready = False; first_loading = None; loading_reject = None
        while time.monotonic() - svc.t0 < max_ready_seconds:
            if svc.proc.poll() is not None:
                break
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
        attempts.append({'attempt': attempt, 'exit_code': rc, 'ready_ms': ready_ms, 'reason': log[-1200:]})
        if 'no ANE resources' not in log and 'ANECCompile' not in log:
            break
        time.sleep(3)
    raise RuntimeError(f'service failed to become ready: {attempts}')


def resolve_media(value, dirs, data_uri=False):
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if k in ('image', 'audio', 'video') and isinstance(v, str):
                if v.startswith(('data:', 'http://', 'https://', 'file:')):
                    out[k] = v
                elif data_uri:
                    raw = (Path(dirs[k]) / v).read_bytes()
                    mime = {'image': 'image/png' if v.endswith('.png') else ('image/jpeg' if v.endswith(('.jpg', '.jpeg')) else 'image/webp'),
                            'audio': 'audio/wav', 'video': 'video/quicktime' if v.endswith('.mov') else 'video/mp4'}[k]
                    out[k] = 'data:' + mime + ';base64,' + base64.b64encode(raw).decode('ascii')
                else:
                    out[k] = str((Path(dirs[k]) / v).resolve())
            else:
                out[k] = resolve_media(v, dirs, data_uri)
        return out
    if isinstance(value, list):
        return [resolve_media(x, dirs, data_uri) for x in value]
    return value


def parse_kv(text):
    out = {}
    for m in re.finditer(r'([A-Za-z0-9_]+)=("[^"]*"|\S+)', text):
        value = m.group(2).strip('"')
        try:
            out[m.group(1)] = float(value) if ('.' in value or 'e' in value.lower()) else int(value)
        except ValueError:
            out[m.group(1)] = value
    return out


def extract_log_fields(text):
    out = {}
    def last(pattern):
        found = re.findall(pattern, text)
        return found[-1] if found else None
    trunk = last(r'wemm ANE trunk prepared: (.*)')
    if trunk: out['ane_trunk_prepared'] = parse_kv(trunk)
    vision = last(r'wemm vision tower: (.*)')
    if vision: out['vision_tower'] = parse_kv(vision); out['vision_tower_raw'] = vision
    audio = last(r'wemm audio tower: (.*)')
    if audio: out['audio_tower'] = parse_kv(audio); out['audio_tower_raw'] = audio
    kernels = last(r'wemm ANE kernels: (.*)')
    if kernels: out['ane_kernels'] = parse_kv(kernels); out['ane_kernels_raw'] = kernels
    for key, pattern in [('last_image_ok', r'wemm vision ok: (.*)'), ('last_multimodal_ok', r'wemm multimodal request ok: (.*)'),
                         ('last_audio_ok', r'wemm audio ok: (.*)'), ('last_audio_request_ok', r'wemm audio request ok: (.*)'),
                         ('last_interleave_ok', r'wemm interleave request ok: (.*)'),
                         ('last_video_joint_ok', r'wemm video audio request ok: (.*)'),
                         ('last_video_visual_ok', r'wemm video request ok: (.*)')]:
        value = last(pattern)
        if value: out[key] = parse_kv(value); out[key + '_raw'] = value
    return out


def aggregate_weight_source(files):
    preimage = 'GhostAneEmbed|weight-source-v1'
    for name, digest in sorted(files.items()):
        preimage += '|' + name + '=' + digest
    return hashlib.sha256(preimage.encode()).hexdigest()


def expected_index_preimage(aggregate, dim, source_dtype):
    return (f'GhostAneEmbed|index-signature-v1|model=wemm-embedding-omni-0.9b|dimensions={dim}'
            f'|normalization=bf16_prefix|weight_source_sha256={aggregate}'
            f'|profile=ane-fp16+cpu-fp32|compute_units=privateANE+CPU|source_dtype={source_dtype}')


def is_quantized_source(dtype):
    return any(token in (dtype or '') for token in ('q2_', 'q3_', 'q4_', 'q5_', 'q6_', 'q8_', 'iq'))


def vision_expected():
    return {'available': True, 'loaded': True, 'state': 'loaded', 'format': 'gguf-mmproj',
            'source_dtype': 'f16+f32-mmproj', 'architecture': 'clip', 'projector_type': 'qwen3vl_merger',
            'profile': 'cpu-fp32', 'compute_units': 'cpu', 'blocks': 12, 'source_tensors': 154,
            'weight_tensors': 153, 'weight_bytes_fp32': 402371584, 'type_counts': {'F32': 102, 'F16': 52}}


def audio_expected():
    return {'format': 'gguf', 'architecture': 'wemm_audio', 'protocol': 'wemm_embedding_whisper30_qformer_v1',
            'source_dtype': 'f16-gguf', 'source_config_sha256': '5964df503a1b487f9e9c184d2e7805da029578095295616f8d29de05de366c93',
            'weight_source': 'read-only-f16-gguf-decoded-to-cpu-fp32', 'profile': 'cpu-fp32', 'compute_units': 'cpu',
            'whisper_layers': 12, 'qformer_layers': 2, 'weight_tensors': 244, 'weight_bytes_fp32': 431389696,
            'resource_bytes': 216005024}


def check_capabilities(props_body, models_body, expected_modalities, expected_files, expected_dtype,
                       vision_sha, vision_name, audio_sha, audio_name):
    props = json.loads(props_body); models = json.loads(models_body); item = models['data'][0]
    mods = props.get('modalities', []); mods_m = item.get('modalities', [])
    towers = props.get('modality_towers', {}); checks = []
    def add(name, ok, expected, actual):
        checks.append({'name': name, 'passed': bool(ok), 'expected': expected, 'actual': actual})
    want_vision = 'image' in expected_modalities
    want_audio = 'audio' in expected_modalities
    add('modalities', mods == expected_modalities, expected_modalities, mods)
    add('models_modalities', mods_m == expected_modalities, expected_modalities, mods_m)
    add('text_tower_loaded', towers.get('text') == {'available': True, 'loaded': True, 'state': 'loaded'},
        'text loaded', towers.get('text'))
    add('vision_tower', towers.get('vision') == {'available': want_vision, 'loaded': want_vision,
        'state': 'loaded' if want_vision else 'unavailable'},
        {'available': want_vision, 'loaded': want_vision}, towers.get('vision'))
    add('audio_tower', towers.get('audio') == {'available': want_audio, 'loaded': want_audio,
        'state': 'loaded' if want_audio else 'unavailable'},
        {'available': want_audio, 'loaded': want_audio}, towers.get('audio'))
    vs = props.get('vision_source', {})
    add('vision_source_presence', vs.get('available') is want_vision, f'available={want_vision}', vs.get('available'))
    if want_vision:
        ev = vision_expected()
        for key in ('format', 'source_dtype', 'architecture', 'projector_type', 'profile', 'compute_units',
                    'blocks', 'source_tensors', 'weight_tensors', 'weight_bytes_fp32'):
            add('vision_source.' + key, vs.get(key) == ev[key], ev[key], vs.get(key))
        add('vision_source.file', vs.get('file') == vision_name, vision_name, vs.get('file'))
        add('vision_source.sha256', vs.get('sha256') == vision_sha, vision_sha, vs.get('sha256'))
        add('vision_source.tensor_type_counts', vs.get('tensor_type_counts') == ev['type_counts'],
            ev['type_counts'], vs.get('tensor_type_counts'))
    ar = props.get('audio_resource', {})
    add('audio_resource_presence', ('audio_resource' in props) is want_audio, f'present={want_audio}',
        props.get('audio_resource'))
    if want_audio:
        ea = audio_expected()
        add('audio_resource.available_loaded', ar.get('available') is True and ar.get('loaded') is True,
            'available/loaded true', {'available': ar.get('available'), 'loaded': ar.get('loaded')})
        for key, exp in ea.items():
            add('audio_resource.' + key, ar.get(key) == exp, exp, ar.get(key))
        add('audio_resource.file', ar.get('file') == audio_name, audio_name, ar.get('file'))
        add('audio_resource.sha256', ar.get('sha256') == audio_sha, audio_sha, ar.get('sha256'))
        cfg = ar.get('config_sha256')
        add('audio_resource.config_sha256_is_64hex', isinstance(cfg, str) and len(cfg) == 64 and
            all(c in '0123456789abcdef' for c in cfg), '64 lowercase hex', cfg)
    wsf = props.get('weight_source_files', {})
    add('weight_source_files_exact', wsf == expected_files, expected_files, wsf)
    agg = aggregate_weight_source(wsf)
    add('weight_source_sha256_recomputed', props.get('weight_source_sha256') == agg, agg, props.get('weight_source_sha256'))
    sigs = props.get('index_signatures', {})
    for dim in (64, 128, 256, 512, 1024):
        pre = expected_index_preimage(agg, dim, expected_dtype)
        add(f'index_signature[{dim}]', sigs.get(str(dim)) == hashlib.sha256(pre.encode()).hexdigest(),
            hashlib.sha256(pre.encode()).hexdigest(), sigs.get(str(dim)))
    pre1024 = expected_index_preimage(agg, 1024, expected_dtype)
    add('index_signature_preimage', props.get('index_signature_preimage') == pre1024, pre1024,
        props.get('index_signature_preimage'))
    add('index_signature_default', props.get('index_signature') == hashlib.sha256(pre1024.encode()).hexdigest(),
        hashlib.sha256(pre1024.encode()).hexdigest(), props.get('index_signature'))
    add('models_mirror_weight_source', item.get('weight_source_sha256') == agg and
        item.get('index_signature') == props.get('index_signature'),
        {'weight_source_sha256': agg, 'index_signature': props.get('index_signature')},
        {'weight_source_sha256': item.get('weight_source_sha256'), 'index_signature': item.get('index_signature')})
    add('source_dtype', props.get('source_dtype') == expected_dtype, expected_dtype, props.get('source_dtype'))
    add('profile_compute_units', props.get('profile') == 'ane-fp16+cpu-fp32' and
        props.get('compute_units') == 'privateANE+CPU',
        {'profile': 'ane-fp16+cpu-fp32', 'compute_units': 'privateANE+CPU'},
        {'profile': props.get('profile'), 'compute_units': props.get('compute_units')})
    return props, models, checks


def write_derived_sparse(src, dest, replace_from, replace_to):
    with open(src, 'rb') as f:
        head = bytearray(f.read(65536))
    count = head.count(replace_from)
    if count < 1:
        raise RuntimeError(f'cannot derive {dest.name}: header needle {replace_from!r} absent')
    idx = head.find(replace_from)
    head[idx:idx + len(replace_from)] = replace_to
    full_size = os.path.getsize(src)
    with open(dest, 'wb') as f:
        f.write(head); f.truncate(full_size)
    return {'path': str(dest), 'size': os.path.getsize(dest), 'replaced_occurrences_in_header': count}


def find_case(manifest, case_id):
    for c in manifest['cases']:
        if c['id'] == case_id:
            return c
    raise KeyError(case_id)


def interleave_input(case):
    media = case['media']; cursor = 0; out = []
    for part in case['http_input_template']:
        item = {}
        for k, v in part.items():
            if k in ('image', 'audio') and v == '__MEDIA__':
                item[k] = media[cursor]['file']; cursor += 1
            else:
                item[k] = v
        out.append(item)
    return out


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def same_vector_isolated_signature(body_a, body_b):
    if not body_a or not body_b:
        return False
    try:
        a = json.loads(body_a); b = json.loads(body_b)
    except Exception:
        return False
    return (a.get('data') == b.get('data') and a.get('usage') == b.get('usage') and
            a.get('dimensions') == b.get('dimensions') and
            a.get('index_signature') != b.get('index_signature'))


def latency_stats(wall):
    arr = np.asarray(wall, dtype=np.float64)
    return {'samples': len(wall), 'min': float(arr.min()), 'p50': float(np.percentile(arr, 50)),
            'p95': float(np.percentile(arr, 95)), 'p99': float(np.percentile(arr, 99)),
            'mean': float(arr.mean()), 'max': float(arr.max()),
            'single_stream_effective_rps': float(1.0 / (arr.mean() / 1000.0))}


def run_entry(suite, key, kind, svc, input_json, reference_file, reference_key, expected_tokens, gate,
              dirs, responses, dim=0, data_uri=False, samples=0):
    req = {'input': resolve_media(input_json, dirs, False)}
    if dim:
        req['dimensions'] = dim
    local = svc.request('POST', '/v1/embeddings', req)
    parsed = json.loads(local['body']) if local['status'] == 200 else None
    ref = np.load(reference_file)[reference_key].astype(np.float64)
    metrics = {'http_status': local['status'], 'wall_ms': local['wall_ms']}
    if parsed is not None:
        v = np.asarray(parsed['data'][0]['embedding'], dtype=np.float64)
        target = ref[:dim] if dim else ref
        target = target / np.linalg.norm(target)
        cos = cosine(v, target)
        norm = float(np.linalg.norm(v))
        finite = bool(np.isfinite(v).all())
        tokens = parsed.get('usage', {}).get('prompt_tokens')
        metrics.update({'dimensions': len(v), 'finite': finite, 'l2_norm': norm,
                        'cosine_vs_official': cos, 'max_abs_vs_official': float(np.max(np.abs(v - target))),
                        'usage': parsed.get('usage'), 'expected_tokens': expected_tokens,
                        'cosine_threshold': gate,
                        'passed': bool(finite and len(v) == (dim or 1024) and cos >= gate and
                                       abs(norm - 1.0) <= 0.005 and
                                       (expected_tokens is None or tokens == expected_tokens))})
        if dim:
            metrics['dimensions_field'] = parsed.get('dimensions')
            metrics['dimensions_field_ok'] = parsed.get('dimensions') == dim
            metrics['passed'] = metrics['passed'] and metrics['dimensions_field_ok']
    else:
        metrics.update({'error_body': local['body'], 'passed': False})
    entry = {'suite': suite, 'key': key, 'kind': kind, 'input': input_json, 'local_request': req,
             'local_response': local['body'], 'reference_file': str(reference_file), 'reference_key': reference_key,
             'expected_tokens': expected_tokens, 'gate': gate, 'dimensions': dim}
    if data_uri:
        dreq = {'input': resolve_media(input_json, dirs, True)}
        if dim:
            dreq['dimensions'] = dim
        data = svc.request('POST', '/v1/embeddings', dreq)
        entry['data_request'] = dreq; entry['data_response'] = data['body']
        metrics['data_uri_status'] = data['status']
        metrics['data_uri_wall_ms'] = data['wall_ms']
        metrics['path_and_data_uri_byte_identical'] = data['status'] == 200 and data['body'] == local['body']
        metrics['passed'] = metrics['passed'] and metrics['path_and_data_uri_byte_identical']
    if samples > 0 and local['status'] == 200:
        wall = []
        for _ in range(samples):
            r = svc.request('POST', '/v1/embeddings', req)
            if r['status'] != 200 or r['body'] != local['body']:
                raise RuntimeError(f'{suite}/{key}: latency sample response mismatch status={r["status"]}')
            wall.append(r['wall_ms'])
        metrics['latency_ms'] = latency_stats(wall)
    responses['suites'].append(entry)
    return metrics, local, entry


def add_flag_false(input_json):
    if isinstance(input_json, dict):
        out = dict(input_json); out['use_audio_in_video'] = False; return out
    if isinstance(input_json, list):
        return [add_flag_false(x) for x in input_json]
    return input_json


def build_messages_group(case, dirs):
    media = case['media']; cursor = 0; content = []
    for part in case['http_input_template']:
        if 'text' in part:
            content.append({'type': 'text', 'text': part['text']})
        elif 'image' in part:
            content.append({'type': 'image', 'image': str(Path(dirs['image']) / media[cursor]['file']).replace('\\', '/')})
            cursor += 1
        elif 'audio' in part:
            content.append({'type': 'audio', 'audio': str(Path(dirs['audio']) / media[cursor]['file']).replace('\\', '/')})
            cursor += 1
    return [{'role': 'user', 'content': content}]


def run_dual_positive_cases(svc, suite, gate, args, dirs, refs, selections, samples_map, responses,
                            include_mrl=True, include_batches=True, text_baseline_body=None):
    block = {'cases': {'vision': [], 'audio': [], 'interleave': [], 'video': []}, 'mrl': [],
             'messages': [], 'batches': []}
    first_bodies = {}
    for i, cid in enumerate(selections['vision']):
        case = find_case(refs['vision']['manifest'], cid)
        ref_file = refs['vision']['dir'] / case['vector_file']
        m, local, _ = run_entry(suite, f'vision:{cid}', 'vision', svc, case['http_input'], ref_file, 'final',
                                case['token_count'], gate, dirs, responses, data_uri=(i == 0),
                                samples=samples_map.get(cid, 0))
        block['cases']['vision'].append({'id': cid, 'ref': ref_file, 'input': case['http_input'],
                                         'canonical_text': case.get('canonical_text'), 'expected_tokens': case['token_count'],
                                         'metrics': m})
        if i == 0: first_bodies['vision'] = local['body']
    for i, cid in enumerate(selections['audio']):
        case = find_case(refs['audio']['manifest'], cid)
        ref_file = refs['audio']['dir'] / case['vector_file']
        m, local, _ = run_entry(suite, f'audio:{cid}', 'audio', svc, case['http_input'], ref_file, 'final',
                                case['token_count'], gate, dirs, responses, data_uri=(i == 0),
                                samples=samples_map.get(cid, 0))
        block['cases']['audio'].append({'id': cid, 'ref': ref_file, 'audio': case['audio'],
                                        'expected_tokens': case['token_count'], 'input': case['http_input'],
                                        'canonical_text': case.get('canonical_text'), 'metrics': m})
        if i == 0: first_bodies['audio'] = local['body']
    for i, cid in enumerate(selections['interleave']):
        case = find_case(refs['interleave']['manifest'], cid)
        ref_file = refs['interleave']['dir'] / case['vector_file']
        inp = interleave_input(case)
        m, local, _ = run_entry(suite, f'interleave:{cid}', 'interleave', svc, inp, ref_file, 'final',
                                case['token_count'], gate, dirs, responses, data_uri=(i == 0),
                                samples=samples_map.get(cid, 0))
        block['cases']['interleave'].append({'id': cid, 'ref': ref_file, 'input': inp, 'expected_tokens': case['token_count'],
                                             'canonical_text': case.get('canonical_text'), 'metrics': m})
        if i == 0: first_bodies['interleave'] = local['body']
    for i, cid in enumerate(selections['video']):
        case = find_case(refs['video_audio']['manifest'], cid)
        ref_file = refs['video_audio']['dir'] / case['vector_file']
        jm, jlocal, _ = run_entry(suite, f'video:{cid}:joint', 'video_joint', svc, case['http_input'], ref_file, 'final',
                                  case['token_count'], gate, dirs, responses, data_uri=(i == 0),
                                  samples=samples_map.get(cid + ':joint', 0))
        vm, vlocal, _ = run_entry(suite, f'video:{cid}:visual', 'video_visual', svc, case['visual_http_input'], ref_file,
                                  'visual_final', case['visual']['token_count'], gate, dirs, responses,
                                  samples=samples_map.get(cid + ':visual', 0))
        joint_vec = np.asarray(json.loads(jlocal['body'])['data'][0]['embedding'], dtype=np.float64) if jlocal['status'] == 200 else None
        visual_vec = np.asarray(json.loads(vlocal['body'])['data'][0]['embedding'], dtype=np.float64) if vlocal['status'] == 200 else None
        jv_cos = cosine(joint_vec, visual_vec) if joint_vec is not None and visual_vec is not None else 2.0
        record = {'id': cid, 'ref': ref_file, 'video': case['video'], 'joint': jm, 'visual': vm,
                  'joint_vs_visual_cosine': jv_cos, 'distinct_vectors': jlocal['body'] != vlocal['body'],
                  'switch_passed': bool(jm.get('passed') and vm.get('passed') and jlocal['body'] != vlocal['body'] and jv_cos < 0.95)}
        if i == 0:
            inp = add_flag_false(case['visual_http_input'])
            req = {'input': resolve_media(inp, dirs, False)}
            ef = svc.request('POST', '/v1/embeddings', req)
            record['explicit_false_request'] = req
            record['explicit_false_status'] = ef['status']
            record['explicit_false_byte_identical_to_omitted'] = ef['status'] == 200 and ef['body'] == vlocal['body']
            responses['suites'].append({'suite': suite, 'key': f'video:{cid}:explicit_false', 'kind': 'equivalence',
                                        'local_request': req, 'local_response': ef['body'],
                                        'equals_local_response': vlocal['body'], 'expected_tokens': None, 'gate': gate})
            if i == 0: first_bodies['video_joint'] = jlocal['body']; first_bodies['video_visual'] = vlocal['body']
        block['cases']['video'].append(record)
    if include_mrl:
        cid = 'interleave-image-text-audio'
        case = find_case(refs['interleave']['manifest'], cid)
        ref_file = refs['interleave']['dir'] / case['vector_file']
        inp = interleave_input(case)
        for dim in (64, 128, 256, 512, 1024):
            m, local, _ = run_entry(suite, f'mrl:{cid}:{dim}', 'mrl', svc, inp, ref_file, 'final',
                                    case['token_count'], gate, dirs, responses, dim=dim)
            if dim == 1024:
                m['byte_identical_to_default'] = local['body'] == first_bodies.get('interleave')
                m['passed'] = m['passed'] and m['byte_identical_to_default']
            block['mrl'].append({'id': cid, 'dim': dim, 'metrics': m})
    if include_batches:
        case1 = find_case(refs['interleave']['manifest'], 'interleave-image-text-audio')
        case2 = find_case(refs['interleave']['manifest'], 'interleave-audio-text-image')
        text_case = find_case(refs['interleave']['manifest'], 'text-plain-group')
        # messages single group vs flat ordered parts
        body = {'messages': [build_messages_group(case1, dirs)]}
        r = svc.request('POST', '/v1/embeddings', body)
        msg_ok = r['status'] == 200 and r['body'] == first_bodies.get('interleave')
        block['messages'].append({'name': 'single-group-image+text+audio', 'request': body, 'expected': 'byte-identical to flat ordered-parts interleave-image-text-audio',
                                  'actual': {'http_status': r['status'], 'byte_identical': r['body'] == first_bodies.get('interleave')}, 'passed': msg_ok})
        responses['extras'] = responses.get('extras', {}); responses['extras'][suite + ':messages_single'] = {'request': body, 'response': r['body']}
        # nested messages batch [interleaved, plain text, swapped]
        text_group = [[{'role': 'user', 'content': text_case['canonical_text']}]]
        body2 = {'messages': [build_messages_group(case1, dirs), text_group[0], build_messages_group(case2, dirs)]}
        r2 = svc.request('POST', '/v1/embeddings', body2)
        ok2 = r2['status'] == 200; detail2 = {'http_status': r2['status']}
        if ok2:
            parsed = json.loads(r2['body']); items = parsed['data']
            refs_cases = [case1, text_case, case2]
            ok2 = len(items) == 3; cos_list = []
            for g, rc in enumerate(refs_cases):
                ref = np.load(refs['interleave']['dir'] / rc['vector_file'])['final'].astype(np.float64)
                vec = np.asarray(items[g]['embedding'], dtype=np.float64)
                c = cosine(vec, ref); cos_list.append(c)
                ok2 = ok2 and items[g]['index'] == g and len(vec) == 1024 and abs(np.linalg.norm(vec) - 1.0) <= 0.005 and c >= gate
            exp_tokens = sum(rc['token_count'] for rc in refs_cases)
            ok2 = ok2 and parsed['usage']['prompt_tokens'] == exp_tokens
            detail2.update({'cosines': cos_list, 'prompt_tokens': parsed['usage']['prompt_tokens'], 'expected_tokens': exp_tokens})
        block['messages'].append({'name': 'nested-batch-interleave+text+swapped', 'request': body2, 'expected': '3 indexed vectors, each cosine>=gate vs own reference, summed tokens',
                                  'actual': detail2, 'passed': ok2})
        responses['extras'][suite + ':messages_batch'] = {'request': body2, 'response': r2['body']}
        # mixed string/object batch ['hello', image-only, audio-only]
        img_case = find_case(refs['vision']['manifest'], 'image-square-only')
        aud_case = find_case(refs['audio']['manifest'], 'audio-tone-short-only')
        img_path = str(Path(dirs['image']) / img_case['image']); aud_path = str(Path(dirs['audio']) / aud_case['audio'])
        body3 = {'input': ['hello', {'image': img_path}, {'audio': aud_path}]}
        r3 = svc.request('POST', '/v1/embeddings', body3)
        ok3 = r3['status'] == 200; detail3 = {'http_status': r3['status']}
        if ok3:
            parsed = json.loads(r3['body']); items = parsed['data']; cos_list = []
            ok3 = len(items) == 3 and [it['index'] for it in items] == [0, 1, 2]
            ref_img = np.load(refs['vision']['dir'] / img_case['vector_file'])['final'].astype(np.float64)
            ref_aud = np.load(refs['audio']['dir'] / aud_case['vector_file'])['final'].astype(np.float64)
            for g, ref in [(1, ref_img), (2, ref_aud)]:
                vec = np.asarray(items[g]['embedding'], dtype=np.float64); c = cosine(vec, ref); cos_list.append(c)
                ok3 = ok3 and abs(np.linalg.norm(vec) - 1.0) <= 0.005 and c >= gate
            detail3.update({'image_audio_cosines': cos_list, 'usage': parsed['usage']})
            detail3['text_sample_matches_single_text'] = bool(
                text_baseline_body is not None and
                items[0]['embedding'] == json.loads(text_baseline_body)['data'][0]['embedding'])
            ok3 = ok3 and detail3['text_sample_matches_single_text']
        # batch throughput samples
        batch_wall = []
        if r3['status'] == 200:
            for _ in range(args.samples):
                rb = svc.request('POST', '/v1/embeddings', body3)
                if rb['status'] != 200 or rb['body'] != r3['body']:
                    raise RuntimeError('mixed batch latency sample mismatch')
                batch_wall.append(rb['wall_ms'])
            lat = latency_stats(batch_wall); lat['samples_per_second'] = float(3.0 / (lat['mean'] / 1000.0))
            detail3['batch_latency_ms'] = lat
        block['batches'].append({'name': 'mixed-batch-text+image+audio', 'request': body3, 'expected': '3 indexed vectors in input order; image/audio match refs; text sample matches single text; throughput recorded',
                                 'actual': detail3, 'passed': ok3})
        responses['extras'][suite + ':mixed_batch'] = {'request': body3, 'response': r3['body']}
    return block, first_bodies


def run_rejections(svc, suite, dirs, work_dir):
    cases = []
    corrupt_audio = work_dir / 'corrupt_audio.wav'; corrupt_audio.write_bytes(b'not a valid audio file')
    corrupt_video = work_dir / 'corrupt_video.mp4'; corrupt_video.write_bytes(b'not a valid video file')
    aud = str(Path(dirs['audio']) / 'tone440_0.8s.wav')
    vid = str(Path(dirs['video']) / 'video_motion_tone_2s.mov')
    def reject(name, input_obj, status, needles):
        req = {'input': input_obj}
        r = svc.request('POST', '/v1/embeddings', req, timeout=120)
        ok = r['status'] == status and '"data"' not in r['body'] and all(n in r['body'] for n in needles)
        cases.append({'name': name, 'request': req, 'expected': {'http_status': status, 'body_contains': needles, 'no_data': True},
                      'actual': {'http_status': r['status'], 'body': r['body']}, 'passed': ok})
        return ok
    reject('remote-http-image', {'image': 'http://example.com/a.png'}, 400, ['remote', 'never downloads'])
    reject('remote-https-audio', {'audio': 'https://example.com/a.wav'}, 400, ['remote', 'never downloads'])
    reject('remote-http-video', {'video': 'http://example.com/a.mp4', 'use_audio_in_video': True}, 400, ['remote', 'never downloads'])
    reject('missing-local-image', {'image': '/definitely/missing/t54b.png'}, 400, ['not found'])
    reject('corrupt-local-audio', {'audio': str(corrupt_audio)}, 400, ['audio input rejected'])
    reject('corrupt-local-video-with-audio-track', {'video': str(corrupt_video), 'use_audio_in_video': True}, 400, ['use_audio_in_video'])
    reject('video-without-audio-track-use-audio-true', {'video': str(Path(dirs['video']) / 'video_no_audio_2s.mp4'), 'use_audio_in_video': True}, 400, ['use_audio_in_video', 'no decodable audio track'])
    reject('audio-only-container-as-video', {'video': str(Path(dirs['video']) / 'audio_only_2s.m4a'), 'use_audio_in_video': True}, 400, ['no decodable video track'])
    reject('simultaneous-video-and-separate-audio', {'video': vid, 'audio': aud}, 400, ['separate audio', "omit 'audio'"])
    reject('toggle-true-with-separate-audio', {'video': vid, 'audio': aud, 'use_audio_in_video': True}, 400, ['use_audio_in_video', 'omit'])
    reject('reversed-explicit-video-audio-pair', {'text': '<|audio|> over <|video|>', 'video': vid, 'use_audio_in_video': True}, 400, ['adjacent', '<|video|> <|audio|>'])
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--binary', required=True)
    ap.add_argument('--bf16-gguf', required=True); ap.add_argument('--q6k-gguf', required=True)
    ap.add_argument('--vision-gguf', required=True); ap.add_argument('--audio-gguf', required=True)
    ap.add_argument('--work-dir', required=True); ap.add_argument('--out-dir', required=True)
    ap.add_argument('--prefix', default='t54b-wemm-gguf-companion')
    ap.add_argument('--samples', type=int, default=3)
    ap.add_argument('--cache-dir', default='')
    ap.add_argument('--max-ready-seconds', type=int, default=420)
    ap.add_argument('--skip-pack-only', action='store_true')
    ap.add_argument('--skip-single-modes', action='store_true')
    args = ap.parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    tools = repo_root / 'tools'
    refs = {
        'vision': {'dir': tools / 'wemm_vision_reference' / 'references' / 'WeMM-Embedding-Omni-0.9B-vision'},
        'audio': {'dir': tools / 'wemm_audio_reference' / 'references' / 'WeMM-Embedding-Omni-0.9B-audio'},
        'interleave': {'dir': tools / 'wemm_interleave_reference' / 'references' / 'WeMM-Embedding-Omni-0.9B-interleave'},
        'video_audio': {'dir': tools / 'wemm_video_audio_reference' / 'references' / 'WeMM-Embedding-Omni-0.9B-video-audio'},
    }
    for key, ref in refs.items():
        ref['manifest'] = json.loads((ref['dir'] / 'manifest.json').read_text())
    dirs = {'image': str(tools / 'wemm_vision_reference' / 'images'), 'audio': str(tools / 'wemm_audio_reference' / 'audio'),
            'video': str(tools / 'wemm_video_audio_reference' / 'videos')}
    now = datetime.datetime.now(datetime.timezone.utc); stamp = now.strftime('%Y%m%dT%H%M%SZ')
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir); work_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir or str(work_dir / ('cache-' + stamp))
    if not args.cache_dir and os.path.exists(cache_dir):
        raise RuntimeError(f'cold cache directory already exists: {cache_dir}')
    cache_q6k = cache_dir + '-q6k'
    if os.path.exists(cache_q6k):
        raise RuntimeError(f'q6k cache directory already exists: {cache_q6k}')
    home_dir = os.path.join(tempfile.gettempdir(), 'ghostane-t54b-evidence-home-' + stamp); os.makedirs(home_dir, exist_ok=True)
    bf16_name = Path(args.bf16_gguf).name; q6k_name = Path(args.q6k_gguf).name
    vision_name = Path(args.vision_gguf).name; audio_name = Path(args.audio_gguf).name
    before_state = {'bf16_gguf': file_state(args.bf16_gguf), 'q6k_gguf': file_state(args.q6k_gguf),
                    'vision_gguf': file_state(args.vision_gguf), 'audio_gguf': file_state(args.audio_gguf)}
    bf16_sha = before_state['bf16_gguf']['sha256']; q6k_sha = before_state['q6k_gguf']['sha256']
    vision_sha = before_state['vision_gguf']['sha256']; audio_sha = before_state['audio_gguf']['sha256']
    bf16_dtype = 'bf16-gguf'; q6k_dtype = 'q6_k-gguf'
    bf16_gate = 0.995 if is_quantized_source(bf16_dtype) else 0.999
    q6k_gate = 0.995 if is_quantized_source(q6k_dtype) else 0.999
    report = {
        'task': 'GhostAneEmbed #79 [T54b] Omni companion-resource combined validation',
        'tree': 'tree-612fa460725aa93b', 'issue_task': 'issue-79',
        'collected_at_utc': now.isoformat(), 'host': platform.platform(), 'machine': platform.machine(),
        'python_external_only': platform.python_version(), 'binary': str(Path(args.binary).resolve()),
        'binary_sha256': sha256_file(args.binary), 'inputs': before_state, 'cache_dir': cache_dir,
        'cache_dir_q6k': cache_q6k, 'tools_dir': str(tools),
        'references': {k: {'dir': str(v['dir']), 'manifest_sha256': sha256_file(v['dir'] / 'manifest.json'),
                           'cases': len(v['manifest']['cases']), 'model_id': v['manifest'].get('model_id'),
                           'reference_device': v['manifest'].get('reference_device'),
                           'reference_dtype': v['manifest'].get('reference_dtype'),
                           'torch': v['manifest'].get('torch'), 'transformers': v['manifest'].get('transformers')}
                       for k, v in refs.items()},
        'samples_per_representative_load': args.samples,
    }
    responses = {'suites': [], 'extras': {}}
    # ---- CLI rejections: every case exits before ANE preparation ----
    scratch = work_dir / ('rejections-' + stamp); scratch.mkdir(parents=True, exist_ok=True)
    bad_magic = scratch / 'not-gguf.bin'; bad_magic.write_bytes(b'not a gguf companion resource\n')
    trunc = scratch / 'truncated-audio.gguf'
    with open(args.audio_gguf, 'rb') as f, open(trunc, 'wb') as o:
        o.write(f.read(65536))
    derived = {}
    derived['wrong-arch-audio'] = write_derived_sparse(args.audio_gguf, scratch / 'wrong-arch-audio.gguf', b'wemm_audio', b'clip_audio')
    derived['wrong-protocol-audio'] = write_derived_sparse(args.audio_gguf, scratch / 'wrong-protocol-audio.gguf',
                                                          b'wemm_embedding_whisper30_qformer_v1', b'wemm_embedding_whisper30_qformer_v2')
    cli_rejections = []
    def cli_reject(name, extra, expected_exit, needles):
        cmd = [args.binary] + extra
        t0 = time.monotonic()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            code = p.returncode; out = p.stdout + p.stderr; timed_out = False
        except subprocess.TimeoutExpired as e:
            code = None; timed_out = True
            out = ((e.stdout or b'') + (e.stderr or b'')).decode('utf-8', 'replace') if isinstance(e.stdout, bytes) else str(e)
        elapsed = (time.monotonic() - t0) * 1000.0
        ok = code == expected_exit and not timed_out and all(n in out for n in needles)
        cli_rejections.append({'name': name, 'command': cmd,
                               'expected': {'exit_code': expected_exit, 'stderr_contains': needles},
                               'actual': {'exit_code': code, 'timeout': timed_out, 'elapsed_ms': elapsed,
                                          'output_tail': out[-1200:]}, 'passed': ok})
        return ok
    rc = scratch / 'cache'
    cli_reject('duplicate-audio-mmproj-option',
               ['--pack-only', '-m', args.bf16_gguf, '--audio-mmproj', args.audio_gguf, '--audio-mmproj', args.audio_gguf, '--cache-dir', str(rc)],
               2, ['--audio-mmproj', 'cannot be given more than once'])
    cli_reject('duplicate-mmproj-option-unchanged',
               ['--pack-only', '-m', args.bf16_gguf, '-mm', args.vision_gguf, '-mm', args.vision_gguf, '--cache-dir', str(rc)],
               2, ['--mmproj', 'cannot be given more than once'])
    cli_reject('audio-mmproj-without-model', ['--audio-mmproj', args.audio_gguf], 2, ['--audio-mmproj', 'requires', '-m'])
    cli_reject('audio-mmproj-with-self-check', ['--self-check', '-m', args.bf16_gguf, '--audio-mmproj', args.audio_gguf], 2, ['--audio-mmproj', 'serving mode'])
    cli_reject('vision-as-audio-mmproj-kind-mismatch',
               ['--pack-only', '-m', args.bf16_gguf, '-mm', args.vision_gguf, '--audio-mmproj', args.vision_gguf, '--cache-dir', str(rc)],
               1, ['WeMM GGUF audio mmproj', 'expected a WeMM audio GGUF projection resource', 'vision clip mmproj'])
    cli_reject('audio-as-both-companions-duplicate-audio',
               ['--pack-only', '-m', args.bf16_gguf, '-mm', args.audio_gguf, '--audio-mmproj', args.audio_gguf, '--cache-dir', str(rc)],
               1, ['both -mm/--mmproj', '--audio-mmproj', 'name WeMM audio GGUF projection resources', 'pass the vision clip mmproj'])
    cli_reject('vision-with-missing-audio-mmproj',
               ['--pack-only', '-m', args.bf16_gguf, '-mm', args.vision_gguf, '--audio-mmproj', str(scratch / 'missing-audio.gguf'), '--cache-dir', str(rc)],
               1, ['WeMM GGUF audio mmproj', 'missing-audio.gguf', 'cannot open'])
    cli_reject('vision-with-non-gguf-audio-mmproj',
               ['--pack-only', '-m', args.bf16_gguf, '-mm', args.vision_gguf, '--audio-mmproj', str(bad_magic), '--cache-dir', str(rc)],
               1, ['WeMM GGUF audio mmproj', 'not a GGUF', 'bad magic'])
    cli_reject('vision-with-truncated-audio-mmproj',
               ['--pack-only', '-m', args.bf16_gguf, '-mm', args.vision_gguf, '--audio-mmproj', str(trunc), '--cache-dir', str(rc)],
               1, ['WeMM GGUF audio mmproj', 'GGUF tensor', 'exceeds file size'])
    cli_reject('vision-with-wrong-architecture-audio-mmproj',
               ['--pack-only', '-m', args.bf16_gguf, '-mm', args.vision_gguf, '--audio-mmproj', derived['wrong-arch-audio']['path'], '--cache-dir', str(rc)],
               1, ['unsupported WeMM audio GGUF architecture', "general.architecture='clip_audio'"])
    cli_reject('vision-with-wrong-protocol-audio-mmproj',
               ['--pack-only', '-m', args.bf16_gguf, '-mm', args.vision_gguf, '--audio-mmproj', derived['wrong-protocol-audio']['path'], '--cache-dir', str(rc)],
               1, ['unsupported WeMM audio GGUF protocol', 'wemm_embedding_whisper30_qformer_v2'])
    cli_reject('language-pack-as-audio-mmproj',
               ['--pack-only', '-m', args.bf16_gguf, '-mm', args.vision_gguf, '--audio-mmproj', args.bf16_gguf, '--cache-dir', str(rc)],
               1, ['WeMM GGUF audio mmproj', 'general.architecture', "expected 'wemm_audio'"])
    cli_reject('language-pack-as-vision-mmproj-with-valid-audio',
               ['--pack-only', '-m', args.bf16_gguf, '-mm', args.bf16_gguf, '--audio-mmproj', args.audio_gguf, '--cache-dir', str(rc)],
               1, ['WeMM GGUF mmproj', 'general.architecture', "expected 'clip'"])
    try:
        t44a_manifest = json.loads((tools / 't44a_reference' / 'references' / 'WeMM-Embedding-Omni-0.9B-mmproj' / 'manifest.json').read_text())
        official_dir = t44a_manifest.get('model', {}).get('directory', '')
    except Exception:
        official_dir = ''
    if official_dir and Path(official_dir).is_dir():
        cli_reject('audio-mmproj-with-safetensors-directory', ['-m', official_dir, '--audio-mmproj', args.audio_gguf], 1,
                   ['--audio-mmproj', 'only supported for WeMM GGUF text packs'])
    report['cli_resource_rejections'] = cli_rejections; report['derived_rejection_inputs'] = derived
    all_ok = all(x['passed'] for x in cli_rejections)
    # ---- BF16 cold dual-mount service ----
    def find_entry(suite, key):
        for e in reversed(responses['suites']):
            if e.get('suite') == suite and e.get('key') == key:
                return e
        return None
    log_cold = out_dir / (args.prefix + '.service-cold.log')
    svc, cold_info = start_ready(args, args.bf16_gguf, cache_dir, home_dir, str(log_cold), ['-mm', args.vision_gguf, '--audio-mmproj', args.audio_gguf],
                                 max_attempts=4, max_ready_seconds=args.max_ready_seconds)
    cold_log_text = log_cold.read_text(errors='replace')
    props = svc.request('GET', '/props'); props2 = svc.request('GET', '/props'); models = svc.request('GET', '/v1/models')
    expected_files_bf16 = {bf16_name: bf16_sha, vision_name: vision_sha, audio_name: audio_sha}
    props_obj, models_obj, cap_checks = check_capabilities(props['body'], models['body'], ['text', 'image', 'video', 'audio'],
                                                         expected_files_bf16, bf16_dtype, vision_sha, vision_name, audio_sha, audio_name)
    agg_bf16 = aggregate_weight_source(expected_files_bf16)
    for name, files in [('text_only', {bf16_name: bf16_sha}), ('vision_only', {bf16_name: bf16_sha, vision_name: vision_sha}),
                        ('audio_only', {bf16_name: bf16_sha, audio_name: audio_sha})]:
        single_agg = aggregate_weight_source(files)
        cap_checks.append({'name': f'fingerprint_isolated_from_{name}', 'passed': single_agg != agg_bf16 and
                           props_obj.get('weight_source_sha256') != single_agg,
                           'expected': f'aggregate != {single_agg}', 'actual': props_obj.get('weight_source_sha256')})
    cap_ok = props['status'] == 200 and models['status'] == 200 and props['body'] == props2['body'] and all(c['passed'] for c in cap_checks)
    report['bf16_dual'] = {
        'start': {**cold_info, 'command': svc.command, 'log_fields': extract_log_fields(cold_log_text)},
        'capabilities': {'props_status': props['status'], 'models_status': models['status'], 'props': props_obj,
                         'models': models_obj, 'props_repeat_byte_identical': props['body'] == props2['body'],
                         'checks': cap_checks, 'all_passed': cap_ok},
    }
    all_ok = all_ok and cap_ok
    text_resp = svc.request('POST', '/v1/embeddings', {'input': 'hello'})
    text_baseline_body = text_resp['body'] if text_resp['status'] == 200 else None
    report['bf16_dual']['text_before'] = {'status': text_resp['status'], 'sha256': hashlib.sha256(text_resp['body'].encode()).hexdigest()}
    responses['extras']['bf16:text_baseline'] = {'request': {'input': 'hello'}, 'response': text_resp['body']}
    samples_map_bf16 = {
        'image-square-only': args.samples, 'audio-tone-short-only': args.samples, 'audio-boundary-5.2s': args.samples,
        'interleave-image-text-audio': args.samples, 'interleave-multi-ab': args.samples,
        'video-motion-tone-joint-only:joint': args.samples, 'video-motion-tone-joint-only:visual': args.samples,
        'video-chord-gradient-joint-text-mp4:joint': args.samples,
    }
    selections_bf16 = {
        'vision': [c['id'] for c in refs['vision']['manifest']['cases']],
        'audio': [c['id'] for c in refs['audio']['manifest']['cases']],
        'interleave': [c['id'] for c in refs['interleave']['manifest']['cases'] if c.get('media')],
        'video': [c['id'] for c in refs['video_audio']['manifest']['cases']],
    }
    block_bf16, first_bodies_bf16 = run_dual_positive_cases(svc, 'bf16', bf16_gate, args, dirs, refs, selections_bf16,
                                                            samples_map_bf16, responses, include_mrl=True, include_batches=True,
                                                            text_baseline_body=text_baseline_body)
    report['bf16_dual']['positive'] = block_bf16
    rejections_bf16 = run_rejections(svc, 'bf16', dirs, work_dir)
    report['bf16_dual']['rejections'] = rejections_bf16
    first_interleave = find_entry('bf16', 'interleave:interleave-image-text-audio')
    rec = svc.request('POST', '/v1/embeddings', first_interleave['local_request'], timeout=300)
    report['bf16_dual']['recovery'] = {'status': rec['status'], 'byte_identical_to_first_interleave': rec['body'] == first_interleave['local_response']}
    text_after = svc.request('POST', '/v1/embeddings', {'input': 'hello'})
    report['bf16_dual']['text_after'] = {'status': text_after['status'], 'byte_identical_to_before': text_after['body'] == text_baseline_body}
    cold_rc = svc.stop(); report['bf16_dual']['start']['exit_code'] = cold_rc
    report['bf16_dual']['log_fields_after_requests'] = extract_log_fields(log_cold.read_text(errors='replace'))
    all_ok = all_ok and cold_rc == 0 and report['bf16_dual']['recovery']['status'] == 200 and report['bf16_dual']['recovery']['byte_identical_to_first_interleave']
    all_ok = all_ok and report['bf16_dual']['text_after']['byte_identical_to_before'] and all(x['passed'] for x in rejections_bf16)
    # ---- warm hit restart on the same BF16 cache ----
    log_warm = out_dir / (args.prefix + '.service-warm.log')
    warm_svc, warm_info = start_ready(args, args.bf16_gguf, cache_dir, home_dir, str(log_warm), ['-mm', args.vision_gguf, '--audio-mmproj', args.audio_gguf],
                                      max_attempts=3, max_ready_seconds=args.max_ready_seconds)
    warm_log_text = log_warm.read_text(errors='replace')
    audio_case = find_case(refs['audio']['manifest'], 'audio-tone-short-only')
    wreq = {'input': resolve_media(audio_case['http_input'], dirs, False)}
    wr = warm_svc.request('POST', '/v1/embeddings', wreq)
    audio_entry = find_entry('bf16', 'audio:audio-tone-short-only')
    report['warm_start'] = {**warm_info, 'command': warm_svc.command, 'cache_hit_field': 'cache_hit=true' in warm_log_text,
                            'first_request': wreq, 'first_status': wr['status'], 'first_wall_ms': wr['wall_ms'],
                            'first_byte_identical_to_cold': wr['body'] == audio_entry['local_response'],
                            'log_fields': extract_log_fields(warm_log_text)}
    responses['extras']['warm:audio-tone-short-only'] = {'request': wreq, 'response': wr['body']}
    warm_rc = warm_svc.stop(); report['warm_start']['exit_code'] = warm_rc
    all_ok = all_ok and report['warm_start']['cache_hit_field'] and report['warm_start']['first_byte_identical_to_cold'] and warm_rc == 0
    # ---- Q6_K dual-mount service (quantized source gate >=0.995) ----
    log_q6k = out_dir / (args.prefix + '.service-q6k.log')
    q6k_svc, q6k_info = start_ready(args, args.q6k_gguf, cache_q6k, home_dir, str(log_q6k), ['-mm', args.vision_gguf, '--audio-mmproj', args.audio_gguf],
                                    max_attempts=4, max_ready_seconds=args.max_ready_seconds)
    q6k_log_text = log_q6k.read_text(errors='replace')
    qprops = q6k_svc.request('GET', '/props'); qprops2 = q6k_svc.request('GET', '/props'); qmodels = q6k_svc.request('GET', '/v1/models')
    expected_files_q6k = {q6k_name: q6k_sha, vision_name: vision_sha, audio_name: audio_sha}
    qprops_obj, qmodels_obj, qcap_checks = check_capabilities(qprops['body'], qmodels['body'], ['text', 'image', 'video', 'audio'],
                                                             expected_files_q6k, q6k_dtype, vision_sha, vision_name, audio_sha, audio_name)
    qcap_ok = qprops['status'] == 200 and qmodels['status'] == 200 and qprops['body'] == qprops2['body'] and all(c['passed'] for c in qcap_checks)
    report['q6k_dual'] = {
        'start': {**q6k_info, 'command': q6k_svc.command, 'log_fields': extract_log_fields(q6k_log_text)},
        'capabilities': {'props_status': qprops['status'], 'models_status': qmodels['status'], 'props': qprops_obj,
                         'models': qmodels_obj, 'props_repeat_byte_identical': qprops['body'] == qprops2['body'],
                         'checks': qcap_checks, 'all_passed': qcap_ok},
    }
    all_ok = all_ok and qcap_ok
    qtext = q6k_svc.request('POST', '/v1/embeddings', {'input': 'hello'})
    qtext_body = qtext['body'] if qtext['status'] == 200 else None
    report['q6k_dual']['text_before'] = {'status': qtext['status'], 'sha256': hashlib.sha256(qtext['body'].encode()).hexdigest()}
    selections_q6k = {
        'vision': ['image-square-only', 'image-wide-text-appended'],
        'audio': ['audio-tone-short-only', 'audio-boundary-5.2s', 'audio-text-then-appended'],
        'interleave': ['interleave-image-text-audio', 'interleave-audio-text-image', 'interleave-multi-ab'],
        'video': ['video-motion-tone-joint-only', 'video-chord-gradient-joint-text-mp4'],
    }
    samples_map_q6k = {'interleave-image-text-audio': args.samples}
    block_q6k, _ = run_dual_positive_cases(q6k_svc, 'q6k', q6k_gate, args, dirs, refs, selections_q6k, samples_map_q6k,
                                           responses, include_mrl=True, include_batches=False, text_baseline_body=qtext_body)
    report['q6k_dual']['positive'] = block_q6k
    qtext_after = q6k_svc.request('POST', '/v1/embeddings', {'input': 'hello'})
    report['q6k_dual']['text_after'] = {'status': qtext_after['status'], 'byte_identical_to_before': qtext_after['body'] == qtext_body}
    q6k_rc = q6k_svc.stop(); report['q6k_dual']['start']['exit_code'] = q6k_rc
    report['q6k_dual']['log_fields_after_requests'] = extract_log_fields(log_q6k.read_text(errors='replace'))
    all_ok = all_ok and q6k_rc == 0 and report['q6k_dual']['text_after']['byte_identical_to_before']
    # ---- missing-tower controls: text-only / vision-only / audio-only via --audio-mmproj ----
    report['missing_towers'] = {}
    img_case = find_case(refs['vision']['manifest'], 'image-square-only')
    audio_case = find_case(refs['audio']['manifest'], 'audio-tone-short-only')
    interleave_case = find_case(refs['interleave']['manifest'], 'interleave-image-text-audio')
    video_case = find_case(refs['video_audio']['manifest'], 'video-motion-tone-joint-only')
    single_specs = [
        ('text_only', [], ['text'], {bf16_name: bf16_sha}, False, False),
        ('vision_only', ['-mm', args.vision_gguf], ['text', 'image', 'video'], {bf16_name: bf16_sha, vision_name: vision_sha}, True, False),
        ('audio_only', ['--audio-mmproj', args.audio_gguf], ['text', 'audio'], {bf16_name: bf16_sha, audio_name: audio_sha}, False, True),
    ]
    if not args.skip_single_modes:
        for mode, flags, modalities, expected_files, has_vision, has_audio in single_specs:
            log_mode = out_dir / (args.prefix + f'.service-{mode}.log')
            msvc, minfo = start_ready(args, args.bf16_gguf, cache_dir, home_dir, str(log_mode), flags, max_attempts=4, max_ready_seconds=args.max_ready_seconds)
            mprops = msvc.request('GET', '/props'); mprops2 = msvc.request('GET', '/props'); mmodels = msvc.request('GET', '/v1/models')
            mp_obj, mm_obj, mchecks = check_capabilities(mprops['body'], mmodels['body'], modalities, expected_files, bf16_dtype,
                                                        vision_sha, vision_name, audio_sha, audio_name)
            mcap_ok = mprops['status'] == 200 and mmodels['status'] == 200 and mprops['body'] == mprops2['body'] and all(c['passed'] for c in mchecks)
            mtext = msvc.request('POST', '/v1/embeddings', {'input': 'hello'})
            mtext_ok = mtext['status'] == 200 and same_vector_isolated_signature(mtext['body'], text_baseline_body)
            def single_req(name, req, expected_ok, needles, compare_key=None, reference_file=None, reference_key='final', expected_tokens=None):
                r = msvc.request('POST', '/v1/embeddings', req, timeout=300)
                item = {'name': name, 'request': req, 'expected': {'http_status': 200 if expected_ok else 501},
                        'actual': {'http_status': r['status'], 'wall_ms': r['wall_ms']}, 'passed': False}
                if expected_ok:
                    parsed = json.loads(r['body']) if r['status'] == 200 else None
                    ok = parsed is not None
                    detail = {'http_status': r['status']}
                    if ok:
                        v = np.asarray(parsed['data'][0]['embedding'], dtype=np.float64)
                        detail.update({'dimensions': len(v), 'finite': bool(np.isfinite(v).all()), 'l2_norm': float(np.linalg.norm(v)),
                                       'usage': parsed.get('usage')})
                        ok = len(v) == 1024 and bool(np.isfinite(v).all()) and abs(float(np.linalg.norm(v)) - 1.0) <= 0.005
                        if reference_file is not None:
                            ref = np.load(reference_file)[reference_key].astype(np.float64)
                            cos = cosine(v, ref); detail['cosine_vs_official'] = cos; detail['cosine_threshold'] = bf16_gate
                            ok = ok and cos >= bf16_gate and (expected_tokens is None or parsed['usage']['prompt_tokens'] == expected_tokens)
                    if compare_key is not None:
                        base = find_entry('bf16', compare_key)
                        same = base is not None and r['status'] == 200 and same_vector_isolated_signature(r['body'], base['local_response'])
                        detail['vector_matches_dual_mount_isolated_signature'] = same; ok = ok and same
                    if name == 'text':
                        detail['vector_matches_bf16_dual_text_isolated_signature'] = mtext_ok
                    item['actual'].update(detail); item['passed'] = bool(ok)
                else:
                    body = r['body']; ok = r['status'] == 501 and '"data"' not in body and all(n in body for n in needles)
                    item['expected']['body_contains'] = needles; item['expected']['no_data'] = True
                    item['actual']['body'] = body; item['passed'] = bool(ok)
                return item
            matrix = []
            img_path = str(Path(dirs['image']) / img_case['image']); aud_path = str(Path(dirs['audio']) / audio_case['audio'])
            inter_req = {'input': resolve_media(interleave_input(interleave_case), dirs, False)}
            vv_req = {'input': resolve_media(video_case['visual_http_input'], dirs, False)}
            vj_req = {'input': resolve_media(video_case['http_input'], dirs, False)}
            matrix.append(single_req('text', {'input': 'hello'}, True, [], compare_key=None))
            matrix.append(single_req('image-square-only', {'input': {'image': img_path}}, has_vision,
                                     ['image input is not available', 'vision'] if not has_vision else [],
                                     compare_key='vision:image-square-only' if has_vision else None,
                                     reference_file=refs['vision']['dir'] / img_case['vector_file'] if has_vision else None,
                                     expected_tokens=img_case['token_count'] if has_vision else None))
            matrix.append(single_req('audio-tone-short-only', {'input': {'audio': aud_path}}, has_audio,
                                     ['audio input is not available', '-mm/--mmproj'] if not has_audio else [],
                                     compare_key='audio:audio-tone-short-only' if has_audio else None,
                                     reference_file=refs['audio']['dir'] / audio_case['vector_file'] if has_audio else None,
                                     expected_tokens=audio_case['token_count'] if has_audio else None))
            if has_vision and has_audio:
                inter_needles = []
            elif mode == 'vision_only':
                inter_needles = ['audio input is not available']
            else:
                inter_needles = ['image input is not available']
            matrix.append(single_req('interleave-image-text-audio', inter_req, has_vision and has_audio, inter_needles))
            matrix.append(single_req('video-visual-only', vv_req, has_vision,
                                     ['video input is not available', 'vision'] if not has_vision else [],
                                     compare_key='video:video-motion-tone-joint-only:visual' if has_vision else None,
                                     reference_file=refs['video_audio']['dir'] / video_case['vector_file'] if has_vision else None,
                                     reference_key='visual_final', expected_tokens=video_case['visual']['token_count'] if has_vision else None))
            if has_vision and has_audio:
                vj_needles = []
            elif mode == 'vision_only':
                vj_needles = ['video audio track input is not available', 'requires both vision and audio towers']
            else:
                vj_needles = ['video input is not available', 'requires both vision and audio towers']
            matrix.append(single_req('video-use-audio-in-video-true', vj_req, has_vision and has_audio, vj_needles))
            # recovery after all 501s: text + the available media request stay byte-identical
            rec_text = msvc.request('POST', '/v1/embeddings', {'input': 'hello'})
            recovery_ok = rec_text['status'] == 200 and rec_text['body'] == mtext['body']
            if has_vision:
                r = msvc.request('POST', '/v1/embeddings', {'input': {'image': img_path}}, timeout=300)
                recovery_ok = recovery_ok and r['status'] == 200 and same_vector_isolated_signature(r['body'], find_entry('bf16', 'vision:image-square-only')['local_response'])
            if has_audio:
                r = msvc.request('POST', '/v1/embeddings', {'input': {'audio': aud_path}}, timeout=300)
                recovery_ok = recovery_ok and r['status'] == 200 and same_vector_isolated_signature(r['body'], find_entry('bf16', 'audio:audio-tone-short-only')['local_response'])
            mrc = msvc.stop()
            report['missing_towers'][mode] = {
                'start': {**minfo, 'command': msvc.command, 'log_fields': extract_log_fields(log_mode.read_text(errors='replace'))},
                'capabilities': {'props_status': mprops['status'], 'models_status': mmodels['status'], 'props': mp_obj,
                                 'models': mm_obj, 'props_repeat_byte_identical': mprops['body'] == mprops2['body'],
                                 'checks': mchecks, 'all_passed': mcap_ok},
                'text_vector_matches_bf16_dual_isolated_signature': mtext_ok, 'requests': matrix, 'recovery_ok': recovery_ok,
                'exit_code': mrc,
            }
            all_ok = all_ok and mcap_ok and mtext_ok and recovery_ok and mrc == 0 and all(x['passed'] for x in matrix)
    # ---- --pack-only dual companion preparation (hot BF16 cache) ----
    if not args.skip_pack_only:
        po_log = out_dir / (args.prefix + '.pack-only.log')
        cmd = [args.binary, '--pack-only', '-m', args.bf16_gguf, '-mm', args.vision_gguf, '--audio-mmproj', args.audio_gguf, '--cache-dir', cache_dir]
        t0 = time.monotonic()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            code = p.returncode; stdout = p.stdout; stderr = p.stderr; timed_out = False
        except subprocess.TimeoutExpired as e:
            code = None; stdout = ''; stderr = str(e); timed_out = True
        po_log.write_text(stderr, encoding='utf-8')
        po_report = None
        try:
            po_report = json.loads(stdout)
        except Exception:
            po_report = None
        po_ok = bool(code == 0 and not timed_out and po_report is not None and po_report.get('status') == 'ok' and
                     po_report.get('modalities') == ['text', 'image', 'video', 'audio'] and
                     po_report.get('prepared_towers') == ['text', 'vision', 'audio'] and
                     (po_report.get('vision_source') or {}).get('format') == 'gguf-mmproj' and
                     (po_report.get('vision_source') or {}).get('sha256') == vision_sha and
                     (po_report.get('audio_resource') or {}).get('architecture') == 'wemm_audio' and
                     (po_report.get('audio_resource') or {}).get('sha256') == audio_sha)
        report['pack_only'] = {'command': cmd, 'exit_code': code, 'timeout': timed_out,
                               'elapsed_ms': (time.monotonic() - t0) * 1000.0, 'report': po_report,
                               'log_tail': stderr[-2000:], 'passed': po_ok}
        all_ok = all_ok and po_ok
    # ---- source read-only audit ----
    after_state = {'bf16_gguf': file_state(args.bf16_gguf), 'q6k_gguf': file_state(args.q6k_gguf),
                   'vision_gguf': file_state(args.vision_gguf), 'audio_gguf': file_state(args.audio_gguf)}
    report['source_read_only_before'] = before_state; report['source_read_only_after'] = after_state
    report['source_unchanged'] = all(before_state[k] == after_state[k] for k in before_state)
    all_ok = all_ok and report['source_unchanged']
    # ---- aggregate case verdicts for summary ----
    def positive_ok(block):
        vals = []
        for group in ('vision', 'audio', 'interleave'):
            vals.extend(c['metrics']['passed'] for c in block['cases'][group])
        for v in block['cases']['video']:
            vals.extend([v['joint']['passed'], v['visual']['passed'], v['switch_passed']])
            if 'explicit_false_byte_identical_to_omitted' in v:
                vals.append(v['explicit_false_byte_identical_to_omitted'])
        vals.extend(m['metrics']['passed'] for m in block['mrl'])
        vals.extend(m['passed'] for m in block['messages'])
        vals.extend(m['passed'] for m in block['batches'])
        return all(vals) and len(vals) > 0
    report['bf16_dual']['positive_all_passed'] = positive_ok(block_bf16)
    report['q6k_dual']['positive_all_passed'] = positive_ok(block_q6k)
    all_ok = all_ok and report['bf16_dual']['positive_all_passed'] and report['q6k_dual']['positive_all_passed']
    out_json = out_dir / (args.prefix + '.json'); out_resp = out_dir / (args.prefix + '.responses.json')
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + '\n')
    out_resp.write_text(json.dumps(responses, indent=2, ensure_ascii=False, default=str) + '\n')
    summary = {
        'cli_rejections_passed': all(x['passed'] for x in cli_rejections),
        'bf16_capabilities_all_passed': report['bf16_dual']['capabilities']['all_passed'],
        'bf16_positive_all_passed': report['bf16_dual']['positive_all_passed'],
        'q6k_capabilities_all_passed': report['q6k_dual']['capabilities']['all_passed'],
        'q6k_positive_all_passed': report['q6k_dual']['positive_all_passed'],
        'bf16_rejections_passed': all(x['passed'] for x in rejections_bf16),
        'bf16_recovery': report['bf16_dual']['recovery'],
        'warm_cache_hit': report['warm_start']['cache_hit_field'],
        'warm_byte_identical': report['warm_start']['first_byte_identical_to_cold'],
        'missing_towers': {k: {'capabilities': v['capabilities']['all_passed'], 'requests_all_passed': all(x['passed'] for x in v['requests']), 'recovery_ok': v['recovery_ok']}
                           for k, v in report['missing_towers'].items()},
        'pack_only_passed': report.get('pack_only', {}).get('passed'),
        'source_unchanged': report['source_unchanged'],
        'cold_ready_ms': cold_info['ready_ms'], 'q6k_ready_ms': q6k_info['ready_ms'],
        'all_ok': all_ok,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    sys.exit(0 if all_ok else 1)


if __name__ == '__main__':
    main()
