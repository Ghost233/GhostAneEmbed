#!/usr/bin/env python3
"""Collect reproducible T53b2 WeMM MLX NVFP4 text-pack evidence from the real engine.

Standard-library Python only (external evidence tooling; never part of the
engine build/runtime). Spawns the real ghost-ane-embed process for every
read-only MLX NVFP4/mixed WeMM source in the manifest, drives HTTP /health /props
/v1/models /v1/embeddings, audits the prepared FP16 cache manifest/index and
per-layer quantization layout (including group-scale and global_scale fields) against config.json, compares cold/warm vectors
with the same-source CPU FP32 dequantized reference, checks requested_quant
isolation, captures independent IOKit ANE attribution, snapshots read-only
sources before/after, and runs derived CLI rejection cases for NVFP4 group
scales, global_scale tensors, mixed overrides and malformed payloads.
"""

import argparse, hashlib, http.client, json, math, os, platform, re, shutil, socket, statistics, struct, subprocess, sys, threading, time
from pathlib import Path

DIMENSIONS = (64, 128, 256, 512, 1024)
FORMAL_DIMS = (1024, 64, 128, 256, 512)


def expected_weight_conversion(source_dtype):
    if source_dtype.startswith('mlx-mxfp') or source_dtype.startswith('mlx-nvfp4'):
        return source_dtype + '-dequant-to-cpu-fp32-then-ane-fp16'
    return 'mlx-affine-dequant-to-cpu-fp32-then-ane-fp16'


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


def snapshot_source(root):
    root = Path(root)
    return {p.name: file_stat(p) for p in sorted(root.iterdir()) if p.is_file()}


def snapshot_text(snapshot):
    lines = []
    for name in sorted(snapshot):
        s = snapshot[name]
        lines.append('%s bytes=%d inode=%d mode=%s mtime_ns=%d sha256=%s' % (
            name, s['bytes'], s['inode'], s['mode'], s['mtime_ns'], s['sha256']))
    return '\n'.join(lines) + '\n'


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
        conn.request(method, path, body=body, headers=headers)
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


class Engine:
    def __init__(self, exe, model_dir, cache_dir, home, tmpdir, log_path, extra_args=None):
        self.port = free_port()
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        args = [str(exe), '-m', str(model_dir), '--host', '127.0.0.1', '--port', str(self.port),
                '--cache-dir', str(cache_dir)] + list(extra_args or [])
        self._handle = open(self.log_path, 'wb')
        self.proc = subprocess.Popen(args, stdout=self._handle, stderr=subprocess.STDOUT,
                                     env=engine_env(home, tmpdir))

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
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        self._handle.close()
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


def request_embedding(port, text, dimensions=None):
    payload = {'input': text, 'encoding_format': 'float'}
    if dimensions is not None:
        payload['dimensions'] = dimensions
    status, raw = http_request(port, 'POST', '/v1/embeddings', json.dumps(payload))
    result = {'status': status, 'raw_preview': raw[:240]}
    if status != 200:
        return result
    body = json.loads(raw)
    item = body['data'][0]
    result.update({
        'model': body.get('model'), 'dimensions': body.get('dimensions'),
        'usage': body.get('usage'), 'embedding': item.get('embedding'),
        'requested_quant': body.get('requested_quant'), 'source_dtype': body.get('source_dtype'),
        'effective_profile': body.get('effective_profile'), 'profile': body.get('profile'),
        'weight_conversion': body.get('weight_conversion'),
        'index_signature': body.get('index_signature'),
    })
    return result


def expected_preimage(weight_source_sha, dim, source_dtype, requested_quant):
    preimage = ('GhostAneEmbed|index-signature-v1|model=wemm-embedding-omni-0.9b|dimensions=%d|'
                'normalization=bf16_prefix|weight_source_sha256=%s|profile=ane-fp16+cpu-fp32|'
                'compute_units=privateANE+CPU' % (dim, weight_source_sha))
    if source_dtype != 'bf16-safetensors':
        preimage += '|source_dtype=' + source_dtype
    if requested_quant != 'original':
        preimage += '|requested_quant=' + requested_quant
    return preimage


def quantizable_modules(layer_types):
    modules = ['model.language_model.embed_tokens']
    for layer, layer_type in enumerate(layer_types):
        base = 'model.language_model.layers.%d.' % layer
        if layer_type == 'linear_attention':
            suffixes = ['linear_attn.in_proj_qkv', 'linear_attn.in_proj_z', 'linear_attn.in_proj_b',
                        'linear_attn.in_proj_a', 'linear_attn.out_proj']
        else:
            suffixes = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj']
        modules.extend(base + s for s in suffixes)
        modules.extend(base + s for s in ('mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj'))
    return modules


def derive_rules(config):
    quant = config['quantization']
    defaults = {'bits': quant['bits'], 'group_size': quant['group_size'], 'mode': quant.get('mode', 'affine')}
    defaults['global_scale'] = bool(quant.get('global_scale', False)) if defaults['mode'] == 'nvfp4' else False
    modules = quantizable_modules(config['text_config']['layer_types'])
    rules = {m: {'quantized': True, 'bits': defaults['bits'], 'group_size': defaults['group_size'],
                 'mode': defaults['mode'], 'global_scale': defaults['global_scale'], 'listed': False}
             for m in modules}
    for key, value in quant.items():
        if key in ('bits', 'group_size', 'mode', 'global_scale', 'quant_method'):
            continue
        if key not in rules:
            raise ValueError('unknown override module ' + key)
        rules[key]['listed'] = True
        if value is False:
            rules[key].update({'quantized': False, 'bits': 0, 'group_size': 0, 'mode': '', 'global_scale': False})
        elif value is True:
            rules[key].update({'quantized': True, 'bits': defaults['bits'], 'group_size': defaults['group_size'],
                               'mode': defaults['mode'], 'global_scale': defaults['global_scale']})
        else:
            mode = value.get('mode', 'affine')
            gs = bool(value.get('global_scale', False)) if mode == 'nvfp4' else False
            rules[key].update({'quantized': True, 'bits': value['bits'], 'group_size': value['group_size'],
                               'mode': mode, 'global_scale': gs})
    return defaults, modules, rules


def precision_label(rule):
    if not rule['quantized']:
        return 'BF16'
    if rule['mode'] in ('mxfp4', 'mxfp8'):
        return '%s-g%d' % (rule['mode'], rule['group_size'])
    if rule['mode'] == 'nvfp4':
        return 'nvfp4-g%d%s' % (rule['group_size'], '+global_scale' if rule.get('global_scale') else '')
    return '%dbit-g%d' % (rule['bits'], rule['group_size'])


def per_layer_layout(config, modules, rules):
    layer_types = config['text_config']['layer_types']
    out = [{'scope': 'global', 'module': 'model.language_model.embed_tokens',
            'precision': precision_label(rules['model.language_model.embed_tokens']),
            'override': rules['model.language_model.embed_tokens']['listed']}]
    for layer, layer_type in enumerate(layer_types):
        base = 'model.language_model.layers.%d.' % layer
        entries = []
        for module in modules:
            if not module.startswith(base):
                continue
            rule = rules[module]
            entries.append({'module': module[len(base):],
                            'precision': precision_label(rule),
                            'mode': rule['mode'], 'bits': rule['bits'], 'group_size': rule['group_size'],
                            'global_scale': rule.get('global_scale', False),
                            'override': rule['listed'],
                            'listed_as': 'override' if rule['listed'] else 'default'})
        out.append({'scope': 'layer', 'layer': layer, 'type': layer_type, 'modules': entries})
    return out


def manifest_audit(manifest, config, defaults, modules, rules, source):
    quant = manifest.get('quantization', {})

    def gs_of(rule):
        return bool(rule.get('global_scale', False)) if rule['mode'] == 'nvfp4' else False

    expected_q = {m: (rules[m]['bits'], rules[m]['group_size'], rules[m]['mode'], gs_of(rules[m]))
                  for m in modules if rules[m]['quantized']}
    expected_hp = sorted(m for m in modules if not rules[m]['quantized'])
    actual_q = {e['module']: (e['bits'], e['group_size'], e.get('mode'), bool(e.get('global_scale', False)))
                for e in quant.get('modules', [])}
    actual_hp = sorted(quant.get('high_precision_modules', []))
    schemes = {}
    any_mxfp = any(mode in ('mxfp4', 'mxfp8') for _, _, mode, _ in expected_q.values())
    any_nvfp4 = any(mode == 'nvfp4' for _, _, mode, _ in expected_q.values())
    for bits, group, mode, gs in expected_q.values():
        if mode == 'nvfp4':
            key = 'nvfp4-g%d%s' % (group, '+global_scale' if gs else '')
        elif mode in ('mxfp4', 'mxfp8'):
            key = '%s-g%d' % (mode, group)
        else:
            key = '%dbit-g%d' % (bits, group)
        schemes[key] = schemes.get(key, 0) + 1
    expected_format = 'mlx-nvfp4' if any_nvfp4 else ('mlx-mxfp' if any_mxfp else 'mlx-affine')
    gs_detail_ok = True
    if any_nvfp4:
        nvfp4_entries = [e for e in quant.get('modules', []) if e.get('mode') == 'nvfp4']
        gs_detail_ok = (quant.get('default_global_scale') == defaults.get('global_scale', False) and
                        all(('global_scale' in e and e.get('global_scale') is gs_of(rules[e['module']]) and
                             e.get('scale_encoding') == 'e4m3fn') for e in nvfp4_entries))
    ok = (quant.get('format') == expected_format and quant.get('mode') == defaults['mode'] and
          quant.get('source_dtype') == source.expected_dtype and
          quant.get('default_bits') == defaults['bits'] and
          quant.get('default_group_size') == defaults['group_size'] and
          gs_detail_ok and
          quant.get('quantized_modules') == len(expected_q) and
          actual_q == expected_q and actual_hp == expected_hp)
    return {'matches_config': ok, 'format': expected_format, 'default_bits': defaults['bits'],
            'default_group_size': defaults['group_size'], 'default_mode': defaults['mode'],
            'default_global_scale': defaults.get('global_scale', False),
            'mode': quant.get('mode'), 'quantized_modules': len(expected_q), 'schemes': schemes,
            'nvfp4_quantized_modules': sum(1 for m in expected_q if rules[m]['mode'] == 'nvfp4'),
            'nvfp4_global_scale_modules': sum(1 for m in expected_q if rules[m]['mode'] == 'nvfp4' and gs_of(rules[m])),
            'mxfp_quantized_modules': sum(1 for m in expected_q if rules[m]['mode'] in ('mxfp4', 'mxfp8')),
            'affine_quantized_modules': sum(1 for m in expected_q if rules[m]['mode'] == 'affine'),
            'high_precision_modules': actual_hp, 'modules': quant.get('modules', []),
            'high_precision_modules_manifest': actual_hp}


def evaluate_vectors(port, ref_source, ref_vectors, source_dtype, requested_quant= 'original'):
    results = []
    signatures = ref_vectors.get('signatures', {})
    for case in ref_source['cases']:
        for dim in FORMAL_DIMS:
            explicit = None if dim == 1024 else dim
            reply = request_embedding(port, case['input'], dimensions=explicit)
            ref_vec = case['embeddings'][str(dim)]
            row = {'case': case['id'], 'input': case['input'], 'dimension': dim,
                   'requested_dimensions': explicit, 'expected_tokens': case['token_count'],
                   'expected_source_dtype': source_dtype, 'expected_requested_quant': requested_quant,
                   'status': reply.get('status')}
            if reply.get('status') != 200:
                row['pass'] = False
                row['error'] = reply.get('raw_preview')
                results.append(row)
                continue
            emb = reply['embedding']
            finite = all(isinstance(v, (int, float)) and math.isfinite(v) for v in emb)
            norm = l2_norm(emb)
            cos_ref = cosine(emb, ref_vec)
            max_abs = max(abs(a - b) for a, b in zip(emb, ref_vec))
            tokens = reply.get('usage', {}).get('prompt_tokens')
            official_cos = case.get('official_cosines', {}).get(str(dim))
            expected_sig = None
            if signatures:
                expected_sig = signatures.get(str(dim))
            sig_ok = expected_sig is None or reply.get('index_signature') == expected_sig
            fields_ok = (reply.get('requested_quant') == requested_quant and
                         reply.get('source_dtype') == source_dtype and
                         reply.get('effective_profile') == 'ane-fp16+cpu-fp32' and
                         reply.get('profile') == 'ane-fp16+cpu-fp32' and
                         reply.get('weight_conversion') == expected_weight_conversion(source_dtype))
            passed = (len(emb) == dim and finite and abs(norm - 1.0) <= 0.005 and cos_ref >= 0.995 and
                      tokens == case['token_count'] and fields_ok and sig_ok)
            row.update({'status': 200, 'length': len(emb), 'expected_length': dim, 'finite': finite,
                        'l2_norm': norm, 'cosine_vs_same_source_fp32_dequant': cos_ref,
                        'cosine_vs_official_high_precision_recorded': official_cos,
                        'max_abs_diff_vs_same_source_fp32_dequant': max_abs,
                        'tokens_actual': tokens, 'tokens_expected': case['token_count'],
                        'requested_quant': reply.get('requested_quant'), 'source_dtype': reply.get('source_dtype'),
                        'effective_profile': reply.get('effective_profile'), 'profile': reply.get('profile'),
                        'weight_conversion': reply.get('weight_conversion'),
                        'index_signature': reply.get('index_signature'),
                        'index_signature_matches_props': sig_ok,
                        'bits_actual': 32 if False else None,
                        'actual_embedding': emb, 'pass': passed})
            results.append(row)
    return results


def check_props(port, source, config_hashes, requested_quant='original'):
    status, raw = http_request(port, 'GET', '/props')
    props = json.loads(raw) if status == 200 else {}
    wsha = props.get('weight_source_sha256')
    signatures = {}
    preimages = {}
    if wsha:
        for dim in DIMENSIONS:
            pre = expected_preimage(wsha, dim, source.expected_dtype, requested_quant)
            preimages[str(dim)] = pre
            signatures[str(dim)] = sha256_text(pre)
    idx_ok = False
    if props and wsha:
        idx_ok = (props.get('index_signature') == signatures['1024'] and
                  props.get('index_signature_preimage') == preimages['1024'] and
                  props.get('index_signatures') == signatures)
    files = props.get('weight_source_files', {})
    files_ok = (files.get('config.json') == config_hashes['config.json'] and
                files.get('model.safetensors') == config_hashes['model.safetensors'] and
                files.get('tokenizer.json') == config_hashes['tokenizer.json'])
    m_status, m_raw = http_request(port, 'GET', '/v1/models')
    models = json.loads(m_raw) if m_status == 200 else {}
    entry = (models.get('data') or [{}])[0]
    models_ok = (entry.get('requested_quant') == requested_quant and
                 entry.get('source_dtype') == source.expected_dtype and
                 entry.get('index_signature') == props.get('index_signature') and
                 entry.get('effective_profile') == 'ane-fp16+cpu-fp32')
    fields_ok = (props.get('requested_quant') == requested_quant and
                 props.get('source_dtype') == source.expected_dtype and
                 props.get('effective_profile') == 'ane-fp16+cpu-fp32' and
                 props.get('profile') == 'ane-fp16+cpu-fp32' and
                 props.get('weight_conversion') == expected_weight_conversion(source.expected_dtype) and
                 props.get('normalization') == 'bf16_prefix' and props.get('pooling') == 'last' and
                 props.get('output_dimensions') == 1024 and
                 props.get('mrl_dimensions') == list(DIMENSIONS) and files_ok and idx_ok)
    return {'status': status, 'fields': {k: props.get(k) for k in (
                'object', 'model', 'requested_quant', 'source_dtype', 'effective_profile', 'profile',
                'weight_conversion', 'normalization', 'pooling', 'output_dimensions', 'mrl_dimensions',
                'weight_source_sha256', 'weight_source_files', 'index_signature', 'index_signature_preimage',
                'index_signatures') if k in props},
            'expected_index_signatures': signatures, 'expected_index_preimages': preimages,
            'fields_ok': fields_ok, 'index_signature_matches_expected_preimage': idx_ok,
            'weight_source_files_match_readonly_hashes': files_ok, 'models_ok': models_ok,
            'models_status': m_status}


def audit_cache(cache_dir, log, source, config, defaults, modules, rules, requested_quant='original'):
    kv = parse_kv_line(log, 'wemm ANE trunk prepared:')
    cache_key = kv.get('cache_key', '')
    root = Path(cache_dir) / 'wemm-ane-fp16'
    manifest_path = root / cache_key / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.is_file() else {}
    layout = manifest_audit(manifest, config, defaults, modules, rules, source)
    kernel_blobs_ok = False
    if manifest:
        kernels = manifest.get('kernels', [])
        kernel_blobs_ok = len(kernels) == 96 and all(
            (root / cache_key / (k['tag'] + '.fp16')).is_file() and
            (root / cache_key / (k['tag'] + '.fp16')).stat().st_size == k['bytes'] for k in kernels)
    canonical = os.path.realpath(str(source.path))
    identity = canonical + '\nrequested_quant=' + requested_quant + '\nsource_dtype=' + source.expected_dtype
    index_path = root / ('index-' + hashlib.sha256(identity.encode()).hexdigest() + '.json')
    index = json.loads(index_path.read_text(encoding='utf-8')) if index_path.is_file() else {}
    index_ok = (index.get('format_version') == 'wemm-ane-fp16-repack-v3' and
                index.get('profile') == 'ane-fp16' and index.get('requested_quant') == requested_quant and
                index.get('source_dtype') == source.expected_dtype and index.get('model_dir') == canonical and
                index.get('cache_key') == cache_key and index.get('kernel_count') == 96 and
                index.get('weights_sha256') == source.files['model.safetensors']['sha256'])
    manifest_ok = (manifest.get('format_version') == 'wemm-ane-fp16-repack-v3' and
                   manifest.get('profile') == 'ane-fp16' and manifest.get('requested_quant') == requested_quant and
                   manifest.get('source_dtype') == source.expected_dtype and manifest.get('cache_key') == cache_key and
                   manifest.get('config_sha256') == source.files['config.json']['sha256'] and
                   manifest.get('weights_sha256') == source.files['model.safetensors']['sha256'] and
                   manifest.get('bucket_tokens') == 64 and manifest.get('kernel_count') == 96 and
                   manifest.get('layers') == 24 and manifest.get('gdn_layers') == 18 and
                   manifest.get('full_attention_layers') == 6)
    return {'cache_key': cache_key, 'cache_root': str(root), 'manifest_path': str(manifest_path),
            'index_path': str(index_path), 'prepare_log_fields': kv,
            'manifest': {k: manifest.get(k) for k in ('format_version', 'profile', 'requested_quant',
                'source_dtype', 'cache_key', 'config_sha256', 'weights_sha256', 'bucket_tokens',
                'layers', 'gdn_layers', 'full_attention_layers', 'kernel_count')},
            'manifest_matches': manifest_ok, 'kernel_blobs_ok': kernel_blobs_ok,
            'quantization_layout': layout, 'index': {k: index.get(k) for k in (
                'format_version', 'profile', 'requested_quant', 'source_dtype', 'model_dir', 'cache_key',
                'weights_sha256', 'config_sha256', 'kernel_count')}, 'index_matches': index_ok}


def ioreg_workload(port, pid, ref_source, out_path):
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
    cases = ref_source['cases']
    for index in range(30):
        dim = (64, 128, 256, 512, 1024)[index % 5]
        case = cases[index % len(cases)]
        started = time.perf_counter()
        reply = request_embedding(port, case['input'], dimensions=dim)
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
        i = min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))
        return round(ordered[i], 4)
    return {'service_pid': pid, 'requests': len(latencies), 'all_http_200': all_ok,
            'ioreg_polls': len(snapshots), 'ioreg_pid_match': bool(matched),
            'snapshot_path': str(out_path),
            'latency_ms': {'mean': round(statistics.mean(latencies), 4), 'p50': quantile(0.50),
                           'p95': quantile(0.95), 'max': round(max(latencies), 4),
                           'total': round(sum(latencies), 4)}}


class SourceRecord:
    def __init__(self, rec):
        self.name = rec['name']
        self.path = Path(rec['path'])
        self.expected_dtype = rec['expected_source_dtype']
        self.files = rec['files']
        self.raw = rec


def derive_records(manifest):
    formal = [SourceRecord(r) for r in manifest['sources']]
    diagnostic = [SourceRecord(r) for r in manifest.get('diagnostic_sources', [])]
    return formal, diagnostic


def collect_source_runs(exe, source, ref_source, home, tmpdir, cache_root, out_dir, prefix, collect_trace=False, fp16_request=False, run_warm=True):
    cold_cache = cache_root / ('fp16' if fp16_request else 'original')
    if cold_cache.exists():
        shutil.rmtree(cold_cache)
    config = json.loads((source.path / 'config.json').read_text(encoding='utf-8'))
    defaults, modules, rules = derive_rules(config)
    config_hashes = {k: source.files[k]['sha256'] for k in ('config.json', 'tokenizer.json', 'model.safetensors')}
    log_path = out_dir / ('%s.%s.%s.log' % (prefix, source.name, 'fp16' if fp16_request else 'cold'))
    engine = Engine(exe, source.path, cold_cache, home, tmpdir, log_path,
                    ['--ane-quant', 'fp16'] if fp16_request else ['--ane-quant', 'original'])
    ready = engine.wait_ready(timeout=600.0)
    cold_log = engine.log()
    record = {'name': source.name, 'input': {
        'path': str(source.path), 'expected_source_dtype': source.expected_dtype,
        'files': source.files, 'quantization': config.get('quantization'),
        'quantization_config_present_equal': config.get('quantization_config') == config.get('quantization'),
        'default_rule': defaults,
        'quantized_modules_from_config': sum(1 for m in modules if rules[m]['quantized']),
        'high_precision_modules_from_config': sorted(m for m in modules if not rules[m]['quantized']),
        'nvfp4_global_scale_modules_from_config': sum(1 for m in modules if rules[m]['quantized'] and rules[m]['mode'] == 'nvfp4' and rules[m].get('global_scale')),
        'per_layer_layout': per_layer_layout(config, modules, rules)}, 'cold': {'ready': ready}}
    if not ready.get('ready'):
        engine.stop()
        record['cold']['log_path'] = str(log_path)
        record['cold']['failed'] = True
        return record
    props = check_props(engine.port, source, config_hashes, 'fp16' if fp16_request else 'original')
    props['signatures'] = props['expected_index_signatures']
    cold_vectors = {'signatures': props['signatures']}
    cold_results = evaluate_vectors(engine.port, ref_source, cold_vectors, source.expected_dtype,
                                    'fp16' if fp16_request else 'original')
    audit = audit_cache(cold_cache, cold_log, source, config, defaults, modules, rules,
                        'fp16' if fp16_request else 'original')
    manifest_path = Path(audit['manifest_path'])
    if manifest_path.is_file():
        shutil.copyfile(manifest_path, out_dir / ('%s.%s.%s.manifest.json' % (
            prefix, source.name, 'fp16' if fp16_request else 'cold')))
    engine.stop()
    cold_log = log_path.read_text(encoding='utf-8', errors='replace')
    record['cold'].update({
        'ready': ready, 'log_path': str(log_path), 'props': props,
        'prepare_log_fields': audit['prepare_log_fields'], 'cache': audit,
        'prepare_log': cold_log,
        'vectors': cold_results,
        'min_cosine': min((r.get('cosine_vs_same_source_fp32_dequant', -2.0) for r in cold_results if r.get('status') == 200), default=None),
        'all_pass': all(r.get('pass') for r in cold_results),
        'min_official_cosine_recorded': min((r.get('cosine_vs_official_high_precision_recorded', 1.0) for r in cold_results if r.get('cosine_vs_official_high_precision_recorded') is not None), default=None),
    })
    if fp16_request:
        return record
    if not run_warm:
        return record
    warm_log_path = out_dir / ('%s.%s.warm.log' % (prefix, source.name))
    manifest_before = sha256_file(manifest_path) if manifest_path.is_file() else None
    index_before = sha256_file(audit['index_path']) if os.path.isfile(audit['index_path']) else None
    engine = Engine(exe, source.path, cold_cache, home, tmpdir, warm_log_path, ['--ane-quant', 'original'])
    ready_warm = engine.wait_ready(timeout=300.0)
    warm_props = check_props(engine.port, source, config_hashes, 'original')
    warm_props['signatures'] = warm_props['expected_index_signatures']
    warm_results = evaluate_vectors(engine.port, ref_source, {'signatures': warm_props['signatures']},
                                    source.expected_dtype, 'original')
    trace = None
    if collect_trace and ready_warm.get('ready'):
        trace = ioreg_workload(engine.port, engine.proc.pid, ref_source,
                               out_dir / ('%s.ane-ioreg-during.txt' % prefix))
    engine.stop()
    warm_log = warm_log_path.read_text(encoding='utf-8', errors='replace')
    by_key = {(r['case'], r['dimension']): r for r in cold_results if r.get('status') == 200}
    max_cold_warm = 0.0
    for r in warm_results:
        if r.get('status') == 200 and (r['case'], r['dimension']) in by_key:
            c = by_key[(r['case'], r['dimension'])].get('actual_embedding', [])
            w = r.get('actual_embedding', [])
            if len(c) == len(w):
                max_cold_warm = max(max_cold_warm, max((abs(a - b) for a, b in zip(c, w)), default=0.0))
    manifest_after = sha256_file(manifest_path) if manifest_path.is_file() else None
    index_after = sha256_file(audit['index_path']) if os.path.isfile(audit['index_path']) else None
    record['warm'] = {
        'ready': ready_warm, 'log_path': str(warm_log_path), 'props': warm_props,
        'prepare_log_fields': parse_kv_line(warm_log, 'wemm ANE trunk prepared:'),
        'prepare_log': warm_log, 'vectors': warm_results,
        'min_cosine': min((r.get('cosine_vs_same_source_fp32_dequant', -2.0) for r in warm_results if r.get('status') == 200), default=None),
        'all_pass': all(r.get('pass') for r in warm_results),
        'max_abs_diff_cold_vs_warm': max_cold_warm,
        'manifest_bytes_unchanged': manifest_before == manifest_after,
        'index_bytes_unchanged': index_before == index_after,
        'cache_hit': ('cache_hit=true' in warm_log and 'cache_status=hit' in warm_log),
        'ane_trace': trace,
    }
    return record


def run_rejections(exe, sources, home, tmpdir, out_dir, prefix):
    scratch = Path(tmpdir) / 't53b2-rejects'
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    cache = scratch / 'cache'
    by_name = {s.name: s for s in sources}
    plain = by_name['uniform-nvfp4-g16']
    gscale = by_name['uniform-nvfp4-g16-global-scale']
    mixed = by_name['mixed-overrides']
    base_configs = {s.name: json.loads((s.path / 'config.json').read_text(encoding='utf-8')) for s in (plain, gscale, mixed)}
    gate = 'model.language_model.layers.0.mlp.gate_proj'
    qproj = 'model.language_model.layers.3.self_attn.q_proj'
    embed = 'model.language_model.embed_tokens'
    results = []

    def reject(slug, directory, needles, label):
        proc = subprocess.run([str(exe), '--pack-only', '-m', str(directory), '--cache-dir', str(cache)],
                              capture_output=True, text=True, env=engine_env(home, tmpdir), timeout=120)
        output = proc.stdout + proc.stderr
        log_path = out_dir / ('%s.reject-%s.log' % (prefix, slug))
        log_path.write_text(output, encoding='utf-8')
        ok = proc.returncode != 0 and all(n in output for n in needles)
        results.append({'slug': slug, 'input': label, 'expected_exit_nonzero': True,
                        'expected_diagnostics': needles, 'actual_exit_code': proc.returncode,
                        'actual_diagnostics_found': all(n in output for n in needles),
                        'log_path': str(log_path), 'pass': ok})
        return ok

    def make_dir(name, base, model_link=True):
        d = scratch / name
        d.mkdir(parents=True)
        os.symlink(base.path / 'tokenizer.json', d / 'tokenizer.json')
        os.symlink(base.path / 'config_sentence_transformers.json', d / 'config_sentence_transformers.json')
        if model_link:
            os.symlink(base.path / 'model.safetensors', d / 'model.safetensors')
        return d

    def write_config(directory, base, mutate):
        config = json.loads(json.dumps(base_configs[base.name]))
        mutate(config['quantization'])
        config['quantization_config'] = json.loads(json.dumps(config['quantization']))
        (directory / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    def cfg_case(slug, base, mutate, needles, label):
        d = make_dir(slug, base)
        write_config(d, base, mutate)
        reject(slug, d, needles, label)

    cfg_case('mode-mxfp3', plain, lambda q: q.update({'mode': 'mxfp3'}),
             ["unsupported MLX quantization mode 'mxfp3'", 'supported modes: affine, mxfp4, mxfp8, nvfp4'],
             'unknown mxfp3 mode rejected explicitly listing nvfp4 as supported')
    cfg_case('nvfp4-bits-8', plain, lambda q: q.update({'bits': 8}),
             ['nvfp4 requires bits=4', 'got bits=8'], 'nvfp4 default bits=8 rejected')
    cfg_case('nvfp4-group-32', plain, lambda q: q.update({'group_size': 32}),
             ['nvfp4 requires group_size=16', 'got group_size=32'], 'nvfp4 default group_size=32 rejected')
    cfg_case('nvfp4-group-64', plain, lambda q: q.update({'group_size': 64}),
             ['nvfp4 requires group_size=16', 'got group_size=64'], 'nvfp4 default group_size=64 rejected')
    cfg_case('global-scale-non-boolean', plain, lambda q: q.update({'global_scale': 'yes'}),
             ['config.quantization.global_scale', 'must be a boolean'], 'non-boolean top-level global_scale rejected naming field')
    cfg_case('override-nvfp4-bits-8', mixed,
             lambda q: q.update({gate: {'bits': 8, 'group_size': 16, 'mode': 'nvfp4'}}),
             [gate, 'nvfp4 requires bits=4', 'got bits=8'], 'per-module nvfp4 override bits=8 rejected naming module')
    cfg_case('override-nvfp4-group-32', mixed,
             lambda q: q.update({qproj: {'bits': 4, 'group_size': 32, 'mode': 'nvfp4'}}),
             [qproj, 'nvfp4 requires group_size=16', 'got group_size=32'],
             'per-module nvfp4 override group_size=32 rejected naming module')
    cfg_case('override-mxfp4-global-scale-true', mixed,
             lambda q: q.update({gate: {'bits': 4, 'group_size': 32, 'mode': 'mxfp4', 'global_scale': True}}),
             [gate + '.global_scale', 'only supported for MLX nvfp4', "mode is 'mxfp4'"],
             'per-module global_scale=true on mxfp4 override rejected naming module/field')
    cfg_case('override-affine-global-scale-true', mixed,
             lambda q: q.update({gate: {'bits': 4, 'group_size': 64, 'mode': 'affine', 'global_scale': True}}),
             [gate + '.global_scale', 'only supported for MLX nvfp4', "mode is 'affine'"],
             'per-module global_scale=true on affine override rejected naming module/field')
    cfg_case('override-unknown-field', mixed,
             lambda q: q.update({gate: {'bits': 4, 'group_size': 16, 'mode': 'nvfp4', 'global_scale': True, 'scale_encoding': 'e4m3fn'}}),
             [gate, "unsupported field 'scale_encoding'", 'expected bits, group_size, mode, global_scale'],
             'unknown field on nvfp4 override rejected listing expected fields')
    cfg_case('unknown-module', mixed,
             lambda q: q.update({'model.language_model.layers.0.mlp.typo_proj': False}),
             ['typo_proj', 'not a WeMM text-trunk quantizable module'], 'unknown per-module override key rejected')
    cfg_case('quant-method-bitsandbytes', plain, lambda q: q.update({'quant_method': 'bitsandbytes'}),
             ['quant_method', 'must be "mlx" or "affine"'], 'non-MLX quant_method=bitsandbytes rejected')
    d = make_dir('alias-disagree', plain)
    write_config(d, plain, lambda q: None)
    config = json.loads((d / 'config.json').read_text(encoding='utf-8'))
    config['quantization_config']['mode'] = 'mxfp4'
    (d / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    reject('alias-disagree', d, ['disagree'], 'quantization and quantization_config disagreement rejected')
    d = make_dir('missing-quantization-settings', plain)
    config = json.loads(json.dumps(base_configs[plain.name]))
    del config['quantization']
    del config['quantization_config']
    (d / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    reject('missing-quantization-settings', d,
           ['packed U32 dtype', 'no MLX affine quantization settings'],
           'NVFP4 U32 tensors without MLX quantization settings rejected clearly')
    cfg_case('stray-stats-disabled', gscale, lambda q: q.update({embed: False}),
             [embed, 'stray MLX NVFP4 stats', 'not quantized by config.quantization'],
             'stray scales/global_scale for a config-disabled NVFP4 module rejected')

    def global_scale_patches(header, valid=1.0):
        patches = []
        for name, entry in header.items():
            if name == '__metadata__' or not name.endswith('.global_scale'):
                continue
            if entry.get('dtype') != 'F32' or entry.get('shape') != []:
                continue
            patches.append((entry['data_offsets'][0], struct.pack('<f', valid)))
        return patches

    def sparse_copy(base, dest, header_mutate=None, payload_patches=None):
        original_model = base.path / 'model.safetensors'
        with open(original_model, 'rb') as f:
            header_len = struct.unpack('<Q', f.read(8))[0]
            header = json.loads(f.read(header_len))
        original_size = original_model.stat().st_size
        payload_size = original_size - 8 - header_len
        if header_mutate is not None and not header_mutate(header):
            return False
        patches = payload_patches(header) if payload_patches is not None else []
        new_header = json.dumps(header, separators=(',', ':')).encode('utf-8')
        with open(dest, 'wb') as out:
            out.write(struct.pack('<Q', len(new_header)))
            out.write(new_header)
            out.truncate(8 + len(new_header) + payload_size)
        if patches:
            with open(dest, 'r+b') as out:
                for offset, blob in patches:
                    out.seek(8 + len(new_header) + offset)
                    out.write(blob)
        return True

    def sparse_case(slug, base, mutate, needles, label, payload_patches=None):
        d = make_dir(slug, base, model_link=False)
        write_config(d, base, lambda q: None)
        written = sparse_copy(base, d / 'model.safetensors', mutate, payload_patches)
        if not written:
            results.append({'slug': slug, 'input': label, 'pass': False, 'error': 'sparse header mutation returned false'})
            return
        reject(slug, d, needles, label)

    def valid_gs(header):
        return global_scale_patches(header)

    sparse_case('missing-scales', plain, lambda h: h.pop(gate + '.scales', None) is not None,
                [gate + '.scales', 'missing tensor', 'U8 FP8 E4M3FN group scale bytes required'],
                'NVFP4 module missing .scales tensor rejected naming tensor/expected encoding')
    sparse_case('missing-weight', plain, lambda h: h.pop(qproj + '.weight', None) is not None,
                [qproj + '.weight', 'missing tensor', 'packed U32 weight required'],
                'NVFP4 module missing .weight tensor rejected naming tensor')
    sparse_case('unexpected-biases', plain,
                lambda h: (h.__setitem__(gate + '.biases', {'dtype': 'BF16', 'shape': [3584, 64], 'data_offsets': [0, 0]}) or True),
                [gate + '.biases', 'unexpected biases tensor', 'nvfp4 mode carries no biases'],
                'unexpected .biases tensor on plain NVFP4 module rejected explicitly')
    sparse_case('unexpected-global-scale', plain,
                lambda h: (h.__setitem__(gate + '.global_scale', {'dtype': 'F32', 'shape': [], 'data_offsets': [0, 4]}) or True),
                [gate + '.global_scale', 'unexpected global_scale tensor', 'does not enable global_scale'],
                'unexpected .global_scale tensor on plain NVFP4 module rejected explicitly')
    sparse_case('missing-global-scale', gscale, lambda h: h.pop(gate + '.global_scale', None) is not None,
                [gate + '.global_scale', 'missing tensor', 'F32 scalar global_scale required'],
                'NVFP4 rule global_scale=true but scalar tensor missing rejected naming tensor', valid_gs)
    sparse_case('wrong-global-scale-dtype', gscale,
                lambda h: (h[gate + '.global_scale'].__setitem__('dtype', 'F16') or True),
                [gate + '.global_scale', "has dtype 'F16'", 'expected F32 scalar global_scale'],
                'NVFP4 global_scale dtype F16 rejected naming expected F32', valid_gs)
    sparse_case('wrong-global-scale-shape', gscale,
                lambda h: (h[gate + '.global_scale'].__setitem__('shape', [1]) or True),
                [gate + '.global_scale', 'has shape [1]', 'expected [] scalar F32 (4 bytes)'],
                'NVFP4 global_scale non-scalar shape [1] rejected naming expected [] scalar F32', valid_gs)
    sparse_case('wrong-scales-shape-group-32', plain,
                lambda h: (h[gate + '.scales'].__setitem__('shape', [3584, 32]) or True),
                [gate + '.scales', 'has shape [3584, 32]', 'expected [3584, 64]'],
                'NVFP4 group scales shaped for group_size=32 ([3584,32]) rejected with expected [3584,64]')
    sparse_case('wrong-scales-dtype', plain, lambda h: (h[gate + '.scales'].__setitem__('dtype', 'F32') or True),
                [gate + '.scales', "has dtype 'F32'", 'expected U8 FP8 E4M3FN group scale bytes'],
                'NVFP4 group scales dtype F32 rejected naming expected U8 FP8 E4M3FN bytes')
    sparse_case('wrong-weight-dtype', plain, lambda h: (h[gate + '.weight'].__setitem__('dtype', 'U16') or True),
                [gate + '.weight', "has dtype 'U16'", 'expected U32 packed uint32'],
                'NVFP4 weight dtype U16 rejected naming expected U32')
    sparse_case('wrong-weight-shape', plain, lambda h: (h[gate + '.weight'].__setitem__('shape', [3584, 64]) or True),
                [gate + '.weight', 'has shape [3584, 64]', 'expected logical [3584, 1024]'],
                'NVFP4 packed weight shape inconsistent with canonical logical [3584,1024] rejected')
    sparse_case('missing-high-precision', plain,
                lambda h: h.pop('model.language_model.layers.0.linear_attn.A_log', None) is not None,
                ['model.language_model.layers.0.linear_attn.A_log', 'missing tensor'],
                'missing high-precision A_log tensor rejected naming tensor')
    sparse_case('non-text-tensor', plain,
                lambda h: (h.__setitem__('model.visual.blocks.0.attn.qkv.weight', {'dtype': 'BF16', 'shape': [1], 'data_offsets': [0, 0]}) or True),
                ['unsupported non-text tensor', 'model.visual.blocks.0.attn.qkv.weight'],
                'non-text tensor in NVFP4 text package rejected with scope diagnostic')
    sparse_case('invalid-e4m3fn-scale-nan-7f', plain, None,
                [gate + '.scales', 'invalid E4M3FN NaN scale code 0x7F', 'row 0 group 0'],
                'NVFP4 group scale E4M3FN NaN code 0x7F rejected locating row/group',
                lambda h: [(h[gate + '.scales']['data_offsets'][0], b'\x7f')])
    sparse_case('invalid-e4m3fn-scale-nan-ff', plain, None,
                [gate + '.scales', 'invalid E4M3FN NaN scale code 0xFF', 'row 0 group 1'],
                'NVFP4 group scale E4M3FN NaN code 0xFF rejected locating row/group',
                lambda h: [(h[gate + '.scales']['data_offsets'][0] + 1, b'\xff')])
    for slug, value, label in (
            ('invalid-global-scale-zero', 0.0, 'NVFP4 global_scale zero rejected naming finite positive requirement'),
            ('invalid-global-scale-negative', -1.0, 'NVFP4 global_scale negative rejected naming finite positive requirement'),
            ('invalid-global-scale-nan', float('nan'), 'NVFP4 global_scale NaN rejected naming finite positive requirement'),
            ('invalid-global-scale-inf', float('inf'), 'NVFP4 global_scale +inf rejected naming finite positive requirement')):
        def bad_gs(header, value=value):
            patches = global_scale_patches(header)
            patches.append((header[gate + '.global_scale']['data_offsets'][0], struct.pack('<f', value)))
            return patches
        sparse_case(slug, gscale, None,
                    [gate + '.global_scale', 'must be a finite positive float32 scalar'], label, bad_gs)
    d = scratch / 'missing-tokenizer'
    d.mkdir(parents=True)
    os.symlink(plain.path / 'config.json', d / 'config.json')
    os.symlink(plain.path / 'model.safetensors', d / 'model.safetensors')
    reject('missing-tokenizer', d, ["missing 'tokenizer.json'"], 'missing tokenizer.json rejected with diagnostic')
    d = scratch / 'missing-model'
    d.mkdir(parents=True)
    os.symlink(plain.path / 'config.json', d / 'config.json')
    os.symlink(plain.path / 'tokenizer.json', d / 'tokenizer.json')
    reject('missing-model', d, ["missing 'model.safetensors'"], 'missing model.safetensors rejected with diagnostic')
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
    parser.add_argument('--prefix', default='t53b2-wemm-nvfp4-import')
    parser.add_argument('--fp16-source', default='uniform-nvfp4-g16')
    args = parser.parse_args()
    exe = Path(args.exe).resolve()
    manifest_path = Path(args.sources_manifest).resolve()
    reference_path = Path(args.reference).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    home = Path(args.home_dir).resolve()
    tmpdir = Path(args.tmp_dir).resolve()
    home.mkdir(parents=True, exist_ok=True)
    tmpdir.mkdir(parents=True, exist_ok=True)
    cache_root = Path(args.cache_dir).resolve() / ('run-' + str(int(time.time())))
    cache_root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    reference = json.loads(reference_path.read_text(encoding='utf-8'))
    refs = {s['name']: s for s in reference['sources']}
    formal, diagnostic = derive_records(manifest)
    before_snapshots = {s.name: snapshot_source(s.path) for s in formal + diagnostic}
    started = time.time()
    exe_sha = sha256_file(exe)
    otool = subprocess.run(['otool', '-L', str(exe)], capture_output=True, text=True)
    otool_text = otool.stdout + otool.stderr
    (out_dir / ('%s.otool-L.txt' % args.prefix)).write_text(otool_text, encoding='utf-8')
    host = {'platform': platform.platform(), 'machine': platform.machine(), 'python': platform.python_version(),
            'mac_ver': platform.mac_ver()[0]}
    try:
        host['memory_bytes'] = int(subprocess.check_output(['sysctl', '-n', 'hw.memsize'], text=True).strip())
    except Exception:
        pass
    try:
        host['hw_model'] = subprocess.check_output(['sysctl', '-n', 'hw.model'], text=True).strip()
    except Exception:
        pass
    formal_records = []
    diagnostic_records = []
    for source in formal:
        t0 = time.time()
        print('collecting formal source', source.name, flush=True)
        record = collect_source_runs(exe, source, refs[source.name], home, tmpdir, cache_root / source.name,
                                     out_dir, args.prefix, collect_trace=(source.name == 'uniform-nvfp4-g16'))
        record['elapsed_seconds'] = round(time.time() - t0, 3)
        formal_records.append(record)
        print('  ready cold=%s warm=%s min_cos cold=%s warm=%s pass=%s' % (
            record['cold'].get('ready', {}).get('ready_ms'), record.get('warm', {}).get('ready', {}).get('ready_ms'),
            record['cold'].get('min_cosine'), record.get('warm', {}).get('min_cosine'),
            record['cold'].get('all_pass') and record.get('warm', {}).get('all_pass')), flush=True)
    for source in diagnostic:
        t0 = time.time()
        print('collecting diagnostic source', source.name, flush=True)
        record = collect_source_runs(exe, source, refs[source.name], home, tmpdir, cache_root / source.name,
                                     out_dir, args.prefix, run_warm=False)
        record['elapsed_seconds'] = round(time.time() - t0, 3)
        record['diagnostic_only'] = True
        diagnostic_records.append(record)
        print('  diagnostic ready=%s min_cos=%s pass=%s' % (
            record['cold'].get('ready', {}).get('ready_ms'), record['cold'].get('min_cosine'),
            record['cold'].get('all_pass')), flush=True)
    fp16_record = None
    fp16_source = next((s for s in formal if s.name == args.fp16_source), None)
    if fp16_source is not None:
        print('collecting explicit fp16 request-mode isolation for', fp16_source.name, flush=True)
        fp16_record = collect_source_runs(exe, fp16_source, refs[fp16_source.name], home, tmpdir,
                                          cache_root / (fp16_source.name + '-fp16-request'), out_dir, args.prefix,
                                          fp16_request=True)
        original = next(r for r in formal_records if r['name'] == fp16_source.name)
        fp16_ok = (fp16_record['cold'].get('ready', {}).get('ready') and
                   fp16_record['cold'].get('all_pass') and
                   fp16_record['cold'].get('props', {}).get('fields_ok') and
                   fp16_record['cold']['props']['fields'].get('requested_quant') == 'fp16' and
                   fp16_record['cold']['cache']['cache_key'] != original['cold']['cache']['cache_key'] and
                   fp16_record['cold']['props']['fields'].get('index_signature') ==
                   fp16_record['cold']['props']['expected_index_signatures'].get('1024') and
                   fp16_record['cold']['props']['expected_index_preimages'].get('1024') ==
                   original['cold']['props']['expected_index_preimages'].get('1024') + '|requested_quant=fp16')
        fp16_map = {(r['case'], r['dimension']): r.get('actual_embedding') for r in fp16_record['cold']['vectors'] if r.get('status') == 200}
        max_diff = 0.0
        for r in original['cold']['vectors']:
            key = (r['case'], r['dimension'])
            if key in fp16_map and r.get('actual_embedding'):
                a, b = r['actual_embedding'], fp16_map[key]
                if len(a) == len(b):
                    max_diff = max(max_diff, max((abs(x - y) for x, y in zip(a, b)), default=0.0))
        fp16_result = {'source': fp16_source.name, 'all_pass': bool(fp16_ok and fp16_record['cold'].get('all_pass')),
                       'max_abs_diff_vs_original_request_mode': max_diff, 'record': fp16_record}
    else:
        fp16_result = None
    print('collecting derived rejection cases', flush=True)
    rejections = run_rejections(exe, formal if formal else diagnostic, home, tmpdir, out_dir, args.prefix)
    after_snapshots = {s.name: snapshot_source(s.path) for s in formal + diagnostic}
    source_unchanged = {}
    lines_before, lines_after = [], []
    for name in sorted(before_snapshots):
        same = before_snapshots[name] == after_snapshots[name]
        source_unchanged[name] = same
        lines_before.append('== %s (read-only source before) ==\n%s' % (name, snapshot_text(before_snapshots[name])))
        lines_after.append('== %s (read-only source after) ==\n%s' % (name, snapshot_text(after_snapshots[name])))
    (out_dir / ('%s.source-stat-before.txt' % args.prefix)).write_text('\n'.join(lines_before), encoding='utf-8')
    (out_dir / ('%s.source-stat-after.txt' % args.prefix)).write_text('\n'.join(lines_after), encoding='utf-8')
    summary = {
        'collected_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'prefix': args.prefix,
        'issue': 'Ghost233/GhostAneEmbed#73 [T53b2] WeMM NVFP4 导入 (父项 Ghost233/Ghost233HomeRepo#13)',
        'elapsed_seconds': round(time.time() - started, 3),
        'host': host,
        'engine': {'path': str(exe), 'sha256': exe_sha, 'otool_L': str(out_dir / ('%s.otool-L.txt' % args.prefix)),
                   'contains_python_library': 'python' in otool_text.lower(),
                   'links_AppleNeuralEngine': 'AppleNeuralEngine' in otool_text},
        'inputs': {'official_dir': manifest['official_dir'], 'official_revision': manifest.get('official_revision'),
                   'official_hashes': manifest['official_hashes'], 'sources_manifest': str(manifest_path),
                   'sources_manifest_sha256': sha256_file(manifest_path), 'mlx_version': manifest.get('mlx_version'),
                   'reference': str(reference_path), 'reference_sha256': sha256_file(reference_path),
                   'reference_summary': reference.get('reference'), 'official_sanity': reference.get('official_sanity'),
                   'expected_weight_conversion_by_source_dtype': {s.expected_dtype: expected_weight_conversion(s.expected_dtype) for s in formal},
                   'scope': 'WeMM text-trunk MLX NVFP4 (plain and global_scale) and mixed nvfp4/mxfp4/mxfp8/affine text packages only (64-token short bucket, bf16_prefix MRL 64/128/256/512/1024); media towers, batch/long-context and generation are outside T53b2'},
        'cache_root': str(cache_root), 'home_dir': str(home), 'tmp_dir': str(tmpdir),
        'formal_sources': formal_records,
        'diagnostic_sources': diagnostic_records,
        'fp16_request_isolation': fp16_result,
        'rejections': rejections,
        'readonly_sources_unchanged': source_unchanged,
        'summary': {
            'formal_sources': len(formal_records),
            'formal_all_pass': all(r['cold'].get('all_pass') and r.get('warm', {}).get('all_pass') and
                                   r['cold']['props']['fields_ok'] and r['cold']['cache']['manifest_matches'] and
                                   r['cold']['cache']['quantization_layout']['matches_config'] and
                                   r['cold']['cache']['kernel_blobs_ok'] and r['cold']['cache']['index_matches'] and
                                   r['cold']['props']['index_signature_matches_expected_preimage'] and
                                   r.get('warm', {}).get('manifest_bytes_unchanged') and
                                   r.get('warm', {}).get('index_bytes_unchanged') and
                                   r.get('warm', {}).get('cache_hit') for r in formal_records),
            'formal_min_cosine_same_source_fp32_dequant': min((r['cold'].get('min_cosine', -2.0) for r in formal_records), default=None),
            'diagnostic_sources': len(diagnostic_records),
            'diagnostic_all_below_gate': [{'name': r['name'], 'min_cosine': r['cold'].get('min_cosine'),
                                            'all_pass': r['cold'].get('all_pass'),
                                            'vectors': [{'case': v['case'], 'dimension': v['dimension'],
                                                         'cosine': v.get('cosine_vs_same_source_fp32_dequant'),
                                                         'pass': v.get('pass')} for v in r['cold'].get('vectors', [])]}
                                           for r in diagnostic_records],
            'rejections_total': len(rejections), 'rejections_passed': sum(1 for r in rejections if r.get('pass')),
            'readonly_sources_unchanged': all(source_unchanged.values()),
            'fp16_request_isolation_pass': fp16_result['all_pass'] if fp16_result else None,
        },
    }
    out_json = out_dir / ('%s.json' % args.prefix)
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('wrote %s (%d bytes, sha256 %s)' % (out_json, out_json.stat().st_size, sha256_file(out_json)), flush=True)
    print(json.dumps(summary['summary'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
