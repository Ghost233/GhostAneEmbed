#!/usr/bin/env python3
"""External acceptance evidence collector for T16c UD mixed-precision GGUF sources.

External harness only; the native engine runtime has zero Python dependency.
It drives the real ghost-ane-embed process through CLI/HTTP, compares vectors
against the external same-source CPU FP32 dequantization reference (and the
official high-precision reference), inspects generated Core ML cache assets,
captures ANE IOKit attribution and read-only source snapshots.
"""
import argparse, ctypes, datetime, hashlib, http.client, json, math, os, re, shutil, socket, struct, subprocess, sys, threading, time
from pathlib import Path

PREFIX = 't16c-ud-mixed-precision'

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()

def file_snapshot(path):
    st = os.stat(path)
    return {'path': str(path), 'bytes': st.st_size, 'inode': st.st_ino,
            'mtime_ns': st.st_mtime_ns, 'sha256': sha256_file(path)}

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

def child_env(home):
    env = dict(os.environ)
    env.pop('GHOST_ANE_EMBED_CACHE_DIR', None)
    env['HOME'] = str(home)
    env['CFFIXED_USER_HOME'] = str(home)
    env['TMPDIR'] = '/tmp/ghostane-t16c-tmp'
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

class Service:
    def __init__(self, exe, model_path, cache_dir, home, log_path):
        self.port = reserve_port()
        self.log_path = Path(log_path)
        self._log_handle = open(self.log_path, 'wb')
        args = [str(exe), '-m', str(model_path), '--host', '127.0.0.1', '--port', str(self.port), '--cache-dir', str(cache_dir)]
        self.started = time.perf_counter()
        self.proc = subprocess.Popen(args, stdout=self._log_handle, stderr=subprocess.STDOUT, env=child_env(home))
    def wait_ready(self, timeout=420.0):
        loading_samples = 0
        ready = False
        last = (0, '')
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
            time.sleep(0.02)
        ready_ms = (time.perf_counter() - self.started) * 1000.0
        time.sleep(0.15)
        return {'ready': ready, 'ready_ms': ready_ms, 'loading_samples': loading_samples,
                'last_health': {'status': last[0], 'body': last[1]}}
    def log(self):
        return self.log_path.read_text(errors='replace')
    def stop(self):
        try:
            self.proc.terminate()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()
            self.proc.wait(timeout=5)
        self._log_handle.close()
        return {'exit_code': self.proc.returncode, 'clean_sigterm_exit_zero': self.proc.returncode == 0}

def field(line, key):
    match = re.search(r'(?:^| )' + re.escape(key) + r'=([^ ]+)', line)
    return match.group(1) if match else ''

def find_log_line(log, needle):
    for line in log.splitlines():
        if needle in line:
            return line
    return ''

def cosine(a, b):
    if len(a) != len(b) or not a:
        return -2.0
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a)
    nb = sum(y * y for y in b)
    return dot / math.sqrt(na * nb) if na > 0 and nb > 0 else -2.0

def request_embedding(port, text, dimensions=None):
    body = {'input': text, 'model': 'embeddinggemma-2', 'encoding_format': 'float'}
    if dimensions is not None:
        body['dimensions'] = dimensions
    status, raw, elapsed_ms = http_request(port, 'POST', '/v1/embeddings', json.dumps(body))
    parsed = try_json(raw)
    vector, prompt_tokens, model = [], 0, ''
    if isinstance(parsed, dict):
        model = parsed.get('model', '')
        prompt_tokens = int(parsed.get('usage', {}).get('prompt_tokens', 0))
        data = parsed.get('data', [])
        if isinstance(data, list) and len(data) == 1:
            vector = data[0].get('embedding', [])
    return status, raw, elapsed_ms, vector, prompt_tokens, model

def verify_vectors(port, reference_dir, label, threshold_override=None):
    cases_doc = json.loads((Path(reference_dir) / 'cases.json').read_text())
    mrl_doc = json.loads((Path(reference_dir) / 'mrl_cases.json').read_text())
    threshold = float(cases_doc.get('reference', {}).get('cosine_min', 0.999)) if threshold_override is None else float(threshold_override)
    mrl_threshold = threshold if threshold_override is not None else float(cases_doc.get('reference', {}).get('cosine_min', 0.999))
    native_rows = []
    first_vector = []
    for case in cases_doc['cases']:
        status, _, elapsed_ms, vector, tokens, model = request_embedding(port, case['input'])
        finite = bool(vector) and all(math.isfinite(x) for x in vector)
        norm = math.sqrt(sum(x * x for x in vector)) if vector else 0.0
        cos = cosine(vector, case['embedding'])
        max_diff = max((abs(x - y) for x, y in zip(vector, case['embedding'])), default=-1.0)
        expected_tokens = int(case.get('token_count', -1))
        ok = (status == 200 and len(vector) == 768 and finite and abs(norm - 1.0) <= 0.005 and
              cos >= threshold and tokens == expected_tokens and model == 'embeddinggemma-2')
        if not first_vector and vector:
            first_vector = vector
        native_rows.append({'id': case['id'], 'input': case['input'], 'dimensions': 768,
                            'expected': {'cosine_min': threshold, 'prompt_tokens': expected_tokens, 'length': 768},
                            'actual': {'http_status': status, 'prompt_tokens': tokens, 'length': len(vector),
                                       'model': model, 'finite': finite, 'l2_norm': norm, 'cosine': cos,
                                       'max_abs_diff': max_diff, 'elapsed_ms': elapsed_ms},
                            'result': 'PASS' if ok else 'FAIL'})
    mrl_rows = []
    for case in mrl_doc['cases']:
        for dim in (128, 256, 512, 768):
            status, _, elapsed_ms, vector, tokens, model = request_embedding(port, case['input'], dim)
            expected = case['mrl_embeddings'][str(dim)]
            finite = bool(vector) and all(math.isfinite(x) for x in vector)
            norm = math.sqrt(sum(x * x for x in vector)) if vector else 0.0
            cos = cosine(vector, expected)
            max_diff = max((abs(x - y) for x, y in zip(vector, expected)), default=-1.0)
            ok = (status == 200 and len(vector) == dim and finite and abs(norm - 1.0) <= 0.005 and cos >= mrl_threshold)
            mrl_rows.append({'id': case['id'], 'input': case['input'], 'dimensions': dim,
                             'expected': {'cosine_min': mrl_threshold, 'length': dim},
                             'actual': {'http_status': status, 'returned_dimensions': len(vector), 'finite': finite,
                                        'l2_norm': norm, 'cosine': cos, 'max_abs_diff': max_diff, 'elapsed_ms': elapsed_ms},
                             'result': 'PASS' if ok else 'FAIL'})
    overflow_input = cases_doc.get('overflow', {}).get('input', '')
    status, raw, _ = http_request(port, 'POST', '/v1/embeddings', json.dumps({'input': overflow_input}))
    overflow_ok = status == 400 and '77 tokens' in raw and 'exceeds' in raw and '64-token' in raw
    overflow = {'input': overflow_input, 'expected_status': 400, 'http_status': status, 'body': raw,
                'result': 'PASS' if overflow_ok else 'FAIL'}
    summary = {'source': label, 'native_count': len(native_rows),
               'native_all_pass': all(r['result'] == 'PASS' for r in native_rows) and len(native_rows) == 9,
               'native_min_cosine': min(r['actual']['cosine'] for r in native_rows),
               'native_max_abs_diff': max(r['actual']['max_abs_diff'] for r in native_rows),
               'native_all_finite': all(r['actual']['finite'] for r in native_rows),
               'native_max_abs_l2_error': max(abs(r['actual']['l2_norm'] - 1.0) for r in native_rows),
               'mrl_count': len(mrl_rows), 'mrl_all_pass': all(r['result'] == 'PASS' for r in mrl_rows),
               'mrl_all_finite': all(r['actual']['finite'] for r in mrl_rows),
               'mrl_min_cosine_by_dim': {str(dim): min(r['actual']['cosine'] for r in mrl_rows if r['dimensions'] == dim) for dim in (128, 256, 512, 768)},
               'mrl_max_abs_l2_error': max(abs(r['actual']['l2_norm'] - 1.0) for r in mrl_rows),
               'overflow_result': overflow['result']}
    return {'summary': summary, 'native': native_rows, 'mrl': mrl_rows, 'overflow': overflow, 'first_vector': first_vector}

def verify_tokenizer(port, tokenizer_cases_path):
    doc = json.loads(Path(tokenizer_cases_path).read_text())
    ids_by_case = {item['id']: item['expected_ids'] for item in doc['tokenize_cases']}
    tokenize_pass = 0
    tokenize_failures = []
    for item in doc['tokenize_cases']:
        body = {'content': item['text'], 'add_special': item['add_special'], 'parse_special': item['parse_special']}
        status, raw, _ = http_request(port, 'POST', '/tokenize', json.dumps(body))
        parsed = try_json(raw)
        actual = parsed.get('tokens') if isinstance(parsed, dict) else None
        if status == 200 and actual == item['expected_ids']:
            tokenize_pass += 1
        else:
            tokenize_failures.append({'id': item['id'], 'expected': item['expected_ids'], 'actual': actual})
    detokenize_pass = 0
    detokenize_failures = []
    for item in doc['detokenize_cases']:
        ids = ids_by_case.get(item['from_tokenize']) if 'from_tokenize' in item else item.get('ids')
        body = {'tokens': ids, 'skip_special_tokens': item['skip_special_tokens']}
        status, raw, _ = http_request(port, 'POST', '/detokenize', json.dumps(body))
        parsed = try_json(raw)
        actual = parsed.get('content') if isinstance(parsed, dict) else None
        if status == 200 and actual == item['expected_text']:
            detokenize_pass += 1
        else:
            detokenize_failures.append({'id': item['id'], 'expected': item['expected_text'], 'actual': actual})
    return {'tokenize_cases': len(doc['tokenize_cases']), 'tokenize_pass': tokenize_pass,
            'tokenize_failures': tokenize_failures[:5], 'detokenize_cases': len(doc['detokenize_cases']),
            'detokenize_pass': detokenize_pass, 'detokenize_failures': detokenize_failures[:5],
            'all_pass': not tokenize_failures and not detokenize_failures}

def capture_ioreg(class_name):
    rc, output = run_command(['ioreg', '-l', '-w0', '-r', '-c', class_name], timeout=30)
    return {'class': class_name, 'exit_code': rc, 'output': output}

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


def process_rss_kib(pid):
    return process_memory(pid)['resident_kib']

def run_workload(port, sample_input, pid):
    statuses, latencies, tokens = [], [], []
    first_memory = process_memory(pid)
    peak_rss = first_memory['resident_kib']
    peak_footprint = first_memory['phys_footprint_kib']
    memory_source = first_memory['source']
    started = time.perf_counter()
    for index in range(60):
        dim = (0, 128, 256, 512, 768)[index % 5]
        status, _, elapsed, _, prompt_tokens, _ = request_embedding(port, sample_input, None if dim == 0 else dim)
        statuses.append(status)
        latencies.append(elapsed)
        tokens.append(prompt_tokens)
        memory = process_memory(pid)
        if memory['resident_kib'] is not None:
            peak_rss = memory['resident_kib'] if peak_rss is None else max(peak_rss, memory['resident_kib'])
        if memory['phys_footprint_kib'] is not None:
            peak_footprint = memory['phys_footprint_kib'] if peak_footprint is None else max(peak_footprint, memory['phys_footprint_kib'])
        if memory['source']:
            memory_source = memory['source']
    elapsed_s = max(time.perf_counter() - started, 1e-9)
    ordered = sorted(latencies)
    total_tokens = sum(tokens)
    return {'requests': len(statuses), 'all_http_200': all(x == 200 for x in statuses),
            'total_ms': sum(latencies), 'mean_ms': sum(latencies) / len(latencies),
            'p50_ms': ordered[len(ordered) // 2], 'p95_ms': ordered[int(len(ordered) * 0.95) - 1],
            'max_ms': max(ordered), 'statuses': statuses, 'prompt_tokens_per_request': tokens,
            'total_prompt_tokens': total_tokens, 'wall_seconds': elapsed_s,
            'effective_requests_per_sec': len(statuses) / elapsed_s,
            'effective_prompt_tokens_per_sec': total_tokens / elapsed_s,
            'peak_rss_kib': peak_rss, 'peak_phys_footprint_kib': peak_footprint,
            'memory_observation_source': memory_source}

K_BLOCK_BYTES = {10: 84, 11: 110, 12: 144, 13: 176, 14: 210}
TYPE_NAMES = {0: 'F32', 1: 'F16', 8: 'Q8_0', 10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 20: 'IQ4_NL', 23: 'IQ4_XS', 30: 'BF16'}
IQ4_BLOCK_BYTES = {20: 18, 23: 136}
TYPE_COUNT_KEYS = {'F32': 'f32_tensors', 'F16': 'f16_tensors', 'BF16': 'bf16_tensors', 'Q8_0': 'q8_0_tensors',
                   'IQ4_NL': 'iq4_nl_tensors', 'IQ4_XS': 'iq4_xs_tensors',
                   'Q2_K': 'q2_k_tensors', 'Q3_K': 'q3_k_tensors', 'Q4_K': 'q4_k_tensors',
                   'Q5_K': 'q5_k_tensors', 'Q6_K': 'q6_k_tensors'}

def parse_gguf_header(path, read_limit=64 << 20):
    with open(path, 'rb') as handle:
        data = handle.read(read_limit)
    if data[:4] != b'GGUF':
        raise ValueError('not GGUF')
    version, tensor_count, kv_count = struct.unpack_from('<IQQ', data, 4)
    pos = 24
    scalar = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    kv_entries = {}
    def read_string(offset):
        length = struct.unpack_from('<Q', data, offset)[0]
        return data[offset + 8:offset + 8 + length], offset + 8 + length
    def skip_value(offset, value_type):
        if value_type == 8:
            return read_string(offset)[1]
        if value_type == 9:
            element_type, count = struct.unpack_from('<IQ', data, offset)
            offset += 12
            if element_type == 9:
                for _ in range(count):
                    offset = skip_value(offset, 9)
                return offset
            if element_type == 8:
                for _ in range(count):
                    offset = read_string(offset)[1]
                return offset
            return offset + count * scalar[element_type]
        return offset + scalar[value_type]
    for _ in range(kv_count):
        key, pos = read_string(pos)
        value_type = struct.unpack_from('<I', data, pos)[0]
        pos += 4
        kv_entries[key.decode('utf-8', 'replace')] = pos
        if key == b'general.architecture':
            str_len = struct.unpack_from('<Q', data, pos)[0]
            kv_entries['__architecture_value_offset__'] = pos + 8
            kv_entries['__architecture_value_length__'] = str_len
        pos = skip_value(pos, value_type)
    tensors = {}
    def payload_bytes(dims, ggml_type):
        elements = 1
        for dim in dims:
            elements *= dim
        if ggml_type == 8:
            return (elements // 32) * 34
        if ggml_type in K_BLOCK_BYTES:
            return (elements // 256) * K_BLOCK_BYTES[ggml_type]
        if ggml_type == 20:
            return (elements // 32) * 18
        if ggml_type == 23:
            return (elements // 256) * 136
        if ggml_type == 0:
            return elements * 4
        if ggml_type in (1, 30):
            return elements * 2
        raise ValueError(f'unsupported ggml type {ggml_type}')
    for _ in range(tensor_count):
        name_bytes, pos = read_string(pos)
        name = name_bytes.decode('utf-8')
        ndims = struct.unpack_from('<I', data, pos)[0]
        dims_offset = pos + 4
        dims = list(struct.unpack_from('<' + 'Q' * ndims, data, dims_offset))
        pos = dims_offset + 8 * ndims
        ggml_type = struct.unpack_from('<I', data, pos)[0]
        offset = struct.unpack_from('<Q', data, pos + 4)[0]
        tensors[name] = {'dims_offset': dims_offset, 'dims': dims, 'type_offset': pos, 'ggml_type': ggml_type,
                         'offset': offset, 'offset_offset': pos + 4, 'payload_bytes': payload_bytes(dims, ggml_type)}
        pos += 12
    alignment = 32
    if 'general.alignment' in kv_entries:
        alignment = struct.unpack_from('<I', data, kv_entries['general.alignment'])[0]
    header_end = (pos + alignment - 1) // alignment * alignment
    return {'data': data, 'header_end': header_end, 'alignment': alignment, 'tensors': tensors,
            'kv': kv_entries, 'version': version, 'tensor_count': tensor_count}

def write_derived(path, base, mutate):
    header = bytearray(base['data'][:base['header_end']])
    mutate(header, base)
    with open(path, 'wb') as handle:
        handle.write(header)
    os.truncate(path, os.path.getsize(base['source_path']))

def verify_rejections(exe, source_path, label, slug, source_dtype, scratch, home, cache_dir, out_dir, evidence, generic):
    base = parse_gguf_header(source_path)
    base['source_path'] = source_path
    scratch = Path(scratch) / slug
    scratch.mkdir(parents=True, exist_ok=True)
    source_size = os.path.getsize(source_path)
    rows = []
    def run(name, derived_path, needles, expected_description, mutation):
        env = child_env(home)
        rc, log = run_command([str(exe), '-m', str(derived_path), '--host', '127.0.0.1', '--port', str(reserve_port()),
                               '--cache-dir', str(cache_dir)], timeout=30, env=env)
        log_name = f'{PREFIX}.{slug}.reject-{name}.log'
        (Path(out_dir) / log_name).write_text(log)
        ok = rc is not None and rc != 0 and all(needle in log for needle in needles)
        rows.append({'source': label, 'slug': slug, 'scenario': name, 'input': mutation, 'derived_copy': str(derived_path),
                     'expected': expected_description, 'expected_diagnostics': needles, 'exit_code': rc,
                     'actual_diagnostic': log.strip(), 'log_file': log_name, 'result': 'PASS' if ok else 'FAIL'})
    def tensor(name):
        return base['tensors'][name]
    if generic:
        path = scratch / 'missing.gguf'
        def mutate_missing(header, _):
            old, new = b'blk.0.proj.weight', b'blk.0.pr0j.weight'
            pos = header.find(old)
            header[pos:pos + len(old)] = new
        write_derived(path, base, mutate_missing)
        run('missing-tensor', path, ['blk.0.proj.weight', 'language_model.layers.0.ple_block.per_layer_projection.weight', 'missing tensor'],
            'missing tensor named with GGUF name and canonical slot; exit non-zero', 'rename blk.0.proj.weight -> blk.0.pr0j.weight')
        path = scratch / 'shape.gguf'
        info = tensor('blk.0.ffn_down.weight')
        def mutate_shape(header, _):
            struct.pack_into('<Q', header, info['dims_offset'], 1024)
        write_derived(path, base, mutate_shape)
        run('wrong-shape', path, ['blk.0.ffn_down.weight', '[1024, 512]', '[2048, 512]', 'expected'],
            'wrong tensor shape named with actual [1024, 512] and expected [2048, 512]; exit non-zero', 'blk.0.ffn_down.weight ne[0] 2048 -> 1024')
        path = scratch / 'type.gguf'
        info = tensor('blk.0.attn_v.weight')
        original_type = info['ggml_type']
        def mutate_type(header, _):
            struct.pack_into('<I', header, info['type_offset'], 2)
        write_derived(path, base, mutate_type)
        run('unsupported-type-q4-0', path, ['blk.0.attn_v.weight', 'Q4_0', 'code 2', 'unsupported ggml type', 'IQ4_NL', 'IQ4_XS'],
            'unsupported quantized graph tensor type Q4_0 explicitly rejected naming tensor/type/code and supported set (per-tensor F16/BF16/Q8_0/K/IQ4 are accepted); exit non-zero',
            f'blk.0.attn_v.weight type {TYPE_NAMES[original_type]}({original_type}) -> Q4_0(2)')
        path = scratch / 'q81.gguf'
        info = tensor('blk.0.attn_k.weight')
        original_type = info['ggml_type']
        def mutate_q81(header, _):
            struct.pack_into('<I', header, info['type_offset'], 9)
        write_derived(path, base, mutate_q81)
        run('unsupported-q8-1', path, ['blk.0.attn_k.weight', 'Q8_1', 'code 9',
                                      'F32, F16, BF16, Q8_0 and K-quant Q2_K, Q3_K, Q4_K, Q5_K, Q6_K', 'IQ4_NL', 'IQ4_XS'],
            'unsupported quantized type Q8_1 explicitly rejected naming tensor/code and supported types; exit non-zero',
            f'blk.0.attn_k.weight type {TYPE_NAMES[original_type]}({original_type}) -> Q8_1(9)')
        path = scratch / 'q8k.gguf'
        info = tensor('blk.0.attn_k.weight')
        def mutate_q8k(header, _):
            struct.pack_into('<I', header, info['type_offset'], 15)
        write_derived(path, base, mutate_q8k)
        run('unsupported-q8-k', path, ['blk.0.attn_k.weight', 'Q8_K', 'code 15',
                                      'F32, F16, BF16, Q8_0 and K-quant Q2_K, Q3_K, Q4_K, Q5_K, Q6_K', 'IQ4_NL', 'IQ4_XS'],
            'unsupported intermediate Q8_K weight type explicitly rejected naming tensor/code and supported types; exit non-zero',
            f'blk.0.attn_k.weight type {TYPE_NAMES[original_type]}({original_type}) -> Q8_K(15)')
        path = scratch / 'misaligned.gguf'
        info = tensor('blk.0.attn_k.weight')
        def mutate_misaligned(header, _):
            struct.pack_into('<Q', header, info['offset_offset'], info['offset'] + 1)
        write_derived(path, base, mutate_misaligned)
        run('misaligned-offset', path, ['blk.0.attn_k.weight', 'not aligned to 32 bytes'],
            'misaligned tensor data offset named with tensor and alignment rule; exit non-zero', 'blk.0.attn_k.weight data offset + 1')
        path = scratch / 'oob.gguf'
        info = tensor('blk.0.attn_k.weight')
        def mutate_oob(header, _):
            struct.pack_into('<Q', header, info['offset_offset'], (source_size // 32 + 16) * 32)
        write_derived(path, base, mutate_oob)
        run('out-of-bounds-offset', path, ['blk.0.attn_k.weight', 'out of bounds'],
            'out-of-bounds tensor data offset named with tensor and file size; exit non-zero', 'blk.0.attn_k.weight offset beyond file size')
        path = scratch / 'arch.gguf'
        def mutate_arch(header, _):
            offset = base['kv']['__architecture_value_offset__']
            length = base['kv']['__architecture_value_length__']
            replacement = b'gemma-embeddingX'
            assert len(replacement) == length
            header[offset:offset + length] = replacement
        write_derived(path, base, mutate_arch)
        run('architecture-mismatch', path, ['general.architecture', 'gemma-embeddingX', 'gemma-embedding2'],
            'architecture metadata mismatch named with actual and expected architecture; exit non-zero', 'general.architecture -> gemma-embeddingX')
        path = scratch / 'truncated.gguf'
        with open(source_path, 'rb') as handle:
            Path(path).write_bytes(handle.read(32))
        run('truncated-header', path, ['unexpected end of file'], 'truncated GGUF header rejected; exit non-zero', 'first 32 bytes only')
        path = scratch / 'not-gguf.bin'
        Path(path).write_text('this is not a gguf file\n')
        run('non-gguf', path, ['not a GGUF file', 'bad magic'], 'non-GGUF file rejected with bad magic; exit non-zero', 'plain text file')
    target_name = 'blk.0.attn_q.weight'
    target = tensor(target_name)
    ggml_type = target['ggml_type']
    type_name = TYPE_NAMES[ggml_type]
    abs_offset = base['header_end'] + target['offset']
    if ggml_type in K_BLOCK_BYTES:
        block_bytes = K_BLOCK_BYTES[ggml_type]
        d_offset, dmin_offset = ({10: (80, 82), 11: (108, -1), 12: (0, 2), 13: (0, 2), 14: (208, -1)})[ggml_type]
        path = scratch / 'k-block-align.gguf'
        def mutate_align(header, _):
            struct.pack_into('<Q', header, target['dims_offset'], 128)
        write_derived(path, base, mutate_align)
        run('k-super-block-alignment', path, [target_name, type_name, 'super-block alignment', 'ne[0]=128', 'multiple of 256'],
            f'{type_name} super-block alignment violation named with tensor, type and ne[0]; exit non-zero',
            f'{target_name} ne[0] {target["dims"][0]} -> 128 (not multiple of 256)')
        path = scratch / 'k-nonfinite-d.gguf'
        write_derived(path, base, lambda header, _: None)
        with open(path, 'r+b') as handle:
            handle.seek(abs_offset + d_offset)
            handle.write(b'\x00\x7c')
        run('k-nonfinite-d', path, [target_name, type_name, f'non-finite {type_name} scale d', 'raw fp16 0x7c00', 'block 0'],
            f'non-finite {type_name} FP16 d super-scale (+inf) rejected naming tensor, type, field and block 0; exit non-zero',
            f'sparse derived copy with {target_name} block-0 d bytes at file offset {abs_offset + d_offset} set to 0x7c00 (+inf)')
        if dmin_offset >= 0:
            path = scratch / 'k-nonfinite-dmin.gguf'
            write_derived(path, base, lambda header, _: None)
            dmin_abs = abs_offset + block_bytes + dmin_offset
            with open(path, 'r+b') as handle:
                handle.seek(dmin_abs)
                handle.write(b'\x01\x7e')
            run('k-nonfinite-dmin', path, [target_name, type_name, f'non-finite {type_name} scale dmin', 'raw fp16 0x7e01', 'block 1'],
                f'non-finite {type_name} FP16 dmin super-scale (NaN) rejected naming tensor, type, field and block 1; exit non-zero',
                f'sparse derived copy with {target_name} block-1 dmin bytes at file offset {dmin_abs} set to 0x7e01 (NaN)')
    elif ggml_type in IQ4_BLOCK_BYTES:
        block_bytes = IQ4_BLOCK_BYTES[ggml_type]
        block_elements = 32 if ggml_type == 20 else 256
        bad_ne0 = 31 if ggml_type == 20 else 255
        path = scratch / 'iq4-block-align.gguf'
        def mutate_align(header, _):
            struct.pack_into('<Q', header, target['dims_offset'], bad_ne0)
        write_derived(path, base, mutate_align)
        run('iq4-block-alignment', path, [target_name, type_name, 'block alignment', f'ne[0]={bad_ne0}', f'multiple of {block_elements}'],
            f'{type_name} block alignment violation named with tensor, type and ne[0]; exit non-zero',
            f'{target_name} ne[0] {target["dims"][0]} -> {bad_ne0} (not multiple of {block_elements})')
        path = scratch / 'iq4-nonfinite-d.gguf'
        write_derived(path, base, lambda header, _: None)
        with open(path, 'r+b') as handle:
            handle.seek(abs_offset)
            handle.write(b'\x00\x7c')
        run('iq4-nonfinite-d', path, [target_name, type_name, f'non-finite {type_name} scale d', 'raw fp16 0x7c00', 'block 0'],
            f'non-finite {type_name} FP16 d scale (+inf) rejected naming tensor, type, field and block 0; exit non-zero',
            f'sparse derived copy with {target_name} block-0 d bytes at file offset {abs_offset} set to 0x7c00 (+inf)')
        path = scratch / 'iq4-nan-d-block1.gguf'
        write_derived(path, base, lambda header, _: None)
        block1_abs = abs_offset + block_bytes
        with open(path, 'r+b') as handle:
            handle.seek(block1_abs)
            handle.write(b'\x01\x7e')
        run('iq4-nan-d-block1', path, [target_name, type_name, f'non-finite {type_name} scale d', 'raw fp16 0x7e01', 'block 1'],
            f'non-finite {type_name} FP16 d scale (NaN) in block 1 rejected naming tensor, type, field and block 1; exit non-zero',
            f'sparse derived copy with {target_name} block-1 d bytes at file offset {block1_abs} set to 0x7e01 (NaN)')
    last_name = None
    for name, info in base['tensors'].items():
        if base['header_end'] + info['offset'] + info['payload_bytes'] == source_size:
            last_name = name
    if last_name is not None:
        path = scratch / 'truncated-final-block.gguf'
        write_derived(path, base, lambda header, _: None)
        os.truncate(path, source_size - 1)
        run('truncated-final-block', path, [last_name, 'exceeds file size'],
            'tensor whose final block byte is truncated rejected with file bounds diagnostic; exit non-zero',
            f'sparse derived copy truncated to {source_size - 1} bytes (final tensor {last_name})')
    evidence.extend(rows)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exe', default='build/ghost-ane-embed')
    parser.add_argument('--source', action='append', nargs=4, required=True,
                        metavar=('LABEL', 'SLUG', 'GGUF', 'REFERENCE_DIR'))
    parser.add_argument('--official-reference-dir', default='tools/gemma_embedding_reference/references/google-embeddinggemma-2')
    parser.add_argument('--tokenizer-cases', default='tools/gemma_tokenizer_reference/references/google-embeddinggemma-2/cases.json')
    parser.add_argument('--cache-root', default='/Volumes/外挂/cache/t16c-evidence-cache')
    parser.add_argument('--out-dir', default='docs/evidence')
    parser.add_argument('--generic-rejections-slug', default=None)
    args = parser.parse_args()
    exe = Path(args.exe).resolve()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root = Path(args.cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    home = Path('/tmp/ghostane-t16c-home')
    home.mkdir(parents=True, exist_ok=True)
    Path('/tmp/ghostane-t16c-tmp').mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    binary_sha = sha256_file(exe)
    otool_rc, otool = run_command(['otool', '-L', str(exe)])
    (out_dir / f'{PREFIX}.otool-L.txt').write_text(otool)
    _, hardware = run_command(['ioreg', '-l', '-w0', '-r', '-c', 'H11ANEIn'])
    (out_dir / f'{PREFIX}.ane-ioreg-H11ANEIn.txt').write_text(hardware)
    _, uname = run_command(['uname', '-a'])
    _, sw_vers = run_command(['sw_vers'])
    results = {'format': 'ghostane-t16c-gguf-k-quant-evidence/1', 'timestamp_utc': timestamp,
               'binary': str(exe), 'binary_sha256': binary_sha, 'host': {'uname': uname, 'sw_vers': sw_vers},
               'engine_dependency_check': {'otool_L_exit': otool_rc, 'contains_python': 'Python' in otool, 'otool_L': otool.strip().splitlines()},
               'inputs_before': {}, 'inputs_after': {}, 'sources': [], 'rejections': [], 'hardware': {'H11ANEIn': hardware},
               'references': {}, 'check_log': []}
    def check(condition, label):
        results['check_log'].append({'label': label, 'result': 'PASS' if condition else 'FAIL'})
        if not condition:
            print('FAIL:', label, flush=True)
    before_by_label = {}
    for label, slug, gguf_path, ref_dir in args.source:
        before_by_label[label] = file_snapshot(str(Path(gguf_path).resolve()))
    results['inputs_before'] = before_by_label
    official_manifest = Path(args.official_reference_dir) / 'manifest.json'
    if official_manifest.is_file():
        results['references']['official_high_precision'] = try_json(official_manifest.read_text())
    generic_slug = args.generic_rejections_slug or args.source[0][1]
    observed_signatures = {}
    observed_cache_keys = {}
    for label, slug, gguf_path, ref_dir in args.source:
        path = str(Path(gguf_path).resolve())
        ref_path = Path(ref_dir).resolve()
        reference_manifest = json.loads((ref_path / 'manifest.json').read_text())
        expected_dtype = reference_manifest['expected_source_dtype']
        expected_embedding_type = reference_manifest['source']['embedding_table_type']
        expected_source = reference_manifest['source']
        before = before_by_label[label]
        results['references'][label] = reference_manifest
        print(f'collecting {label} ({expected_dtype}): {path}', flush=True)
        check(before['bytes'] == expected_source['bytes'] and before['sha256'] == expected_source['sha256'],
              label + ': input snapshot bytes/SHA-256 match independent reference manifest')
        cache_dir = cache_root / slug
        shutil.rmtree(cache_dir, ignore_errors=True)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cold_log = out_dir / f'{PREFIX}.{slug}.cold.log'
        cold = Service(exe, path, cache_dir, home, cold_log)
        cold_ready = cold.wait_ready(420.0)
        cold_log_text = cold.log()
        entry_dir = ''
        coreml_dir = cache_dir / 'coreml'
        if coreml_dir.exists():
            candidates = [c for c in coreml_dir.iterdir() if c.is_dir() and (c / 'manifest.json').is_file()]
            if candidates:
                candidates.sort(key=lambda p: (p / 'manifest.json').stat().st_mtime_ns, reverse=True)
                entry_dir = str(candidates[0])
        cold_cache_line = find_log_line(cold_log_text, 'coreml cache decision=')
        cold_convert_line = find_log_line(cold_log_text, 'gemma gguf conversion decision=')
        cold_plan_line = find_log_line(cold_log_text, 'compute plan: function=embed_64')
        prop_status, prop_raw, _ = http_request(cold.port, 'GET', '/props')
        models_status, models_raw, _ = http_request(cold.port, 'GET', '/v1/models')
        props = try_json(prop_raw) or {}
        cold_vectors = verify_vectors(cold.port, str(ref_path), label + '/cold')
        cold_official = verify_vectors(cold.port, str(Path(args.official_reference_dir).resolve()),
                                       label + '/official-record-cold', threshold_override=0.0)
        tokenizer_result = verify_tokenizer(cold.port, args.tokenizer_cases)
        ioreg_box, workload_holder = {}, {}
        def capture_thread():
            ioreg_box.update(capture_ioreg('H1xANELoadBalancer'))
        def workload_thread():
            workload_holder.update(run_workload(cold.port, cold_vectors['native'][0]['input'], cold.proc.pid))
        t1 = threading.Thread(target=capture_thread)
        t2 = threading.Thread(target=workload_thread)
        t1.start(); t2.start(); t2.join(); t1.join()
        ioreg_file = f'{PREFIX}.{slug}.ane-ioreg-during.txt'
        ioreg_text = ioreg_box.get('output', '')
        (out_dir / ioreg_file).write_text(ioreg_text)
        pid_marker = f'pid {cold.proc.pid}, ghost-ane-embed'
        ioreg_match = [line.strip() for line in ioreg_text.splitlines() if 'IOUserClientCreator' in line and pid_marker in line]
        cold_stop = cold.stop()
        manifest_path = Path(entry_dir) / 'manifest.json'
        report_path = Path(entry_dir) / 'conversion_report.json'
        manifest = try_json(manifest_path.read_text()) if manifest_path.is_file() else None
        report = try_json(report_path.read_text()) if report_path.is_file() else None
        out_manifest = f'{PREFIX}.{slug}.manifest.json'
        out_report = f'{PREFIX}.{slug}.conversion-report.json'
        if manifest is not None:
            (out_dir / out_manifest).write_text(json.dumps(manifest, indent=2) + '\n')
        if report is not None:
            (out_dir / out_report).write_text(json.dumps(report, indent=2) + '\n')
        check(cold_ready['ready'], label + ': cold service ready (/health 200 ok)')
        check(cold_ready['loading_samples'] > 0, label + ': /health reported 503 loading during cold start')
        check(field(cold_cache_line, 'decision') == 'miss' and field(cold_cache_line, 'action') == 'compile' and
              field(cold_cache_line, 'compile_calls') == '1', label + ': cold cache miss/compile with one Core ML compile call')
        check(field(cold_convert_line, 'decision') == 'generated' and field(cold_convert_line, 'calls') == '1' and
              field(cold_convert_line, 'source_dtype') == expected_dtype and
              field(cold_convert_line, 'source_gguf_sha256') == before['sha256'],
              label + ': cold native GGUF conversion generated package with actual source dtype and source SHA-256')
        check(field(cold_convert_line, 'overflow') == '0' and field(cold_convert_line, 'nonfinite') == '0',
              label + ': conversion reports zero FP16 overflow and zero non-finite graph weights')
        check(field(cold_convert_line, 'weight_tensors') == '412' and field(cold_convert_line, 'weight_elements') == '136784920',
              label + ': conversion graph inventory is 412 tensors / 136,784,920 elements')
        check(prop_status == 200 and props.get('source_dtype') == expected_dtype and
              props.get('requested_quant') == 'original' and props.get('effective_profile') == 'fp16' and
              props.get('profile') == 'fp16' and props.get('compute_units') == 'cpuAndNeuralEngine' and
              props.get('weight_conversion') == expected_dtype + '-to-coreml-fp16+bf16-embedding-table' and
              props.get('modalities') == ['text'] and props.get('mrl_dimensions') == [128, 256, 512, 768],
              label + ': /props reports actual source_dtype, profile, compute units, conversion route, modalities and MRL')
        check(models_status == 200 and 'embeddinggemma-2' in models_raw, label + ': /v1/models lists embeddinggemma-2')
        sig_preimage = props.get('index_signature_preimage', '')
        sig_value = props.get('index_signature', '')
        check(sig_preimage.endswith('|source_dtype=' + expected_dtype) and sig_value == hashlib.sha256(sig_preimage.encode()).hexdigest(),
              label + ': /props IndexSignature preimage appends actual source_dtype and matches SHA-256 signature')
        observed_signatures[label] = sig_value
        check(manifest is not None and report is not None and entry_dir != '',
              label + ': cache entry contains parseable manifest.json and conversion_report.json')
        manifest_ok = isinstance(manifest, dict) and manifest.get('config', {}).get('source_dtype') == expected_dtype and \
                      manifest.get('config', {}).get('profile') == 'fp16' and manifest.get('config', {}).get('requested_quant') == 'original'
        check(manifest_ok, label + ': cache manifest records model/profile/requested_quant and actual source_dtype=' + expected_dtype)
        if field(cold_cache_line, 'key'):
            observed_cache_keys[label] = field(cold_cache_line, 'key')
        report_source_ok = False
        weight_counts_ok = False
        details_counts_ok = False
        tensor_inventory_ok = False
        if isinstance(report, dict):
            details = report.get('source_details', {})
            weights = report.get('weights', {})
            table = report.get('embedding_table', {})
            report_source_ok = (report.get('source_kind') == 'gguf-file' and report.get('source_dtype') == expected_dtype and
                                table.get('source_dtype') == expected_embedding_type and table.get('dtype') == 'bfloat16' and
                                weights.get('tensors') == 412 and weights.get('elements') == 136784920 and
                                weights.get('overflow_count') == 0 and weights.get('nonfinite_count') == 0 and
                                details.get('source_dtype') == expected_dtype and details.get('total_tensors') == 413 and
                                details.get('sliding_window_effective_for_embed64') == 512 and
                                isinstance(report.get('source', {}).get('fingerprint_sha256'), str) and
                                len(report.get('source', {}).get('fingerprint_sha256', '')) == 64)
            expected_graph = dict(expected_source['tensor_type_counts'])
            if expected_embedding_type in expected_graph:
                expected_graph[expected_embedding_type] -= 1
                weight_counts_ok = all(weights.get(TYPE_COUNT_KEYS[t]) == count for t, count in expected_graph.items())
            details_counts_ok = (details.get('tensor_type_counts') == expected_source['tensor_type_counts'] and
                                 details.get('k_quant_blocks') == expected_source['k_quant_blocks'] and
                                 details.get('k_quant_elements') == expected_source['k_quant_elements'] and
                                 details.get('q8_0_blocks') == expected_source['q8_0_blocks'] and
                                 details.get('q8_0_elements') == expected_source['q8_0_elements'] and
                                 details.get('iq4_blocks') == expected_source.get('iq4_blocks') and
                                 details.get('iq4_elements') == expected_source.get('iq4_elements') and
                                 details.get('dynamic_imatrix_recipe') is True and
                                 details.get('recipe') == 'unsloth-ud-dynamic')
            expected_by_name = {name: type_name for type_name, names in expected_source['tensor_names_by_type'].items() for name in names}
            actual_inventory = details.get('tensors', [])
            actual_by_name = {row.get('name'): row.get('dtype') for row in actual_inventory if isinstance(row, dict)}
            tensor_inventory_ok = (len(actual_inventory) == 413 and actual_by_name == expected_by_name)
        check(report_source_ok, label + ': conversion report source dtype/table dtype/fingerprint and clean weight stats match GGUF source')
        check(weight_counts_ok, label + ': conversion report graph weight counts match independent source tensor inventory minus embedding table')
        check(details_counts_ok, label + ': conversion report tensor_type_counts, K/IQ4 block counts, dynamic recipe and Q8_0 counts match independent reference parse')
        check(tensor_inventory_ok, label + ': conversion report per-tensor inventory (413 names and dtypes) matches independent reference tensor_names_by_type')
        check(cold_vectors['summary']['native_all_pass'] and cold_vectors['summary']['mrl_all_pass'] and
              cold_vectors['summary']['overflow_result'] == 'PASS',
              label + ': cold same-source FP32 vectors 9/9 + MRL 36/36 + 77-token rejection PASS')
        check(cold_official['summary']['native_all_pass'] and cold_official['summary']['mrl_all_pass'],
              label + ': cold official high-precision comparison recorded (finite, L2-normalized, exact token counts)')
        check(tokenizer_result['all_pass'], label + ': /tokenize and /detokenize official cases all PASS')
        check(workload_holder.get('requests') == 60 and workload_holder.get('all_http_200'),
              label + ': 60-request real /v1/embeddings workload all HTTP 200')
        check('neural_engine ops=' in cold_plan_line and 'weight=1.000000' in cold_plan_line,
              label + ': compute plan assigns the graph to the Neural Engine with weight 1.000000')
        check(bool(ioreg_match), label + ': service pid attributed to H1xANELoadBalancer during workload')
        check(cold_stop['clean_sigterm_exit_zero'], label + ': cold service shuts down cleanly on SIGTERM')
        manifest_before_warm = manifest_path.read_text() if manifest_path.is_file() else ''
        warm_log = out_dir / f'{PREFIX}.{slug}.warm.log'
        warm = Service(exe, path, cache_dir, home, warm_log)
        warm_ready = warm.wait_ready(240.0)
        warm_log_text = warm.log()
        warm_cache_line = find_log_line(warm_log_text, 'coreml cache decision=')
        warm_convert_line = find_log_line(warm_log_text, 'gemma gguf conversion decision=')
        warm_vectors = verify_vectors(warm.port, str(ref_path), label + '/warm')
        warm_official = verify_vectors(warm.port, str(Path(args.official_reference_dir).resolve()),
                                       label + '/official-record-warm', threshold_override=0.0)
        warm_stop = warm.stop()
        manifest_after_warm = manifest_path.read_text() if manifest_path.is_file() else ''
        warm_max_diff = max((abs(x - y) for x, y in zip(cold_vectors['first_vector'], warm_vectors['first_vector'])), default=1.0)
        check(warm_ready['ready'], label + ': warm cache service ready (/health 200 ok)')
        check(field(warm_cache_line, 'decision') == 'hit' and field(warm_cache_line, 'action') == 'load' and
              field(warm_cache_line, 'compile_calls') == '0', label + ': warm start validates cache hit and performs zero compile calls')
        check(field(warm_convert_line, 'decision') == 'cache-hit' and field(warm_convert_line, 'calls') == '0',
              label + ': warm start reuses generated package/table without re-converting GGUF')
        check(manifest_before_warm == manifest_after_warm, label + ': warm hit leaves manifest bytes untouched')
        check(warm_vectors['summary']['native_all_pass'] and warm_vectors['summary']['mrl_all_pass'] and
              warm_vectors['summary']['overflow_result'] == 'PASS', label + ': warm same-source FP32 vectors 9/9 + MRL 36/36 PASS')
        check(warm_official['summary']['native_all_pass'] and warm_official['summary']['mrl_all_pass'],
              label + ': warm official high-precision comparison recorded')
        check(warm_max_diff <= 1e-6, label + ': warm output matches cold output (max abs diff ' + str(warm_max_diff) + ')')
        check(warm_stop['clean_sigterm_exit_zero'], label + ': warm service shuts down cleanly on SIGTERM')
        scratch = f'/tmp/ghostane-t16c-rejects-{os.getpid()}'
        before_rows = len(results['rejections'])
        try:
            verify_rejections(exe, path, label, slug, expected_dtype, scratch, home,
                              '/tmp/ghostane-t16c-evidence-reject-cache', out_dir, results['rejections'],
                              generic=(slug == generic_slug))
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        for row in results['rejections'][before_rows:]:
            check(row['result'] == 'PASS', label + ' rejection ' + row['scenario'] + ': ' + row['expected'])
        after = file_snapshot(path)
        results['inputs_after'][label] = after
        check(before == after, label + ': source inode/mtime_ns/size/SHA-256 unchanged after cold+warm+rejections')
        results['references'][label] = reference_manifest
        results['sources'].append({'label': label, 'slug': slug, 'path': path,
            'expected_source_dtype': expected_dtype, 'entry_dir': entry_dir, 'cache_dir': str(cache_dir),
            'cold': {'service': cold_ready, 'log_file': cold_log.name, 'cache_decision': cold_cache_line,
                     'conversion': cold_convert_line, 'cache_key': field(cold_cache_line, 'key'),
                     'cache_decision_value': field(cold_cache_line, 'decision'), 'cache_action': field(cold_cache_line, 'action'),
                     'compile_calls': field(cold_cache_line, 'compile_calls'), 'compile_ms': field(cold_cache_line, 'compile_ms'),
                     'load_ms': field(cold_cache_line, 'load_ms'), 'total_cache_ms': field(cold_cache_line, 'total_ms'),
                     'conversion_decision': field(cold_convert_line, 'decision'), 'conversion_calls': field(cold_convert_line, 'calls'),
                     'conversion_ms': field(cold_convert_line, 'conversion_ms'), 'converted_source_dtype': field(cold_convert_line, 'source_dtype'),
                     'source_gguf_sha256_logged': field(cold_convert_line, 'source_gguf_sha256'),
                     'weight_tensors': field(cold_convert_line, 'weight_tensors'), 'weight_elements': field(cold_convert_line, 'weight_elements'),
                     'overflow': field(cold_convert_line, 'overflow'), 'nonfinite': field(cold_convert_line, 'nonfinite'),
                     'max_abs': field(cold_convert_line, 'max_abs'), 'ops': field(cold_convert_line, 'ops'),
                     'blobs': field(cold_convert_line, 'blobs'), 'model_bytes': field(cold_convert_line, 'model_bytes'),
                     'weight_bytes': field(cold_convert_line, 'weight_bytes'), 'plan_line': cold_plan_line,
                     'props_status': prop_status, 'props': props, 'models_status': models_status, 'models': try_json(models_raw),
                     'tokenizer': tokenizer_result, 'vectors': cold_vectors, 'official_reference_vectors': cold_official,
                     'workload': workload_holder, 'ioreg_class': 'H1xANELoadBalancer', 'ioreg_exit': ioreg_box.get('exit_code'),
                     'ioreg_file': ioreg_file, 'server_pid': cold.proc.pid, 'ioreg_pid_match': ioreg_match,
                     'ioreg_pid_attributed': bool(ioreg_match), 'stop': cold_stop},
            'warm': {'service': warm_ready, 'log_file': warm_log.name, 'cache_decision': warm_cache_line,
                     'conversion': warm_convert_line, 'cache_key': field(warm_cache_line, 'key'),
                     'cache_decision_value': field(warm_cache_line, 'decision'), 'cache_action': field(warm_cache_line, 'action'),
                     'compile_calls': field(warm_cache_line, 'compile_calls'), 'compile_ms': field(warm_cache_line, 'compile_ms'),
                     'load_ms': field(warm_cache_line, 'load_ms'), 'total_cache_ms': field(warm_cache_line, 'total_ms'),
                     'conversion_decision': field(warm_convert_line, 'decision'), 'conversion_calls': field(warm_convert_line, 'calls'),
                     'conversion_ms': field(warm_convert_line, 'conversion_ms'), 'manifest_unchanged': manifest_before_warm == manifest_after_warm,
                     'max_abs_diff_vs_cold': warm_max_diff, 'vectors': warm_vectors, 'official_reference_vectors': warm_official, 'stop': warm_stop},
            'manifest_file': out_manifest, 'conversion_report_file': out_report, 'manifest': manifest, 'conversion_report': report,
            'reference_manifest_file': str(ref_path / 'manifest.json'),
            'entry_inventory': sorted(str(p.relative_to(entry_dir)) for p in Path(entry_dir).rglob('*') if p.is_file()) if entry_dir else []})
        del cold, warm
    labels = [s[0] for s in args.source]
    check(len(set(observed_cache_keys.values())) == len(labels) and len(observed_cache_keys) == len(labels),
          'every UD recipe source gets a distinct content-addressed cache key under the shared cache root')
    check(len(set(observed_signatures.values())) == len(labels) and len(observed_signatures) == len(labels),
          'every UD recipe source gets a distinct Gemma GGUF IndexSignature (source_dtype + weight sha isolation)')
    before_lines = [f"{results['inputs_before'][l]['sha256']}  {results['inputs_before'][l]['bytes']}  {results['inputs_before'][l]['path']}" for l in labels]
    after_lines = [f"{results['inputs_after'][l]['sha256']}  {results['inputs_after'][l]['bytes']}  {results['inputs_after'][l]['path']}" for l in labels]
    stat_before = [f"inode={results['inputs_before'][l]['inode']} mtime_ns={results['inputs_before'][l]['mtime_ns']} size={results['inputs_before'][l]['bytes']} {results['inputs_before'][l]['path']}" for l in labels]
    stat_after = [f"inode={results['inputs_after'][l]['inode']} mtime_ns={results['inputs_after'][l]['mtime_ns']} size={results['inputs_after'][l]['bytes']} {results['inputs_after'][l]['path']}" for l in labels]
    (out_dir / f'{PREFIX}.source-sha256-before.txt').write_text('\n'.join(before_lines) + '\n')
    (out_dir / f'{PREFIX}.source-sha256-after.txt').write_text('\n'.join(after_lines) + '\n')
    (out_dir / f'{PREFIX}.source-stat-before.txt').write_text('\n'.join(stat_before) + '\n')
    (out_dir / f'{PREFIX}.source-stat-after.txt').write_text('\n'.join(stat_after) + '\n')
    results['inputs_unchanged'] = all(results['inputs_before'][l] == results['inputs_after'][l] for l in labels)
    passed = sum(1 for row in results['check_log'] if row['result'] == 'PASS')
    failed = len(results['check_log']) - passed
    results['checks'] = {'total': len(results['check_log']), 'pass': passed, 'fail': failed,
                         'failures': [row['label'] for row in results['check_log'] if row['result'] == 'FAIL']}
    results['all_pass'] = failed == 0 and results['inputs_unchanged']
    (out_dir / f'{PREFIX}.json').write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n')
    print('wrote', out_dir / f'{PREFIX}.json', 'checks', passed, 'pass', failed, 'fail', 'all_pass', results['all_pass'], flush=True)
    return 0 if results['all_pass'] else 1

if __name__ == '__main__':
    sys.exit(main())

