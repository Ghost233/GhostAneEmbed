#!/usr/bin/env python3
"""Collect real-process CLI/HTTP evidence for T54c2 Gemma MLX multi-tower import.

External acceptance tooling only. Launches the real ghost-ane-embed binary with
read-only MLX multi-tower sources and isolated external cache/HOME/TMPDIR,
queries /health, /props, /v1/models and /v1/embeddings over HTTP, compares
vectors against independently generated same-source CPU FP32 dequantized
references, exercises warm cache reuse, config-change invalidation, missing
tower honest degradation and corrupt/mismatched rejection, samples ANE ioreg
records, and snapshots read-only source trees before/after. Child processes
are stopped only by exact PID (SIGTERM then kill on that PID); never pkill.
"""

import argparse
import hashlib
import json
import os
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

IMAGE_PLACEHOLDER = '<|image|>'
AUDIO_PLACEHOLDER = '<|audio|>'
OFFICIAL_VECTORS = {}

def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()

def snapshot_tree(root):
    out = {}
    root = Path(root)
    if not root.exists():
        return out
    for current, dirs, files in os.walk(root):
        dirs.sort()
        for name in sorted(files):
            path = Path(current) / name
            if not path.is_file() or path.is_symlink():
                continue
            st = path.stat()
            out[str(path.relative_to(root))] = {
                'inode': st.st_ino, 'mtime_ns': st.st_mtime_ns, 'size': st.st_size, 'sha256': sha256_file(path),
            }
    return out

def free_port():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
    sock.close()
    return port

def http_request(method, url, payload=None, timeout=300):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode('utf-8')
        headers['Content-Type'] = 'application/json'
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            return response.status, raw, (time.perf_counter() - started) * 1000.0
    except urllib.error.HTTPError as error:
        raw = error.read()
        return error.code, raw, (time.perf_counter() - started) * 1000.0

def body_json(raw):
    try:
        return json.loads(raw.decode('utf-8'))
    except Exception:
        return {'raw': raw.decode('utf-8', errors='replace')}

def find_lines(log_text, needles):
    return [line for line in log_text.splitlines() if all(n in line for n in needles)]

def remove_tree(path):
    path = Path(path)
    if not path.exists():
        return
    for current, dirs, files in os.walk(path):
        try:
            os.chmod(current, 0o755)
        except OSError:
            pass
        for name in files:
            try:
                os.chmod(Path(current) / name, 0o644)
            except OSError:
                pass
    shutil.rmtree(path)

ACTIVE_SERVICES = []

class Service:
    def __init__(self, exe, args, log_path, env_home, env_tmpdir):
        self.exe = str(exe)
        self.args = [str(a) for a in args]
        self.log_path = str(log_path)
        self.env_home = str(env_home)
        self.env_tmpdir = str(env_tmpdir)
        self.proc = None
        self.port = None
        self.log_handle = None

    def start(self):
        self.port = free_port()
        env = dict(os.environ)
        env['HOME'] = self.env_home
        env['CFFIXED_USER_HOME'] = self.env_home
        env['TMPDIR'] = self.env_tmpdir
        env.pop('GHOST_ANE_EMBED_CACHE_DIR', None)
        command = [self.exe, '--host', '127.0.0.1', '--port', str(self.port)] + self.args
        self.log_handle = open(self.log_path, 'wb')
        self.proc = subprocess.Popen(command, stdout=self.log_handle, stderr=subprocess.STDOUT, env=env)
        ACTIVE_SERVICES.append(self)
        return self

    @property
    def base(self):
        return 'http://127.0.0.1:%d' % self.port

    def wait_ready(self, timeout=420):
        started = time.perf_counter()
        while time.perf_counter() - started < timeout:
            if self.proc.poll() is not None:
                return False, None, round((time.perf_counter() - started) * 1000.0, 2)
            try:
                code, raw, _ = http_request('GET', self.base + '/health', timeout=3)
                if code == 200:
                    return True, body_json(raw), round((time.perf_counter() - started) * 1000.0, 2)
            except Exception:
                pass
            time.sleep(0.1)
        return False, None, round((time.perf_counter() - started) * 1000.0, 2)

    def props(self):
        code, raw, ms = http_request('GET', self.base + '/props')
        return code, body_json(raw), ms

    def models(self):
        code, raw, ms = http_request('GET', self.base + '/v1/models')
        return code, body_json(raw), ms

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.send_signal(signal.SIGTERM)
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
            except Exception:
                pass
        if self.log_handle is not None:
            self.log_handle.flush()
            self.log_handle.close()
            self.log_handle = None
        return self.proc.returncode if self.proc is not None else None

    def log_text(self):
        try:
            return Path(self.log_path).read_text(encoding='utf-8', errors='replace')
        except Exception:
            return ''

def rss_mib(pid):
    try:
        out = subprocess.run(['ps', '-o', 'rss=', '-p', str(pid)], capture_output=True, text=True, timeout=5).stdout.strip()
        return round(int(out) / 1024.0, 2) if out else None
    except Exception:
        return None

def ioreg_snapshot(class_name):
    try:
        return subprocess.run(['ioreg', '-l', '-w0', '-r', '-c', class_name], capture_output=True, text=True, timeout=20).stdout
    except Exception as exc:
        return 'ioreg unavailable: %r' % (exc,)

def percentile(values, pct):
    ordered = sorted(values)
    if not ordered:
        return None
    index = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[index], 3)

def evaluate_case(service, case, ref_dir, images_dir, audio_dir, cosine_min):
    modality = case['id'].split(':', 1)[0]
    inp = {}
    if modality == 'vision':
        inp['image'] = str((images_dir / case['input']['image_file']).resolve())
    else:
        inp['audio'] = str((audio_dir / case['input']['audio_file']).resolve())
    if case['input'].get('text') is not None:
        inp['text'] = case['input']['text']
    code, raw, ms = http_request('POST', service.base + '/v1/embeddings', {'input': inp})
    body = body_json(raw)
    expected = np.asarray(case['embedding'], dtype=np.float64)
    actual = None
    if code == 200 and isinstance(body.get('data'), list) and body['data'] and 'embedding' in body['data'][0]:
        actual = np.asarray(body['data'][0]['embedding'], dtype=np.float64)
    if actual is None:
        return {'id': case['id'], 'input': case['input'], 'expected': {'http': 200, 'dimensions': 768, 'cosine_min': cosine_min},
                'actual': {'http': code, 'response': body, 'latency_ms': round(ms, 3)}, 'passed': False}
    norm = float(np.linalg.norm(actual))
    ref_norm = float(np.linalg.norm(expected))
    cosine = float(np.dot(actual, expected) / (norm * ref_norm)) if norm > 0 and ref_norm > 0 else 0.0
    finite = bool(np.isfinite(actual).all())
    max_abs = float(np.abs(actual - expected).max()) if actual.shape == expected.shape else None
    usage = body.get('usage', {})
    passed = code == 200 and actual.shape == (768,) and finite and abs(norm - 1.0) <= 1e-5 and cosine >= cosine_min and max_abs is not None
    official_cosine = None
    official_gate = None
    official_passed = True
    official = OFFICIAL_VECTORS.get(case['id'])
    if official is not None:
        official_arr = np.asarray(official, dtype=np.float64)
        official_cosine = float(np.dot(actual, official_arr) / (norm * float(np.linalg.norm(official_arr))))
        official_gate = case.get('_official_min')
        if official_gate is not None:
            # Recorded only (T17 precedent): the acceptance gate is the
            # same-source CPU FP32 dequantized reference, not the official
            # high-precision model, which a quantized text trunk legitimately
            # moves by more than the media threshold.
            official_passed = official_cosine >= official_gate
    result = {
        'id': case['id'], 'modality': case['modality'], 'input': case['input'],
        'expected': {'http': 200, 'dimensions': 768, 'finite': True, 'l2_normalized': True, 'cosine_min': cosine_min,
                     'reference_token_count': case.get('token_count')},
        'actual': {'http': code, 'dimensions': int(actual.shape[0]), 'finite': finite, 'l2_norm': round(norm, 9),
                   'cosine': round(cosine, 9), 'max_abs_diff': round(max_abs, 9) if max_abs is not None else None,
                   'prompt_tokens': usage.get('prompt_tokens'), 'latency_ms': round(ms, 3), 'embedding': [float(v) for v in actual]},
        'official_comparison': ({'reference': 'official PyTorch FP32 CPU over BF16 checkpoint', 'cosine': round(official_cosine, 9), 'cosine_min': official_gate, 'passed': bool(official_passed)} if official_cosine is not None else None),
        'passed': bool(passed),
    }
    # Optional MRL 256 dimension check for one vision and one audio case.
    if case['id'] in ('vision:image-text-jpeg-landscape', 'audio:audio-tone1k-text') and '256' in case.get('mrl_embeddings', {}):
        mcode, mraw, mms = http_request('POST', service.base + '/v1/embeddings', {'input': inp, 'dimensions': 256})
        mbody = body_json(mraw)
        mvec = np.asarray(mbody['data'][0]['embedding'], dtype=np.float64) if mcode == 200 else None
        mref = np.asarray(case['mrl_embeddings']['256'], dtype=np.float64)
        if mvec is not None and mvec.shape == (256,):
            mnorm = float(np.linalg.norm(mvec))
            mcos = float(np.dot(mvec, mref) / (mnorm * np.linalg.norm(mref)))
            mok = abs(mnorm - 1.0) <= 1e-5 and mcos >= cosine_min
            result['mrl_256'] = {'expected': {'dimensions': 256, 'cosine_min': cosine_min, 'l2_normalized': True},
                                 'actual': {'http': mcode, 'dimensions': 256, 'l2_norm': round(mnorm, 9), 'cosine': round(mcos, 9),
                                            'latency_ms': round(mms, 3)}, 'passed': bool(mok)}
        else:
            result['mrl_256'] = {'expected': {'http': 200, 'dimensions': 256}, 'actual': {'http': mcode, 'body': mbody}, 'passed': False}
            result['passed'] = False
    return result

def summarize_props(props):
    media = props.get('media_sources', {})
    return {
        'modalities': props.get('modalities'),
        'source_dtype': props.get('source_dtype'),
        'profile': props.get('profile'),
        'requested_quant': props.get('requested_quant'),
        'compute_units': props.get('compute_units'),
        'effective_profile': props.get('effective_profile'),
        'weight_conversion': props.get('weight_conversion'),
        'mrl_dimensions': props.get('mrl_dimensions'),
        'length_buckets': props.get('length_buckets'),
        'weight_source_sha256': props.get('weight_source_sha256'),
        'weight_source_files': props.get('weight_source_files'),
        'index_signature': props.get('index_signature'),
        'media_sources': media,
    }

def run_positive(exe, sources_dir, refs_root, manifest, images_dir, audio_dir, work_root, evidence_dir, prefix, env_home, env_tmpdir, existing=None, on_scenario=None):
    results = list(existing or [])
    completed = {entry['source'] for entry in results}
    for source_name, cosine_min in [('all-affine-4bit-g64', 0.995), ('per-tower-mixed', 0.995), ('media-high-precision', 0.995)]:
        if source_name in completed:
            print('=== positive source %s: reused from previous run ===' % source_name, flush=True)
            continue
        print('=== positive source %s ===' % source_name, flush=True)
        source_dir = sources_dir / source_name
        ref = json.loads((refs_root / source_name / 'reference_cases.json').read_text())
        cache = work_root / ('cache-positive-' + source_name)
        before = snapshot_tree(source_dir)
        log_path = evidence_dir / (prefix + '.' + source_name + '.cold.service.log')
        svc = Service(exe, ['-m', str(source_dir), '--cache-dir', str(cache)], log_path, env_home, env_tmpdir).start()
        ready, health, start_ms = svc.wait_ready()
        scenario = {'source': source_name, 'source_path': str(source_dir), 'source_manifest': manifest['sources'].get(source_name),
                    'cold': {'ready': ready, 'health_ms': start_ms, 'health': health}, 'cases': [], 'passed': False}
        if not ready:
            scenario['cold']['log_tail'] = svc.log_text()[-3000:]
            results.append(scenario)
            svc.stop()
            continue
        code, props, _ = svc.props()
        mcode, models, _ = svc.models()
        scenario['cold']['props_http'] = code
        scenario['cold']['props'] = summarize_props(props)
        scenario['cold']['models_http'] = mcode
        scenario['cold']['models_has_source_dtype'] = ('"source_dtype":"%s"' % manifest['sources'][source_name]['expected']['text']['source_dtype']) in json.dumps(models)
        expected_media = manifest['sources'][source_name]['expected']
        props_media = props.get('media_sources', {})
        modality_section = {'modalities': props.get('modalities')}
        expected_modalities = ['text', 'image', 'video', 'audio']
        modality_ok = props.get('modalities') == expected_modalities
        media_ok = True
        for tower in ('vision', 'audio'):
            got = props_media.get(tower, {})
            exp = expected_media[tower]
            ok = (got.get('available') is True and got.get('source') == 'mlx-native' and
                  got.get('source_dtype') == exp['source_dtype'] and got.get('quantized_modules') == exp['quantized'] and
                  got.get('high_precision_modules') == exp['high_precision'])
            media_ok = media_ok and ok
            modality_section[tower] = {'expected': exp, 'actual': got, 'passed': bool(ok)}
        scenario['cold']['metadata_check'] = {'expected_modalities': expected_modalities, 'actual_modalities': props.get('modalities'),
                                              'passed': bool(modality_ok and media_ok), **modality_section}
        cold_cases = []
        for case in ref['cases']:
            if source_name == 'media-high-precision':
                case['_official_min'] = 0.995
            outcome = evaluate_case(svc, case, refs_root / source_name, images_dir, audio_dir, cosine_min)
            cold_cases.append(outcome)
            print('  cold %s cos=%s ms=%s pass=%s' % (case['id'], outcome['actual'].get('cosine'), outcome['actual'].get('latency_ms'), outcome['passed']), flush=True)
        cold_log = svc.log_text()
        rss = rss_mib(svc.proc.pid)
        # Latency sample: 8 sequential requests for one vision and one audio case.
        latency = {}
        for label, case_id in [('vision', 'vision:image-text-jpeg-landscape'), ('audio', 'audio:audio-tone1k-text')]:
            case = next(c for c in ref['cases'] if c['id'] == case_id)
            times = []
            for _ in range(8):
                out = evaluate_case(svc, case, refs_root / source_name, images_dir, audio_dir, cosine_min)
                times.append(out['actual']['latency_ms'])
            latency[label] = {'samples': 8, 'latency_ms': times, 'min_ms': round(min(times), 3), 'p50_ms': percentile(times, 50),
                              'p95_ms': percentile(times, 95), 'max_ms': round(max(times), 3), 'mean_ms': round(statistics.mean(times), 3),
                              'effective_throughput_req_per_s': round(1000.0 / statistics.mean(times), 3)}
        # Hardware sampling: ioreg during repeated vision/audio requests on loaded service.
        ioreg_samples = []
        vision_case = next(c for c in ref['cases'] if c['id'] == 'vision:image-text-jpeg-landscape')
        audio_case = next(c for c in ref['cases'] if c['id'] == 'audio:audio-speech-text')
        for _ in range(6):
            evaluate_case(svc, vision_case, refs_root / source_name, images_dir, audio_dir, cosine_min)
            ioreg_samples.append(ioreg_snapshot('H1xANELoadBalancer'))
            evaluate_case(svc, audio_case, refs_root / source_name, images_dir, audio_dir, cosine_min)
            ioreg_samples.append(ioreg_snapshot('H1xANELoadBalancer'))
        pid_marker = 'pid %d,' % svc.proc.pid
        hits = sum(1 for sample in ioreg_samples if pid_marker in sample or 'ghost-ane-embed' in sample)
        if source_name == 'all-affine-4bit-g64':
            ioreg_path = evidence_dir / (prefix + '.ane-ioreg-during.txt')
            ioreg_path.write_text('\n\n'.join('=== sample %d ===\n%s' % (i, s) for i, s in enumerate(ioreg_samples)), encoding='utf-8')
        cold_log = svc.log_text()
        scenario['cold'].update({
            'cases': cold_cases,
            'conversion_logs': {
                'vision_generated': find_lines(cold_log, ['gemma vision native conversion ready', 'decision=generated']),
                'vision_cache_hit': find_lines(cold_log, ['gemma vision native conversion:', 'decision=cache-hit']),
                'audio_generated': find_lines(cold_log, ['gemma audio native conversion ready', 'decision=generated']),
                'audio_cache_hit': find_lines(cold_log, ['gemma audio native conversion ready:', 'decision=cache-hit']),
            },
            'compute_plan_logs': find_lines(cold_log, ['compute plan:']),
            'peak_rss_mib_observed': rss,
            'latency_samples': latency,
            'ane_ioreg_samples': len(ioreg_samples), 'ane_ioreg_pid_hits': hits,
        })
        cold_ok = (modality_ok and media_ok and all(c['passed'] for c in cold_cases) and hits > 0 and
                   bool(scenario['cold']['conversion_logs']['vision_generated']) and bool(scenario['cold']['conversion_logs']['audio_generated']))
        cold_returncode = svc.stop()
        scenario['cold']['exit_code'] = cold_returncode
        # Warm restart with same cache: generated/converted caches must be reused (cache-hit) and vectors identical.
        warm_log_path = evidence_dir / (prefix + '.' + source_name + '.warm.service.log')
        svc2 = Service(exe, ['-m', str(source_dir), '--cache-dir', str(cache)], warm_log_path, env_home, env_tmpdir).start()
        wready, whealth, wstart_ms = svc2.wait_ready()
        warm_cases = []
        warm_ok = False
        if wready:
            for case in ref['cases']:
                outcome = evaluate_case(svc2, case, refs_root / source_name, images_dir, audio_dir, cosine_min)
                warm_cases.append(outcome)
                print('  warm %s cos=%s ms=%s pass=%s' % (case['id'], outcome['actual'].get('cosine'), outcome['actual'].get('latency_ms'), outcome['passed']), flush=True)
            warm_log = svc2.log_text()
            cold_by_id = {c['id']: c for c in cold_cases}
            max_diff = 0.0
            for c in warm_cases:
                cold_vec = np.asarray(cold_by_id[c['id']]['actual']['embedding'], dtype=np.float64)
                warm_vec = np.asarray(c['actual']['embedding'], dtype=np.float64)
                max_diff = max(max_diff, float(np.abs(cold_vec - warm_vec).max()))
            warm_hits = {'vision': find_lines(warm_log, ['gemma vision native conversion:', 'decision=cache-hit']),
                         'audio': find_lines(warm_log, ['gemma audio native conversion ready:', 'decision=cache-hit'])}
            scenario['warm'] = {'ready': wready, 'health_ms': wstart_ms, 'cases': warm_cases,
                                'conversion_cache_hits': warm_hits, 'max_abs_cold_warm_diff': round(max_diff, 9),
                                'compute_plan_logs': find_lines(warm_log, ['compute plan:'])}
            warm_ok = all(c['passed'] for c in warm_cases) and bool(warm_hits['vision']) and bool(warm_hits['audio']) and max_diff <= 1e-6
        else:
            scenario['warm'] = {'ready': False, 'health_ms': wstart_ms, 'log_tail': svc2.log_text()[-3000:]}
        scenario['warm']['exit_code'] = svc2.stop()
        after = snapshot_tree(source_dir)
        scenario['source_unchanged'] = before == after
        scenario['passed'] = bool(cold_ok and warm_ok and before == after)
        print('  source %s: cold_ok=%s warm_ok=%s source_unchanged=%s passed=%s' % (source_name, cold_ok, warm_ok, before == after, scenario['passed']), flush=True)
        results.append(scenario)
        if on_scenario is not None:
            on_scenario(results)
    return results

def main():
    here = Path(__file__).resolve().parent
    repo = here.parent.parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--exe', required=True)
    ap.add_argument('--sources-dir', required=True)
    ap.add_argument('--references-dir', required=True)
    ap.add_argument('--images-dir', default=str(repo / 'tools' / 'gemma_vision_reference' / 'images'))
    ap.add_argument('--audio-dir', default=str(repo / 'tools' / 'gemma_audio_reference' / 'audio'))
    ap.add_argument('--official-companion-media-dir', required=True)
    ap.add_argument('--text-only-mlx-source', required=True)
    ap.add_argument('--work-root', required=True)
    ap.add_argument('--evidence-dir', required=True)
    ap.add_argument('--home', default='/tmp/ghostane-t54c2-home')
    ap.add_argument('--tmpdir', default='/tmp/ghostane-t54c2-tmp')
    ap.add_argument('--prefix', default='t54c2-gemma-mlx-multitower')
    ap.add_argument('--resume', action='store_true',
                    help='reuse completed entries from an existing evidence JSON and save after each section')
    args = ap.parse_args()
    exe = Path(args.exe).resolve()
    sources_dir = Path(args.sources_dir).resolve()
    refs_root = Path(args.references_dir).resolve()
    images_dir = Path(args.images_dir).resolve()
    audio_dir = Path(args.audio_dir).resolve()
    companion_dir = Path(args.official_companion_media_dir).resolve()
    text_only_source = Path(args.text_only_mlx_source).resolve()
    work_root = Path(args.work_root).resolve()
    evidence_dir = Path(args.evidence_dir).resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    os.makedirs(args.home, exist_ok=True)
    os.makedirs(args.tmpdir, exist_ok=True)
    manifest = json.loads((sources_dir / 'manifest.json').read_text())
    # Existing official reference vectors (same input fixtures) for an official comparison record.
    vision_official = json.loads((repo / 'tools' / 'gemma_vision_reference' / 'references' / 'google-embeddinggemma-2' / 'vision_cases.json').read_text())
    audio_official = json.loads((repo / 'tools' / 'gemma_audio_reference' / 'references' / 'google-embeddinggemma-2' / 'audio_cases.json').read_text())
    for c in vision_official['cases']:
        OFFICIAL_VECTORS['vision:' + c['id']] = c['mrl_embeddings']['768']
    for c in audio_official['cases']:
        OFFICIAL_VECTORS['audio:' + c['id']] = c['embedding']
    global_checks = {'all_passed': True}
    # Hardware node snapshot.
    hardware = ioreg_snapshot('H11ANEIn')
    (evidence_dir / (args.prefix + '.ane-ioreg-H11ANEIn.txt')).write_text(hardware, encoding='utf-8')
    # Copy same-source reference docs next to evidence for reproducibility.
    refs_copy = {}
    for name in ('all-affine-4bit-g64', 'per-tower-mixed', 'media-high-precision'):
        ref_path = refs_root / name / 'reference_cases.json'
        target = evidence_dir / (args.prefix + '.reference.' + name + '.json')
        shutil.copyfile(ref_path, target)
        refs_copy[name] = {'path': str(ref_path), 'sha256': sha256_file(ref_path), 'evidence_copy': target.name,
                           'source': json.loads(ref_path.read_text())['source']}
    doc = {'format': 'ghostane-embed-gemma-mlx-multitower-evidence/1', 'generated_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
           'binary': {'path': str(exe), 'sha256': sha256_file(exe)}, 'environment': {'home': args.home, 'tmpdir': args.tmpdir, "work_root": str(work_root), "cache_root": str(work_root / 'caches')},
           'sources_dir': str(sources_dir), 'sources_manifest_sha256': sha256_file(sources_dir / 'manifest.json'),
           'reference_generator': str(here / 'generate_reference.py'), 'references': refs_copy,
           'workloads': {}}
    out_path = evidence_dir / (args.prefix + '.json')
    previous = None
    if args.resume and out_path.exists():
        previous = json.loads(out_path.read_text(encoding='utf-8'))
        doc['workloads'] = previous.get('workloads', {})
        print('resuming from %s: completed=%s' % (out_path, ','.join(doc['workloads'])), flush=True)

    def save_doc():
        out_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    def on_positive(results):
        doc['workloads']['positive'] = results
        save_doc()

    positive = run_positive(exe, sources_dir, refs_root, manifest, images_dir, audio_dir, work_root, evidence_dir, args.prefix, args.home, args.tmpdir, existing=doc['workloads'].get('positive'), on_scenario=on_positive)
    doc['workloads']['positive'] = positive
    save_doc()
    global_checks['all_passed'] = global_checks['all_passed'] and all(p['passed'] for p in positive)
    # Config variant invalidation on same cache as all-affine cold run.
    print('=== config variant invalidation ===', flush=True)
    variant_dir = work_root / 'config-variant-all-affine'
    if variant_dir.exists():
        remove_tree(variant_dir)
    variant_dir.mkdir(parents=True)
    source_full = sources_dir / 'all-affine-4bit-g64'
    for fname in ('model.safetensors', 'tokenizer.json'):
        shutil.copyfile(source_full / fname, variant_dir / fname)
    config = json.loads((source_full / 'config.json').read_text())
    config['quantization']['vision_tower.patch_embedder.input_proj'] = {'group_size': 64, 'bits': 4, 'mode': 'affine'}
    config['quantization_config'] = json.loads(json.dumps(config['quantization']))
    (variant_dir / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for fname in ('config.json', 'model.safetensors', 'tokenizer.json'):
        os.chmod(variant_dir / fname, 0o444)
    os.chmod(variant_dir, 0o555)
    variant_before = snapshot_tree(variant_dir)
    variant_cache = work_root / 'cache-positive-all-affine-4bit-g64'
    variant_log = evidence_dir / (args.prefix + '.config-variant.service.log')
    svc = Service(exe, ['-m', str(variant_dir), '--cache-dir', str(variant_cache)], variant_log, args.home, args.tmpdir).start()
    vready, vhealth, vstart = svc.wait_ready()
    variant_doc = {'input': {'description': 'clone of all-affine-4bit-g64 with one explicit vision module override equal to the default rule in config.json/quantization_config (shares cold cache)', 'source_config_sha256': sha256_file(variant_dir / 'config.json'), 'source_model_sha256': sha256_file(variant_dir / 'model.safetensors')},
                   'expected': {'ready': True, 'new_cache_entries_generated': True, 'vectors_equal_cold': True, 'source_unchanged': True}, 'actual': {}}
    if vready:
        ref = json.loads((refs_root / 'all-affine-4bit-g64' / 'reference_cases.json').read_text())
        cold_doc = positive[0]
        cold_by_id = {c['id']: c for c in cold_doc['cold']['cases']}
        cases = []
        for case in ref['cases']:
            out = evaluate_case(svc, case, refs_root / 'all-affine-4bit-g64', images_dir, audio_dir, 0.995)
            cold_vec = np.asarray(cold_by_id[case['id']]['actual']['embedding'], dtype=np.float64)
            vec = np.asarray(out['actual'].get('embedding', [0.0] * 768), dtype=np.float64)
            out['equal_to_cold_max_abs'] = float(np.abs(vec - cold_vec).max()) if vec.shape == cold_vec.shape else None
            cases.append(out)
        vlog = svc.log_text()
        actual = {'ready': True, 'health_ms': vstart, 'cases': cases,
                  'conversion_logs': {'vision_generated': find_lines(vlog, ['gemma vision native conversion ready', 'decision=generated']),
                                      'audio_generated': find_lines(vlog, ['gemma audio native conversion ready', 'decision=generated']),
                                      'vision_cache_hit': find_lines(vlog, ['gemma vision native conversion:', 'decision=cache-hit']),
                                      'audio_cache_hit': find_lines(vlog, ['gemma audio native conversion ready:', 'decision=cache-hit'])}}
        actual['vectors_equal_cold'] = all(c['passed'] and c['equal_to_cold_max_abs'] is not None and c['equal_to_cold_max_abs'] <= 1e-6 for c in cases)
        actual['new_cache_entries_generated'] = bool(actual['conversion_logs']['vision_generated']) and bool(actual['conversion_logs']['audio_generated']) and not actual['conversion_logs']['vision_cache_hit'] and not actual['conversion_logs']['audio_cache_hit']
    else:
        actual = {'ready': False, 'health_ms': vstart, 'log_tail': svc.log_text()[-3000:]}
    actual['exit_code'] = svc.stop()
    actual['source_unchanged'] = snapshot_tree(variant_dir) == variant_before
    variant_doc['actual'] = actual
    variant_doc['passed'] = bool(vready and actual.get('vectors_equal_cold') and actual.get('new_cache_entries_generated') and actual.get('source_unchanged'))
    print('  config variant passed=%s' % variant_doc['passed'], flush=True)
    doc['workloads']['config_variant'] = variant_doc
    save_doc()
    global_checks['all_passed'] = global_checks['all_passed'] and variant_doc['passed']
    # Companion explicit media packages with text-only MLX source.
    print('=== companion media packages ===', flush=True)
    companion_cache = work_root / 'cache-companion-explicit'
    companion_log = evidence_dir / (args.prefix + '.companion-explicit.service.log')
    comp_before = snapshot_tree(companion_dir)
    text_before = snapshot_tree(text_only_source)
    svc = Service(exe, ['-m', str(text_only_source), '--cache-dir', str(companion_cache), '--mmproj', str(companion_dir)], companion_log, args.home, args.tmpdir).start()
    cready, chealth, cstart = svc.wait_ready()
    comp_doc = {'input': {'mlx_text_source': str(text_only_source), 'mmproj_companion_dir': str(companion_dir)},
                'expected': {'ready': True, 'modalities': ['text', 'image', 'video', 'audio'], 'media_sources': {'vision': {'available': True, 'source': 'explicit'}, 'audio': {'available': True, 'source': 'explicit'}}, 'same_precision_vectors_vs_high_precision_reference': True, 'sources_unchanged': True}, 'actual': {}}
    if cready:
        code, props, _ = svc.props()
        ref = json.loads((refs_root / 'media-high-precision' / 'reference_cases.json').read_text())
        comp_cases = []
        for case in ref['cases']:
            case['_official_min'] = 0.995
            out = evaluate_case(svc, case, refs_root / 'media-high-precision', images_dir, audio_dir, 0.995)
            comp_cases.append(out)
            print('  companion %s cos=%s ms=%s pass=%s' % (case['id'], out['actual'].get('cosine'), out['actual'].get('latency_ms'), out['passed']), flush=True)
        clogs = svc.log_text()
        comp_doc['actual'] = {'ready': True, 'health_ms': cstart, 'props': summarize_props(props), 'cases': comp_cases,
                              'conversion_logs': {'vision': find_lines(clogs, ['gemma vision native conversion']), 'audio': find_lines(clogs, ['gemma audio native conversion'])}}
    else:
        comp_doc['actual'] = {'ready': False, 'health_ms': cstart, 'log_tail': svc.log_text()[-3000:]}
    comp_doc['actual']['exit_code'] = svc.stop()
    comp_doc['actual']['sources_unchanged'] = snapshot_tree(companion_dir) == comp_before and snapshot_tree(text_only_source) == text_before
    if cready:
        props = comp_doc['actual']['props']
        ms = props.get('media_sources', {})
        meta_ok = (props.get('modalities') == ['text', 'image', 'video', 'audio'] and ms.get('vision', {}).get('available') is True and ms.get('vision', {}).get('source') == 'explicit' and ms.get('audio', {}).get('available') is True and ms.get('audio', {}).get('source') == 'explicit')
        comp_doc['passed'] = bool(meta_ok and all(c['passed'] for c in comp_doc['actual']['cases']) and comp_doc['actual']['sources_unchanged'])
    else:
        comp_doc['passed'] = False
    print('  companion passed=%s' % comp_doc['passed'], flush=True)
    doc['workloads']['companion_explicit'] = comp_doc
    save_doc()
    global_checks['all_passed'] = global_checks['all_passed'] and comp_doc['passed']
    # Missing tower honest degradation + explicit rejection/recovery.
    missing_doc = {}
    for name, keep, checks in [
        ('vision-only-mlx', 'image', {'expected_modalities': ['text', 'image', 'video'], 'missing': 'audio', 'missing_input_key': 'audio', 'missing_file': 'tone440_0.8s.wav', 'present': 'vision', 'present_case': 'vision:image-text-jpeg-landscape'}),
        ('audio-only-mlx', 'audio', {'expected_modalities': ['text', 'audio'], 'missing': 'vision', 'missing_input_key': 'image', 'missing_file': 'vision_gradient_96x96.png', 'present': 'audio', 'present_case': 'audio:audio-tone1k-text'}),
    ]:
        print('=== missing tower %s ===' % name, flush=True)
        src = sources_dir / name
        cache = work_root / ('cache-' + name)
        log_path = evidence_dir / (args.prefix + '.' + name + '.service.log')
        before = snapshot_tree(src)
        svc = Service(exe, ['-m', str(src), '--cache-dir', str(cache)], log_path, args.home, args.tmpdir).start()
        ready, health, start_ms = svc.wait_ready()
        entry = {'source': name, 'expected': {'ready': True, 'modalities': checks['expected_modalities'], 'missing_tower_available': False, 'missing_request_http': 501, 'present_modality_http': 200, 'text_http': 200, 'source_unchanged': True}, 'actual': {}}
        if ready:
            pcode, props, _ = svc.props()
            missing_path = str((images_dir / checks['missing_file']).resolve()) if checks['missing_input_key'] == 'image' else str((audio_dir / checks['missing_file']).resolve())
            mcode_req, mraw, _ = http_request('POST', svc.base + '/v1/embeddings', {'input': {checks['missing_input_key']: missing_path}})
            mbody = body_json(mraw)
            tcode, traw, _ = http_request('POST', svc.base + '/v1/embeddings', {'input': 'hello world'})
            ref_name = 'all-affine-4bit-g64'
            ref = json.loads((refs_root / ref_name / 'reference_cases.json').read_text())
            case = next(c for c in ref['cases'] if c['id'] == checks['present_case'])
            present_out = evaluate_case(svc, case, refs_root / ref_name, images_dir, audio_dir, 0.995)
            # Recovery after rejection: repeat present modality request.
            recover_out = evaluate_case(svc, case, refs_root / ref_name, images_dir, audio_dir, 0.995)
            log_text = svc.log_text()
            entry['actual'] = {'ready': True, 'health_ms': start_ms, 'props': summarize_props(props), 'missing_request': {'http': mcode_req, 'body': mbody},
                               'text_recovery': {'http': tcode, 'ok': tcode == 200}, 'present_modality': present_out, 'recovery_after_missing_rejection': recover_out,
                               'tower_logs': {'missing_unavailable': find_lines(log_text, ['state=unavailable']), 'ready': find_lines(log_text, ['embedding model loaded'])}}
            ms = entry['actual']['props'].get('media_sources', {})
            missing_status = ms.get(checks['missing'], {})
            ok = (props.get('modalities') == checks['expected_modalities'] and missing_status.get('available') is False and
                  missing_status.get('source') == 'unavailable' and mcode_req == 501 and tcode == 200 and present_out['passed'] and recover_out['passed'])
            entry['passed'] = bool(ok)
        else:
            entry['actual'] = {'ready': False, 'health_ms': start_ms, 'log_tail': svc.log_text()[-3000:]}
            entry['passed'] = False
        entry['actual']['exit_code'] = svc.stop()
        entry['actual']['source_unchanged'] = snapshot_tree(src) == before
        entry['passed'] = bool(entry['passed'] and entry['actual']['source_unchanged'])
        print('  %s passed=%s' % (name, entry['passed']), flush=True)
        missing_doc[name] = entry
        global_checks['all_passed'] = global_checks['all_passed'] and entry['passed']
    doc['workloads']['missing_tower'] = missing_doc
    save_doc()
    # Rejection cases: corrupt/partial/mismatched weights must fail explicitly without serving/props.
    reject_doc = {}
    reject_specs = [
        ('partial-vision-mlx', ['invalid EmbeddingGemma 2 MLX vision source', 'vision_tower.patch_embedder.input_proj.biases']),
        ('partial-audio-mlx', ['invalid EmbeddingGemma 2 MLX audio source', 'audio_tower.layers.0.self_attn.q_proj.linear.biases']),
        ('mismatch-override-mlx', ['vision_tower.encoder.layers.0.self_attn.q_proj.linear', 'scales']),
        ('corrupt-vision-scales-mlx', ['invalid EmbeddingGemma 2 MLX vision source', 'non-finite']),
    ]
    for name, needles in reject_specs:
        print('=== rejection %s ===' % name, flush=True)
        src = sources_dir / name
        cache = work_root / ('cache-reject-' + name)
        log_path = evidence_dir / (args.prefix + '.reject-' + name + '.log')
        before = snapshot_tree(src)
        svc = Service(exe, ['-m', str(src), '--cache-dir', str(cache)], log_path, args.home, args.tmpdir).start()
        started = time.perf_counter()
        while time.perf_counter() - started < 240 and svc.proc.poll() is None:
            try:
                code, _, _ = http_request('GET', svc.base + '/health', timeout=2)
                if code == 200:
                    break
            except Exception:
                pass
            time.sleep(0.2)
        exited = svc.proc.poll() is not None
        rc = svc.stop()
        log_text = svc.log_text()
        missing = [n for n in needles if n not in log_text]
        passed = exited and rc != 0 and not missing
        reject_doc[name] = {'source': name, 'expected': {'exit_before_ready': True, 'nonzero_exit': True, 'diagnostic_substrings': needles},
                            'actual': {'exit_before_ready': exited, 'exit_code': rc, 'missing_diagnostics': missing, 'log_tail': log_text[-2000:]},
                            'passed': bool(passed)}
        print('  reject %s exit_code=%s missing=%s passed=%s' % (name, rc, missing, passed), flush=True)
        global_checks['all_passed'] = global_checks['all_passed'] and passed
    # Mismatched companion package (vision package masquerading as audio name).
    print('=== rejection mismatched companion audio package ===', flush=True)
    wrong_root = work_root / 'mismatched-companion-audio'
    if wrong_root.exists():
        remove_tree(wrong_root)
    wrong_root.mkdir(parents=True)
    shutil.copytree(companion_dir / 'EmbeddingGemma2Vision.mlpackage', wrong_root / 'EmbeddingGemma2Audio.mlpackage')
    shutil.copyfile(companion_dir / 'position_embeddings.f16', wrong_root / 'position_embeddings.f16')
    svc = Service(exe, ['-m', str(text_only_source), '--cache-dir', str(work_root / 'cache-reject-companion'), '--mmproj', str(wrong_root)],
                  evidence_dir / (args.prefix + '.reject-mismatched-companion-audio.log'), args.home, args.tmpdir).start()
    started = time.perf_counter()
    while time.perf_counter() - started < 240 and svc.proc.poll() is None:
        time.sleep(0.2)
    exited = svc.proc.poll() is not None
    rc = svc.stop()
    log_text = svc.log_text()
    needles = ['audio package', 'audio_512']
    missing = [n for n in needles if n not in log_text]
    reject_doc['mismatched-companion-audio'] = {'expected': {'exit_before_ready': True, 'nonzero_exit': True, 'diagnostic_substrings': needles},
        'actual': {'exit_before_ready': exited, 'exit_code': rc, 'missing_diagnostics': missing, 'log_tail': log_text[-2000:]},
        'passed': bool(exited and rc != 0 and not missing)}
    print('  reject mismatched-companion-audio exit_code=%s missing=%s passed=%s' % (rc, missing, reject_doc['mismatched-companion-audio']['passed']), flush=True)
    global_checks['all_passed'] = global_checks['all_passed'] and reject_doc['mismatched-companion-audio']['passed']
    doc['workloads']['rejections'] = reject_doc
    # Recompute from every recorded entry so resumed runs keep the true result.
    passed_flags = [entry['passed'] for entry in doc['workloads'].get('positive', [])]
    for key in ('config_variant', 'companion_explicit'):
        if key in doc['workloads']:
            passed_flags.append(doc['workloads'][key]['passed'])
    for group in ('missing_tower', 'rejections'):
        passed_flags.extend(entry['passed'] for entry in doc['workloads'].get(group, {}).values())
    doc['all_passed'] = bool(passed_flags) and all(passed_flags)
    save_doc()
    print('ALL_PASSED=%s wrote %s' % (doc['all_passed'], out_path))
    return 0 if doc['all_passed'] else 1

if __name__ == '__main__':
    try:
        raise SystemExit(main())
    finally:
        for svc in list(ACTIVE_SERVICES):
            try:
                svc.stop()
            except Exception:
                pass
