#!/usr/bin/env python3
"""Real-process HTTP acceptance runner for T52c Omni-9B vision + audio + interleave.

Assumes the caller holds an exclusive ANE window (ZERO_ANE_PROCS GO).
Uses read-only official Omni-9B checkpoint and isolated HOME/TMPDIR/cache.
Primary image cases use lossless PNG fixtures; audio cases use PCM16 WAV.
Supplemental raw JPG/WebP cases are recorded but excluded from the primary gate.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import platform
import re
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return int(s.getsockname()[1])


def snapshot_dir(root: Path) -> dict:
    return {
        p.name: {'bytes': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns}
        for p in sorted(root.iterdir())
        if p.is_file()
    }


def data_url(path: Path, mime: str) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode('ascii')
    return f'data:{mime};base64,{b64}'


def mime_for(name: str) -> str:
    ext = Path(name).suffix.lower()
    return {
        '.png': 'image/png',
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.webp': 'image/webp',
        '.wav': 'audio/wav',
    }[ext]


def http_json(method: str, url: str, payload: dict | None = None, timeout: float = 900.0):
    data = None if payload is None else json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={'Content-Type': 'application/json'} if data is not None else {},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode('utf-8')
            return resp.status, json.loads(body), (time.perf_counter() - t0) * 1000.0
    except urllib.error.HTTPError as e:
        body = e.read().decode('utf-8', errors='replace')
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = {'raw': body}
        return e.code, parsed, (time.perf_counter() - t0) * 1000.0


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    return float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64)))


def replace_media_paths(http_input, images_dir: Path, audio_dir: Path):
    if isinstance(http_input, dict):
        out = {}
        for k, v in http_input.items():
            if k == 'image':
                out[k] = data_url(images_dir / v, mime_for(v))
            elif k == 'audio':
                out[k] = data_url(audio_dir / v, mime_for(v))
            else:
                out[k] = v
        return out
    return [replace_media_paths(item, images_dir, audio_dir) for item in http_input]


def sample_ioreg(class_name: str) -> tuple[str, int]:
    proc = subprocess.run(
        ['ioreg', '-r', '-l', '-c', class_name, '-w0'],
        capture_output=True,
        text=True,
        check=False,
    )
    txt = proc.stdout
    return txt, txt.count('IOUserClientCreator')


def count_pid_clients(ioreg_txt: str, pid: int) -> int:
    return len(re.findall(rf'"IOUserClientCreator" = "pid {pid}, ghost-ane-embed"', ioreg_txt))


def wait_for_ready(base_url: str, proc: subprocess.Popen, timeout_s: float = 240.0):
    t0 = time.time()
    loading_seen = 0
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f'server exited early with code {proc.returncode}')
        try:
            code, body, _ = http_json('GET', f'{base_url}/health', timeout=5.0)
            if code == 200 and body.get('status') == 'ok':
                return loading_seen, time.time() - t0
            if code == 503:
                loading_seen += 1
        except Exception:
            pass
        time.sleep(0.4)
    raise RuntimeError('timed out waiting for /health == 200')


def parse_kv(line: str) -> dict:
    out = {}
    for key in ['load_ms', 'total_ms', 'peak_rss_mb', 'weight_tensors', 'source_tensors', 'resource_bytes']:
        m = re.search(rf'{key}=([-0-9.]+)', line)
        if m:
            out[key] = float(m.group(1))
    for key in ['blocks', 'hidden', 'out_hidden', 'whisper_layers', 'qformer_layers', 'chunks', 'windows', 'audio_tokens', 'audio_groups', 'audio_mel_bins']:
        m = re.search(rf'{key}=(\d+)', line)
        if m:
            out[key] = int(m.group(1))
    for key in ['mel_frames', 'duration_s', 'features_ms', 'decode_ms', 'conv_ms', 'whisper_ms', 'qformer_ms', 'project_ms', 'audio_forward_ms', 'audio_total_ms', 'vision_ms', 'forward_ms', 'tokenize_ms']:
        m = re.search(rf'{key}=([-0-9.eE]+)', line)
        if m:
            try:
                out[key] = float(m.group(1))
            except ValueError:
                pass
    for key in ['weight_source', 'resource', 'format', 'source_dtype', 'profile']:
        m = re.search(rf'{key}=(\S+)', line)
        if m:
            out[key] = m.group(1)
    return out


def parse_service_log(log_path: Path) -> dict:
    if not log_path.is_file():
        return {}
    info = {'vision_tower': None, 'audio_tower_startup': None, 'audio_tower_ready': None, 'audio_request_samples': [], 'vision_request_samples': [], 'interleave_request_samples': [], 'other_tower_lines': []}
    for line in log_path.read_text(encoding='utf-8', errors='replace').splitlines():
        if 'wemm vision tower ready:' in line:
            info['vision_tower'] = parse_kv(line)
        elif 'wemm audio tower ready:' in line:
            info['audio_tower_ready'] = parse_kv(line)
        elif 'wemm audio tower:' in line and 'out_hidden=' in line:
            info['audio_tower_startup'] = parse_kv(line) | {'line': line.strip()}
        elif 'wemm audio ok:' in line and len(info['audio_request_samples']) < 12:
            info['audio_request_samples'].append(parse_kv(line))
        elif 'wemm vision ok:' in line and len(info['vision_request_samples']) < 12:
            info['vision_request_samples'].append(parse_kv(line))
        elif 'wemm interleave request ok:' in line and len(info['interleave_request_samples']) < 4:
            info['interleave_request_samples'].append(parse_kv(line))
        elif 'wemm text trunk' in line and len(info['other_tower_lines']) < 8:
            info['other_tower_lines'].append(line.strip())
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--binary', required=True)
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--ref-dir', required=True)
    ap.add_argument('--images-dir', required=True)
    ap.add_argument('--original-images-dir', required=True)
    ap.add_argument('--audio-dir', required=True)
    ap.add_argument('--cache-dir', required=True)
    ap.add_argument('--home-dir', required=True)
    ap.add_argument('--tmp-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--prefix', default='t52c-omni-9b-media')
    ap.add_argument('--threshold', type=float, default=0.999)
    ap.add_argument('--skip-raw', action='store_true')
    args = ap.parse_args()

    binary = Path(args.binary).resolve()
    model_dir = Path(args.model_dir).resolve()
    ref_dir = Path(args.ref_dir).resolve()
    images_dir = Path(args.images_dir).resolve()
    original_images_dir = Path(args.original_images_dir).resolve()
    audio_dir = Path(args.audio_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    prefix = args.prefix
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(args.home_dir).mkdir(parents=True, exist_ok=True)
    Path(args.tmp_dir).mkdir(parents=True, exist_ok=True)

    before_snap = snapshot_dir(model_dir)
    manifest = json.loads((ref_dir / 'manifest.json').read_text())
    default_dim = int(manifest['output_dimension'])
    mrl_dims = [int(x) for x in manifest['mrl_dimensions']]
    vision_cfg = manifest['vision_config']
    audio_cfg = manifest['audio_config']
    qformer_cfg = manifest['qformer_config']
    expected_audio_tokens_per_chunk = int(manifest['audio_tokens_per_chunk'])

    port = free_port()
    base_url = f'http://127.0.0.1:{port}'
    log_path = out_dir / f'{prefix}.service.log'
    env = os.environ.copy()
    env.update({
        'HOME': args.home_dir,
        'CFFIXED_USER_HOME': args.home_dir,
        'TMPDIR': args.tmp_dir,
    })

    cmd = [
        str(binary),
        '-m', str(model_dir),
        '--cache-dir', args.cache_dir,
        '--host', '127.0.0.1',
        '--port', str(port),
    ]
    print('Starting:', ' '.join(cmd), flush=True)
    log_f = open(log_path, 'w', encoding='utf-8')
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    report = {
        'schema': 'ghostane-t52c-omni-9b-media-evidence-v1',
        'model_id': manifest.get('model_id'),
        'model_dir': str(model_dir),
        'binary': str(binary),
        'threshold_cosine': args.threshold,
        'reference_manifest': str(ref_dir / 'manifest.json'),
        'reference_manifest_sha256': __import__('hashlib').sha256((ref_dir / 'manifest.json').read_bytes()).hexdigest(),
        'pid': proc.pid,
        'port': port,
        'host': {
            'platform': platform.platform(),
            'machine': platform.machine(),
            'mac_ver': platform.mac_ver()[0],
            'python': platform.python_version(),
        },
        'command': cmd,
        'env': {'HOME': args.home_dir, 'CFFIXED_USER_HOME': args.home_dir, 'TMPDIR': args.tmp_dir},
        'props_before_media': None,
        'props_after_image': None,
        'props_after_audio': None,
        'models_response': None,
        'image_results': [],
        'raw_image_results': [],
        'audio_results': [],
        'interleave_results': [],
        'rejections': [],
        'recovery': None,
        'ioreg': {},
    }

    try:
        loading_seen, ready_s = wait_for_ready(base_url, proc)
        report['loading_503_samples'] = loading_seen
        report['ready_s'] = ready_s
        print(f'READY in {ready_s:.2f}s (loading_503_samples={loading_seen}, pid={proc.pid})', flush=True)

        code, props0, _ = http_json('GET', f'{base_url}/props')
        assert code == 200, (code, props0)
        report['props_before_media'] = props0
        (out_dir / f'{prefix}.props-initial.json').write_text(json.dumps(props0, indent=2, ensure_ascii=False) + '\n')

        code, models_body, _ = http_json('GET', f'{base_url}/v1/models')
        assert code == 200, (code, models_body)
        report['models_response'] = models_body

        # Check initial lazy state and 9B geometry.
        assert props0.get('model') == 'wemm-embedding-omni-9b', props0.get('model')
        assert props0.get('output_dimensions') == default_dim, props0.get('output_dimensions')
        assert props0.get('mrl_dimensions') == mrl_dims, props0.get('mrl_dimensions')
        assert props0.get('context_length') == 32768, props0.get('context_length')
        modalities = props0.get('modalities', [])
        towers0 = props0.get('modality_towers', {})
        assert set(modalities) == {'text', 'image', 'video', 'audio'}, modalities
        assert towers0['text']['state'] == 'loaded', towers0
        assert towers0['vision']['available'] is True and towers0['vision']['state'] == 'unloaded', towers0
        assert towers0['audio']['available'] is True and towers0['audio']['state'] == 'unloaded', towers0
        vs0 = props0.get('vision_source', {})
        assert vs0.get('blocks') == vision_cfg['depth'] and vs0.get('hidden') == vision_cfg['hidden_size'] and vs0.get('out_hidden') == vision_cfg['out_hidden_size'], vs0
        assert vs0.get('weight_tensors') == 3 + int(vision_cfg['depth']) * 12 + 6, vs0
        print(f"Initial /props verified: lazy unloaded vision({vision_cfg['depth']}x{vision_cfg['hidden_size']}->{vision_cfg['out_hidden_size']}) & audio(available=True)", flush=True)

        baseline_vectors = {}

        def eval_case(case: dict, category: str, src_images_dir: Path, want_mrl: bool = False):
            npz = np.load(ref_dir / case['vector_file'])
            inp = replace_media_paths(case['http_input'], src_images_dir, audio_dir)
            dims = sorted(int(x) for x in case.get('mrl_dims', [])) if want_mrl and case.get('mrl_dims') else [default_dim]
            if default_dim not in dims:
                dims.append(default_dim)
            for d in dims:
                payload = {'model': props0.get('model', 'wemm-embedding-omni-9b'), 'input': inp}
                if d != default_dim:
                    payload['dimensions'] = d
                code, body, ms = http_json('POST', f'{base_url}/v1/embeddings', payload, timeout=900.0)
                if code != 200:
                    raise RuntimeError(f"{category}/{case['id']} dim={d} HTTP {code}: {body}")
                vec = np.asarray(body['data'][0]['embedding'], dtype=np.float32)
                ref_key = f'mrl_{d}' if d != default_dim and f'mrl_{d}' in npz.files else 'final'
                ref = npz[ref_key].astype(np.float32)
                assert vec.shape == ref.shape == (d,), (vec.shape, ref.shape, d)
                finite = bool(np.isfinite(vec).all())
                norm = float(np.linalg.norm(vec.astype(np.float64)))
                l2_err = abs(norm - 1.0)
                cos = cosine(vec, ref)
                max_abs = float(np.max(np.abs(vec - ref)))
                tokens = int(body['usage']['prompt_tokens'])
                ref_tokens = int(case['token_count'])
                ok = finite and l2_err <= 0.005 and cos >= args.threshold and tokens == ref_tokens
                row = {
                    'id': case['id'],
                    'mode': case['mode'],
                    'dim': d,
                    'http': code,
                    'tokens': tokens,
                    'ref_tokens': ref_tokens,
                    'finite': finite,
                    'l2_norm': norm,
                    'l2_err': l2_err,
                    'cosine': cos,
                    'max_abs': max_abs,
                    'latency_ms': ms,
                    'pass': ok,
                }
                print(f"[{category}] {case['id']} dim={d} tok={tokens}/{ref_tokens} cos={cos:.8f} l2={norm:.6f} ms={ms:.1f} pass={ok}", flush=True)
                if category == 'image' and case['id'] == manifest['image_cases'][0]['id'] and d == default_dim:
                    baseline_vectors[(case['id'], d)] = vec.copy()
                yield row

        # 1. Primary PNG image cases + MRL
        for i, case in enumerate(manifest['image_cases']):
            for row in eval_case(case, 'image', images_dir, want_mrl=bool(case.get('mrl_dims'))):
                report['image_results'].append(row)
            if i == 0:
                code, props1, _ = http_json('GET', f'{base_url}/props')
                assert code == 200
                report['props_after_image'] = props1
                (out_dir / f'{prefix}.props-after-image.json').write_text(json.dumps(props1, indent=2, ensure_ascii=False) + '\n')
                t1 = props1.get('modality_towers', {})
                assert t1['vision']['state'] == 'loaded' and t1['audio']['state'] == 'unloaded', t1
                print('After first image: vision=loaded, audio=unloaded (independent lazy load verified!)', flush=True)

        ioreg_during_img, total_clients_img = sample_ioreg('H1xANELoadBalancer')
        (out_dir / f'{prefix}.ane-ioreg-during.txt').write_text(ioreg_during_img)
        io_h11_img, total_h11_img = sample_ioreg('H11ANEIn')
        (out_dir / f'{prefix}.ane-ioreg-H11ANEIn.txt').write_text(io_h11_img)
        report['ioreg']['during_image_pid_clients'] = count_pid_clients(ioreg_during_img, proc.pid)
        report['ioreg']['during_image_total_clients'] = total_clients_img
        report['ioreg']['during_h11_instances'] = total_h11_img
        print(f"ioreg during active image workload: pid_clients={report['ioreg']['during_image_pid_clients']} h11={total_h11_img}", flush=True)

        # 1b. Supplemental raw-codec cases (not part of primary gate)
        if not args.skip_raw:
            for case in manifest.get('raw_image_cases', []):
                for row in eval_case(case, 'raw-image', original_images_dir, want_mrl=False):
                    report['raw_image_results'].append(row)

        # 2. PCM audio cases + MRL
        for i, case in enumerate(manifest['audio_cases']):
            for row in eval_case(case, 'audio', images_dir, want_mrl=bool(case.get('mrl_dims'))):
                report['audio_results'].append(row)
            if i == 0:
                code, props2, _ = http_json('GET', f'{base_url}/props')
                assert code == 200
                report['props_after_audio'] = props2
                (out_dir / f'{prefix}.props-after-audio.json').write_text(json.dumps(props2, indent=2, ensure_ascii=False) + '\n')
                t2 = props2.get('modality_towers', {})
                assert t2['vision']['state'] == 'loaded' and t2['audio']['state'] == 'loaded', t2
                print('After first audio: vision=loaded, audio=loaded', flush=True)

        ioreg_during_audio, total_clients_audio = sample_ioreg('H1xANELoadBalancer')
        (out_dir / f'{prefix}.ane-ioreg-during-audio.txt').write_text(ioreg_during_audio)
        report['ioreg']['during_audio_pid_clients'] = count_pid_clients(ioreg_during_audio, proc.pid)
        report['ioreg']['during_audio_total_clients'] = total_clients_audio
        print(f"ioreg during active audio workload: pid_clients={report['ioreg']['during_audio_pid_clients']}", flush=True)

        # 3. Interleaved case
        for case in manifest['interleave_cases']:
            for row in eval_case(case, 'interleave', images_dir, want_mrl=False):
                report['interleave_results'].append(row)

        # 4. Rejections
        rejection_cases = [
            ('remote-image-url', {'input': {'image': 'https://example.com/a.png'}}, 400),
            ('remote-audio-url', {'input': {'audio': 'https://example.com/a.wav'}}, 400),
            ('corrupt-image-bytes', {'input': {'image': 'data:image/png;base64,bm90LWEtcG5n'}}, 400),
            ('corrupt-audio-bytes', {'input': {'audio': 'data:audio/wav;base64,bm90LWEtd2F2'}}, 400),
            ('invalid-mrl-dim-4097', {'input': 'hello', 'dimensions': 4097}, 400),
        ]
        for name, payload, expected in rejection_cases:
            code, body, ms = http_json('POST', f'{base_url}/v1/embeddings', payload, timeout=60.0)
            ok = code == expected
            report['rejections'].append({
                'id': name,
                'expected_http': expected,
                'actual_http': code,
                'message': json.dumps(body, ensure_ascii=False)[:300],
                'latency_ms': ms,
                'pass': ok,
            })
            print(f'[reject] {name}: expected={expected} actual={code} pass={ok}', flush=True)

        # Recovery: after all rejections, the same primary image case must still
        # return HTTP 200 with finite unit-normalized output matching both the
        # official reference and the pre-rejection engine vector.
        rc = manifest['image_cases'][0]
        rc_dim = default_dim
        rc_npz = np.load(ref_dir / rc['vector_file'])
        rc_ref = rc_npz['final'].astype(np.float32)
        rc_inp = replace_media_paths(rc['http_input'], images_dir, audio_dir)
        rc_payload = {'model': props0.get('model', 'wemm-embedding-omni-9b'), 'input': rc_inp}
        rc_code, rc_body, rc_ms = http_json('POST', f'{base_url}/v1/embeddings', rc_payload, timeout=900.0)
        rc_row = {
            'id': rc['id'],
            'http': rc_code,
            'latency_ms': rc_ms,
            'pass': False,
        }
        if rc_code == 200:
            rc_vec = np.asarray(rc_body['data'][0]['embedding'], dtype=np.float32)
            rc_finite = bool(np.isfinite(rc_vec).all())
            rc_norm = float(np.linalg.norm(rc_vec.astype(np.float64)))
            rc_l2_err = abs(rc_norm - 1.0)
            rc_cos = cosine(rc_vec, rc_ref)
            rc_tokens = int(rc_body['usage']['prompt_tokens'])
            base = baseline_vectors.get((rc['id'], rc_dim))
            rc_ok = (rc_finite and rc_l2_err <= 0.005 and rc_cos >= args.threshold and
                     rc_tokens == int(rc['token_count']) and base is not None and
                     base.shape == rc_vec.shape)
            if rc_ok:
                rc_cos_pre = cosine(rc_vec, base)
                rc_max_abs_pre = float(np.max(np.abs(rc_vec - base)))
                rc_ok = rc_ok and rc_cos_pre >= 0.99999 and rc_max_abs_pre <= 1e-4
                rc_row.update({'cosine_vs_pre_rejection': rc_cos_pre, 'max_abs_vs_pre_rejection': rc_max_abs_pre})
            rc_row.update({
                'dim': rc_dim,
                'tokens': rc_tokens,
                'ref_tokens': int(rc['token_count']),
                'finite': rc_finite,
                'l2_norm': rc_norm,
                'l2_error': rc_l2_err,
                'cosine': rc_cos,
                'pass': bool(rc_ok),
            })
        report['recovery'] = rc_row
        print(f"[recovery] {rc['id']}: http={rc_code} pass={rc_row['pass']} cos={rc_row.get('cosine')} cos_vs_pre={rc_row.get('cosine_vs_pre_rejection')} ms={rc_ms:.1f}", flush=True)

        ioreg_running, running_total = sample_ioreg('H1xANELoadBalancer')
        report['ioreg']['before_exit_pid_clients'] = count_pid_clients(ioreg_running, proc.pid)
        report['ioreg']['before_exit_total_clients'] = running_total

    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        log_f.close()

    time.sleep(0.5)
    ioreg_after, after_total = sample_ioreg('H1xANELoadBalancer')
    report['ioreg']['after_pid_clients'] = count_pid_clients(ioreg_after, proc.pid)
    report['ioreg']['after_total_clients'] = after_total
    report['exit_code'] = proc.returncode
    after_snap = snapshot_dir(model_dir)
    report['source_readonly_unchanged'] = (before_snap == after_snap)
    report['service_log'] = str(log_path)
    report['service_log_metrics'] = parse_service_log(log_path)
    report['reference_config'] = {
        'vision': vision_cfg,
        'audio': audio_cfg,
        'qformer': qformer_cfg,
        'expected_vision_blocks': vision_cfg['depth'],
        'expected_vision_hidden': vision_cfg['hidden_size'],
        'expected_vision_out_hidden': vision_cfg['out_hidden_size'],
        'expected_audio_mel_bins': int(audio_cfg['num_mel_bins']),
        'expected_audio_second_per_window': float(audio_cfg['second_per_window']),
        'expected_audio_tokens_per_chunk': expected_audio_tokens_per_chunk,
        'expected_audio_out_hidden': int(qformer_cfg['out_hidden_size']),
    }

    # Geometry assertions on captured service log metrics.
    sm = report['service_log_metrics']
    vt = sm.get('vision_tower') or {}
    ats = sm.get('audio_tower_startup') or {}
    atr = sm.get('audio_tower_ready') or {}
    expected_audio_tensors = 5 + int(audio_cfg['encoder_layers']) * 15 + 2 + 1 + 2 + int(qformer_cfg['num_hidden_layers']) * 26 + 2
    first_audio = (sm.get('audio_request_samples') or [{}])[0]
    profile_vs = (report.get('props_after_image') or {}).get('vision_source', {})
    geometry_checks = {
        'vision_ready_blocks': vt.get('blocks') == vision_cfg['depth'],
        'vision_profile_hidden': profile_vs.get('hidden') == vision_cfg['hidden_size'],
        'vision_profile_out_hidden': profile_vs.get('out_hidden') == vision_cfg['out_hidden_size'],
        'vision_profile_tensors': profile_vs.get('weight_tensors') == 3 + int(vision_cfg['depth']) * 12 + 6,
        'vision_ready_tensors': vt.get('weight_tensors') == 3 + int(vision_cfg['depth']) * 12 + 6,
        'audio_startup_out_hidden': ats.get('out_hidden') == int(qformer_cfg['out_hidden_size']),
        'audio_startup_whisper_layers': ats.get('whisper_layers') == int(audio_cfg['encoder_layers']),
        'audio_startup_qformer_layers': ats.get('qformer_layers') == int(qformer_cfg['num_hidden_layers']),
        'audio_startup_tensors': ats.get('weight_tensors') == expected_audio_tensors,
        'audio_ready_whisper_layers': atr.get('whisper_layers') == int(audio_cfg['encoder_layers']),
        'audio_ready_qformer_layers': atr.get('qformer_layers') == int(qformer_cfg['num_hidden_layers']),
        'audio_ready_weight_tensors': atr.get('weight_tensors') == expected_audio_tensors,
        'audio_first_request_windows': first_audio.get('windows') == expected_audio_tokens_per_chunk,
        'audio_first_request_tokens': first_audio.get('audio_tokens') == expected_audio_tokens_per_chunk,
        'audio_first_request_mel_frames': first_audio.get('mel_frames') == 3000,
    }
    report['geometry_checks'] = geometry_checks
    report['geometry_all_pass'] = all(geometry_checks.values())

    all_rows = report['image_results'] + report['audio_results'] + report['interleave_results']
    all_pass = (
        bool(all_rows)
        and all(r['pass'] for r in all_rows)
        and all(r['pass'] for r in report['rejections'])
        and bool(report['recovery'] and report['recovery']['pass'])
        and report['geometry_all_pass']
        and report['ioreg'].get('during_image_pid_clients', 0) > 0
        and report['ioreg'].get('during_audio_pid_clients', 0) > 0
        and report['ioreg'].get('after_pid_clients', 1) == 0
        and bool(report.get('source_readonly_unchanged'))
    )
    report['all_pass'] = all_pass
    out_json = out_dir / f'{prefix}.json'
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(f'Wrote {out_json} (all_pass={all_pass})', flush=True)
    return 0 if all_pass else 1


if __name__ == '__main__':
    raise SystemExit(main())
