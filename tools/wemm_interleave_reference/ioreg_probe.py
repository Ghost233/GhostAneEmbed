#!/usr/bin/env python3
"""Runtime IORegistry probe around three real interleaved requests (T43b evidence)."""
from __future__ import annotations
import argparse, base64, http.client, json, os, signal, socket, subprocess, sys, time
from pathlib import Path

def reserve_port():
    s = socket.socket(); s.bind(('127.0.0.1', 0)); p = s.getsockname()[1]; s.close(); return p
def request(port, method, path, body=None, timeout=600):
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    payload = None if body is None else json.dumps(body).encode()
    headers = {} if payload is None else {'Content-Type': 'application/json', 'Content-Length': str(len(payload))}
    c.request(method, path, body=payload, headers=headers); r = c.getresponse(); data = r.read().decode('utf-8', 'replace'); st = r.status; c.close(); return st, data
def resolve_case(case, images_dir, audio_dir):
    tmpl = case['http_input_template']
    if isinstance(tmpl, str): return tmpl
    media = case['media']; cursor = 0; out = []
    for part in tmpl:
        obj = {}
        for k, v in part.items():
            if k in ('image', 'audio') and v == '__MEDIA__':
                m = media[cursor]; cursor += 1
                obj[k] = str((Path(images_dir if k == 'image' else audio_dir) / m['file']).resolve())
            else: obj[k] = v
        out.append(obj)
    return out
def main():
    ap = argparse.ArgumentParser()
    for name in ('--binary', '--model-dir', '--cache-dir', '--reference-dir', '--images-dir', '--audio-dir', '--out-dir', '--prefix'):
        ap.add_argument(name, required=True)
    ap.add_argument('--ready-timeout-seconds', type=int, default=480)
    args = ap.parse_args(); out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True); port = reserve_port()
    home = os.path.join(os.environ.get('TMPDIR', '/tmp'), 'ghostane-t43b-ioreg-home'); os.makedirs(home, exist_ok=True)
    env = dict(os.environ); env.update(HOME=home, CFFIXED_USER_HOME=home, TMPDIR=home); env.pop('GHOSTANE_ANE_LIBRARY_PATH', None)
    log_path = out_dir / (args.prefix + '.service-ioreg-during.log')
    log = open(log_path, 'wb')
    proc = subprocess.Popen([args.binary, '-m', args.model_dir, '--host', '127.0.0.1', '--port', str(port), '--cache-dir', args.cache_dir], stdout=log, stderr=subprocess.STDOUT, env=env)
    started = time.perf_counter()
    try:
        while True:
            if proc.poll() is not None: print(f'service exited early code={proc.returncode}', file=sys.stderr); return 1
            try:
                st, body = request(port, 'GET', '/health', timeout=5)
                if st == 200: break
            except OSError: pass
            if time.perf_counter() - started > args.ready_timeout_seconds: print('ready timeout', file=sys.stderr); return 1
            time.sleep(0.05)
        ready_ms = (time.perf_counter() - started) * 1000
        manifest = json.loads((Path(args.reference_dir) / 'manifest.json').read_text()); cases = {c['id']: c for c in manifest['cases']}
        ids = ['interleave-image-text-audio', 'interleave-audio-text-image', 'interleave-two-images']
        statuses = []
        for cid in ids:
            body = {'input': resolve_case(cases[cid], args.images_dir, args.audio_dir)}
            st, resp = request(port, 'POST', '/v1/embeddings', body); statuses.append(st)
            if st != 200 or '"embedding"' not in resp: print(f'{cid} failed {st} {resp[:200]}', file=sys.stderr)
        lb = subprocess.run(['ioreg', '-l', '-w0', '-r', '-c', 'H1xANELoadBalancer'], capture_output=True, text=True, check=True).stdout
        (out_dir / (args.prefix + '.ane-ioreg-during.txt')).write_text(lb)
        h11 = subprocess.run(['ioreg', '-l', '-w0', '-r', '-c', 'H11ANEIn'], capture_output=True, text=True, check=True).stdout
        (out_dir / (args.prefix + '.ane-ioreg-H11ANEIn.txt')).write_text(h11)
        needle = f'pid {proc.pid}, ghost-ane-embed'
        hits = lb.count(needle)
        print(f't43b ioreg probe: pid={proc.pid} ready_ms={ready_ms:.1f} statuses={statuses} creator_hits={hits} h11_lines={len(h11.splitlines())}', flush=True)
        return 0 if statuses == [200, 200, 200] and hits > 0 else 1
    finally:
        if proc.poll() is None: proc.send_signal(signal.SIGTERM)
        try: code = proc.wait(timeout=60)
        except subprocess.TimeoutExpired: proc.kill(); code = proc.wait()
        log.close(); print(f't43b ioreg probe: service_exit={code}', flush=True)

if __name__ == '__main__':
    sys.exit(main())
