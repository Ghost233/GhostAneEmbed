#!/usr/bin/env python3
"""Real interleaved image/audio/text workload driver for external IOReport via ane_trace."""
from __future__ import annotations
import argparse, http.client, json, os, socket, subprocess, sys, time
from pathlib import Path

def reserve_port():
    s = socket.socket(); s.bind(('127.0.0.1', 0)); p = s.getsockname()[1]; s.close(); return p

def request(port, method, path, body=None, timeout=600):
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    payload = None if body is None else json.dumps(body).encode()
    headers = {} if payload is None else {'Content-Type': 'application/json', 'Content-Length': str(len(payload))}
    c.request(method, path, body=payload, headers=headers); r = c.getresponse()
    data = r.read().decode('utf-8', 'replace'); status = r.status; c.close()
    return status, data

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
    ap.add_argument('--exe', required=True); ap.add_argument('--model-dir', required=True)
    ap.add_argument('--cache-dir', required=True); ap.add_argument('--reference-dir', required=True)
    ap.add_argument('--images-dir', required=True); ap.add_argument('--audio-dir', required=True)
    ap.add_argument('--log', required=True); ap.add_argument('--requests', type=int, default=8)
    ap.add_argument('--ready-idle-ms', type=int, default=1000); ap.add_argument('--ready-timeout-seconds', type=int, default=480)
    args = ap.parse_args(); port = reserve_port()
    env = dict(os.environ); env.pop('GHOSTANE_ANE_LIBRARY_PATH', None)
    log = open(args.log, 'w', encoding='utf-8')
    proc = subprocess.Popen([args.exe, '-m', args.model_dir, '--host', '127.0.0.1', '--port', str(port),
                             '--cache-dir', args.cache_dir], stdout=log, stderr=subprocess.STDOUT, env=env)
    started = time.perf_counter(); code = None
    try:
        while True:
            if proc.poll() is not None:
                print(f'service exited early code={proc.returncode}', file=sys.stderr); return 1
            try:
                status, body = request(port, 'GET', '/health', timeout=5)
                if status == 200 and 'ok' in body: break
            except OSError: pass
            if time.perf_counter() - started > args.ready_timeout_seconds:
                print('service readiness timeout', file=sys.stderr); return 1
            time.sleep(0.05)
        ready_ms = (time.perf_counter() - started) * 1000
        print(f't43b trace workload: ready_ms={ready_ms:.1f} port={port}', flush=True)
        time.sleep(args.ready_idle_ms / 1000.0)
        manifest = json.loads((Path(args.reference_dir) / 'manifest.json').read_text())
        cases = {c['id']: c for c in manifest['cases']}
        reqs = [{'input': resolve_case(cases['interleave-image-text-audio'], args.images_dir, args.audio_dir)},
                {'input': resolve_case(cases['interleave-audio-text-image'], args.images_dir, args.audio_dir)}]
        ok = 0; walls = []
        for i in range(args.requests):
            body = reqs[i % len(reqs)]; t = time.perf_counter()
            status, resp = request(port, 'POST', '/v1/embeddings', body)
            dt = (time.perf_counter() - t) * 1000; walls.append(dt)
            if status == 200 and '"embedding"' in resp and 'wemm interleave request ok:' in resp: ok += 1
            elif status == 200 and '"embedding"' in resp: ok += 1
            else: print(f'request {i} failed status={status} body={resp[:200]}', file=sys.stderr)
        tstatus, tbody = request(port, 'POST', '/v1/embeddings', {'input': 'hello'})
        print(f't43b trace workload: ok_interleave={ok}/{args.requests} interleave_wall_ms={[round(x,1) for x in walls]} '
              f'text_status={tstatus} total_wall_ms={(time.perf_counter()-started)*1000:.1f}', flush=True)
        return 0 if ok == args.requests and tstatus == 200 else 1
    finally:
        if proc.poll() is None: proc.terminate()
        try: code = proc.wait(timeout=60)
        except subprocess.TimeoutExpired: proc.kill(); code = proc.wait()
        log.close(); print(f't43b trace workload: service_exit={code}', flush=True)

if __name__ == '__main__':
    sys.exit(main())
