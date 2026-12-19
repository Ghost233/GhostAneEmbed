#!/usr/bin/env python3
"""T31b optional W4A16 media smoke: real service image+text and audio+text HTTP.

Run from repository root after collect_evidence.py (warm w4a16 cache), only in
the external acceptance environment. Native engine runtime uses zero Python.
This only verifies HTTP 200 / finite / normalized / actual W4A16 text-trunk
profile while vision/audio towers stay CPU FP32 as documented by T40/T41."""
import argparse, http.client, json, math, os, socket, subprocess, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--exe', default='./build/ghost-ane-embed')
ap.add_argument('--model-dir', default='/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official')
ap.add_argument('--cache-dir', default='/Volumes/外挂/cache/ghostane-t31b-cache')
ap.add_argument('--home', default='/tmp/ghostane-t31b-home')
ap.add_argument('--tmp', default='/tmp/ghostane-t31b-tmp')
ap.add_argument('--evidence-dir', default='docs/evidence')
ap.add_argument('--prefix', default='t31b-wemm-w4a16')
args = ap.parse_args()

ev = Path(args.evidence_dir); ev.mkdir(parents=True, exist_ok=True)
Path(args.home).mkdir(parents=True, exist_ok=True)
Path(args.home, 'Library', 'Caches').mkdir(parents=True, exist_ok=True)
Path(args.tmp).mkdir(parents=True, exist_ok=True)
env = {k: v for k, v in os.environ.items() if not k.startswith('GHOSTANE_') and k not in ('HOME','CFFIXED_USER_HOME','TMPDIR')}
env.update(HOME=args.home, CFFIXED_USER_HOME=args.home, TMPDIR=args.tmp)
s = socket.socket(); s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]; s.close()
logpath = ev / f'{args.prefix}.media-smoke.log'
lf = open(logpath, 'w', encoding='utf-8')
proc = subprocess.Popen([args.exe, '-m', args.model_dir, '--host', '127.0.0.1', '--port', str(port),
                         '--cache-dir', args.cache_dir, '--ane-quant', 'w4a16'],
                        env=env, stdout=lf, stderr=subprocess.STDOUT)
def req(method, path, body=None, timeout=180):
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    headers = {}; data = None
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode('utf-8')
        headers = {'Content-Type': 'application/json', 'Content-Length': str(len(data))}
    c.request(method, path, body=data, headers=headers)
    r = c.getresponse(); raw = r.read().decode('utf-8', 'replace'); st = r.status; c.close()
    return st, raw
out = {'ane_quant': 'w4a16'}
try:
    t0 = time.time(); ready = False
    while time.time() - t0 < 180:
        if proc.poll() is not None: break
        try:
            st, b = req('GET', '/health', timeout=5)
            if st == 200 and 'ok' in b: ready = True; break
        except OSError:
            pass
        time.sleep(0.05)
    out['ready'] = ready; out['ready_ms'] = (time.time() - t0) * 1000
    if ready:
        st, raw = req('GET', '/props'); props = json.loads(raw)
        out['props_modalities'] = props.get('modalities')
        out['props_profile'] = props.get('profile')
        out['props_effective_profile'] = props.get('effective_profile')
        out['props_weight_precision'] = props.get('weight_precision')
        out['props_activation_precision'] = props.get('activation_precision')
        out['props_weight_quantization'] = props.get('weight_quantization')
        out['props_weight_storage'] = props.get('weight_storage')
        img = 'tools/wemm_vision_reference/images/square_gradient_96x96.png'
        st, raw = req('POST', '/v1/embeddings', {'input': {'image': img, 'text': 'a gradient square'}})
        root = json.loads(raw) if raw.startswith('{') else {}
        vec = root.get('data', [{}])[0].get('embedding', []) if st == 200 else []
        out['image_text'] = {'status': st, 'dim': len(vec), 'finite': all(math.isfinite(x) for x in vec),
                             'l2_norm': math.sqrt(sum(x*x for x in vec)) if vec else None,
                             'requested_quant': root.get('requested_quant'),
                             'effective_profile': root.get('effective_profile'),
                             'weight_precision': root.get('weight_precision'),
                             'activation_precision': root.get('activation_precision'),
                             'usage': root.get('usage'), 'error': root.get('error') if st != 200 else None}
        aud = 'tools/wemm_audio_reference/audio/speech.wav'
        st, raw = req('POST', '/v1/embeddings', {'input': {'audio': aud, 'text': 'a short spoken passage'}})
        root = json.loads(raw) if raw.startswith('{') else {}
        vec = root.get('data', [{}])[0].get('embedding', []) if st == 200 else []
        out['audio_text'] = {'status': st, 'dim': len(vec), 'finite': all(math.isfinite(x) for x in vec),
                             'l2_norm': math.sqrt(sum(x*x for x in vec)) if vec else None,
                             'requested_quant': root.get('requested_quant'),
                             'effective_profile': root.get('effective_profile'),
                             'weight_precision': root.get('weight_precision'),
                             'activation_precision': root.get('activation_precision'),
                             'usage': root.get('usage'), 'error': root.get('error') if st != 200 else None}
        st, raw = req('POST', '/v1/embeddings', {'input': 'hello world'})
        out['text_recovery'] = {'status': st, 'ok': st == 200 and raw.startswith('{')}
finally:
    if proc.poll() is None:
        proc.terminate()
        try: proc.wait(timeout=30)
        except subprocess.TimeoutExpired: proc.kill(); proc.wait()
    out['exit_code'] = proc.returncode
    lf.close()
log = logpath.read_text(encoding='utf-8', errors='replace')
out['multimodal_log'] = [l for l in log.splitlines() if 'wemm multimodal request ok:' in l or 'wemm audio request ok:' in l or 'wemm vision ok:' in l or 'wemm audio ok:' in l][:8]
out['image_ok'] = bool(out.get('image_text', {}).get('status') == 200 and out['image_text'].get('dim') == 1024 and out['image_text'].get('finite') and out.get('props_profile') == 'ane-w4a16+cpu-fp32')
out['audio_ok'] = bool(out.get('audio_text', {}).get('status') == 200 and out['audio_text'].get('dim') == 1024 and out['audio_text'].get('finite') and out.get('props_profile') == 'ane-w4a16+cpu-fp32')
out['explicit_media_ane_attribution'] = any('text_profile=ane-w4a16+cpu-fp32' in l for l in out['multimodal_log'])
out['pass'] = bool(ready and out.get('image_ok') and out.get('audio_ok') and out.get('text_recovery', {}).get('ok') and out.get('exit_code') == 0)
jpath = ev / f'{args.prefix}.media-smoke.json'
jpath.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
print(json.dumps(out, ensure_ascii=False, indent=1)[:6000])
print(f'media smoke PASS={out["pass"]} evidence={jpath}')
sys.exit(0 if out['pass'] else 1)
