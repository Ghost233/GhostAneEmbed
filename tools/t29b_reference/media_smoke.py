#!/usr/bin/env python3
"""T29b optional W8A16 media smoke: real service image+text and audio+text HTTP.

Run from the repository root after collect_evidence.py (warm cache), only in the
external acceptance environment. Native engine runtime still uses zero Python.
"""
import http.client,json,os,socket,subprocess,time,sys,math
exe='./build/ghost-ane-embed'; model='/Volumes/外挂/cache/wemm-embedding-omni-0.9B-official'; cache='/Volumes/外挂/cache/ghostane-t29b-cache'
env=dict(os.environ); env.update(HOME='/tmp/ghostane-t29b-home',CFFIXED_USER_HOME='/tmp/ghostane-t29b-home',TMPDIR='/tmp/ghostane-t29b-tmp')
for k in list(env):
    if k.startswith('GHOSTANE_'): env.pop(k)
s=socket.socket(); s.bind(('127.0.0.1',0)); port=s.getsockname()[1]; s.close()
logpath='docs/evidence/t29b-wemm-w8a16.media-smoke.log'
lf=open(logpath,'w')
p=subprocess.Popen([exe,'-m',model,'--host','127.0.0.1','--port',str(port),'--cache-dir',cache,'--ane-quant','w8a16'],env=env,stdout=lf,stderr=subprocess.STDOUT)
def req(method,path,body=None,timeout=180):
    c=http.client.HTTPConnection('127.0.0.1',port,timeout=timeout)
    headers={}; data=None
    if body is not None:
        data=json.dumps(body,ensure_ascii=False).encode(); headers={'Content-Type':'application/json','Content-Length':str(len(data))}
    c.request(method,path,body=data,headers=headers); r=c.getresponse(); raw=r.read().decode('utf-8','replace'); st=r.status; c.close(); return st,raw
try:
    t0=time.time(); ready=False
    while time.time()-t0<120:
        if p.poll() is not None: break
        try:
            st,b=req('GET','/health',timeout=5)
            if st==200 and 'ok' in b: ready=True; break
        except OSError: pass
        time.sleep(0.05)
    ready_ms=(time.time()-t0)*1000
    out={'ready':ready,'ready_ms':ready_ms,'ane_quant':'w8a16'}
    if ready:
        st,raw=req('GET','/props'); props=json.loads(raw); out['props_modalities']=props.get('modalities'); out['props_profile']=props.get('profile'); out['props_weight_precision']=props.get('weight_precision')
        img='tools/wemm_vision_reference/images/square_gradient_96x96.png'
        st,raw=req('POST','/v1/embeddings',{'input':{'image':img,'text':'a gradient square'}}); root=json.loads(raw) if raw.startswith('{') else {}
        vec=root.get('data',[{}])[0].get('embedding',[]) if st==200 else []
        out['image_text']={'status':st,'dim':len(vec),'finite':all(math.isfinite(x) for x in vec),'l2_norm':math.sqrt(sum(x*x for x in vec)) if vec else None,'requested_quant':root.get('requested_quant'),'effective_profile':root.get('effective_profile'),'weight_precision':root.get('weight_precision'),'activation_precision':root.get('activation_precision'),'usage':root.get('usage'),'error':root.get('error') if st!=200 else None}
        aud='tools/wemm_audio_reference/audio/speech.wav'
        st,raw=req('POST','/v1/embeddings',{'input':{'audio':aud,'text':'a short spoken passage'}}); root=json.loads(raw) if raw.startswith('{') else {}
        vec=root.get('data',[{}])[0].get('embedding',[]) if st==200 else []
        out['audio_text']={'status':st,'dim':len(vec),'finite':all(math.isfinite(x) for x in vec),'l2_norm':math.sqrt(sum(x*x for x in vec)) if vec else None,'requested_quant':root.get('requested_quant'),'effective_profile':root.get('effective_profile'),'weight_precision':root.get('weight_precision'),'activation_precision':root.get('activation_precision'),'usage':root.get('usage'),'error':root.get('error') if st!=200 else None}
        st,raw=req('POST','/v1/embeddings',{'input':'hello world'})
        out['text_recovery']={'status':st,'ok':st==200}
finally:
    if p.poll() is None:
        p.terminate()
        try: p.wait(timeout=30)
        except subprocess.TimeoutExpired: p.kill(); p.wait()
    out['exit_code']=p.returncode
    lf.close()
log=open(logpath).read()
out['multimodal_log']=[l for l in log.splitlines() if 'wemm multimodal request ok:' in l or 'wemm vision ok:' in l or 'wemm audio ok:' in l][:5]
json.dump(out,open('docs/evidence/t29b-wemm-w8a16.media-smoke.json','w'),ensure_ascii=False,indent=1)
print(json.dumps(out,ensure_ascii=False,indent=1)[:6000])
