#!/usr/bin/env python3
# T48 single-case official CPU FP32 diagnostic (text-only weights, memory-frugal).
import gc, json, os, resource, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoModel, AutoTokenizer

md = Path("/Volumes/外挂/cache/wemm-embedding-omni-9B-official")
ref_dir = Path("/Volumes/外挂/cache/ghostane-t48-cache/references-9b-bf16")
out_path = Path("/tmp/t48_fp32_diag.json")

def rss_gb():
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1e9

def cos(a, b):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

manifest = json.loads((ref_dir / "manifest.json").read_text())
ref_vecs = np.load(ref_dir / "vectors.npz")
responses = json.loads(Path("docs/evidence/t48-omni-9b-text.responses.json").read_text())
eng_by_id = {c["id"]: np.asarray(c["response"]["data"][0]["embedding"], dtype=np.float64) for c in responses["cases"]}
tokenizer = AutoTokenizer.from_pretrained(str(md), trust_remote_code=True, local_files_only=True)
emb_id = int(manifest["config_summary"]["embedding_token_id"])
index = json.loads((md / "model.safetensors.index.json").read_text())["weight_map"]

print(f"start rss_gb={rss_gb():.2f}", flush=True)
cfg = AutoConfig.from_pretrained(str(md), trust_remote_code=True, local_files_only=True)
with torch.device("meta"):
    full_model = AutoModel.from_config(cfg, trust_remote_code=True, dtype=torch.float32, attn_implementation="sdpa")
lm = full_model.model.language_model
del full_model
gc.collect()
lm = lm.to_empty(device="cpu")
rot = lm.rotary_emb
inv_freq, attn_scale = rot.compute_default_rope_parameters(rot.config, torch.device("cpu"))
with torch.no_grad():
    rot.inv_freq.copy_(inv_freq.to(torch.float32))
    rot.original_inv_freq.copy_(inv_freq.to(torch.float32))
rot.attention_scaling = float(attn_scale)
print(f"meta materialized rss_gb={rss_gb():.2f} params={sum(1 for _ in lm.parameters())} buffers={[(n, tuple(b.shape)) for n,b in lm.named_buffers()]}", flush=True)

params = dict(lm.named_parameters())
text_keys = {k for k in index if k.startswith("model.language_model.")}
assert len(text_keys) == 426 and len(params) == 426, (len(text_keys), len(params))
shards = sorted({index[k] for k in text_keys})
loaded = 0
t0 = time.perf_counter()
for shard in shards:
    with safe_open(str(md / shard), framework="pt", device="cpu") as f:
        for key in f.keys():
            if not key.startswith("model.language_model."):
                continue
            local = key[len("model.language_model."):]
            target = params[local]
            with torch.no_grad():
                target.copy_(f.get_tensor(key))
            loaded += 1
    gc.collect()
    print(f"loaded shard {shard} total={loaded}/426 rss_gb={rss_gb():.2f} elapsed_s={time.perf_counter()-t0:.1f}", flush=True)
assert loaded == 426
lm.eval()
print(f"FP32 text-only weights loaded rss_gb={rss_gb():.2f} load_s={time.perf_counter()-t0:.1f}", flush=True)

results = {"dtype": "float32", "device": "cpu", "weights": "official text tensors only (model.language_model.*, 426 tensors, BF16->FP32 on copy; visual/audio never materialized)", "peak_rss_gb": None, "cases": {}}
global_t0 = time.perf_counter()
with torch.inference_mode():
    for cid in ("short_en_weather", "len_512_en"):
        c = next(x for x in manifest["cases"] if x["id"] == cid)
        rendered = "\n<" + "|im_start|>user\n" + c["text"] + "<" + "|im_end|>\n"
        ids = list(tokenizer(rendered, add_special_tokens=False)["input_ids"]) + [emb_id]
        inp = torch.tensor([ids], dtype=torch.long)
        mask = torch.ones_like(inp)
        st = time.perf_counter()
        out = lm(input_ids=inp, attention_mask=mask, use_cache=False)
        hidden = out.last_hidden_state[0, -1].detach().to(torch.float32).cpu().numpy()
        ms = (time.perf_counter() - st) * 1000.0
        v = F.normalize(torch.as_tensor(hidden, dtype=torch.float32)[:4096].to(torch.bfloat16), p=2, dim=-1).float().numpy().astype(np.float64)
        bf16_ref = ref_vecs[f"{cid}__4096"].astype(np.float64)
        eng = eng_by_id[cid]
        rec = {
            "tokens": len(ids),
            "finite": bool(np.isfinite(hidden).all()),
            "ms": round(ms, 1),
            "norm": float(np.linalg.norm(v)),
            "cos_engine_vs_fp32": cos(eng, v),
            "cos_bf16ref_vs_fp32": cos(bf16_ref, v),
            "cos_engine_vs_bf16ref": cos(eng, bf16_ref),
            "max_abs_engine_vs_fp32": float(np.max(np.abs(eng - v))),
        }
        results["cases"][cid] = rec
        print(f"FP32 {cid}: {rec}", flush=True)
        del out, inp, mask
        gc.collect()
results["peak_rss_gb"] = rss_gb()
results["elapsed_s"] = round(time.perf_counter() - global_t0, 1)
out_path.write_text(json.dumps(results, indent=2) + "\n")
print("FP32_DIAG_DONE", results["peak_rss_gb"], results["elapsed_s"], flush=True)
