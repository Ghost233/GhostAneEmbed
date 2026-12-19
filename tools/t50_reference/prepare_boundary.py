#!/usr/bin/env python3
"""Offline boundary-text preparation for T50 WeMM-Embedding-4B exact 32768/32769 checks.

Runs ONLY in the external acceptance venv (no ANE process). Uses the official
WeMM-Embedding-4B AutoProcessor apply_chat_template + tokenizer to build plain
texts whose full native template prompt has exactly 32768 and 32769 tokens
(including trailing <embedding> id 248077). Also writes a fixture for the native
C++ WemmTokenizer offline cross-check (wemm_tokenizer_tests).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

SHORT_RECOVERY_TEXT = "What is the weather in Tokyo tomorrow?"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    import torch
    import transformers
    from transformers import AutoProcessor

    model_dir = Path(args.model_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    tok_cfg = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    emb_id = next(int(t["id"]) for t in tok_cfg["added_tokens"] if t["content"] == "<embedding>")
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg = cfg["text_config"]
    output_dim = int(cfg.get("embedding_dimension", text_cfg["hidden_size"]))
    max_tokens = min(int(text_cfg.get("max_position_embeddings", 32768)), 32768)
    if max_tokens != 32768:
        raise RuntimeError(f"unexpected 4B supported context boundary {max_tokens}")

    processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    tokenizer = processor.tokenizer

    def official_ids(text: str):
        msgs = [{"role": "user", "content": text}]
        rendered = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        inp = processor(text=rendered, return_tensors="pt")
        ids = inp["input_ids"][0].tolist()
        raw_ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        return len(ids), ids, rendered, raw_ids

    def build_exact(target_tokens: int):
        # Same construction as #63 T47 / #65 T49: repeated "a " units adjusted
        # against the actual model chat template and tokenizer.
        text = ("a " * (target_tokens - 20)).rstrip()
        n, ids, rendered, raw_ids = official_ids(text)
        while n < target_tokens:
            text += " a"
            n, ids, rendered, raw_ids = official_ids(text)
        while n > target_tokens:
            if not text.endswith(" a"):
                raise RuntimeError(f"cannot shrink text to {target_tokens} tokens cleanly")
            text = text[:-2].rstrip()
            n, ids, rendered, raw_ids = official_ids(text)
        if n != target_tokens:
            raise RuntimeError(f"expected {target_tokens} tokens, got {n}")
        if ids[-1] != emb_id:
            raise RuntimeError(f"prompt does not end with <embedding> id {emb_id}: tail={ids[-5:]}")
        if raw_ids != ids[:-1]:
            raise RuntimeError("processor tokenization differs from raw tokenizer(rendered)")
        if text != text.strip() or not text.startswith("a") or not text.endswith("a"):
            raise RuntimeError("boundary text is not trimmed plain text")
        return text, ids, rendered

    t32768, ids32768, rendered32768 = build_exact(32768)
    t32769, ids32769, rendered32769 = build_exact(32769)
    short_n, short_ids, short_rendered, _ = official_ids(SHORT_RECOVERY_TEXT)

    p32768 = out_dir / "boundary_32768.txt"
    p32769 = out_dir / "boundary_32769.txt"
    p32768.write_text(t32768, encoding="utf-8")
    p32769.write_text(t32769, encoding="utf-8")

    manifest = {
        "schema": "ghostane-t50-wemm-4b-boundary-prep-v1",
        "model_id": "tencent/WeMM-Embedding-4B",
        "model_dir": str(model_dir),
        "config_architectures": cfg.get("architectures"),
        "embedding_token_id": emb_id,
        "output_dimension": output_dim,
        "max_tokens": max_tokens,
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "processor_class": type(processor).__name__,
        },
        "boundary_32768": {
            "file": p32768.name, "path": str(p32768), "chars": len(t32768),
            "sha256": sha256_text(t32768), "token_count": len(ids32768),
            "first_ids": ids32768[:8], "last_ids": ids32768[-8:],
            "rendered_prefix_repr": repr(rendered32768[:24]),
            "rendered_suffix_repr": repr(rendered32768[-24:]),
            "template_sha256": sha256_text(rendered32768),
        },
        "boundary_32769": {
            "file": p32769.name, "path": str(p32769), "chars": len(t32769),
            "sha256": sha256_text(t32769), "token_count": len(ids32769),
            "first_ids": ids32769[:8], "last_ids": ids32769[-8:],
            "template_sha256": sha256_text(rendered32769),
        },
        "recovery_text": {
            "text": SHORT_RECOVERY_TEXT, "sha256": sha256_text(SHORT_RECOVERY_TEXT),
            "token_count": len(short_ids), "first_ids": short_ids[:8], "last_ids": short_ids[-8:],
        },
    }
    (out_dir / "boundary_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    fixture = {"cases": [
        {"text": t32768, "input_ids": ids32768},
        {"text": t32769, "input_ids": ids32769},
        {"text": SHORT_RECOVERY_TEXT, "input_ids": short_ids},
    ]}
    (out_dir / "native_tokenizer_fixture.json").write_text(json.dumps(fixture, ensure_ascii=False), encoding="utf-8")
    print(f"prepared boundary_32768.txt tokens={len(ids32768)} sha256={manifest['boundary_32768']['sha256']}", flush=True)
    print(f"prepared boundary_32769.txt tokens={len(ids32769)} sha256={manifest['boundary_32769']['sha256']}", flush=True)
    print(f"prepared short recovery text tokens={len(short_ids)} prompt_tokens_with_embedding={short_n}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())