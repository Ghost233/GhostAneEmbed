#!/usr/bin/env python3
"""Generate deterministic long raw-text cases for T24 WeMM long-context service.

External acceptance tooling only: uses the official tokenizer from the
read-only checkpoint to verify exact native user-turn token counts and the
protected-template truncation identity. The engine never imports Python.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

UNIT = "WeMM long context serving. "  # 6 BPE tokens per copy
FILLERS = {0: "", 1: "alpha", 2: "alpha beta", 3: "alpha beta gamma",
           4: "alpha beta gamma delta", 5: "one two three four five"}
EMBEDDING_ID = 248077


def make_text(target_tokens):
    content = target_tokens - 5
    q, r = divmod(content, 6)
    return (UNIT * q + FILLERS[r]).strip()


def raw_input_ids(processor, text):
    rendered = "\n<|im_start|>user\n" + text + "<|im_end|>\n"
    ids = processor.tokenizer(rendered, add_special_tokens=False)["input_ids"]
    return ids + [EMBEDDING_ID]


def truncate_ids(ids, limit):
    if len(ids) <= limit:
        return list(ids)
    return ids[:3] + ids[3:limit - 2] + ids[-2:]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model-id", default="tencent/WeMM-Embedding-Omni-0.9B")
    parser.add_argument("--revision", default="027287f57de3d701f73361bfd35a141c997ebd81")
    args = parser.parse_args(argv)
    os.environ.setdefault("HF_HOME", "/Volumes/外挂/cache/hf-home")
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(args.model_dir, trust_remote_code=True, local_files_only=True)
    exact_texts = {}
    cases = []
    for length in (64, 65, 512, 2048, 8192, 32768):
        text = make_text(length)
        ids = raw_input_ids(processor, text)
        official = processor.prepare({"text": text})["input_ids"][0].tolist()
        if len(ids) != length or ids != official:
            raise SystemExit(f"text-{length}: raw tokenizer mismatch len={len(ids)} official={len(official)}")
        exact_texts[length] = (text, ids)
        cases.append({"id": f"text-{length}", "text": text, "expected_tokens": length})
    for original, limit in ((65, 64), (2048, 512), (8192, 2048)):
        text, ids = exact_texts[original]
        evaluated = truncate_ids(ids, limit)
        cases.append({"id": f"text-{original}-truncated-{limit}", "text": text,
                      "expected_tokens": original, "truncate_to": limit,
                      "expected_evaluated_tokens": len(evaluated)})
    # Overlong default-rejection + explicit truncation-to-maximum fixture. The
    # trailing " delta" adds exactly one content token; dropping it reproduces
    # the exact text-32768 evaluated token sequence.
    over_text = exact_texts[32768][0] + " delta"
    over_ids = raw_input_ids(processor, over_text)
    if len(over_ids) != 32769:
        raise SystemExit(f"overlong text tokenized to {len(over_ids)}, expected 32769")
    try:
        processor.prepare({"text": over_text})
        raise SystemExit("official processor unexpectedly accepted 32769 tokens")
    except ValueError as error:
        if "32768" not in str(error):
            raise
    if truncate_ids(over_ids, 32768) != exact_texts[32768][1]:
        raise SystemExit("truncating overlong text to 32768 does not match exact text-32768 token ids")
    cases.append({"id": "text-32769-truncated-32768", "text": over_text,
                  "expected_tokens": 32769, "truncate_to": 32768,
                  "expected_evaluated_tokens": 32768,
                  "default_rejected": True})
    payload = {
        "tool": "t24-generate-cases",
        "model": {"id": args.model_id, "revision": args.revision},
        "generator": {
            "unit": UNIT, "unit_tokens": 6, "fillers": FILLERS,
            "native_template": "\n<|im_start|>user\n<text><|im_end|>\n + <embedding>",
            "prefix_tokens": [248045, 846, 198], "suffix_tokens": [248046, EMBEDDING_ID],
            "targets": "content = target - 5; q,r = divmod(content, 6); unit*q + fillers[r]",
            "overlong_extension": "text-32769 = text-32768 + ' delta' (one extra content token)",
        },
        "cases": cases,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}: {len(cases)} cases")
    for case in cases:
        print(f"  {case['id']}: expected_tokens={case['expected_tokens']} "
              f"truncate_to={case.get('truncate_to')} chars={len(case['text'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
