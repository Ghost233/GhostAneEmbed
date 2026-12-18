#!/usr/bin/env python3
"""Generate the official Gemma tokenizer reference cases for T02.

Reference only: this script is not used by the native service at runtime.
It requires the official Hugging Face tokenizers library and the official
google/embeddinggemma-2 tokenizer.json pinned by SHA-256 below.

Example:
  uv run --with tokenizers==1.0.0 python tools/gemma_tokenizer_reference/generate_reference.py \
    --tokenizer /path/to/tokenizer.json \
    --tokenizer-config /path/to/tokenizer_config.json \
    --out-dir tools/gemma_tokenizer_reference/references/google-embeddinggemma-2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path

PINNED_MODEL = "google/embeddinggemma-2"
PINNED_REVISION = "f9972ac22e696a105c482202646979e33e4b5a1e"
PINNED_TOKENIZER_JSON_SHA256 = "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4"
PINNED_TOKENIZER_CONFIG_SHA256 = "17bd5d6e9364ca49a534e1502076593317c298d4a663623091ed45388f004874"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_tokenize_specs() -> list[dict]:
    return [
        {"id": "en-basic", "category": "english", "description": "Simple English sentence", "text": "hello world", "add_special": True, "parse_special": True, "check_pieces": True},
        {"id": "en-punctuation", "category": "english", "description": "English punctuation and sentence spaces", "text": "Hello, world! How are you today?", "add_special": True, "parse_special": True, "check_pieces": True},
        {"id": "en-contractions", "category": "english", "description": "Contractions and a typographic dash", "text": "It's a test — isn't it?", "add_special": True, "parse_special": True, "check_pieces": True},
        {"id": "zh-basic", "category": "chinese", "description": "Chinese words without spaces", "text": "中文分词测试", "add_special": True, "parse_special": True, "check_pieces": True},
        {"id": "zh-punctuation", "category": "chinese", "description": "Chinese sentence with full-width punctuation", "text": "你好，世界！今天天气不错。", "add_special": True, "parse_special": True, "check_pieces": True},
        {"id": "mixed-zh-en", "category": "mixed", "description": "Mixed Chinese, English and digits", "text": "GhostAneEmbed 在 Apple Silicon 上运行 EmbeddingGemma 2。", "add_special": True, "parse_special": True, "check_pieces": True},
        {"id": "mixed-code", "category": "mixed", "description": "Python snippet with newlines and indentation", "text": "def add(a, b):\n    return a + b\n", "add_special": True, "parse_special": True, "check_pieces": True},
        {"id": "whitespace-multiple", "category": "whitespace", "description": "Leading, trailing and repeated spaces", "text": "  hello   world  ", "add_special": True, "parse_special": True, "check_pieces": True},
        {"id": "whitespace-tabs-newlines", "category": "whitespace", "description": "Only spaces, tab and newline characters", "text": "  \t\n  ", "add_special": True, "parse_special": True, "check_pieces": True},
        {"id": "whitespace-mixed-controls", "category": "whitespace", "description": "Tab and CRLF whitespace runs", "text": "\talpha\tbeta\r\ngamma\n", "add_special": True, "parse_special": True, "check_pieces": True},
        {"id": "whitespace-single-space", "category": "whitespace", "description": "Single space only", "text": " ", "add_special": True, "parse_special": True, "check_pieces": True},
        {"id": "whitespace-spaces", "category": "whitespace", "description": "Three spaces only", "text": "   ", "add_special": True, "parse_special": True, "check_pieces": True},
        {"id": "empty", "category": "whitespace", "description": "Empty string still receives post-processor special tokens", "text": "", "add_special": True, "parse_special": True, "check_pieces": True},
        {"id": "leading-space", "category": "whitespace", "description": "Leading space before English word", "text": " hello", "add_special": True, "parse_special": True, "check_pieces": False},
        {"id": "trailing-space", "category": "whitespace", "description": "Trailing space after English word", "text": "hello ", "add_special": True, "parse_special": True, "check_pieces": False},
        {"id": "newlines-indent", "category": "whitespace", "description": "Newlines, indentation and blank line", "text": "line1\n    indented\n\nend", "add_special": True, "parse_special": True, "check_pieces": False},
        {"id": "special-bos-eos-literal", "category": "special", "description": "Literal BOS/EOS markers in content plus post-processor BOS/EOS", "text": "<bos>hello<eos>", "add_special": True, "parse_special": True, "check_pieces": True},
        {"id": "special-single-added", "category": "special", "description": "Single multimodal image marker", "text": "<|image|>", "add_special": True, "parse_special": True, "check_pieces": True},
        {"id": "special-inline", "category": "special", "description": "Special markers embedded inside words", "text": "foo<|image|>bar<|audio|><|video|>", "add_special": True, "parse_special": True, "check_pieces": True},
        {"id": "special-mask-pad", "category": "special", "description": "Mask and padding markers between letters", "text": "a<mask>b<pad>c", "add_special": True, "parse_special": True, "check_pieces": True},
        {"id": "special-tool-tokens", "category": "special", "description": "Tool and turn control markers from added_tokens", "text": "<|tool><|tool_call><|tool_response><|think|><|channel><|turn>", "add_special": True, "parse_special": True, "check_pieces": True},
        {"id": "special-edge-tokens", "category": "special", "description": "Paired opening/closing media and tool markers", "text": "<|audio><audio|><|image><image|><|\"|><|turn><turn|>", "add_special": True, "parse_special": True, "check_pieces": True},
        {"id": "special-not-added", "category": "special", "description": "Markers that are not added tokens must tokenize through BPE", "text": "[multimodal]<unused0><start_of_turn>user<end_of_turn>", "add_special": True, "parse_special": True, "check_pieces": True},
        {"id": "special-adjacent-spaces", "category": "special", "description": "Spaces surrounding special markers", "text": " <bos> <|image|> hello ", "add_special": True, "parse_special": True, "check_pieces": True},
        {"id": "special-partial-prefix", "category": "special", "description": "Incomplete special marker must not match", "text": "<|tool_call|x<|tool", "add_special": True, "parse_special": True, "check_pieces": True},
        {"id": "unicode-emoji", "category": "unicode", "description": "Chinese, emoji and punctuation", "text": "Hello, 世界! 🌍😀", "add_special": True, "parse_special": True, "check_pieces": True},
        {"id": "unicode-combining", "category": "unicode", "description": "Precomposed and combining accents", "text": "café naïve e\u0301", "add_special": True, "parse_special": True, "check_pieces": True},
        {"id": "unicode-byte-fallback", "category": "unicode", "description": "Characters missing from vocab use byte fallback", "text": "a\u00a0b\u3000c\u200bd", "add_special": True, "parse_special": True, "check_pieces": True},
        {"id": "unicode-astral", "category": "unicode", "description": "Astral characters with and without direct vocab entries", "text": "𠀀𝄞", "add_special": True, "parse_special": True, "check_pieces": True},
        {"id": "unicode-control", "category": "unicode", "description": "NUL and control characters inside text", "text": "x\u0000y\u0001z", "add_special": True, "parse_special": True, "check_pieces": True},
        {"id": "unicode-cyrillic-greek", "category": "unicode", "description": "Cyrillic and Greek text", "text": "Привет мир Γειά σου", "add_special": True, "parse_special": True, "check_pieces": False},
        {"id": "unicode-japanese-korean", "category": "unicode", "description": "Japanese and Korean text", "text": "こんにちは世界 안녕하세요", "add_special": True, "parse_special": True, "check_pieces": False},
        {"id": "unicode-arabic-hindi", "category": "unicode", "description": "Arabic and Devanagari text", "text": "مرحبا بالعالم हैलो दुनिया", "add_special": True, "parse_special": True, "check_pieces": False},
        {"id": "prompt-prefix", "category": "mixed", "description": "Task instruction prefix with query", "text": "task: search result | query: What causes the northern lights?", "add_special": True, "parse_special": True, "check_pieces": False},
        {"id": "no-add-special-en", "category": "options", "description": "add_special=false omits BOS/EOS", "text": "hello world", "add_special": False, "parse_special": True, "check_pieces": True},
        {"id": "no-add-special-zh", "category": "options", "description": "add_special=false for Chinese", "text": "中文分词测试", "add_special": False, "parse_special": True, "check_pieces": False},
        {"id": "no-add-special-empty", "category": "options", "description": "add_special=false on empty string returns no tokens", "text": "", "add_special": False, "parse_special": True, "check_pieces": False},
        {"id": "no-add-special-special", "category": "options", "description": "add_special=false still parses literal special tokens", "text": "<bos>hello<eos>", "add_special": False, "parse_special": True, "check_pieces": True},
        {"id": "no-parse-special", "category": "options", "description": "parse_special=false encodes literal BOS/EOS through BPE", "text": "<bos>hello<eos>", "add_special": True, "parse_special": False, "check_pieces": True},
        {"id": "no-parse-special-image", "category": "options", "description": "parse_special=false encodes media and mask markers as text", "text": "a<|image|>b<mask>c", "add_special": True, "parse_special": False, "check_pieces": True},
        {"id": "no-parse-no-add", "category": "options", "description": "Both add_special and parse_special disabled", "text": "<|image|><|tool_call>", "add_special": False, "parse_special": False, "check_pieces": False},
        {"id": "long-prose", "category": "long", "description": "English prose repeated 80 times (within 8192-token context)", "text": "The quick brown fox jumps over the lazy dog. " * 80, "add_special": True, "parse_special": True, "check_pieces": False},
        {"id": "long-over-8192", "category": "long", "description": "Generated as ' cat' repeated 8300 times; exceeds 8192 tokens and must not be truncated", "text": " cat" * 8300, "add_special": True, "parse_special": True, "check_pieces": False},
    ]


def build_explicit_detokenize_specs() -> list[dict]:
    return [
        {"id": "dec-en-with-specials", "category": "decode", "description": "Special tokens retained when skip_special_tokens=false", "ids": [2, 23391, 1902, 1], "skip_special_tokens": False},
        {"id": "dec-en-without-specials", "category": "decode", "description": "Plain text ids decode without post-processor tokens", "ids": [23391, 1902], "skip_special_tokens": True},
        {"id": "dec-double-space", "category": "decode", "description": "Two consecutive space markers decode to two spaces", "ids": [236746, 138, 236763], "skip_special_tokens": True},
        {"id": "dec-space-token", "category": "decode", "description": "Single space marker token decodes to one space", "ids": [236743], "skip_special_tokens": True},
        {"id": "dec-two-spaces-token", "category": "decode", "description": "Double space marker token decodes to two spaces", "ids": [138], "skip_special_tokens": True},
        {"id": "dec-byte-fallback-valid", "category": "decode", "description": "Four byte-fallback tokens form one valid astral UTF-8 character", "ids": [478, 398, 366, 366], "skip_special_tokens": True},
        {"id": "dec-byte-fallback-single", "category": "decode", "description": "Incomplete byte fallback emits U+FFFD", "ids": [467], "skip_special_tokens": True},
        {"id": "dec-byte-fallback-mixed", "category": "decode", "description": "Byte fallback between regular tokens decodes to NBSP", "ids": [236746, 432, 398, 236763], "skip_special_tokens": True},
        {"id": "dec-byte-fallback-invalid-run", "category": "decode", "description": "Invalid byte run emits one replacement char per byte before next token", "ids": [467, 398, 236746], "skip_special_tokens": True},
        {"id": "dec-specials-skip", "category": "decode", "description": "Repeated BOS/EOS skipped when skip_special_tokens=true", "ids": [2, 2, 1, 1], "skip_special_tokens": True},
        {"id": "dec-specials-keep", "category": "decode", "description": "Repeated BOS/EOS kept when skip_special_tokens=false", "ids": [2, 2, 1, 1], "skip_special_tokens": False},
        {"id": "dec-empty", "category": "decode", "description": "Empty token list decodes to empty string", "ids": [], "skip_special_tokens": True},
        {"id": "dec-added-media", "category": "decode", "description": "Added media tokens kept literally", "ids": [258880, 258881, 258882, 258883, 258884], "skip_special_tokens": False},
        {"id": "dec-added-media-skip", "category": "decode", "description": "Added media tokens skipped", "ids": [258880, 258881, 258882, 258883, 258884], "skip_special_tokens": True},
        {"id": "dec-mixed-special-text", "category": "decode", "description": "Mixed text and media marker with specials kept", "ids": [2, 23391, 236743, 258880, 1], "skip_special_tokens": False},
        {"id": "dec-mixed-special-text-skip", "category": "decode", "description": "Mixed text and media marker with specials skipped", "ids": [2, 23391, 236743, 258880, 1], "skip_special_tokens": True},
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--tokenizer-config", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    tokenizer_sha = sha256_file(args.tokenizer)
    config_sha = sha256_file(args.tokenizer_config)
    if tokenizer_sha != PINNED_TOKENIZER_JSON_SHA256:
        raise SystemExit(
            f"tokenizer.json sha256 mismatch: got {tokenizer_sha}, expected {PINNED_TOKENIZER_JSON_SHA256}"
        )
    if config_sha != PINNED_TOKENIZER_CONFIG_SHA256:
        raise SystemExit(
            f"tokenizer_config.json sha256 mismatch: got {config_sha}, expected {PINNED_TOKENIZER_CONFIG_SHA256}"
        )

    import tokenizers
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(args.tokenizer)).compile()

    tokenize_cases = []
    for spec in build_tokenize_specs():
        encoding = tok.encode(
            spec["text"],
            add_special_tokens=spec["add_special"],
            encode_special_tokens=not spec["parse_special"],
        )
        ids = list(encoding.ids)
        case = dict(spec)
        case["expected_ids"] = ids
        if spec["check_pieces"]:
            case["expected_pieces"] = tok.decode_tokens(ids, skip_special_tokens=False)
        tokenize_cases.append(case)

    detokenize_cases = []
    for case in tokenize_cases:
        if case["id"] == "long-over-8192":
            # Keep one long decode case instead of duplicating the large id list twice.
            detokenize_cases.append({
                "id": "rt-long-over-8192-skip",
                "category": "roundtrip",
                "description": "Long over-8192-token output decodes back without truncation",
                "from_tokenize": case["id"],
                "skip_special_tokens": True,
            })
            continue
        for suffix, skip in (("keep", False), ("skip", True)):
            detokenize_cases.append({
                "id": f"rt-{case['id']}-{suffix}",
                "category": "roundtrip",
                "description": f"Decode ids of tokenize case '{case['id']}' with skip_special_tokens={str(skip).lower()}",
                "from_tokenize": case["id"],
                "skip_special_tokens": skip,
            })
    detokenize_cases.extend(build_explicit_detokenize_specs())

    tokenize_by_id = {case["id"]: case for case in tokenize_cases}
    for case in detokenize_cases:
        if "from_tokenize" in case:
            ids = tokenize_by_id[case["from_tokenize"]]["expected_ids"]
        else:
            ids = case["ids"]
        case["expected_text"] = tok.decode(ids, skip_special_tokens=case["skip_special_tokens"])
        if "from_tokenize" not in case:
            case["expected_text_sha256"] = hashlib.sha256(case["expected_text"].encode("utf-8")).hexdigest()

    cases_document = {
        "schema": "ghostane.gemma_tokenizer_reference.v1",
        "reference": {
            "model": PINNED_MODEL,
            "revision": PINNED_REVISION,
            "tokenizer_json_sha256": tokenizer_sha,
            "tokenizer_config_sha256": config_sha,
            "tokenizers_version": tokenizers.__version__,
            "api": "Tokenizer.from_file(tokenizer.json).compile()",
            "tokenize_call": "encode(text, add_special_tokens=add_special, encode_special_tokens=not parse_special)",
            "decode_call": "decode(ids, skip_special_tokens=skip_special_tokens)",
            "pieces_call": "decode_tokens(ids, skip_special_tokens=False)",
        },
        "tokenize_cases": tokenize_cases,
        "detokenize_cases": detokenize_cases,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cases_path = args.out_dir / "cases.json"
    cases_path.write_text(json.dumps(cases_document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    cases_sha = sha256_file(cases_path)

    manifest = {
        "schema": "ghostane.gemma_tokenizer_reference_manifest.v1",
        "model": {
            "id": PINNED_MODEL,
            "revision": PINNED_REVISION,
            "files": {
                "tokenizer.json": {"sha256": tokenizer_sha, "bytes": args.tokenizer.stat().st_size},
                "tokenizer_config.json": {"sha256": config_sha, "bytes": args.tokenizer_config.stat().st_size},
            },
        },
        "generator": {
            "script": "generate_reference.py",
            "python": platform.python_version(),
            "tokenizers": tokenizers.__version__,
            "platform": platform.platform(),
        },
        "cases": {
            "file": "cases.json",
            "sha256": cases_sha,
            "tokenize_count": len(tokenize_cases),
            "detokenize_count": len(detokenize_cases),
        },
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"wrote {len(tokenize_cases)} tokenize cases and {len(detokenize_cases)} detokenize cases; "
        f"tokenizers={tokenizers.__version__} cases_sha256={cases_sha}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
