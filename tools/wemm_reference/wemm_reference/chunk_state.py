"""Long-sequence WeMM chunk-state reference collection and independent comparison.

External acceptance tooling only: the native engine never imports Python. The
official PyTorch text tower is run as one full unpadded sequence (use_cache=False)
for each explicit token-id case; final-norm hidden states are sliced at every
chunk boundary and pooled with the independent bf16_prefix implementation.
"""
from __future__ import annotations

import gc
import hashlib
import json
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np

from .compare import compare_vectors, threshold_for_profile
from .mrl import check_vector, norm_tolerance, pool

DEFAULT_LENGTHS = (64, 512, 2048, 8192, 32768)
TOKEN_MULTIPLIER = 7919
TOKEN_MODULUS = 200000
TOKEN_BASE = 1000


def parse_int_list(text):
    items = [item.strip() for item in str(text).split(",") if item.strip()]
    if not items:
        raise ValueError("expected comma-separated positive integers")
    values = [int(item) for item in items]
    if any(value <= 0 or value > 32768 for value in values):
        raise ValueError("values must be in 1..32768")
    return values


def deterministic_token_ids(length, embedding_token_id=248077):
    """Deterministic token ids: arithmetic permutation body + final <embedding>."""
    if type(length) is not int or length < 2:
        raise ValueError("length must be an integer >= 2")
    ids = [TOKEN_BASE + (index * TOKEN_MULTIPLIER) % TOKEN_MODULUS for index in range(length - 1)]
    ids.append(embedding_token_id)
    return ids


def input_fingerprint(ids):
    """Must match src/wemm_chunk_check.cpp fingerprint_of()."""
    return hashlib.sha256(",".join(str(int(v)) for v in ids).encode("ascii")).hexdigest()


def generate_cases(lengths, embedding_token_id=248077):
    return {
        "generator": {
            "body": "1000 + (i * 7919) % 200000 for i in 0..L-2",
            "final_token_id": embedding_token_id,
            "fingerprint": "sha256 of comma-separated decimal token ids",
        },
        "cases": [
            {"id": f"long-{length}", "input_ids": deterministic_token_ids(length, embedding_token_id)}
            for length in lengths
        ],
    }


def command_chunk_cases(args):
    try:
        lengths = parse_int_list(args.lengths)
        payload = generate_cases(lengths, args.embedding_token)
    except ValueError as error:
        print(f"BLOCKED: {error}", file=sys.stderr)
        return 2
    text = json.dumps(payload, separators=(",", ":")) + "\n"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    total = sum(len(case["input_ids"]) for case in payload["cases"])
    print(f"wrote {out} ({len(payload['cases'])} cases, {total} tokens, sha256={digest})")
    return 0


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_hashes(model_dir):
    hashes = {}
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        path = Path(model_dir) / name
        if path.is_file():
            hashes[name] = {"sha256": _sha256(path), "bytes": path.stat().st_size}
    return hashes


def _runtime():
    import torch
    import transformers
    return {"python": sys.version.split()[0], "torch": torch.__version__,
            "transformers": transformers.__version__, "numpy": np.__version__,
            "platform": platform.platform(), "machine": platform.machine()}


def _peak_rss_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB.
    return int(value if sys.platform == "darwin" else value * 1024)


def _load_cases(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = payload.get("cases") if isinstance(payload, dict) else None
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases file must contain a non-empty cases array")
    result, seen = [], set()
    for row in cases:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError("each case needs a non-empty string id")
        ids = row.get("input_ids")
        if not isinstance(ids, list) or not ids or any(type(v) is not int for v in ids):
            raise ValueError(f"case {row['id']}: input_ids must be a non-empty integer array")
        if row["id"] in seen:
            raise ValueError(f"duplicate case id: {row['id']}")
        seen.add(row["id"])
        result.append({"id": row["id"], "input_ids": ids})
    return result


def _boundary_positions(length, chunk_sizes):
    positions = {length}
    for chunk_size in chunk_sizes:
        positions.update(range(chunk_size, length, chunk_size))
    return sorted(positions)


def parse_probe_plan(text):
    plan = {}
    for item in str(text).split(";"):
        item = item.strip()
        if not item:
            continue
        length_text, _, sizes_text = item.partition(":")
        length = int(length_text)
        if length <= 0 or length in plan:
            raise ValueError(f"invalid probe plan item: {item}")
        plan[length] = parse_int_list(sizes_text)
    if not plan:
        raise ValueError("probe plan must contain length:chunk_size[,chunk_size] items")
    return plan


def command_chunk_reference(args):
    """Collect official PyTorch FP32 long-sequence vectors and boundary hiddens."""
    import torch
    from transformers import AutoModel

    model_dir = Path(args.model_dir).resolve()
    if not (model_dir / "config.json").is_file():
        print(f"BLOCKED: config.json not found under {model_dir}", file=sys.stderr)
        return 2
    if not (model_dir / "model.safetensors").is_file():
        print(f"BLOCKED: model.safetensors not found under {model_dir}", file=sys.stderr)
        return 2
    try:
        cases = _load_cases(args.cases)
        chunk_sizes = parse_int_list(args.chunk_sizes)
        probe_plan = parse_probe_plan(args.probe_plan) if args.probe_plan else None
    except ValueError as error:
        print(f"BLOCKED: {error}", file=sys.stderr)
        return 2
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        print(f"BLOCKED: output directory is not empty: {out}", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    text_config = config.get("text_config", config)
    output_dimension = int(config.get("embedding_dimension", text_config["hidden_size"]))
    mrl_dimensions = sorted({int(d) for d in config.get("matryoshka_dimensions", [])} | {output_dimension})
    normalization = config["embedding_inference"]["pooling_normalization"]
    embedding_token_id = int(config["embedding_token_id"])
    hidden_size = int(text_config["hidden_size"])
    max_tokens = int(config["embedding_inference"]["max_tokens"])
    for case in cases:
        ids = case["input_ids"]
        if len(ids) > max_tokens:
            print(f"BLOCKED: case {case['id']} exceeds max_tokens", file=sys.stderr)
            return 2
        if any(v < 0 or v >= int(text_config["vocab_size"]) for v in ids):
            print(f"BLOCKED: case {case['id']} token id out of range", file=sys.stderr)
            return 2
        if ids[-1] != embedding_token_id:
            print(f"BLOCKED: case {case['id']} must end with <embedding> {embedding_token_id}", file=sys.stderr)
            return 2

    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    device = torch.device(args.device)
    started = time.perf_counter()
    model = AutoModel.from_pretrained(
        str(model_dir), trust_remote_code=True, local_files_only=True,
        dtype=dtype, attn_implementation="sdpa").eval().to(device)
    text_model = model.model.language_model
    load_s = time.perf_counter() - started
    print(f"official model loaded in {load_s:.2f}s (dtype={dtype}, device={device})", flush=True)

    vector_arrays, vectors_index = {}, {}
    boundary_arrays, boundary_index = {}, {}
    case_records, timing_records = [], []
    report = [f"# WeMM long-sequence official reference ({text_config['model_type']})", "",
              f"- Model directory: {model_dir}",
              f"- Requested dtype: {args.dtype}; actual: {next(text_model.parameters()).dtype}",
              f"- Device: {args.device}",
              f"- Native dimension: {output_dimension}",
              f"- MRL dimensions: {mrl_dimensions}",
              f"- Pooling normalization: {normalization}",
              "- Internal attention implementation: sdpa (official full unpadded forward, use_cache=False)",
              f"- Chunk sizes for boundary probes: {chunk_sizes}", "",
              "| case | tokens | forward s | peak RSS MiB | boundary probes |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for case in cases:
        ids = case["input_ids"]
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            output = text_model(input_ids=input_ids, use_cache=False)
            hidden = output.last_hidden_state[0].float().cpu().numpy()
        forward_s = time.perf_counter() - t0
        del output, input_ids
        gc.collect()
        if hidden.shape != (len(ids), hidden_size):
            print(f"BLOCKED: unexpected hidden shape {hidden.shape}", file=sys.stderr)
            return 2
        if not np.isfinite(hidden).all():
            print(f"BLOCKED: non-finite official hidden for {case['id']}", file=sys.stderr)
            return 2
        case_probe_sizes = probe_plan.get(len(ids), []) if probe_plan is not None else chunk_sizes
        positions = [p for p in _boundary_positions(len(ids), case_probe_sizes) if p <= len(ids)]
        boundary_index[case["id"]] = positions
        for position in positions:
            boundary_arrays[f"{case['id']}__pos_{position:06d}"] = hidden[position - 1].astype(np.float32)
        last_hidden = hidden[-1]
        for dimension in mrl_dimensions:
            vector = pool(last_hidden, dimension, output_dimension=output_dimension,
                          normalization=normalization).astype(np.float32)
            problems = check_vector(vector, atol=norm_tolerance(normalization))
            if problems:
                print(f"BLOCKED: {case['id']} dim {dimension}: {'; '.join(problems)}", file=sys.stderr)
                return 2
            key = f"{case['id']}__{dimension}"
            vector_arrays[key] = vector
            vectors_index.setdefault(case["id"], {})[str(dimension)] = key
        peak_mib = _peak_rss_bytes() / (1024.0 * 1024.0)
        timing_records.append({"case": case["id"], "token_count": len(ids),
                               "official_forward_s": forward_s, "official_forward_ms": forward_s * 1000.0,
                               "peak_rss_bytes": _peak_rss_bytes(), "peak_rss_mib": peak_mib})
        case_records.append({"id": case["id"], "token_count": len(ids),
                             "final_token_id": ids[-1], "input_sha256": input_fingerprint(ids)})
        report.append(f"| {case['id']} | {len(ids)} | {forward_s:.3f} | {peak_mib:.1f} | {len(positions)} |")
        print(f"case {case['id']} ({len(ids)} tokens): forward {forward_s:.2f}s, peak RSS {peak_mib:.1f} MiB, {len(positions)} boundary probes", flush=True)
        del hidden, last_hidden
        gc.collect()

    np.savez_compressed(out / "vectors.npz", **vector_arrays)
    (out / "vectors.json").write_text(json.dumps(vectors_index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    np.savez_compressed(out / "boundaries.npz", **boundary_arrays)
    (out / "boundaries.json").write_text(json.dumps(boundary_index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest = {
        "tool": {"name": "wemm-reference-chunk-state", "version": "0.1.0"},
        "model": {"id": args.model_id, "revision": args.revision, "directory": str(model_dir),
                  "files": _file_hashes(model_dir), "architectures": config.get("architectures")},
        "profile": {"hidden_size": hidden_size, "output_dimension": output_dimension,
                    "mrl_dimensions": mrl_dimensions, "pooling_normalization": normalization,
                    "embedding_token_id": embedding_token_id,
                    "num_layers": int(text_config["num_hidden_layers"]),
                    "layer_types": list(text_config["layer_types"])},
        "runtime": _runtime(), "requested": {"dtype": args.dtype, "device": args.device},
        "cases": case_records, "chunk_sizes": chunk_sizes,
        "probe_plan": args.probe_plan or "",
        "boundaries": boundary_index, "timings": timing_records,
        "model_load_s": load_s, "total_s": time.perf_counter() - started,
        "inputs_file": str(Path(args.cases).resolve()),
        "inputs_sha256": _sha256(args.cases),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    report += ["", "All pooled vectors passed independent finite + unit-norm checks within the bf16_prefix tolerance.",
               "Boundary hidden states are final-norm official outputs at each requested chunk end.",
               f"Total wall time: {manifest['total_s']:.2f}s (model load {load_s:.2f}s)."]
    (out / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(cases)} cases, {len(vector_arrays)} vectors, {len(boundary_arrays)} boundary probes)")
    return 0


def command_chunk_compare(args):
    """Independently compare every engine schedule vector and verify boundary coverage."""
    reference_dir = Path(args.reference_dir)
    manifest = json.loads((reference_dir / "manifest.json").read_text(encoding="utf-8"))
    vectors = np.load(reference_dir / "vectors.npz")
    index = json.loads((reference_dir / "vectors.json").read_text(encoding="utf-8"))
    boundaries_path = reference_dir / "boundaries.json"
    boundary_sets = json.loads(boundaries_path.read_text(encoding="utf-8")) if boundaries_path.is_file() else {}
    candidate = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    rows = candidate.get("results")
    if not isinstance(rows, list):
        print("BLOCKED: candidate must contain a results array", file=sys.stderr)
        return 2
    failures = 0
    print(f"precision profile: {args.profile} (threshold {threshold_for_profile(args.profile)})")
    print(f"reference: {reference_dir} (input sha256={manifest.get('inputs_sha256', 'n/a')})")
    candidate_cases = {case.get("case"): case for case in candidate.get("cases", []) if isinstance(case, dict)}
    for case_id in manifest["cases"]:
        if case_id["id"] not in candidate_cases and not getattr(args, "allow_subset", False):
            print(f"FAIL case {case_id['id']}: missing from candidate report")
            failures += 1
        elif case_id["id"] not in candidate_cases:
            print(f"note: reference case {case_id['id']} not in this candidate subset")
    grouped = {}
    for row in rows:
        if not isinstance(row, dict):
            print("BLOCKED: candidate result row must be an object", file=sys.stderr)
            return 2
        key = (row.get("case"), row.get("schedule", "whole"))
        grouped.setdefault(key, {})[int(row["dimension"])] = np.asarray(row["embedding"], dtype=np.float64)
    expected_cases = {case_id["id"] for case_id in manifest["cases"]}
    boundary_checks = 0
    vector_checks = 0
    schedules_checked = set()
    for (case_id, schedule), dimensions in sorted(grouped.items()):
        if case_id not in expected_cases:
            print(f"BLOCKED: unknown candidate case {case_id}", file=sys.stderr)
            return 2
        schedules_checked.add((case_id, schedule))
        reference = {int(dim): vectors[key] for dim, key in index[case_id].items()}
        try:
            comparisons = compare_vectors(reference, dimensions, profile=args.profile)
        except ValueError as error:
            print(f"{case_id} schedule={schedule}: FAIL ({error})")
            failures += 1
            continue
        print(f"{case_id} schedule={schedule}:")
        for row in comparisons:
            vector_checks += 1
            status = "PASS" if row["passed"] else "FAIL"
            print(f"  dim {row['dimension']:>4}: cosine {row['cosine']:.9f} (>= {row['threshold']}) {status}")
            failures += not row["passed"]
        case_entry = candidate_cases.get(case_id)
        if case_entry is not None and boundary_sets:
            run = None
            if schedule == "whole":
                run = case_entry.get("baseline")
            else:
                for item in case_entry.get("schedules", []):
                    if f"chunk-{item.get('chunk_size')}" == schedule:
                        run = item
                        break
            if run is not None:
                available = set(int(v) for v in boundary_sets.get(case_id, []))
                ends = [int(v) for v in run.get("chunk_boundaries", [])]
                missing = [pos for pos in ends if pos not in available]
                boundary_checks += len(ends)
                status = "PASS" if not missing else "FAIL"
                print(f"  boundary probes: {len(ends) - len(missing)}/{len(ends)} covered {status}")
                if missing:
                    print(f"    missing probes: {missing[:8]}")
                    failures += 1
    for case_id in sorted(expected_cases):
        if case_id not in candidate_cases and getattr(args, "allow_subset", False):
            continue
        if (case_id, "whole") not in schedules_checked:
            print(f"FAIL case {case_id}: candidate report has no whole-sequence results")
            failures += 1
    status = candidate.get("status")
    if status != "passed":
        print(f"FAIL candidate report status is {status!r}, expected 'passed'")
        failures += 1
    print(f"summary: {len(grouped)} case/schedule groups across {len(candidate_cases)} candidate cases, {vector_checks} vector comparisons, {boundary_checks} boundary probes verified, {failures} failures")
    return 0 if failures == 0 else 1
