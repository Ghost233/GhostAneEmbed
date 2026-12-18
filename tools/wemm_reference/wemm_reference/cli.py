"""Command line for the WeMM reference-vector acceptance harness."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np

from . import __version__
from .cases import load_cases
from .checkpoints import (
    checkpoint_names,
    load_evidence,
    save_evidence,
    validate_checkpoint_set,
)
from .compare import PROFILE_NOTES, compare_vectors, threshold_for_profile
from .mrl import check_vector, norm_tolerance, pool
from .report import CheckResult, render_case_report, render_summary
from . import chunk_state

HASHED_FILES = (
    "config.json", "tokenizer.json", "tokenizer_config.json",
    "processing_wemm_embedding.py", "modeling_wemm_embedding.py",
    "modeling_qwen3_5.py", "configuration_qwen3_5.py", "embedding_output.py",
    "model.safetensors",
)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_hashes(model_dir):
    hashes = {}
    for name in HASHED_FILES:
        path = Path(model_dir) / name
        if path.is_file():
            hashes[name] = {"sha256": _sha256(path), "bytes": path.stat().st_size}
    return hashes


def _runtime():
    import torch, transformers
    return {"python": sys.version.split()[0], "torch": torch.__version__,
            "transformers": transformers.__version__, "numpy": np.__version__,
            "platform": platform.platform(), "machine": platform.machine()}


# Independent pooling vs the official forward is the same math in float32;
# allow float32 accumulation noise but stay far above the 0.9999 acceptance bar.
INDEPENDENT_COSINE_MIN = 0.999999


def _cosine64(left, right):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    return float(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right)))


def _case_checks(record, reference, inputs):
    profile = reference.profile
    checks = []
    ids = inputs["input_ids"]
    expected_token = profile.embedding_token_id
    actual_token = int(ids[0, -1])
    checks.append(CheckResult(
        "tokenization/final_token", str(expected_token), str(actual_token),
        expected_token is None or actual_token == expected_token,
        "the final valid token must be <embedding>"))
    layer_count = sum(1 for name in record["checkpoints"]
                      if name.startswith("recurrence/layer_") and name.endswith(".output"))
    checks.append(CheckResult("recurrence/layer_count", str(profile.num_layers),
                              str(layer_count), layer_count == profile.num_layers))
    native = record["vectors"][profile.output_dimension]
    checks.append(CheckResult("native/dimension", str(profile.output_dimension),
                              str(native.shape[0]), native.shape[0] == profile.output_dimension))
    norm_atol = norm_tolerance(profile.pooling_normalization)
    for dimension in profile.mrl_dimensions:
        vector = record["vectors"][dimension]
        problems = check_vector(vector, atol=norm_atol)
        checks.append(CheckResult(f"mrl/{dimension:03d}/finite_unit_norm",
                                  f"finite, |v|=1 +/- {norm_atol}",
                                  "passed" if not problems else "; ".join(problems),
                                  not problems))
        official = reference.embed(inputs, dimension=dimension)
        cosine = _cosine64(official, vector)
        checks.append(CheckResult(f"mrl/{dimension:03d}/cosine_vs_official",
                                  f">= {INDEPENDENT_COSINE_MIN}",
                                  f"{cosine:.9f}", cosine >= INDEPENDENT_COSINE_MIN))
    official_native = reference.embed(inputs, dimension=None)
    native_cosine = _cosine64(official_native, native)
    checks.append(CheckResult("native/cosine_vs_official", f">= {INDEPENDENT_COSINE_MIN}",
                              f"{native_cosine:.9f}", native_cosine >= INDEPENDENT_COSINE_MIN))
    hidden = record["checkpoints"]["pooling/last_token_hidden"]
    for dimension in profile.mrl_dimensions:
        expected = pool(hidden, dimension, output_dimension=profile.output_dimension,
                        normalization=profile.pooling_normalization)
        difference = float(np.max(np.abs(expected - record["vectors"][dimension])))
        checks.append(CheckResult(f"mrl/{dimension:03d}/prefix_consistency", "max |diff| <= 1e-6",
                                  f"{difference:.3e}", difference <= 1e-6))
    return checks


def command_run(args):
    from .official import OfficialReference

    model_dir = Path(args.model_dir).resolve()
    if not (model_dir / "config.json").is_file():
        print(f"BLOCKED: config.json not found under {model_dir}", file=sys.stderr)
        return 2
    if not list(model_dir.glob("*.safetensors")):
        print(f"BLOCKED: no safetensors weights under {model_dir}", file=sys.stderr)
        return 2
    cases = load_cases(args.cases)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        print(f"BLOCKED: output directory is not empty: {out}", file=sys.stderr)
        return 2
    out.mkdir(parents=True, exist_ok=True)

    import torch
    dtype = torch.float32 if args.dtype == "float32" else torch.bfloat16
    reference = OfficialReference(model_dir, dtype=dtype, device=args.device)
    profile = reference.profile
    expected_checkpoints = checkpoint_names(profile.num_layers, profile.mrl_dimensions,
                                            profile.output_dimension)

    vector_index, vector_arrays, results = {}, {}, {}
    report = [f"# WeMM reference vectors ({args.model_id or model_dir.name})", "",
              f"- Model directory: `{model_dir}`",
              f"- Requested dtype: {args.dtype}; actual: {reference.model.get_input_embeddings().weight.dtype}",
              f"- Device: {args.device}",
              f"- Native dimension: {profile.output_dimension}",
              f"- MRL dimensions: {list(profile.mrl_dimensions)}",
              f"- Pooling normalization: {profile.pooling_normalization}", ""]
    for case in cases:
        record = reference.capture({"id": case.id, "text": case.text})
        inputs = reference.tokenize(case.text)
        problems = validate_checkpoint_set(record["checkpoints"], expected_checkpoints)
        if problems:
            print("FAILED: " + "; ".join(problems), file=sys.stderr)
            return 1
        checks = _case_checks(record, reference, inputs)
        results[case.id] = checks
        save_evidence(out / f"{case.id}.npz", record["checkpoints"],
                      metadata={"case": case.id, "text": case.text,
                                "tokens": record["tokens"],
                                "last_token_index": record["last_token_index"]})
        for dimension, vector in record["vectors"].items():
            key = f"{case.id}__{dimension}"
            vector_arrays[key] = vector.astype(np.float32)
            vector_index.setdefault(case.id, {})[str(dimension)] = key
        report.append(render_case_report(case.id, case.text, record["tokens"], checks))
        print(f"case {case.id}: {sum(1 for c in checks if c.passed)}/{len(checks)} checks passed")

    np.savez_compressed(out / "vectors.npz", **vector_arrays)
    (out / "vectors.json").write_text(
        json.dumps(vector_index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest = {
        "tool": {"name": "wemm-reference", "version": __version__},
        "model": {"id": args.model_id, "revision": args.revision,
                  "directory": str(model_dir), "files": _file_hashes(model_dir),
                  "architectures": reference.config.get("architectures")},
        "profile": {"hidden_size": profile.hidden_size,
                    "output_dimension": profile.output_dimension,
                    "mrl_dimensions": list(profile.mrl_dimensions),
                    "pooling_normalization": profile.pooling_normalization,
                    "embedding_token_id": profile.embedding_token_id,
                    "num_layers": profile.num_layers,
                    "layer_types": list(profile.layer_types)},
        "runtime": _runtime(),
        "requested": {"dtype": args.dtype, "device": args.device},
        "cases": [{"id": case.id, "text": case.text, "sha256":
                   hashlib.sha256(case.text.encode("utf-8")).hexdigest()} for case in cases],
        "checkpoints": expected_checkpoints,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8")
    report.append(render_summary(results))
    (out / "report.md").write_text("\n".join(report), encoding="utf-8")
    failed = sum(1 for checks in results.values() for check in checks if not check.passed)
    print(f"wrote {out} ({failed} failed checks)")
    return 0 if failed == 0 else 1


def command_check(args):
    reference_dir = Path(args.reference_dir)
    manifest = json.loads((reference_dir / "manifest.json").read_text(encoding="utf-8"))
    profile = manifest["profile"]
    expected = checkpoint_names(profile["num_layers"], profile["mrl_dimensions"],
                                profile["output_dimension"])
    failures = 0
    for case in manifest["cases"]:
        arrays, metadata = load_evidence(reference_dir / f"{case['id']}.npz")
        problems = validate_checkpoint_set(arrays, expected)
        hidden = arrays.get("pooling/last_token_hidden")
        if hidden is not None:
            for dimension in profile["mrl_dimensions"]:
                key = f"pooling/mrl_{dimension:03d}"
                if key not in arrays:
                    continue
                expected_vector = pool(hidden, dimension,
                                       output_dimension=profile["output_dimension"],
                                       normalization=profile["pooling_normalization"])
                if not np.allclose(expected_vector, arrays[key], atol=1e-6):
                    problems.append(f"{key}: prefix inconsistency")
                norm_atol = norm_tolerance(profile["pooling_normalization"])
                problems += [f"{key}: {problem}"
                             for problem in check_vector(arrays[key], atol=norm_atol)]
        status = "PASS" if not problems else "FAIL"
        print(f"{case['id']}: {status} ({len(problems)} problems)")
        for problem in problems:
            print(f"  - {problem}")
        failures += bool(problems)
    return 0 if failures == 0 else 1


def command_compare(args):
    reference_dir = Path(args.reference_dir)
    manifest = json.loads((reference_dir / "manifest.json").read_text(encoding="utf-8"))
    vectors = np.load(reference_dir / "vectors.npz")
    index = json.loads((reference_dir / "vectors.json").read_text(encoding="utf-8"))
    candidate = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    rows = candidate.get("results")
    if not isinstance(rows, list):
        print("BLOCKED: candidate must contain a results array", file=sys.stderr)
        return 2
    grouped = {}
    for row in rows:
        grouped.setdefault(row["case"], {})[int(row["dimension"])] = np.asarray(row["embedding"])
    failed = 0
    print(f"precision profile: {args.profile} (threshold {threshold_for_profile(args.profile)})")
    print(f"note: {args.profile} - {PROFILE_NOTES[args.profile]}")
    for case_id in sorted(grouped):
        if case_id not in index:
            print(f"BLOCKED: unknown case {case_id}", file=sys.stderr)
            return 2
        reference = {int(dimension): vectors[key]
                     for dimension, key in index[case_id].items()}
        try:
            comparisons = compare_vectors(reference, grouped[case_id], profile=args.profile)
        except ValueError as error:
            print(f"{case_id}: FAIL ({error})")
            failed += 1
            continue
        for row in comparisons:
            status = "PASS" if row["passed"] else "FAIL"
            print(f"{case_id} dim {row['dimension']:>4}: cosine {row['cosine']:.6f} "
                  f"(>= {row['threshold']}) {status}")
            failed += not row["passed"]
    return 0 if failed == 0 else 1


def build_parser():
    parser = argparse.ArgumentParser(prog="wemm-reference", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="capture layered FP32 references from the official checkpoint")
    run.add_argument("--model-dir", required=True)
    run.add_argument("--cases", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    run.add_argument("--device", default="cpu")
    run.add_argument("--model-id")
    run.add_argument("--revision")
    run.set_defaults(func=command_run)

    check = sub.add_parser("check", help="validate a saved reference set offline")
    check.add_argument("--reference-dir", required=True)
    check.set_defaults(func=command_check)

    compare = sub.add_parser("compare", help="compare candidate vectors with a saved reference set")
    compare.add_argument("--reference-dir", required=True)
    compare.add_argument("--candidate", required=True)
    compare.add_argument("--profile", choices=("fp32", "fp16", "w8a16", "w8a8", "w4a16"),
                         default="fp32")
    compare.set_defaults(func=command_compare)

    chunk_cases = sub.add_parser("chunk-cases", help="write deterministic explicit token-id cases for long chunk-state checks")
    chunk_cases.add_argument("--lengths", default="64,512,2048,8192,32768")
    chunk_cases.add_argument("--embedding-token", type=int, default=248077)
    chunk_cases.add_argument("--out", required=True)
    chunk_cases.set_defaults(func=chunk_state.command_chunk_cases)

    chunk_reference = sub.add_parser("chunk-reference", help="collect official PyTorch long-sequence vectors and chunk-boundary hiddens")
    chunk_reference.add_argument("--model-dir", required=True)
    chunk_reference.add_argument("--cases", required=True)
    chunk_reference.add_argument("--chunk-sizes", required=True)
    chunk_reference.add_argument("--probe-plan", default="", help="optional per-length boundary probe plan length:cs[,cs];..." )
    chunk_reference.add_argument("--out", required=True)
    chunk_reference.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    chunk_reference.add_argument("--device", default="cpu")
    chunk_reference.add_argument("--model-id", default="tencent/WeMM-Embedding-Omni-0.9B")
    chunk_reference.add_argument("--revision", default="027287f57de3d701f73361bfd35a141c997ebd81")
    chunk_reference.set_defaults(func=chunk_state.command_chunk_reference)

    chunk_compare = sub.add_parser("chunk-compare", help="independently compare every chunk schedule against saved long references")
    chunk_compare.add_argument("--reference-dir", required=True)
    chunk_compare.add_argument("--candidate", required=True)
    chunk_compare.add_argument("--profile", choices=("fp32", "fp16", "w8a16", "w8a8", "w4a16"), default="fp32")
    chunk_compare.add_argument("--allow-subset", action="store_true", help="candidate report only covers a subset of reference cases")
    chunk_compare.set_defaults(func=chunk_state.command_chunk_compare)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)
