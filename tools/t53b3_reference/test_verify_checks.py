#!/usr/bin/env python3
"""Unit tests for the external T53b3 cross-backend verification helpers.

Standard-library only. These tests never launch the engine or touch ANE.
"""
import copy, json, math, os, sys, unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import verify_checks as vc


def gemma_config():
    modules = vc.gemma_quantizable_modules()
    return {
        "text_config": {"layer_types": ["sliding_attention", "full_attention"]},
        "quantization": {
            "group_size": 16, "bits": 4, "mode": "nvfp4",
            modules[0]: False,
            modules[1]: {"group_size": 32, "bits": 8, "mode": "mxfp8"},
            modules[2]: {"group_size": 64, "bits": 6, "mode": "affine"},
            modules[3]: {"group_size": 16, "bits": 4, "mode": "nvfp4", "global_scale": True},
            modules[4]: {"group_size": 32, "bits": 4, "mode": "mxfp4"},
            modules[5]: True,
            modules[6]: {"group_size": 32, "bits": 4, "mode": "affine"},
        },
    }


def wemm_config():
    return {
        "text_config": {"layer_types": ["linear_attention", "full_attention"]},
        "quantization": {
            "group_size": 16, "bits": 4, "mode": "nvfp4",
            "model.language_model.embed_tokens": False,
            "model.language_model.layers.0.linear_attn.in_proj_qkv": {"group_size": 32, "bits": 8, "mode": "mxfp8"},
            "model.language_model.layers.0.linear_attn.in_proj_z": {"group_size": 128, "bits": 8, "mode": "affine"},
            "model.language_model.layers.0.linear_attn.in_proj_b": {"group_size": 16, "bits": 4, "mode": "nvfp4", "global_scale": True},
            "model.language_model.layers.0.linear_attn.in_proj_a": False,
            "model.language_model.layers.0.mlp.up_proj": {"group_size": 32, "bits": 4, "mode": "mxfp4"},
            "model.language_model.layers.1.self_attn.q_proj": True,
        },
    }


class CoreMathTests(unittest.TestCase):
    def test_cosine_and_norm(self):
        self.assertAlmostEqual(vc.l2_norm([3.0, 4.0]), 5.0)
        self.assertAlmostEqual(vc.cosine([1.0, 0.0], [1.0, 0.0]), 1.0)
        self.assertEqual(vc.cosine([0.0, 0.0], [1.0, 0.0]), -2.0)
        self.assertEqual(vc.cosine([1.0], [1.0, 0.0]), -2.0)

    def test_gemma_quantizable_modules_count_and_endpoints(self):
        modules = vc.gemma_quantizable_modules()
        self.assertEqual(len(modules), 219)
        self.assertEqual(modules[0], "language_model.embed_tokens")
        self.assertEqual(modules[-1], "language_model.layers.23.ple_block.per_layer_projection")

    def test_wemm_quantizable_modules_follow_layer_types(self):
        modules = vc.wemm_quantizable_modules(["linear_attention", "full_attention"])
        self.assertEqual(len(modules), 1 + 8 + 7)
        self.assertEqual(modules[0], "model.language_model.embed_tokens")
        self.assertIn("model.language_model.layers.0.linear_attn.in_proj_qkv", modules)
        self.assertIn("model.language_model.layers.1.self_attn.q_proj", modules)
        self.assertEqual(modules[-1], "model.language_model.layers.1.mlp.down_proj")
        with self.assertRaises(ValueError):
            vc.wemm_quantizable_modules(["sliding_attention"])


class PlanTests(unittest.TestCase):
    def test_gemma_mixed_plan(self):
        config = gemma_config()
        defaults, modules, rules = vc.derive_rules(config, "gemma")
        self.assertEqual(defaults, {"bits": 4, "group_size": 16, "mode": "nvfp4", "global_scale": False})
        plan = vc.summarize_plan("gemma", defaults, rules, modules)
        self.assertEqual(plan["source_dtype"], "mlx-nvfp4-mixed")
        self.assertEqual(plan["format"], "mlx-nvfp4")
        self.assertEqual(plan["quantized_modules"], 219 - 1)
        self.assertEqual(plan["high_precision_modules"], ["language_model.embed_tokens"])
        self.assertEqual(plan["counts"]["mxfp"], 2)  # mxfp8 override + mxfp4 override
        self.assertEqual(plan["counts"]["nvfp4"], 219 - 1 - 4)  # default + true + one explicit gs override
        self.assertEqual(plan["counts"]["nvfp4_global_scale"], 1)
        self.assertEqual(plan["counts"]["affine"], 2)
        self.assertEqual(plan["schemes"]["4bit-g32"], 1)
        self.assertEqual(plan["schemes"]["nvfp4-g16+global_scale"], 1)
        self.assertEqual(plan["schemes"]["mxfp8-g32"], 1)
        self.assertEqual(plan["schemes"]["6bit-g64"], 1)
        self.assertEqual(plan["schemes"]["mxfp4-g32"], 1)
        self.assertFalse(rules["language_model.embed_tokens"]["quantized"])
        self.assertFalse(rules["language_model.layers.0.mlp.gate_proj"]["listed"])
        self.assertFalse(rules["language_model.layers.0.mlp.gate_proj"]["global_scale"])
        self.assertTrue(rules["language_model.layers.0.self_attn.q_proj"]["listed"])
        self.assertTrue(rules["language_model.layers.0.self_attn.q_proj"]["global_scale"])

    def test_wemm_mixed_plan(self):
        config = wemm_config()
        defaults, modules, rules = vc.derive_rules(config, "wemm")
        plan = vc.summarize_plan("wemm", defaults, rules, modules)
        self.assertEqual(plan["source_dtype"], "mlx-nvfp4-mixed")
        self.assertEqual(plan["format"], "mlx-nvfp4")
        self.assertEqual(plan["quantized_modules"], 16 - 2)
        self.assertEqual(plan["counts"]["nvfp4_global_scale"], 1)
        self.assertEqual(plan["counts"]["affine"], 1)
        self.assertEqual(plan["high_precision_modules"], ["model.language_model.embed_tokens", "model.language_model.layers.0.linear_attn.in_proj_a"])

    def test_uniform_classification_and_global_scale(self):
        config = {"text_config": {"layer_types": ["linear_attention"]}, "quantization": {"group_size": 16, "bits": 4, "mode": "nvfp4"}}
        defaults, modules, rules = vc.derive_rules(config, "wemm")
        plan = vc.summarize_plan("wemm", defaults, rules, modules)
        self.assertEqual(plan["source_dtype"], "mlx-nvfp4-g16")
        self.assertEqual(plan["schemes"], {"nvfp4-g16": 1 + 8})
        self.assertEqual(plan["counts"]["nvfp4_global_scale"], 0)
        config["quantization"]["global_scale"] = True
        defaults, modules, rules = vc.derive_rules(config, "wemm")
        plan = vc.summarize_plan("wemm", defaults, rules, modules)
        self.assertEqual(plan["source_dtype"], "mlx-nvfp4-g16")
        self.assertEqual(plan["schemes"], {"nvfp4-g16+global_scale": 9})
        self.assertTrue(all(r["global_scale"] for r in rules.values()))

    def test_mxfp_and_affine_mixed_classification(self):
        config = {"total": 1}
        modules = ["language_model.embed_tokens"]
        base = {"quantization": {"group_size": 32, "bits": 4, "mode": "mxfp4"}}
        defaults, mods, rules = vc.derive_rules(base, "gemma")
        self.assertEqual(vc.summarize_plan("gemma", defaults, rules, mods)["source_dtype"], "mlx-mxfp4-g32")
        config = {"text_config": {"layer_types": ["linear_attention"]}, "quantization": {"group_size": 32, "bits": 4, "mode": "mxfp4", "model.language_model.embed_tokens": {"group_size": 64, "bits": 4, "mode": "affine"}}}
        defaults, mods, rules = vc.derive_rules(config, "wemm")
        plan = vc.summarize_plan("wemm", defaults, rules, mods)
        self.assertEqual(plan["source_dtype"], "mlx-mxfp-mixed")
        self.assertEqual(plan["format"], "mlx-mxfp")
        config = {"text_config": {"layer_types": ["linear_attention"]}, "quantization": {"group_size": 64, "bits": 4, "mode": "affine", "model.language_model.layers.0.mlp.down_proj": {"group_size": 32, "bits": 6, "mode": "affine"}}}
        defaults, mods, rules = vc.derive_rules(config, "wemm")
        self.assertEqual(vc.summarize_plan("wemm", defaults, rules, mods)["source_dtype"], "mlx-affine-mixed")

    def test_invalid_rule_rejected(self):
        bad = {"text_config": {"layer_types": ["linear_attention"]}, "quantization": {"group_size": 32, "bits": 4, "mode": "nvfp4"}}
        with self.assertRaises(ValueError):
            vc.derive_rules(bad, "wemm")
        bad = {"text_config": {"layer_types": ["linear_attention"]}, "quantization": {"group_size": 32, "bits": 4, "mode": "mxfp4", "model.language_model.embed_tokens": {"group_size": 32, "bits": 4, "mode": "mxfp4", "global_scale": True}}}
        with self.assertRaises(ValueError):
            vc.derive_rules(bad, "wemm")


class MetadataTests(unittest.TestCase):
    def test_weight_conversion_routes(self):
        self.assertEqual(vc.expected_weight_conversion("gemma", "mlx-nvfp4-mixed"), "mlx-nvfp4-mixed-to-coreml-fp16+bf16-embedding-table")
        self.assertEqual(vc.expected_weight_conversion("wemm", "mlx-nvfp4-mixed"), "mlx-nvfp4-mixed-dequant-to-cpu-fp32-then-ane-fp16")
        self.assertEqual(vc.expected_weight_conversion("wemm", "mlx-mxfp4-g32"), "mlx-mxfp4-g32-dequant-to-cpu-fp32-then-ane-fp16")
        self.assertEqual(vc.expected_weight_conversion("wemm", "mlx-affine-mixed"), "mlx-affine-dequant-to-cpu-fp32-then-ane-fp16")
        self.assertEqual(vc.expected_weight_conversion("wemm", "mlx-affine-4bit-g64"), "mlx-affine-dequant-to-cpu-fp32-then-ane-fp16")

    def test_gemma_preimage_matches_t18b_fixture(self):
        evidence = json.loads((REPO / "docs/evidence/t18b-mlx-nvfp4-import.json").read_text())
        props = evidence["sources"][2]["cold"]["props"]
        pre = vc.expected_index_preimage("gemma", props["weight_source_sha256"], 768, "mlx-nvfp4-mixed", "original")
        self.assertEqual(pre, props["index_signature_preimage"])
        for dim, sig in props["index_signatures"].items():
            pre = vc.expected_index_preimage("gemma", props["weight_source_sha256"], int(dim), "mlx-nvfp4-mixed", "original")
            self.assertEqual(vc.sha256_text(pre), sig)
        pre_fp16 = vc.expected_index_preimage("gemma", props["weight_source_sha256"], 768, "mlx-nvfp4-mixed", "fp16")
        self.assertTrue(pre_fp16.endswith("|requested_quant=fp16"))

    def test_wemm_preimage_matches_t53b2_fixture(self):
        evidence = json.loads((REPO / "docs/evidence/t53b2-wemm-nvfp4-import.json").read_text())
        fields = evidence["formal_sources"][2]["cold"]["props"]["fields"]
        pre = vc.expected_index_preimage("wemm", fields["weight_source_sha256"], 1024, "mlx-nvfp4-mixed", "original")
        self.assertEqual(pre, fields["index_signature_preimage"])
        for dim, sig in fields["index_signatures"].items():
            pre = vc.expected_index_preimage("wemm", fields["weight_source_sha256"], int(dim), "mlx-nvfp4-mixed", "original")
            self.assertEqual(vc.sha256_text(pre), sig)
        self.assertIn("|source_dtype=mlx-nvfp4-mixed", pre)

    def test_weight_source_aggregate_matches_t18b_fixture(self):
        manifest = json.loads((REPO / "docs/evidence/t18b-mlx-nvfp4-import.mixed-overrides.manifest.json").read_text())
        files = {f["path"]: f["sha256"] for f in manifest["generated_files"]}
        names = [n for n in vc.GEMMA_WEIGHT_SOURCE_FILES if n in files]
        sha = vc.aggregate_weight_source_sha256([(n, files[n]) for n in names])
        evidence = json.loads((REPO / "docs/evidence/t18b-mlx-nvfp4-import.json").read_text())
        props = evidence["sources"][2]["cold"]["props"]
        self.assertEqual(sha, props["weight_source_sha256"])

    def test_cache_key_formulas_match_stored_fixtures(self):
        manifest = json.loads((REPO / "docs/evidence/t18b-mlx-nvfp4-import.mixed-overrides.manifest.json").read_text())
        fp = vc.coreml_source_fingerprint(manifest["source"]["files"])
        self.assertEqual(fp, manifest["source"]["sha256"])
        self.assertEqual(vc.coreml_cache_key(fp, manifest["config"]), manifest["cache_key"])
        for name in ("t27-wemm-mlx-text-pack", "t53b1-wemm-mxfp-import", "t53b2-wemm-nvfp4-import"):
            wm = json.loads((REPO / ("docs/evidence/%s.mixed-overrides.cold.manifest.json" % name)).read_text())
            self.assertEqual(vc.wemm_cache_key(wm), wm["cache_key"])


class EvaluateTests(unittest.TestCase):
    def reply(self, **overrides):
        reply = {
            "status": 200, "model": "embeddinggemma-2", "dimensions": 4, "normalization": "l2",
            "requested_quant": "original", "source_dtype": "mlx-nvfp4-mixed",
            "effective_profile": "fp16", "profile": "fp16",
            "weight_conversion": "mlx-nvfp4-mixed-to-coreml-fp16+bf16-embedding-table",
            "index_signature": "sig4", "embedding": [0.5, 0.5, 0.5, 0.5],
            "usage": {"prompt_tokens": 4, "total_tokens": 4},
        }
        reply.update(overrides)
        return reply

    def evaluate(self, reply, **overrides):
        kwargs = dict(model="gemma", reference=[0.5, 0.5, 0.5, 0.5], dimension=4, expected_tokens=4,
                      source_dtype="mlx-nvfp4-mixed", requested_quant="original", expected_signature="sig4")
        kwargs.update(overrides)
        return vc.evaluate_embedding(reply, **kwargs)

    def test_valid_reply_passes_and_records_official_cosine(self):
        row = self.evaluate(self.reply(), official_embedding=[0.0, 0.0, 0.0, 1.0])
        self.assertTrue(row["pass"], row)
        self.assertEqual(row["expected"]["source_dtype"], "mlx-nvfp4-mixed")
        self.assertEqual(row["actual"]["weight_conversion"], "mlx-nvfp4-mixed-to-coreml-fp16+bf16-embedding-table")
        self.assertAlmostEqual(row["cosine_vs_same_source_fp32_dequant"], 1.0)
        self.assertAlmostEqual(row["cosine_vs_official_high_precision_recorded"], 0.5)
        self.assertEqual(row["actual"]["index_signature"], "sig4")

    def test_official_cosine_below_gate_is_only_recorded(self):
        row = self.evaluate(self.reply(), official_embedding=[0.6, 0.8, 0.0, 0.0])
        # cos([.5,.5,.5,.5],[.6,.8,0,0]) = 0.7 / 1.0; still pass because official is recorded only
        self.assertTrue(row["pass"], row)
        self.assertLess(row["cosine_vs_official_high_precision_recorded"], 0.995)

    def test_each_invariant_failure_is_detected(self):
        bad_cases = [
            ("nan", self.reply(embedding=[float("nan"), 0.5, 0.5, 0.5])),
            ("zero-norm", self.reply(embedding=[0.0, 0.0, 0.0, 0.0])),
            ("reference-drift", self.reply(embedding=[0.0, 0.0, 0.0, 1.0])),
            ("short", self.reply(embedding=[1.0, 0.0, 0.0])),
            ("tokens", self.reply(usage={"prompt_tokens": 5, "total_tokens": 5})),
            ("signature", self.reply(index_signature="wrong")),
            ("source-dtype", self.reply(source_dtype="mlx-affine-mixed")),
            ("profile", self.reply(profile="ane-fp16+cpu-fp32")),
            ("conversion", self.reply(weight_conversion="wrong")),
            ("requested-quant", self.reply(requested_quant="fp16")),
            ("status", self.reply(status=500)),
            ("echoed-dim", self.reply(dimensions=8, embedding=[0.5, 0.5, 0.5, 0.5])),
        ]
        for name, reply in bad_cases:
            with self.subTest(name=name):
                row = self.evaluate(reply)
                self.assertFalse(row["pass"], (name, row))
        row = self.evaluate(self.reply(embedding=[0.6, 0.6, 0.6, 0.6]))
        self.assertFalse(row["pass"])
        self.assertGreater(abs(row["l2_norm"] - 1.0), 0.005)

    def test_wemm_embedding_fields_checked(self):
        reply = {
            "status": 200, "model": "wemm-embedding-omni-0.9b", "dimensions": 4, "normalization": "bf16_prefix",
            "requested_quant": "original", "source_dtype": "mlx-nvfp4-mixed",
            "effective_profile": "ane-fp16+cpu-fp32", "profile": "ane-fp16+cpu-fp32",
            "weight_conversion": "mlx-nvfp4-mixed-dequant-to-cpu-fp32-then-ane-fp16",
            "index_signature": "wsig", "embedding": [0.5, 0.5, 0.5, 0.5],
            "usage": {"prompt_tokens": 7, "total_tokens": 7},
        }
        row = vc.evaluate_embedding(reply, model="wemm", reference=[0.5, 0.5, 0.5, 0.5], dimension=4,
                                    expected_tokens=7, source_dtype="mlx-nvfp4-mixed", requested_quant="original",
                                    expected_signature="wsig")
        self.assertTrue(row["pass"], row)
        row = vc.evaluate_embedding(dict(reply, effective_profile="fp16"), model="wemm", reference=[0.5, 0.5, 0.5, 0.5],
                                    dimension=4, expected_tokens=7, source_dtype="mlx-nvfp4-mixed",
                                    requested_quant="original", expected_signature="wsig")
        self.assertFalse(row["pass"])


class AuditTests(unittest.TestCase):
    CACHE = Path("/Volumes/外挂/cache")

    def test_wemm_manifest_audit_matches_stored_t53b2_fixture(self):
        config_path = self.CACHE / "wemm-mlx-nvfp4/mixed-overrides/config.json"
        if not config_path.is_file():
            self.skipTest("read-only WeMM MLX NVFP4 source not mounted")
        manifest = json.loads((REPO / "docs/evidence/t53b2-wemm-nvfp4-import.mixed-overrides.cold.manifest.json").read_text())
        config = json.loads(config_path.read_text())
        source_files = {"config.json": vc.sha256_file(config_path), "model.safetensors": manifest["weights_sha256"], "tokenizer.json": vc.sha256_file(config_path.parent / "tokenizer.json")}
        audit = vc.audit_wemm_manifest(manifest, config, "mlx-nvfp4-mixed", source_files, "original")
        self.assertTrue(audit["matches_config"], audit["issues"])
        tampered = copy.deepcopy(manifest)
        for entry in tampered["quantization"]["modules"]:
            if entry["module"] == "model.language_model.layers.0.linear_attn.in_proj_b":
                entry["global_scale"] = False
        audit = vc.audit_wemm_manifest(tampered, config, "mlx-nvfp4-mixed", source_files, "original")
        self.assertFalse(audit["matches_config"])
        self.assertTrue(any("global_scale" in i for i in audit["issues"]), audit["issues"])
        tampered = copy.deepcopy(manifest)
        tampered["quantization"]["modules"][0]["mode"] = "affine"
        audit = vc.audit_wemm_manifest(tampered, config, "mlx-nvfp4-mixed", source_files, "original")
        self.assertFalse(audit["matches_config"])

    def test_gemma_report_audit_matches_stored_t18b_fixture(self):
        source = self.CACHE / "gemma-mlx-nvfp4/mixed-overrides"
        if not (source / "config.json").is_file():
            self.skipTest("read-only Gemma MLX NVFP4 source not mounted")
        report = json.loads((REPO / "docs/evidence/t18b-mlx-nvfp4-import.mixed-overrides.conversion-report.json").read_text())
        config = json.loads((source / "config.json").read_text())
        header = vc.read_safetensors_header(source / "model.safetensors")
        audit = vc.audit_gemma_report(report, config, header, "mlx-nvfp4-mixed", "original")
        self.assertTrue(audit["matches_config"], audit["issues"][:10])
        tampered = copy.deepcopy(report)
        for entry in tampered["source_details"]["modules"]:
            if entry["module"] == "language_model.layers.0.self_attn.q_proj":
                entry["has_global_scale"] = False
        audit = vc.audit_gemma_report(tampered, config, header, "mlx-nvfp4-mixed", "original")
        self.assertFalse(audit["matches_config"])
        tampered = copy.deepcopy(report)
        tampered["source_details"]["schemes"]["nvfp4-g16"] += 1
        audit = vc.audit_gemma_report(tampered, config, header, "mlx-nvfp4-mixed", "original")
        self.assertFalse(audit["matches_config"])
        tampered = copy.deepcopy(report)
        for entry in tampered["source_details"]["modules"]:
            if entry["module"] == "language_model.embedding_projection":
                entry["scales_shape"] = [768, 8]
        audit = vc.audit_gemma_report(tampered, config, header, "mlx-nvfp4-mixed", "original")
        self.assertFalse(audit["matches_config"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
