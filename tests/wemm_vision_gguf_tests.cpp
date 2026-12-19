// Unit tests for T44a WeMM-Embedding-Omni-0.9B GGUF vision resource import:
// clip/mmproj metadata validation, 153-canonical/154-GGUF tensor mapping,
// per-tensor type rules and (optional, via env) read-only official/quantized
// mmproj decoding + CPU FP32 vision tower projection comparison. No engine
// process, HTTP server or private ANE is started by this test.

#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "gguf.h"
#include "cli.h"
#include "wemm_vision.h"
#include "wemm_vision_gguf.h"
#include "wemm_weights.h"

namespace {
int g_checks = 0;
int g_failures = 0;
void check(bool condition, const std::string &what) {
  ++g_checks;
  if (condition) std::printf("ok   %s\n", what.c_str());
  else { ++g_failures; std::printf("FAIL %s\n", what.c_str()); }
}
bool has(const std::string &text, const std::string &needle) { return text.find(needle) != std::string::npos; }

using ghostane::gguf::MetaValue;
using ghostane::gguf::Metadata;

MetaValue str_value(const std::string &v) { MetaValue m; m.kind = MetaValue::Kind::String; m.string = v; return m; }
MetaValue int_value(std::int64_t v) { MetaValue m; m.kind = MetaValue::Kind::Integer; m.integer = v; return m; }
MetaValue float_value(double v) { MetaValue m; m.kind = MetaValue::Kind::Float; m.floating = v; return m; }
MetaValue bool_value(bool v) { MetaValue m; m.kind = MetaValue::Kind::Bool; m.boolean = v; return m; }
MetaValue ints_value(std::vector<std::int64_t> v) { MetaValue m; m.kind = MetaValue::Kind::Integers; m.integers = std::move(v); return m; }
MetaValue floats_value(std::vector<double> v) { MetaValue m; m.kind = MetaValue::Kind::Floats; m.floats = std::move(v); return m; }

Metadata official_metadata() {
  Metadata md;
  md.version = 3;
  md.tensor_count = 154;
  md.values["general.architecture"] = str_value("clip");
  md.values["general.type"] = str_value("mmproj");
  md.values["clip.has_vision_encoder"] = bool_value(true);
  md.values["clip.vision.projection_dim"] = int_value(1024);
  md.values["clip.vision.image_size"] = int_value(768);
  md.values["clip.vision.patch_size"] = int_value(16);
  md.values["clip.vision.embedding_length"] = int_value(768);
  md.values["clip.vision.feed_forward_length"] = int_value(3072);
  md.values["clip.vision.block_count"] = int_value(12);
  md.values["clip.vision.attention.head_count"] = int_value(12);
  md.values["clip.vision.image_mean"] = floats_value({0.5, 0.5, 0.5});
  md.values["clip.vision.image_std"] = floats_value({0.5, 0.5, 0.5});
  md.values["clip.projector_type"] = str_value("qwen3vl_merger");
  md.values["clip.use_gelu"] = bool_value(true);
  md.values["clip.vision.spatial_merge_size"] = int_value(2);
  md.values["clip.vision.attention.layer_norm_epsilon"] = float_value(1e-6);
  md.values["clip.vision.is_deepstack_layers"] = ints_value(std::vector<std::int64_t>(12, 0));
  return md;
}

void test_metadata_validation() {
  std::printf("\n[clip mmproj metadata]\n");
  Metadata md = official_metadata();
  std::string error = "stale";
  check(ghostane::wemm_vision_gguf_metadata_is_candidate(md),
        "official clip/mmproj container detected as a vision mmproj candidate");
  check(ghostane::wemm_vision_gguf_validate_metadata(md, &error),
        "official WeMM-0.9B vision clip metadata accepted: " + error);
  check(error.empty(), "accepted metadata clears the error diagnostic");
  {
    Metadata text = md; text.values["general.architecture"] = str_value("qwen35");
    text.values["general.type"] = str_value("model");
    check(!ghostane::wemm_vision_gguf_metadata_is_candidate(text),
          "qwen35 text pack metadata is not a vision mmproj candidate");
    check(!ghostane::wemm_vision_gguf_validate_metadata(text, &error) && has(error, "general.architecture"),
          "mismatched architecture (qwen35 text pack as mmproj) rejected: " + error);
  }
  {
    Metadata audio = md; audio.values["general.architecture"] = str_value("wemm_audio");
    audio.values["general.type"] = str_value("mmproj");
    check(!ghostane::wemm_vision_gguf_metadata_is_candidate(audio),
          "wemm_audio container is not a vision mmproj candidate");
    check(!ghostane::wemm_vision_gguf_validate_metadata(audio, &error) && has(error, "general.architecture"),
          "audio GGUF passed as vision mmproj rejected with architecture diagnostic");
  }
  { Metadata bad = md; bad.values["general.type"] = str_value("model");
    check(!ghostane::wemm_vision_gguf_metadata_is_candidate(bad) &&
              !ghostane::wemm_vision_gguf_validate_metadata(bad, &error) && has(error, "general.type"),
          "general.type != mmproj rejected: " + error); }
  { Metadata bad = md; bad.values["clip.has_vision_encoder"] = bool_value(false);
    check(!ghostane::wemm_vision_gguf_validate_metadata(bad, &error) && has(error, "has_vision_encoder"),
          "clip.has_vision_encoder=false (audio-only/other mmproj) rejected: " + error); }
  { Metadata bad = md; bad.values.erase("clip.has_vision_encoder");
    check(!ghostane::wemm_vision_gguf_validate_metadata(bad, &error) && has(error, "has_vision_encoder"),
          "missing clip.has_vision_encoder rejected: " + error); }
  { Metadata bad = md; bad.values["clip.projector_type"] = str_value("mlp");
    check(!ghostane::wemm_vision_gguf_validate_metadata(bad, &error) && has(error, "projector_type"),
          "mismatched projector_type rejected: " + error); }
  struct IntCase { const char *key; std::int64_t value; const char *needle; };
  const IntCase ints[] = {
      {"clip.vision.projection_dim", 768, "projection_dim"},
      {"clip.vision.image_size", 1024, "image_size"},
      {"clip.vision.patch_size", 14, "patch_size"},
      {"clip.vision.embedding_length", 1024, "embedding_length"},
      {"clip.vision.feed_forward_length", 4096, "feed_forward_length"},
      {"clip.vision.block_count", 24, "block_count"},
      {"clip.vision.attention.head_count", 16, "head_count"},
      {"clip.vision.spatial_merge_size", 1, "spatial_merge_size"},
  };
  for (const IntCase &c : ints) {
    Metadata bad = md; bad.values[c.key] = int_value(c.value);
    check(!ghostane::wemm_vision_gguf_validate_metadata(bad, &error) && has(error, c.needle),
          std::string(c.key) + "=" + std::to_string(c.value) + " rejected naming " + c.needle + ": " + error);
  }
  { Metadata bad = md; bad.values["clip.vision.attention.layer_norm_epsilon"] = float_value(1e-4);
    check(!ghostane::wemm_vision_gguf_validate_metadata(bad, &error) && has(error, "layer_norm_epsilon"),
          "mismatched layer_norm_epsilon rejected: " + error); }
  { Metadata bad = md; bad.values["clip.use_gelu"] = bool_value(false);
    check(!ghostane::wemm_vision_gguf_validate_metadata(bad, &error) && has(error, "use_gelu"),
          "clip.use_gelu=false rejected: " + error); }
  { Metadata bad = md; std::vector<std::int64_t> deep(12, 0); deep[3] = 1;
    bad.values["clip.vision.is_deepstack_layers"] = ints_value(deep);
    check(!ghostane::wemm_vision_gguf_validate_metadata(bad, &error) && has(error, "deepstack"),
          "deepstack vision layers rejected: " + error); }
  { Metadata bad = md; bad.values["clip.vision.image_mean"] = floats_value({0.5, 0.5, 0.25});
    check(!ghostane::wemm_vision_gguf_validate_metadata(bad, &error) && has(error, "image_mean"),
          "mismatched clip.vision.image_mean rejected: " + error); }
  { Metadata bad = md; bad.values["clip.vision.image_std"] = floats_value({0.5, 0.5});
    check(!ghostane::wemm_vision_gguf_validate_metadata(bad, &error) && has(error, "image_std"),
          "malformed clip.vision.image_std rejected: " + error); }
}

void test_tensor_mapping() {
  std::printf("\n[canonical <-> GGUF vision tensor mapping]\n");
  const auto &maps = ghostane::wemm_vision_gguf_tensor_mappings();
  check(maps.size() == 153, "153 canonical vision tensors mapped (got " + std::to_string(maps.size()) + ")");
  std::set<std::string> canon, gguf;
  int quantizable = 0, aux = 0, matrices = 0, position = 0, patch = 0;
  bool shapes_ok = true;
  for (const auto &m : maps) {
    canon.insert(m.canonical);
    gguf.insert(m.gguf);
    if (!m.gguf_secondary.empty()) gguf.insert(m.gguf_secondary);
    if (m.quantizable) ++quantizable;
    if (m.kind == ghostane::WemmGgufVisionTensorMapping::Kind::kAuxiliary) ++aux;
    if (m.kind == ghostane::WemmGgufVisionTensorMapping::Kind::kMatrix) ++matrices;
    if (m.kind == ghostane::WemmGgufVisionTensorMapping::Kind::kPosition) ++position;
    if (m.kind == ghostane::WemmGgufVisionTensorMapping::Kind::kPatchConv) ++patch;
    std::uint64_t product = 1;
    for (std::uint64_t d : m.gguf_shape) product *= d;
    std::uint64_t cproduct = 1;
    for (std::int64_t d : m.canonical_shape) cproduct *= static_cast<std::uint64_t>(d);
    const auto kind = m.kind;
    const bool patch_conv = kind == ghostane::WemmGgufVisionTensorMapping::Kind::kPatchConv;
    if (patch_conv ? cproduct != 2 * product : cproduct != product) shapes_ok = false;
    if (m.quantizable != (kind == ghostane::WemmGgufVisionTensorMapping::Kind::kMatrix)) shapes_ok = false;
  }
  check(canon.size() == 153 && gguf.size() == 154,
        "unique canonical names (153) and raw GGUF tensor names (154 incl. patch temporal slice .1)");
  check(shapes_ok, "every canonical mapping has matching element count and type/quantization flags");
  check(quantizable == 50 && matrices == 50 && aux == 101 && position == 1 && patch == 1,
        "50 quantizable matrices + 101 auxiliary norms/biases + 1 position table + 1 patch Conv3d tensor");
  const auto *p = ghostane::wemm_vision_gguf_find_by_canonical("model.visual.patch_embed.proj.weight");
  check(p != nullptr && p->gguf == "v.patch_embd.weight" && p->gguf_secondary == "v.patch_embd.weight.1" &&
            p->kind == ghostane::WemmGgufVisionTensorMapping::Kind::kPatchConv && !p->quantizable &&
            p->gguf_shape == std::vector<std::uint64_t>({16, 16, 3, 768}) &&
            p->canonical_shape == std::vector<std::int64_t>({768, 3, 2, 16, 16}),
        "patch Conv3d maps two [16,16,3,768] temporal slices into canonical [768,3,2,16,16]");
  check(ghostane::wemm_vision_gguf_find_by_gguf("v.patch_embd.weight") == p &&
            ghostane::wemm_vision_gguf_find_by_gguf("v.patch_embd.weight.1") == p,
        "both GGUF patch slice names resolve to the one canonical patch tensor");
  const auto *q = ghostane::wemm_vision_gguf_find_by_canonical("model.visual.blocks.3.attn.qkv.weight");
  check(q != nullptr && q->gguf == "v.blk.3.attn_qkv.weight" && q->quantizable &&
            q->gguf_shape == std::vector<std::uint64_t>({768, 2304}) &&
            q->canonical_shape == std::vector<std::int64_t>({2304, 768}),
        "ViT block qkv maps GGUF ne [768,2304] to canonical [2304,768] matrix");
  const auto *f = ghostane::wemm_vision_gguf_find_by_canonical("model.visual.blocks.11.mlp.linear_fc2.weight");
  check(f != nullptr && f->gguf == "v.blk.11.ffn_down.weight" && f->quantizable &&
            f->canonical_shape == std::vector<std::int64_t>({768, 3072}),
        "ViT last block ffn_down maps to canonical MLP linear_fc2 [768,3072]");
  const auto *m1 = ghostane::wemm_vision_gguf_find_by_canonical("model.visual.merger.linear_fc1.weight");
  const auto *m2 = ghostane::wemm_vision_gguf_find_by_canonical("model.visual.merger.linear_fc2.weight");
  check(m1 != nullptr && m1->gguf == "mm.0.weight" && m2 != nullptr && m2->gguf == "mm.2.weight" &&
            m2->canonical_shape == std::vector<std::int64_t>({1024, 3072}),
        "spatial merger maps mm.0/mm.2 to canonical linear_fc1/linear_fc2");
  const auto *ln = ghostane::wemm_vision_gguf_find_by_canonical("model.visual.merger.norm.weight");
  check(ln != nullptr && ln->gguf == "v.post_ln.weight" && ln->kind == ghostane::WemmGgufVisionTensorMapping::Kind::kAuxiliary && !ln->quantizable,
        "merger LayerNorm maps v.post_ln as high-precision auxiliary");
}

double cosine_rows(const float *a, const float *b, std::size_t n) {
  double dot = 0, na = 0, nb = 0;
  for (std::size_t i = 0; i < n; ++i) { dot += double(a[i]) * b[i]; na += double(a[i]) * a[i]; nb += double(b[i]) * b[i]; }
  if (na <= 0 || nb <= 0) return -2.0;
  return dot / std::sqrt(na * nb);
}

void probe_mmproj(const char *label, const char *env_name, const char *expected_dtype,
                  const std::shared_ptr<const ghostane::WemmVisionTower> &reference) {
  const char *path = std::getenv(env_name);
  if (path == nullptr || *path == '\0') return;
  std::printf("\n[read-only probe %s: %s]\n", label, path);
  std::string error;
  check(ghostane::validate_wemm_vision_gguf_file(path, &error),
        std::string(label) + ": validate_wemm_vision_gguf_file accepts read-only mmproj: " + error);
  ghostane::gguf::MappedModel model;
  check(ghostane::gguf::read_model(path, &model, &error), std::string(label) + ": read_model succeeds: " + error);
  if (!model.valid()) return;
  check(model.tensors().size() == 154, std::string(label) + ": 154 GGUF source tensors read");
  const std::string dtype = ghostane::wemm_vision_gguf_source_dtype(model);
  check(dtype == expected_dtype, std::string(label) + ": source_dtype=" + dtype + " (expected " + expected_dtype + ")");
  const ghostane::Json manifest = ghostane::wemm_vision_gguf_manifest_details(model);
  check(manifest.find("format") != nullptr && manifest.find("source_dtype") != nullptr &&
            manifest.find("tensor_type_counts") != nullptr && manifest.find("tensors") != nullptr &&
            manifest.find("canonical_tensor_count") != nullptr &&
            manifest.at("canonical_tensor_count").as_int() == 153 &&
            manifest.at("gguf_tensor_count").as_int() == 154,
        std::string(label) + ": manifest exposes format/source_dtype/type counts/153 canonical/154 GGUF mappings");
  std::shared_ptr<const ghostane::WemmVisionTower> tower = ghostane::WemmVisionTower::load_from_gguf(path, &error);
  check(tower != nullptr, std::string(label) + ": load_from_gguf succeeds: " + error);
  if (!tower) return;
  const ghostane::WemmVisionLoadInfo &li = tower->load_info();
  check(li.available && li.state == "loaded" && li.profile == "cpu-fp32" && li.compute_units == "cpu" &&
            li.blocks == 12 && li.weight_tensors == 153 && li.source_tensors == 154 &&
            li.weight_bytes_fp32 == 402371584 && li.source_format == "gguf-mmproj" &&
            li.source_dtype == expected_dtype && li.source_file == std::filesystem::path(path).filename().string() &&
            li.architecture == "clip" && li.projector_type == "qwen3vl_merger" && li.source_sha256.size() == 64,
        std::string(label) + ": load info honestly reports cpu-fp32, 12 blocks, 153/154 tensors, 402371584 FP32 bytes, source file/sha/sha256/clip/qwen3vl_merger");
  if (!reference) return;
  ghostane::WemmImagePreprocessInfo prepared;
  prepared.original_width = prepared.resized_width = 128;
  prepared.original_height = prepared.resized_height = 128;
  prepared.grid_t = 1; prepared.grid_h = 4; prepared.grid_w = 4;
  prepared.patches = 16; prepared.merged_tokens = 4;
  prepared.pixel_values.resize(static_cast<std::size_t>(prepared.patches) * 1536);
  for (std::size_t i = 0; i < prepared.pixel_values.size(); ++i) {
    prepared.pixel_values[i] = static_cast<float>(std::sin(0.013 * static_cast<double>(i)) * 0.75);
  }
  std::vector<float> gguf_out, ref_out;
  ghostane::WemmVisionStats stats;
  const bool ok1 = tower->project(prepared, &gguf_out, &stats, &error);
  ghostane::WemmVisionStats ref_stats;
  const bool ok2 = reference->project(prepared, &ref_out, &ref_stats, &error);
  check(ok1 && ok2 && gguf_out.size() == 4 * 1024 && ref_out.size() == 4 * 1024,
        std::string(label) + ": projected [4,1024] finite CPU FP32 image embeddings: " + error);
  if (!ok1 || !ok2 || gguf_out.size() != ref_out.size()) return;
  bool finite = true;
  for (float v : gguf_out) finite = finite && std::isfinite(v);
  const double cos = cosine_rows(gguf_out.data(), ref_out.data(), gguf_out.size());
  std::printf("info %s: tower projection cosine vs official safetensors tower = %.9f\n", label, cos);
  const std::string name = std::filesystem::path(path).filename().string();
  const bool high_precision = name == "mmproj.gguf";
  check(finite && (!high_precision || cos >= 0.9999),
        std::string(label) + ": GGUF-dequantized CPU FP32 tower projection produces finite output" +
            (high_precision ? " and tracks official safetensors tower (cos=" + std::to_string(cos) + ")"
                            : " (quantized source difference vs official informational; same-source gate is in the service reference)"));
}

void test_optional_read_only_probes() {
  const char *model_env = std::getenv("GHOSTANE_T44A_PROBE_MODEL_DIR");
  const std::string model_dir = model_env != nullptr ? model_env : "";
  const char *mp = std::getenv("GHOSTANE_T44A_PROBE_MMPROJ");
  if (mp == nullptr || *mp == '\0') return;
  std::shared_ptr<const ghostane::WemmVisionTower> reference;
  if (!model_dir.empty()) {
    std::string error;
    reference = ghostane::WemmVisionTower::load(model_dir, &error);
    check(reference != nullptr, "official safetensors vision tower loaded read-only for baseline: " + error);
  }
  probe_mmproj("official-mmproj-f16-f32", "GHOSTANE_T44A_PROBE_MMPROJ", "f16+f32-mmproj", reference);
  probe_mmproj("mmproj-Q8_0", "GHOSTANE_T44A_PROBE_MMPROJ_Q8_0", "q8_0+f16+f32-mmproj", reference);
  probe_mmproj("mmproj-Q4_K_M", "GHOSTANE_T44A_PROBE_MMPROJ_Q4_K_M", "q4_k+q6_k+f16+f32-mmproj", reference);
}

void test_tensor_type_rules() {
  std::printf("\n[per-tensor type/shape rules]\n");
  std::string error;
  const auto *qkv = ghostane::wemm_vision_gguf_find_by_canonical("model.visual.blocks.0.attn.qkv.weight");
  const auto *ln = ghostane::wemm_vision_gguf_find_by_canonical("model.visual.blocks.0.norm1.weight");
  const auto *pos = ghostane::wemm_vision_gguf_find_by_canonical("model.visual.pos_embed.weight");
  const auto *patch = ghostane::wemm_vision_gguf_find_by_canonical("model.visual.patch_embed.proj.weight");
  auto info = [](const std::string &name, std::vector<std::uint64_t> dims, std::uint32_t type, const char *type_name) {
    ghostane::gguf::TensorInfo t; t.name = name; t.dimensions = std::move(dims); t.ggml_type = type; t.type_name = type_name; return t;
  };
  for (const auto [type, name, ok] : std::vector<std::tuple<std::uint32_t, const char *, bool>>{
           {0, "F32", true}, {1, "F16", true}, {30, "BF16", true}, {8, "Q8_0", true}, {12, "Q4_K", true}, {14, "Q6_K", true}, {2, "Q4_0", false}}) {
    const auto t = info("v.blk.0.attn_qkv.weight", {768, 2304}, type, name);
    check(ghostane::wemm_vision_gguf_validate_tensor(*qkv, t, &error) == ok,
          std::string("2-D matrix weight type ") + name + (ok ? " accepted" : " rejected: " + error));
  }
  {
    const auto t = info("v.blk.0.attn_qkv.weight", {512, 2304}, 1, "F16");
    check(!ghostane::wemm_vision_gguf_validate_tensor(*qkv, t, &error) && has(error, "has shape [512, 2304], expected [768, 2304]") && has(error, "model.visual.blocks.0.attn.qkv.weight"),
          "wrong matrix shape rejected naming tensor, actual and expected shapes: " + error);
  }
  for (const auto *m : {ln, pos, patch}) {
    const auto t = info(m->gguf, m->gguf_shape, 8, "Q8_0");
    check(!ghostane::wemm_vision_gguf_validate_tensor(*m, t, &error) && has(error, "must remain F32/F16/BF16"),
          std::string("quantized ") + m->gguf + " rejected as high-precision-only tensor: " + error);
  }
  {
    const auto t = info("v.patch_embd.weight", {16, 16, 3, 768}, 1, "F16");
    check(ghostane::wemm_vision_gguf_validate_tensor(*patch, t, &error), "official F16 patch temporal slice accepted");
  }
}

void test_cli_mmproj_rules() {
  std::printf("\n[CLI --mmproj validation and help]\n");
  {
    const auto parsed = ghostane::parse_cli({"--pack-only", "-m", "/model.gguf", "--mmproj", "/vision.gguf"});
    check(parsed.ok() && parsed.options.mmproj == "/vision.gguf" && parsed.options.model == "/model.gguf",
          "--pack-only accepts -m text pack + --mmproj vision GGUF");
  }
  {
    const auto parsed = ghostane::parse_cli({"-m", "/model.gguf", "-mm", "/vision.gguf"});
    check(parsed.ok() && parsed.options.mmproj == "/vision.gguf", "serving -mm is accepted alongside -m");
  }
  {
    const auto parsed = ghostane::parse_cli({"--mmproj", "/vision.gguf"});
    check(!parsed.ok() && has(parsed.error, "--mmproj") && has(parsed.error, "requires") && has(parsed.error, "-m"),
          "--mmproj without -m rejected as usage error: " + parsed.error);
  }
  {
    const auto parsed = ghostane::parse_cli({"--pack-only", "-m", "/model.gguf", "--mmproj", "/a.gguf", "--mmproj", "/b.gguf"});
    check(!parsed.ok() && has(parsed.error, "cannot be given more than once"), "duplicate --mmproj rejected as usage error: " + parsed.error);
  }
  const std::string help = ghostane::help_text();
  check(has(help, "WeMM GGUF text pack") && has(help, "clip/qwen3vl_merger") &&
            has(help, "modalities\n                             [text,image,video]") && has(help, "audio is never claimed"),
        "--help documents WeMM GGUF --mmproj clip/qwen3vl_merger input and honest modalities");
}

}  // namespace

int main() {
  test_metadata_validation();
  test_tensor_mapping();
  test_tensor_type_rules();
  test_cli_mmproj_rules();
  test_optional_read_only_probes();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
