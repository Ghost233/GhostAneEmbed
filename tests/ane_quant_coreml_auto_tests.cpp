// Unit tests for T53c Core ML --ane-quant auto across fp16/w8a16/w8a8/w4a16:
// source-scoped implemented profiles, device/source matching, accuracy
// rejection, fidelity fallback, explicit-mode precedence, policy/cache/
// IndexSignature isolation and replayable measurement fixtures. Pure C++ only;
// no Core ML runtime, model weights or ANE process.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "ane_quant.h"
#include "coreml_cache.h"
#include "embedding_http.h"
#include "json.h"
#include "model_metadata.h"
#include "quant_selection.h"

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool condition, const std::string &what) {
  ++g_checks;
  if (condition) {
    std::printf("ok   %s\n", what.c_str());
  } else {
    ++g_failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

bool has(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}

const std::string kVersionA(64, 'a');
const std::string kCurrentDevice = "Apple M5 Pro";

ghostane::QuantRecord make_record(const std::string &requested, const std::string &actual,
                                  const std::string &reference, double min_cos, double p50,
                                  double throughput, const std::string &device = kCurrentDevice,
                                  const std::string &input_version = kVersionA) {
  ghostane::QuantRecord r;
  r.backend = "gemma-coreml";
  r.model = "embeddinggemma-2";
  r.input_version = input_version;
  r.requested_quant = requested;
  r.effective_profile = actual;
  r.device = device;
  r.has_accuracy = true;
  r.accuracy_reference = reference;
  r.accuracy_min_cosine = min_cos;
  r.accuracy_finite = true;
  r.accuracy_l2_normalized = true;
  r.accuracy_per_bucket_dimension_checked = true;
  r.has_performance = true;
  r.p50_latency_ms = p50;
  r.throughput_vectors_per_second = throughput;
  return r;
}

ghostane::QuantRecordSet set_of(std::vector<ghostane::QuantRecord> records, bool provided = true) {
  ghostane::QuantRecordSet set;
  set.provided = provided;
  set.source = provided ? "/tmp/t53c-unit-records.json" : "";
  set.records = std::move(records);
  return set;
}

std::vector<ghostane::QuantRecord> measured_four() {
  return {
      make_record("fp16", "fp16", "official-pytorch-fp32", 0.999984093537, 4.206, 265.615),
      make_record("w8a16", "w8a16", "official-pytorch-fp32", 0.999654203116, 3.986, 274.077),
      make_record("w8a8", "w8a8", "official-pytorch-fp32", 0.996606041, 4.490, 247.871),
      make_record("w4a16", "w4a16", "same-source-cpu-fp32-dequantized", 0.999984291969, 3.912, 293.390),
  };
}

ghostane::QuantSelectionContext raw_context(const std::string &device = kCurrentDevice) {
  ghostane::QuantSelectionContext ctx;
  ctx.device = device;
  ctx.eligible_profiles =
      ghostane::ane_quant_source_profiles(ghostane::AneQuantBackend::kGemmaCoreMl,
                                          ghostane::AneQuantSourceKind::kOfficialSafetensors);
  return ctx;
}

const ghostane::QuantRejection *find_rejection(const ghostane::QuantSelectionReport &r,
                                               const std::string &profile) {
  for (const auto &rej : r.rejected) {
    if (rej.effective_profile == profile) return &rej;
  }
  return nullptr;
}

bool equal_profiles(const std::vector<std::string> &actual, const std::vector<std::string> &expected) {
  return actual == expected;
}

void test_implemented_and_source_profiles() {
  std::printf("\n[T53c implemented and source-scoped profiles]\n");
  const std::vector<std::string> gemma_expected = {"fp16", "w8a16", "w8a8", "w4a16"};
  const std::vector<std::string> wemm_expected = {"ane-fp16+cpu-fp32", "ane-w8a16+cpu-fp32", "ane-w8a8+cpu-fp32", "ane-w4a16+cpu-fp32"};
  const auto &gemma = ghostane::ane_quant_implemented_profiles(ghostane::AneQuantBackend::kGemmaCoreMl);
  const auto &wemm = ghostane::ane_quant_implemented_profiles(ghostane::AneQuantBackend::kWemmAnE);
  check(equal_profiles(gemma, gemma_expected),
        "Core ML implemented auto-selectable profiles are fp16/w8a16/w8a8/w4a16");
  check(equal_profiles(wemm, wemm_expected),
        "WeMM private ANE implemented auto-selectable profile set remains the fidelity baseline only");
  check(equal_profiles(ghostane::ane_quant_source_profiles(ghostane::AneQuantBackend::kGemmaCoreMl,
                                                           ghostane::AneQuantSourceKind::kOfficialSafetensors),
                       gemma_expected),
        "official safetensors source admits all four Core ML actual profiles");
  for (const auto source : {ghostane::AneQuantSourceKind::kPrebuiltCoreMlPackage,
                            ghostane::AneQuantSourceKind::kGguf, ghostane::AneQuantSourceKind::kMlx}) {
    const auto profiles = ghostane::ane_quant_source_profiles(ghostane::AneQuantBackend::kGemmaCoreMl, source);
    check(equal_profiles(profiles, {"fp16"}),
          "prebuilt/quantized Core ML source kind " + std::to_string(static_cast<int>(source)) +
              " keeps the honest fidelity fp16 range");
  }
  for (const auto source : {ghostane::AneQuantSourceKind::kOfficialSafetensors,
                            ghostane::AneQuantSourceKind::kPrebuiltCoreMlPackage,
                            ghostane::AneQuantSourceKind::kGguf, ghostane::AneQuantSourceKind::kMlx}) {
    check(equal_profiles(ghostane::ane_quant_source_profiles(ghostane::AneQuantBackend::kWemmAnE, source),
                         wemm_expected),
          "WeMM source kind " + std::to_string(static_cast<int>(source)) + " keeps its baseline auto contract");
  }
}

void test_source_scoped_auto_policy() {
  std::printf("\n[source-scoped auto selection and selected policies]\n");
  {
    const auto records = set_of(measured_four());
    const auto resolution = ghostane::resolve_ane_quant_policy(
        ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kAuto, "embeddinggemma-2", kVersionA,
        records, raw_context());
    check(resolution.selection.decision == "selected" &&
              resolution.selection.reason == "fastest-qualified-profile" &&
              resolution.selection.selected_profile == "w4a16" &&
              resolution.selection.qualified_candidates.size() == 4 &&
              resolution.selection.qualified_candidates[0].effective_profile == "w4a16" &&
              resolution.selection.qualified_candidates[1].effective_profile == "w8a16" &&
              resolution.selection.qualified_candidates[2].effective_profile == "fp16" &&
              resolution.selection.qualified_candidates[3].effective_profile == "w8a8" &&
              resolution.selection.rejected.empty(),
          "raw official auto ranks all four qualified measured profiles by throughput and selects w4a16");
    const auto explicit_w4 = ghostane::ane_quant_policy(ghostane::AneQuantBackend::kGemmaCoreMl,
                                                       ghostane::AneQuantMode::kW4A16);
    check(resolution.policy.requested_quant == "auto" &&
              resolution.policy.effective_profile == "w4a16" &&
              resolution.policy.source_dtype == explicit_w4.source_dtype &&
              resolution.policy.weight_conversion == explicit_w4.weight_conversion &&
              resolution.policy.weight_precision == explicit_w4.weight_precision &&
              resolution.policy.activation_precision == explicit_w4.activation_precision &&
              resolution.policy.weight_quantization == explicit_w4.weight_quantization &&
              resolution.policy.weight_storage == explicit_w4.weight_storage,
          "auto-selected w4a16 reports requested_quant=auto with the real W4A16 policy fields");
  }
  {
    const auto records = set_of({make_record("w8a16", "w8a16", "official-pytorch-fp32", 0.999654, 3.986, 274.077)});
    const auto resolution = ghostane::resolve_ane_quant_policy(
        ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kAuto, "embeddinggemma-2", kVersionA,
        records, raw_context());
    const auto explicit_w8 = ghostane::ane_quant_policy(ghostane::AneQuantBackend::kGemmaCoreMl,
                                                        ghostane::AneQuantMode::kW8A16);
    check(resolution.selection.decision == "selected" &&
              resolution.selection.selected_profile == "w8a16" &&
              resolution.policy.requested_quant == "auto" &&
              resolution.policy.effective_profile == "w8a16" &&
              resolution.policy.weight_precision == explicit_w8.weight_precision &&
              resolution.policy.activation_precision == explicit_w8.activation_precision &&
              resolution.policy.weight_quantization == explicit_w8.weight_quantization &&
              resolution.policy.weight_conversion == explicit_w8.weight_conversion,
          "auto-selected w8a16 carries the real W8A16 weight/activation policy while requested_quant stays auto");
  }
  {
    const auto records = set_of({make_record("w8a8", "w8a8", "official-pytorch-fp32", 0.996606041, 4.490, 247.871)});
    const auto resolution = ghostane::resolve_ane_quant_policy(
        ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kAuto, "embeddinggemma-2", kVersionA,
        records, raw_context());
    const auto explicit_w8a8 = ghostane::ane_quant_policy(ghostane::AneQuantBackend::kGemmaCoreMl,
                                                          ghostane::AneQuantMode::kW8A8);
    check(resolution.selection.decision == "selected" &&
              resolution.selection.selected_profile == "w8a8" &&
              resolution.policy.requested_quant == "auto" &&
              resolution.policy.effective_profile == "w8a8" &&
              resolution.policy.weight_precision == explicit_w8a8.weight_precision &&
              resolution.policy.activation_precision == explicit_w8a8.activation_precision &&
              resolution.policy.weight_quantization == explicit_w8a8.weight_quantization &&
              resolution.policy.activation_quantization == explicit_w8a8.activation_quantization &&
              resolution.policy.activation_scale_decomposition == explicit_w8a8.activation_scale_decomposition,
          "auto-selected w8a8 carries the real W8A8 weight/activation calibration policy while requested_quant stays auto");
  }
  {
    const auto records = set_of({make_record("w8a16", "w8a16", "official-pytorch-fp32", 0.999654, 3.986, 274.077)});
    const auto fidelity = ghostane::ane_quant_policy(ghostane::AneQuantBackend::kGemmaCoreMl,
                                                     ghostane::AneQuantMode::kOriginal);
    for (const auto source : {ghostane::AneQuantSourceKind::kPrebuiltCoreMlPackage,
                              ghostane::AneQuantSourceKind::kGguf, ghostane::AneQuantSourceKind::kMlx}) {
      ghostane::QuantSelectionContext ctx;
      ctx.device = kCurrentDevice;
      ctx.eligible_profiles = ghostane::ane_quant_source_profiles(
          ghostane::AneQuantBackend::kGemmaCoreMl, source);
      const auto resolution = ghostane::resolve_ane_quant_policy(
          ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kAuto, "embeddinggemma-2", kVersionA,
          records, ctx);
      const auto *rej = find_rejection(resolution.selection, "w8a16");
      check(resolution.selection.decision == "fallback-original" &&
                resolution.selection.reason == "no-implemented-profiles" && rej &&
                rej->reason == "profile-not-implemented" &&
                resolution.policy.requested_quant == "auto" &&
                resolution.policy.effective_profile == "fp16" &&
                resolution.policy.weight_precision == fidelity.weight_precision &&
                resolution.policy.weight_quantization == "none",
            "qualified w8a16 record is excluded on prebuilt/GGUF/MLX source and auto falls back to fidelity fp16 "
            "(source kind " + std::to_string(static_cast<int>(source)) + ")");
    }
  }
}

void test_device_matching() {
  std::printf("\n[record device matching and source matching]\n");
  {
    const auto records = set_of({make_record("w8a16", "w8a16", "official-pytorch-fp32", 0.999654, 3.986, 274.077,
                                             "Apple M5 Pro (Mac17,8; macOS 27.2.1; arm64)")});
    const auto resolution = ghostane::resolve_ane_quant_policy(
        ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kAuto, "embeddinggemma-2", kVersionA,
        records, raw_context());
    check(resolution.selection.decision == "selected" && resolution.selection.selected_profile == "w8a16" &&
              resolution.selection.device == kCurrentDevice &&
              resolution.selection.matching_records == 1,
          "record device containing the current chip identity matches and selects w8a16");
  }
  {
    const auto records = set_of({make_record("w4a16", "w4a16", "same-source-cpu-fp32-dequantized", 0.99998, 3.9,
                                             293.0, "Apple M4 Max (Mac15,12; macOS 27.2.1; arm64)")});
    const auto resolution = ghostane::resolve_ane_quant_policy(
        ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kAuto, "embeddinggemma-2", kVersionA,
        records, raw_context());
    check(resolution.selection.decision == "fallback-original" &&
              resolution.selection.reason == "no-matching-records" &&
              resolution.selection.total_records == 1 && resolution.selection.matching_records == 0 &&
              resolution.selection.unique_profiles == 0 && resolution.selection.rejected.empty() &&
              resolution.policy.requested_quant == "auto" && resolution.policy.effective_profile == "fp16" &&
              resolution.selection.device == kCurrentDevice &&
              has(resolution.selection.detail, kCurrentDevice),
          "faster record from another device is not borrowed; auto reports no-matching-records and falls back to fp16");
  }
  {
    auto other_fast = make_record("w4a16", "w4a16", "same-source-cpu-fp32-dequantized", 0.99998, 3.9, 900.0,
                                  "Apple M4 Max");
    auto current_ok = make_record("w8a16", "w8a16", "official-pytorch-fp32", 0.999654, 3.986, 274.077);
    const auto resolution = ghostane::resolve_ane_quant_policy(
        ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kAuto, "embeddinggemma-2", kVersionA,
        set_of({other_fast, current_ok}), raw_context());
    check(resolution.selection.decision == "selected" && resolution.selection.selected_profile == "w8a16" &&
              resolution.selection.total_records == 2 && resolution.selection.matching_records == 1 &&
              resolution.selection.unique_profiles == 1 && resolution.selection.rejected.empty(),
          "other-device record is filtered before grouping: it cannot poison or beat the current-device candidate");
    const std::string log = ghostane::format_quant_selection_log(resolution.selection);
    check(has(log, "device=Apple M5 Pro") && has(log, "selected_profile=w8a16") &&
              has(log, "input_version=" + kVersionA),
          "selection log includes the matched execution device, selected profile and input version");
  }
  {
    auto rec = make_record("w8a16", "w8a16", "official-pytorch-fp32", 0.999654, 3.986, 274.077);
    rec.input_version = std::string(64, 'b');
    const auto resolution = ghostane::resolve_ane_quant_policy(
        ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kAuto, "embeddinggemma-2", kVersionA,
        set_of({rec}), raw_context());
    check(resolution.selection.decision == "fallback-original" &&
              resolution.selection.reason == "no-matching-records" &&
              resolution.selection.matching_records == 0 &&
              resolution.policy.effective_profile == "fp16" && resolution.policy.requested_quant == "auto",
          "record from another read-only source version never qualifies this source and falls back to fp16");
  }
}

void test_accuracy_rejections_and_damage() {
  std::printf("\n[accuracy qualification, damaged records and fidelity fallback]\n");
  {
    const std::string probe_device = "Apple M5 Pro (unit synthetic probe)";
    std::vector<ghostane::QuantRecord> records = {
        make_record("fp16", "fp16", "official-pytorch-fp32", 0.9989, 4.2, 250.0, probe_device),
        make_record("w8a16", "w8a16", "official-pytorch-fp32", 0.9949, 4.0, 270.0, probe_device),
        make_record("w8a8", "w8a8", "official-pytorch-fp32", 0.9966, 4.0, 270.0, probe_device),
        make_record("w4a16", "w4a16", "same-source-cpu-fp32-dequantized", 0.9949, 3.9, 300.0, probe_device),
    };
    records[2].accuracy_finite = false;
    records[2].accuracy_l2_normalized = false;
    records[2].accuracy_per_bucket_dimension_checked = false;
    const auto resolution = ghostane::resolve_ane_quant_policy(
        ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kAuto, "embeddinggemma-2", kVersionA,
        set_of(records), raw_context());
    const auto *fp = find_rejection(resolution.selection, "fp16");
    const auto *w816 = find_rejection(resolution.selection, "w8a16");
    const auto *w88 = find_rejection(resolution.selection, "w8a8");
    const auto *w4 = find_rejection(resolution.selection, "w4a16");
    check(resolution.selection.decision == "fallback-original" &&
              resolution.selection.reason == "no-qualified-profiles" && resolution.selection.selected_profile.empty() &&
              resolution.selection.qualified_candidates.empty() && resolution.selection.rejected.size() == 4,
          "all four insufficiently accurate/damaged record groups are rejected and auto falls back to fidelity");
    check(fp && fp->reason == "accuracy-below-threshold" && has(fp->detail, "0.999") &&
              w816 && w816->reason == "accuracy-below-threshold" && has(w816->detail, "0.995") &&
              w88 && w88->reason == "accuracy-gates-failed" && has(w88->detail, "finite") &&
              has(w88->detail, "l2_normalized") && has(w88->detail, "per_bucket_dimension_checked") &&
              w4 && w4->reason == "accuracy-below-threshold" && has(w4->detail, "0.995"),
          "rejections name FP16 >=0.999, W8A16/W8A8 >=0.995, W4A16 same-source >=0.995 and false precision gates");
    check(resolution.policy.requested_quant == "auto" && resolution.policy.effective_profile == "fp16" &&
              resolution.policy.weight_precision == "fp16" && resolution.policy.weight_quantization == "none" &&
              resolution.policy.weight_conversion == "source-fp16-passthrough-no-requantization",
          "fallback policy is the safety fidelity fp16 baseline while requested_quant remains auto");
  }
  {
    std::vector<ghostane::QuantRecord> records = {
        make_record("fp16", "fp16", "official-pytorch-fp32", 0.9999, 4.2, 250.0),
        make_record("w8a16", "w8a16", "official-pytorch-fp32", 0.997, 0.0, 270.0),
        make_record("w8a8", "w8a8", "official-pytorch-fp32", 0.997, 4.0, 270.0),
    };
    records[0].has_accuracy = false;
    records[1].has_performance = false;
    records[2].p50_latency_ms = 0.0;
    const auto resolution = ghostane::resolve_ane_quant_policy(
        ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kAuto, "embeddinggemma-2", kVersionA,
        set_of(records), raw_context());
    check(resolution.selection.decision == "fallback-original" &&
              resolution.selection.reason == "no-qualified-profiles" &&
              find_rejection(resolution.selection, "fp16") &&
              find_rejection(resolution.selection, "fp16")->reason == "missing-accuracy" &&
              find_rejection(resolution.selection, "w8a16") &&
              find_rejection(resolution.selection, "w8a16")->reason == "missing-performance" &&
              find_rejection(resolution.selection, "w8a8") &&
              find_rejection(resolution.selection, "w8a8")->reason == "invalid-performance",
          "damaged/incomplete records (missing accuracy/performance or non-positive latency) are rejected, never guessed");
  }
  {
    auto wrong_ref = make_record("w4a16", "w4a16", "official-pytorch-fp32", 0.909289029189, 3.912, 293.390);
    const auto resolution = ghostane::resolve_ane_quant_policy(
        ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kAuto, "embeddinggemma-2", kVersionA,
        set_of({wrong_ref}), raw_context());
    const auto *rej = find_rejection(resolution.selection, "w4a16");
    check(resolution.selection.decision == "fallback-original" && rej &&
              rej->reason == "invalid-accuracy-reference" &&
              has(rej->detail, "same-source-cpu-fp32-dequantized"),
          "W4A16 record against an official reference is rejected even at high throughput");
  }
  {
    auto high = make_record("fp16", "fp16", "official-pytorch-fp32", 0.9990, 4.2, 265.0);
    auto low = make_record("w8a16", "w8a16", "official-pytorch-fp32", 0.9950, 3.9, 274.0);
    const auto resolution = ghostane::resolve_ane_quant_policy(
        ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kAuto, "embeddinggemma-2", kVersionA,
        set_of({high, low}), raw_context());
    check(resolution.selection.decision == "selected" && resolution.selection.selected_profile == "w8a16" &&
              resolution.selection.qualified_candidates.size() == 2,
          "inclusive exact thresholds (FP16 0.999, W8A16 0.995) qualify and faster measured w8a16 wins");
  }
}

void test_explicit_precedence() {
  std::printf("\n[explicit selection precedence over records]\n");
  const auto records = set_of(measured_four());
  struct Case {
    ghostane::AneQuantMode mode;
    const char *requested;
    const char *effective;
  };
  const std::vector<Case> cases = {
      {ghostane::AneQuantMode::kOriginal, "original", "fp16"},
      {ghostane::AneQuantMode::kFp16, "fp16", "fp16"},
      {ghostane::AneQuantMode::kW8A16, "w8a16", "w8a16"},
      {ghostane::AneQuantMode::kW8A8, "w8a8", "w8a8"},
      {ghostane::AneQuantMode::kW4A16, "w4a16", "w4a16"},
  };
  for (const Case &c : cases) {
    const auto resolution = ghostane::resolve_ane_quant_policy(
        ghostane::AneQuantBackend::kGemmaCoreMl, c.mode, "embeddinggemma-2", kVersionA, records, raw_context());
    const auto expected = ghostane::ane_quant_policy(ghostane::AneQuantBackend::kGemmaCoreMl, c.mode);
    check(resolution.selection.decision.empty() && resolution.selection.selected_profile.empty() &&
              resolution.policy.requested_quant == c.requested &&
              resolution.policy.effective_profile == c.effective &&
              resolution.policy.weight_conversion == expected.weight_conversion &&
              resolution.policy.weight_precision == expected.weight_precision &&
              resolution.policy.activation_precision == expected.activation_precision &&
              resolution.policy.weight_quantization == expected.weight_quantization,
          std::string("explicit --ane-quant ") + c.requested +
              " ignores faster records and keeps its own requested/effective policy");
  }
}

ghostane::ModelMetadata metadata_for(const ghostane::AneQuantResolution &resolution) {
  ghostane::ModelMetadata m;
  m.weight_source_files = {{"model.safetensors", std::string(64, 'a')}};
  m.weight_source_sha256 = ghostane::compute_weight_source_sha256(m.weight_source_files);
  m.requested_quant = resolution.policy.requested_quant;
  m.profile = resolution.policy.effective_profile;
  m.effective_profile = resolution.policy.effective_profile;
  m.source_dtype = "bf16-safetensors";
  m.weight_conversion = resolution.policy.weight_conversion;
  m.weight_precision = resolution.policy.weight_precision;
  m.activation_precision = resolution.policy.activation_precision;
  m.weight_quantization = resolution.policy.weight_quantization;
  m.activation_quantization = resolution.policy.activation_quantization;
  m.activation_scale_decomposition = resolution.policy.activation_scale_decomposition;
  m.weight_storage = resolution.policy.weight_storage;
  m.quant_selection = resolution.selection;
  return m;
}

class FakeT53cBackend final : public ghostane::EmbeddingBackend {
 public:
  explicit FakeT53cBackend(ghostane::ModelMetadata metadata) : metadata_(std::move(metadata)) {}
  const std::string &model_name() const override { return metadata_.model; }
  const ghostane::ModelMetadata &metadata() const override { return metadata_; }
  ghostane::EmbedResultKind embed_raw_text(const std::string &, ghostane::EmbeddingVector *out,
                                           std::string *) const override {
    out->values.assign(metadata_.default_dimensions, 0.0f);
    out->values[0] = 1.0f;
    out->token_count = 4;
    return ghostane::EmbedResultKind::kOk;
  }
  ghostane::ModelMetadata metadata_;
};

bool string_is(const ghostane::json::Value *value, const std::string &expected) {
  return value != nullptr && value->type == ghostane::json::Value::Type::String && value->string == expected;
}

void test_signature_cache_metadata_isolation() {
  std::printf("\n[auto low-bit signature, cache, metadata and HTTP isolation]\n");
  const auto auto_w4 = ghostane::resolve_ane_quant_policy(
      ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kAuto, "embeddinggemma-2", kVersionA,
      set_of(measured_four()), raw_context());
  const auto explicit_w4 = ghostane::resolve_ane_quant_policy(
      ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kW4A16, "embeddinggemma-2", kVersionA,
      set_of(measured_four()), raw_context());
  const auto auto_fp16 = ghostane::resolve_ane_quant_policy(
      ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kAuto, "embeddinggemma-2", kVersionA,
      set_of({}, false), raw_context());
  const auto explicit_original = ghostane::resolve_ane_quant_policy(
      ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kOriginal, "embeddinggemma-2", kVersionA,
      ghostane::QuantRecordSet{}, raw_context());
  const auto m_auto_w4 = metadata_for(auto_w4);
  const auto m_explicit_w4 = metadata_for(explicit_w4);
  const auto m_auto_fp16 = metadata_for(auto_fp16);
  const auto m_original = metadata_for(explicit_original);
  const std::string pre_auto_w4 = ghostane::index_signature_preimage(m_auto_w4, 768);
  const std::string pre_explicit_w4 = ghostane::index_signature_preimage(m_explicit_w4, 768);
  const std::string pre_auto_fp16 = ghostane::index_signature_preimage(m_auto_fp16, 768);
  const std::string pre_original = ghostane::index_signature_preimage(m_original, 768);
  check(has(pre_auto_w4, "|profile=w4a16|compute_units=cpuAndNeuralEngine|requested_quant=auto") &&
            has(pre_explicit_w4, "|profile=w4a16|compute_units=cpuAndNeuralEngine|requested_quant=w4a16") &&
            has(pre_auto_fp16, "|profile=fp16|compute_units=cpuAndNeuralEngine|requested_quant=auto") &&
            !has(pre_original, "|requested_quant="),
        "auto-selected w4a16 preimage names actual profile w4a16 and requested_quant=auto, distinct from explicit w4a16/fp16/original");
  bool all_dims_distinct = true;
  for (const std::size_t dim : {std::size_t{128}, std::size_t{256}, std::size_t{512}, std::size_t{768}}) {
    const std::string s_auto_w4 = ghostane::compute_index_signature(m_auto_w4, dim);
    const std::string s_explicit_w4 = ghostane::compute_index_signature(m_explicit_w4, dim);
    const std::string s_auto_fp16 = ghostane::compute_index_signature(m_auto_fp16, dim);
    const std::string s_original = ghostane::compute_index_signature(m_original, dim);
    if (s_auto_w4 == s_explicit_w4 || s_auto_w4 == s_auto_fp16 || s_auto_w4 == s_original ||
        s_explicit_w4 == s_original) all_dims_distinct = false;
  }
  check(all_dims_distinct, "IndexSignatures for auto w4a16 differ from explicit w4a16/auto fp16/original at every MRL dimension");

  ghostane::CoreMlSourceFingerprint source;
  source.sha256 = std::string(64, 'c');
  source.files = {{"model.safetensors", 4, std::string(64, 'd')}};
  ghostane::CoreMlCacheConfig base;
  base.os_version = "TestOS 1.0";
  auto with = [&](const char *profile, const char *requested) {
    ghostane::CoreMlCacheConfig c = base;
    c.profile = profile;
    c.requested_quant = requested;
    return c;
  };
  const auto k_auto_w4 = ghostane::compute_coreml_cache_key(source, with("w4a16", "auto"));
  const auto k_explicit_w4 = ghostane::compute_coreml_cache_key(source, with("w4a16", "w4a16"));
  const auto k_auto_fp16 = ghostane::compute_coreml_cache_key(source, with("fp16", "auto"));
  const auto k_original = ghostane::compute_coreml_cache_key(source, with("fp16", "original"));
  check(k_auto_w4.size() == 64 && k_explicit_w4.size() == 64 && k_auto_fp16.size() == 64 &&
            k_original.size() == 64 && k_auto_w4 != k_explicit_w4 && k_auto_w4 != k_auto_fp16 &&
            k_auto_w4 != k_original && k_explicit_w4 != k_original,
        "Core ML cache key separates auto-selected w4a16 from explicit w4a16, auto fp16 and original");

  std::string error;
  const auto props = ghostane::json::parse(ghostane::render_model_metadata_json(m_auto_w4), &error);
  check(props.has_value(), "auto w4a16 /props render is strict JSON: " + error);
  if (props.has_value()) {
    const auto *sel = props->find("quant_selection");
    check(string_is(props->find("requested_quant"), "auto") &&
              string_is(props->find("effective_profile"), "w4a16") &&
              string_is(props->find("profile"), "w4a16") &&
              string_is(props->find("weight_precision"), "int4-per-output-channel-symmetric") &&
              string_is(props->find("activation_precision"), "fp16") &&
              string_is(props->find("weight_quantization"),
                        "constexpr_blockwise_shift_scale-int4-symmetric-per-output-channel") &&
              props->find("weight_conversion") &&
              props->find("weight_conversion")->type == ghostane::json::Value::Type::String &&
              has(props->find("weight_conversion")->string, "constexpr_blockwise_shift_scale"),
          "/props reports requested_quant=auto with actual w4a16 profile and independent weight/activation fields");
    check(sel && sel->type == ghostane::json::Value::Type::Object &&
              string_is(sel->find("requested_quant"), "auto") &&
              string_is(sel->find("decision"), "selected") &&
              string_is(sel->find("reason"), "fastest-qualified-profile") &&
              string_is(sel->find("selected_profile"), "w4a16") &&
              string_is(sel->find("device"), kCurrentDevice) &&
              sel->find("qualified_candidates") && sel->find("qualified_candidates")->array.size() == 4 &&
              string_is(sel->find("qualified_candidates")->array[0].find("effective_profile"), "w4a16") &&
              sel->find("rejected") && sel->find("rejected")->array.empty(),
          "/props quant_selection reports selected w4a16, device, ranked qualified candidates and empty rejections");
  }
  const auto models = ghostane::json::parse(ghostane::render_model_list_json(m_auto_w4), &error);
  const ghostane::json::Value *entry = models ? models->find("data") : nullptr;
  check(models.has_value() && entry && entry->type == ghostane::json::Value::Type::Array &&
            entry->array.size() == 1 &&
            string_is(entry->array[0].find("requested_quant"), "auto") &&
            string_is(entry->array[0].find("effective_profile"), "w4a16") &&
            entry->array[0].find("quant_selection") &&
            string_is(entry->array[0].find("quant_selection")->find("selected_profile"), "w4a16"),
        "/v1/models data[0] carries the same auto w4a16 metadata and quant_selection");
  {
    FakeT53cBackend backend(m_auto_w4);
    ghostane::HttpRequest request;
    request.method = "POST";
    request.target = "/v1/embeddings";
    request.body = R"({"input":"hello"})";
    const auto response = ghostane::handle_embedding_request(request, &backend, ghostane::ReadinessState::kReady);
    const auto root = ghostane::json::parse(response->body, &error);
    check(response.has_value() && response->status == 200 && root.has_value() &&
              string_is(root->find("requested_quant"), "auto") &&
              string_is(root->find("effective_profile"), "w4a16") &&
              root->find("quant_selection") &&
              string_is(root->find("quant_selection")->find("selected_profile"), "w4a16") &&
              string_is(root->find("index_signature"), ghostane::compute_index_signature(m_auto_w4, 768)),
          "/v1/embeddings reports requested_quant=auto, actual w4a16, quant_selection and matching auto IndexSignature");
  }
  {
    const auto explicit_props = ghostane::json::parse(ghostane::render_model_metadata_json(m_explicit_w4), &error);
    check(explicit_props.has_value() && string_is(explicit_props->find("requested_quant"), "w4a16") &&
              string_is(explicit_props->find("effective_profile"), "w4a16") &&
              explicit_props->find("quant_selection") == nullptr,
          "explicit w4a16 metadata has no auto quant_selection report and stays requested_quant=w4a16");
  }
  {
    const std::string log = ghostane::format_quant_selection_log(auto_w4.selection);
    check(has(log, "decision=selected") && has(log, "reason=fastest-qualified-profile") &&
              has(log, "selected_profile=w4a16") && has(log, "device=Apple M5 Pro") &&
              has(log, "qualified_profiles=[w4a16{") && has(log, "input_version=" + kVersionA),
          "selection log reports selected w4a16, device, ranked profiles and input version");
  }
}

void test_replayable_fixtures() {
  std::printf("\n[replayable T53c record fixtures]\n");
  const std::string dir = GHOSTANE_T53C_RECORDS_DIR;
  auto load = [&](const std::string &name, ghostane::QuantRecordSet *set) {
    std::string error;
    const bool ok = ghostane::load_quant_records_file(dir + "/" + name, set, &error);
    check(ok && set->provided && !set->records.empty(), "fixture " + name + " loads as provided records: " + error);
    return ok;
  };
  const std::string replay_source_version =
      "6a18f9073dc9aa5d1cb4ed57a55d292bb14c252617761bd688b79fd89b680a80";
  auto resolve = [&](const ghostane::QuantRecordSet &set) {
    return ghostane::resolve_ane_quant_policy(ghostane::AneQuantBackend::kGemmaCoreMl,
                                              ghostane::AneQuantMode::kAuto, "embeddinggemma-2",
                                              replay_source_version, set, raw_context());
  };
  {
    ghostane::QuantRecordSet set;
    if (load("all-four-qualified.json", &set)) {
      const auto r = resolve(set);
      check(r.selection.decision == "selected" && r.selection.selected_profile == "w4a16" &&
                r.selection.unique_profiles == 4 && r.selection.qualified_candidates.size() == 4 &&
                r.selection.rejected.empty() && r.policy.requested_quant == "auto" &&
                r.policy.effective_profile == "w4a16" &&
                r.selection.qualified_candidates[0].throughput_vectors_per_second == 293.390 &&
                r.selection.qualified_candidates[1].effective_profile == "w8a16" &&
                r.selection.qualified_candidates[2].effective_profile == "fp16" &&
                r.selection.qualified_candidates[3].effective_profile == "w8a8",
            "replay all-four-qualified: four measured candidates rank w4a16 > w8a16 > fp16 > w8a8 and select w4a16");
    }
  }
  {
    ghostane::QuantRecordSet set;
    if (load("select-w8a16.json", &set)) {
      const auto r = resolve(set);
      const auto *w4 = find_rejection(r.selection, "w4a16");
      check(r.selection.decision == "selected" && r.selection.selected_profile == "w8a16" &&
                r.selection.qualified_candidates.size() == 3 && r.selection.rejected.size() == 1 &&
                w4 && w4->reason == "invalid-accuracy-reference" &&
                r.policy.effective_profile == "w8a16" && r.policy.weight_precision == "int8-per-output-channel-affine",
            "replay select-w8a16: wrong-reference w4a16 rejected; measured w8a16 274.077 > fp16 265.615 > w8a8 247.871 selects w8a16");
    }
  }
  {
    ghostane::QuantRecordSet set;
    if (load("select-w8a8.json", &set)) {
      const auto r = resolve(set);
      check(r.selection.decision == "selected" && r.selection.selected_profile == "w8a8" &&
                r.policy.requested_quant == "auto" && r.policy.effective_profile == "w8a8" &&
                r.policy.activation_precision == "int8-per-input-channel-affine" &&
                r.policy.activation_quantization == "quantize-dequantize-int8-symmetric-per-input-channel",
            "replay select-w8a8: sole measured qualified w8a8 record selects actual w8a8 with its activation policy");
    }
  }
  {
    ghostane::QuantRecordSet set;
    if (load("reject-accuracy-and-gates.json", &set)) {
      const auto r = resolve(set);
      check(r.selection.decision == "fallback-original" && r.selection.reason == "no-qualified-profiles" &&
                r.selection.qualified_candidates.empty() && r.selection.rejected.size() == 4 &&
                find_rejection(r.selection, "fp16")->reason == "accuracy-below-threshold" &&
                find_rejection(r.selection, "w8a16")->reason == "accuracy-below-threshold" &&
                find_rejection(r.selection, "w8a8")->reason == "accuracy-gates-failed" &&
                find_rejection(r.selection, "w4a16")->reason == "accuracy-below-threshold" &&
                r.policy.effective_profile == "fp16" && r.policy.requested_quant == "auto",
            "replay reject-accuracy-and-gates: all four rejected, fidelity fp16 baseline restored with requested_quant=auto");
    }
  }
  {
    ghostane::QuantRecordSet set;
    if (load("damaged-records.json", &set)) {
      const auto r = resolve(set);
      check(r.selection.decision == "fallback-original" && r.selection.reason == "no-qualified-profiles" &&
                r.selection.total_records == 3 && r.selection.unique_profiles == 3 &&
                find_rejection(r.selection, "fp16")->reason == "missing-accuracy" &&
                find_rejection(r.selection, "w8a16")->reason == "missing-performance" &&
                find_rejection(r.selection, "w8a8")->reason == "invalid-performance" &&
                r.policy.effective_profile == "fp16",
            "replay damaged-records: incomplete/zero-performance records are rejected and auto falls back to fp16");
    }
  }
  {
    ghostane::QuantRecordSet set;
    if (load("wrong-device.json", &set)) {
      const auto r = resolve(set);
      check(r.selection.decision == "fallback-original" && r.selection.reason == "no-matching-records" &&
                r.selection.total_records == 1 && r.selection.matching_records == 0 &&
                r.selection.rejected.empty() && r.policy.effective_profile == "fp16" &&
                r.policy.requested_quant == "auto",
            "replay wrong-device: Apple M4 Max record never qualifies current Apple M5 Pro and falls back to fp16");
    }
  }
  {
    ghostane::QuantRecordSet set;
    if (load("wrong-source.json", &set)) {
      const auto r = resolve(set);
      check(r.selection.decision == "fallback-original" && r.selection.reason == "no-matching-records" &&
                r.selection.matching_records == 0 && r.policy.effective_profile == "fp16",
            "replay wrong-source: other input_version records never qualify this source and fall back to fp16");
    }
  }
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_implemented_and_source_profiles();
  test_source_scoped_auto_policy();
  test_device_matching();
  test_accuracy_rejections_and_damage();
  test_explicit_precedence();
  test_signature_cache_metadata_isolation();
  test_replayable_fixtures();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
