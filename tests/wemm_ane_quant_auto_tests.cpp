// T53d unit tests for private ANE (WeMM) --ane-quant auto: implemented actual
// profiles, cross-backend/device/source/accuracy record filtering, policy and
// cache/IndexSignature isolation. Pure C++: no model weights or ANE runtime.

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include "ane_quant.h"
#include "cli.h"
#include "json.h"
#include "model_metadata.h"
#include "quant_selection.h"
#include "wemm_ane_cache.h"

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
const std::string kVersionB(64, 'b');
const std::string kDevice = "arm64/Mac17,8/Apple M5 Pro";
const std::string kOtherDevice = "arm64/other-model/Other Chip";

ghostane::QuantRecord wemm_record(const std::string &requested, const std::string &actual,
                                  const std::string &reference, double min_cosine,
                                  double p50_ms, double throughput,
                                  const std::string &input_version = kVersionA,
                                  const std::string &device = kDevice) {
  ghostane::QuantRecord r;
  r.backend = "wemm-private-ane";
  r.model = "wemm-embedding-omni-0.9b";
  r.input_version = input_version;
  r.requested_quant = requested;
  r.effective_profile = actual;
  r.device = device;
  r.has_accuracy = true;
  r.accuracy_reference = reference;
  r.accuracy_min_cosine = min_cosine;
  r.accuracy_finite = true;
  r.accuracy_l2_normalized = true;
  r.accuracy_per_bucket_dimension_checked = true;
  r.has_performance = true;
  r.p50_latency_ms = p50_ms;
  r.throughput_vectors_per_second = throughput;
  return r;
}

ghostane::QuantRecordSet set_of(std::vector<ghostane::QuantRecord> records, bool provided = true) {
  ghostane::QuantRecordSet set;
  set.provided = provided;
  set.source = provided ? "/tmp/t53d-records.json" : "";
  set.records = std::move(records);
  return set;
}

ghostane::QuantSelectionRequest wemm_request(const std::string &device = kDevice,
                                            std::vector<std::string> implemented = {}) {
  ghostane::QuantSelectionRequest req;
  req.backend = ghostane::AneQuantBackend::kWemmAnE;
  req.model = "wemm-embedding-omni-0.9b";
  req.input_version = kVersionA;
  req.device = device;
  if (implemented.empty()) implemented = ghostane::ane_quant_implemented_profiles(ghostane::AneQuantBackend::kWemmAnE);
  req.implemented_profiles = std::move(implemented);
  return req;
}

const ghostane::QuantRejection *find_rejection(const ghostane::QuantSelectionReport &r,
                                               const std::string &profile) {
  for (const auto &rej : r.rejected) {
    if (rej.effective_profile == profile) return &rej;
  }
  return nullptr;
}

bool string_is(const ghostane::json::Value *value, const std::string &expected) {
  return value != nullptr && value->type == ghostane::json::Value::Type::String && value->string == expected;
}

ghostane::ModelMetadata wemm_auto_metadata(const std::string &profile) {
  ghostane::ModelMetadata m;
  m.model = "wemm-embedding-omni-0.9b";
  m.normalization = "bf16_prefix";
  m.compute_units = "privateANE+CPU";
  m.default_dimensions = 1024;
  m.mrl_dimensions = {64, 128, 256, 512, 1024};
  m.weight_source_files = {{"config.json", std::string(64, '1')},
                           {"model.safetensors", std::string(64, '2')},
                           {"tokenizer.json", std::string(64, '3')}};
  m.weight_source_sha256 = ghostane::compute_weight_source_sha256(m.weight_source_files);
  m.requested_quant = "auto";
  m.source_dtype = ghostane::kWemmSourceDtype;
  m.effective_profile = profile;
  m.profile = profile;
  m.weight_precision = profile.find("w8") != std::string::npos ? "int8" : (profile.find("w4a16") != std::string::npos ? "int4" : "fp16");
  m.quant_selection.decision = "selected";
  m.quant_selection.reason = "fastest-qualified-profile";
  m.quant_selection.input_version = kVersionA;
  m.quant_selection.device = kDevice;
  m.quant_selection.selected_profile = profile;
  return m;
}

void test_implemented_profiles() {
  std::printf("\n[backend implemented auto profiles]\n");
  const auto &wemm = ghostane::ane_quant_implemented_profiles(ghostane::AneQuantBackend::kWemmAnE);
  const std::vector<std::string> expected = {
      ghostane::kWemmEffectiveProfile, ghostane::kWemmW8A16EffectiveProfile,
      ghostane::kWemmW8A8EffectiveProfile, ghostane::kWemmW4A16EffectiveProfile};
  check(wemm == expected, "WeMM auto implements all four measured actual profiles in declared order");
  check(wemm.size() == 4 && std::find(wemm.begin(), wemm.end(), "ane-w4a16+cpu-fp32") != wemm.end() &&
            std::find(wemm.begin(), wemm.end(), "w4a16") == wemm.end(),
        "WeMM implemented profiles are actual effective profile names, never request-mode aliases");
  const auto &gemma = ghostane::ane_quant_implemented_profiles(ghostane::AneQuantBackend::kGemmaCoreMl);
  check(gemma == std::vector<std::string>{"fp16", "w8a16", "w8a8", "w4a16"},
        "Core ML existing auto contract is untouched: Gemma implemented set stays {fp16}");
  const std::string help = ghostane::help_text();
  check(has(help, "ane-fp16+cpu-fp32") && has(help, "ane-w8a16+cpu-fp32") &&
            has(help, "ane-w8a8+cpu-fp32") && has(help, "ane-w4a16+cpu-fp32") &&
            has(help, "runtime device") && has(help, "requested_quant=auto"),
        "--help documents the four WeMM auto actual profiles, runtime device matching and auto cache isolation");
}

void test_wemm_selection_and_fallbacks() {
  std::printf("\n[WeMM record matching, qualification and fastest selection]\n");
  const auto fp16 = wemm_record("original", ghostane::kWemmEffectiveProfile, "official-pytorch-fp32", 0.9995, 10.0, 80.0);
  const auto w8a16 = wemm_record("w8a16", ghostane::kWemmW8A16EffectiveProfile, "official-pytorch-fp32", 0.996, 8.0, 110.0);
  const auto w8a8 = wemm_record("w8a8", ghostane::kWemmW8A8EffectiveProfile, "official-pytorch-bf16", 0.995, 7.0, 130.0);
  const auto w4a16 = wemm_record("w4a16", ghostane::kWemmW4A16EffectiveProfile, "same-source-cpu-fp32-dequantized", 0.9955, 6.0, 150.0);
  {
    const auto r = ghostane::select_quant_profile(wemm_request(), set_of({fp16, w8a16, w8a8, w4a16}));
    check(r.decision == "selected" && r.reason == "fastest-qualified-profile" &&
              r.selected_profile == ghostane::kWemmW4A16EffectiveProfile && r.device == kDevice &&
              r.records_provided && r.total_records == 4 && r.matching_records == 4 &&
              r.unique_profiles == 4 && r.qualified_candidates.size() == 4 && r.rejected.empty(),
          "all four qualified WeMM profiles are candidates and the fastest measured w4a16 is selected");
    check(r.qualified_candidates.size() == 4 &&
              r.qualified_candidates[0].effective_profile == ghostane::kWemmW4A16EffectiveProfile &&
              r.qualified_candidates[1].effective_profile == ghostane::kWemmW8A8EffectiveProfile &&
              r.qualified_candidates[2].effective_profile == ghostane::kWemmW8A16EffectiveProfile &&
              r.qualified_candidates[3].effective_profile == ghostane::kWemmEffectiveProfile,
          "qualified WeMM candidates are ordered by measured throughput (w4a16 > w8a8 > w8a16 > fp16)");
  }
  {
    // Same actual profile recorded under two request names is still one candidate.
    const auto fp16_alias = wemm_record("fp16", ghostane::kWemmEffectiveProfile, "official-pytorch-fp32", 0.9997, 9.0, 90.0);
    const auto r = ghostane::select_quant_profile(wemm_request(), set_of({fp16, fp16_alias, w4a16}));
    check(r.decision == "selected" && r.selected_profile == ghostane::kWemmW4A16EffectiveProfile &&
              r.unique_profiles == 2 && r.matching_records == 3 &&
              r.qualified_candidates.size() == 2 &&
              r.qualified_candidates[0].effective_profile == ghostane::kWemmW4A16EffectiveProfile &&
              r.qualified_candidates[0].throughput_vectors_per_second == 150.0 &&
              r.qualified_candidates[1].effective_profile == ghostane::kWemmEffectiveProfile &&
              r.qualified_candidates[1].record_count == 2 &&
              r.qualified_candidates[1].throughput_vectors_per_second == 80.0 &&
              r.qualified_candidates[1].p50_latency_ms == 10.0 &&
              r.qualified_candidates[1].request_names == (std::vector<std::string>{"fp16", "original"}),
          "WeMM actual profiles are deduplicated across request names with conservative worst metrics");
  }
  {
    const auto r = ghostane::select_quant_profile(wemm_request(), set_of({}, false));
    check(r.decision == "fallback-original" && r.reason == "no-records-source" && r.selected_profile.empty() &&
              r.device == kDevice && r.qualified_candidates.empty(),
          "missing records source falls back to fidelity with device reported");
    const auto empty = ghostane::select_quant_profile(wemm_request(), set_of({}));
    check(empty.decision == "fallback-original" && empty.reason == "no-records",
          "empty records array falls back to fidelity");
  }
  {
    auto wrong_backend = fp16; wrong_backend.backend = "gemma-coreml";
    const auto r = ghostane::select_quant_profile(wemm_request(), set_of({wrong_backend, w4a16}));
    check(r.decision == "selected" && r.selected_profile == ghostane::kWemmW4A16EffectiveProfile &&
              r.total_records == 2 && r.matching_records == 1 && r.unique_profiles == 1,
          "WeMM auto never borrows a qualified Core ML record");
  }
  {
    const auto other_device = wemm_record("original", ghostane::kWemmEffectiveProfile,
                                          "official-pytorch-fp32", 0.9995, 10.0, 80.0, kVersionA, kOtherDevice);
    const auto r = ghostane::select_quant_profile(wemm_request(), set_of({other_device}));
    check(r.decision == "fallback-original" && r.reason == "no-matching-records" &&
              r.matching_records == 0 && r.total_records == 1 && has(r.detail, "device=" + kDevice),
          "a record measured on another device does not match and falls back to fidelity");
    const auto wrong_version = ghostane::select_quant_profile(wemm_request(), set_of({wemm_record("w4a16", ghostane::kWemmW4A16EffectiveProfile, "same-source-cpu-fp32-dequantized", 0.999, 6.0, 150.0, kVersionB)}));
    check(wrong_version.decision == "fallback-original" && wrong_version.reason == "no-matching-records" &&
              wrong_version.matching_records == 0,
          "a record for another read-only source/input version does not match");
    auto wrong_model = w4a16; wrong_model.model = "wemm-embedding-3b";
    const auto r2 = ghostane::select_quant_profile(wemm_request(), set_of({wrong_model}));
    check(r2.decision == "fallback-original" && r2.reason == "no-matching-records",
          "a record for another WeMM model does not match");
  }
  {
    auto fp16_low = wemm_record("original", ghostane::kWemmEffectiveProfile, "official-pytorch-fp32", 0.9989, 10.0, 80.0);
    auto w8a16_low = wemm_record("w8a16", ghostane::kWemmW8A16EffectiveProfile, "official-pytorch-fp32", 0.9949, 8.0, 110.0);
    auto w8a8_wrong_ref = wemm_record("w8a8", ghostane::kWemmW8A8EffectiveProfile, "same-source-cpu-fp32-dequantized", 0.999, 7.0, 130.0);
    auto w4_low = wemm_record("w4a16", ghostane::kWemmW4A16EffectiveProfile, "same-source-cpu-fp32-dequantized", 0.9949, 6.0, 150.0);
    const auto r = ghostane::select_quant_profile(wemm_request(), set_of({fp16_low, w8a16_low, w8a8_wrong_ref, w4_low}));
    const auto *rfp = find_rejection(r, ghostane::kWemmEffectiveProfile);
    const auto *rw816 = find_rejection(r, ghostane::kWemmW8A16EffectiveProfile);
    const auto *rw88 = find_rejection(r, ghostane::kWemmW8A8EffectiveProfile);
    const auto *rw4 = find_rejection(r, ghostane::kWemmW4A16EffectiveProfile);
    check(r.decision == "fallback-original" && r.reason == "no-qualified-profiles" &&
              r.qualified_candidates.empty() && rfp && rfp->reason == "accuracy-below-threshold" &&
              rw816 && rw816->reason == "accuracy-below-threshold" && rw88 &&
              rw88->reason == "invalid-accuracy-reference" && rw4 && rw4->reason == "accuracy-below-threshold",
          "per-profile WeMM thresholds reject fp16<0.999, w8a16/w8a8<0.995, w4a16<0.995 and wrong references");
  }
  {
    auto gates = w8a16; gates.accuracy_finite = false; gates.accuracy_l2_normalized = false;
    auto missing_acc = w4a16; missing_acc.has_accuracy = false;
    auto missing_perf = w8a8; missing_perf.has_performance = false;
    auto bad_perf = fp16; bad_perf.p50_latency_ms = 0.0;
    const auto r = ghostane::select_quant_profile(wemm_request(), set_of({gates, missing_acc, missing_perf, bad_perf}));
    check(r.decision == "fallback-original" && r.reason == "no-qualified-profiles" &&
              find_rejection(r, ghostane::kWemmW8A16EffectiveProfile) &&
              find_rejection(r, ghostane::kWemmW8A16EffectiveProfile)->reason == "accuracy-gates-failed" &&
              find_rejection(r, ghostane::kWemmW4A16EffectiveProfile) &&
              find_rejection(r, ghostane::kWemmW4A16EffectiveProfile)->reason == "missing-accuracy" &&
              find_rejection(r, ghostane::kWemmW8A8EffectiveProfile) &&
              find_rejection(r, ghostane::kWemmW8A8EffectiveProfile)->reason == "missing-performance" &&
              find_rejection(r, ghostane::kWemmEffectiveProfile) &&
              find_rejection(r, ghostane::kWemmEffectiveProfile)->reason == "invalid-performance",
          "damaged/incomplete WeMM records are rejected and fall back to fidelity");
  }
  {
    auto unimplemented = w4a16;
    const auto r = ghostane::select_quant_profile(wemm_request(kDevice, {ghostane::kWemmEffectiveProfile}), set_of({unimplemented}));
    check(r.decision == "fallback-original" && r.reason == "no-implemented-profiles" &&
              find_rejection(r, ghostane::kWemmW4A16EffectiveProfile) &&
              find_rejection(r, ghostane::kWemmW4A16EffectiveProfile)->reason == "profile-not-implemented",
          "qualified but unimplemented recorded profile is excluded");
  }
}

void test_policy_resolution() {
  std::printf("\n[WeMM auto policy resolution and explicit priority]\n");
  const std::vector<std::pair<std::string, ghostane::AneQuantMode>> cases = {
      {ghostane::kWemmEffectiveProfile, ghostane::AneQuantMode::kFp16},
      {ghostane::kWemmW8A16EffectiveProfile, ghostane::AneQuantMode::kW8A16},
      {ghostane::kWemmW8A8EffectiveProfile, ghostane::AneQuantMode::kW8A8},
      {ghostane::kWemmW4A16EffectiveProfile, ghostane::AneQuantMode::kW4A16}};
  for (const auto &entry : cases) {
    ghostane::QuantRecord rec;
    if (entry.second == ghostane::AneQuantMode::kW4A16) {
      rec = wemm_record("w4a16", entry.first, "same-source-cpu-fp32-dequantized", 0.9955, 6.0, 150.0);
    } else {
      rec = wemm_record(ghostane::ane_quant_mode_name(entry.second), entry.first, "official-pytorch-fp32",
                        entry.second == ghostane::AneQuantMode::kFp16 ? 0.9995 : 0.996, 6.0, 150.0);
    }
    const auto resolution = ghostane::resolve_ane_quant_policy(
        ghostane::AneQuantBackend::kWemmAnE, ghostane::AneQuantMode::kAuto,
        "wemm-embedding-omni-0.9b", kVersionA, set_of({rec}), kDevice);
    const ghostane::AneQuantPolicy explicit_policy =
        ghostane::ane_quant_policy(ghostane::AneQuantBackend::kWemmAnE, entry.second);
    check(resolution.selection.decision == "selected" && resolution.selection.selected_profile == entry.first &&
              resolution.execution_mode == entry.second &&
              resolution.policy.requested_quant == "auto" &&
              resolution.policy.effective_profile == entry.first &&
              resolution.policy.source_dtype == explicit_policy.source_dtype &&
              resolution.policy.weight_conversion == explicit_policy.weight_conversion &&
              resolution.policy.weight_precision == explicit_policy.weight_precision &&
              resolution.policy.activation_precision == explicit_policy.activation_precision &&
              resolution.policy.weight_quantization == explicit_policy.weight_quantization &&
              resolution.policy.weight_storage == explicit_policy.weight_storage,
          "WeMM auto selected " + entry.first + " drives actual execution mode/policy fields while requested_quant stays auto");
  }
  {
    auto rec = wemm_record("w4a16", ghostane::kWemmW4A16EffectiveProfile, "same-source-cpu-fp32-dequantized", 0.999, 1.0, 9999.0);
    const auto resolution = ghostane::resolve_ane_quant_policy(
        ghostane::AneQuantBackend::kWemmAnE, ghostane::AneQuantMode::kAuto,
        "wemm-embedding-omni-0.9b", kVersionA, set_of({rec}), kOtherDevice);
    check(resolution.selection.decision == "fallback-original" &&
              resolution.selection.reason == "no-matching-records" &&
              resolution.execution_mode == ghostane::AneQuantMode::kOriginal &&
              resolution.policy.requested_quant == "auto" &&
              resolution.policy.effective_profile == ghostane::kWemmEffectiveProfile &&
              resolution.policy.weight_quantization == "none",
          "WeMM auto device mismatch falls back to fidelity ane-fp16+cpu-fp32 with requested_quant=auto");
    const auto log = ghostane::format_quant_selection_log(resolution.selection);
    check(has(log, "decision=fallback-original") && has(log, "reason=no-matching-records") &&
              has(log, "device=" + kOtherDevice),
          "WeMM selection log reports device on fallback");
  }
  {
    auto rec = wemm_record("w4a16", ghostane::kWemmW4A16EffectiveProfile, "same-source-cpu-fp32-dequantized", 0.999, 1.0, 9999.0);
    const auto resolution = ghostane::resolve_ane_quant_policy(
        ghostane::AneQuantBackend::kWemmAnE, ghostane::AneQuantMode::kW4A16,
        "wemm-embedding-omni-0.9b", kVersionA, set_of({rec}), kOtherDevice);
    check(resolution.policy.requested_quant == "w4a16" &&
              resolution.policy.effective_profile == ghostane::kWemmW4A16EffectiveProfile &&
              resolution.execution_mode == ghostane::AneQuantMode::kW4A16 &&
              resolution.selection.decision.empty(),
          "explicit WeMM w4a16 ignores records/device and keeps explicit selection priority");
  }
  {
    // Core ML contract unchanged: no device is supplied by Gemma and its
    // implemented profile set remains only fp16.
    auto rec = wemm_record("w4a16", ghostane::kWemmW4A16EffectiveProfile, "same-source-cpu-fp32-dequantized", 0.999, 1.0, 9999.0);
    const auto resolution = ghostane::resolve_ane_quant_policy(
        ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kAuto,
        "wemm-embedding-omni-0.9b", kVersionA, set_of({rec}));
    check(resolution.selection.decision == "fallback-original" &&
              resolution.selection.reason == "no-matching-records" &&
              resolution.policy.effective_profile == ghostane::kGemmaEffectiveProfile &&
              resolution.policy.requested_quant == "auto",
          "Core ML auto resolution still ignores WeMM backend records and stays fp16");
  }
}

void test_cache_isolation() {
  std::printf("\n[WeMM auto selected cache spec/key/index isolation]\n");
  using namespace ghostane;
  const std::string model = "/models/weMM";
  const std::string cache = "/cache/root";
  const std::string config(64, 'a');
  const std::string weights(64, 'b');
  const WemmAnECacheSpec auto_fp16 = wemm_ane_cache_spec(AneQuantMode::kOriginal, "auto");
  const WemmAnECacheSpec legacy_auto = wemm_ane_cache_spec(AneQuantMode::kAuto);
  check(auto_fp16.requested_quant == "auto" && auto_fp16.cache_root_name == "wemm-ane-fp16" &&
            auto_fp16.format_version == legacy_auto.format_version &&
            auto_fp16.manifest_profile == legacy_auto.manifest_profile &&
            auto_fp16.blob_extension == legacy_auto.blob_extension &&
            wemm_ane_index_identity(model, AneQuantMode::kOriginal, "bf16-safetensors", "auto") ==
                wemm_ane_index_identity(model, AneQuantMode::kAuto, "bf16-safetensors") &&
            wemm_ane_cache_key(auto_fp16, config, weights, 64, "bf16-safetensors") ==
                wemm_ane_cache_key(legacy_auto, config, weights, 64, "bf16-safetensors"),
        "WeMM auto fidelity fallback preserves the T32 requested_quant=auto fp16 namespace/index/key");
  std::vector<std::string> auto_keys, explicit_keys, auto_ids;
  const std::vector<AneQuantMode> modes = {AneQuantMode::kW8A16, AneQuantMode::kW8A8, AneQuantMode::kW4A16};
  for (const AneQuantMode mode : modes) {
    const WemmAnECacheSpec explicit_spec = wemm_ane_cache_spec(mode);
    const WemmAnECacheSpec auto_spec = wemm_ane_cache_spec(mode, "auto");
    check(auto_spec.mode == mode && auto_spec.requested_quant == "auto" &&
              explicit_spec.requested_quant == ane_quant_mode_name(mode) &&
              auto_spec.cache_root_name == explicit_spec.cache_root_name &&
              auto_spec.format_version == explicit_spec.format_version &&
              auto_spec.manifest_profile == explicit_spec.manifest_profile &&
              auto_spec.blob_extension == explicit_spec.blob_extension &&
              auto_spec.weight_precision == explicit_spec.weight_precision &&
              auto_spec.weight_storage == explicit_spec.weight_storage,
          std::string("auto selected ") + ane_quant_mode_name(mode) +
              " keeps real quantized cache format/root while tagging requested_quant=auto");
    const std::string auto_id = wemm_ane_index_identity(model, mode, "bf16-safetensors", "auto");
    const std::string explicit_id = wemm_ane_index_identity(model, mode, "bf16-safetensors");
    const std::string auto_key = wemm_ane_cache_key(auto_spec, config, weights, 64, "bf16-safetensors");
    const std::string explicit_key = wemm_ane_cache_key(explicit_spec, config, weights, 64, "bf16-safetensors");
    check(auto_id != explicit_id && has(auto_id, "requested_quant=auto") &&
              !has(explicit_id, "requested_quant=auto") &&
              wemm_ane_index_path(cache, model, mode, "bf16-safetensors", "auto") !=
                  wemm_ane_index_path(cache, model, mode, "bf16-safetensors") &&
              wemm_ane_cache_key(auto_spec, config, weights, 64, "bf16-safetensors") != explicit_key &&
              auto_key.size() == 64,
          std::string("auto selected ") + ane_quant_mode_name(mode) +
              " isolates cache key and index file from explicit mode under the same profile root");
    auto_keys.push_back(auto_key);
    explicit_keys.push_back(explicit_key);
    auto_ids.push_back(auto_id);
    if (mode == AneQuantMode::kW8A8) {
      check(auto_id.find("activation_calibration=" + auto_spec.activation_calibration_id) != std::string::npos &&
                auto_spec.activation_calibration_id == explicit_spec.activation_calibration_id,
            "auto selected W8A8 index identity still pins the embedded activation calibration id");
    }
  }
  check(std::unique(auto_keys.begin(), auto_keys.end()) == auto_keys.end() &&
            std::unique(auto_ids.begin(), auto_ids.end()) == auto_ids.end() &&
            auto_keys[0] != wemm_ane_cache_key(auto_fp16, config, weights, 64, "bf16-safetensors") &&
            auto_keys[1] != wemm_ane_cache_key(auto_fp16, config, weights, 64, "bf16-safetensors") &&
            auto_keys[2] != wemm_ane_cache_key(auto_fp16, config, weights, 64, "bf16-safetensors"),
        "each auto quantized profile has a distinct cache key/index identity from every other profile and auto fp16");
  bool throws_bad = false;
  try { (void)wemm_ane_cache_spec(AneQuantMode::kW4A16, "bogus"); } catch (const std::invalid_argument &) { throws_bad = true; }
  check(throws_bad, "unknown requested_quant override is rejected by cache spec helper");
}

void test_signature_and_report() {
  std::printf("\n[WeMM auto selected IndexSignature and quant_selection report]\n");
  const std::vector<std::string> profiles = {ghostane::kWemmEffectiveProfile,
                                             ghostane::kWemmW8A16EffectiveProfile,
                                             ghostane::kWemmW8A8EffectiveProfile,
                                             ghostane::kWemmW4A16EffectiveProfile};
  for (const std::string &profile : profiles) {
    const ghostane::ModelMetadata automatic = wemm_auto_metadata(profile);
    ghostane::ModelMetadata explicit_mode = automatic;
    explicit_mode.requested_quant = profile == ghostane::kWemmEffectiveProfile ? "original" : "w8a16";
    if (profile == ghostane::kWemmW8A8EffectiveProfile) explicit_mode.requested_quant = "w8a8";
    if (profile == ghostane::kWemmW4A16EffectiveProfile) explicit_mode.requested_quant = "w4a16";
    const std::string auto_preimage = ghostane::index_signature_preimage(automatic, 1024);
    check(has(auto_preimage, "|profile=" + profile) && has(auto_preimage, "|requested_quant=auto") &&
              auto_preimage.find("|profile=" + profile) < auto_preimage.find("|requested_quant=auto"),
          "auto selected " + profile + " signature preimage names actual profile and requested_quant=auto");
    bool all_differ = true;
    for (const std::size_t dim : {std::size_t{64}, std::size_t{128}, std::size_t{256}, std::size_t{512}, std::size_t{1024}}) {
      if (ghostane::compute_index_signature(automatic, dim) == ghostane::compute_index_signature(explicit_mode, dim)) all_differ = false;
    }
    check(all_differ, "auto selected " + profile + " IndexSignature differs from explicit mode at all five MRL dimensions");
  }
  std::vector<std::string> sigs;
  for (const std::string &profile : profiles) sigs.push_back(ghostane::compute_index_signature(wemm_auto_metadata(profile), 1024));
  check(std::unique(sigs.begin(), sigs.end()) == sigs.end(),
        "four auto selected WeMM profiles have distinct IndexSignatures at 1024d");
  std::string error;
  const auto root = ghostane::json::parse(ghostane::render_model_metadata_json(wemm_auto_metadata(ghostane::kWemmW4A16EffectiveProfile)), &error);
  const auto *sel = root ? root->find("quant_selection") : nullptr;
  check(root.has_value() && string_is(root->find("requested_quant"), "auto") &&
            string_is(root->find("effective_profile"), ghostane::kWemmW4A16EffectiveProfile) &&
            string_is(root->find("profile"), ghostane::kWemmW4A16EffectiveProfile) &&
            sel && string_is(sel->find("selected_profile"), ghostane::kWemmW4A16EffectiveProfile) &&
            string_is(sel->find("device"), kDevice),
        "WeMM auto /props reports requested_quant=auto, actual w4a16 profile, selected_profile and device");
  ghostane::ModelMetadata plain = wemm_auto_metadata(ghostane::kWemmEffectiveProfile);
  plain.quant_selection.device.clear();
  const auto plain_root = ghostane::json::parse(ghostane::render_model_metadata_json(plain), &error);
  check(plain_root.has_value() && plain_root->find("quant_selection") &&
            plain_root->find("quant_selection")->find("device") == nullptr,
        "quant_selection device is omitted when no device identity was requested (Core ML JSON unchanged)");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_implemented_profiles();
  test_wemm_selection_and_fallbacks();
  test_policy_resolution();
  test_cache_isolation();
  test_signature_and_report();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
