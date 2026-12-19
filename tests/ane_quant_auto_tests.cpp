// Unit tests for T32 --ane-quant auto: replayable measurement records, accuracy
// qualification, deduplication by actual profile, fidelity fallback, CLI and
// metadata/cache/IndexSignature isolation. No model weights or Core ML runtime.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "ane_quant.h"
#include "cli.h"
#include "coreml_cache.h"
#include "embedding_http.h"
#include "json.h"
#include "model_metadata.h"
#include "quant_selection.h"

namespace fs = std::filesystem;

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
const std::string kOtherVersion(64, 'c');

ghostane::QuantRecord make_record(const std::string &backend, const std::string &model,
                                  const std::string &input_version, const std::string &requested,
                                  const std::string &actual, const std::string &reference,
                                  double min_cosine, double p50_ms, double throughput) {
  ghostane::QuantRecord r;
  r.backend = backend;
  r.model = model;
  r.input_version = input_version;
  r.requested_quant = requested;
  r.effective_profile = actual;
  r.device = "test-device";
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

ghostane::QuantRecord gemma_record(const std::string &requested = "original",
                                   const std::string &actual = "fp16", double min_cos = 0.9999,
                                   double p50 = 4.1, double tput = 240.1) {
  return make_record("gemma-coreml", "embeddinggemma-2", kVersionA, requested, actual,
                     "official-pytorch-fp32", min_cos, p50, tput);
}

ghostane::QuantRecordSet set_of(std::vector<ghostane::QuantRecord> records, bool provided = true) {
  ghostane::QuantRecordSet set;
  set.provided = provided;
  set.source = provided ? "/tmp/test-quant-records.json" : "";
  set.records = std::move(records);
  return set;
}

ghostane::QuantSelectionRequest gemma_request(std::vector<std::string> implemented = {"fp16"}) {
  ghostane::QuantSelectionRequest req;
  req.backend = ghostane::AneQuantBackend::kGemmaCoreMl;
  req.model = "embeddinggemma-2";
  req.input_version = kVersionA;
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

std::string record_json(const std::string &backend = "gemma-coreml",
                        const std::string &model = "embeddinggemma-2",
                        const std::string &input_version = kVersionA,
                        const std::string &requested = "original",
                        const std::string &actual = "fp16",
                        const std::string &reference = "official-pytorch-fp32",
                        double min_cos = 0.9999, double p50 = 4.1, double tput = 240.1,
                        bool finite = true, bool l2 = true, bool buckets = true) {
  return "{\"backend\":\"" + backend + "\",\"model\":\"" + model +
         "\",\"input_version\":\"" + input_version + "\",\"requested_quant\":\"" + requested +
         "\",\"effective_profile\":\"" + actual + "\",\"device\":\"test-device\",\"accuracy\":{" +
         "\"min_cosine\":" + std::to_string(min_cos) + ",\"reference\":\"" + reference +
         "\",\"finite\":" + (finite ? "true" : "false") + ",\"l2_normalized\":" +
         (l2 ? "true" : "false") + ",\"per_bucket_dimension_checked\":" +
         (buckets ? "true" : "false") + "},\"performance\":{" +
         "\"p50_latency_ms\":" + std::to_string(p50) + ",\"throughput_vectors_per_second\":" +
         std::to_string(tput) + "}}";
}

std::string records_json(const std::vector<std::string> &records) {
  std::string out = "{\"format\":\"GhostAneEmbed|quant-selection-records-v1\",\"records\":[";
  for (std::size_t i = 0; i < records.size(); ++i) {
    if (i != 0) out += ",";
    out += records[i];
  }
  out += "]}";
  return out;
}

bool string_is(const ghostane::json::Value *value, const std::string &expected) {
  return value != nullptr && value->type == ghostane::json::Value::Type::String && value->string == expected;
}

void test_record_parsing() {
  std::printf("\n[replayable record parsing]\n");
  std::string error;
  ghostane::QuantRecordSet parsed;
  check(ghostane::parse_quant_records_json(records_json({record_json()}), &parsed, &error),
        "valid v1 record document parses: " + error);
  check(parsed.records.size() == 1 && parsed.records[0].backend == "gemma-coreml" &&
            parsed.records[0].requested_quant == "original" && parsed.records[0].effective_profile == "fp16" &&
            parsed.records[0].input_version == kVersionA && parsed.records[0].device == "test-device" &&
            parsed.records[0].has_accuracy && parsed.records[0].accuracy_min_cosine > 0.999 &&
            parsed.records[0].has_performance && parsed.records[0].p50_latency_ms > 4.0 &&
            parsed.records[0].throughput_vectors_per_second > 240.0,
        "record retains request provenance and actual-profile/accuracy/performance fields");
  check(!parsed.provided, "parse alone does not claim a CLI records source was provided");
  parsed = {};
  check(ghostane::parse_quant_records_json(records_json({}), &parsed, &error) && parsed.records.empty(),
        "empty records array is a valid zero-candidate document");
  {
    const std::string missing_perf =
        "{\"backend\":\"gemma-coreml\",\"model\":\"embeddinggemma-2\",\"input_version\":\"" + kVersionA +
        "\",\"effective_profile\":\"fp16\",\"device\":\"test-device\"}";
    check(ghostane::parse_quant_records_json(records_json({missing_perf}), &parsed, &error) &&
              parsed.records.size() == 1 && !parsed.records[0].has_accuracy && !parsed.records[0].has_performance,
          "record with no accuracy/performance blocks parses as missing data (not fabricated)");
  }
  {
    const std::string missing_acc_field =
        "{\"backend\":\"gemma-coreml\",\"model\":\"embeddinggemma-2\",\"input_version\":\"" + kVersionA +
        "\",\"effective_profile\":\"fp16\",\"device\":\"test-device\",\"accuracy\":{\"min_cosine\":0.9999}}";
    error.clear();
    check(!ghostane::parse_quant_records_json(records_json({missing_acc_field}), &parsed, &error) &&
              has(error, "accuracy"),
          "partial accuracy block is rejected with an accuracy diagnostic: " + error);
  }
  for (const char *bad : {"not json", "[]", "{\"format\":\"wrong\",\"records\":[]}",
                          "{\"format\":\"GhostAneEmbed|quant-selection-records-v1\",\"records\":{}}"}) {
    error.clear();
    check(!ghostane::parse_quant_records_json(bad, &parsed, &error) && !error.empty(),
          std::string("malformed record document is rejected: ") + bad);
  }
  {
    const std::string missing_actual =
        "{\"backend\":\"gemma-coreml\",\"model\":\"embeddinggemma-2\",\"input_version\":\"" + kVersionA +
        "\",\"device\":\"test-device\"}";
    error.clear();
    check(!ghostane::parse_quant_records_json(records_json({missing_actual}), &parsed, &error) &&
              has(error, "effective_profile"),
          "record without an actual effective_profile is rejected (never guessed from request name): " + error);
  }
  {
    const std::string missing_version =
        std::string("{\"backend\":\"gemma-coreml\",\"model\":\"embeddinggemma-2\",\"effective_profile\":\"fp16\",") +
        "\"device\":\"test-device\"}";
    error.clear();
    check(!ghostane::parse_quant_records_json(records_json({missing_version}), &parsed, &error) &&
              has(error, "input_version"),
          "record without input_version is rejected: " + error);
  }
  {
    const fs::path temp = fs::temp_directory_path() /
                          ("ghostane-t32-unit-" + std::to_string(static_cast<long long>(::getpid())) + ".json");
    { std::ofstream out(temp, std::ios::binary); out << records_json({record_json()}); }
    ghostane::QuantRecordSet loaded;
    error.clear();
    check(ghostane::load_quant_records_file(temp.string(), &loaded, &error) && loaded.provided &&
              loaded.source == temp.string() && loaded.records.size() == 1 &&
              loaded.records[0].effective_profile == "fp16",
          "file loader marks records as provided, records source path and parses entries: " + error);
    std::error_code ec;
    fs::remove(temp, ec);
    loaded = {}; error.clear();
    check(!ghostane::load_quant_records_file((temp.string() + ".missing"), &loaded, &error) &&
              has(error, "cannot read"),
          "missing records file is an explicit error, not silently treated as valid data: " + error);
  }
}

void test_zero_candidate_fallbacks() {
  std::printf("\n[zero qualified candidates -> fidelity fallback]\n");
  {
    const auto r = ghostane::select_quant_profile(gemma_request(), set_of({}, false));
    check(r.decision == "fallback-original" && r.reason == "no-records-source" && r.qualified_candidates.empty() &&
              r.selected_profile.empty() && r.records_provided == false && r.total_records == 0 &&
              r.input_version == kVersionA,
          "no records source falls back to original with reason no-records-source and reports input_version");
  }
  {
    const auto r = ghostane::select_quant_profile(gemma_request(), set_of({}));
    check(r.decision == "fallback-original" && r.reason == "no-records" && r.records_provided &&
              r.total_records == 0 && r.unique_profiles == 0,
          "provided empty records source falls back with reason no-records");
  }
  {
    auto rec = gemma_record();
    rec.backend = "wemm-private-ane";
    rec.model = "wemm-embedding-omni-0.9b";
    rec.effective_profile = "ane-fp16+cpu-fp32";
    const auto r = ghostane::select_quant_profile(gemma_request(), set_of({rec}));
    check(r.decision == "fallback-original" && r.reason == "no-matching-records" && r.total_records == 1 &&
              r.matching_records == 0 && r.unique_profiles == 0 && r.qualified_candidates.empty(),
          "records from another backend never qualify this backend (reason no-matching-records)");
  }
  {
    auto rec = gemma_record(); rec.model = "another-model";
    const auto r = ghostane::select_quant_profile(gemma_request(), set_of({rec}));
    check(r.decision == "fallback-original" && r.reason == "no-matching-records",
          "records from another model never qualify this model");
  }
  {
    auto rec = gemma_record(); rec.input_version = kOtherVersion;
    const auto r = ghostane::select_quant_profile(gemma_request(), set_of({rec}));
    check(r.decision == "fallback-original" && r.reason == "no-matching-records" && r.matching_records == 0,
          "records for another input version never qualify this weight source");
  }
  {
    auto rec = gemma_record(); rec.effective_profile = "w8a16";
    const auto r = ghostane::select_quant_profile(gemma_request({"fp16"}), set_of({rec}));
    const auto *rej = find_rejection(r, "w8a16");
    check(r.decision == "fallback-original" && r.reason == "no-implemented-profiles" && rej &&
              rej->reason == "profile-not-implemented" && r.qualified_candidates.empty() &&
              r.matching_records == 1 && r.unique_profiles == 1,
          "accuracy-qualified low-precision profile not implemented in this build falls back to original");
  }
  {
    auto failing = gemma_record(); failing.accuracy_min_cosine = 0.998;
    auto unimplemented = gemma_record(); unimplemented.effective_profile = "w8a16";
    const auto r = ghostane::select_quant_profile(gemma_request({"fp16"}), set_of({failing, unimplemented}));
    check(r.decision == "fallback-original" && r.reason == "no-qualified-profiles" &&
              find_rejection(r, "fp16") && find_rejection(r, "w8a16") &&
              find_rejection(r, "fp16")->reason == "accuracy-below-threshold" && r.unique_profiles == 2,
          "all matching profiles rejected (accuracy + not implemented) falls back with no-qualified-profiles");
  }
}

void test_one_and_duplicate_candidates() {
  std::printf("\n[one qualified candidate and actual-profile deduplication]\n");
  {
    const auto r = ghostane::select_quant_profile(gemma_request(), set_of({gemma_record()}));
    check(r.decision == "selected" && r.reason == "fastest-qualified-profile" && r.selected_profile == "fp16" &&
              r.qualified_candidates.size() == 1 && r.qualified_candidates[0].effective_profile == "fp16" &&
              r.qualified_candidates[0].record_count == 1 && r.matching_records == 1 && r.unique_profiles == 1 &&
              r.rejected.empty(),
          "one accuracy-qualified implemented candidate is selected as fastest-qualified-profile");
    check(r.qualified_candidates[0].p50_latency_ms == 4.1 &&
              r.qualified_candidates[0].throughput_vectors_per_second == 240.1 &&
              r.qualified_candidates[0].request_names == std::vector<std::string>{"original"},
          "candidate report carries measured performance and request provenance");
  }
  {
    auto orig = gemma_record("original", "fp16", 0.9999, 4.0, 250.0);
    auto fp16 = gemma_record("fp16", "fp16", 0.99995, 5.0, 200.0);
    const auto r = ghostane::select_quant_profile(gemma_request(), set_of({orig, fp16}));
    check(r.decision == "selected" && r.unique_profiles == 1 && r.matching_records == 2 &&
              r.qualified_candidates.size() == 1 && r.rejected.empty(),
          "original and fp16 records for the same actual fp16 profile count as ONE actual candidate");
    const auto &c = r.qualified_candidates[0];
    check(c.effective_profile == "fp16" && c.record_count == 2 &&
              c.request_names == std::vector<std::string>{"fp16", "original"},
          "deduplicated candidate retains both request names only as provenance");
    check(c.p50_latency_ms == 5.0 && c.throughput_vectors_per_second == 200.0,
          "same-actual-profile duplicates use conservative worst measured latency/throughput (no optimistic double count)");
  }
  {
    auto orig = gemma_record("original", "fp16", 0.9999);
    auto fp16 = gemma_record("fp16", "fp16", 0.998);
    const auto r = ghostane::select_quant_profile(gemma_request(), set_of({orig, fp16}));
    const auto *rej = find_rejection(r, "fp16");
    check(r.decision == "fallback-original" && r.unique_profiles == 1 && rej &&
              rej->reason == "accuracy-below-threshold" && r.qualified_candidates.empty(),
          "any accuracy-failing record for an actual profile rejects that whole actual profile");
  }
}

void test_multiple_candidates_and_accuracy_rejections() {
  std::printf("\n[multiple qualified candidates and accuracy rejection]\n");
  {
    const std::vector<std::string> all = {"fp16", "w8a16", "w8a8", "w4a16"};
    auto fp16 = gemma_record("original", "fp16", 0.9999, 4.0, 250.0);
    auto w8a16 = gemma_record("w8a16", "w8a16", 0.996, 3.0, 320.0);
    auto w8a8 = gemma_record("w8a8", "w8a8", 0.995, 2.0, 410.0);
    auto w4a16 = make_record("gemma-coreml", "embeddinggemma-2", kVersionA, "w4a16", "w4a16",
                             "same-source-cpu-fp32-dequantized", 0.9955, 1.0, 540.0);
    const auto r = ghostane::select_quant_profile(gemma_request(all), set_of({fp16, w8a16, w8a8, w4a16}));
    check(r.decision == "selected" && r.selected_profile == "w4a16" &&
              r.qualified_candidates.size() == 4 && r.rejected.empty() && r.unique_profiles == 4 &&
              r.qualified_candidates[0].effective_profile == "w4a16" &&
              r.qualified_candidates[3].effective_profile == "fp16",
          "multiple qualified profiles rank by highest measured throughput; all four actual profiles remain distinct");
  }
  {
    const std::vector<std::string> all = {"fp16", "w8a16"};
    auto slow = gemma_record("original", "fp16", 0.9999, 6.0, 200.0);
    auto fast = gemma_record("w8a16", "w8a16", 0.996, 3.0, 350.0);
    const auto r = ghostane::select_quant_profile(gemma_request(all), set_of({slow, fast}));
    check(r.decision == "selected" && r.selected_profile == "w8a16" && r.qualified_candidates.size() == 2,
          "with two implemented qualified candidates the faster measured actual profile wins");
  }
  {
    auto high_bad = gemma_record("bf16", "bf16", 0.9989, 1.0, 900.0);
    auto w8_bad = gemma_record("w8a8", "w8a8", 0.9949, 1.2, 850.0);
    auto good = gemma_record("original", "fp16", 0.9995, 5.0, 210.0);
    const std::vector<std::string> all = {"fp16", "bf16", "w8a8"};
    const auto r = ghostane::select_quant_profile(gemma_request(all), set_of({high_bad, w8_bad, good}));
    const auto *r_high = find_rejection(r, "bf16");
    const auto *r_w8 = find_rejection(r, "w8a8");
    check(r.decision == "selected" && r.selected_profile == "fp16" && r.qualified_candidates.size() == 1 &&
              r.rejected.size() == 2,
          "accuracy-failing candidates are removed even when listed fastest; only the qualified profile is selected");
    check(r_high && r_high->reason == "accuracy-below-threshold" && r_w8 &&
              r_w8->reason == "accuracy-below-threshold" &&
              has(r_high->detail, "0.999") && has(r_w8->detail, "0.995"),
          "rejection details name the applicable common thresholds 0.999 (FP16) and 0.995 (W8A8)");
  }
  {
    auto high = gemma_record("fp16", "fp16", 0.999, 10.0, 100.0);
    auto w8a16 = gemma_record("w8a16", "w8a16", 0.995, 5.0, 200.0);
    const std::vector<std::string> impl = {"fp16", "w8a16"};
    const auto r = ghostane::select_quant_profile(gemma_request(impl), set_of({high, w8a16}));
    check(r.decision == "selected" && r.selected_profile == "w8a16" &&
              r.qualified_candidates[0].effective_profile == "w8a16" &&
              r.qualified_candidates[1].effective_profile == "fp16",
          "exact threshold values pass (0.999 FP16 and 0.995 W8A16 inclusive) and ranking is independent of threshold margin");
  }
  {
    auto a = gemma_record("original", "fp16", 0.9999, 5.0, 250.0);
    auto b = gemma_record("w8a16", "w8a16", 0.996, 4.0, 250.0);
    const std::vector<std::string> impl = {"fp16", "w8a16"};
    const auto r = ghostane::select_quant_profile(gemma_request(impl), set_of({b, a}));
    check(r.decision == "selected" && r.selected_profile == "w8a16" &&
              r.qualified_candidates[0].effective_profile == "w8a16",
          "equal throughput tie-breaks by lower measured p50 latency");
    auto c = gemma_record("w8a16", "w8a16", 0.996, 4.0, 250.0);
    auto d = gemma_record("original", "fp16", 0.9999, 4.0, 250.0);
    const auto r2 = ghostane::select_quant_profile(gemma_request(impl), set_of({c, d}));
    check(r2.decision == "selected" && r2.selected_profile == "fp16" &&
              r2.qualified_candidates[0].effective_profile == "fp16",
          "full performance tie-break is deterministic by effective_profile lexicographic order");
  }
}

void test_accuracy_gates_and_references() {
  std::printf("\n[accuracy gates, references and missing data]\n");
  {
    auto rec = gemma_record(); rec.accuracy_per_bucket_dimension_checked = false;
    const auto r = ghostane::select_quant_profile(gemma_request(), set_of({rec}));
    check(r.decision == "fallback-original" && find_rejection(r, "fp16") &&
              find_rejection(r, "fp16")->reason == "accuracy-gates-failed" &&
              has(find_rejection(r, "fp16")->detail, "per_bucket_dimension_checked"),
          "a false per-bucket/dimension gate rejects the candidate");
  }
  {
    auto rec = gemma_record(); rec.accuracy_finite = false;
    const auto r = ghostane::select_quant_profile(gemma_request(), set_of({rec}));
    check(find_rejection(r, "fp16") && find_rejection(r, "fp16")->reason == "accuracy-gates-failed" &&
              has(find_rejection(r, "fp16")->detail, "finite"),
          "a false finite gate rejects the candidate");
  }
  {
    auto rec = gemma_record(); rec.accuracy_l2_normalized = false;
    const auto r = ghostane::select_quant_profile(gemma_request(), set_of({rec}));
    check(find_rejection(r, "fp16") && find_rejection(r, "fp16")->reason == "accuracy-gates-failed" &&
              has(find_rejection(r, "fp16")->detail, "l2_normalized"),
          "a false L2-normalization gate rejects the candidate");
  }
  {
    auto rec = gemma_record(); rec.has_accuracy = false;
    const auto r = ghostane::select_quant_profile(gemma_request(), set_of({rec}));
    check(r.decision == "fallback-original" && find_rejection(r, "fp16") &&
              find_rejection(r, "fp16")->reason == "missing-accuracy",
          "record without accuracy measurements is rejected (no accuracy claim without data)");
  }
  {
    auto rec = gemma_record(); rec.has_performance = false;
    const auto r = ghostane::select_quant_profile(gemma_request(), set_of({rec}));
    check(r.decision == "fallback-original" && find_rejection(r, "fp16") &&
              find_rejection(r, "fp16")->reason == "missing-performance",
          "record without measured performance is rejected (reason missing-performance)");
  }
  {
    auto rec = gemma_record(); rec.p50_latency_ms = 0.0;
    const auto r = ghostane::select_quant_profile(gemma_request(), set_of({rec}));
    check(find_rejection(r, "fp16") && find_rejection(r, "fp16")->reason == "invalid-performance",
          "non-positive measured latency is invalid performance, never proof of speed");
  }
  {
    auto rec = gemma_record(); rec.throughput_vectors_per_second = -1.0;
    const auto r = ghostane::select_quant_profile(gemma_request(), set_of({rec}));
    check(find_rejection(r, "fp16") && find_rejection(r, "fp16")->reason == "invalid-performance",
          "non-positive measured throughput is invalid performance");
  }
  {
    auto rec = gemma_record(); rec.accuracy_reference = "untrusted-vibes";
    const auto r = ghostane::select_quant_profile(gemma_request(), set_of({rec}));
    check(find_rejection(r, "fp16") && find_rejection(r, "fp16")->reason == "invalid-accuracy-reference",
          "unknown accuracy reference kind is rejected");
  }
  {
    auto rec = make_record("gemma-coreml", "embeddinggemma-2", kVersionA, "w4a16", "w4a16",
                           "official-pytorch-fp32", 0.9999, 1.0, 500.0);
    const auto r = ghostane::select_quant_profile(gemma_request({"w4a16"}), set_of({rec}));
    check(find_rejection(r, "w4a16") && find_rejection(r, "w4a16")->reason == "invalid-accuracy-reference" &&
              has(find_rejection(r, "w4a16")->detail, "same-source-cpu-fp32-dequantized"),
          "W4A16 requires the same-source CPU FP32 dequantized reference, not an official FP32 claim");
  }
  {
    auto rec = make_record("gemma-coreml", "embeddinggemma-2", kVersionA, "w4a16", "w4a16",
                           "same-source-cpu-fp32-dequantized", 0.996, 1.0, 500.0);
    const auto r = ghostane::select_quant_profile(gemma_request({"w4a16"}), set_of({rec}));
    check(r.decision == "selected" && r.selected_profile == "w4a16",
          "W4A16 with same-source dequantized reference >= 0.995 passes");
  }
  {
    auto rec = make_record("gemma-coreml", "embeddinggemma-2", kVersionA, "w4a16", "w4a16",
                           "same-source-cpu-fp32-dequantized", 0.994, 1.0, 500.0);
    const auto r = ghostane::select_quant_profile(gemma_request({"w4a16"}), set_of({rec}));
    check(find_rejection(r, "w4a16") && find_rejection(r, "w4a16")->reason == "accuracy-below-threshold",
          "W4A16 below 0.995 dequantized cosine is rejected");
  }
  {
    auto rec = make_record("gemma-coreml", "embeddinggemma-2", kVersionA, "w8a16", "w8a16",
                           "same-source-cpu-fp32-dequantized", 0.9999, 1.0, 500.0);
    const auto r = ghostane::select_quant_profile(gemma_request({"w8a16"}), set_of({rec}));
    check(find_rejection(r, "w8a16") && find_rejection(r, "w8a16")->reason == "invalid-accuracy-reference",
          "W8A16 requires an official PyTorch reference, not the dequantized reference");
  }
  {
    auto rec = make_record("gemma-coreml", "embeddinggemma-2", kVersionA, "original", "fp16",
                           "same-source-cpu-fp32-dequantized", 0.9955, 4.0, 250.0);
    const auto r = ghostane::select_quant_profile(gemma_request(), set_of({rec}));
    check(r.decision == "selected" && r.selected_profile == "fp16",
          "already-quantized source FP16 against same-source dequantized reference >= 0.995 passes");
  }
  {
    auto rec = make_record("gemma-coreml", "embeddinggemma-2", kVersionA, "original", "fp16",
                           "same-source-cpu-fp32-dequantized", 0.9949, 4.0, 250.0);
    const auto r = ghostane::select_quant_profile(gemma_request(), set_of({rec}));
    check(find_rejection(r, "fp16") && find_rejection(r, "fp16")->reason == "accuracy-below-threshold" &&
              has(find_rejection(r, "fp16")->detail, "0.995"),
          "dequantized-reference FP16 below 0.995 is rejected");
  }
  {
    auto rec = gemma_record("original", "mystery-format", 0.9999);
    const auto r = ghostane::select_quant_profile(gemma_request({"mystery-format"}), set_of({rec}));
    check(find_rejection(r, "mystery-format") &&
              find_rejection(r, "mystery-format")->reason == "unsupported-profile-class",
          "unknown actual profile class cannot be accuracy-qualified");
  }
  {
    auto rec = gemma_record("original", "fp16", 0.9995); rec.accuracy_reference = "official-pytorch-bf16";
    const auto r = ghostane::select_quant_profile(gemma_request(), set_of({rec}));
    check(r.decision == "selected" && r.selected_profile == "fp16",
          "official BF16 reference is accepted for Gemma high-precision FP16");
  }
}

void test_policy_resolution_and_explicit_priority() {
  std::printf("\n[policy resolution and explicit-mode priority]\n");
  {
    auto rec = gemma_record("original", "fp16", 0.9999, 1.0, 9999.0);
    const auto resolution = ghostane::resolve_ane_quant_policy(
        ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kOriginal,
        "embeddinggemma-2", kVersionA, set_of({rec}));
    check(resolution.policy.requested_quant == "original" &&
              resolution.policy.effective_profile == "fp16" && resolution.selection.decision.empty(),
          "explicit original ignores records and stays requested_quant=original (explicit selection priority)");
  }
  {
    auto fast = gemma_record("w8a8", "w8a8", 0.999, 1.0, 9999.0);
    const auto resolution = ghostane::resolve_ane_quant_policy(
        ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kFp16,
        "embeddinggemma-2", kVersionA, set_of({fast}));
    check(resolution.policy.requested_quant == "fp16" &&
              resolution.policy.effective_profile == "fp16" && resolution.selection.decision.empty(),
          "explicit fp16 ignores records even when a different recorded profile looks faster");
  }
  {
    const auto resolution = ghostane::resolve_ane_quant_policy(
        ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kAuto,
        "embeddinggemma-2", kVersionA, set_of({}, false));
    check(resolution.policy.requested_quant == "auto" && resolution.policy.effective_profile == "fp16" &&
              resolution.policy.source_dtype == ghostane::kGemmaSourceDtype &&
              resolution.selection.decision == "fallback-original" &&
              resolution.selection.reason == "no-records-source",
          "auto without records falls back to original fidelity policy reported as requested_quant=auto, effective_profile=fp16");
  }
  {
    const auto resolution = ghostane::resolve_ane_quant_policy(
        ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kAuto,
        "embeddinggemma-2", kVersionA, set_of({gemma_record()}));
    check(resolution.policy.requested_quant == "auto" && resolution.policy.effective_profile == "fp16" &&
              resolution.selection.decision == "selected" &&
              resolution.selection.reason == "fastest-qualified-profile" &&
              resolution.selection.selected_profile == "fp16" &&
              resolution.selection.input_version == kVersionA,
          "auto with a verified record selects the recorded actual fp16 profile while requested_quant stays auto");
  }
  {
    auto rec = gemma_record("w8a16", "w8a16", 0.999, 1.0, 9999.0);
    const auto resolution = ghostane::resolve_ane_quant_policy(
        ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kAuto,
        "embeddinggemma-2", kVersionA, set_of({rec}));
    check(resolution.policy.requested_quant == "auto" && resolution.policy.effective_profile == "w8a16" &&
              resolution.policy.weight_precision == "int8-per-output-channel-affine" &&
              resolution.policy.activation_precision == "fp16" &&
              resolution.selection.decision == "selected" &&
              resolution.selection.selected_profile == "w8a16" &&
              resolution.selection.reason == "fastest-qualified-profile",
          "T53c: auto selects the recorded qualified Core ML w8a16 profile with requested_quant=auto and its real policy");
  }
  {
    auto rec = make_record("wemm-private-ane", "wemm-embedding-omni-0.9b", kVersionA, "original",
                           "ane-fp16+cpu-fp32", "official-pytorch-fp32", 0.9998, 20.0, 20.0);
    const auto resolution = ghostane::resolve_ane_quant_policy(
        ghostane::AneQuantBackend::kWemmAnE, ghostane::AneQuantMode::kAuto,
        "wemm-embedding-omni-0.9b", kVersionA, set_of({rec}));
    check(resolution.policy.requested_quant == "auto" &&
              resolution.policy.effective_profile == "ane-fp16+cpu-fp32" &&
              resolution.policy.source_dtype == "bf16-safetensors" &&
              resolution.selection.decision == "selected",
          "WeMM auto resolves its own backend baseline profile from a WeMM record reported as ane-fp16+cpu-fp32");
    const auto cross = ghostane::resolve_ane_quant_policy(
        ghostane::AneQuantBackend::kWemmAnE, ghostane::AneQuantMode::kAuto,
        "wemm-embedding-omni-0.9b", kVersionA, set_of({gemma_record()}));
    check(cross.policy.requested_quant == "auto" && cross.selection.decision == "fallback-original" &&
              cross.selection.reason == "no-matching-records",
          "WeMM auto never borrows performance/accuracy records from Gemma backend");
  }
  {
    const auto log = ghostane::format_quant_selection_log(
        ghostane::resolve_ane_quant_policy(ghostane::AneQuantBackend::kGemmaCoreMl,
                                           ghostane::AneQuantMode::kAuto, "embeddinggemma-2",
                                           kVersionA, set_of({}, false)).selection);
    check(has(log, "decision=fallback-original") && has(log, "reason=no-records-source") &&
              has(log, "input_version=" + kVersionA) && has(log, "selected_profile=none"),
          "selection log summary reports decision, reason, input_version and no selected profile");
  }
}

void test_cli_auto_and_records() {
  std::printf("\n[CLI --ane-quant auto and --ane-quant-records]\n");
  {
    const auto parsed = ghostane::parse_cli({"--ane-quant", "auto", "--ane-quant-records", "/tmp/records.json"});
    check(parsed.ok() && parsed.options.ane_quant == ghostane::AneQuantMode::kAuto &&
              parsed.options.ane_quant_explicit && parsed.options.ane_quant_records == "/tmp/records.json" &&
              parsed.options.ane_quant_records_explicit,
          "--ane-quant auto with --ane-quant-records <path> parses and records the source path");
  }
  {
    const auto parsed = ghostane::parse_cli({"--ane-quant", "original", "--ane-quant-records", "/tmp/records.json"});
    check(parsed.ok() && parsed.options.ane_quant == ghostane::AneQuantMode::kOriginal,
          "records option alongside explicit original is accepted (records ignored; explicit selection precedence)");
  }
  {
    const auto parsed = ghostane::parse_cli({"--ane-quant-records"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "--ane-quant-records") &&
              has(parsed.error, "requires a value"),
          "--ane-quant-records without value exits 2");
  }
  {
    const auto parsed = ghostane::parse_cli({"--ane-quant-records", ""});
    check(!parsed.ok() && parsed.error_exit_code == 2, "--ane-quant-records with empty value exits 2");
  }
  {
    const auto parsed = ghostane::parse_cli({"--ane-quant", "auto", "--ane-quant-records", "a", "--ane-quant-records", "b"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "more than once"),
          "duplicate --ane-quant-records is a usage error");
  }
  {
    const auto parsed = ghostane::parse_cli({"--ane-quant", "auto", "--ane-quant-records", "a", "--self-check", "-m", "m"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "only valid in serving mode"),
          "--ane-quant-records is serving-only");
  }
  {
    const auto parsed = ghostane::parse_cli({"--ane-quant", "auto"});
    check(parsed.ok() && parsed.options.ane_quant == ghostane::AneQuantMode::kAuto && !parsed.options.ane_quant_records_explicit,
          "--ane-quant auto alone is valid and uses no records source");
  }
  {
    const auto parsed = ghostane::parse_cli({"--ane-quant", "w8a8"});
    check(parsed.ok() && parsed.options.ane_quant == ghostane::AneQuantMode::kW8A8,
          "--ane-quant w8a8 is accepted as an explicit WeMM private ANE mode");
  }
  for (const char *value : {"w4a16"}) {
    const auto parsed = ghostane::parse_cli({"--ane-quant", value});
    check(parsed.ok() && parsed.options.ane_quant_explicit,
          std::string("--ane-quant ") + value + " is accepted by CLI parsing");
  }
  if (false) for (const char *value : {"__none__"}) {
    const auto parsed = ghostane::parse_cli({"--ane-quant", value});
    check(!parsed.ok() && parsed.error_exit_code == 1 && has(parsed.error, std::string("'") + value + "'") &&
              has(parsed.error, "original") && has(parsed.error, "fp16") && has(parsed.error, "auto") &&
              has(parsed.error, "w4a16") && has(parsed.error, "reserved but unsupported"),
          std::string("--ane-quant ") + value + " remains reserved/unsupported with exit 1 naming implemented modes");
  }
  {
    const auto parsed = ghostane::parse_cli({"--ane-quant", "w4a16"});
    check(parsed.ok() && parsed.options.ane_quant == ghostane::AneQuantMode::kW4A16 && parsed.options.ane_quant_explicit,
          "--ane-quant w4a16 is accepted by CLI parsing for explicit WeMM private-ANE validation");
  }
  {
    const std::string help = ghostane::help_text();
    for (const char *needle : {"--ane-quant-records", "auto", "fastest", "no-records-source", "quant_selection",
                               "requested_quant=auto", "original', 'fp16', 'auto', 'w8a16', 'w8a8' and 'w4a16'"}) {
      check(has(help, needle), std::string("--help documents ") + needle);
    }
  }
}

ghostane::ModelMetadata auto_metadata() {
  ghostane::ModelMetadata m;
  m.weight_source_files = {{"a.bin", std::string(64, 'a')}};
  m.weight_source_sha256 = ghostane::compute_weight_source_sha256(m.weight_source_files);
  m.requested_quant = "auto";
  m.effective_profile = "fp16";
  m.profile = "fp16";
  m.quant_selection.decision = "fallback-original";
  m.quant_selection.reason = "no-records-source";
  m.quant_selection.detail = "no --ane-quant-records source provided; preserving fidelity path (original)";
  m.quant_selection.input_version = kVersionA;
  m.quant_selection.records_provided = false;
  m.quant_selection.selected_profile.clear();
  return m;
}

class FakeAutoBackend final : public ghostane::EmbeddingBackend {
 public:
  FakeAutoBackend() { metadata_ = auto_metadata(); }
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

void test_signature_metadata_cache_isolation() {
  std::printf("\n[auto signature, metadata and cache isolation]\n");
  ghostane::ModelMetadata original = auto_metadata();
  original.requested_quant = "original"; original.quant_selection = {};
  ghostane::ModelMetadata fp16 = original; fp16.requested_quant = "fp16";
  const ghostane::ModelMetadata automatic = auto_metadata();
  const std::string original_preimage = ghostane::index_signature_preimage(original, 768);
  const std::string fp16_preimage = ghostane::index_signature_preimage(fp16, 768);
  const std::string auto_preimage = ghostane::index_signature_preimage(automatic, 768);
  check(auto_preimage == original_preimage + "|requested_quant=auto" &&
            auto_preimage != original_preimage && auto_preimage != fp16_preimage,
        "auto fallback signature preimage is isolated by |requested_quant=auto from original and fp16");
  for (const std::size_t dim : {std::size_t{128}, std::size_t{256}, std::size_t{512}, std::size_t{768}}) {
    const auto s_orig = ghostane::compute_index_signature(original, dim);
    const auto s_fp16 = ghostane::compute_index_signature(fp16, dim);
    const auto s_auto = ghostane::compute_index_signature(automatic, dim);
    check(s_auto != s_orig && s_auto != s_fp16,
          "auto IndexSignature differs from original and fp16 at dimension " + std::to_string(dim));
  }
  std::string error;
  const auto props = ghostane::json::parse(ghostane::render_model_metadata_json(automatic), &error);
  check(props.has_value(), "auto /props is strict JSON: " + error);
  if (props.has_value()) {
    check(string_is(props->find("requested_quant"), "auto") &&
              string_is(props->find("effective_profile"), "fp16") && string_is(props->find("profile"), "fp16"),
          "/props distinguishes requested_quant=auto from actual effective_profile/profile=fp16");
    const auto *sel = props->find("quant_selection");
    check(sel && sel->type == ghostane::json::Value::Type::Object &&
              string_is(sel->find("requested_quant"), "auto") &&
              string_is(sel->find("decision"), "fallback-original") &&
              string_is(sel->find("reason"), "no-records-source") &&
              string_is(sel->find("input_version"), kVersionA) && sel->find("detail") &&
              sel->find("selected_profile") && sel->find("selected_profile")->type == ghostane::json::Value::Type::Null &&
              sel->find("qualified_candidates") && sel->find("qualified_candidates")->type == ghostane::json::Value::Type::Array &&
              sel->find("rejected") && sel->find("rejected")->type == ghostane::json::Value::Type::Array &&
              sel->find("records_source") && sel->find("records_source")->type == ghostane::json::Value::Type::Null,
          "/props quant_selection reports fallback decision, reason, input_version and null selected_profile/records_source");
  }
  const auto models = ghostane::json::parse(ghostane::render_model_list_json(automatic), &error);
  const ghostane::json::Value *entry = models ? models->find("data") : nullptr;
  check(models.has_value() && entry && entry->type == ghostane::json::Value::Type::Array && entry->array.size() == 1 &&
            entry->array[0].find("quant_selection") &&
            string_is(entry->array[0].find("requested_quant"), "auto") &&
            string_is(entry->array[0].find("effective_profile"), "fp16"),
        "/v1/models data[0] carries the same auto requested_quant/effective_profile/quant_selection");
  {
    ghostane::ModelMetadata selected = automatic;
    selected.quant_selection.decision = "selected";
    selected.quant_selection.reason = "fastest-qualified-profile";
    selected.quant_selection.detail = "selected actual profile 'fp16'";
    selected.quant_selection.records_provided = true;
    selected.quant_selection.records_source = "/tmp/records.json";
    selected.quant_selection.total_records = 2;
    selected.quant_selection.matching_records = 2;
    selected.quant_selection.unique_profiles = 1;
    selected.quant_selection.selected_profile = "fp16";
    ghostane::QuantCandidate cand;
    cand.effective_profile = "fp16"; cand.p50_latency_ms = 4.1;
    cand.throughput_vectors_per_second = 240.1; cand.record_count = 2;
    cand.request_names = {"fp16", "original"};
    selected.quant_selection.qualified_candidates = {cand};
    ghostane::QuantRejection rej; rej.effective_profile = "w8a8";
    rej.reason = "accuracy-below-threshold"; rej.detail = "min_cosine=0.994 < threshold=0.995";
    selected.quant_selection.rejected = {rej};
    const auto root = ghostane::json::parse(ghostane::render_model_metadata_json(selected), &error);
    const auto *sel = root ? root->find("quant_selection") : nullptr;
    const auto *cands = sel ? sel->find("qualified_candidates") : nullptr;
    const auto *rejs = sel ? sel->find("rejected") : nullptr;
    check(root.has_value() && sel && string_is(sel->find("decision"), "selected") &&
              string_is(sel->find("reason"), "fastest-qualified-profile") &&
              string_is(sel->find("records_source"), "/tmp/records.json") &&
              string_is(sel->find("selected_profile"), "fp16") &&
              cands && cands->type == ghostane::json::Value::Type::Array && cands->array.size() == 1 &&
              cands->array[0].find("effective_profile") &&
              string_is(cands->array[0].find("effective_profile"), "fp16") &&
              cands->array[0].find("p50_latency_ms") && cands->array[0].find("p50_latency_ms")->type == ghostane::json::Value::Type::Number &&
              cands->array[0].find("throughput_vectors_per_second") &&
              cands->array[0].find("request_names") && cands->array[0].find("request_names")->array.size() == 2 &&
              rejs && rejs->array.size() == 1 && string_is(rejs->array[0].find("effective_profile"), "w8a8") &&
              string_is(rejs->array[0].find("reason"), "accuracy-below-threshold"),
          "quant_selection selected report exposes qualified candidates, request provenance, metrics and rejected profiles");
    const auto explicit_props = ghostane::json::parse(ghostane::render_model_metadata_json(original), &error);
    check(explicit_props && explicit_props->find("quant_selection") == nullptr,
          "explicit original/fp16 metadata has no auto quant_selection object");
  }
  {
    FakeAutoBackend backend;
    ghostane::HttpRequest request;
    request.method = "POST"; request.target = "/v1/embeddings"; request.body = R"({"input":"hello"})";
    const auto response = ghostane::handle_embedding_request(request, &backend, ghostane::ReadinessState::kReady);
    const auto root = ghostane::json::parse(response->body, &error);
    check(response.has_value() && response->status == 200 && root.has_value() &&
              string_is(root->find("requested_quant"), "auto") &&
              string_is(root->find("effective_profile"), "fp16") &&
              root->find("quant_selection") &&
              string_is(root->find("quant_selection")->find("decision"), "fallback-original") &&
              string_is(root->find("index_signature"), ghostane::compute_index_signature(automatic, 768)),
          "/v1/embeddings also reports requested_quant=auto, actual profile, quant_selection and auto IndexSignature");
  }
  {
    ghostane::CoreMlSourceFingerprint source;
    source.sha256 = std::string(64, 'c');
    source.files = {{"model.bin", 4, std::string(64, 'd')}};
    ghostane::CoreMlCacheConfig base;
    base.os_version = "TestOS 1.0";
    base.requested_quant = "original";
    ghostane::CoreMlCacheConfig fp = base; fp.requested_quant = "fp16";
    ghostane::CoreMlCacheConfig au = base; au.requested_quant = "auto";
    const auto k_orig = ghostane::compute_coreml_cache_key(source, base);
    const auto k_fp16 = ghostane::compute_coreml_cache_key(source, fp);
    const auto k_auto = ghostane::compute_coreml_cache_key(source, au);
    check(k_orig.size() == 64 && k_fp16.size() == 64 && k_auto.size() == 64 &&
              k_auto != k_orig && k_auto != k_fp16 && k_orig != k_fp16,
          "Core ML cache key separates auto from original and fp16 even when effective profile is identical");
    check(ghostane::coreml_cache_paths("/cache", k_auto).entry_dir !=
              ghostane::coreml_cache_paths("/cache", k_orig).entry_dir &&
            ghostane::coreml_cache_paths("/cache", k_auto).entry_dir !=
              ghostane::coreml_cache_paths("/cache", k_fp16).entry_dir,
          "auto Core ML cache entry directory is distinct from original/fp16");
  }
}


void test_replayable_record_fixtures() {
  std::printf("\n[replayable record files: zero/one/multiple qualified candidates]\n");
  const std::string dir = GHOSTANE_T32_RECORDS_DIR;
  auto load = [&](const std::string &name, ghostane::QuantRecordSet *set) {
    std::string error;
    const bool ok = ghostane::load_quant_records_file(dir + "/" + name, set, &error);
    check(ok && set->provided, "replayable fixture " + name + " loads: " + error);
    return ok;
  };
  auto select = [&](const ghostane::QuantRecordSet &set, const std::vector<std::string> &implemented) {
    auto req = gemma_request(implemented);
    if (!set.records.empty()) req.input_version = set.records[0].input_version;
    return ghostane::select_quant_profile(req, set);
  };
  {
    ghostane::QuantRecordSet set;
    if (load("zero-qualified-accuracy-fail.json", &set)) {
      const auto r = select(set, {"fp16", "w8a16", "w8a8", "w4a16"});
      const auto *fp = find_rejection(r, "fp16");
      const auto *w8 = find_rejection(r, "w8a8");
      check(r.decision == "fallback-original" && r.reason == "no-qualified-profiles" &&
                r.matching_records == 2 && r.unique_profiles == 2 && r.qualified_candidates.empty() &&
                r.selected_profile.empty() && fp && fp->reason == "accuracy-below-threshold" && w8 &&
                w8->reason == "accuracy-below-threshold",
            "replay zero-qualified-accuracy-fail: both fp16 (<0.999) and w8a8 (<0.995) rejected; fidelity fallback");
    }
  }
  {
    ghostane::QuantRecordSet set;
    if (load("zero-qualified-unimplemented.json", &set)) {
      const auto current = select(set, {"fp16"});
      const auto *rej = find_rejection(current, "w8a16");
      check(current.decision == "fallback-original" && current.reason == "no-implemented-profiles" &&
                rej && rej->reason == "profile-not-implemented" && current.unique_profiles == 1,
            "replay zero-qualified-unimplemented: qualified w8a16 is not implemented by current build -> fidelity fallback");
      const auto full = select(set, {"fp16", "w8a16"});
      check(full.decision == "selected" && full.selected_profile == "w8a16" && full.qualified_candidates.size() == 1,
            "same replay file selects w8a16 once a build implements that actual profile");
    }
  }
  {
    ghostane::QuantRecordSet set;
    if (load("zero-unrelated-backend-version.json", &set)) {
      const auto r = select(set, {"fp16", "w8a16", "w8a8", "w4a16"});
      check(r.decision == "fallback-original" && r.reason == "no-matching-records" && r.records_provided &&
                r.total_records == 2 && r.matching_records == 0 && r.unique_profiles == 0 &&
                r.qualified_candidates.empty() && r.rejected.empty(),
            "replay zero-unrelated-backend-version: WeMM backend and other input_version records never match Gemma");
    }
  }
  {
    ghostane::QuantRecordSet set;
    if (load("one-qualified-selected-duplicate.json", &set)) {
      const auto r = select(set, {"fp16"});
      check(r.decision == "selected" && r.reason == "fastest-qualified-profile" && r.selected_profile == "fp16" &&
                r.matching_records == 2 && r.unique_profiles == 1 && r.qualified_candidates.size() == 1 &&
                r.rejected.empty(),
            "replay one-qualified-selected-duplicate: original+fp16 records are ONE actual fp16 candidate and selected");
      const auto &c = r.qualified_candidates[0];
      check(c.record_count == 2 && c.request_names == std::vector<std::string>{"fp16", "original"} &&
                c.p50_latency_ms == 4.2 && c.throughput_vectors_per_second == 230.0,
            "replay one-qualified-selected-duplicate: provenance names kept and conservative worst metrics used");
    }
  }
  {
    ghostane::QuantRecordSet set;
    if (load("multiple-qualified-mixed-accuracy.json", &set)) {
      const auto current = select(set, {"fp16"});
      check(current.decision == "selected" && current.selected_profile == "fp16" &&
                current.matching_records == 4 && current.unique_profiles == 4 &&
                current.qualified_candidates.size() == 1 && current.rejected.size() == 3 &&
                current.qualified_candidates[0].effective_profile == "fp16" &&
                find_rejection(current, "w8a8") &&
                find_rejection(current, "w8a8")->reason == "accuracy-below-threshold" &&
                find_rejection(current, "w8a16") &&
                find_rejection(current, "w8a16")->reason == "profile-not-implemented" &&
                find_rejection(current, "w4a16") &&
                find_rejection(current, "w4a16")->reason == "profile-not-implemented",
            "replay multiple-qualified current build: accuracy-failing w8a8 removed, unimplemented w8a16/w4a16 excluded, fp16 chosen");
      const auto all = select(set, {"fp16", "w8a16", "w4a16"});
      check(all.decision == "selected" && all.selected_profile == "w4a16" &&
                all.qualified_candidates.size() == 3 && all.rejected.size() == 1 &&
                all.qualified_candidates[0].effective_profile == "w4a16" &&
                all.qualified_candidates[1].effective_profile == "w8a16" &&
                all.qualified_candidates[2].effective_profile == "fp16" &&
                find_rejection(all, "w8a8")->reason == "accuracy-below-threshold",
            "replay multiple-qualified future build: fastest qualified w4a16 (540>320>240.1) wins after w8a8 accuracy rejection");
    }
  }
  {
    ghostane::QuantRecordSet set;
    if (load("precision-gates-fail.json", &set)) {
      const auto r = select(set, {"fp16", "w8a16"});
      const auto *gates = find_rejection(r, "w8a16");
      const auto *perf = find_rejection(r, "fp16");
      check(r.decision == "fallback-original" && r.reason == "no-qualified-profiles" && gates &&
                gates->reason == "accuracy-gates-failed" && has(gates->detail, "finite") &&
                has(gates->detail, "l2_normalized") && perf && perf->reason == "invalid-performance",
            "replay precision-gates-fail: non-finite/non-normalized accuracy gates and zero performance reject both candidates");
    }
  }
}


}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_record_parsing();
  test_zero_candidate_fallbacks();
  test_one_and_duplicate_candidates();
  test_multiple_candidates_and_accuracy_rejections();
  test_accuracy_gates_and_references();
  test_policy_resolution_and_explicit_priority();
  test_cli_auto_and_records();
  test_signature_metadata_cache_isolation();
  test_replayable_record_fixtures();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
