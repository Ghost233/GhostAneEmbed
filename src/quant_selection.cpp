#include "quant_selection.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "json.h"

namespace ghostane {
namespace {

std::string format_number(double value) {
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "%.9g", value);
  return std::string(buffer);
}

bool is_hex64(const std::string &value) {
  if (value.size() != 64) return false;
  for (const char c : value) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  }
  return true;
}

bool require_nonempty_string(const json::Value &object, const char *key, const std::string &context,
                             std::string *out, std::string *error) {
  const json::Value *value = object.find(key);
  if (value == nullptr) {
    if (error) *error = context + " is missing field '" + key + "'";
    return false;
  }
  if (value->type != json::Value::Type::String || value->string.empty()) {
    if (error) *error = context + "." + key + " must be a non-empty string";
    return false;
  }
  *out = value->string;
  return true;
}

bool require_number(const json::Value &object, const char *key, const std::string &context, double *out,
                    std::string *error) {
  const json::Value *value = object.find(key);
  if (value == nullptr) {
    if (error) *error = context + " is missing field '" + key + "'";
    return false;
  }
  if (value->type != json::Value::Type::Number || !std::isfinite(value->number)) {
    if (error) *error = context + "." + key + " must be a finite number";
    return false;
  }
  *out = value->number;
  return true;
}

bool require_boolean(const json::Value &object, const char *key, const std::string &context, bool *out,
                     std::string *error) {
  const json::Value *value = object.find(key);
  if (value == nullptr) {
    if (error) *error = context + " is missing field '" + key + "'";
    return false;
  }
  if (value->type != json::Value::Type::Boolean) {
    if (error) *error = context + "." + key + " must be a boolean";
    return false;
  }
  *out = value->boolean;
  return true;
}

bool parse_record(const json::Value &value, std::size_t index, QuantRecord *record, std::string *error) {
  const std::string context = "records[" + std::to_string(index) + "]";
  if (value.type != json::Value::Type::Object) {
    if (error) *error = context + " must be a JSON object";
    return false;
  }
  if (!require_nonempty_string(value, "backend", context, &record->backend, error)) return false;
  if (!require_nonempty_string(value, "model", context, &record->model, error)) return false;
  if (!require_nonempty_string(value, "input_version", context, &record->input_version, error)) return false;
  if (!is_hex64(record->input_version)) {
    if (error) *error = context + ".input_version must be a 64-character lowercase SHA-256 hex digest";
    return false;
  }
  if (!require_nonempty_string(value, "effective_profile", context, &record->effective_profile, error)) return false;
  if (!require_nonempty_string(value, "device", context, &record->device, error)) return false;
  if (const json::Value *requested = value.find("requested_quant"); requested != nullptr) {
    if (requested->type != json::Value::Type::String) {
      if (error) *error = context + ".requested_quant must be a string";
      return false;
    }
    record->requested_quant = requested->string;
  }
  if (const json::Value *accuracy = value.find("accuracy"); accuracy != nullptr) {
    if (accuracy->type != json::Value::Type::Object) {
      if (error) *error = context + ".accuracy must be a JSON object";
      return false;
    }
    const std::string actx = context + ".accuracy";
    if (!require_number(*accuracy, "min_cosine", actx, &record->accuracy_min_cosine, error)) return false;
    if (!require_nonempty_string(*accuracy, "reference", actx, &record->accuracy_reference, error)) return false;
    if (!require_boolean(*accuracy, "finite", actx, &record->accuracy_finite, error)) return false;
    if (!require_boolean(*accuracy, "l2_normalized", actx, &record->accuracy_l2_normalized, error)) return false;
    if (!require_boolean(*accuracy, "per_bucket_dimension_checked", actx,
                         &record->accuracy_per_bucket_dimension_checked, error))
      return false;
    record->has_accuracy = true;
  }
  if (const json::Value *performance = value.find("performance"); performance != nullptr) {
    if (performance->type != json::Value::Type::Object) {
      if (error) *error = context + ".performance must be a JSON object";
      return false;
    }
    const std::string pctx = context + ".performance";
    if (!require_number(*performance, "p50_latency_ms", pctx, &record->p50_latency_ms, error)) return false;
    if (!require_number(*performance, "throughput_vectors_per_second", pctx,
                        &record->throughput_vectors_per_second, error))
      return false;
    record->has_performance = true;
  }
  return true;
}

struct AccuracyPolicy {
  std::string label;
  std::vector<std::pair<std::string, double>> allowed_references;
};

std::string lowercase(std::string value) {
  for (char &c : value) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return value;
}

bool contains(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}

// T53c: records carry a free-form device description (for example
// "Apple M5 Pro (Mac17,8; macOS 27.2.1; arm64)"). The current hardware chip
// identity must appear in it; an empty current device keeps the legacy
// unfiltered behavior for pure unit callers. Filtering happens before profile
// grouping so a foreign-device record can neither win nor poison a local one.
bool record_device_matches(const std::string &record_device, const std::string &current_device) {
  if (current_device.empty()) return true;
  return contains(lowercase(record_device), lowercase(current_device));
}

bool mode_for_selected_profile(AneQuantBackend backend, const std::string &profile, AneQuantMode *mode) {
  if (backend == AneQuantBackend::kGemmaCoreMl) {
    if (profile == kGemmaEffectiveProfile) { *mode = AneQuantMode::kFp16; return true; }
    if (profile == kGemmaW8A16EffectiveProfile) { *mode = AneQuantMode::kW8A16; return true; }
    if (profile == kGemmaW8A8EffectiveProfile) { *mode = AneQuantMode::kW8A8; return true; }
    if (profile == kGemmaW4A16EffectiveProfile) { *mode = AneQuantMode::kW4A16; return true; }
    return false;
  }
  if (profile == kWemmEffectiveProfile) { *mode = AneQuantMode::kFp16; return true; }
  if (profile == kWemmW8A16EffectiveProfile) { *mode = AneQuantMode::kW8A16; return true; }
  if (profile == kWemmW8A8EffectiveProfile) { *mode = AneQuantMode::kW8A8; return true; }
  if (profile == kWemmW4A16EffectiveProfile) { *mode = AneQuantMode::kW4A16; return true; }
  return false;
}

// Common acceptance thresholds: high-precision source FP16 against official
// PyTorch >= 0.999; W8A16/W8A8 against official >= 0.995; W4A16 (or an already
// quantized source) against the same-source CPU FP32 dequantized reference >= 0.995.
bool accuracy_policy_for_profile(const std::string &effective_profile, AccuracyPolicy *policy) {
  const std::string p = lowercase(effective_profile);
  if (contains(p, "w4a16")) {
    policy->label = "W4A16";
    policy->allowed_references = {{"same-source-cpu-fp32-dequantized", 0.995}};
    return true;
  }
  if (contains(p, "w8a16") || contains(p, "w8a8")) {
    policy->label = "W8A16/W8A8";
    policy->allowed_references = {{"official-pytorch-fp32", 0.995}, {"official-pytorch-bf16", 0.995}};
    return true;
  }
  if (contains(p, "fp16") || contains(p, "fp32") || contains(p, "bf16")) {
    policy->label = "FP16/high-precision-source";
    policy->allowed_references = {{"official-pytorch-fp32", 0.999},
                                {"official-pytorch-bf16", 0.999},
                                {"same-source-cpu-fp32-dequantized", 0.995}};
    return true;
  }
  return false;
}

std::string join_references(const AccuracyPolicy &policy) {
  std::string out;
  for (const auto &entry : policy.allowed_references) {
    if (!out.empty()) out += ", ";
    out += entry.first;
  }
  return out;
}

bool evaluate_record(const QuantRecord &record, std::size_t record_index, const std::string &profile,
                     const AccuracyPolicy &policy, QuantRejection *rejection) {
  const std::string prefix = "records[" + std::to_string(record_index) + "]";
  if (!record.has_accuracy) {
    rejection->reason = "missing-accuracy";
    rejection->detail = prefix + " has no accuracy measurements for actual profile '" + profile + "'";
    return false;
  }
  double threshold = 0.0;
  bool reference_ok = false;
  for (const auto &entry : policy.allowed_references) {
    if (entry.first == record.accuracy_reference) {
      reference_ok = true;
      threshold = entry.second;
      break;
    }
  }
  if (!reference_ok) {
    rejection->reason = "invalid-accuracy-reference";
    rejection->detail = prefix + ".accuracy.reference '" + record.accuracy_reference + "' is not accepted for " +
                        policy.label + " actual profile '" + profile + "'; accepted references: " +
                        join_references(policy);
    return false;
  }
  if (!std::isfinite(record.accuracy_min_cosine) || record.accuracy_min_cosine < -1.0 ||
      record.accuracy_min_cosine > 1.0) {
    rejection->reason = "invalid-accuracy-value";
    rejection->detail = prefix + ".accuracy.min_cosine must be a finite cosine in [-1, 1]";
    return false;
  }
  std::string failed_gates;
  auto add_gate = [&](const char *name, bool ok) {
    if (ok) return;
    if (!failed_gates.empty()) failed_gates += ", ";
    failed_gates += name;
  };
  add_gate("finite", record.accuracy_finite);
  add_gate("l2_normalized", record.accuracy_l2_normalized);
  add_gate("per_bucket_dimension_checked", record.accuracy_per_bucket_dimension_checked);
  if (!failed_gates.empty()) {
    rejection->reason = "accuracy-gates-failed";
    rejection->detail = prefix + " failed accuracy gates: " + failed_gates;
    return false;
  }
  if (record.accuracy_min_cosine < threshold) {
    rejection->reason = "accuracy-below-threshold";
    rejection->detail = prefix + " min_cosine=" + format_number(record.accuracy_min_cosine) +
                        " < threshold=" + format_number(threshold) + " for " + policy.label +
                        " against " + record.accuracy_reference;
    return false;
  }
  if (!record.has_performance) {
    rejection->reason = "missing-performance";
    rejection->detail = prefix + " has no measured performance record for actual profile '" + profile + "'";
    return false;
  }
  if (!std::isfinite(record.p50_latency_ms) || !std::isfinite(record.throughput_vectors_per_second) ||
      record.p50_latency_ms <= 0.0 || record.throughput_vectors_per_second <= 0.0) {
    rejection->reason = "invalid-performance";
    rejection->detail = prefix + " p50_latency_ms=" + format_number(record.p50_latency_ms) +
                        " throughput_vectors_per_second=" + format_number(record.throughput_vectors_per_second) +
                        " must both be finite and > 0";
    return false;
  }
  return true;
}


std::string sanitize_log_text(const std::string &text) {
  std::string out;
  out.reserve(text.size());
  for (const char c : text) {
    if (c == '\n' || c == '\r') out.push_back(' ');
    else if (c == '"') out.push_back('\'');
    else out.push_back(c);
  }
  return out;
}

}  // namespace

bool parse_quant_records_json(const std::string &text, QuantRecordSet *out, std::string *error) {
  if (out == nullptr) return false;
  *out = QuantRecordSet{};
  std::string parse_error;
  const auto root = json::parse(text, &parse_error);
  if (!root.has_value()) {
    if (error) *error = "invalid quant records JSON: " + parse_error;
    return false;
  }
  if (root->type != json::Value::Type::Object) {
    if (error) *error = "quant records document must be a JSON object";
    return false;
  }
  const json::Value *format = root->find("format");
  if (format == nullptr || format->type != json::Value::Type::String ||
      format->string != kQuantRecordsFormat) {
    if (error) *error = std::string("quant records 'format' must be '") + kQuantRecordsFormat + "'";
    return false;
  }
  const json::Value *records = root->find("records");
  if (records == nullptr || records->type != json::Value::Type::Array) {
    if (error) *error = "quant records 'records' must be a JSON array";
    return false;
  }
  std::vector<QuantRecord> parsed;
  parsed.reserve(records->array.size());
  for (std::size_t i = 0; i < records->array.size(); ++i) {
    QuantRecord record;
    std::string record_error;
    if (!parse_record(records->array[i], i, &record, &record_error)) {
      if (error) *error = "quant records: " + record_error;
      return false;
    }
    parsed.push_back(std::move(record));
  }
  out->records = std::move(parsed);
  return true;
}

bool load_quant_records_file(const std::string &path, QuantRecordSet *out, std::string *error) {
  if (out == nullptr) return false;
  *out = QuantRecordSet{};
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    if (error) *error = "cannot read quant records file '" + path + "': " + std::strerror(errno);
    return false;
  }
  const std::string text((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
  QuantRecordSet parsed;
  std::string parse_error;
  if (!parse_quant_records_json(text, &parsed, &parse_error)) {
    if (error) *error = "quant records file '" + path + "': " + parse_error;
    return false;
  }
  parsed.provided = true;
  parsed.source = path;
  *out = std::move(parsed);
  return true;
}

QuantSelectionReport select_quant_profile(const QuantSelectionRequest &request, const QuantRecordSet &records) {
  QuantSelectionReport report;
  report.input_version = request.input_version;
  report.device = request.device;
  report.records_provided = records.provided;
  report.records_source = records.source;
  report.total_records = records.records.size();
  if (!records.provided) {
    report.decision = "fallback-original";
    report.reason = "no-records-source";
    report.detail = "no --ane-quant-records source provided; preserving fidelity path (original)";
    return report;
  }
  if (records.records.empty()) {
    report.decision = "fallback-original";
    report.reason = "no-records";
    report.detail = "records source contains zero records; preserving fidelity path (original)";
    return report;
  }
  const std::string backend_name = ane_quant_backend_name(request.backend);
  struct ProfileGroup {
    std::string profile;
    std::vector<std::size_t> indices;
  };
  std::vector<ProfileGroup> groups;
  for (std::size_t i = 0; i < records.records.size(); ++i) {
    const QuantRecord &record = records.records[i];
    if (record.backend != backend_name || record.model != request.model ||
        record.input_version != request.input_version ||
        !record_device_matches(record.device, request.device)) {
      continue;
    }
    ++report.matching_records;
    auto it = std::find_if(groups.begin(), groups.end(), [&](const ProfileGroup &group) {
      return group.profile == record.effective_profile;
    });
    if (it == groups.end()) {
      groups.push_back(ProfileGroup{record.effective_profile, {i}});
    } else {
      it->indices.push_back(i);
    }
  }
  report.unique_profiles = groups.size();
  if (groups.empty()) {
    report.decision = "fallback-original";
    report.reason = "no-matching-records";
    report.detail = "no record matches backend=" + backend_name + ", model=" + request.model +
                    ", input_version=" + request.input_version +
                    (request.device.empty() ? std::string() : ", device=" + request.device) +
                    "; preserving fidelity path (original)";
    return report;
  }
  std::vector<QuantCandidate> qualified;
  for (const ProfileGroup &group : groups) {
    AccuracyPolicy policy;
    QuantRejection rejection;
    rejection.effective_profile = group.profile;
    if (!accuracy_policy_for_profile(group.profile, &policy)) {
      rejection.reason = "unsupported-profile-class";
      rejection.detail = "actual profile '" + group.profile +
                         "' is not an FP16/FP32/BF16, W8A16/W8A8 or W4A16 accuracy class";
      report.rejected.push_back(std::move(rejection));
      continue;
    }
    bool group_ok = true;
    for (const std::size_t index : group.indices) {
      if (!evaluate_record(records.records[index], index, group.profile, policy, &rejection)) {
        group_ok = false;
        break;
      }
    }
    if (!group_ok) {
      report.rejected.push_back(std::move(rejection));
      continue;
    }
    if (std::find(request.implemented_profiles.begin(), request.implemented_profiles.end(), group.profile) ==
        request.implemented_profiles.end()) {
      rejection.reason = "profile-not-implemented";
      std::string implemented;
      for (const std::string &profile : request.implemented_profiles) {
        if (!implemented.empty()) implemented += ", ";
        implemented += profile;
      }
      rejection.detail = "actual profile '" + group.profile +
                         "' is accuracy/performance-qualified in records but not implemented by this build" +
                         (implemented.empty() ? std::string() : " (implemented: " + implemented + ")");
      report.rejected.push_back(std::move(rejection));
      continue;
    }
    QuantCandidate candidate;
    candidate.effective_profile = group.profile;
    candidate.record_count = group.indices.size();
    candidate.p50_latency_ms = 0.0;
    candidate.throughput_vectors_per_second = 0.0;
    bool first = true;
    std::set<std::string> request_names;
    for (const std::size_t index : group.indices) {
      const QuantRecord &record = records.records[index];
      if (first) {
        candidate.p50_latency_ms = record.p50_latency_ms;
        candidate.throughput_vectors_per_second = record.throughput_vectors_per_second;
        first = false;
      } else {
        // Same actual profile under two request names is one candidate. Use the
        // conservative worst measured latency and lowest throughput so a
        // duplicate name cannot optimistically double-count the same arithmetic.
        candidate.p50_latency_ms = std::max(candidate.p50_latency_ms, record.p50_latency_ms);
        candidate.throughput_vectors_per_second =
            std::min(candidate.throughput_vectors_per_second, record.throughput_vectors_per_second);
      }
      if (!record.requested_quant.empty()) request_names.insert(record.requested_quant);
    }
    candidate.request_names.assign(request_names.begin(), request_names.end());
    qualified.push_back(std::move(candidate));
  }
  if (qualified.empty()) {
    report.decision = "fallback-original";
    bool all_not_implemented = !report.rejected.empty();
    for (const QuantRejection &rejection : report.rejected) {
      if (rejection.reason != "profile-not-implemented") all_not_implemented = false;
    }
    report.reason = all_not_implemented ? "no-implemented-profiles" : "no-qualified-profiles";
    report.detail = all_not_implemented
                        ? "recorded actual profiles are accuracy/performance-qualified but not implemented by this "
                          "build; preserving fidelity path (original)"
                        : "no accuracy/performance-qualified implemented actual profile among matching records; "
                          "preserving fidelity path (original)";
    return report;
  }
  std::sort(qualified.begin(), qualified.end(), [](const QuantCandidate &a, const QuantCandidate &b) {
    if (a.throughput_vectors_per_second != b.throughput_vectors_per_second) {
      return a.throughput_vectors_per_second > b.throughput_vectors_per_second;
    }
    if (a.p50_latency_ms != b.p50_latency_ms) return a.p50_latency_ms < b.p50_latency_ms;
    return a.effective_profile < b.effective_profile;
  });
  report.qualified_candidates = std::move(qualified);
  const QuantCandidate &best = report.qualified_candidates.front();
  report.decision = "selected";
  report.reason = "fastest-qualified-profile";
  report.selected_profile = best.effective_profile;
  report.detail = "selected actual profile '" + best.effective_profile + "' with highest measured throughput " +
                  format_number(best.throughput_vectors_per_second) + " vectors/s (p50 " +
                  format_number(best.p50_latency_ms) + " ms) among " +
                  std::to_string(report.qualified_candidates.size()) + " qualified implemented profile(s)";
  return report;
}

AneQuantResolution resolve_ane_quant_policy(AneQuantBackend backend, AneQuantMode mode,
                                            const std::string &model, const std::string &input_version,
                                            const QuantRecordSet &records,
                                            const std::string &device) {
  QuantSelectionContext ctx;
  ctx.device = device;
  return resolve_ane_quant_policy(backend, mode, model, input_version, records, ctx);
}

AneQuantResolution resolve_ane_quant_policy(AneQuantBackend backend, AneQuantMode mode,
                                            const std::string &model, const std::string &input_version,
                                            const QuantRecordSet &records,
                                            const QuantSelectionContext &context) {
  AneQuantResolution resolution;
  resolution.execution_mode = mode == AneQuantMode::kAuto ? AneQuantMode::kOriginal : mode;
  if (mode != AneQuantMode::kAuto) {
    resolution.policy = ane_quant_policy(backend, mode);
    return resolution;
  }
  const AneQuantPolicy fidelity = ane_quant_policy(backend, AneQuantMode::kOriginal);
  QuantSelectionRequest request;
  request.backend = backend;
  request.model = model;
  request.input_version = input_version;
  request.implemented_profiles = context.eligible_profiles.empty()
                                     ? ane_quant_implemented_profiles(backend)
                                     : context.eligible_profiles;
  request.device = context.device;
  resolution.selection = select_quant_profile(request, records);
  resolution.policy = fidelity;
  resolution.policy.requested_quant = "auto";
  if (resolution.selection.decision == "selected") {
    AneQuantMode selected_mode = AneQuantMode::kOriginal;
    if (mode_for_selected_profile(backend, resolution.selection.selected_profile, &selected_mode)) {
      resolution.execution_mode = selected_mode;
      resolution.policy = ane_quant_policy(backend, selected_mode);
      resolution.policy.requested_quant = "auto";
      resolution.policy.effective_profile = resolution.selection.selected_profile;
    } else {
      resolution.policy.effective_profile = resolution.selection.selected_profile;
    }
  }
  return resolution;
}

std::string format_quant_selection_log(const QuantSelectionReport &report) {
  std::string out;
  out += "decision=" + (report.decision.empty() ? std::string("explicit") : report.decision);
  out += " reason=" + (report.reason.empty() ? std::string("none") : report.reason);
  out += " input_version=" + (report.input_version.empty() ? std::string("none") : report.input_version);
  if (!report.device.empty()) out += " device=" + report.device;
  out += " records_source=" + (report.records_provided ? report.records_source : std::string("none"));
  out += " total_records=" + std::to_string(report.total_records);
  out += " matching_records=" + std::to_string(report.matching_records);
  out += " unique_profiles=" + std::to_string(report.unique_profiles);
  out += " qualified_profiles=[";
  for (std::size_t i = 0; i < report.qualified_candidates.size(); ++i) {
    const QuantCandidate &c = report.qualified_candidates[i];
    if (i != 0) out += ",";
    out += c.effective_profile + "{records=" + std::to_string(c.record_count) +
           ",throughput_vectors_per_second=" + format_number(c.throughput_vectors_per_second) +
           ",p50_latency_ms=" + format_number(c.p50_latency_ms) + ",request_names=[";
    for (std::size_t j = 0; j < c.request_names.size(); ++j) {
      if (j != 0) out += ",";
      out += c.request_names[j];
    }
    out += "]}";
  }
  out += "] rejected_profiles=[";
  for (std::size_t i = 0; i < report.rejected.size(); ++i) {
    if (i != 0) out += ",";
    out += report.rejected[i].effective_profile + ":" + report.rejected[i].reason;
  }
  out += "] selected_profile=" + (report.selected_profile.empty() ? std::string("none") : report.selected_profile);
  out += " detail=\"" + sanitize_log_text(report.detail) + "\"";
  return out;
}

}  // namespace ghostane
