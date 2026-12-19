#pragma once

// T32: explicit --ane-quant auto selects among actual execution profiles that
// have replayable measurement records for the current backend, model and
// read-only input version. This module is pure C++ (no Core ML / ANE / model
// dependency) so record parsing and selection policy are unit-testable.

#include <cstddef>
#include <string>
#include <vector>

#include "ane_quant.h"

namespace ghostane {

inline constexpr const char *kQuantRecordsFormat = "GhostAneEmbed|quant-selection-records-v1";

// One replayable measurement record. requested_quant is provenance only (the
// request name used for that run); effective_profile is the actual execution
// profile and is the sole candidate identity, so original and fp16 records for
// the same actual fp16 profile are never counted twice.
struct QuantRecord {
  std::string backend;
  std::string model;
  std::string input_version;  // backend read-only input fingerprint
  std::string requested_quant;  // provenance only; may be empty
  std::string effective_profile;  // actual execution profile
  std::string device;
  bool has_accuracy = false;
  std::string accuracy_reference;
  double accuracy_min_cosine = 0.0;
  bool accuracy_finite = false;
  bool accuracy_l2_normalized = false;
  bool accuracy_per_bucket_dimension_checked = false;
  bool has_performance = false;
  double p50_latency_ms = 0.0;
  double throughput_vectors_per_second = 0.0;
};

struct QuantRecordSet {
  bool provided = false;  // true only when a records file was supplied and loaded
  std::string source;     // records file path (empty when not provided)
  std::vector<QuantRecord> records;
};

struct QuantCandidate {
  std::string effective_profile;
  double p50_latency_ms = 0.0;
  double throughput_vectors_per_second = 0.0;
  std::size_t record_count = 0;
  std::vector<std::string> request_names;  // provenance only, sorted unique
};

struct QuantRejection {
  std::string effective_profile;
  std::string reason;
  std::string detail;
};

// Reporting model shared by startup logs, /props, /v1/models and
// /v1/embeddings. decision is empty for explicit original/fp16, otherwise
// "selected" or "fallback-original".
struct QuantSelectionReport {
  std::string decision;
  std::string reason;
  std::string detail;
  std::string input_version;
  std::string device;  // current execution device required for records (empty = legacy/unfiltered)
  std::string records_source;
  bool records_provided = false;
  std::size_t total_records = 0;
  std::size_t matching_records = 0;
  std::size_t unique_profiles = 0;
  std::vector<QuantCandidate> qualified_candidates;  // best first
  std::vector<QuantRejection> rejected;
  std::string selected_profile;  // empty on fallback
};

bool parse_quant_records_json(const std::string &text, QuantRecordSet *out, std::string *error);
bool load_quant_records_file(const std::string &path, QuantRecordSet *out, std::string *error);

struct QuantSelectionRequest {
  AneQuantBackend backend = AneQuantBackend::kGemmaCoreMl;
  std::string model;
  std::string input_version;
  std::vector<std::string> implemented_profiles;
  // T53c/T53d: current execution device identity. When non-empty, records
  // measured on another device are filtered out before grouping so foreign
  // performance/accuracy never qualifies this host.
  std::string device;
};

// T53c: per-invocation selection context. eligible_profiles bounds the build's
// implemented profile list to the actual read-only source type (official
// safetensors vs prebuilt/GGUF/MLX); empty keeps the build-wide list.
struct QuantSelectionContext {
  std::string device;
  std::vector<std::string> eligible_profiles;
};

// Pure selection: filters records by backend+model+input_version, groups by
// actual effective_profile, rejects accuracy/performance failures, excludes
// profiles not implemented by this build, then picks the highest measured
// throughput (ties: lower p50 latency, then lexicographic profile name).
QuantSelectionReport select_quant_profile(const QuantSelectionRequest &request,
                                          const QuantRecordSet &records);

struct AneQuantResolution {
  AneQuantPolicy policy;
  QuantSelectionReport selection;
  // Actual mode the selected backend driver must prepare/execute. Explicit
  // modes keep the requested mode; WeMM auto selects the profile's real mode
  // or falls back to original fidelity. Core ML does not consume this field.
  AneQuantMode execution_mode = AneQuantMode::kOriginal;
};

// Explicit original/fp16 resolve directly (records ignored: explicit selection
// takes precedence). Explicit auto consults records or stably falls back to the
// fidelity original policy; requested_quant stays "auto" in both cases so the
// IndexSignature and cache keys remain isolated from original/fp16.
AneQuantResolution resolve_ane_quant_policy(AneQuantBackend backend, AneQuantMode mode,
                                            const std::string &model,
                                            const std::string &input_version,
                                            const QuantRecordSet &records,
                                            const std::string &device = {});

// T53c context-aware form: enforces device/source-scoped eligibility and maps a
// selected actual profile to its real execution policy (requested_quant stays
// "auto").
AneQuantResolution resolve_ane_quant_policy(AneQuantBackend backend, AneQuantMode mode,
                                            const std::string &model,
                                            const std::string &input_version,
                                            const QuantRecordSet &records,
                                            const QuantSelectionContext &context);

std::string format_quant_selection_log(const QuantSelectionReport &report);

}  // namespace ghostane
