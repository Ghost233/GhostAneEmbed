#pragma once

// T05b: native pooling constraints. Model pooling semantics are fixed by the
// model itself: EmbeddingGemma 2 pools mean over all real tokens followed by
// projection + L2; WeMM-Embedding-Omni-0.9B pools the final valid token, which
// must be the trailing <embedding> marker, and normalizes with bf16_prefix.
// --pooling and per-request pooling may restate the native strategy but can
// never override it. This module has no model/Core ML/ANE dependency so the
// CLI and metadata contract is unit-testable without weights.

#include <string>

namespace ghostane {

// llama-server compatible strategy vocabulary accepted by --pooling parsing.
enum class PoolingMode { kNone, kMean, kCls, kLast, kRank };

enum class PoolingParseStatus { kOk, kUnknown };

struct PoolingParseResult {
  PoolingParseStatus status = PoolingParseStatus::kUnknown;
  PoolingMode mode = PoolingMode::kMean;
  std::string error;
  bool ok() const { return status == PoolingParseStatus::kOk; }
};

// Case-sensitive: none, mean, cls, last, rank. Anything else is a usage error.
PoolingParseResult parse_pooling_mode(const std::string &value);
const char *pooling_mode_name(PoolingMode mode);
// Human-readable list of valid --pooling values: "none, mean, cls, last, rank".
const char *pooling_valid_values();

// Real native pooling strategy and post-pooling normalization of a supported
// model family. marker is non-empty only for last-token pooling over a
// dedicated final marker token (WeMM: "<embedding>", id 248077).
struct PoolingConstraint {
  PoolingMode native = PoolingMode::kMean;
  std::string model;
  std::string normalization;
  std::string marker;
  int marker_token_id = -1;
};

inline constexpr PoolingMode kGemmaNativePooling = PoolingMode::kMean;
inline constexpr PoolingMode kWemmNativePooling = PoolingMode::kLast;

PoolingConstraint gemma_pooling_constraint();
PoolingConstraint wemm_pooling_constraint(int embedding_token_id,
                                          const std::string &model_name = "wemm-embedding-omni-0.9b");

struct PoolingDecision {
  bool ok = true;
  PoolingMode effective = PoolingMode::kMean;
  bool explicit_requested = false;
  std::string error;
};

// Resolves --pooling against a model native constraint. Omitted always selects
// the native strategy; an explicit matching value is accepted as equivalent;
// any other known strategy changes model pooling semantics and is rejected with
// an explicit diagnostic.
PoolingDecision resolve_pooling_constraint(const PoolingConstraint &constraint,
                                           bool explicit_requested, PoolingMode requested);

// startup config.json validation for WeMM native pooling fields.
bool validate_wemm_native_pooling_config(const std::string &pooling_type,
                                         const std::string &pooling_normalization,
                                         std::string *error);

}  // namespace ghostane
