#include "pooling.h"

namespace ghostane {
namespace {

std::string unknown_message(const std::string &value) {
  return "invalid value for '--pooling': '" + value + "' (expected one of: none, mean, cls, last, rank; "
         "each model accepts only its real native pooling strategy; values that change pooling semantics "
         "are rejected)";
}

}  // namespace

PoolingParseResult parse_pooling_mode(const std::string &value) {
  PoolingParseResult result;
  if (value == "none") { result.status = PoolingParseStatus::kOk; result.mode = PoolingMode::kNone; return result; }
  if (value == "mean") { result.status = PoolingParseStatus::kOk; result.mode = PoolingMode::kMean; return result; }
  if (value == "cls") { result.status = PoolingParseStatus::kOk; result.mode = PoolingMode::kCls; return result; }
  if (value == "last") { result.status = PoolingParseStatus::kOk; result.mode = PoolingMode::kLast; return result; }
  if (value == "rank") { result.status = PoolingParseStatus::kOk; result.mode = PoolingMode::kRank; return result; }
  result.status = PoolingParseStatus::kUnknown;
  result.error = unknown_message(value);
  return result;
}

const char *pooling_mode_name(PoolingMode mode) {
  switch (mode) {
    case PoolingMode::kNone: return "none";
    case PoolingMode::kMean: return "mean";
    case PoolingMode::kCls: return "cls";
    case PoolingMode::kLast: return "last";
    case PoolingMode::kRank: return "rank";
  }
  return "mean";
}

const char *pooling_valid_values() { return "none, mean, cls, last, rank"; }

PoolingConstraint gemma_pooling_constraint() {
  PoolingConstraint constraint;
  constraint.native = kGemmaNativePooling;
  constraint.model = "embeddinggemma-2";
  constraint.normalization = "l2";
  return constraint;
}

PoolingConstraint wemm_pooling_constraint(int embedding_token_id,
                                          const std::string &model_name) {
  PoolingConstraint constraint;
  constraint.native = kWemmNativePooling;
  constraint.model = model_name.empty() ? std::string("wemm-embedding-omni-0.9b") : model_name;
  constraint.normalization = "bf16_prefix";
  constraint.marker = "<embedding>";
  constraint.marker_token_id = embedding_token_id;
  return constraint;
}

PoolingDecision resolve_pooling_constraint(const PoolingConstraint &constraint,
                                           bool explicit_requested, PoolingMode requested) {
  PoolingDecision decision;
  decision.explicit_requested = explicit_requested;
  decision.effective = constraint.native;
  if (!explicit_requested || requested == constraint.native) {
    decision.ok = true;
    return decision;
  }
  decision.ok = false;
  decision.error = "option '--pooling' value '" + std::string(pooling_mode_name(requested)) +
                   "' is rejected: it changes pooling semantics; model '" + constraint.model +
                   "' only supports its native '" + pooling_mode_name(constraint.native) + "' pooling";
  if (!constraint.marker.empty()) {
    decision.error += " over the final " + constraint.marker + " token (token id " +
                      std::to_string(constraint.marker_token_id) + ")";
  } else if (constraint.native == PoolingMode::kMean) {
    decision.error += " (mean over all real sequence tokens)";
  }
  decision.error += ". Omit '--pooling' or pass '--pooling " + std::string(pooling_mode_name(constraint.native)) +
                    "'.";
  return decision;
}

bool validate_wemm_native_pooling_config(const std::string &pooling_type,
                                         const std::string &pooling_normalization,
                                         std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  if (pooling_type != "LAST") {
    return fail("unsupported pooling_type '" + pooling_type +
                "' (expected LAST: native WeMM pooling selects the final <embedding> token; overriding "
                "pooling semantics is not supported)");
  }
  if (pooling_normalization != "bf16_prefix") {
    return fail("unsupported pooling_normalization '" + pooling_normalization +
                "' (expected bf16_prefix: native WeMM last-token pooling normalization)");
  }
  if (error != nullptr) error->clear();
  return true;
}

}  // namespace ghostane
