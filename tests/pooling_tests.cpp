// Unit tests for T05b: native pooling constraints.
// Covers --pooling parsing, model-native strategy resolution (EmbeddingGemma 2
// mean; WeMM-Embedding-Omni-0.9B last over the trailing <embedding> marker),
// WeMM config.json pooling field validation, /props//v1/models pooling fields
// and CLI/help contract. No model weights or Core ML runtime required.

#include <cstdio>
#include <string>
#include <vector>

#include "cli.h"
#include "json.h"
#include "model_metadata.h"
#include "pooling.h"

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

bool string_is(const ghostane::json::Value *value, const std::string &expected) {
  return value != nullptr && value->type == ghostane::json::Value::Type::String &&
         value->string == expected;
}

void test_parse_pooling_modes() {
  std::printf("\n[pooling strategy parsing]\n");
  struct Valid {
    const char *value;
    ghostane::PoolingMode mode;
  };
  const std::vector<Valid> valid = {
      {"none", ghostane::PoolingMode::kNone}, {"mean", ghostane::PoolingMode::kMean},
      {"cls", ghostane::PoolingMode::kCls},   {"last", ghostane::PoolingMode::kLast},
      {"rank", ghostane::PoolingMode::kRank},
  };
  for (const Valid &entry : valid) {
    const auto parsed = ghostane::parse_pooling_mode(entry.value);
    check(parsed.ok() && parsed.status == ghostane::PoolingParseStatus::kOk &&
              parsed.mode == entry.mode && parsed.error.empty(),
          std::string("'") + entry.value + "' parses to its canonical PoolingMode");
    check(std::string(ghostane::pooling_mode_name(entry.mode)) == entry.value,
          std::string("mode name round-trips for '") + entry.value + "'");
  }
  for (const char *value : {"", "MEAN", "Mean", "average", "avg", "auto", "native", "mean ", " last",
                            "last\n", "none2", "pool", "sum"}) {
    const auto parsed = ghostane::parse_pooling_mode(value);
    check(!parsed.ok() && parsed.status == ghostane::PoolingParseStatus::kUnknown &&
              has(parsed.error, "invalid value for '--pooling'") &&
              has(parsed.error, "none, mean, cls, last, rank") && has(parsed.error, "native"),
          std::string("unknown pooling value '") + value + "' is rejected with explicit diagnostics");
  }
  check(std::string(ghostane::pooling_valid_values()) == "none, mean, cls, last, rank",
        "documented valid strategy list matches llama-server vocabulary");
}

void test_native_constraints() {
  std::printf("\n[native pooling constraints]\n");
  const auto gemma = ghostane::gemma_pooling_constraint();
  check(gemma.native == ghostane::PoolingMode::kMean && gemma.model == "embeddinggemma-2" &&
            gemma.normalization == "l2" && gemma.marker.empty() && gemma.marker_token_id == -1,
        "EmbeddingGemma 2 native constraint is mean pooling (all real tokens), then projection + L2, no marker");
  const auto wemm = ghostane::wemm_pooling_constraint(248077);
  check(wemm.native == ghostane::PoolingMode::kLast && wemm.model == "wemm-embedding-omni-0.9b" &&
            wemm.normalization == "bf16_prefix" && wemm.marker == "<embedding>" &&
            wemm.marker_token_id == 248077,
        "WeMM native constraint is last pooling over the final <embedding> marker (248077) + bf16_prefix");
  {
    const auto omitted = ghostane::resolve_pooling_constraint(gemma, false, ghostane::PoolingMode::kNone);
    check(omitted.ok && omitted.effective == ghostane::PoolingMode::kMean && !omitted.explicit_requested &&
              omitted.error.empty(),
          "omitted --pooling resolves to the native strategy (placeholder requested value ignored)");
    const auto explicit_mean = ghostane::resolve_pooling_constraint(gemma, true, ghostane::PoolingMode::kMean);
    check(explicit_mean.ok && explicit_mean.effective == ghostane::PoolingMode::kMean &&
              explicit_mean.explicit_requested && explicit_mean.error.empty(),
          "explicit --pooling mean matches Gemma native mean and resolves to it");
  }
  for (const auto mode : {ghostane::PoolingMode::kNone, ghostane::PoolingMode::kCls,
                          ghostane::PoolingMode::kLast, ghostane::PoolingMode::kRank}) {
    const auto rejected = ghostane::resolve_pooling_constraint(gemma, true, mode);
    const std::string name = ghostane::pooling_mode_name(mode);
    check(!rejected.ok && !rejected.error.empty() && has(rejected.error, "--pooling") &&
              has(rejected.error, "'" + name + "'") && has(rejected.error, "embeddinggemma-2") &&
              has(rejected.error, "native 'mean'") && has(rejected.error, "changes pooling semantics"),
          "Gemma rejects --pooling " + name + " as changing native mean pooling semantics");
  }
  for (const auto mode : {ghostane::PoolingMode::kNone, ghostane::PoolingMode::kMean,
                          ghostane::PoolingMode::kCls, ghostane::PoolingMode::kRank}) {
    const auto rejected = ghostane::resolve_pooling_constraint(wemm, true, mode);
    const std::string name = ghostane::pooling_mode_name(mode);
    check(!rejected.ok && has(rejected.error, "'" + name + "'") && has(rejected.error, "wemm") &&
              has(rejected.error, "native 'last'") && has(rejected.error, "final <embedding> token") &&
              has(rejected.error, "changes pooling semantics"),
          "WeMM rejects --pooling " + name + " as changing native last pooling semantics");
  }
  {
    const auto accepted = ghostane::resolve_pooling_constraint(wemm, true, ghostane::PoolingMode::kLast);
    check(accepted.ok && accepted.effective == ghostane::PoolingMode::kLast && accepted.explicit_requested &&
              accepted.error.empty(),
          "WeMM accepts explicit --pooling last matching its native strategy");
    const auto omitted = ghostane::resolve_pooling_constraint(wemm, false, ghostane::PoolingMode::kMean);
    check(omitted.ok && omitted.effective == ghostane::PoolingMode::kLast && !omitted.explicit_requested,
          "WeMM omitted --pooling resolves to native last");
  }
}

void test_wemm_config_pooling_validation() {
  std::printf("\n[WeMM config.json pooling validation]\n");
  std::string error;
  check(ghostane::validate_wemm_native_pooling_config("LAST", "bf16_prefix", &error) && error.empty(),
        "official pooling_type=LAST with embedding_inference.pooling_normalization=bf16_prefix is accepted");
  for (const char *value : {"MEAN", "last", "CLS", "NONE", "RANK", "", "LAST "}) {
    error.clear();
    const bool ok = ghostane::validate_wemm_native_pooling_config(value, "bf16_prefix", &error);
    check(!ok && has(error, "pooling_type") && has(error, "'" + std::string(value) + "'") &&
              has(error, "LAST") && has(error, "<embedding>"),
          std::string("WeMM config pooling_type '") + value + "' is rejected explicitly");
  }
  for (const char *value : {"bf16_full_then_fp32_mrl", "l2", "", "BF16_PREFIX"}) {
    error.clear();
    const bool ok = ghostane::validate_wemm_native_pooling_config("LAST", value, &error);
    check(!ok && has(error, "pooling_normalization") && has(error, "'" + std::string(value) + "'") &&
              has(error, "bf16_prefix"),
          std::string("WeMM config pooling_normalization '") + value + "' is rejected explicitly");
  }
  error.clear();
  check(!ghostane::validate_wemm_native_pooling_config("MEAN", "l2", &error) && has(error, "pooling_type"),
        "incompatible pooling_type is reported first even when normalization also mismatches");
}

void test_cli_pooling() {
  std::printf("\n[CLI --pooling]\n");
  {
    const auto parsed = ghostane::parse_cli({});
    check(parsed.ok() && !parsed.options.pooling_explicit,
          "default CLI has no explicit --pooling override");
  }
  for (const char *value : {"none", "mean", "cls", "last", "rank"}) {
    const auto parsed = ghostane::parse_cli({"--pooling", value});
    check(parsed.ok() && parsed.options.pooling_explicit &&
              std::string(ghostane::pooling_mode_name(parsed.options.pooling)) == value,
          std::string("--pooling ") + value + " is parsed as an explicit known strategy");
  }
  {
    const auto parsed = ghostane::parse_cli({"--pooling=mean"});
    check(parsed.ok() && parsed.options.pooling_explicit &&
              parsed.options.pooling == ghostane::PoolingMode::kMean,
          "--pooling=<value> equals form is accepted");
  }
  {
    const auto parsed = ghostane::parse_cli({"--pooling"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "--pooling") &&
              has(parsed.error, "requires a value"),
          "--pooling without a value is a usage error (exit 2)");
  }
  {
    const auto parsed = ghostane::parse_cli({"--pooling="});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "--pooling") &&
              has(parsed.error, "requires a non-empty value"),
          "--pooling= with empty value is a usage error (exit 2)");
  }
  {
    const auto parsed = ghostane::parse_cli({"--pooling", "mean", "--pooling", "mean"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "--pooling") &&
              has(parsed.error, "cannot be given more than once"),
          "duplicate --pooling is rejected (exit 2)");
  }
  for (const char *value : {"bogus", "MEAN", "Last", "average", "auto", "native", "mean "}) {
    const auto parsed = ghostane::parse_cli({"--pooling", value});
    check(!parsed.ok() && parsed.error_exit_code == 2 &&
              has(parsed.error, "invalid value for '--pooling'") && has(parsed.error, value) &&
              has(parsed.error, "none, mean, cls, last, rank"),
          std::string("--pooling ") + value + " is an unknown strategy with exit code 2");
  }
  {
    const auto self_check = ghostane::parse_cli({"--pooling", "mean", "--self-check", "-m", "model"});
    check(!self_check.ok() && self_check.error_exit_code == 2 &&
              has(self_check.error, "only valid in serving mode"),
          "--pooling is rejected with --self-check as serving-only (exit 2)");
    const auto chunk = ghostane::parse_cli({"--pooling", "last", "--chunk-state-check", "cases.json", "-m",
                                            "model", "--chunk-sizes", "512"});
    check(!chunk.ok() && chunk.error_exit_code == 2 && has(chunk.error, "only valid in serving mode"),
          "--pooling is rejected with --chunk-state-check as serving-only (exit 2)");
  }
  {
    const auto no_model = ghostane::parse_cli({"--pooling", "mean"});
    check(no_model.ok() && no_model.options.pooling_explicit &&
              no_model.options.pooling == ghostane::PoolingMode::kMean,
          "--pooling without -m parses; runtime rejects it explicitly when no embedding model is loaded");
  }
  const std::string help = ghostane::help_text();
  for (const char *needle :
       {"--pooling", "none", "mean", "cls", "last", "rank", "native", "EmbeddingGemma 2", "WeMM",
        "<embedding>", "248077", "bf16_prefix", "exit code 1", "exit code 2", "request time",
        "Pooling can never be overridden"}) {
    check(has(help, needle), std::string("--help documents pooling contract: ") + needle);
  }
}

void test_metadata_pooling_fields() {
  std::printf("\n[/props and /v1/models pooling fields]\n");
  std::string error;
  ghostane::ModelMetadata gemma;
  gemma.weight_source_sha256 = std::string(64, 'a');
  check(gemma.pooling == "mean" && gemma.pooling_normalization == "l2" && gemma.pooling_marker.empty() &&
            gemma.pooling_marker_token_id == -1,
        "Gemma ModelMetadata defaults report native mean + l2 pooling with no marker");
  const auto gemma_root = ghostane::json::parse(ghostane::render_model_metadata_json(gemma), &error);
  check(gemma_root.has_value(), "Gemma /props with pooling fields is strict JSON: " + error);
  if (gemma_root.has_value()) {
    check(string_is(gemma_root->find("pooling"), "mean") &&
              string_is(gemma_root->find("pooling_normalization"), "l2"),
          "Gemma /props reports pooling=mean and pooling_normalization=l2");
    check(gemma_root->find("pooling_marker") == nullptr &&
              gemma_root->find("pooling_marker_token_id") == nullptr,
          "Gemma /props omits marker fields (its native pooling uses no dedicated marker token)");
  }
  ghostane::ModelMetadata wemm;
  wemm.model = "wemm-embedding-omni-0.9b";
  wemm.normalization = "bf16_prefix";
  wemm.default_dimensions = 1024;
  wemm.mrl_dimensions = {};
  wemm.weight_source_sha256 = std::string(64, 'b');
  wemm.pooling = "last";
  wemm.pooling_normalization = "bf16_prefix";
  wemm.pooling_marker = "<embedding>";
  wemm.pooling_marker_token_id = 248077;
  error.clear();
  const auto wemm_root = ghostane::json::parse(ghostane::render_model_metadata_json(wemm), &error);
  check(wemm_root.has_value(), "WeMM /props with pooling fields is strict JSON: " + error);
  if (wemm_root.has_value()) {
    check(string_is(wemm_root->find("pooling"), "last") &&
              string_is(wemm_root->find("pooling_normalization"), "bf16_prefix") &&
              string_is(wemm_root->find("pooling_marker"), "<embedding>"),
          "WeMM /props reports pooling=last, pooling_normalization=bf16_prefix, pooling_marker=<embedding>");
    const auto *token_id = wemm_root->find("pooling_marker_token_id");
    check(token_id && token_id->type == ghostane::json::Value::Type::Number && token_id->number_is_integer &&
              token_id->integer == 248077,
          "WeMM /props reports integer pooling_marker_token_id=248077");
    check(string_is(wemm_root->find("normalization"), "bf16_prefix"),
          "existing WeMM normalization field remains bf16_prefix");
  }
  const auto list_root = ghostane::json::parse(ghostane::render_model_list_json(wemm), &error);
  const ghostane::json::Value *data = list_root ? list_root->find("data") : nullptr;
  check(list_root.has_value() && data && data->type == ghostane::json::Value::Type::Array &&
            data->array.size() == 1 && string_is(data->array[0].find("pooling"), "last") &&
            string_is(data->array[0].find("pooling_marker"), "<embedding>") &&
            data->array[0].find("pooling_marker_token_id") != nullptr,
        "/v1/models data[0] shares the same real pooling capability fields as /props");
  const std::string preimage = ghostane::index_signature_preimage(gemma, 768);
  check(has(preimage, "|normalization=l2|weight_source_sha256=") &&
            has(preimage, "|profile=fp16|compute_units=cpuAndNeuralEngine") && !has(preimage, "|pooling="),
        "IndexSignature preimage is unchanged: native pooling is fixed by model identity");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_parse_pooling_modes();
  test_native_constraints();
  test_wemm_config_pooling_validation();
  test_cli_pooling();
  test_metadata_pooling_fields();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
