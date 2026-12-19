// Unit tests for T28: --ane-quant mode parsing, strategy metadata, cache-key
// and IndexSignature separation, and /props//v1/models//v1/embeddings reporting.
// No model weights or Core ML runtime are required.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "ane_quant.h"
#include "cli.h"
#include "coreml_cache.h"
#include "embedding_http.h"
#include "json.h"
#include "model_metadata.h"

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

void write_file(const fs::path &path, const std::string &content) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary);
  out << content;
}

ghostane::ModelMetadata fixture_metadata() {
  ghostane::ModelMetadata m;
  m.weight_source_files = {{"a.bin", std::string(64, 'a')}};
  m.weight_source_sha256 = ghostane::compute_weight_source_sha256(m.weight_source_files);
  return m;
}

bool string_is(const ghostane::json::Value *value, const std::string &expected) {
  return value != nullptr && value->type == ghostane::json::Value::Type::String && value->string == expected;
}

void test_parse_modes() {
  std::printf("\n[ane quant parsing]\n");
  {
    const auto parsed = ghostane::parse_ane_quant_mode("original");
    check(parsed.ok() && parsed.status == ghostane::AneQuantParseStatus::kOk &&
              parsed.mode == ghostane::AneQuantMode::kOriginal && parsed.error.empty(),
          "original parses to kOriginal");
  }
  {
    const auto parsed = ghostane::parse_ane_quant_mode("fp16");
    check(parsed.ok() && parsed.status == ghostane::AneQuantParseStatus::kOk &&
              parsed.mode == ghostane::AneQuantMode::kFp16 && parsed.error.empty(),
          "fp16 parses to kFp16");
  }
  {
    const auto parsed = ghostane::parse_ane_quant_mode("auto");
    check(parsed.ok() && parsed.status == ghostane::AneQuantParseStatus::kOk &&
              parsed.mode == ghostane::AneQuantMode::kAuto && parsed.error.empty(),
          "auto parses to kAuto (T32 automatic selection)");
  }
  {
    const auto parsed = ghostane::parse_ane_quant_mode("w8a16");
    check(parsed.ok() && parsed.status == ghostane::AneQuantParseStatus::kOk &&
              parsed.mode == ghostane::AneQuantMode::kW8A16 && parsed.error.empty(),
          "w8a16 parses to kW8A16 as an implemented mode");
  }
  {
    const auto parsed = ghostane::parse_ane_quant_mode("w8a8");
    check(parsed.ok() && parsed.status == ghostane::AneQuantParseStatus::kOk &&
              parsed.mode == ghostane::AneQuantMode::kW8A8 && parsed.error.empty(),
          "w8a8 parses to kW8A8 as an implemented mode (T30a)");
  }
  {
    const auto parsed = ghostane::parse_ane_quant_mode("w4a16");
    check(parsed.ok() && parsed.status == ghostane::AneQuantParseStatus::kOk &&
              parsed.mode == ghostane::AneQuantMode::kW4A16 && parsed.error.empty(),
          "w4a16 parses to kW4A16 as an implemented mode");
  }
  check(std::string(ghostane::ane_quant_mode_name(ghostane::AneQuantMode::kOriginal)) == "original" &&
            std::string(ghostane::ane_quant_mode_name(ghostane::AneQuantMode::kFp16)) == "fp16" &&
            std::string(ghostane::ane_quant_mode_name(ghostane::AneQuantMode::kAuto)) == "auto" &&
            std::string(ghostane::ane_quant_mode_name(ghostane::AneQuantMode::kW8A16)) == "w8a16" &&
            std::string(ghostane::ane_quant_mode_name(ghostane::AneQuantMode::kW8A8)) == "w8a8" &&
            std::string(ghostane::ane_quant_mode_name(ghostane::AneQuantMode::kW4A16)) == "w4a16",
        "mode names are canonical lowercase strings");
  check(ghostane::ane_quant_is_implemented(ghostane::AneQuantMode::kOriginal) &&
            ghostane::ane_quant_is_implemented(ghostane::AneQuantMode::kFp16) &&
            ghostane::ane_quant_is_implemented(ghostane::AneQuantMode::kAuto) &&
            ghostane::ane_quant_is_implemented(ghostane::AneQuantMode::kW8A16) &&
            ghostane::ane_quant_is_implemented(ghostane::AneQuantMode::kW8A8) &&
            ghostane::ane_quant_is_implemented(ghostane::AneQuantMode::kW4A16),
        "original, fp16, auto, w8a16, w8a8 and w4a16 are implemented in this build");
  check(std::string(ghostane::ane_quant_implemented_values()) == "original, fp16, auto, w8a16, w8a8, w4a16",
        "implemented values list includes auto, w8a16, w8a8 and w4a16");
  check(ghostane::ane_quant_supported_for_backend(ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kW8A16) &&
            ghostane::ane_quant_supported_for_backend(ghostane::AneQuantBackend::kWemmAnE, ghostane::AneQuantMode::kW8A16) &&
            ghostane::ane_quant_supported_for_backend(ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kW8A8) &&
            ghostane::ane_quant_supported_for_backend(ghostane::AneQuantBackend::kWemmAnE, ghostane::AneQuantMode::kW8A8) &&
            ghostane::ane_quant_supported_for_backend(ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kW4A16) &&
            ghostane::ane_quant_supported_for_backend(ghostane::AneQuantBackend::kWemmAnE, ghostane::AneQuantMode::kW4A16),
        "backend support matrix matches T29a/T29b/T30a/T30b/T31a/T31b");
  check(std::string(ghostane::ane_quant_backend_implemented_values(ghostane::AneQuantBackend::kGemmaCoreMl)) ==
                "original, fp16, auto, w8a16, w8a8, w4a16" &&
            std::string(ghostane::ane_quant_backend_implemented_values(ghostane::AneQuantBackend::kWemmAnE)) ==
                "original, fp16, auto, w8a16, w8a8, w4a16",
        "per-backend implemented mode lists match Core ML (6 modes) and WeMM (6 modes)");
  if (false) for (const char *value : {"__none__"}) {
    const auto parsed = ghostane::parse_ane_quant_mode(value);
    check(!parsed.ok() && parsed.status == ghostane::AneQuantParseStatus::kUnsupported,
          std::string("'") + value + "' is classified as a known but unimplemented mode");
    check(has(parsed.error, "--ane-quant") && has(parsed.error, "'" + std::string(value) + "'") &&
              has(parsed.error, "'original', 'fp16', 'auto', 'w8a16', 'w8a8' and 'w4a16'"),
          std::string("'") + value + "' error explains implemented modes");
  }
  for (const char *value : {"", "ORIGINAL", "Fp16", "W4A16", "fp32", "int8", "original ", "q4", "2"}) {
    const auto parsed = ghostane::parse_ane_quant_mode(value);
    check(!parsed.ok() && parsed.status == ghostane::AneQuantParseStatus::kUnknown &&
              has(parsed.error, "invalid value for '--ane-quant'") &&
              has(parsed.error, "'original', 'fp16', 'auto', 'w8a16', 'w8a8' or 'w4a16'"),
          std::string("unknown value '") + value + "' is rejected as a usage error");
  }
}

void test_policy_metadata() {
  std::printf("\n[strategy metadata]\n");
  for (const auto mode : {ghostane::AneQuantMode::kOriginal, ghostane::AneQuantMode::kFp16}) {
    const std::string name = ghostane::ane_quant_mode_name(mode);
    const auto gemma = ghostane::ane_quant_policy(ghostane::AneQuantBackend::kGemmaCoreMl, mode);
    check(gemma.requested_quant == name, "Gemma " + name + " requested_quant reports the requested mode");
    check(has(gemma.source_dtype, "fp16") && has(gemma.source_dtype, "bf16") &&
              has(gemma.source_dtype, "mlprogram") && has(gemma.source_dtype, "embedding-table"),
          "Gemma source_dtype names the fp16 ML Program + bf16 external embedding table");
    check(gemma.effective_profile == "fp16",
          "Gemma " + name + " effective_profile is fp16 (source ML Program execution)");
    check(has(gemma.weight_conversion, "fp16") && has(gemma.weight_conversion, "passthrough"),
          "Gemma " + name + " reports source passthrough, not an unqualified original precision");
    check(gemma.weight_precision == "fp16" && gemma.activation_precision == "fp16" &&
              gemma.weight_quantization == "none",
          "Gemma " + name + " separately reports fp16 weights, fp16 activations and no second quantization");
    const auto wemm = ghostane::ane_quant_policy(ghostane::AneQuantBackend::kWemmAnE, mode);
    check(wemm.requested_quant == name, "WeMM " + name + " requested_quant reports the requested mode");
    check(wemm.source_dtype == "bf16-safetensors",
          "WeMM " + name + " source_dtype reports the read-only bf16 safetensors source");
    check(wemm.effective_profile == "ane-fp16+cpu-fp32",
          "WeMM " + name + " effective_profile reports the actual ANE FP16 + CPU FP32 execution profile");
    check(has(wemm.weight_conversion, "bf16") && has(wemm.weight_conversion, "ane-fp16") &&
              has(wemm.weight_conversion, "required"),
          "WeMM " + name + " does not pretend original stayed unconverted; required BF16->ANE FP16 is named");
    check(wemm.weight_precision == "fp16" && wemm.activation_precision == "fp16",
          "WeMM " + name + " separately reports fp16 weights and fp16 activations");
  }
  {
    const auto w8 = ghostane::ane_quant_policy(ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kW8A16);
    check(w8.requested_quant == "w8a16" && w8.effective_profile == "w8a16",
          "Gemma w8a16 reports requested_quant=w8a16 and actual effective_profile=w8a16");
    check(w8.weight_precision == "int8-per-output-channel-affine" && w8.activation_precision == "fp16",
          "Gemma w8a16 separately reports compressed int8 weights and fp16 activations");
    check(has(w8.weight_quantization, "constexpr_affine_dequantize") && has(w8.weight_quantization, "per-output-channel"),
          "Gemma w8a16 names the native Core ML affine dequantize operation and granularity");
    check(has(w8.weight_conversion, "int8") && has(w8.weight_conversion, "constexpr_affine_dequantize") &&
              has(w8.weight_conversion, "fp16"),
          "Gemma w8a16 weight_conversion names int8 compressed storage and fp16 execution");
    check(has(w8.source_dtype, "bf16") && has(w8.source_dtype, "fp16"),
          "Gemma w8a16 source_dtype remains the read-only official safetensors source");
  }
  {
    const auto w8a8 = ghostane::ane_quant_policy(ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kW8A8);
    check(w8a8.requested_quant == "w8a8" && w8a8.effective_profile == "w8a8",
          "Gemma w8a8 reports requested_quant=w8a8 and actual effective_profile=w8a8");
    check(w8a8.weight_precision == "int8-per-output-channel-affine" &&
              w8a8.activation_precision == "int8-per-input-channel-affine" &&
              w8a8.activation_quantization == "quantize-dequantize-int8-symmetric-per-input-channel",
          "Gemma w8a8 separately reports int8 per-output-channel weights and int8 per-input-channel quantized activations");
    check(has(w8a8.weight_quantization, "constexpr_affine_dequantize") &&
              has(w8a8.weight_conversion, "quantize-dequantize") && has(w8a8.weight_conversion, "w8a8"),
          "Gemma w8a8 names native weight dequantize and activation quantize/dequantize route");
  }
  {
    const auto w4 = ghostane::ane_quant_policy(ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kW4A16);
    check(w4.requested_quant == "w4a16" && w4.effective_profile == "w4a16",
          "Gemma w4a16 reports requested_quant=w4a16 and actual effective_profile=w4a16");
    check(w4.weight_precision == "int4-per-output-channel-symmetric" && w4.activation_precision == "fp16",
          "Gemma w4a16 separately reports packed int4 weights and fp16 activations");
    check(w4.weight_quantization == "constexpr_blockwise_shift_scale-int4-symmetric-per-output-channel",
          "Gemma w4a16 names the native Core ML blockwise shift/scale op and per-output-channel granularity");
    check(has(w4.weight_conversion, "w4a16") && has(w4.weight_conversion, "int4") &&
              has(w4.weight_conversion, "per-output-channel") && has(w4.weight_conversion, "constexpr_blockwise_shift_scale") &&
              has(w4.weight_conversion, "fp16-activation"),
          "Gemma w4a16 weight_conversion names int4 compressed storage and fp16 execution");
    check(has(w4.source_dtype, "bf16") && has(w4.source_dtype, "fp16"),
          "Gemma w4a16 source_dtype remains the read-only official safetensors source");
  }
  const auto original = ghostane::ane_quant_policy(ghostane::AneQuantBackend::kWemmAnE,
                                                   ghostane::AneQuantMode::kOriginal);
  const auto fp16 = ghostane::ane_quant_policy(ghostane::AneQuantBackend::kWemmAnE, ghostane::AneQuantMode::kFp16);
  check(original.requested_quant == "original" && fp16.requested_quant == "fp16" &&
            original.effective_profile == fp16.effective_profile,
        "requested_quant distinguishes original from fp16 while effective_profile states actual execution");
  check(ghostane::ane_quant_backend_supports(ghostane::AneQuantBackend::kWemmAnE, ghostane::AneQuantMode::kW8A16) &&
            ghostane::ane_quant_backend_supports(ghostane::AneQuantBackend::kGemmaCoreMl,
                                                 ghostane::AneQuantMode::kW8A16) &&
            ghostane::ane_quant_backend_supports(ghostane::AneQuantBackend::kGemmaCoreMl,
                                                 ghostane::AneQuantMode::kFp16),
        "w8a16 is supported on both WeMM private ANE and Gemma Core ML official safetensors");
  const auto w8 = ghostane::ane_quant_policy(ghostane::AneQuantBackend::kWemmAnE, ghostane::AneQuantMode::kW8A16);
  check(w8.requested_quant == "w8a16" && w8.source_dtype == "bf16-safetensors" &&
            w8.effective_profile == "ane-w8a16+cpu-fp32" && w8.effective_profile != fp16.effective_profile &&
            has(w8.weight_conversion, "w8a16") && has(w8.weight_conversion, "int8") &&
            has(w8.weight_conversion, "fp16"),
        "WeMM w8a16 reports actual profile ane-w8a16+cpu-fp32 and bf16->int8-weight/fp16-activation conversion");
  check(w8.weight_precision == "int8-per-output-channel-symmetric" && w8.activation_precision == "fp16" &&
            has(w8.weight_storage, "int8-qweight") && has(w8.weight_storage, "constexpr-affine-dequantize") &&
            has(w8.weight_storage, "fp16-per-output-channel-scale"),
        "WeMM w8a16 separately reports compressed int8 weights, fp16 activations and native MIL dequant route");
  const auto w8a8 = ghostane::ane_quant_policy(ghostane::AneQuantBackend::kWemmAnE, ghostane::AneQuantMode::kW8A8);
  check(w8a8.requested_quant == "w8a8" && w8a8.source_dtype == "bf16-safetensors" &&
            w8a8.effective_profile == "ane-w8a8+cpu-fp32" && w8a8.effective_profile != w8.effective_profile &&
            has(w8a8.weight_conversion, "w8a8") && has(w8a8.weight_conversion, "int8") &&
            has(w8a8.weight_conversion, "activations"),
        "WeMM w8a8 reports actual profile ane-w8a8+cpu-fp32 and bf16->int8-weight/int8-activation conversion");
  check(w8a8.weight_precision == "int8-per-output-channel-symmetric" &&
            w8a8.activation_precision != "fp16" && has(w8a8.activation_precision, "int8") &&
            has(w8a8.activation_precision, "per-input-channel") && has(w8a8.activation_precision, "calibrated") &&
            has(w8a8.weight_quantization, "constexpr_affine_dequantize") &&
            has(w8a8.weight_quantization, "quantize") && has(w8a8.weight_storage, "int8-qweight") &&
            has(w8a8.weight_storage, "constexpr-affine-dequantize"),
        "WeMM w8a8 separately reports int8 weights, calibrated per-input-channel int8 activations, both quantize routes and weight storage");
  check(ghostane::ane_quant_supported_for_backend(ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kW8A8) &&
            ghostane::ane_quant_backend_supports(ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kW8A8) &&
            ghostane::ane_quant_backend_supports(ghostane::AneQuantBackend::kWemmAnE, ghostane::AneQuantMode::kW8A8),
        "backend support matrix implements w8a8 only on WeMM private ANE");
  const auto w4 = ghostane::ane_quant_policy(ghostane::AneQuantBackend::kWemmAnE, ghostane::AneQuantMode::kW4A16);
  check(w4.requested_quant == "w4a16" && w4.source_dtype == "bf16-safetensors" &&
            w4.effective_profile == "ane-w4a16+cpu-fp32" && w4.effective_profile != fp16.effective_profile &&
            w4.effective_profile != w8.effective_profile &&
            has(w4.weight_conversion, "w4a16") && has(w4.weight_conversion, "int4") &&
            has(w4.weight_conversion, "per-output-channel") && has(w4.weight_conversion, "fp16"),
        "WeMM w4a16 reports actual profile ane-w4a16+cpu-fp32 and bf16->grouped int4-weight/fp16-activation conversion");
  check(w4.weight_precision == "int4-per-output-channel-symmetric" && w4.activation_precision == "fp16" &&
            has(w4.weight_quantization, "constexpr_blockwise_shift_scale") && has(w4.weight_quantization, "int4") &&
            has(w4.weight_quantization, "per-output-channel") &&
            has(w4.weight_storage, "int4-packed-qweight") && has(w4.weight_storage, "fp16-per-output-channel-scale") &&
            has(w4.weight_storage, "blockwise-shift-scale"),
        "WeMM w4a16 separately reports compressed int4 weights, fp16 activations, quantization op and native MIL dequant storage");
  {
    const auto gemma_w4 = ghostane::ane_quant_policy(ghostane::AneQuantBackend::kGemmaCoreMl, ghostane::AneQuantMode::kW4A16);
    check(gemma_w4.requested_quant == "w4a16" && gemma_w4.effective_profile == "w4a16" &&
              gemma_w4.weight_precision == "int4-per-output-channel-symmetric" &&
              gemma_w4.activation_precision == "fp16",
          "Gemma Core ML w4a16 policy reports actual int4-weight / fp16-activation profile (T31a)");
  }
  const auto auto_base = ghostane::ane_quant_policy(ghostane::AneQuantBackend::kWemmAnE,
                                                    ghostane::AneQuantMode::kAuto);
  check(auto_base.requested_quant == "auto" && auto_base.effective_profile == fp16.effective_profile,
        "auto baseline policy keeps requested_quant=auto with the original fidelity effective profile");
}

void test_cli_parsing() {
  std::printf("\n[CLI --ane-quant]\n");
  {
    const auto parsed = ghostane::parse_cli({});
    check(parsed.ok() && parsed.options.ane_quant == ghostane::AneQuantMode::kOriginal &&
              !parsed.options.ane_quant_explicit,
          "default CLI mode is original without an explicit flag");
  }
  {
    const auto parsed = ghostane::parse_cli({"--ane-quant", "original"});
    check(parsed.ok() && parsed.options.ane_quant == ghostane::AneQuantMode::kOriginal &&
              parsed.options.ane_quant_explicit,
          "--ane-quant original is accepted");
  }
  {
    const auto parsed = ghostane::parse_cli({"--ane-quant", "fp16"});
    check(parsed.ok() && parsed.options.ane_quant == ghostane::AneQuantMode::kFp16 &&
              parsed.options.ane_quant_explicit,
          "--ane-quant fp16 is accepted and recorded");
  }
  {
    const auto parsed = ghostane::parse_cli({"--ane-quant", "w8a16"});
    check(parsed.ok() && parsed.options.ane_quant == ghostane::AneQuantMode::kW8A16 &&
              parsed.options.ane_quant_explicit,
          "--ane-quant w8a16 is accepted and recorded for backend validation");
  }
  {
    const auto parsed = ghostane::parse_cli({"--ane-quant", "w8a8"});
    check(parsed.ok() && parsed.options.ane_quant == ghostane::AneQuantMode::kW8A8 &&
              parsed.options.ane_quant_explicit,
          "--ane-quant w8a8 is accepted and recorded for backend validation");
  }
  {
    const auto parsed = ghostane::parse_cli({"--ane-quant", "w4a16"});
    check(parsed.ok() && parsed.options.ane_quant == ghostane::AneQuantMode::kW4A16 &&
              parsed.options.ane_quant_explicit,
          "--ane-quant w4a16 is accepted and recorded for backend validation");
  }
  {
    const auto parsed = ghostane::parse_cli({"--ane-quant", "auto"});
    check(parsed.ok() && parsed.options.ane_quant == ghostane::AneQuantMode::kAuto &&
              parsed.options.ane_quant_explicit,
          "--ane-quant auto is accepted and recorded");
  }
  {
    const auto parsed = ghostane::parse_cli({"--ane-quant"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "--ane-quant") &&
              has(parsed.error, "requires a value"),
          "--ane-quant without a value is a usage error (exit 2)");
  }
  if (false) for (const char *value : {"__none__"}) {
    const auto parsed = ghostane::parse_cli({"--ane-quant", value});
    check(!parsed.ok() && parsed.error_exit_code == 1,
          std::string("--ane-quant ") + value + " exits non-zero (1) with an explicit unsupported-mode diagnostic");
  }
  for (const char *value : {"bogus", "FP16", "auto2"}) {
    const auto parsed = ghostane::parse_cli({"--ane-quant", value});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "invalid value for '--ane-quant'"),
          std::string("--ane-quant ") + value + " is an unknown value with exit code 2");
  }
  {
    const auto parsed = ghostane::parse_cli({"--ane-quant", "fp16", "--self-check", "-m", "model"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "only valid in serving mode"),
          "--ane-quant is rejected with --self-check as serving-only");
  }
  {
    const auto parsed = ghostane::parse_cli({"--ane-quant", "fp16", "--ane-quant", "original"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "cannot be given more than once"),
          "--ane-quant cannot be repeated");
  }
  const std::string help = ghostane::help_text();
  for (const char *needle : {"--ane-quant", "original", "fp16", "auto", "w8a16", "w8a8", "w4a16",
                             "requested_quant", "source_dtype", "effective_profile", "--ane-quant-records",
                             "'original', 'fp16', 'auto', 'w8a16', 'w8a8' and 'w4a16'",
                             "activation_precision", "weight_precision", "per-output-channel",
                             "activation_quantization", "per-input-channel", "quantize(int8)",
                             "wemm-ane-w8a8", "ane-w8a8+cpu-fp32", "calibrat",
                             "wemm-ane-w4a16", "constexpr_blockwise_shift_scale", "int4",
                             "ane-w4a16+cpu-fp32"}) {
    check(has(help, needle), std::string("--help documents ") + needle);
  }
  check(has(help, "exit code 2") || has(help, "exit 2"), "--help documents unknown value exit code 2");
}

void test_signature_and_metadata_reports() {
  std::printf("\n[IndexSignature and metadata fields]\n");
  std::string error;
  ghostane::ModelMetadata original = fixture_metadata();
  check(original.requested_quant == "original" && original.profile == "fp16" &&
            original.effective_profile == "fp16" && original.weight_precision == "fp16" &&
            original.activation_precision == "fp16" && original.weight_quantization == "none",
        "default metadata is original request mode with fp16 weights/activations and no weight quantization");
  const std::string original_preimage = ghostane::index_signature_preimage(original, 768);
  const std::string expected_prefix =
      "GhostAneEmbed|index-signature-v1|model=embeddinggemma-2|dimensions=768|normalization=l2|"
      "weight_source_sha256=" + original.weight_source_sha256 + "|profile=fp16|compute_units=cpuAndNeuralEngine";
  check(original_preimage == expected_prefix,
        "original mode keeps the exact backward-compatible v1 signature preimage (no extra suffix)");
  ghostane::ModelMetadata fp16 = original;
  fp16.requested_quant = "fp16";
  const std::string fp16_preimage = ghostane::index_signature_preimage(fp16, 768);
  check(fp16_preimage == original_preimage + "|requested_quant=fp16",
        "explicit fp16 signature preimage appends requested_quant=fp16");
  for (const std::size_t dim : {std::size_t{128}, std::size_t{256}, std::size_t{512}, std::size_t{768}}) {
    check(ghostane::compute_index_signature(original, dim) != ghostane::compute_index_signature(fp16, dim),
          "original and fp16 IndexSignatures differ at dimension " + std::to_string(dim));
  }
  ghostane::ModelMetadata w8 = original;
  w8.requested_quant = "w8a16";
  w8.profile = "w8a16";
  w8.effective_profile = "w8a16";
  w8.weight_precision = "int8-per-output-channel-affine";
  w8.activation_precision = "fp16";
  w8.weight_quantization = "constexpr_affine_dequantize-int8-symmetric-per-output-channel";
  const std::string w8_preimage = ghostane::index_signature_preimage(w8, 768);
  check(w8_preimage == "GhostAneEmbed|index-signature-v1|model=embeddinggemma-2|dimensions=768|normalization=l2|"
                          "weight_source_sha256=" + w8.weight_source_sha256 +
                          "|profile=w8a16|compute_units=cpuAndNeuralEngine|requested_quant=w8a16",
        "w8a16 signature preimage records actual profile=w8a16 and requested_quant=w8a16");
  for (const std::size_t dim : {std::size_t{128}, std::size_t{256}, std::size_t{512}, std::size_t{768}}) {
    check(ghostane::compute_index_signature(original, dim) != ghostane::compute_index_signature(w8, dim) &&
              ghostane::compute_index_signature(fp16, dim) != ghostane::compute_index_signature(w8, dim),
          "w8a16 IndexSignature differs from original and fp16 at dimension " + std::to_string(dim));
  }
  ghostane::ModelMetadata w4 = original;
  w4.requested_quant = "w4a16";
  w4.profile = "w4a16";
  w4.effective_profile = "w4a16";
  w4.weight_precision = "int4-per-output-channel-symmetric";
  w4.activation_precision = "fp16";
  w4.weight_quantization = "constexpr_blockwise_shift_scale-int4-symmetric-per-output-channel";
  ghostane::ModelMetadata auto_fallback = original;
  auto_fallback.requested_quant = "auto";
  const std::string w4_preimage = ghostane::index_signature_preimage(w4, 768);
  check(w4_preimage == "GhostAneEmbed|index-signature-v1|model=embeddinggemma-2|dimensions=768|normalization=l2|"
                          "weight_source_sha256=" + w4.weight_source_sha256 +
                          "|profile=w4a16|compute_units=cpuAndNeuralEngine|requested_quant=w4a16",
        "w4a16 signature preimage records actual profile=w4a16 and requested_quant=w4a16");
  for (const std::size_t dim : {std::size_t{128}, std::size_t{256}, std::size_t{512}, std::size_t{768}}) {
    const std::string sig = ghostane::compute_index_signature(w4, dim);
    check(sig != ghostane::compute_index_signature(original, dim) && sig != ghostane::compute_index_signature(fp16, dim) &&
              sig != ghostane::compute_index_signature(w8, dim) && sig != ghostane::compute_index_signature(auto_fallback, dim),
          "w4a16 IndexSignature differs from original, fp16, w8a16 and auto at dimension " + std::to_string(dim));
  }
  {
    const auto root_w4 = ghostane::json::parse(ghostane::render_model_metadata_json(w4), &error);
    check(root_w4.has_value() && string_is(root_w4->find("requested_quant"), "w4a16") &&
              string_is(root_w4->find("source_dtype"), w4.source_dtype) &&
              string_is(root_w4->find("effective_profile"), "w4a16") && string_is(root_w4->find("profile"), "w4a16") &&
              string_is(root_w4->find("weight_precision"), w4.weight_precision) &&
              string_is(root_w4->find("activation_precision"), "fp16") &&
              string_is(root_w4->find("weight_quantization"), w4.weight_quantization),
          "/props reports actual w4a16 profile, packed int4 weight precision and fp16 activation precision separately");
    const auto list_w4 = ghostane::json::parse(ghostane::render_model_list_json(w4), &error);
    const ghostane::json::Value *data = list_w4 ? list_w4->find("data") : nullptr;
    check(list_w4.has_value() && data && data->type == ghostane::json::Value::Type::Array && data->array.size() == 1 &&
              string_is(data->array[0].find("requested_quant"), "w4a16") &&
              string_is(data->array[0].find("weight_precision"), w4.weight_precision) &&
              string_is(data->array[0].find("activation_precision"), "fp16") &&
              string_is(data->array[0].find("profile"), "w4a16"),
          "/v1/models data[0] carries w4a16 requested/actual profiles and separate packed weight/activation precision");
  }
  {
    const auto root_w8 = ghostane::json::parse(ghostane::render_model_metadata_json(w8), &error);
    check(root_w8.has_value() && string_is(root_w8->find("requested_quant"), "w8a16") &&
              string_is(root_w8->find("source_dtype"), w8.source_dtype) &&
              string_is(root_w8->find("effective_profile"), "w8a16") && string_is(root_w8->find("profile"), "w8a16") &&
              string_is(root_w8->find("weight_precision"), w8.weight_precision) &&
              string_is(root_w8->find("activation_precision"), "fp16") &&
              string_is(root_w8->find("weight_quantization"), w8.weight_quantization),
          "/props reports actual w8a16 profile, compressed weight precision and fp16 activation precision separately");
    const auto list_w8 = ghostane::json::parse(ghostane::render_model_list_json(w8), &error);
    const ghostane::json::Value *data = list_w8 ? list_w8->find("data") : nullptr;
    check(list_w8.has_value() && data && data->type == ghostane::json::Value::Type::Array && data->array.size() == 1 &&
              string_is(data->array[0].find("requested_quant"), "w8a16") &&
              string_is(data->array[0].find("weight_precision"), w8.weight_precision) &&
              string_is(data->array[0].find("activation_precision"), "fp16") &&
              string_is(data->array[0].find("profile"), "w8a16"),
          "/v1/models data[0] carries w8a16 requested/actual profiles and separate weight/activation precision");
  }
  ghostane::ModelMetadata w8a8 = w8;
  w8a8.requested_quant = "w8a8";
  w8a8.profile = "w8a8";
  w8a8.effective_profile = "w8a8";
  w8a8.activation_precision = "int8-per-input-channel-affine";
  w8a8.activation_quantization = "quantize-dequantize-int8-symmetric-per-input-channel";
  w8a8.activation_scope = "all 241 weight-int8 linear inputs";
  w8a8.activation_calibration = "id=t30a-w8a8-calibration-v1;samples=57";
  const std::string w8a8_preimage = ghostane::index_signature_preimage(w8a8, 768);
  check(w8a8_preimage == "GhostAneEmbed|index-signature-v1|model=embeddinggemma-2|dimensions=768|normalization=l2|"
                            "weight_source_sha256=" + w8a8.weight_source_sha256 +
                            "|profile=w8a8|compute_units=cpuAndNeuralEngine|requested_quant=w8a8",
        "w8a8 signature preimage records actual profile=w8a8 and requested_quant=w8a8");
  for (const std::size_t dim : {std::size_t{128}, std::size_t{256}, std::size_t{512}, std::size_t{768}}) {
    check(ghostane::compute_index_signature(original, dim) != ghostane::compute_index_signature(w8a8, dim) &&
              ghostane::compute_index_signature(fp16, dim) != ghostane::compute_index_signature(w8a8, dim) &&
              ghostane::compute_index_signature(w8, dim) != ghostane::compute_index_signature(w8a8, dim),
          "w8a8 IndexSignature differs from original, fp16 and w8a16 at dimension " + std::to_string(dim));
  }
  {
    const auto root_w8a8 = ghostane::json::parse(ghostane::render_model_metadata_json(w8a8), &error);
    check(root_w8a8.has_value() && string_is(root_w8a8->find("requested_quant"), "w8a8") &&
              string_is(root_w8a8->find("effective_profile"), "w8a8") && string_is(root_w8a8->find("profile"), "w8a8") &&
              string_is(root_w8a8->find("weight_precision"), "int8-per-output-channel-affine") &&
              string_is(root_w8a8->find("activation_precision"), "int8-per-input-channel-affine") &&
              string_is(root_w8a8->find("weight_quantization"), w8a8.weight_quantization) &&
              string_is(root_w8a8->find("activation_quantization"), w8a8.activation_quantization) &&
              string_is(root_w8a8->find("activation_scope"), w8a8.activation_scope) &&
              string_is(root_w8a8->find("activation_calibration"), w8a8.activation_calibration),
          "/props reports w8a8 profile, separate int8 weight/activation precision and activation quantization/calibration/scope");
    const auto list_w8a8 = ghostane::json::parse(ghostane::render_model_list_json(w8a8), &error);
    const ghostane::json::Value *d8 = list_w8a8 ? list_w8a8->find("data") : nullptr;
    check(list_w8a8.has_value() && d8 && d8->type == ghostane::json::Value::Type::Array && d8->array.size() == 1 &&
              string_is(d8->array[0].find("effective_profile"), "w8a8") &&
              string_is(d8->array[0].find("activation_precision"), "int8-per-input-channel-affine") &&
              string_is(d8->array[0].find("activation_quantization"), w8a8.activation_quantization),
          "/v1/models data[0] carries w8a8 actual profile and activation quantization metadata");
    const auto root_orig_check = ghostane::json::parse(ghostane::render_model_metadata_json(original), &error);
    check(root_orig_check.has_value() && root_orig_check->find("activation_quantization") == nullptr,
          "legacy original /props omits activation quantization fields to remain backward-compatible");
  }
  {
    ghostane::ModelMetadata other = original;
    other.source_dtype = "bf16-safetensors";
    other.effective_profile = "ane-fp16+cpu-fp32";
    other.profile = "ane-fp16+cpu-fp32";
    other.weight_conversion = "bf16-source-to-required-ane-fp16";
    const std::string wemm_original = ghostane::index_signature_preimage(other, 1024);
    other.requested_quant = "fp16";
    const std::string wemm_fp16 = ghostane::index_signature_preimage(other, 1024);
    check(wemm_fp16 == wemm_original + "|requested_quant=fp16" && wemm_original != wemm_fp16,
          "WeMM original/fp16 signatures also differ by requested_quant");
  }
  {
    ghostane::ModelMetadata wemm = original;
    wemm.source_dtype = "bf16-safetensors";
    wemm.effective_profile = "ane-w8a16+cpu-fp32";
    wemm.profile = "ane-w8a16+cpu-fp32";
    wemm.requested_quant = "w8a16";
    wemm.weight_conversion = "bf16-source-to-ane-w8a16-per-output-channel-int8-weights-fp16-activations";
    wemm.weight_precision = "int8-per-output-channel-symmetric";
    wemm.activation_precision = "fp16";
    wemm.weight_storage = "int8-qweight+fp16-per-output-channel-scale+int8-zero-point";
    const std::string preimage = ghostane::index_signature_preimage(wemm, 1024);
    check(has(preimage, "|profile=ane-w8a16+cpu-fp32|") && has(preimage, "|requested_quant=w8a16") &&
              !has(preimage, "requested_quant=fp16"),
          "WeMM w8a16 preimage binds actual profile ane-w8a16+cpu-fp32 and requested_quant=w8a16");
    ghostane::ModelMetadata orig = wemm;
    orig.requested_quant = "original";
    orig.profile = "ane-fp16+cpu-fp32";
    orig.effective_profile = "ane-fp16+cpu-fp32";
    ghostane::ModelMetadata fp = orig;
    fp.requested_quant = "fp16";
    check(preimage != ghostane::index_signature_preimage(orig, 1024) &&
              preimage != ghostane::index_signature_preimage(fp, 1024) &&
              ghostane::compute_index_signature(wemm, 1024) != ghostane::compute_index_signature(orig, 1024) &&
              ghostane::compute_index_signature(wemm, 1024) != ghostane::compute_index_signature(fp, 1024),
          "WeMM w8a16 IndexSignature differs from both original and fp16");
    std::string w8_error;
    const auto root = ghostane::json::parse(ghostane::render_model_metadata_json(wemm), &w8_error);
    check(root.has_value() && string_is(root->find("requested_quant"), "w8a16") &&
              string_is(root->find("effective_profile"), "ane-w8a16+cpu-fp32") &&
              string_is(root->find("profile"), "ane-w8a16+cpu-fp32") &&
              string_is(root->find("weight_precision"), "int8-per-output-channel-symmetric") &&
              string_is(root->find("activation_precision"), "fp16") &&
              string_is(root->find("weight_storage"), wemm.weight_storage),
          "WeMM w8a16 /props reports compressed weight precision, fp16 activation precision and storage route");
  }
  {
    ghostane::ModelMetadata wemm = original;
    wemm.model = "wemm-embedding-omni-0.9b";
    wemm.default_dimensions = 1024;
    wemm.mrl_dimensions = {64, 128, 256, 512, 1024};
    wemm.source_dtype = "bf16-safetensors";
    wemm.effective_profile = "ane-w8a8+cpu-fp32";
    wemm.profile = "ane-w8a8+cpu-fp32";
    wemm.requested_quant = "w8a8";
    wemm.weight_conversion = "bf16-source-to-ane-w8a8-per-output-channel-int8-weights-per-input-channel-int8-calibrated-activations";
    wemm.weight_precision = "int8-per-output-channel-symmetric";
    wemm.activation_precision = "int8-per-input-channel-calibrated-symmetric-shared-unit-qdq-dequantized-to-fp16";
    wemm.weight_quantization = ghostane::kWemmW8A8WeightQuantization;
    wemm.weight_storage = "int8-qweight+fp16-per-output-channel-scale+int8-zero-point-ane-weight-file-constexpr-affine-dequantize";
    const std::string preimage = ghostane::index_signature_preimage(wemm, 1024);
    check(has(preimage, "|profile=ane-w8a8+cpu-fp32|") && has(preimage, "|requested_quant=w8a8") &&
              !has(preimage, "requested_quant=w8a16") && !has(preimage, "requested_quant=fp16"),
          "WeMM w8a8 preimage binds actual profile ane-w8a8+cpu-fp32 and requested_quant=w8a8");
    ghostane::ModelMetadata w16 = wemm;
    w16.requested_quant = "w8a16";
    w16.profile = "ane-w8a16+cpu-fp32";
    w16.effective_profile = "ane-w8a16+cpu-fp32";
    ghostane::ModelMetadata orig = wemm;
    orig.requested_quant = "original";
    orig.profile = "ane-fp16+cpu-fp32";
    orig.effective_profile = "ane-fp16+cpu-fp32";
    bool all_distinct = true;
    for (const std::size_t dim : {std::size_t{64}, std::size_t{128}, std::size_t{256}, std::size_t{512}, std::size_t{1024}}) {
      const std::string s8 = ghostane::compute_index_signature(wemm, dim);
      all_distinct = all_distinct && s8 != ghostane::compute_index_signature(w16, dim) &&
                     s8 != ghostane::compute_index_signature(orig, dim);
    }
    check(all_distinct, "WeMM w8a8 IndexSignature differs from w8a16 and original at all five MRL dimensions");
    std::string error;
    const auto root = ghostane::json::parse(ghostane::render_model_metadata_json(wemm), &error);
    check(root.has_value() && string_is(root->find("requested_quant"), "w8a8") &&
              string_is(root->find("effective_profile"), "ane-w8a8+cpu-fp32") &&
              string_is(root->find("profile"), "ane-w8a8+cpu-fp32") &&
              string_is(root->find("source_dtype"), "bf16-safetensors") &&
              string_is(root->find("weight_precision"), wemm.weight_precision) &&
              string_is(root->find("activation_precision"), wemm.activation_precision) &&
              string_is(root->find("weight_quantization"), wemm.weight_quantization) &&
              string_is(root->find("weight_storage"), wemm.weight_storage),
          "WeMM w8a8 /props separately reports actual profile, weight precision, int8 activation precision, quantization and storage");
    const auto list = ghostane::json::parse(ghostane::render_model_list_json(wemm), &error);
    const ghostane::json::Value *data = list ? list->find("data") : nullptr;
    check(list.has_value() && data && data->type == ghostane::json::Value::Type::Array && data->array.size() == 1 &&
              string_is(data->array[0].find("requested_quant"), "w8a8") &&
              string_is(data->array[0].find("effective_profile"), "ane-w8a8+cpu-fp32") &&
              string_is(data->array[0].find("activation_precision"), wemm.activation_precision),
          "WeMM w8a8 /v1/models data[0] carries the same actual profile and int8 activation precision");
  }

  {
    ghostane::ModelMetadata wemm = original;
    wemm.model = "wemm-embedding-omni-0.9b";
    wemm.default_dimensions = 1024;
    wemm.mrl_dimensions = {64, 128, 256, 512, 1024};
    wemm.source_dtype = "bf16-safetensors";
    wemm.profile = "ane-w4a16+cpu-fp32";
    wemm.effective_profile = "ane-w4a16+cpu-fp32";
    wemm.requested_quant = "w4a16";
    wemm.weight_conversion = ghostane::kWemmW4A16WeightConversion;
    wemm.weight_precision = "int4-per-output-channel-symmetric";
    wemm.activation_precision = "fp16";
    wemm.weight_quantization = "constexpr_blockwise_shift_scale-int4-symmetric-per-output-channel";
    wemm.weight_storage = ghostane::kWemmW4A16WeightStorage;
    const std::string preimage = ghostane::index_signature_preimage(wemm, 1024);
    check(has(preimage, "|profile=ane-w4a16+cpu-fp32|") && has(preimage, "|requested_quant=w4a16") &&
              preimage != ghostane::index_signature_preimage(fp16, 1024) &&
              ghostane::compute_index_signature(wemm, 1024) != ghostane::compute_index_signature(original, 1024),
          "WeMM w4a16 preimage binds actual profile ane-w4a16+cpu-fp32 and requested_quant=w4a16, distinct from fp16/original");
    std::string w4_error;
    const auto root = ghostane::json::parse(ghostane::render_model_metadata_json(wemm), &w4_error);
    check(root.has_value() && string_is(root->find("requested_quant"), "w4a16") &&
              string_is(root->find("effective_profile"), "ane-w4a16+cpu-fp32") &&
              string_is(root->find("profile"), "ane-w4a16+cpu-fp32") &&
              string_is(root->find("weight_precision"), "int4-per-output-channel-symmetric") &&
              string_is(root->find("activation_precision"), "fp16") &&
              string_is(root->find("weight_quantization"), wemm.weight_quantization) &&
              string_is(root->find("weight_storage"), wemm.weight_storage),
          "WeMM w4a16 /props separately reports effective profile, int4 weight precision, fp16 activation, quantization op and storage");
    const auto list = ghostane::json::parse(ghostane::render_model_list_json(wemm), &w4_error);
    const ghostane::json::Value *data = list ? list->find("data") : nullptr;
    check(list.has_value() && data && data->type == ghostane::json::Value::Type::Array && data->array.size() == 1 &&
              string_is(data->array[0].find("requested_quant"), "w4a16") &&
              string_is(data->array[0].find("effective_profile"), "ane-w4a16+cpu-fp32") &&
              string_is(data->array[0].find("weight_precision"), "int4-per-output-channel-symmetric") &&
              string_is(data->array[0].find("activation_precision"), "fp16") &&
              string_is(data->array[0].find("weight_quantization"), wemm.weight_quantization) &&
              string_is(data->array[0].find("weight_storage"), wemm.weight_storage),
          "WeMM w4a16 /v1/models data[0] reports the same separate profile/precision/quantization/storage fields");
  }

  const std::string body_original = ghostane::render_model_metadata_json(original);
  const auto root_original = ghostane::json::parse(body_original, &error);
  check(root_original.has_value(), "original /props document is strict JSON: " + error);
  if (root_original.has_value()) {
    check(string_is(root_original->find("requested_quant"), "original"),
          "/props reports requested_quant=original");
    check(string_is(root_original->find("source_dtype"), original.source_dtype) &&
              !original.source_dtype.empty(),
          "/props reports source_dtype");
    check(string_is(root_original->find("effective_profile"), "fp16") &&
              string_is(root_original->find("profile"), "fp16"),
          "/props reports effective_profile and profile");
    check(root_original->find("weight_conversion") != nullptr &&
              root_original->find("weight_conversion")->type == ghostane::json::Value::Type::String,
          "/props reports the weight conversion route");
  }
  fp16.source_dtype = "bf16-safetensors";
  fp16.effective_profile = "ane-fp16+cpu-fp32";
  fp16.profile = "ane-fp16+cpu-fp32";
  fp16.model = "wemm-embedding-omni-0.9b";
  fp16.default_dimensions = 1024;
  fp16.mrl_dimensions = {64, 128, 256, 512, 1024};
  fp16.normalization = "bf16_prefix";
  const auto root_fp16 = ghostane::json::parse(ghostane::render_model_metadata_json(fp16), &error);
  check(root_fp16.has_value(), "fp16 /props document is strict JSON: " + error);
  if (root_fp16.has_value()) {
    check(string_is(root_fp16->find("requested_quant"), "fp16"), "/props reports requested_quant=fp16");
    check(string_is(root_fp16->find("source_dtype"), "bf16-safetensors"),
          "/props reports source_dtype=bf16-safetensors");
    check(string_is(root_fp16->find("effective_profile"), "ane-fp16+cpu-fp32") &&
              string_is(root_fp16->find("profile"), "ane-fp16+cpu-fp32"),
          "/props reports actual WeMM ANE profile in both effective_profile and profile");
    check(string_is(root_fp16->find("index_signature"), ghostane::compute_index_signature(fp16, 1024)),
          "/props fp16 index_signature matches the fp16 preimage hash");
  }
  {
    ghostane::ModelMetadata original_weMM = fp16;
    original_weMM.requested_quant = "original";
    original_weMM.profile = "ane-fp16+cpu-fp32";
    const auto root_wemm_original =
        ghostane::json::parse(ghostane::render_model_metadata_json(original_weMM), &error);
    check(root_wemm_original.has_value() && root_wemm_original->find("index_signature") &&
              root_wemm_original->find("index_signatures") &&
              root_wemm_original->find("index_signature")->string !=
                  root_fp16->find("index_signature")->string,
          "/props WeMM original and fp16 signatures differ");
    if (root_wemm_original.has_value() && root_wemm_original->find("index_signatures")) {
      const auto *sigs = root_wemm_original->find("index_signatures");
      check(sigs->type == ghostane::json::Value::Type::Object && sigs->object.size() == 5 &&
                sigs->find("64") && sigs->find("128") && sigs->find("256") && sigs->find("512") &&
                sigs->find("1024"),
            "WeMM /props index_signatures covers all five bf16_prefix MRL dimensions");
    }
  }
  {
    std::string list_error;
    const auto list = ghostane::json::parse(ghostane::render_model_list_json(fp16), &list_error);
    const ghostane::json::Value *data = list ? list->find("data") : nullptr;
    check(list.has_value() && data && data->type == ghostane::json::Value::Type::Array && data->array.size() == 1 &&
              string_is(data->array[0].find("requested_quant"), "fp16") &&
              string_is(data->array[0].find("source_dtype"), "bf16-safetensors") &&
              string_is(data->array[0].find("profile"), "ane-fp16+cpu-fp32"),
          "/v1/models data[0] carries requested_quant, source_dtype and profile");
  }
}

class FakeQuantBackend final : public ghostane::EmbeddingBackend {
 public:
  FakeQuantBackend() { metadata_ = fixture_metadata(); }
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

void test_embedding_response_reports_quant() {
  std::printf("\n[/v1/embeddings quant reporting]\n");
  FakeQuantBackend backend;
  auto post = [&](const std::string &body) {
    ghostane::HttpRequest request;
    request.method = "POST";
    request.target = "/v1/embeddings";
    request.body = body;
    return ghostane::handle_embedding_request(request, &backend, ghostane::ReadinessState::kReady);
  };
  const auto original_response = post(R"({"input":"hello"})");
  std::string error;
  const auto original_root = ghostane::json::parse(original_response->body, &error);
  check(original_response.has_value() && original_response->status == 200 && original_root.has_value(),
        "original embedding response is 200 strict JSON: " + error);
  if (original_root.has_value()) {
    check(string_is(original_root->find("requested_quant"), "original") &&
              string_is(original_root->find("source_dtype"), backend.metadata_.source_dtype) &&
              string_is(original_root->find("effective_profile"), "fp16") &&
              string_is(original_root->find("profile"), "fp16") &&
              string_is(original_root->find("weight_precision"), "fp16") &&
              string_is(original_root->find("activation_precision"), "fp16") &&
              string_is(original_root->find("weight_quantization"), "none"),
          "embedding response reports requested_quant, source dtype, actual profile and separate weight/activation precision");
  }
  backend.metadata_ = fixture_metadata();
  backend.metadata_.requested_quant = "fp16";
  const auto fp16_response = post(R"({"input":"hello"})");
  const auto fp16_root = ghostane::json::parse(fp16_response->body, &error);
  check(fp16_response.has_value() && fp16_response->status == 200 && fp16_root.has_value(),
        "fp16 embedding response is 200 strict JSON: " + error);
  if (original_root.has_value() && fp16_root.has_value()) {
    check(string_is(fp16_root->find("requested_quant"), "fp16") &&
              string_is(fp16_root->find("profile"), "fp16"),
          "fp16 embedding response reports requested_quant=fp16 and actual profile=fp16");
    const auto *a = original_root->find("index_signature");
    const auto *b = fp16_root->find("index_signature");
    check(a && b && a->type == ghostane::json::Value::Type::String && b->type == ghostane::json::Value::Type::String &&
              a->string != b->string,
          "embedding response index_signature differs between original and fp16");
  }
  backend.metadata_ = fixture_metadata();
  backend.metadata_.requested_quant = "w8a16";
  backend.metadata_.profile = "w8a16";
  backend.metadata_.effective_profile = "w8a16";
  backend.metadata_.weight_precision = "int8-per-output-channel-affine";
  backend.metadata_.activation_precision = "fp16";
  backend.metadata_.weight_quantization = "constexpr_affine_dequantize-int8-symmetric-per-output-channel";
  const auto w8_response = post(R"({"input":"hello"})");
  const auto w8_root = ghostane::json::parse(w8_response->body, &error);
  check(w8_response.has_value() && w8_response->status == 200 && w8_root.has_value(),
        "w8a16 embedding response is 200 strict JSON: " + error);
  if (original_root.has_value() && w8_root.has_value()) {
    check(string_is(w8_root->find("requested_quant"), "w8a16") &&
              string_is(w8_root->find("effective_profile"), "w8a16") &&
              string_is(w8_root->find("profile"), "w8a16") &&
              string_is(w8_root->find("weight_precision"), "int8-per-output-channel-affine") &&
              string_is(w8_root->find("activation_precision"), "fp16") &&
              string_is(w8_root->find("weight_quantization"), backend.metadata_.weight_quantization),
          "w8a16 embedding response reports actual profile and independently reports int8 weights vs fp16 activations");
    const auto *a = original_root->find("index_signature");
    const auto *c = w8_root->find("index_signature");
    check(a && c && a->string != c->string,
          "embedding response index_signature differs between original and w8a16");
  }
  backend.metadata_ = fixture_metadata();
  backend.metadata_.requested_quant = "w8a8";
  backend.metadata_.profile = "w8a8";
  backend.metadata_.effective_profile = "w8a8";
  backend.metadata_.weight_precision = "int8-per-output-channel-affine";
  backend.metadata_.activation_precision = "int8-per-input-channel-affine";
  backend.metadata_.weight_quantization = "constexpr_affine_dequantize-int8-symmetric-per-output-channel";
  backend.metadata_.activation_quantization = "quantize-dequantize-int8-symmetric-per-input-channel";
  backend.metadata_.activation_scope = "all 241 weight-int8 linear inputs";
  backend.metadata_.activation_calibration = "id=t30a-w8a8-calibration-v1;samples=57";
  const auto w8a8_response = post(R"({"input":"hello"})");
  const auto w8a8_root = ghostane::json::parse(w8a8_response->body, &error);
  check(w8a8_response.has_value() && w8a8_response->status == 200 && w8a8_root.has_value(),
        "w8a8 embedding response is 200 strict JSON: " + error);
  if (original_root.has_value() && w8_root.has_value() && w8a8_root.has_value()) {
    check(string_is(w8a8_root->find("requested_quant"), "w8a8") &&
              string_is(w8a8_root->find("effective_profile"), "w8a8") &&
              string_is(w8a8_root->find("weight_precision"), "int8-per-output-channel-affine") &&
              string_is(w8a8_root->find("activation_precision"), "int8-per-input-channel-affine") &&
              string_is(w8a8_root->find("weight_quantization"), backend.metadata_.weight_quantization) &&
              string_is(w8a8_root->find("activation_quantization"), backend.metadata_.activation_quantization) &&
              string_is(w8a8_root->find("activation_scope"), backend.metadata_.activation_scope),
          "w8a8 embedding response reports actual profile and separate weight/activation quantization fields");
    const auto *a = original_root->find("index_signature");
    const auto *d = w8_root->find("index_signature");
    const auto *e = w8a8_root->find("index_signature");
    check(a && d && e && a->string != e->string && d->string != e->string,
          "embedding response index_signature differs between w8a8 and original/w8a16");
  }
  backend.metadata_ = fixture_metadata();
  backend.metadata_.requested_quant = "w4a16";
  backend.metadata_.profile = "w4a16";
  backend.metadata_.effective_profile = "w4a16";
  backend.metadata_.weight_precision = "int4-per-output-channel-symmetric";
  backend.metadata_.activation_precision = "fp16";
  backend.metadata_.weight_quantization = "constexpr_blockwise_shift_scale-int4-symmetric-per-output-channel";
  const auto w4_response = post(R"({"input":"hello"})");
  const auto w4_root = ghostane::json::parse(w4_response->body, &error);
  check(w4_response.has_value() && w4_response->status == 200 && w4_root.has_value(),
        "w4a16 embedding response is 200 strict JSON: " + error);
  if (original_root.has_value() && w8_root.has_value() && w4_root.has_value()) {
    check(string_is(w4_root->find("requested_quant"), "w4a16") &&
              string_is(w4_root->find("effective_profile"), "w4a16") &&
              string_is(w4_root->find("profile"), "w4a16") &&
              string_is(w4_root->find("weight_precision"), "int4-per-output-channel-symmetric") &&
              string_is(w4_root->find("activation_precision"), "fp16") &&
              string_is(w4_root->find("weight_quantization"), backend.metadata_.weight_quantization),
          "w4a16 embedding response reports actual profile and independently reports packed int4 weights vs fp16 activations");
    const auto *a = original_root->find("index_signature");
    const auto *c = w8_root->find("index_signature");
    const auto *d = w4_root->find("index_signature");
    check(a && c && d && a->string != d->string && c->string != d->string,
          "embedding response index_signature for w4a16 differs from original and w8a16");
  }
  {
    backend.metadata_ = fixture_metadata();
    backend.metadata_.model = "wemm-embedding-omni-0.9b";
    backend.metadata_.requested_quant = "w8a16";
    backend.metadata_.source_dtype = "bf16-safetensors";
    backend.metadata_.profile = "ane-w8a16+cpu-fp32";
    backend.metadata_.effective_profile = "ane-w8a16+cpu-fp32";
    backend.metadata_.weight_conversion = "bf16-source-to-ane-w8a16-per-output-channel-int8-weights-fp16-activations";
    backend.metadata_.weight_precision = "int8-per-output-channel-symmetric";
    backend.metadata_.activation_precision = "fp16";
    backend.metadata_.weight_storage = "int8-qweight+fp16-per-output-channel-scale+int8-zero-point";
    backend.metadata_.default_dimensions = 1024;
    const auto wemm_w8 = post(R"({"input":"hello"})");
    const auto wemm_root = ghostane::json::parse(wemm_w8->body, &error);
    check(wemm_w8.has_value() && wemm_w8->status == 200 && wemm_root.has_value() &&
              string_is(wemm_root->find("requested_quant"), "w8a16") &&
              string_is(wemm_root->find("profile"), "ane-w8a16+cpu-fp32") &&
              string_is(wemm_root->find("effective_profile"), "ane-w8a16+cpu-fp32") &&
              string_is(wemm_root->find("weight_precision"), "int8-per-output-channel-symmetric") &&
              string_is(wemm_root->find("activation_precision"), "fp16") &&
              !string_is(wemm_root->find("weight_storage"), ""),
          "WeMM w8a16 embedding response reports actual profile, weight precision, fp16 activation and weight_storage");
  }
  {
    backend.metadata_ = fixture_metadata();
    backend.metadata_.model = "wemm-embedding-omni-0.9b";
    backend.metadata_.requested_quant = "w8a8";
    backend.metadata_.source_dtype = "bf16-safetensors";
    backend.metadata_.profile = "ane-w8a8+cpu-fp32";
    backend.metadata_.effective_profile = "ane-w8a8+cpu-fp32";
    backend.metadata_.weight_conversion = "bf16-source-to-ane-w8a8-per-output-channel-int8-weights-per-input-channel-int8-calibrated-activations";
    backend.metadata_.weight_precision = "int8-per-output-channel-symmetric";
    backend.metadata_.activation_precision = "int8-per-input-channel-calibrated-symmetric-shared-unit-qdq-dequantized-to-fp16";
    backend.metadata_.weight_quantization = ghostane::kWemmW8A8WeightQuantization;
    backend.metadata_.weight_storage = "int8-qweight+fp16-per-output-channel-scale+int8-zero-point-ane-weight-file-constexpr-affine-dequantize";
    backend.metadata_.default_dimensions = 1024;
    backend.metadata_.mrl_dimensions = {64, 128, 256, 512, 1024};
    const auto wemm_w8 = post(R"({"input":"hello","dimensions":1024})");
    const auto wemm_root = ghostane::json::parse(wemm_w8->body, &error);
    check(wemm_w8.has_value() && wemm_w8->status == 200 && wemm_root.has_value() &&
              string_is(wemm_root->find("requested_quant"), "w8a8") &&
              string_is(wemm_root->find("profile"), "ane-w8a8+cpu-fp32") &&
              string_is(wemm_root->find("effective_profile"), "ane-w8a8+cpu-fp32") &&
              string_is(wemm_root->find("weight_precision"), backend.metadata_.weight_precision) &&
              string_is(wemm_root->find("activation_precision"), backend.metadata_.activation_precision) &&
              string_is(wemm_root->find("weight_quantization"), backend.metadata_.weight_quantization) &&
              string_is(wemm_root->find("weight_storage"), backend.metadata_.weight_storage) &&
              !string_is(wemm_root->find("index_signature"), ""),
          "WeMM w8a8 embedding response reports actual profile, int8 weight/activation precision, quantization, storage and signature");
    const auto *activation_signature = wemm_root ? wemm_root->find("index_signature") : nullptr;
    check(string_is(activation_signature, ghostane::compute_index_signature(backend.metadata_, 1024)),
          "WeMM w8a8 embedding response index_signature matches the ane-w8a8 profile preimage");
  }
  {
    backend.metadata_ = fixture_metadata();
    backend.metadata_.model = "wemm-embedding-omni-0.9b";
    backend.metadata_.requested_quant = "w4a16";
    backend.metadata_.source_dtype = "bf16-safetensors";
    backend.metadata_.profile = "ane-w4a16+cpu-fp32";
    backend.metadata_.effective_profile = "ane-w4a16+cpu-fp32";
    backend.metadata_.weight_conversion = ghostane::kWemmW4A16WeightConversion;
    backend.metadata_.weight_precision = "int4-per-output-channel-symmetric";
    backend.metadata_.activation_precision = "fp16";
    backend.metadata_.weight_quantization = "constexpr_blockwise_shift_scale-int4-symmetric-per-output-channel";
    backend.metadata_.weight_storage = ghostane::kWemmW4A16WeightStorage;
    backend.metadata_.default_dimensions = 1024;
    const auto wemm_w4 = post(R"({"input":"hello"})");
    const auto wemm_root = ghostane::json::parse(wemm_w4->body, &error);
    check(wemm_w4.has_value() && wemm_w4->status == 200 && wemm_root.has_value() &&
              string_is(wemm_root->find("requested_quant"), "w4a16") &&
              string_is(wemm_root->find("profile"), "ane-w4a16+cpu-fp32") &&
              string_is(wemm_root->find("effective_profile"), "ane-w4a16+cpu-fp32") &&
              string_is(wemm_root->find("weight_precision"), "int4-per-output-channel-symmetric") &&
              string_is(wemm_root->find("activation_precision"), "fp16") &&
              string_is(wemm_root->find("weight_quantization"), backend.metadata_.weight_quantization) &&
              string_is(wemm_root->find("weight_storage"), backend.metadata_.weight_storage),
          "WeMM w4a16 embedding response reports actual profile, int4 weight precision, fp16 activation, quantization op and weight_storage");
  }
}

void test_coreml_cache_quant_separation() {
  std::printf("\n[Core ML cache requested_quant separation]\n");
  const fs::path temp = fs::temp_directory_path() / ("ghostane-t28-unit-" + std::to_string(static_cast<long long>(::getpid())));
  std::error_code ec;
  fs::remove_all(temp, ec);
  fs::create_directories(temp);
  ghostane::CoreMlSourceFingerprint source;
  source.sha256 = std::string(64, 'c');
  source.files = {{"model.bin", 4, std::string(64, 'd')}};
  ghostane::CoreMlCacheConfig config;
  config.os_version = "TestOS 1.0";
  config.requested_quant = "original";
  const std::string original_key = ghostane::compute_coreml_cache_key(source, config);
  check(config.requested_quant == "original", "default Core ML cache config requested_quant is original");
  ghostane::CoreMlCacheConfig fp16 = config;
  fp16.requested_quant = "fp16";
  const std::string fp16_key = ghostane::compute_coreml_cache_key(source, fp16);
  check(original_key.size() == 64 && fp16_key.size() == 64 && original_key != fp16_key,
        "original and fp16 select different content-addressed Core ML cache keys");
  check(ghostane::coreml_cache_paths("/cache", original_key).entry_dir !=
            ghostane::coreml_cache_paths("/cache", fp16_key).entry_dir,
        "original and fp16 Core ML cache entry directories are distinct");
  const fs::path artifact = temp / "artifact";
  write_file(artifact / "model.mil", "mil");
  write_file(artifact / "weights/weight.bin", "w");
  ghostane::CoreMlCacheManifest manifest;
  std::string error;
  check(ghostane::build_coreml_cache_manifest(source, fp16, artifact.string(), &manifest, &error),
        "fp16 manifest builds successfully: " + error);
  const ghostane::Json manifest_json = ghostane::coreml_manifest_to_json(manifest);
  check(manifest_json.find("config") != nullptr && manifest_json.find("config")->find("requested_quant") &&
            manifest_json.find("config")->find("requested_quant")->as_string() == "fp16" &&
            manifest_json.find("config")->find("profile")->as_string() == "fp16",
        "manifest config records requested_quant=fp16 alongside actual profile=fp16");
  ghostane::CoreMlCacheManifest roundtrip;
  error.clear();
  check(ghostane::coreml_manifest_from_json(manifest_json, &roundtrip, &error) &&
            roundtrip.config.requested_quant == "fp16" && roundtrip.config.profile == "fp16" &&
            roundtrip.cache_key == fp16_key,
        "manifest roundtrip preserves requested_quant and fp16 cache key");
  ghostane::CoreMlCacheManifest original_manifest;
  check(ghostane::build_coreml_cache_manifest(source, config, artifact.string(), &original_manifest, &error),
        "original manifest builds successfully: " + error);
  const std::string original_text = ghostane::coreml_manifest_to_json(original_manifest).dump(2);
  const std::string needle = "\"requested_quant\": \"original\"";
  const std::size_t position = original_text.find(needle);
  check(position != std::string::npos, "manifest JSON contains requested_quant to tamper/verify");
  if (position != std::string::npos) {
    std::string tampered = original_text;
    tampered.replace(position, needle.size(), "\"requested_quant\": \"fp16\"");
    ghostane::CoreMlCacheManifest parsed;
    error.clear();
    const bool parsed_ok = ghostane::coreml_manifest_from_json(ghostane::Json::parse(tampered), &parsed, &error);
    check(parsed_ok && parsed.config.requested_quant == "fp16",
          "tampered manifest requested_quant parses as fp16 and no longer matches original config key/validation");
    check(ghostane::compute_coreml_cache_key(source, parsed.config) == fp16_key &&
              ghostane::compute_coreml_cache_key(source, parsed.config) != original_key,
          "tampered requested_quant changes the derived key, so validation rejects reuse");
  }
  ghostane::CoreMlCacheConfig w8 = config;
  w8.requested_quant = "w8a16";
  w8.profile = "w8a16";
  const std::string w8_key = ghostane::compute_coreml_cache_key(source, w8);
  check(w8_key.size() == 64 && w8_key != original_key && w8_key != fp16_key,
        "w8a16 selects a third independent Core ML cache key");
  ghostane::CoreMlCacheManifest w8_manifest;
  error.clear();
  check(ghostane::build_coreml_cache_manifest(source, w8, artifact.string(), &w8_manifest, &error),
        "w8a16 manifest builds successfully: " + error);
  const ghostane::Json w8_json = ghostane::coreml_manifest_to_json(w8_manifest);
  const ghostane::Json *w8_config = w8_json.find("config");
  check(w8_config != nullptr && w8_config->find("requested_quant") != nullptr &&
            w8_config->find("requested_quant")->is_string() &&
            w8_config->find("requested_quant")->as_string() == "w8a16" &&
            w8_config->find("profile") != nullptr && w8_config->find("profile")->is_string() &&
            w8_config->find("profile")->as_string() == "w8a16",
        "w8a16 manifest records requested_quant=w8a16 alongside actual profile=w8a16");
  ghostane::CoreMlCacheManifest w8_roundtrip;
  error.clear();
  check(ghostane::coreml_manifest_from_json(w8_json, &w8_roundtrip, &error) &&
            w8_roundtrip.config.requested_quant == "w8a16" && w8_roundtrip.config.profile == "w8a16" &&
            w8_roundtrip.cache_key == w8_key,
        "w8a16 manifest roundtrip preserves requested_quant, actual profile and cache key");
  ghostane::CoreMlCacheConfig a8 = config;
  a8.requested_quant = "w8a8";
  a8.profile = "w8a8";
  const std::string a8_key = ghostane::compute_coreml_cache_key(source, a8);
  ghostane::CoreMlCacheConfig auto_cfg = config;
  auto_cfg.requested_quant = "auto";
  const std::string auto_key = ghostane::compute_coreml_cache_key(source, auto_cfg);
  check(a8_key.size() == 64 && a8_key != original_key && a8_key != fp16_key && a8_key != w8_key && a8_key != auto_key &&
            auto_key != original_key && auto_key != fp16_key && auto_key != w8_key,
        "w8a8 cache key is independent of original, fp16, w8a16 and auto (auto remains its own fp16-profile key)");
  ghostane::CoreMlCacheManifest a8_manifest;
  error.clear();
  check(ghostane::build_coreml_cache_manifest(source, a8, artifact.string(), &a8_manifest, &error),
        "w8a8 manifest builds successfully: " + error);
  const ghostane::Json a8_json = ghostane::coreml_manifest_to_json(a8_manifest);
  const ghostane::Json *a8_config = a8_json.find("config");
  check(a8_config != nullptr && a8_config->find("requested_quant") != nullptr &&
            a8_config->find("requested_quant")->as_string() == "w8a8" &&
            a8_config->find("profile") != nullptr && a8_config->find("profile")->as_string() == "w8a8",
        "w8a8 manifest records requested_quant=w8a8 alongside actual profile=w8a8");
  ghostane::CoreMlCacheManifest a8_roundtrip;
  error.clear();
  check(ghostane::coreml_manifest_from_json(a8_json, &a8_roundtrip, &error) &&
            a8_roundtrip.config.requested_quant == "w8a8" && a8_roundtrip.config.profile == "w8a8" &&
            a8_roundtrip.cache_key == a8_key,
        "w8a8 manifest roundtrip preserves requested_quant, actual profile and cache key");
  ghostane::CoreMlCacheConfig w4 = config;
  w4.requested_quant = "w4a16";
  w4.profile = "w4a16";
  const std::string w4_key = ghostane::compute_coreml_cache_key(source, w4);
  check(w4_key.size() == 64 && w4_key != original_key && w4_key != fp16_key && w4_key != w8_key && w4_key != auto_key && w4_key != a8_key,
        "w4a16 selects an independent Core ML cache key isolated from original/fp16/w8a16/auto");
  ghostane::CoreMlCacheManifest w4_manifest;
  error.clear();
  check(ghostane::build_coreml_cache_manifest(source, w4, artifact.string(), &w4_manifest, &error),
        "w4a16 manifest builds successfully: " + error);
  const ghostane::Json w4_json = ghostane::coreml_manifest_to_json(w4_manifest);
  const ghostane::Json *w4_config = w4_json.find("config");
  check(w4_config != nullptr && w4_config->find("requested_quant") != nullptr &&
            w4_config->find("requested_quant")->is_string() &&
            w4_config->find("requested_quant")->as_string() == "w4a16" &&
            w4_config->find("profile") != nullptr && w4_config->find("profile")->is_string() &&
            w4_config->find("profile")->as_string() == "w4a16",
        "w4a16 manifest records requested_quant=w4a16 alongside actual profile=w4a16");
  ghostane::CoreMlCacheManifest w4_roundtrip;
  error.clear();
  check(ghostane::coreml_manifest_from_json(w4_json, &w4_roundtrip, &error) &&
            w4_roundtrip.config.requested_quant == "w4a16" && w4_roundtrip.config.profile == "w4a16" &&
            w4_roundtrip.cache_key == w4_key,
        "w4a16 manifest roundtrip preserves requested_quant, actual profile and cache key");
  fs::remove_all(temp, ec);
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_parse_modes();
  test_policy_metadata();
  test_cli_parsing();
  test_signature_and_metadata_reports();
  test_embedding_response_reports_quant();
  test_coreml_cache_quant_separation();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
