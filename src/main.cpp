#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <pwd.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

#include "cli.h"
#include "coreai_cache.h"
#include "coreml_cache.h"
#include "embedding_http.h"
#include "gemma_audio.h"
#include "gemma_embedding.h"
#include "gemma_gguf_converter.h"
#include "gemma_vision.h"
#include "gemma_safetensors_converter.h"
#include "gguf.h"
#include "health.h"
#include "http_auth.h"
#include "http_server.h"
#include "json_dom.h"
#include "metrics.h"
#include "model_metadata.h"
#include "pooling.h"
#include "quant_selection.h"
#include "readiness.h"
#include "self_check.h"
#include "signals.h"
#include "tokenizer.h"
#include "tokenizer_http.h"
#include "wemm_chunk_check.h"
#include "wemm_embedding.h"
#include "wemm_gguf_audio.h"
#include "wemm_gguf_source.h"
#include "wemm_model.h"
#include "wemm_vision_gguf.h"

namespace {

ghostane::CacheDirResolution resolve_cache_root_for_cli(const ghostane::CliOptions &options) {
  ghostane::CacheDirInputs inputs;
  inputs.cli_cache_dir = options.cache_dir;
  if (const char *env = std::getenv("GHOST_ANE_EMBED_CACHE_DIR"); env != nullptr && *env != '\0') {
    inputs.env_cache_dir = env;
  }
  if (const char *home = std::getenv("HOME"); home != nullptr && *home != '\0') {
    inputs.home = home;
  }
  if (const passwd *entry = ::getpwuid(::getuid()); entry != nullptr && entry->pw_dir != nullptr) {
    inputs.passwd_home = entry->pw_dir;
  }
  return ghostane::resolve_cache_directory(inputs);
}

void print_pack_report(const ghostane::Json &report) {
  const std::string text = report.dump(2);
  std::fputs(text.c_str(), stdout);
  std::fputc('\n', stdout);
  std::fflush(stdout);
}

ghostane::Json pack_error_report(const std::string &backend, const std::string &model_source,
                                 const ghostane::CacheDirResolution &cache, const std::string &error,
                                 double process_ms) {
  ghostane::Json report = ghostane::Json::object();
  report.set("mode", ghostane::Json("pack-only"));
  report.set("status", ghostane::Json("error"));
  report.set("valid", ghostane::Json(false));
  report.set("pack_complete", ghostane::Json(false));
  report.set("listened", ghostane::Json(false));
  report.set("backend", ghostane::Json(backend));
  report.set("model_source", ghostane::Json(model_source));
  report.set("cache_root", ghostane::Json(cache.path));
  report.set("cache_root_source", ghostane::Json(cache.source));
  report.set("error", ghostane::Json(error));
  ghostane::Json timings = ghostane::Json::object();
  timings.set("process", ghostane::Json(process_ms));
  report.set("timings_ms", std::move(timings));
  return report;
}

ghostane::Json gemma_pack_report(const ghostane::CacheDirResolution &cache_resolution,
                                 const std::string &model_source,
                                 const ghostane::GemmaEmbeddingEngine &loaded, double process_ms) {
  const ghostane::GemmaEmbeddingInfo &info = loaded.info();
  const ghostane::ModelMetadata &md = loaded.metadata();
  const ghostane::CoreMlCachePaths cache_paths = ghostane::coreml_cache_paths(cache_resolution.path, info.cache_key);
  ghostane::Json report = ghostane::Json::object();
  report.set("mode", ghostane::Json("pack-only"));
  report.set("status", ghostane::Json("ok"));
  report.set("valid", ghostane::Json(true));
  report.set("pack_complete", ghostane::Json(true));
  report.set("integrity_verified", ghostane::Json(info.pack_verified));
  report.set("integrity_reason", ghostane::Json(info.pack_validation_reason));
  report.set("listened", ghostane::Json(false));
  report.set("backend", ghostane::Json("coreml-gemma"));
  report.set("model", ghostane::Json(info.model_name));
  report.set("model_source", ghostane::Json(model_source));
  report.set("source_kind", ghostane::Json(info.gguf_mode ? "gguf" : (info.raw_safetensors_mode ? "safetensors" : "compatible-package")));
  report.set("cache_root", ghostane::Json(cache_resolution.path));
  report.set("cache_root_source", ghostane::Json(cache_resolution.source));
  report.set("cache_key", ghostane::Json(info.cache_key));
  report.set("source_fingerprint", ghostane::Json(info.cache_source_fingerprint));
  report.set("cache_entry_dir", ghostane::Json(cache_paths.entry_dir));
  report.set("manifest_path", ghostane::Json(info.cache_manifest_path));
  report.set("artifact_path", ghostane::Json(info.compiled_model_path));
  report.set("cache_decision", ghostane::Json(info.cache_decision));
  report.set("cache_action", ghostane::Json(info.cache_action));
  report.set("cache_reason", ghostane::Json(info.cache_reason));
  report.set("compile_calls", ghostane::Json(info.cache_compile_calls));
  report.set("conversion_calls", ghostane::Json(info.conversion_calls));
  report.set("reused", ghostane::Json(info.cache_decision == "hit" && info.cache_compile_calls == 0 &&
                                     info.conversion_calls == 0));
  report.set("function_name", ghostane::Json(info.function_name));
  report.set("bucket_tokens", ghostane::Json(static_cast<long long>(info.bucket_tokens)));
  report.set("compute_units", ghostane::Json(info.cache_compute_units));
  report.set("profile", ghostane::Json(info.cache_profile));
  report.set("requested_quant", ghostane::Json(md.requested_quant));
  report.set("effective_profile", ghostane::Json(md.effective_profile));
  report.set("source_dtype", ghostane::Json(md.source_dtype));
  report.set("weight_conversion", ghostane::Json(md.weight_conversion));
  report.set("weight_precision", ghostane::Json(md.weight_precision));
  report.set("activation_precision", ghostane::Json(md.activation_precision));
  report.set("weight_quantization", ghostane::Json(md.weight_quantization));
  if (!md.activation_quantization.empty() && md.activation_quantization != "none") {
    report.set("activation_quantization", ghostane::Json(md.activation_quantization));
  }
  if (!md.activation_scope.empty()) report.set("activation_scope", ghostane::Json(md.activation_scope));
  if (!md.activation_calibration.empty()) {
    report.set("activation_calibration", ghostane::Json(md.activation_calibration));
  }
  if (info.affine_dequantize_ops != 0) {
    ghostane::Json quant = ghostane::Json::object();
    quant.set("source_tensors", ghostane::Json(static_cast<long long>(info.quantized_source_tensors)));
    quant.set("source_elements", ghostane::Json(static_cast<long long>(info.quantized_source_elements)));
    quant.set("affine_dequantize_ops", ghostane::Json(static_cast<long long>(info.affine_dequantize_ops)));
    quant.set("int8_payload_bytes", ghostane::Json(static_cast<long long>(info.int8_weight_payload_bytes)));
    quant.set("scale_bytes", ghostane::Json(static_cast<long long>(info.scale_bytes)));
    quant.set("logical_zero_point_bytes", ghostane::Json(static_cast<long long>(info.logical_zero_point_bytes)));
    quant.set("zero_rows", ghostane::Json(static_cast<long long>(info.zero_weight_rows)));
    quant.set("clipped_values", ghostane::Json(static_cast<long long>(info.clipped_weight_values)));
    quant.set("max_abs_dequantization_error", ghostane::Json(info.max_abs_quantization_error));
    quant.set("rms_dequantization_error", ghostane::Json(info.rms_quantization_error));
    if (info.activation_quantize_ops != 0) {
      quant.set("activation_quantize_ops", ghostane::Json(static_cast<long long>(info.activation_quantize_ops)));
      quant.set("activation_dequantize_ops", ghostane::Json(static_cast<long long>(info.activation_dequantize_ops)));
      quant.set("activation_quantized_linear_ops",
                ghostane::Json(static_cast<long long>(info.activation_quantized_linear_ops)));
      quant.set("activation_total_weight_linear_ops",
                ghostane::Json(static_cast<long long>(info.activation_total_weight_linear_ops)));
      quant.set("activation_scale_channels", ghostane::Json(static_cast<long long>(info.activation_scale_channels)));
      quant.set("activation_scale_bytes", ghostane::Json(static_cast<long long>(info.activation_scale_bytes)));
      quant.set("activation_logical_zero_point_bytes",
                ghostane::Json(static_cast<long long>(info.activation_logical_zero_point_bytes)));
    }
    report.set("quantization", std::move(quant));
  }
  if (info.blockwise_shift_scale_ops != 0) {
    ghostane::Json quant = ghostane::Json::object();
    quant.set("scheme", ghostane::Json("w4a16"));
    quant.set("op", ghostane::Json("constexpr_blockwise_shift_scale"));
    quant.set("granularity", ghostane::Json("per-output-channel"));
    quant.set("block_size", ghostane::Json("input_features"));
    quant.set("scale_shape", ghostane::Json("[out, 1]"));
    quant.set("axis", ghostane::Json(0));
    quant.set("packed_dtype", ghostane::Json("int4"));
    quant.set("nibble_order", ghostane::Json("low-nibble-first"));
    quant.set("source_tensors", ghostane::Json(static_cast<long long>(info.quantized_source_tensors)));
    quant.set("source_elements", ghostane::Json(static_cast<long long>(info.quantized_source_elements)));
    quant.set("blocks", ghostane::Json(static_cast<long long>(info.int4_blocks)));
    quant.set("blockwise_shift_scale_ops", ghostane::Json(static_cast<long long>(info.blockwise_shift_scale_ops)));
    quant.set("packed_int4_payload_bytes", ghostane::Json(static_cast<long long>(info.packed_int4_payload_bytes)));
    quant.set("scale_bytes", ghostane::Json(static_cast<long long>(info.scale_bytes)));
    quant.set("zero_blocks", ghostane::Json(static_cast<long long>(info.zero_weight_blocks)));
    quant.set("clipped_values", ghostane::Json(static_cast<long long>(info.clipped_weight_values)));
    quant.set("max_abs_dequantization_error", ghostane::Json(info.max_abs_quantization_error));
    quant.set("rms_dequantization_error", ghostane::Json(info.rms_quantization_error));
    report.set("quantization", std::move(quant));
  }
  report.set("output_dimensions", ghostane::Json(static_cast<long long>(md.default_dimensions)));
  ghostane::Json mrl = ghostane::Json::array();
  for (const std::size_t dimension : md.mrl_dimensions) {
    mrl.push(ghostane::Json(static_cast<long long>(dimension)));
  }
  report.set("mrl_dimensions", std::move(mrl));
  ghostane::Json modalities = ghostane::Json::array();
  for (const std::string &modality : md.modalities) modalities.push(ghostane::Json(modality));
  report.set("modalities", std::move(modalities));
  report.set("weight_source_sha256", ghostane::Json(md.weight_source_sha256));
  if (!md.media_sources.empty()) {
    ghostane::Json media_sources = ghostane::Json::object();
    for (const ghostane::MediaSourceStatus &source : md.media_sources) {
      ghostane::Json entry = ghostane::Json::object();
      entry.set("available", ghostane::Json(source.available));
      entry.set("source", ghostane::Json(source.source));
      entry.set("package", ghostane::Json(source.package_path));
      entry.set("function", ghostane::Json(source.function_name));
      entry.set("detail", ghostane::Json(source.detail));
      media_sources.set(source.name, std::move(entry));
    }
    report.set("media_sources", std::move(media_sources));
  }
  ghostane::Json prepared = ghostane::Json::array();
  prepared.push(ghostane::Json("text"));
  report.set("prepared_towers", std::move(prepared));
  ghostane::Json lazy = ghostane::Json::array();
  if (info.vision_available) lazy.push(ghostane::Json("vision"));
  if (info.audio_available) lazy.push(ghostane::Json("audio"));
  report.set("lazy_media_towers", std::move(lazy));
  report.set("vision_available", ghostane::Json(info.vision_available));
  report.set("audio_available", ghostane::Json(info.audio_available));
  report.set("os_version", ghostane::Json(info.cache_os_version));
  ghostane::Json plan = ghostane::Json::object();
  plan.set("summary", ghostane::Json(info.compute_plan_summary));
  plan.set("ops", ghostane::Json(static_cast<long long>(info.compute_plan_ops)));
  plan.set("neural_engine_ops", ghostane::Json(static_cast<long long>(info.compute_plan_neural_engine_ops)));
  plan.set("neural_engine_weight", ghostane::Json(info.compute_plan_neural_engine_weight));
  plan.set("unassigned_ops", ghostane::Json(static_cast<long long>(info.compute_plan_unassigned_ops)));
  plan.set("unassigned_weight", ghostane::Json(info.compute_plan_unassigned_weight));
  report.set("compute_plan", std::move(plan));
  ghostane::Json timings = ghostane::Json::object();
  timings.set("validate", ghostane::Json(info.cache_validate_ms));
  timings.set("conversion", ghostane::Json(info.conversion_ms));
  timings.set("compile", ghostane::Json(info.cache_compile_ms));
  timings.set("load", ghostane::Json(info.cache_load_ms));
  timings.set("total", ghostane::Json(info.cache_total_ms));
  timings.set("process", ghostane::Json(process_ms));
  report.set("timings_ms", std::move(timings));
  return report;
}

void log_gemma_pack_success(const ghostane::GemmaEmbeddingEngine &loaded) {
  const ghostane::GemmaEmbeddingInfo &info = loaded.info();
  std::fprintf(stderr,
               "%s: pack-only ok backend=coreml-gemma model=%s key=%s decision=%s action=%s compile_calls=%d "
               "integrity_verified=true manifest=%s artifact=%s\n",
               ghostane::kProgramName, info.model_name.c_str(), info.cache_key.c_str(),
               info.cache_decision.c_str(), info.cache_action.c_str(), info.cache_compile_calls,
               info.cache_manifest_path.c_str(), info.compiled_model_path.c_str());
}


// T13b --pack-only: prepare and integrity-verify reusable model artifacts in
// the selected cache root, print one structured JSON report to stdout and exit
// without constructing an HTTP server or binding/listening on any port.
int run_pack_only(const ghostane::CliOptions &options) {
  using Clock = std::chrono::steady_clock;
  const auto process_start = Clock::now();
  auto elapsed_ms = [&]() {
    return std::chrono::duration<double, std::milli>(Clock::now() - process_start).count();
  };
  const ghostane::CacheDirResolution cache_resolution = resolve_cache_root_for_cli(options);
  std::fprintf(stderr, "%s: pack-only cache root: %s (source=%s)\n", ghostane::kProgramName,
               cache_resolution.path.c_str(), cache_resolution.source.c_str());
  const std::string &model_source = options.model;
  auto fail_report = [&](const std::string &backend, const std::string &message) -> int {
    print_pack_report(pack_error_report(backend, model_source, cache_resolution, message, elapsed_ms()));
    std::fprintf(stderr, "%s: pack-only failed: %s\n", ghostane::kProgramName, message.c_str());
    return 1;
  };
  std::error_code ec;
  const bool is_directory = std::filesystem::is_directory(model_source, ec);
  std::string backend = "coreml-gemma";
  auto run_wemm_pack_only = [&](bool gguf_source) -> int {
    backend = "wemm-ane";

    std::string error;
    if (!options.mmproj.empty() && !gguf_source) {
      return fail_report("wemm-ane", "option '--mmproj' is only supported for EmbeddingGemma 2 models and "
                                     "WeMM GGUF text packs; WeMM safetensors directories already carry their vision/audio weights");
    }
    if (!options.audio_mmproj.empty() && !gguf_source) {
      return fail_report("wemm-ane", "option '--audio-mmproj' is only supported for WeMM GGUF text packs; "
                                     "WeMM safetensors directories already carry their vision/audio weights");
    }
    const bool valid = gguf_source ? ghostane::validate_wemm_gguf_file(model_source, &error)
                                   : ghostane::validate_wemm_model_directory(model_source, &error);
    if (!valid) return fail_report("wemm-ane", error);
    if (gguf_source && (!options.mmproj.empty() || !options.audio_mmproj.empty())) {
      ghostane::WemmGgufCompanions companions;
      if (!ghostane::resolve_wemm_gguf_companions(options.mmproj, options.audio_mmproj, &companions, &error)) {
        return fail_report("wemm-ane", error);
      }
    }
    ghostane::WemmEmbeddingOptions wemm_options;
    wemm_options.model_dir = model_source;
    wemm_options.mmproj = options.mmproj;
    wemm_options.audio_mmproj = options.audio_mmproj;
    wemm_options.cache_dir = cache_resolution.path;
    wemm_options.quant = options.ane_quant;
    std::shared_ptr<const ghostane::WemmEmbeddingEngine> loaded =
        ghostane::WemmEmbeddingEngine::load(wemm_options, &error);
    if (!loaded) return fail_report("wemm-ane", error);
    const ghostane::WemmEmbeddingInfo &info = loaded->info();
    const ghostane::WemmPrepareStats &prepare = info.prepare;
    const bool cache_reusable =
        prepare.cache_enabled && (prepare.cache_hit || prepare.cache_status == "miss_prepared");
    const std::string manifest_path =
        prepare.cache_dir.empty() ? std::string() : prepare.cache_dir + "/manifest.json";
    std::error_code manifest_ec;
    const bool manifest_present =
        !manifest_path.empty() && std::filesystem::is_regular_file(manifest_path, manifest_ec);
    if (!cache_reusable || !manifest_present) {
      std::error_code remove_ec;
      if (!manifest_path.empty()) std::filesystem::remove(manifest_path, remove_ec);
      return fail_report("wemm-ane", "prepared WeMM weight cache is incomplete or unavailable: cache_enabled=" +
                                         std::string(prepare.cache_enabled ? "true" : "false") +
                                         " cache_status=" + prepare.cache_status +
                                         (manifest_present ? "" : " (manifest missing)"));
    }
    const ghostane::ModelMetadata &md = loaded->metadata();
    ghostane::Json report = ghostane::Json::object();
    report.set("mode", ghostane::Json("pack-only"));
    report.set("status", ghostane::Json("ok"));
    report.set("valid", ghostane::Json(true));
    report.set("pack_complete", ghostane::Json(true));
    report.set("integrity_verified", ghostane::Json(true));
    report.set("integrity_reason", ghostane::Json("WeMM weight-repack cache manifest verified/published (cache_status=" + prepare.cache_status + ")"));
    report.set("listened", ghostane::Json(false));
    report.set("backend", ghostane::Json("wemm-ane"));
    report.set("model", ghostane::Json(info.model_name));
    report.set("model_source", ghostane::Json(model_source));
    report.set("source_kind", ghostane::Json(gguf_source ? "wemm-gguf" : "wemm-safetensors"));
    report.set("cache_root", ghostane::Json(cache_resolution.path));
    report.set("cache_root_source", ghostane::Json(cache_resolution.source));
    report.set("cache_key", ghostane::Json(prepare.cache_key));
    report.set("cache_entry_dir", ghostane::Json(prepare.cache_dir));
    report.set("manifest_path", ghostane::Json(manifest_path));
    report.set("cache_enabled", ghostane::Json(prepare.cache_enabled));
    report.set("cache_hit", ghostane::Json(prepare.cache_hit));
    report.set("cache_status", ghostane::Json(prepare.cache_status));
    report.set("cache_decision", ghostane::Json(prepare.cache_hit ? "hit" : "miss"));
    report.set("cache_action", ghostane::Json(prepare.cache_hit ? "load" : "prepare"));
    report.set("reused", ghostane::Json(prepare.cache_hit));
    report.set("function_name", ghostane::Json(md.function_name));
    report.set("bucket_tokens", ghostane::Json(static_cast<long long>(md.bucket_tokens)));
    report.set("compute_units", ghostane::Json(md.compute_units));
    report.set("profile", ghostane::Json(md.profile));
    report.set("requested_quant", ghostane::Json(md.requested_quant));
    report.set("effective_profile", ghostane::Json(md.effective_profile));
    report.set("source_dtype", ghostane::Json(md.source_dtype));
    report.set("weight_conversion", ghostane::Json(md.weight_conversion));
    if (!md.weight_precision.empty()) {
      report.set("weight_precision", ghostane::Json(md.weight_precision));
      report.set("activation_precision", ghostane::Json(md.activation_precision));
      report.set("weight_quantization", ghostane::Json(md.weight_quantization));
      report.set("weight_storage", ghostane::Json(md.weight_storage));
    }
    if (!prepare.activation_calibration.empty()) {
      report.set("activation_calibration", ghostane::Json(prepare.activation_calibration));
      report.set("activation_quant_kernel_count",
                 ghostane::Json(static_cast<long long>(prepare.activation_quant_kernel_count)));
      report.set("ane_model_count", ghostane::Json(static_cast<long long>(prepare.ane_model_count)));
    }
    report.set("cached_weight_bytes", ghostane::Json(static_cast<long long>(prepare.cached_weight_bytes)));
    report.set("fp16_equivalent_weight_bytes",
               ghostane::Json(static_cast<long long>(prepare.fp16_equivalent_weight_bytes)));
    report.set("weight_blob_reduction_ratio", ghostane::Json(prepare.weight_blob_reduction_ratio));
    report.set("output_dimensions", ghostane::Json(static_cast<long long>(md.default_dimensions)));
    ghostane::Json modalities = ghostane::Json::array();
    for (const std::string &modality : md.modalities) modalities.push(ghostane::Json(modality));
    report.set("modalities", std::move(modalities));
    ghostane::Json prepared = ghostane::Json::array();
    prepared.push(ghostane::Json("text"));
    if (info.vision_available) prepared.push(ghostane::Json("vision"));
    if (info.audio_available) prepared.push(ghostane::Json("audio"));
    report.set("prepared_towers", std::move(prepared));
    if (md.vision_source.has_value()) {
      const ghostane::VisionSourceMetadata &vision = *md.vision_source;
      ghostane::Json vs = ghostane::Json::object();
      vs.set("available", ghostane::Json(vision.available));
      vs.set("state", ghostane::Json(vision.state));
      vs.set("format", ghostane::Json(vision.format));
      vs.set("file", ghostane::Json(vision.file));
      vs.set("sha256", ghostane::Json(vision.sha256));
      vs.set("source_dtype", ghostane::Json(vision.source_dtype));
      vs.set("architecture", ghostane::Json(vision.architecture));
      vs.set("projector_type", ghostane::Json(vision.projector_type));
      vs.set("profile", ghostane::Json(vision.profile));
      vs.set("compute_units", ghostane::Json(vision.compute_units));
      vs.set("execution", ghostane::Json(vision.execution));
      vs.set("blocks", ghostane::Json(static_cast<long long>(vision.blocks)));
      vs.set("source_tensors", ghostane::Json(static_cast<long long>(vision.source_tensors)));
      vs.set("weight_tensors", ghostane::Json(static_cast<long long>(vision.weight_tensors)));
      vs.set("weight_bytes_fp32", ghostane::Json(static_cast<long long>(vision.weight_bytes_fp32)));
      ghostane::Json counts = ghostane::Json::object();
      for (const auto &entry : vision.tensor_type_counts) {
        counts.set(entry.first, ghostane::Json(static_cast<long long>(entry.second)));
      }
      vs.set("tensor_type_counts", std::move(counts));
      report.set("vision_source", std::move(vs));
    }
    if (md.audio_resource.present) {
      ghostane::Json audio = ghostane::Json::object();
      audio.set("format", ghostane::Json(md.audio_resource.format));
      audio.set("architecture", ghostane::Json(md.audio_resource.architecture));
      audio.set("protocol", ghostane::Json(md.audio_resource.protocol));
      audio.set("source_dtype", ghostane::Json(md.audio_resource.source_dtype));
      audio.set("file", ghostane::Json(md.audio_resource.file));
      audio.set("sha256", ghostane::Json(md.audio_resource.sha256));
      audio.set("config_sha256", ghostane::Json(md.audio_resource.config_sha256));
      audio.set("source_config_sha256", ghostane::Json(md.audio_resource.source_config_sha256));
      audio.set("weight_source", ghostane::Json(md.audio_resource.weight_source));
      audio.set("profile", ghostane::Json(md.audio_resource.profile));
      audio.set("compute_units", ghostane::Json(md.audio_resource.compute_units));
      audio.set("whisper_layers", ghostane::Json(md.audio_resource.whisper_layers));
      audio.set("qformer_layers", ghostane::Json(md.audio_resource.qformer_layers));
      audio.set("weight_tensors", ghostane::Json(static_cast<long long>(md.audio_resource.weight_tensors)));
      audio.set("weight_bytes_fp32", ghostane::Json(static_cast<long long>(md.audio_resource.weight_bytes_fp32)));
      audio.set("resource_bytes", ghostane::Json(static_cast<long long>(md.audio_resource.resource_bytes)));
      report.set("audio_resource", std::move(audio));
    }
    ghostane::Json timings = ghostane::Json::object();
    timings.set("tokenizer_load", ghostane::Json(info.tokenizer_load_ms));
    timings.set("weight_prepare", ghostane::Json(info.weight_prepare_ms));
    timings.set("ane_compile", ghostane::Json(info.ane_compile_ms));
    timings.set("ane_load", ghostane::Json(info.ane_load_ms));
    timings.set("total", ghostane::Json(info.total_prepare_ms));
    timings.set("process", ghostane::Json(elapsed_ms()));
    report.set("timings_ms", std::move(timings));
    print_pack_report(report);
    std::fprintf(stderr, "%s: pack-only ok backend=wemm-ane model=%s cache_key=%s cache_status=%s manifest=%s\n",
                 ghostane::kProgramName, info.model_name.c_str(), prepare.cache_key.c_str(),
                 prepare.cache_status.c_str(), manifest_path.c_str());
    return 0;
  };
  try {
    if (is_directory) {
      const bool gemma_safetensors_mode = ghostane::looks_like_gemma_safetensors_directory(model_source);
      const bool wemm_mode = !gemma_safetensors_mode && ghostane::looks_like_wemm_model_directory(model_source);
      if (wemm_mode) {
        return run_wemm_pack_only(false);
      }

      std::string error;
      if (!options.audio_mmproj.empty()) {
        return fail_report("coreml-gemma", "option '--audio-mmproj' is only supported for WeMM GGUF text packs");
      }
      if (!ghostane::validate_gemma_model_directory(model_source, &error)) {
        return fail_report("coreml-gemma", error);
      }
      // Pack-only treats auto-discovered but incomplete media packs as an
      // incomplete source package and fails before preparing anything.
      {
        ghostane::GemmaAudioOptions audio_options;
        audio_options.model_dir = model_source;
        audio_options.cache_dir = cache_resolution.path;
        audio_options.mmproj = options.mmproj;
        audio_options.raw_safetensors = gemma_safetensors_mode;
        ghostane::GemmaAudioResources audio_resources;
        std::string resolve_error;
        if (!ghostane::resolve_gemma_audio_resources(audio_options, &audio_resources, &resolve_error)) {
          return fail_report("coreml-gemma", resolve_error);
        }
        if (audio_resources.detail.rfind("incomplete", 0) == 0) {
          return fail_report("coreml-gemma", "source model package is incomplete: " + audio_resources.detail);
        }
        ghostane::GemmaVisionOptions vision_options;
        vision_options.model_dir = model_source;
        vision_options.mmproj = audio_resources.source == "explicit" ? std::string() : options.mmproj;
        vision_options.cache_dir = cache_resolution.path;
        vision_options.raw_safetensors = gemma_safetensors_mode;
        ghostane::GemmaVisionResources vision_resources;
        resolve_error.clear();
        if (!ghostane::resolve_gemma_vision_resources(vision_options, &vision_resources, &resolve_error)) {
          return fail_report("coreml-gemma", resolve_error);
        }
        if (vision_resources.detail.rfind("incomplete", 0) == 0) {
          return fail_report("coreml-gemma", "source model package is incomplete: " + vision_resources.detail);
        }
      }
      ghostane::GemmaEmbeddingOptions gemma_options;
      gemma_options.model_dir = model_source;
      gemma_options.cache_dir = cache_resolution.path;
      gemma_options.mmproj = options.mmproj;
      gemma_options.quant = options.ane_quant;
      gemma_options.verify_cache_entry = true;
      std::shared_ptr<const ghostane::GemmaEmbeddingEngine> loaded =
          ghostane::GemmaEmbeddingEngine::load(gemma_options, &error);
      if (!loaded) return fail_report("coreml-gemma", error);
      ghostane::Json report = gemma_pack_report(cache_resolution, model_source, *loaded, elapsed_ms());
      print_pack_report(report);
      log_gemma_pack_success(*loaded);
      return 0;
    }

    std::string error;
    const std::optional<ghostane::gguf::Metadata> metadata = ghostane::gguf::read_metadata(model_source, &error);
    if (!metadata) {
      return fail_report("coreml-gemma", "failed to read GGUF model source '" + model_source + "': " + error);
    }
    if (metadata->tensor_count == 0) {
      return fail_report("coreml-gemma", "option '--pack-only' requires a full model source; '" + model_source +
                                         "' is a tokenizer-only GGUF file without model tensors");
    }
    if (ghostane::wemm_vision_gguf_metadata_is_candidate(*metadata)) {
      return fail_report("wemm-ane", "'" + model_source +
                                         "' is a WeMM vision mmproj GGUF (clip/mmproj), not a language text pack; "
                                         "pass a qwen35 WeMM GGUF text pack as -m/--model and pair the vision "
                                         "resource via -mm/--mmproj");
    }
    if (ghostane::wemm_gguf_metadata_is_candidate(*metadata)) {
      return run_wemm_pack_only(true);
    }
    if (!options.audio_mmproj.empty()) {
      return fail_report("coreml-gemma", "option '--audio-mmproj' is only supported for WeMM GGUF text packs");
    }
    if (!ghostane::validate_gemma_gguf_file(model_source, &error)) {
      return fail_report("coreml-gemma", error);
    }
    ghostane::GemmaEmbeddingOptions gemma_options;
    gemma_options.model_dir = model_source;
    gemma_options.cache_dir = cache_resolution.path;
    gemma_options.mmproj = options.mmproj;
    gemma_options.quant = options.ane_quant;
    gemma_options.verify_cache_entry = true;
    std::shared_ptr<const ghostane::GemmaEmbeddingEngine> loaded =
        ghostane::GemmaEmbeddingEngine::load(gemma_options, &error);
    if (!loaded) return fail_report("coreml-gemma", error);
    ghostane::Json report = gemma_pack_report(cache_resolution, model_source, *loaded, elapsed_ms());
    print_pack_report(report);
    log_gemma_pack_success(*loaded);
    return 0;
  } catch (const std::exception &exception) {
    return fail_report(backend, exception.what());
  }
}

}  // namespace

int main(int argc, char **argv) {
  const std::vector<std::string> args(argv + 1, argv + argc);
  const ghostane::CliParseResult parsed = ghostane::parse_cli(args);
  if (!parsed.ok()) {
    std::fprintf(stderr, "%s: %s\n", ghostane::kProgramName, parsed.error.c_str());
    std::fprintf(stderr, "Try '%s --help' for more information.\n", ghostane::kProgramName);
    return parsed.error_exit_code;
  }
  if (parsed.options.show_help) {
    std::fputs(ghostane::help_text().c_str(), stdout);
    return 0;
  }
  if (parsed.options.show_version) {
    std::printf("%s\n", ghostane::version_text().c_str());
    return 0;
  }
  if (parsed.options.self_check) {
    // Offline golden-vector self-check: runs to completion and exits without
    // binding a port. Exit code 0 only means the reference check passed; it is
    // never a formal ANE acceleration result.
    ghostane::SelfCheckOptions options;
    options.model_dir = parsed.options.model;
    options.reference_dir = parsed.options.reference_dir;
    options.output_path = parsed.options.self_check_output;
    options.cache_dir = parsed.options.cache_dir;
    options.ane_segment = parsed.options.ane_segment;
    options.chunk_size = parsed.options.chunk_size;
    return ghostane::run_self_check(options);
  }
  if (!parsed.options.chunk_state_check.empty()) {
    ghostane::ChunkStateCheckOptions options;
    options.model_dir = parsed.options.model;
    options.cases_path = parsed.options.chunk_state_check;
    options.chunk_sizes = parsed.options.chunk_sizes;
    options.reference_dir = parsed.options.chunk_reference_dir;
    options.output_path = parsed.options.self_check_output;
    return ghostane::run_chunk_state_check(options);
  }

  if (parsed.options.coreai_cache) {
    ghostane::CoreAiCacheAction action = ghostane::CoreAiCacheAction::kStatus;
    if (!ghostane::parse_coreai_cache_action(parsed.options.coreai_cache_action, &action)) {
      std::fprintf(stderr, "%s: invalid --coreai-cache action '%s'\n",
                   ghostane::kProgramName, parsed.options.coreai_cache_action.c_str());
      return 2;
    }
    return ghostane::run_coreai_cache_command(action, parsed.options.model,
                                              parsed.options.cache_dir, parsed.options.ctx_size);
  }
  if (parsed.options.pack_only) {
    // T13b: offline preparation + integrity verification, no socket or listener.
    return run_pack_only(parsed.options);
  }

  // Serving mode. A GGUF file loads only the native tokenizer (T02); a model
  // directory containing a compatible EmbeddingGemma 2 Core ML package loads
  // the real embedding engine asynchronously while /health answers 503.
  // API key authentication is configured before any model preparation or socket
  // bind, so key-file errors fail fast and no key material is ever logged.
  std::vector<std::string> api_keys = parsed.options.api_keys;
  if (!parsed.options.api_key_file.empty()) {
    ghostane::ApiKeyFileResult loaded = ghostane::load_api_key_file(parsed.options.api_key_file);
    if (!loaded.ok()) {
      std::fprintf(stderr, "%s: %s\n", ghostane::kProgramName, loaded.error.c_str());
      return 1;
    }
    api_keys.insert(api_keys.end(), loaded.keys.begin(), loaded.keys.end());
  }
  const ghostane::HttpAuthMiddleware http_auth(std::move(api_keys));
  if (http_auth.enabled()) {
    std::fprintf(stderr,
                 "%s: HTTP API key authentication enabled (%zu %s; Authorization: Bearer; "
                 "GET/HEAD /health remains public)\n",
                 ghostane::kProgramName, http_auth.key_count(), http_auth.key_count() == 1 ? "key" : "keys");
  }
  std::shared_ptr<const ghostane::GemmaTokenizer> gguf_tokenizer;
  bool model_directory_mode = false;
  bool gguf_model_file_mode = false;
  bool wemm_model_directory_mode = false;
  bool pooling_model_available = false;
  ghostane::PoolingConstraint pooling_constraint;
  std::string model_dir;
  std::string cache_dir;
  ghostane::CacheDirResolution cache_resolution;
  auto resolve_cache_directory = [&]() {
    ghostane::CacheDirInputs cache_inputs;
    cache_inputs.cli_cache_dir = parsed.options.cache_dir;
    if (const char *env = std::getenv("GHOST_ANE_EMBED_CACHE_DIR"); env != nullptr && *env != '\0') {
      cache_inputs.env_cache_dir = env;
    }
    if (const char *home = std::getenv("HOME"); home != nullptr && *home != '\0') {
      cache_inputs.home = home;
    }
    if (const passwd *entry = ::getpwuid(::getuid()); entry != nullptr && entry->pw_dir != nullptr) {
      cache_inputs.passwd_home = entry->pw_dir;
    }
    cache_resolution = ghostane::resolve_cache_directory(cache_inputs);
    cache_dir = cache_resolution.path;
    std::fprintf(stderr, "%s: Core ML cache root: %s (source=%s)\n", ghostane::kProgramName,
                 cache_dir.c_str(), cache_resolution.source.c_str());
  };
  if (!parsed.options.model.empty()) {
    std::error_code ec;
    model_directory_mode = std::filesystem::is_directory(parsed.options.model, ec);
    if (model_directory_mode) {
      model_dir = parsed.options.model;
      std::string error;
      const bool gemma_safetensors_mode = ghostane::looks_like_gemma_safetensors_directory(model_dir);
      wemm_model_directory_mode =
          !gemma_safetensors_mode && ghostane::looks_like_wemm_model_directory(model_dir);
      if (wemm_model_directory_mode) {
        // T24: WeMM serving accepts -c/--ctx-size (0 = config max_tokens 32768)
        // and --allow-truncate; WemmEmbeddingEngine validates the real limits
        // against the validated model configuration before preparing weights.
        if (!parsed.options.audio_mmproj.empty()) {
          std::fprintf(stderr, "%s: option '--audio-mmproj' is only supported for WeMM GGUF text packs\n",
                       ghostane::kProgramName);
          return 1;
        }
        if (!parsed.options.mmproj.empty()) {
          std::fprintf(stderr, "%s: option '--mmproj' is only supported for EmbeddingGemma 2 models and "
                       "WeMM GGUF text packs; a WeMM safetensors model directory already carries its vision/audio weights\n",
                       ghostane::kProgramName);
          return 1;
        }
        if (!ghostane::validate_wemm_model_directory(model_dir, &error)) {
          std::fprintf(stderr, "%s: %s\n", ghostane::kProgramName, error.c_str());
          return 1;
        }
        // The native WeMM marker id comes from the validated read-only config.
        try {
          const ghostane::WemmConfig wemm_config = ghostane::load_wemm_config(model_dir);
          pooling_constraint = ghostane::wemm_pooling_constraint(
              wemm_config.embedding_token_id, ghostane::wemm_model_name(wemm_config));
        } catch (const std::exception &config_error) {
          std::fprintf(stderr, "%s: invalid WeMM model configuration: %s\n", ghostane::kProgramName,
                       config_error.what());
          return 1;
        }
      } else {
        if (!parsed.options.audio_mmproj.empty()) {
          std::fprintf(stderr, "%s: option '--audio-mmproj' is only supported for WeMM GGUF text packs\n",
                       ghostane::kProgramName);
          return 1;
        }
        if (!ghostane::validate_gemma_model_directory(model_dir, &error)) {
          std::fprintf(stderr, "%s: %s\n", ghostane::kProgramName, error.c_str());
          return 1;
        }
        pooling_constraint = ghostane::gemma_pooling_constraint();
      }
      pooling_model_available = true;
      // T05b: validate --pooling against the model's real native strategy
      // before any cache preparation, model preparation or port binding.
      const ghostane::PoolingDecision pooling_decision = ghostane::resolve_pooling_constraint(
          pooling_constraint, parsed.options.pooling_explicit, parsed.options.pooling);
      if (!pooling_decision.ok) {
        std::fprintf(stderr, "%s: %s\n", ghostane::kProgramName, pooling_decision.error.c_str());
        return 1;
      }
      std::fprintf(stderr,
                   "%s: pooling constraint: model=%s native=%s normalization=%s requested=%s action=%s",
                   ghostane::kProgramName, pooling_constraint.model.c_str(),
                   ghostane::pooling_mode_name(pooling_decision.effective),
                   pooling_constraint.normalization.c_str(),
                   parsed.options.pooling_explicit
                       ? ghostane::pooling_mode_name(parsed.options.pooling)
                       : "omitted",
                   parsed.options.pooling_explicit ? "accepted-explicit-native" : "accepted-native");
      if (!pooling_constraint.marker.empty()) {
        std::fprintf(stderr, " marker=%s marker_token_id=%d", pooling_constraint.marker.c_str(),
                     pooling_constraint.marker_token_id);
      }
      std::fprintf(stderr, "\n");
      resolve_cache_directory();
    } else {
      std::string error;
      const std::optional<ghostane::gguf::Metadata> metadata =
          ghostane::gguf::read_metadata(parsed.options.model, &error);
      if (metadata.has_value() && ghostane::wemm_vision_gguf_metadata_is_candidate(*metadata)) {
        std::fprintf(stderr,
                     "%s: '%s' is a WeMM vision mmproj GGUF (clip/mmproj), not a language text pack; "
                     "pass a qwen35 WeMM GGUF text pack as -m/--model and pair the vision resource via "
                     "-mm/--mmproj\n",
                     ghostane::kProgramName, parsed.options.model.c_str());
        return 1;
      }
      const bool wemm_gguf_mode = metadata.has_value() && metadata->tensor_count != 0 &&
                                  ghostane::wemm_gguf_metadata_is_candidate(*metadata);
      if (wemm_gguf_mode) {
        // T26: a WeMM GGUF language pack (qwen35 + wemm.embedding_token_id) is a
        // self-contained text-trunk model source served by the WeMM private-ANE
        // driver, sharing the same fixed 64-token bucket and pooling constraints.
        if (parsed.options.allow_truncate) {
          std::fprintf(stderr,
                       "%s: option '--allow-truncate' is only supported for EmbeddingGemma 2 serving; "
                       "WeMM serving keeps the fixed 64-token short bucket and rejects overlong inputs\n",
                       ghostane::kProgramName);
          return 1;
        }
        if (parsed.options.ctx_size_explicit && parsed.options.ctx_size != 0 && parsed.options.ctx_size != 64) {
          std::fprintf(stderr,
                       "%s: -c/--ctx-size %zu is only supported for EmbeddingGemma 2 serving; "
                       "WeMM serving keeps the fixed 64-token short bucket\n",
                       ghostane::kProgramName, parsed.options.ctx_size);
          return 1;
        }

        if (!ghostane::validate_wemm_gguf_file(parsed.options.model, &error)) {
          std::fprintf(stderr, "%s: %s\n", ghostane::kProgramName, error.c_str());
          return 1;
        }
        if (!parsed.options.mmproj.empty() || !parsed.options.audio_mmproj.empty()) {
          ghostane::WemmGgufCompanions companions;
          if (!ghostane::resolve_wemm_gguf_companions(parsed.options.mmproj, parsed.options.audio_mmproj,
                                                      &companions, &error)) {
            std::fprintf(stderr, "%s: %s\n", ghostane::kProgramName, error.c_str());
            return 1;
          }
        }
        ghostane::WemmConfig wemm_config;
        if (!ghostane::wemm_gguf_load_config(parsed.options.model, &wemm_config, &error)) {
          std::fprintf(stderr, "%s: invalid WeMM model configuration: %s\n", ghostane::kProgramName,
                       error.c_str());
          return 1;
        }
        pooling_constraint = ghostane::wemm_pooling_constraint(
            wemm_config.embedding_token_id, ghostane::wemm_model_name(wemm_config));
        wemm_model_directory_mode = true;
        pooling_model_available = true;
        const ghostane::PoolingDecision pooling_decision = ghostane::resolve_pooling_constraint(
            pooling_constraint, parsed.options.pooling_explicit, parsed.options.pooling);
        if (!pooling_decision.ok) {
          std::fprintf(stderr, "%s: %s\n", ghostane::kProgramName, pooling_decision.error.c_str());
          return 1;
        }
        std::fprintf(stderr,
                     "%s: pooling constraint: model=%s native=%s normalization=%s requested=%s action=%s",
                     ghostane::kProgramName, pooling_constraint.model.c_str(),
                     ghostane::pooling_mode_name(pooling_decision.effective),
                     pooling_constraint.normalization.c_str(),
                     parsed.options.pooling_explicit
                         ? ghostane::pooling_mode_name(parsed.options.pooling)
                         : "omitted",
                     parsed.options.pooling_explicit ? "accepted-explicit-native" : "accepted-native");
        if (!pooling_constraint.marker.empty()) {
          std::fprintf(stderr, " marker=%s marker_token_id=%d", pooling_constraint.marker.c_str(),
                       pooling_constraint.marker_token_id);
        }
        std::fprintf(stderr, "\n");
        model_directory_mode = true;
        model_dir = parsed.options.model;
        resolve_cache_directory();
      } else {
        if (!parsed.options.audio_mmproj.empty()) {
          std::fprintf(stderr, "%s: option '--audio-mmproj' is only supported for WeMM GGUF text packs\n",
                       ghostane::kProgramName);
          return 1;
        }
        if (parsed.options.pooling_explicit) {
          std::fprintf(stderr,
                       "%s: option '--pooling' is only valid with a loaded embedding model directory "
                       "(EmbeddingGemma 2 Core ML or WeMM-Embedding-Omni-0.9B)\n",
                       ghostane::kProgramName);
          return 1;
        }
        if (!metadata) {
          std::fprintf(stderr, "%s: failed to load tokenizer from '%s': %s\n", ghostane::kProgramName,
                       parsed.options.model.c_str(), error.c_str());
          return 1;
        }
        if (metadata->tensor_count == 0 && !parsed.options.mmproj.empty()) {
          std::fprintf(stderr,
                       "%s: option '--mmproj' requires a full text model source; '%s' is a tokenizer-only "
                       "GGUF file without model tensors\n",
                       ghostane::kProgramName, parsed.options.model.c_str());
          return 1;
        }
        if (metadata->tensor_count != 0 && !ghostane::validate_gemma_gguf_file(parsed.options.model, &error)) {
          std::fprintf(stderr, "%s: %s\n", ghostane::kProgramName, error.c_str());
          return 1;
        }
        gguf_tokenizer = ghostane::GemmaTokenizer::from_metadata(*metadata, parsed.options.model, &error);
        if (!gguf_tokenizer) {
          std::fprintf(stderr, "%s: failed to load tokenizer from '%s': %s\n", ghostane::kProgramName,
                       parsed.options.model.c_str(), error.c_str());
          return 1;
        }
        std::fprintf(stderr, "%s: tokenizer loaded from '%s' (gemma4, vocab=%zu, merges=%zu, added=%zu)\n",
                     ghostane::kProgramName, parsed.options.model.c_str(), gguf_tokenizer->vocabulary_size(),
                     gguf_tokenizer->merge_count(), gguf_tokenizer->added_token_count());
        if (metadata->tensor_count != 0) {
          // T15/T16a: a complete supported GGUF is a full text-trunk model source;
          // metadata-only GGUF files keep the T02 tokenizer-only serving mode.
          gguf_model_file_mode = true;
          model_directory_mode = true;
          model_dir = parsed.options.model;
          resolve_cache_directory();
        }
      }
    }
  }
  if (parsed.options.pooling_explicit && !pooling_model_available) {
    std::fprintf(stderr,
                 "%s: option '--pooling' is only valid with a loaded embedding model directory "
                 "(EmbeddingGemma 2 Core ML or WeMM-Embedding-Omni-0.9B)\n",
                 ghostane::kProgramName);
    return 1;
  }

  // T32: explicit auto consults a replayable measurement-records file when
  // --ane-quant-records was supplied. Explicit original/fp16 ignore records
  // (explicit selection precedence). A supplied file must be readable and well
  // formed; absence of a source is valid and falls back to original.
  ghostane::QuantRecordSet quant_records;
  if (parsed.options.ane_quant == ghostane::AneQuantMode::kAuto &&
      parsed.options.ane_quant_records_explicit) {
    std::string records_error;
    if (!ghostane::load_quant_records_file(parsed.options.ane_quant_records, &quant_records, &records_error)) {
      std::fprintf(stderr, "%s: %s\n", ghostane::kProgramName, records_error.c_str());
      return 1;
    }
    std::fprintf(stderr, "%s: ane quant records loaded: source=%s records=%zu format=%s\n",
                 ghostane::kProgramName, quant_records.source.c_str(), quant_records.records.size(),
                 ghostane::kQuantRecordsFormat);
  }

  ghostane::install_shutdown_handlers();
  ghostane::ReadinessGate readiness;
  if (model_directory_mode) {
    // The loading state is visible as soon as the socket accepts connections.
    if (!readiness.transition_to(ghostane::ReadinessState::kLoading)) {
      std::fprintf(stderr, "%s: invalid readiness transition to loading\n", ghostane::kProgramName);
      return 1;
    }
  }

  std::mutex engine_mutex;
  std::shared_ptr<const ghostane::GemmaEmbeddingEngine> gemma_engine;
  std::shared_ptr<const ghostane::WemmEmbeddingEngine> wemm_engine;
  std::atomic<bool> load_failed{false};
  std::string load_error;
  ghostane::MetricsRegistry metrics(parsed.options.metrics, parsed.options.parallelism);

  auto dispatch = [&readiness, &gguf_tokenizer, &engine_mutex, &gemma_engine, &wemm_engine,
                   wemm_model_directory_mode, alias = parsed.options.alias](
                      const ghostane::HttpRequest &request, ghostane::RequestTimer &timer) -> ghostane::HttpResponse {
        if (request.path() == "/health") {
          if (request.method != "GET" && request.method != "HEAD") {
            return {405, "application/json", R"({"error":"method not allowed"})"};
          }
          const ghostane::HealthPayload payload = ghostane::make_health_payload(readiness.state());
          return {payload.http_status, "application/json", payload.body};
        }
        std::shared_ptr<const ghostane::GemmaEmbeddingEngine> current_gemma;
        std::shared_ptr<const ghostane::WemmEmbeddingEngine> current_wemm;
        {
          std::lock_guard<std::mutex> lock(engine_mutex);
          current_gemma = gemma_engine;
          current_wemm = wemm_engine;
        }
        const ghostane::GemmaTokenizer *tokenizer =
            current_gemma ? current_gemma->tokenizer() : gguf_tokenizer.get();
        if (wemm_model_directory_mode && (request.path() == "/tokenize" || request.path() == "/detokenize")) {
          if (!current_wemm && readiness.state() == ghostane::ReadinessState::kLoading) {
            return {503, "application/json", R"({"error":"model is loading"})"};
          }
          return {501, "application/json",
                  R"({"error":"tokenizer endpoints are not implemented for WeMM serving in this build; POST /v1/embeddings is available"})"};
        }
        if (auto response = ghostane::handle_tokenizer_request(request, tokenizer)) {
          return *response;
        }
        const ghostane::EmbeddingBackend *backend =
            current_wemm ? static_cast<const ghostane::EmbeddingBackend *>(current_wemm.get())
                         : static_cast<const ghostane::EmbeddingBackend *>(current_gemma.get());
        if (auto response = ghostane::handle_model_metadata_request(request, backend, readiness.state(), alias)) {
          return *response;
        }
        if (auto response = ghostane::handle_embedding_request(request, backend, readiness.state(), alias, &timer)) {
          return *response;
        }
        return {404, "application/json", R"({"error":"not found"})"};
  };

  ghostane::HttpServer server(
      parsed.options.host, parsed.options.port,
      [&http_auth, &metrics, &dispatch](const ghostane::HttpRequest &request) -> ghostane::HttpResponse {
        if (auto unauthorized = http_auth.authorize(request)) {
          ghostane::RequestTimer timer(metrics, request);
          timer.finish(*unauthorized);
          return *unauthorized;
        }
        if (auto response = ghostane::handle_metrics_request(request, metrics)) return *response;
        if (auto response = ghostane::handle_slots_request(request, metrics)) return *response;
        ghostane::RequestTimer timer(metrics, request);
        ghostane::HttpResponse response = dispatch(request, timer);
        timer.finish(response);
        return response;
      },
      parsed.options.timeout_seconds, parsed.options.parallelism,
      ghostane::HttpServerHooks{
          [&metrics] { metrics.enqueue_request(); },
          [&metrics] { metrics.dequeue_request(); },
          [](const ghostane::HttpRequest &request) { return request.path() != "/v1/embeddings"; }});

  try {
    server.listen();
  } catch (const std::exception &error) {
    std::fprintf(stderr, "%s: %s\n", ghostane::kProgramName, error.what());
    return 1;
  }
  if (!parsed.options.alias.empty()) {
    std::fprintf(stderr,
                 "%s: instance alias: %s (served model id; underlying canonical model id is reported as "
                 "underlying_model and is never replaced or hot-switched)\n",
                 ghostane::kProgramName, parsed.options.alias.c_str());
  }

  std::thread loader;
  if (model_directory_mode) {
    const ghostane::AneQuantMode quant_mode = parsed.options.ane_quant;
    const bool preload_all = parsed.options.preload_all;
    const std::size_t ctx_size = parsed.options.ctx_size;
    const bool allow_truncate = parsed.options.allow_truncate;
    const int modality_idle_timeout_seconds = parsed.options.modality_idle_timeout_seconds;
    loader = std::thread([&readiness, &engine_mutex, &gemma_engine, &wemm_engine, &load_failed,
                          &load_error, &metrics, model_dir, cache_dir, mmproj = parsed.options.mmproj,
                          audio_mmproj = parsed.options.audio_mmproj,
                          wemm_model_directory_mode, quant_mode, preload_all, ctx_size, allow_truncate, modality_idle_timeout_seconds, quant_records]() {
      auto log_quant_selection = [](const ghostane::ModelMetadata &md) {
        if (md.quant_selection.decision.empty()) return;
        const std::string summary = ghostane::format_quant_selection_log(md.quant_selection);
        std::fprintf(stderr,
                     "%s: ane quant selection: requested_quant=auto effective_profile=%s %s\n",
                     ghostane::kProgramName, md.effective_profile.c_str(), summary.c_str());
      };
      if (wemm_model_directory_mode) {
        ghostane::WemmEmbeddingOptions options;
        options.model_dir = model_dir;
        options.mmproj = mmproj;
        options.audio_mmproj = audio_mmproj;
        options.cache_dir = cache_dir;
        options.quant = quant_mode;
        options.quant_records = quant_records;
        options.ctx_size = ctx_size;
        options.allow_truncate = allow_truncate;
        options.preload_all = preload_all;
        options.modality_idle_timeout_seconds = modality_idle_timeout_seconds;
        options.metrics = &metrics;
        std::string error;
        std::shared_ptr<const ghostane::WemmEmbeddingEngine> loaded =
            ghostane::WemmEmbeddingEngine::load(options, &error);
        if (!loaded) {
          std::lock_guard<std::mutex> lock(engine_mutex);
          load_error = error;
          load_failed.store(true, std::memory_order_release);
          return;
        }
        {
          std::lock_guard<std::mutex> lock(engine_mutex);
          wemm_engine = loaded;
        }
        if (!readiness.transition_to(ghostane::ReadinessState::kReady)) {
          std::lock_guard<std::mutex> lock(engine_mutex);
          load_error = "invalid readiness transition to ready";
          load_failed.store(true, std::memory_order_release);
          return;
        }
        const ghostane::WemmEmbeddingInfo &info = loaded->info();
        const ghostane::ModelMetadata ready_md = loaded->metadata_copy();
        {
          // T54d: engine already registered live lifecycle states through
          // options.metrics; summarize the actual ready-time tower state from
          // the locked metadata snapshot.
          std::string preloaded;
          std::string lazy_unloaded;
          std::string unavailable;
          auto add = [](std::string &dst, const char *name) { if (!dst.empty()) dst += ","; dst += name; };
          auto classify = [&](const char *name) {
            bool available = false;
            std::string state = "unavailable";
            for (const ghostane::ModalityTowerStatus &tower : ready_md.modality_towers) {
              if (tower.name == name) { available = tower.available; state = tower.state; break; }
            }
            if (!available) add(unavailable, name);
            else if (state == "loaded") add(preloaded, name);
            else add(lazy_unloaded, name);
          };
          classify("vision");
          classify("audio");
          std::fprintf(stderr,
                       "%s: preload-all: requested=%s preloaded_towers=[%s] lazy_unloaded_towers=[%s] "
                       "unavailable_towers=[%s] shared_text_bucket=none note=wemm-cpu-media-towers-lazy-or-preloaded\n",
                       ghostane::kProgramName, preload_all ? "yes" : "no", preloaded.c_str(),
                       lazy_unloaded.c_str(), unavailable.c_str());
        }
        std::fprintf(stderr,
                     "%s: embedding engine ready: model=%s compute_units=privateANE+CPU profile=%s "
                     "bucket=%d tokens output_dim=%d ane_trunk_layers=%d ane_kernels=%d (/health 200 ok)\n",
                     ghostane::kProgramName, info.model_name.c_str(), info.effective_profile.c_str(), info.bucket_tokens,
                     info.output_dimension, info.layers, info.kernel_count);
        const ghostane::ModelMetadata &md = ready_md;
        std::fprintf(stderr,
                     "%s: ane quant: requested_quant=%s source_dtype=%s effective_profile=%s "
                     "profile=%s weight_conversion=%s weight_precision=%s activation_precision=%s "
                     "weight_quantization=%s weight_storage=%s\n",
                     ghostane::kProgramName, md.requested_quant.c_str(), md.source_dtype.c_str(),
                     md.effective_profile.c_str(), md.profile.c_str(), md.weight_conversion.c_str(),
                     md.weight_precision.c_str(), md.activation_precision.c_str(), md.weight_quantization.c_str(),
                     md.weight_storage.c_str());
        log_quant_selection(md);
        return;
      }
      ghostane::GemmaEmbeddingOptions options;
      options.model_dir = model_dir;
      options.cache_dir = cache_dir;
      options.mmproj = mmproj;
      options.quant = quant_mode;
      options.quant_records = quant_records;
      options.metrics = &metrics;
      options.preload_all = preload_all;
      options.ctx_size = ctx_size;
      options.allow_truncate = allow_truncate;
      options.prepare_gguf_text_buckets = true;
      options.modality_idle_timeout_seconds = modality_idle_timeout_seconds;
      std::string error;
      std::shared_ptr<const ghostane::GemmaEmbeddingEngine> loaded =
          ghostane::GemmaEmbeddingEngine::load(options, &error);
      if (!loaded) {
        std::lock_guard<std::mutex> lock(engine_mutex);
        load_error = error;
        load_failed.store(true, std::memory_order_release);
        return;
      }
      {
        std::lock_guard<std::mutex> lock(engine_mutex);
        gemma_engine = loaded;
      }
      if (!readiness.transition_to(ghostane::ReadinessState::kReady)) {
        std::lock_guard<std::mutex> lock(engine_mutex);
        load_error = "invalid readiness transition to ready";
        load_failed.store(true, std::memory_order_release);
        return;
      }
      const ghostane::GemmaEmbeddingInfo &info = loaded->info();
      {
        auto append = [](std::string &list, const char *name) {
          if (!list.empty()) list += ",";
          list += name;
        };
        std::string preloaded;
        std::string lazy_unloaded;
        std::string unavailable;
        if (info.vision_available) {
          if (info.vision_state == "loaded") append(preloaded, "vision");
          else append(lazy_unloaded, "vision");
        } else {
          append(unavailable, "vision");
        }
        if (info.audio_available) {
          if (info.audio_state == "loaded") append(preloaded, "audio");
          else append(lazy_unloaded, "audio");
        } else {
          append(unavailable, "audio");
        }
        std::fprintf(stderr,
                     "%s: preload-all: requested=%s preloaded_towers=[%s] lazy_unloaded_towers=[%s] "
                     "unavailable_towers=[%s] shared_text_bucket=%s\n",
                     ghostane::kProgramName, preload_all ? "yes" : "no", preloaded.c_str(), lazy_unloaded.c_str(),
                     unavailable.c_str(),
                     (!preloaded.empty() || !lazy_unloaded.empty()) ? "preloaded-or-lazy"
                                                                   : "none");
      }
      std::fprintf(stderr,
                   "%s: embedding model loaded: model=%s function=%s bucket=%zu tokens package=%s "
                   "tokenizer=%s (vocab=%zu, merges=%zu, added=%zu)\n",
                   ghostane::kProgramName, info.model_name.c_str(), info.function_name.c_str(),
                   info.bucket_tokens, info.package_path.c_str(),
                   info.gguf_mode ? "embedded-gguf-metadata" : "tokenizer.json",
                   loaded->tokenizer()->vocabulary_size(),
                   loaded->tokenizer()->merge_count(), loaded->tokenizer()->added_token_count());
      const bool using_coreai = info.cache_compute_units == "coreai-neuralEngine";
      std::fprintf(stderr, "%s: compiled %s model cache: %s\n", ghostane::kProgramName, using_coreai ? "Core AI" : "Core ML",
                   info.compiled_model_path.c_str());
      const std::string quoted_reason = ghostane::json_escape(info.cache_reason);
      std::fprintf(stderr,
                   "%s: %s cache decision=%s action=%s key=%s source_fingerprint=%s profile=%s "
                   "compute_units=%s bucket_tokens=%zu manifest=%s artifact=%s validate_ms=%.3f compile_ms=%.3f "
                   "load_ms=%.3f total_ms=%.3f compile_calls=%d reason=%s\n",
                   ghostane::kProgramName, using_coreai ? "coreai" : "coreml", info.cache_decision.c_str(), info.cache_action.c_str(),
                   info.cache_key.c_str(), info.cache_source_fingerprint.c_str(), info.cache_profile.c_str(),
                   info.cache_compute_units.c_str(), info.bucket_tokens, info.cache_manifest_path.c_str(),
                   info.compiled_model_path.c_str(), info.cache_validate_ms, info.cache_compile_ms,
                   info.cache_load_ms, info.cache_total_ms, info.cache_compile_calls, quoted_reason.c_str());
      std::fprintf(stderr, "%s: %s\n", ghostane::kProgramName, loaded->compute_plan_summary().c_str());
      if (info.vision_available) {
        const bool vision_preloaded = info.vision_state == "loaded";
        std::fprintf(stderr,
                     "%s: gemma vision tower: state=%s available=yes function=vision_280 profile=fp16 "
                     "compute_units=cpuAndNeuralEngine source=%s package=%s position_embeddings=%s "
                     "modalities=[text,image,video] video_function=vision_140 video_fps=1 video_max_frames=32 "
                     "video_max_soft_tokens=140 overflow_strategy=uniform (%s)\n",
                     ghostane::kProgramName, vision_preloaded ? "preloaded" : "lazy-unloaded",
                     info.vision_source.c_str(), info.vision_package_path.c_str(),
                     info.vision_position_embeddings_path.c_str(),
                     vision_preloaded
                         ? "preloaded before readiness; first image request performs no tower compile/load"
                         : "startup loaded the text tower only; vision_280 for images and vision_140 for video frames compile/load lazily on first use");
      } else {
        std::fprintf(stderr,
                     "%s: gemma vision tower: state=unavailable available=no source=%s reason=\"%s\" "
                     "modalities=[text] (text-only serving remains available; image requests are rejected with an "
                     "explicit 501 diagnostic)\n",
                     ghostane::kProgramName, info.vision_source.c_str(), info.vision_detail.c_str());
      }
      if (info.audio_available) {
        const bool audio_preloaded = info.audio_state == "loaded";
        std::fprintf(stderr,
                     "%s: gemma audio tower: state=%s available=yes function=%s profile=fp16 "
                     "compute_units=cpuAndNeuralEngine bucket_tokens=%d source=%s package=%s detail=\"%s\" "
                     "modalities=[text%s] (%s)\n",
                     ghostane::kProgramName, audio_preloaded ? "preloaded" : "lazy-unloaded",
                     info.audio_function.c_str(), info.audio_bucket_tokens, info.audio_source.c_str(),
                     info.audio_package_path.c_str(), info.audio_detail.c_str(),
                     info.vision_available ? ",image,audio" : ",audio",
                     audio_preloaded
                         ? "preloaded before readiness; first audio request performs no tower compile/load"
                         : "audio compiles/loads lazily on the first audio request");
      } else {
        std::fprintf(stderr,
                     "%s: gemma audio tower: state=unavailable available=no source=%s reason=\"%s\" "
                     "(audio requests return HTTP 501; other modalities remain available where supported)\n",
                     ghostane::kProgramName, info.audio_source.c_str(), info.audio_detail.c_str());
      }
      if (info.raw_safetensors_mode) {
        std::fprintf(stderr,
                     "%s: gemma raw conversion decision=%s calls=%d conversion_ms=%.3f report=%s "
                     "source_model_sha256=%s source_config_sha256=%s source_tokenizer_sha256=%s "
                     "weight_tensors=%zu weight_elements=%llu overflow=%llu nonfinite=%llu max_abs=%.9g "
                     "ops=%zu blobs=%zu model_bytes=%llu weight_bytes=%llu\n",
                     ghostane::kProgramName, info.conversion_decision.c_str(), info.conversion_calls,
                     info.conversion_ms, info.conversion_report_path.c_str(), info.source_model_sha256.c_str(),
                     info.source_config_sha256.c_str(), info.source_tokenizer_sha256.c_str(), info.weight_tensors,
                     static_cast<unsigned long long>(info.weight_elements),
                     static_cast<unsigned long long>(info.weight_overflow_count),
                     static_cast<unsigned long long>(info.weight_nonfinite_count), info.weight_max_abs,
                     info.graph_operations, info.weight_blobs, static_cast<unsigned long long>(info.model_bytes),
                     static_cast<unsigned long long>(info.raw_weight_bytes));
      }
      if (info.affine_dequantize_ops != 0) {
        std::fprintf(stderr,
                     "%s: gemma w8a16 quantization profile=%s weight_precision=%s activation_precision=%s "
                     "op=constexpr_affine_dequantize granularity=per-output-channel axis=0 "
                     "source_tensors=%llu source_elements=%llu affine_ops=%llu int8_payload_bytes=%llu "
                     "scale_bytes=%llu logical_zero_point_bytes=%llu zero_rows=%llu clipped_values=%llu "
                     "max_abs_dequantization_error=%.9g rms_dequantization_error=%.9g\n",
                     ghostane::kProgramName, info.cache_profile.c_str(), info.weight_precision.c_str(),
                     info.activation_precision.c_str(),
                     static_cast<unsigned long long>(info.quantized_source_tensors),
                     static_cast<unsigned long long>(info.quantized_source_elements),
                     static_cast<unsigned long long>(info.affine_dequantize_ops),
                     static_cast<unsigned long long>(info.int8_weight_payload_bytes),
                     static_cast<unsigned long long>(info.scale_bytes),
                     static_cast<unsigned long long>(info.logical_zero_point_bytes),
                     static_cast<unsigned long long>(info.zero_weight_rows),
                     static_cast<unsigned long long>(info.clipped_weight_values),
                    info.max_abs_quantization_error, info.rms_quantization_error);
      }
      if (info.blockwise_shift_scale_ops != 0) {
        std::fprintf(stderr,
                     "%s: gemma w4a16 quantization profile=%s weight_precision=%s activation_precision=%s "
                     "op=constexpr_blockwise_shift_scale granularity=per-output-channel block_size=input_features axis=0 "
                     "packing=two-signed-int4-per-byte-low-nibble-first scale_dtype=fp16 offset=omitted-implicit-zero "
                     "source_tensors=%llu source_elements=%llu blocks=%llu blockwise_ops=%llu "
                     "packed_int4_payload_bytes=%llu scale_bytes=%llu zero_blocks=%llu clipped_values=%llu "
                     "max_abs_dequantization_error=%.9g rms_dequantization_error=%.9g\n",
                     ghostane::kProgramName, info.cache_profile.c_str(), info.weight_precision.c_str(),
                     info.activation_precision.c_str(),
                     static_cast<unsigned long long>(info.quantized_source_tensors),
                     static_cast<unsigned long long>(info.quantized_source_elements),
                     static_cast<unsigned long long>(info.int4_blocks),
                     static_cast<unsigned long long>(info.blockwise_shift_scale_ops),
                     static_cast<unsigned long long>(info.packed_int4_payload_bytes),
                     static_cast<unsigned long long>(info.scale_bytes),
                     static_cast<unsigned long long>(info.zero_weight_blocks),
                     static_cast<unsigned long long>(info.clipped_weight_values),
                     info.max_abs_quantization_error, info.rms_quantization_error);
      }
      if (info.activation_quantize_ops != 0) {
        std::fprintf(stderr,
                     "%s: gemma w8a8 activation quantization profile=%s activation_precision=%s "
                     "op=quantize+dequantize output_dtype=int8 activation_granularity=per-input-channel axis=-1 "
                     "zero_point=0 scale_dtype=float16 quantize_ops=%llu dequantize_ops=%llu "
                     "quantized_linear_ops=%llu/%llu scale_channels=%llu scale_bytes=%llu "
                     "logical_zero_point_bytes=%llu calibration=%s scope=\"%s\"\n",
                     ghostane::kProgramName, info.cache_profile.c_str(), info.activation_precision.c_str(),
                     static_cast<unsigned long long>(info.activation_quantize_ops),
                     static_cast<unsigned long long>(info.activation_dequantize_ops),
                     static_cast<unsigned long long>(info.activation_quantized_linear_ops),
                     static_cast<unsigned long long>(info.activation_total_weight_linear_ops),
                     static_cast<unsigned long long>(info.activation_scale_channels),
                     static_cast<unsigned long long>(info.activation_scale_bytes),
                     static_cast<unsigned long long>(info.activation_logical_zero_point_bytes),
                     info.activation_calibration.c_str(), info.activation_scope.c_str());
      }
      if (info.gguf_mode) {
        std::fprintf(stderr,
                     "%s: gemma gguf conversion decision=%s calls=%d conversion_ms=%.3f report=%s "
                     "source_dtype=%s source_gguf_sha256=%s weight_tensors=%zu weight_elements=%llu "
                     "overflow=%llu nonfinite=%llu max_abs=%.9g ops=%zu blobs=%zu model_bytes=%llu "
                     "weight_bytes=%llu\n",
                     ghostane::kProgramName, info.conversion_decision.c_str(), info.conversion_calls,
                     info.conversion_ms, info.conversion_report_path.c_str(), info.gguf_source_dtype.c_str(),
                     info.source_gguf_sha256.c_str(), info.weight_tensors,
                     static_cast<unsigned long long>(info.weight_elements),
                     static_cast<unsigned long long>(info.weight_overflow_count),
                     static_cast<unsigned long long>(info.weight_nonfinite_count), info.weight_max_abs,
                     info.graph_operations, info.weight_blobs,
                     static_cast<unsigned long long>(info.model_bytes),
                     static_cast<unsigned long long>(info.raw_weight_bytes));
      }
      if (info.mlx_mode) {
        std::fprintf(stderr,
                     "%s: gemma mlx conversion decision=%s calls=%d conversion_ms=%.3f report=%s "
                     "source_dtype=%s source_model_sha256=%s source_config_sha256=%s source_tokenizer_sha256=%s "
                     "weight_tensors=%zu weight_elements=%llu overflow=%llu nonfinite=%llu max_abs=%.9g "
                     "quantized_modules=%zu ops=%zu blobs=%zu model_bytes=%llu weight_bytes=%llu\n",
                     ghostane::kProgramName, info.conversion_decision.c_str(), info.conversion_calls,
                     info.conversion_ms, info.conversion_report_path.c_str(), info.mlx_source_dtype.c_str(),
                     info.source_model_sha256.c_str(), info.source_config_sha256.c_str(),
                     info.source_tokenizer_sha256.c_str(), info.weight_tensors,
                     static_cast<unsigned long long>(info.weight_elements),
                     static_cast<unsigned long long>(info.weight_overflow_count),
                     static_cast<unsigned long long>(info.weight_nonfinite_count), info.weight_max_abs,
                     info.mlx_quantized_modules, info.graph_operations, info.weight_blobs,
                     static_cast<unsigned long long>(info.model_bytes),
                     static_cast<unsigned long long>(info.raw_weight_bytes));
      }
      std::fprintf(stderr,
                   "%s: embedding engine ready: model=%s compute_units=%s profile=%s "
                   "bucket=%zu tokens (/health 200 ok)\n",
                   ghostane::kProgramName, info.model_name.c_str(), info.cache_compute_units.c_str(),
                   info.cache_profile.c_str(), info.bucket_tokens);
      {
        std::string bucket_functions;
        for (const ghostane::GemmaTextBucket &bucket : info.text_buckets) {
          if (!bucket_functions.empty()) bucket_functions += ",";
          bucket_functions += bucket.function + ":" + std::to_string(bucket.tokens);
        }
        std::fprintf(stderr,
                     "%s: gemma text context: context_length=%zu tokens max_context_length=%zu tokens "
                     "buckets=[%s] allow_truncate=%s truncation_policy=%s\n",
                     ghostane::kProgramName, info.context_limit, info.max_context_length,
                     bucket_functions.c_str(), info.allow_truncate ? "true" : "false",
                     info.allow_truncate ? "explicit-truncate-to-context-limit" : "reject-overlong");
      }
      const ghostane::ModelMetadata &md = loaded->metadata();
      std::fprintf(stderr,
                   "%s: ane quant: requested_quant=%s source_dtype=%s effective_profile=%s "
                   "profile=%s weight_conversion=%s weight_precision=%s activation_precision=%s "
                   "weight_quantization=%s\n",
                   ghostane::kProgramName, md.requested_quant.c_str(), md.source_dtype.c_str(),
                   md.effective_profile.c_str(), md.profile.c_str(), md.weight_conversion.c_str(),
                   md.weight_precision.c_str(), md.activation_precision.c_str(), md.weight_quantization.c_str());
      log_quant_selection(md);
    });
    std::fprintf(stderr,
                 "%s listening on http://%s:%u (loading %s; /health returns 503; read/write timeout=%ds; "
                 "parallelism=%d)\n",
                 ghostane::kProgramName, server.host().c_str(), static_cast<unsigned>(server.port()),
                 wemm_model_directory_mode
                     ? "WeMM-Embedding-Omni private ANE trunk (CPU FP32 GDN/attention aux)"
                      : (gguf_model_file_mode
                              ? "EmbeddingGemma 2 GGUF native conversion (F16/BF16/Q8_0/K-quant text trunk -> Core ML embed_64; optional paired vision/audio towers)"
                             : "EmbeddingGemma 2 Core ML model"),
                  server.timeout_seconds(), server.parallelism());
  } else {
    std::fprintf(stderr,
                 "%s listening on http://%s:%u (%s; inference model not loaded; /health returns 503; "
                 "read/write timeout=%ds; parallelism=%d)\n",
                 ghostane::kProgramName, server.host().c_str(), static_cast<unsigned>(server.port()),
                 gguf_tokenizer ? "tokenizer loaded" : "tokenizer not loaded", server.timeout_seconds(),
                 server.parallelism());
  }

  int exit_code = 0;
  try {
    server.serve([&load_failed] { return ghostane::shutdown_requested() || load_failed.load(); });
  } catch (const std::exception &error) {
    std::fprintf(stderr, "%s: %s\n", ghostane::kProgramName, error.what());
    exit_code = 1;
  }
  if (loader.joinable()) loader.join();
  if (load_failed.load()) {
    std::fprintf(stderr, "%s: failed to load embedding model from '%s': %s\n", ghostane::kProgramName,
                 model_dir.c_str(), load_error.c_str());
    return 1;
  }
  return exit_code;
}
