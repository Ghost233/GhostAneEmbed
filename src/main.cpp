#include <atomic>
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
#include "coreml_cache.h"
#include "embedding_http.h"
#include "gemma_embedding.h"
#include "gemma_gguf_converter.h"
#include "gemma_safetensors_converter.h"
#include "gguf.h"
#include "health.h"
#include "http_auth.h"
#include "http_server.h"
#include "json_dom.h"
#include "metrics.h"
#include "model_metadata.h"
#include "pooling.h"
#include "readiness.h"
#include "self_check.h"
#include "signals.h"
#include "tokenizer.h"
#include "tokenizer_http.h"
#include "wemm_chunk_check.h"
#include "wemm_embedding.h"
#include "wemm_model.h"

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
        if (!parsed.options.mmproj.empty()) {
          std::fprintf(stderr, "%s: option '--mmproj' is only supported for EmbeddingGemma 2 models\n",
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
          pooling_constraint = ghostane::wemm_pooling_constraint(wemm_config.embedding_token_id);
        } catch (const std::exception &config_error) {
          std::fprintf(stderr, "%s: invalid WeMM model configuration: %s\n", ghostane::kProgramName,
                       config_error.what());
          return 1;
        }
      } else {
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
      if (parsed.options.pooling_explicit) {
        std::fprintf(stderr,
                     "%s: option '--pooling' is only valid with a loaded embedding model directory "
                     "(EmbeddingGemma 2 Core ML or WeMM-Embedding-Omni-0.9B)\n",
                     ghostane::kProgramName);
        return 1;
      }
      std::string error;
      const std::optional<ghostane::gguf::Metadata> metadata =
          ghostane::gguf::read_metadata(parsed.options.model, &error);
      if (!metadata) {
        std::fprintf(stderr, "%s: failed to load tokenizer from '%s': %s\n", ghostane::kProgramName,
                     parsed.options.model.c_str(), error.c_str());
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
        // T15: a complete high-precision GGUF is a full text-trunk model source;
        // metadata-only GGUF files keep the T02 tokenizer-only serving mode.
        gguf_model_file_mode = true;
        model_directory_mode = true;
        model_dir = parsed.options.model;
        resolve_cache_directory();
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
  ghostane::MetricsRegistry metrics(parsed.options.metrics);

  auto dispatch = [&readiness, &gguf_tokenizer, &engine_mutex, &gemma_engine, &wemm_engine,
                   wemm_model_directory_mode, alias = parsed.options.alias](const ghostane::HttpRequest &request) -> ghostane::HttpResponse {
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
        if (auto response = ghostane::handle_embedding_request(request, backend, readiness.state(), alias)) {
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
        if (request.path() == "/metrics") {
          if (auto response = ghostane::handle_metrics_request(request, metrics)) return *response;
        }
        ghostane::RequestTimer timer(metrics, request);
        ghostane::HttpResponse response = dispatch(request);
        timer.finish(response);
        return response;
      },
      parsed.options.timeout_seconds);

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
    loader = std::thread([&readiness, &engine_mutex, &gemma_engine, &wemm_engine, &load_failed,
                          &load_error, &metrics, model_dir, cache_dir, mmproj = parsed.options.mmproj,
                          wemm_model_directory_mode, quant_mode, preload_all]() {
      if (wemm_model_directory_mode) {
        ghostane::WemmEmbeddingOptions options;
        options.model_dir = model_dir;
        options.cache_dir = cache_dir;
        options.quant = quant_mode;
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
        metrics.set_modality_tower("text", "loaded", true);
        metrics.set_modality_tower("vision", info.vision_available ? "loaded" : "unavailable",
                                   info.vision_available);
        metrics.set_modality_tower("audio", "unavailable", false);
        {
          std::string preloaded;
          std::string unavailable;
          if (info.vision_available) preloaded = "vision";
          else unavailable = "vision";
          if (!unavailable.empty()) unavailable += ",";
          unavailable += "audio";
          std::fprintf(stderr,
                       "%s: preload-all: requested=%s preloaded_towers=[%s] lazy_unloaded_towers=[] "
                       "unavailable_towers=[%s] shared_text_bucket=%s note=wemm-vision-loaded-during-engine-load\n",
                       ghostane::kProgramName, preload_all ? "yes" : "no", preloaded.c_str(), unavailable.c_str(),
                       info.vision_available ? "available" : "none");
        }
        std::fprintf(stderr,
                     "%s: embedding engine ready: model=%s compute_units=privateANE+CPU profile=ane-fp16+cpu-fp32 "
                     "bucket=%d tokens output_dim=%d ane_trunk_layers=%d ane_kernels=%d (/health 200 ok)\n",
                     ghostane::kProgramName, info.model_name.c_str(), info.bucket_tokens,
                     info.output_dimension, info.layers, info.kernel_count);
        const ghostane::ModelMetadata &md = loaded->metadata();
        std::fprintf(stderr,
                     "%s: ane quant: requested_quant=%s source_dtype=%s effective_profile=%s "
                     "profile=%s weight_conversion=%s\n",
                     ghostane::kProgramName, md.requested_quant.c_str(), md.source_dtype.c_str(),
                     md.effective_profile.c_str(), md.profile.c_str(), md.weight_conversion.c_str());
        return;
      }
      ghostane::GemmaEmbeddingOptions options;
      options.model_dir = model_dir;
      options.cache_dir = cache_dir;
      options.mmproj = mmproj;
      options.quant = quant_mode;
      options.metrics = &metrics;
      options.preload_all = preload_all;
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
      std::fprintf(stderr, "%s: compiled Core ML model cache: %s\n", ghostane::kProgramName,
                   info.compiled_model_path.c_str());
      const std::string quoted_reason = ghostane::json_escape(info.cache_reason);
      std::fprintf(stderr,
                   "%s: coreml cache decision=%s action=%s key=%s source_fingerprint=%s profile=%s "
                   "compute_units=%s bucket_tokens=%zu manifest=%s artifact=%s validate_ms=%.3f compile_ms=%.3f "
                   "load_ms=%.3f total_ms=%.3f compile_calls=%d reason=%s\n",
                   ghostane::kProgramName, info.cache_decision.c_str(), info.cache_action.c_str(),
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
                     "modalities=[text,image] (%s)\n",
                     ghostane::kProgramName, vision_preloaded ? "preloaded" : "lazy-unloaded",
                     info.vision_source.c_str(), info.vision_package_path.c_str(),
                     info.vision_position_embeddings_path.c_str(),
                     vision_preloaded
                         ? "preloaded before readiness; first image request performs no tower compile/load"
                         : "startup loaded the text tower only; vision compiles/loads lazily on the first image request");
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
      std::fprintf(stderr,
                   "%s: embedding engine ready: model=%s compute_units=cpuAndNeuralEngine profile=fp16 "
                   "bucket=64 tokens (/health 200 ok)\n",
                   ghostane::kProgramName, info.model_name.c_str());
      const ghostane::ModelMetadata &md = loaded->metadata();
      std::fprintf(stderr,
                   "%s: ane quant: requested_quant=%s source_dtype=%s effective_profile=%s "
                   "profile=%s weight_conversion=%s\n",
                   ghostane::kProgramName, md.requested_quant.c_str(), md.source_dtype.c_str(),
                   md.effective_profile.c_str(), md.profile.c_str(), md.weight_conversion.c_str());
    });
    std::fprintf(stderr, "%s listening on http://%s:%u (loading %s; /health returns 503; read/write timeout=%ds)\n",
                 ghostane::kProgramName, server.host().c_str(), static_cast<unsigned>(server.port()),
                 wemm_model_directory_mode
                     ? "WeMM-Embedding-Omni-0.9B private ANE trunk (24 layers; CPU FP32 GDN/attention aux)"
                      : (gguf_model_file_mode
                             ? "EmbeddingGemma 2 high-precision GGUF native conversion (F16/BF16 -> Core ML embed_64)"
                             : "EmbeddingGemma 2 Core ML model"),
                  server.timeout_seconds());
  } else {
    std::fprintf(stderr,
                 "%s listening on http://%s:%u (%s; inference model not loaded; /health returns 503; "
                 "read/write timeout=%ds)\n",
                 ghostane::kProgramName, server.host().c_str(), static_cast<unsigned>(server.port()),
                 gguf_tokenizer ? "tokenizer loaded" : "tokenizer not loaded", server.timeout_seconds());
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