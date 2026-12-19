#include "wemm_embedding.h"

#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "cli.h"
#include "ane_quant.h"
#include "json_dom.h"
#include "metrics.h"
#include "modality_idle.h"
#include "quant_selection.h"
#include "wemm_tokenizer.h"
#include "wemm_audio.h"
#include "wemm_long_context.h"
#include "wemm_gguf_audio.h"
#include "wemm_gguf_source.h"
#include "wemm_mlx_source.h"
#include "wemm_task_prompt.h"
#include "wemm_video.h"
#include "wemm_vision.h"
#include "wemm_vision_gguf.h"
#include "wemm_weights.h"

namespace ghostane {
namespace {

bool file_exists(const std::string &path) {
  struct stat st {};
  return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool dir_exists(const std::string &path) {
  struct stat st {};
  return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

double peak_rss_mb() {
  struct rusage usage {};
  if (::getrusage(RUSAGE_SELF, &usage) != 0) return 0.0;
  // macOS reports ru_maxrss in bytes.
  return static_cast<double>(usage.ru_maxrss) / (1024.0 * 1024.0);
}

std::string path_basename(const std::string &path) {
  const std::size_t slash = path.find_last_of('/');
  return slash == std::string::npos ? path : path.substr(slash + 1);
}

std::string sysctl_string(const char *name) {
  char buffer[256];
  std::size_t size = sizeof(buffer);
  if (::sysctlbyname(name, buffer, &size, nullptr, 0) != 0) return {};
  if (size > 0 && buffer[size - 1] == '\0') --size;
  return std::string(buffer, size);
}

// Stable runtime device identity recorded by quant-selection records. Keeps
// WeMM auto from accepting measurements taken on a different architecture,
// machine model or chip.
std::string wemm_runtime_device_identity() {
  const std::string arch = sysctl_string("hw.machine");
  const std::string model = sysctl_string("hw.model");
  const std::string chip = sysctl_string("machdep.cpu.brand_string");
  return (arch.empty() ? std::string("unknown-arch") : arch) + "/" +
         (model.empty() ? std::string("unknown-model") : model) + "/" +
         (chip.empty() ? std::string("unknown-chip") : chip);
}

std::string wemm_serving_modalities(bool vision, bool audio) {
  std::string out = "text";
  if (vision) out += ",image,video";
  if (audio) out += ",audio";
  return out;
}

std::string read_small_file(const std::string &path) {
  FILE *file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) return {};
  std::string text;
  char buffer[4096];
  std::size_t got = 0;
  while ((got = std::fread(buffer, 1, sizeof(buffer), file)) > 0) text.append(buffer, got);
  std::fclose(file);
  return text;
}

// T25b: resolve an optional requested MRL dimension against the loaded model's
// config-declared supported set; 0 selects the native default dimension.
bool resolve_wemm_dimension(const ModelMetadata &metadata, std::size_t requested, std::size_t *out,
                            std::string *error) {
  const std::size_t value = requested == 0 ? metadata.default_dimensions : requested;
  if (value > static_cast<std::size_t>(std::numeric_limits<long long>::max())) {
    if (error != nullptr) *error = "'dimensions' value is out of range for this model";
    return false;
  }
  return validate_dimensions(metadata, static_cast<long long>(value), out, error);
}

}  // namespace

bool looks_like_wemm_model_directory(const std::string &model_dir) {
  if (!dir_exists(model_dir)) return false;
  // An explicit EmbeddingGemma 2 Core ML package always wins.
  if (dir_exists(model_dir + "/EmbeddingGemma2Text.mlpackage")) return false;
  if (file_exists(model_dir + "/config.json") &&
      (file_exists(model_dir + "/model.safetensors") ||
       file_exists(model_dir + "/model.safetensors.index.json"))) {
    return true;
  }
  const std::string config_text = read_small_file(model_dir + "/config.json");
  if (config_text.find("WeMMEmbeddingOmniModel") != std::string::npos ||
      config_text.find("WeMMOmniEmbedding") != std::string::npos) {
    return true;
  }
  return false;
}

bool validate_wemm_model_directory(const std::string &model_dir, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  if (!dir_exists(model_dir)) return fail("WeMM model directory does not exist: '" + model_dir + "'");
  for (const char *name : {"config.json", "tokenizer.json"}) {
    const std::string path = model_dir + "/" + name;
    if (!file_exists(path)) {
      return fail("directory without a compatible WeMM-Embedding-Omni checkpoint: missing '" +
                  std::string(name) + "' in '" + model_dir + "'");
    }
  }
  SafetensorsLayout layout;
  std::string layout_error;
  if (!resolve_safetensors_layout(model_dir, &layout, &layout_error)) {
    return fail("directory without a compatible WeMM-Embedding-Omni checkpoint: " + layout_error);
  }
  WemmConfig config;
  try {
    config = load_wemm_config(model_dir);
  } catch (const std::exception &e) {
    return fail(std::string("invalid WeMM model configuration: ") + e.what());
  }
  try {
    const SafetensorsFile weights = SafetensorsFile::open_model_dir_readonly(model_dir);
    std::string inventory_error;
    if (wemm_mlx_config_present(model_dir)) {
      WemmMlxQuantizationPlan plan;
      std::string plan_error;
      if (!wemm_mlx_load_plan(model_dir, &plan, &plan_error)) {
        return fail("invalid WeMM MLX quantization config: " + plan_error);
      }
      const WemmWeightSource source(weights, plan);
      if (!source.validate_mlx_inventory(config, &inventory_error)) {
        return fail("invalid " + source.family_label() + " WeMM source: " + inventory_error);
      }
    } else {
      const WemmWeightSource source(weights);
      if (!source.validate_dense_inventory(config, &inventory_error)) {
        return fail("invalid WeMM safetensors source: " + inventory_error);
      }
    }
  } catch (const std::exception &e) {
    return fail(std::string("read-only WeMM safetensors source rejected: ") + e.what());
  }
  return true;
}

struct WemmEmbeddingEngine::Impl {
  WemmEmbeddingInfo info;
  ModelMetadata metadata;
  WemmTokenizer tokenizer;
  WemmTaskPrompts task_prompts;
  std::unique_ptr<WemmAneModel> model;
  // WeMM's persistent ANE kernels and their request scratch buffers are a
  // single shared stateful engine. Serialize embed calls so concurrent HTTP
  // lanes (-np > 1) cannot cross-contaminate each other's activations/timings;
  // connection handling and control endpoints still run concurrently.
  mutable std::mutex inference_mutex;
  // T54d: media tower lifecycle. The vision/audio shared_ptrs are read and
  // written while the ModalityIdleController media lock is held (media lease,
  // release callback, or single-threaded preload during load). state_mutex
  // guards the shared_ptrs and the lifecycle fields copied into /props.
  std::shared_ptr<const WemmVisionTower> vision;
  std::shared_ptr<const WemmAudioTower> audio;
  std::string model_dir;
  std::string vision_mmproj;
  std::string audio_mmproj;
  bool gguf_source = false;
  MetricsRegistry *metrics = nullptr;
  std::shared_ptr<ModalityIdleController> idle;
  mutable std::mutex state_mutex;

  ~Impl() {
    if (idle) {
      idle->stop();
      idle.reset();
    }
  }
  // Refreshes info.vision_state/audio_state and metadata.modality_towers from
  // the real loaded tower handles. Caller must not hold state_mutex.
  void sync_tower_state();
  std::shared_ptr<const WemmVisionTower> vision_tower() const;
  std::shared_ptr<const WemmAudioTower> audio_tower() const;
  // Loads one available tower on demand (or during explicit preload). Callers
  // hold the media lease during requests, or run single-threaded during load.
  bool ensure_vision_loaded(std::string *error, bool preload = false);
  bool ensure_audio_loaded(std::string *error, bool preload = false);
  // ModalityIdleController release callback: runs with the media lock held,
  // so no media request can be using the released shared_ptrs.
  void release_idle_modalities(const std::vector<ModalityIdleController::Resource> &resources);
};

WemmEmbeddingEngine::WemmEmbeddingEngine() : impl_(std::make_unique<Impl>()) {}
WemmEmbeddingEngine::~WemmEmbeddingEngine() = default;

namespace {

// T54a2: every WeMM multimodal path plans its rendered native token sequence
// against the same effective context_length and explicit --allow-truncate
// policy as text, protecting the native template and paired media markers.
EmbedResultKind plan_wemm_multimodal_locked(const WemmEmbeddingInfo &info, const char *label,
                                            std::vector<int> *token_ids, WemmMediaRunPlan *plan,
                                            double request_start, std::string *error) {
  *plan = plan_wemm_media_run(*token_ids, info.context_length, info.allow_truncate);
  if (!plan->ok) {
    std::fprintf(stderr,
                 "%s: wemm %s request rejected: tokens=%zu limit=%zu allow_truncate=%s total_ms=%.3f "
                 "reason=\"%s\"\n",
                 kProgramName, label, plan->original_tokens, info.context_length,
                 info.allow_truncate ? "true" : "false", now_ms() - request_start, plan->error.c_str());
    if (error != nullptr) *error = plan->error;
    return EmbedResultKind::kRejected;
  }
  *token_ids = plan->token_ids;
  return EmbedResultKind::kOk;
}

}  // namespace

void WemmEmbeddingEngine::Impl::sync_tower_state() {
  std::lock_guard<std::mutex> lock(state_mutex);
  const bool vision_loaded = vision != nullptr;
  const bool audio_loaded = audio != nullptr;
  info.vision_state = info.vision_available ? (vision_loaded ? "loaded" : "unloaded") : "unavailable";
  info.audio_state = info.audio_available ? (audio_loaded ? "loaded" : "unloaded") : "unavailable";
  metadata.modality_towers = {
      {"text", true, true, "loaded"},
      {"vision", info.vision_available, vision_loaded, info.vision_state},
      {"audio", info.audio_available, audio_loaded, info.audio_state},
  };
  if (metadata.audio_resource.present) metadata.audio_resource.loaded = audio_loaded;
  if (metadata.vision_source.has_value()) metadata.vision_source->state = info.vision_state;
}

std::shared_ptr<const WemmVisionTower> WemmEmbeddingEngine::Impl::vision_tower() const {
  std::lock_guard<std::mutex> lock(state_mutex);
  return vision;
}

std::shared_ptr<const WemmAudioTower> WemmEmbeddingEngine::Impl::audio_tower() const {
  std::lock_guard<std::mutex> lock(state_mutex);
  return audio;
}

bool WemmEmbeddingEngine::Impl::ensure_vision_loaded(std::string *error, bool preload) {
  {
    std::lock_guard<std::mutex> lock(state_mutex);
    if (vision != nullptr) return true;
    if (!info.vision_available) {
      if (error) *error = "image input is not available: this WeMM model directory has no vision weights (model.visual.* tensors); text-only serving remains available";
      return false;
    }
  }
  const char *phase = preload ? "preload" : "lazy load";
  if (metrics != nullptr) metrics->set_modality_tower("vision", "loading", true);
  std::fprintf(stderr,
               "%s: wemm vision tower: %s requested: state=unloaded -> loading function=vision_280 "
               "device=cpu profile=cpu-fp32 compute_units=cpu\n",
               kProgramName, phase);
  const double start = now_ms();
  std::string load_error;
  std::shared_ptr<const WemmVisionTower> loaded =
      (gguf_source && !vision_mmproj.empty())
          ? WemmVisionTower::load_from_gguf(vision_mmproj, &load_error)
          : WemmVisionTower::load(model_dir, &load_error);
  if (!loaded) {
    if (metrics != nullptr) metrics->set_modality_tower("vision", "unloaded", true);
    std::fprintf(stderr, "%s: wemm vision tower: %s failed: state=loading -> unloaded reason=\"%s\"\n",
                 kProgramName, phase, load_error.c_str());
    if (error) *error = "WeMM vision tower failed to load: " + load_error;
    return false;
  }
  const WemmVisionLoadInfo &v = loaded->load_info();
  const double load_ms = now_ms() - start;
  {
    std::lock_guard<std::mutex> lock(state_mutex);
    vision = loaded;
    info.vision_available = v.available;
    info.vision_detail = v.detail;
    info.vision_profile = v.profile;
    info.vision_compute_units = v.compute_units;
    info.vision_blocks = v.blocks;
    info.vision_hidden = v.hidden;
    info.vision_out_hidden = v.out_hidden;
    info.vision_weight_tensors = v.weight_tensors;
    info.vision_weight_bytes_fp32 = v.weight_bytes_fp32;
    info.vision_load_ms = v.load_ms;
    info.vision_peak_rss_bytes = v.peak_rss_bytes;
  }
  sync_tower_state();
  if (idle) idle->note_loaded(ModalityIdleController::Resource::kVision, true);
  if (metrics != nullptr) metrics->set_modality_tower("vision", "loaded", true);
  std::fprintf(stderr,
               "%s: wemm vision tower ready: state=%s function=vision_280 device=cpu profile=%s "
               "compute_units=%s blocks=%d weight_tensors=%zu weight_bytes_fp32=%zu load_ms=%.1f "
               "peak_rss_mb=%.1f total_ms=%.1f\n",
               kProgramName, preload ? "preloaded" : "lazy-loaded", v.profile.c_str(),
               v.compute_units.c_str(), v.blocks, v.weight_tensors, v.weight_bytes_fp32, v.load_ms,
               static_cast<double>(v.peak_rss_bytes) / (1024.0 * 1024.0), load_ms);
  return true;
}

bool WemmEmbeddingEngine::Impl::ensure_audio_loaded(std::string *error, bool preload) {
  {
    std::lock_guard<std::mutex> lock(state_mutex);
    if (audio != nullptr) return true;
    if (!info.audio_available) {
      if (error) *error = "audio input is not available: no WeMM audio tower is loaded (a WeMM safetensors model directory is missing model.audio.* weights, or a WeMM GGUF text pack was started without -mm/--mmproj <audio.gguf>); other modalities remain available";
      return false;
    }
  }
  const char *phase = preload ? "preload" : "lazy load";
  if (metrics != nullptr) metrics->set_modality_tower("audio", "loading", true);
  std::fprintf(stderr,
               "%s: wemm audio tower: %s requested: state=unloaded -> loading function=wemm_audio_whisper_qformer "
               "device=cpu profile=cpu-fp32 compute_units=cpu\n",
               kProgramName, phase);
  const double start = now_ms();
  std::string load_error;
  std::shared_ptr<const WemmAudioTower> loaded =
      (gguf_source && !audio_mmproj.empty()) ? WemmAudioTower::load_gguf(audio_mmproj, &load_error)
                                       : WemmAudioTower::load(model_dir, &load_error);
  if (!loaded) {
    if (metrics != nullptr) metrics->set_modality_tower("audio", "unloaded", true);
    std::fprintf(stderr, "%s: wemm audio tower: %s failed: state=loading -> unloaded reason=\"%s\"\n",
                 kProgramName, phase, load_error.c_str());
    if (error) *error = "WeMM audio tower failed to load: " + load_error;
    return false;
  }
  const WemmAudioLoadInfo &a = loaded->load_info();
  const double load_ms = now_ms() - start;
  {
    std::lock_guard<std::mutex> lock(state_mutex);
    audio = loaded;
    info.audio_available = a.available;
    info.audio_detail = a.detail;
    info.audio_profile = a.profile;
    info.audio_compute_units = a.compute_units;
    info.audio_format = a.format;
    info.audio_source_dtype = a.source_dtype;
    info.audio_resource_path = a.resource_path;
    info.audio_architecture = a.architecture;
    info.audio_protocol = a.protocol;
    info.audio_config_sha256 = a.config_sha256;
    info.audio_source_config_sha256 = a.source_config_sha256;
    info.audio_weight_source = a.weight_source;
    info.audio_resource_bytes = a.resource_bytes;
    info.audio_whisper_layers = a.whisper_layers;
    info.audio_qformer_layers = a.qformer_layers;
    info.audio_hidden = a.hidden;
    info.audio_out_hidden = a.out_hidden;
    info.audio_mel_bins = a.mel_bins;
    info.audio_weight_tensors = a.weight_tensors;
    info.audio_weight_bytes_fp32 = a.weight_bytes_fp32;
    info.audio_load_ms = a.load_ms;
    info.audio_peak_rss_bytes = a.peak_rss_bytes;
  }
  sync_tower_state();
  if (idle) idle->note_loaded(ModalityIdleController::Resource::kAudio, true);
  if (metrics != nullptr) metrics->set_modality_tower("audio", "loaded", true);
  std::fprintf(stderr,
               "%s: wemm audio tower ready: state=%s function=wemm_audio_whisper_qformer device=cpu profile=%s "
               "compute_units=%s format=%s source_dtype=%s weight_source=%s resource=%s "
               "whisper_layers=%d qformer_layers=%d weight_tensors=%zu weight_bytes_fp32=%zu "
               "resource_bytes=%zu load_ms=%.1f peak_rss_mb=%.1f total_ms=%.1f\n",
               kProgramName, preload ? "preloaded" : "lazy-loaded", a.profile.c_str(),
               a.compute_units.c_str(), a.format.c_str(), a.source_dtype.c_str(), a.weight_source.c_str(),
               a.resource_path.c_str(), a.whisper_layers, a.qformer_layers, a.weight_tensors,
               a.weight_bytes_fp32, a.resource_bytes, a.load_ms,
               static_cast<double>(a.peak_rss_bytes) / (1024.0 * 1024.0), load_ms);
  return true;
}

void WemmEmbeddingEngine::Impl::release_idle_modalities(
    const std::vector<ModalityIdleController::Resource> &resources) {
  if (resources.empty()) return;
  std::vector<std::string> released;
  const long long timeout_ms = idle ? static_cast<long long>(idle->timeout().count()) : 0;
  for (const ModalityIdleController::Resource resource : resources) {
    if (resource == ModalityIdleController::Resource::kVision) {
      bool loaded = false;
      {
        std::lock_guard<std::mutex> lock(state_mutex);
        loaded = vision != nullptr;
      }
      if (!loaded) continue;
      if (metrics != nullptr) metrics->set_modality_tower("vision", "unloading", true);
      std::fprintf(stderr,
                   "%s: modality idle unload: tower=vision state=loaded -> unloading (timeout_ms=%lld)\n",
                   kProgramName, timeout_ms);
      {
        std::lock_guard<std::mutex> lock(state_mutex);
        vision.reset();
      }
      released.push_back("vision");
      if (metrics != nullptr) metrics->set_modality_tower("vision", "unloaded", true);
      std::fprintf(stderr, "%s: modality idle unload: tower=vision state=unloading -> unloaded\n",
                   kProgramName);
    } else if (resource == ModalityIdleController::Resource::kAudio) {
      bool loaded = false;
      {
        std::lock_guard<std::mutex> lock(state_mutex);
        loaded = audio != nullptr;
      }
      if (!loaded) continue;
      if (metrics != nullptr) metrics->set_modality_tower("audio", "unloading", true);
      std::fprintf(stderr,
                   "%s: modality idle unload: tower=audio state=loaded -> unloading (timeout_ms=%lld)\n",
                   kProgramName, timeout_ms);
      {
        std::lock_guard<std::mutex> lock(state_mutex);
        audio.reset();
      }
      released.push_back("audio");
      if (metrics != nullptr) metrics->set_modality_tower("audio", "unloaded", true);
      std::fprintf(stderr, "%s: modality idle unload: tower=audio state=unloading -> unloaded\n",
                   kProgramName);
    }
  }
  sync_tower_state();
  if (!released.empty()) {
    std::string joined;
    for (const std::string &name : released) {
      if (!joined.empty()) joined += ",";
      joined += name;
    }
    std::fprintf(stderr,
                 "%s: modality idle unload: timeout_ms=%lld released=[%s] "
                 "note=wemm-cpu-towers-released-private-ane-text-trunk-online\n",
                 kProgramName, timeout_ms, joined.c_str());
  }
}

WemmGgufMmprojKind classify_and_validate_wemm_mmproj(const std::string &path, std::string *error) {
  std::string meta_error;
  const std::optional<gguf::Metadata> metadata = gguf::read_metadata(path, &meta_error);
  if (!metadata) {
    std::string v_err;
    validate_wemm_vision_gguf_file(path, &v_err);
    if (error != nullptr) *error = v_err.empty() ? ("WeMM GGUF --mmproj rejected: " + meta_error) : v_err;
    return WemmGgufMmprojKind::kInvalid;
  }
  if (wemm_gguf_audio_metadata_is_candidate(*metadata)) {
    return validate_wemm_gguf_audio_file(path, error) ? WemmGgufMmprojKind::kAudio
                                                      : WemmGgufMmprojKind::kInvalid;
  }
  if (wemm_vision_gguf_metadata_is_candidate(*metadata)) {
    return validate_wemm_vision_gguf_file(path, error) ? WemmGgufMmprojKind::kVision
                                                       : WemmGgufMmprojKind::kInvalid;
  }
  std::string v_err;
  std::string a_err;
  validate_wemm_vision_gguf_file(path, &v_err);
  validate_wemm_gguf_audio_file(path, &a_err);
  if (error != nullptr) *error = v_err + "; " + a_err;
  return WemmGgufMmprojKind::kInvalid;
}

bool resolve_wemm_gguf_companions(const std::string &mmproj, const std::string &audio_mmproj,
                                  WemmGgufCompanions *out, std::string *error) {
  WemmGgufCompanions resolved;
  auto fail = [&](const std::string &message) {
    if (error != nullptr) *error = message;
    return false;
  };
  if (mmproj.empty() && audio_mmproj.empty()) {
    if (out != nullptr) *out = resolved;
    return true;
  }
  if (audio_mmproj.empty()) {
    std::string detail;
    const WemmGgufMmprojKind kind = classify_and_validate_wemm_mmproj(mmproj, &detail);
    if (kind == WemmGgufMmprojKind::kInvalid) {
      return fail("WeMM GGUF mmproj '" + mmproj + "' rejected: " +
                  (detail.empty() ? std::string("invalid or unsupported GGUF resource") : detail));
    }
    if (kind == WemmGgufMmprojKind::kVision) resolved.vision_mmproj = mmproj;
    else resolved.audio_mmproj = mmproj;
    if (out != nullptr) *out = resolved;
    return true;
  }
  std::string audio_error;
  const WemmGgufMmprojKind audio_kind = classify_and_validate_wemm_mmproj(audio_mmproj, &audio_error);
  if (audio_kind == WemmGgufMmprojKind::kInvalid) {
    return fail("WeMM GGUF audio mmproj '" + audio_mmproj + "' rejected: " +
                (audio_error.empty() ? std::string("invalid or unsupported GGUF resource") : audio_error));
  }
  if (audio_kind != WemmGgufMmprojKind::kAudio) {
    return fail("WeMM GGUF audio mmproj '" + audio_mmproj +
                "' rejected: expected a WeMM audio GGUF projection resource "
                "(general.architecture=wemm_audio), but this file is a vision clip mmproj "
                "(general.architecture=clip); pass vision resources via -mm/--mmproj");
  }
  resolved.audio_mmproj = audio_mmproj;
  if (!mmproj.empty()) {
    std::string vision_error;
    const WemmGgufMmprojKind kind = classify_and_validate_wemm_mmproj(mmproj, &vision_error);
    if (kind == WemmGgufMmprojKind::kInvalid) {
      return fail("WeMM GGUF mmproj '" + mmproj + "' rejected: " +
                  (vision_error.empty() ? std::string("invalid or unsupported GGUF resource") : vision_error));
    }
    if (kind == WemmGgufMmprojKind::kAudio) {
      return fail("WeMM GGUF companion resources rejected: both -mm/--mmproj '" + mmproj +
                  "' and --audio-mmproj '" + audio_mmproj +
                  "' name WeMM audio GGUF projection resources (general.architecture=wemm_audio); "
                  "pass the vision clip mmproj via -mm/--mmproj and the audio resource via --audio-mmproj");
    }
    resolved.vision_mmproj = mmproj;
  }
  if (out != nullptr) *out = resolved;
  return true;
}

std::shared_ptr<const WemmEmbeddingEngine> WemmEmbeddingEngine::load(
    const WemmEmbeddingOptions &options, std::string *error) {
  auto fail = [&](const std::string &message) -> std::shared_ptr<const WemmEmbeddingEngine> {
    if (error != nullptr) *error = message;
    return nullptr;
  };
  // T26: a regular file argument selects the self-contained WeMM GGUF text-pack
  // importer; directories keep the safetensors / MLX affine source paths.
  const bool gguf_source = wemm_gguf_path_is_file(options.model_dir);
  if (!gguf_source && !options.mmproj.empty()) {
    return fail("option '--mmproj' is only supported for EmbeddingGemma 2 models and WeMM GGUF text packs; "
                "WeMM safetensors model directories already carry their vision/audio weights in model.safetensors");
  }
  if (!gguf_source && !options.audio_mmproj.empty()) {
    return fail("option '--audio-mmproj' is only supported for WeMM GGUF text packs; WeMM safetensors "
                "model directories already carry their vision/audio weights in model.safetensors");
  }
  std::string validation_error;
  WemmGgufCompanions companions;
  if (gguf_source) {
    if (!validate_wemm_gguf_file(options.model_dir, &validation_error)) return fail(validation_error);
    if (!resolve_wemm_gguf_companions(options.mmproj, options.audio_mmproj, &companions, &validation_error)) {
      return fail(validation_error);
    }
  } else if (!validate_wemm_model_directory(options.model_dir, &validation_error)) {
    return fail(validation_error);
  }
  if (!ane_quant_supported_for_backend(AneQuantBackend::kWemmAnE, options.quant)) {
    return fail(std::string("option '--ane-quant ") + ane_quant_mode_name(options.quant) +
                "' is not supported by the WeMM ANE backend; implemented modes for WeMM are '" +
                ane_quant_backend_implemented_values(AneQuantBackend::kWemmAnE) + "'");
  }
  const double total_start = now_ms();
  std::shared_ptr<WemmEmbeddingEngine> engine(new WemmEmbeddingEngine());
  Impl &s = *engine->impl_;
  s.info.model_dir = options.model_dir;

  const double tokenizer_start = now_ms();
  try {
    if (gguf_source) {
      std::string metadata_error;
      const std::optional<gguf::Metadata> metadata = gguf::read_metadata(options.model_dir, &metadata_error);
      if (!metadata) throw std::runtime_error(metadata_error);
      std::string tokenizer_error;
      if (!WemmTokenizer::from_gguf_metadata(*metadata, &s.tokenizer, &tokenizer_error)) {
        throw std::runtime_error(tokenizer_error);
      }
    } else {
      s.tokenizer = WemmTokenizer::load(options.model_dir + "/tokenizer.json");
    }
  } catch (const std::exception &e) {
    return fail(std::string("failed to load WeMM tokenizer") +
                (gguf_source ? " from GGUF tokenizer.ggml.* metadata: " : " from tokenizer.json: ") + e.what());
  }
  s.info.tokenizer_load_ms = now_ms() - tokenizer_start;
  s.info.vocab_size = s.tokenizer.vocab_size();
  s.info.embedding_token_id = s.tokenizer.embedding_token_id();
  if (gguf_source) {
    // Official WeMM GGUF language packs carry no SentenceTransformers prompts
    // catalog; raw/query/document therefore use the native user-turn template
    // with no fabricated prefix (the T25a empty-catalog contract).
    s.task_prompts = WemmTaskPrompts{};
  } else {
    try {
      s.task_prompts = WemmTaskPrompts::load_from_model_dir(options.model_dir);
    } catch (const std::exception &e) {
      return fail(std::string("failed to load WeMM config_sentence_transformers.json prompts: ") + e.what());
    }
  }

  // T24: resolve -c/--ctx-size against the validated model maximum before any
  // weight preparation or private ANE compilation. 0 selects config max_tokens.
  std::size_t context_limit = 0;
  std::string context_error;
  WemmConfig early_config;
  try {
    if (gguf_source) {
      if (!wemm_gguf_load_config(options.model_dir, &early_config, &context_error)) {
        return fail(std::string("invalid WeMM model configuration: ") + context_error);
      }
    } else {
      early_config = load_wemm_config(options.model_dir);
    }
    if (!resolve_wemm_context_limit(options.ctx_size, early_config.max_tokens, &context_limit,
                                    &context_error)) {
      return fail(context_error);
    }
  } catch (const std::exception &e) {
    return fail(std::string("invalid WeMM model configuration: ") + e.what());
  }
  s.info.model_name = wemm_model_name(early_config);

  if (!ane_quant_is_implemented(options.quant)) {
    return fail("requested --ane-quant mode is not implemented by this build");
  }
  if (!ane_quant_supported_for_backend(AneQuantBackend::kWemmAnE, options.quant)) {
    return fail("option '--ane-quant " + std::string(ane_quant_mode_name(options.quant)) +
                "' is not supported by the WeMM private ANE backend (implemented modes for WeMM are " +
                ane_quant_backend_implemented_values(AneQuantBackend::kWemmAnE) + ")");
  }
  // T32: explicit auto needs the read-only input version (the same aggregate
  // /props reports as weight_source_sha256) before resolving the cache key and
  // requested_quant. Hash once and hand the prehashed identity to the model so
  // the multi-GB safetensors source is not re-read for preparation.
  WemmSourceIdentity source_identity;
  std::string quant_input_version;
  if (options.quant == AneQuantMode::kAuto) {
    source_identity.prehashed = true;
    if (gguf_source) {
      const double hash_start = now_ms();
      const std::string source_sha = sha256_file(options.model_dir);
      source_identity.weights_hash_ms = now_ms() - hash_start;
      // Config and tokenizer metadata are embedded in the single GGUF file.
      source_identity.config_sha256 = source_sha;
      source_identity.tokenizer_sha256 = source_sha;
      source_identity.weights_sha256 = source_sha;
      quant_input_version = compute_weight_source_sha256({{path_basename(options.model_dir), source_sha}});
    } else {
      SafetensorsLayout layout;
      std::string layout_error;
      if (!resolve_safetensors_layout(options.model_dir, &layout, &layout_error)) {
        return fail("invalid WeMM safetensors layout: " + layout_error);
      }
      source_identity.config_sha256 = sha256_file(options.model_dir + "/config.json");
      source_identity.tokenizer_sha256 = sha256_file(options.model_dir + "/tokenizer.json");
      const double hash_start = now_ms();
      source_identity.weights_sha256 =
          wemm_safetensors_weights_sha256(options.model_dir, layout, &source_identity.weight_files);
      source_identity.weights_hash_ms = now_ms() - hash_start;
      std::vector<std::pair<std::string, std::string>> components = {
          {"config.json", source_identity.config_sha256},
          {"tokenizer.json", source_identity.tokenizer_sha256},
      };
      if (layout.is_sharded) {
        for (const auto &wf : source_identity.weight_files) components.push_back(wf);
      } else {
        components.emplace_back("model.safetensors", source_identity.weights_sha256);
      }
      quant_input_version = compute_weight_source_sha256(components);
    }
  }
  const std::string quant_device =
      options.quant == AneQuantMode::kAuto ? wemm_runtime_device_identity() : std::string();
  const AneQuantResolution quant_resolution = resolve_ane_quant_policy(
      AneQuantBackend::kWemmAnE, options.quant, s.info.model_name, quant_input_version,
      options.quant_records, quant_device);
  const AneQuantPolicy &quant_policy = quant_resolution.policy;
  const AneQuantMode execution_quant = quant_resolution.execution_mode;
  std::unique_ptr<WemmAneModel> model;
  try {
    model = std::make_unique<WemmAneModel>(options.model_dir, options.cache_dir, execution_quant,
                                           &quant_resolution.policy,
                                           source_identity.prehashed ? &source_identity : nullptr);
  } catch (const std::exception &e) {
    return fail("WeMM " + std::to_string(early_config.num_hidden_layers) +
                "-layer ANE trunk preparation failed: " + e.what());
  }
  const WemmPrepareStats &prepare = model->prepare_stats();
  s.info.layers = prepare.layers;
  s.info.gdn_layers = prepare.gdn_layers;
  s.info.full_attention_layers = prepare.full_attention_layers;
  s.info.kernel_count = prepare.kernel_count;
  s.info.weight_prepare_ms = prepare.weight_prepare_ms;
  s.info.ane_compile_ms = prepare.ane_compile_ms;
  s.info.ane_load_ms = prepare.ane_load_ms;
  s.info.prepare = prepare;
  const WemmConfig &cfg = model->config();
  s.info.output_dimension = cfg.output_dimension;
  s.info.bucket_tokens = kWemmShortBucketTokens;
  s.info.context_length = context_limit;
  s.info.max_context_length = static_cast<std::size_t>(cfg.max_tokens);
  s.info.allow_truncate = options.allow_truncate;
  s.info.truncation_policy =
      options.allow_truncate ? "explicit-truncate-to-context-limit" : "reject-overlong";
  s.info.embedding_token_id = cfg.embedding_token_id;
  s.info.vocab_size = cfg.vocab_size;
  s.info.requested_quant = quant_policy.requested_quant;
  s.info.source_dtype = prepare.source_dtype;
  s.info.effective_profile = quant_policy.effective_profile;
  s.info.weight_conversion =
      prepare.weight_conversion.empty() ? quant_policy.weight_conversion : prepare.weight_conversion;
  s.info.weight_precision = prepare.weight_precision;
  s.info.activation_precision = prepare.activation_precision;
  s.info.weight_storage = prepare.weight_storage;
  s.info.weight_quantization = prepare.weight_quantization;
  s.info.activation_calibration = prepare.activation_calibration;
  if (s.tokenizer.embedding_token_id() != cfg.embedding_token_id) {
    return fail("tokenizer <embedding> id " + std::to_string(s.tokenizer.embedding_token_id()) +
                " does not match config embedding_token_id " + std::to_string(cfg.embedding_token_id));
  }
  s.model = std::move(model);
  s.model_dir = options.model_dir;
  s.vision_mmproj = companions.vision_mmproj;
  s.audio_mmproj = companions.audio_mmproj;
  s.gguf_source = gguf_source;
  s.metrics = options.metrics;

  // T54d + T44a + T54b: safetensors vision uses capability probing (lazy unloaded
  // by default); GGUF clip mmproj (optionally paired with --audio-mmproj) loads
  // its verified metadata + tensor inventory.
  std::string vision_detail;
  auto adopt_vision = [&](std::shared_ptr<const WemmVisionTower> vision) {
    const WemmVisionLoadInfo &v = vision->load_info();
    s.info.vision_available = v.available;
    s.info.vision_state = v.state;
    s.info.vision_detail = v.detail;
    s.info.vision_profile = v.profile;
    s.info.vision_compute_units = v.compute_units;
    s.info.vision_source_format = v.source_format;
    s.info.vision_source_path = v.source_path;
    s.info.vision_source_file = v.source_file;
    s.info.vision_source_sha256 = v.source_sha256;
    s.info.vision_source_dtype = v.source_dtype;
    s.info.vision_architecture = v.architecture;
    s.info.vision_projector_type = v.projector_type;
    s.info.vision_source_tensors = v.source_tensors;
    s.info.vision_tensor_type_counts = v.tensor_type_counts;
    s.info.vision_blocks = v.blocks;
    s.info.vision_hidden = v.hidden;
    s.info.vision_out_hidden = v.out_hidden;
    s.info.vision_weight_tensors = v.weight_tensors;
    s.info.vision_weight_bytes_fp32 = v.weight_bytes_fp32;
    s.info.vision_peak_rss_bytes = v.peak_rss_bytes;
    s.info.vision_load_ms = v.load_ms;
    s.vision = std::move(vision);
  };
  if (!gguf_source) {
    WemmVisionLoadInfo probe_info;
    std::string probe_error;
    if (WemmVisionTower::probe(options.model_dir, &probe_info, &probe_error)) {
      s.info.vision_available = probe_info.available;
      s.info.vision_state = "unloaded";
      s.info.vision_detail = probe_info.detail;
      s.info.vision_profile = probe_info.profile;
      s.info.vision_compute_units = probe_info.compute_units;
      s.info.vision_source_format = probe_info.source_format.empty() ? "safetensors" : probe_info.source_format;
      s.info.vision_source_path = probe_info.source_path;
      s.info.vision_source_file = probe_info.source_file.empty() ? "model.safetensors" : probe_info.source_file;
      s.info.vision_source_dtype = probe_info.source_dtype;
      s.info.vision_architecture = probe_info.architecture;
      s.info.vision_projector_type = probe_info.projector_type;
      s.info.vision_source_tensors = probe_info.source_tensors;
      s.info.vision_tensor_type_counts = probe_info.tensor_type_counts;
      s.info.vision_blocks = probe_info.blocks;
      s.info.vision_hidden = probe_info.hidden;
      s.info.vision_out_hidden = probe_info.out_hidden;
      s.info.vision_weight_tensors = probe_info.weight_tensors;
      s.info.vision_weight_bytes_fp32 = probe_info.weight_bytes_fp32;
    } else if (wemm_vision_weights_present(options.model_dir, &vision_detail)) {
      return fail(std::string("WeMM vision tower preparation failed: ") + probe_error);
    } else {
      s.info.vision_available = false;
      s.info.vision_state = "unavailable";
      s.info.vision_detail = vision_detail;
      s.info.vision_source_format = "none";
      s.info.vision_source_file.clear();
      s.info.vision_source_sha256.clear();
      s.info.vision_source_dtype.clear();
      s.info.vision_architecture.clear();
      s.info.vision_projector_type.clear();
      s.info.vision_source_tensors = 0;
      s.info.vision_tensor_type_counts.clear();
    }
  } else if (gguf_source && !companions.vision_mmproj.empty()) {
    std::string vision_load_error;
    std::shared_ptr<const WemmVisionTower> vision =
        WemmVisionTower::load_from_gguf(companions.vision_mmproj, &vision_load_error);
    if (!vision) return fail("WeMM GGUF vision mmproj preparation failed: " + vision_load_error);
    adopt_vision(std::move(vision));
  } else {
    s.info.vision_available = false;
    s.info.vision_state = "unavailable";
    s.info.vision_detail = gguf_source
        ? "text-only WeMM GGUF language pack (or audio-only --mmproj/--audio-mmproj) has no vision tower; image/video requests return HTTP 501"
        : (vision_detail.empty() ? "no vision weights are present (model.visual.* tensors missing)" : vision_detail);
    s.info.vision_source_format = "none";
    s.info.vision_source_file.clear();
    s.info.vision_source_sha256.clear();
    s.info.vision_source_dtype.clear();
    s.info.vision_architecture.clear();
    s.info.vision_projector_type.clear();
    s.info.vision_source_tensors = 0;
    s.info.vision_tensor_type_counts.clear();
  }

  // T41/T44b/T54b: audio tower capability probe from the read-only safetensors
  // directory or the independent -mm/--mmproj / --audio-mmproj GGUF resource.
  // Loaded lazily as CPU FP32; the private-ANE text trunk is unaffected.
  std::string audio_detail;
  std::string audio_resource_sha256;
  auto copy_audio_info = [&](const WemmAudioLoadInfo &a) {
    s.info.audio_available = a.available;
    s.info.audio_state = "unloaded";
    s.info.audio_detail = a.detail;
    s.info.audio_profile = a.profile;
    s.info.audio_compute_units = a.compute_units;
    s.info.audio_format = a.format;
    s.info.audio_source_dtype = a.source_dtype;
    s.info.audio_resource_path = a.resource_path;
    s.info.audio_architecture = a.architecture;
    s.info.audio_protocol = a.protocol;
    s.info.audio_config_sha256 = a.config_sha256;
    s.info.audio_source_config_sha256 = a.source_config_sha256;
    s.info.audio_weight_source = a.weight_source;
    s.info.audio_resource_bytes = a.resource_bytes;
    s.info.audio_whisper_layers = a.whisper_layers;
    s.info.audio_qformer_layers = a.qformer_layers;
    s.info.audio_hidden = a.hidden;
    s.info.audio_out_hidden = a.out_hidden;
    s.info.audio_mel_bins = a.mel_bins;
    s.info.audio_weight_tensors = a.weight_tensors;
    s.info.audio_weight_bytes_fp32 = a.weight_bytes_fp32;
    s.info.audio_peak_rss_bytes = a.peak_rss_bytes;
    s.info.audio_load_ms = a.load_ms;
  };
  if (gguf_source && !companions.audio_mmproj.empty()) {
    if (s.tokenizer.token_text(kWemmAudioStartTokenId) != "<|audio_start|>" ||
        s.tokenizer.token_text(kWemmAudioTokenId) != "<|audio_pad|>" ||
        s.tokenizer.token_text(kWemmAudioEndTokenId) != "<|audio_end|>") {
      return fail("WeMM GGUF text pack does not define the native audio marker tokens <|audio_start|>(" +
                  std::to_string(kWemmAudioStartTokenId) + "), <|audio_pad|>(" + std::to_string(kWemmAudioTokenId) +
                  "), <|audio_end|>(" + std::to_string(kWemmAudioEndTokenId) +
                  ") required by the -mm/--mmproj or --audio-mmproj audio GGUF resource");
    }
    WemmAudioLoadInfo probe_info;
    std::string probe_error;
    if (!WemmAudioTower::probe_gguf(companions.audio_mmproj, &probe_info, &probe_error)) {
      return fail(std::string("WeMM audio tower preparation failed: ") + probe_error);
    }
    copy_audio_info(probe_info);
    audio_resource_sha256 = sha256_file(companions.audio_mmproj);
  } else if (!gguf_source && wemm_audio_weights_present(options.model_dir, &audio_detail)) {
    WemmAudioLoadInfo probe_info;
    std::string probe_error;
    if (!WemmAudioTower::probe(options.model_dir, &probe_info, &probe_error)) {
      return fail(std::string("WeMM audio tower preparation failed: ") + probe_error);
    }
    copy_audio_info(probe_info);
  } else {
    s.info.audio_available = false;
    s.info.audio_state = "unavailable";
    s.info.audio_detail = gguf_source
        ? (s.info.vision_available
               ? "WeMM GGUF vision mmproj contains clip visual projection tensors only; no audio tower weights are present"
               : "no audio tower is loaded: WeMM GGUF text packs contain text-trunk tensors only and no -mm/--mmproj <audio.gguf> resource was provided (or --audio-mmproj <audio.gguf>)")
        : audio_detail;
  }

  s.metadata.model = s.info.model_name;
  s.metadata.context_length = s.info.context_length;
  s.metadata.max_context_length = s.info.max_context_length;
  s.metadata.allow_truncate = s.info.allow_truncate;
  s.metadata.modalities = {"text"};
  const std::string serving_modalities = wemm_serving_modalities(s.info.vision_available, s.info.audio_available);
  if (s.info.vision_available) {
    // T42: the same vision tower serves both still images and sampled video
    // frames; declare video only when the vision weights are actually loaded.
    s.metadata.modalities.push_back("image");
    s.metadata.modalities.push_back("video");
  }
  if (s.info.audio_available) s.metadata.modalities.push_back("audio");
  // T54d: initial lifecycle view (all available media towers unloaded until
  // explicit preload or first use); refreshed from real handles below.
  s.metadata.modality_towers = {
      {"text", true, true, "loaded"},
      {"vision", s.info.vision_available, false, s.info.vision_available ? "unloaded" : "unavailable"},
      {"audio", s.info.audio_available, false, s.info.audio_available ? "unloaded" : "unavailable"},
  };
  s.metadata.default_dimensions = static_cast<std::size_t>(cfg.output_dimension);
  // T25b: report the model's actual MRL support set from config.json
  // (matryoshka_dimensions), always including the native output dimension.
  std::vector<std::size_t> mrl_dimensions;
  for (const int dim : cfg.mrl_dimensions) {
    if (dim > 0) mrl_dimensions.push_back(static_cast<std::size_t>(dim));
  }
  if (std::find(mrl_dimensions.begin(), mrl_dimensions.end(), s.metadata.default_dimensions) ==
      mrl_dimensions.end()) {
    mrl_dimensions.push_back(s.metadata.default_dimensions);
  }
  std::sort(mrl_dimensions.begin(), mrl_dimensions.end());
  mrl_dimensions.erase(std::unique(mrl_dimensions.begin(), mrl_dimensions.end()), mrl_dimensions.end());
  s.metadata.mrl_dimensions = std::move(mrl_dimensions);
  s.metadata.normalization = "bf16_prefix";
  // T05b: real native pooling is last over the final valid token, which the
  // request path requires to be the trailing <embedding> marker; normalization
  // follows the checkpoint's embedding_inference.pooling_normalization.
  s.metadata.pooling = "last";
  s.metadata.pooling_normalization = cfg.pooling_normalization;
  s.metadata.pooling_marker = "<embedding>";
  s.metadata.pooling_marker_token_id = cfg.embedding_token_id;
  s.metadata.profile = quant_policy.effective_profile;
  s.metadata.compute_units = "privateANE+CPU";
  s.metadata.requested_quant = quant_policy.requested_quant;
  s.metadata.source_dtype = prepare.source_dtype;
  s.metadata.effective_profile = quant_policy.effective_profile;
  s.metadata.weight_conversion = s.info.weight_conversion;
  s.metadata.weight_precision = !prepare.weight_precision.empty() ? prepare.weight_precision : quant_policy.weight_precision;
  s.metadata.activation_precision =
      !prepare.activation_precision.empty() ? prepare.activation_precision : quant_policy.activation_precision;
  s.metadata.weight_quantization = quant_policy.weight_quantization;
  if (execution_quant == AneQuantMode::kW8A16 || execution_quant == AneQuantMode::kW8A8 ||
      execution_quant == AneQuantMode::kW4A16) {
    s.metadata.weight_storage = prepare.weight_storage;
  }
  s.metadata.quant_selection = quant_resolution.selection;
  s.metadata.function_name = wemm_function_name(cfg, kWemmShortBucketTokens);
  s.metadata.bucket_tokens = static_cast<std::size_t>(kWemmShortBucketTokens);
  if (gguf_source) {
    const std::string weights_sha = source_identity.prehashed
                                        ? source_identity.weights_sha256
                                        : (prepare.source_weights_sha256.empty() ? sha256_file(options.model_dir)
                                                                                  : prepare.source_weights_sha256);
    s.metadata.weight_source_files = {{path_basename(options.model_dir), weights_sha}};
    if (s.vision) {
      const WemmVisionLoadInfo &v = s.vision->load_info();
      std::string mmproj_key = v.source_file.empty() ? path_basename(companions.vision_mmproj) : v.source_file;
      if (mmproj_key == path_basename(options.model_dir)) mmproj_key = "mmproj/" + mmproj_key;
      s.metadata.weight_source_files.emplace_back(mmproj_key, v.source_sha256);
    }
    if (s.info.audio_available && !companions.audio_mmproj.empty()) {
      if (audio_resource_sha256.empty()) audio_resource_sha256 = sha256_file(companions.audio_mmproj);
      std::string audio_key = path_basename(companions.audio_mmproj);
      if (audio_key == path_basename(options.model_dir)) audio_key = "audio/" + audio_key;
      for (const auto &entry : s.metadata.weight_source_files) {
        if (entry.first == audio_key) {
          audio_key = "audio/" + path_basename(companions.audio_mmproj);
          break;
        }
      }
      s.metadata.weight_source_files.push_back({audio_key, audio_resource_sha256});
      AudioResourceMetadata &audio = s.metadata.audio_resource;
      audio.present = true;
      audio.format = s.info.audio_format;
      audio.architecture = s.info.audio_architecture;
      audio.protocol = s.info.audio_protocol;
      audio.source_dtype = s.info.audio_source_dtype;
      audio.file = path_basename(companions.audio_mmproj);
      audio.sha256 = audio_resource_sha256;
      audio.config_sha256 = s.info.audio_config_sha256;
      audio.source_config_sha256 = s.info.audio_source_config_sha256;
      audio.weight_source = s.info.audio_weight_source;
      audio.profile = s.info.audio_profile;
      audio.compute_units = s.info.audio_compute_units;
      audio.whisper_layers = s.info.audio_whisper_layers;
      audio.qformer_layers = s.info.audio_qformer_layers;
      audio.weight_tensors = s.info.audio_weight_tensors;
      audio.weight_bytes_fp32 = s.info.audio_weight_bytes_fp32;
      audio.resource_bytes = s.info.audio_resource_bytes;
      audio.loaded = false;
    }
  } else {
    const std::string config_sha = source_identity.prehashed
                                       ? source_identity.config_sha256
                                       : sha256_file(options.model_dir + "/config.json");
    const std::string tokenizer_sha = source_identity.prehashed
                                          ? source_identity.tokenizer_sha256
                                          : sha256_file(options.model_dir + "/tokenizer.json");
    SafetensorsLayout layout;
    std::string layout_error;
    if (resolve_safetensors_layout(options.model_dir, &layout, &layout_error) && layout.is_sharded) {
      std::vector<std::pair<std::string, std::string>> files = {
          {"config.json", config_sha},
          {"tokenizer.json", tokenizer_sha},
      };
      std::vector<std::pair<std::string, std::string>> shard_shas =
          source_identity.prehashed ? source_identity.weight_files : prepare.source_weight_files;
      if (shard_shas.empty()) {
        (void)wemm_safetensors_weights_sha256(options.model_dir, layout, &shard_shas);
      }
      for (const auto &wf : shard_shas) files.push_back(wf);
      s.metadata.weight_source_files = std::move(files);
    } else {
      const std::string weights_sha =
          source_identity.prehashed
              ? source_identity.weights_sha256
              : (prepare.source_weights_sha256.empty() ? prepare.cache_key : prepare.source_weights_sha256);
      s.metadata.weight_source_files = {
          {"config.json", config_sha},
          {"model.safetensors", weights_sha},
          {"tokenizer.json", tokenizer_sha},
      };
    }
  }
  s.metadata.weight_source_sha256 = compute_weight_source_sha256(s.metadata.weight_source_files);
  {
    VisionSourceMetadata vision;
    if (s.info.vision_available) {
      vision.available = true;
      vision.state = s.info.vision_state;
      vision.format = s.info.vision_source_format;
      vision.file = s.info.vision_source_file;
      vision.sha256 = s.info.vision_source_sha256;
      if (vision.sha256.empty()) {
        for (const auto &entry : s.metadata.weight_source_files) {
          if (entry.first == vision.file) vision.sha256 = entry.second;
        }
      }
      vision.source_dtype = s.info.vision_source_dtype;
      vision.architecture = s.info.vision_architecture;
      vision.projector_type = s.info.vision_projector_type;
      vision.profile = s.info.vision_profile;
      vision.compute_units = s.info.vision_compute_units;
      vision.blocks = s.info.vision_blocks;
      vision.hidden = s.info.vision_hidden;
      vision.out_hidden = s.info.vision_out_hidden;
      vision.source_tensors = s.info.vision_source_tensors;
      vision.weight_tensors = s.info.vision_weight_tensors;
      vision.weight_bytes_fp32 = s.info.vision_weight_bytes_fp32;
      vision.tensor_type_counts = s.info.vision_tensor_type_counts;
      vision.detail = s.info.vision_detail;
    } else {
      vision.available = false;
      vision.state = "unavailable";
      vision.format = "none";
      vision.profile = s.info.vision_profile;
      vision.compute_units = s.info.vision_compute_units;
      vision.hidden = 0;
      vision.out_hidden = 0;
      vision.detail = s.info.vision_detail;
    }
    s.metadata.vision_source = std::move(vision);
  }
  {
    ModalityIdleController::Options idle_options;
    const int idle_seconds =
        options.modality_idle_timeout_seconds > 0 ? options.modality_idle_timeout_seconds : 0;
    idle_options.timeout = std::chrono::milliseconds(static_cast<long long>(idle_seconds) * 1000LL);
    idle_options.background_thread = true;
    Impl *const impl_ptr = &s;
    idle_options.on_release = [impl_ptr](const std::vector<ModalityIdleController::Resource> &resources) {
      impl_ptr->release_idle_modalities(resources);
    };
    s.idle = std::make_shared<ModalityIdleController>(std::move(idle_options));
  }
  if (s.metrics != nullptr) {
    s.metrics->set_modality_tower("text", "loaded", true);
    s.metrics->set_modality_tower("vision", s.info.vision_available ? "unloaded" : "unavailable",
                                  s.info.vision_available);
    s.metrics->set_modality_tower("audio", s.info.audio_available ? "unloaded" : "unavailable",
                                  s.info.audio_available);
  }
  if (options.preload_all) {
    std::string preload_error;
    if (s.info.vision_available && !s.ensure_vision_loaded(&preload_error, true)) {
      return fail(preload_error);
    }
    if (s.info.audio_available && !s.ensure_audio_loaded(&preload_error, true)) {
      return fail(preload_error);
    }
  }
  s.sync_tower_state();
  if (s.idle) {
    s.idle->note_loaded(ModalityIdleController::Resource::kVision, s.vision != nullptr);
    s.idle->note_loaded(ModalityIdleController::Resource::kAudio, s.audio != nullptr);
    if (s.idle->enabled()) {
      s.idle->start();
      std::fprintf(stderr,
                   "%s: modality idle unload: timeout_seconds=%d enabled=yes default=disabled "
                   "towers=[vision,audio] shared_text_bucket=none text_trunk=always-online "
                   "engine=wemm-private-ane\n",
                   kProgramName, static_cast<int>(s.idle->timeout().count() / 1000));
    }
  }
  {
    std::string supported;
    for (const std::size_t dim : s.metadata.mrl_dimensions) {
      if (!supported.empty()) supported += ", ";
      supported += std::to_string(dim);
    }
    std::fprintf(stderr,
                 "%s: wemm MRL: normalization=bf16_prefix order=truncate_then_bf16_l2_normalize "
                 "supported_dimensions=[%s] default_dimension=%zu\n",
                 kProgramName, supported.c_str(), s.metadata.default_dimensions);
  }

  const double total_end = now_ms();
  s.info.total_prepare_ms = total_end - total_start;
  s.info.peak_rss_mb = peak_rss_mb();
  std::fprintf(stderr,
               "%s: wemm text context: context_length=%zu tokens max_context_length=%zu tokens "
               "chunk_tokens=%d allow_truncate=%s truncation_policy=%s\n",
               kProgramName, s.info.context_length, s.info.max_context_length, kWemmShortBucketTokens,
               s.info.allow_truncate ? "true" : "false", s.info.truncation_policy.c_str());
  std::fprintf(stderr,
               "%s: wemm ANE trunk prepared: layers=%d (gdn=%d full_attention=%d) kernels=%d "
               "profile=%s bucket=%d output_dim=%d tokenizer_load_ms=%.1f "
               "weight_prepare_ms=%.1f ane_compile_ms=%.1f ane_load_ms=%.1f total_prepare_ms=%.1f "
               "peak_rss_mb=%.1f cache_hit=%s cache_enabled=%d cache_status=%s cache_key=%s "
               "cache_lookup_ms=%.1f weights_hash_ms=%.1f cache_read_ms=%.1f cache_write_ms=%.1f "
               "source_weights_sha256=%s weight_precision=%s activation_precision=%s weight_storage=%s "
               "weight_quantization=%s cached_weight_bytes=%zu fp16_equivalent_weight_bytes=%zu "
               "weight_blob_reduction_ratio=%.6f activation_calibration=%s activation_quant_kernels=%d "
               "ane_models=%d\n",
               kProgramName, prepare.layers, prepare.gdn_layers, prepare.full_attention_layers,
               prepare.kernel_count, s.info.effective_profile.c_str(), kWemmShortBucketTokens, cfg.output_dimension,
               s.info.tokenizer_load_ms, prepare.weight_prepare_ms, prepare.ane_compile_ms,
               prepare.ane_load_ms, s.info.total_prepare_ms, s.info.peak_rss_mb,
               prepare.cache_hit ? "true" : "false", prepare.cache_enabled ? 1 : 0,
               prepare.cache_status.c_str(),
               prepare.cache_key.empty() ? "none" : prepare.cache_key.c_str(), prepare.cache_lookup_ms,
               prepare.weights_hash_ms, prepare.cache_read_ms, prepare.cache_write_ms,
               prepare.source_weights_sha256.empty() ? "none" : prepare.source_weights_sha256.c_str(),
               prepare.weight_precision.c_str(), prepare.activation_precision.c_str(),
               prepare.weight_storage.c_str(), quant_policy.weight_quantization.c_str(),
               prepare.cached_weight_bytes, prepare.fp16_equivalent_weight_bytes,
               prepare.weight_blob_reduction_ratio,
               prepare.activation_calibration.empty() ? "none" : prepare.activation_calibration.c_str(),
               prepare.activation_quant_kernel_count, prepare.ane_model_count);
  for (std::size_t i = 0; i < prepare.kernels.size(); ++i) {
    const WemmKernelStat &k = prepare.kernels[i];
    std::fprintf(stderr,
                 "%s: wemm kernel %03zu/%03d %-24s %4d->%4d L=%d compile_ms=%.1f load_ms=%.1f "
                 "weight_precision=%s cached_weight_bytes=%zu fp16_equivalent_weight_bytes=%zu "
                 "activation_precision=%s private_models=%d activation_kernel=%s "
                 "activation_channels=%d activation_scale_hash=%s\n",
                 kProgramName, i + 1, prepare.kernel_count, k.tag.c_str(), k.input_features,
                 k.output_features, k.spatial_length, k.compile_ms, k.load_ms, k.weight_precision.c_str(),
                 k.cached_weight_bytes, k.fp16_equivalent_weight_bytes, k.activation_precision.c_str(),
                 k.private_models, k.activation_kernel.empty() ? "none" : k.activation_kernel.c_str(),
                 k.activation_channels, k.activation_scale_hash.empty() ? "none" : k.activation_scale_hash.c_str());
  }
  for (std::size_t i = 0; i < prepare.activation_kernels.size(); ++i) {
    const WemmKernelStat &k = prepare.activation_kernels[i];
    std::fprintf(stderr,
                 "%s: wemm activation kernel %03zu/%03d %-24s %4d->%4d L=%d compile_ms=%.1f load_ms=%.1f "
                 "weight_precision=%s activation_precision=%s scale_fp16_hex=0x3c00 zero_point=0 "
                 "private_models=%d\n",
                 kProgramName, i + 1, prepare.activation_quant_kernel_count, k.tag.c_str(),
                 k.input_features, k.output_features, k.spatial_length, k.compile_ms, k.load_ms,
                 k.weight_precision.c_str(), k.activation_precision.c_str(), k.private_models);
  }
  const int cpu_mlp_down_count = 4 * prepare.layers - prepare.kernel_count;
  std::fprintf(stderr,
               "%s: wemm ANE kernels: device=ane+cpu profile=%s trunk_ane=%d_layers_%s "
               "gdn_state_dtype=fp32 cpu_aux=gdn_recurrence_attention_softmax_rope_rmsnorm_gate_residual_"
               "embedding_lookup_pooling formal_ane_success=true weight_precision=%s activation_precision=%s "
               "weight_quantization=%s activation_calibration=%s activation_quant_kernels=%d ane_models=%d "
               "cpu_mlp_down_layers=%d\n",
               kProgramName, s.info.effective_profile.c_str(), prepare.layers,
               cpu_mlp_down_count > 0 ? "mixed_linear_mlp" : "all_linear_mlp", prepare.weight_precision.c_str(),
               prepare.activation_precision.c_str(), prepare.weight_quantization.c_str(),
               prepare.activation_calibration.empty() ? "none" : prepare.activation_calibration.c_str(),
               prepare.activation_quant_kernel_count, prepare.ane_model_count, cpu_mlp_down_count);
  if (s.info.vision_available && s.vision != nullptr) {
    std::fprintf(stderr,
                 "%s: wemm vision tower: state=loaded available=yes profile=%s compute_units=%s "
                 "source_format=%s source_file=%s source_path=%s source_sha256=%s source_dtype=%s "
                 "architecture=%s projector_type=%s source_tensors=%zu "
                 "device_scope=vision_cpu_fp32 execution=accelerate-cblas-sgemm+scalar-fp32 "
                 "blocks=%d hidden=%d out_hidden=%d weight_tensors=%zu weight_bytes_fp32=%zu "
                 "load_ms=%.1f peak_rss_mb=%.1f modalities=[%s] "
                 "text_trunk=device=privateANE+CPU profile=%s load_origin=preloaded\n",
                 kProgramName, s.info.vision_profile.c_str(), s.info.vision_compute_units.c_str(),
                 s.info.vision_source_format.c_str(), s.info.vision_source_file.c_str(),
                 s.info.vision_source_path.c_str(), s.info.vision_source_sha256.c_str(),
                 s.info.vision_source_dtype.c_str(), s.info.vision_architecture.c_str(),
                 s.info.vision_projector_type.c_str(), s.info.vision_source_tensors,
                 s.info.vision_blocks, s.info.vision_hidden, s.info.vision_out_hidden,
                 s.info.vision_weight_tensors, s.info.vision_weight_bytes_fp32, s.info.vision_load_ms,
                 static_cast<double>(s.info.vision_peak_rss_bytes) / (1024.0 * 1024.0),
                 serving_modalities.c_str(),
                 s.info.effective_profile.c_str());
  } else if (s.info.vision_available) {
    std::fprintf(stderr,
                 "%s: wemm vision tower: state=lazy-unloaded available=yes profile=%s compute_units=%s "
                 "device_scope=vision_cpu_fp32 execution=accelerate-cblas-sgemm+scalar-fp32 "
                 "blocks=%d hidden=%d out_hidden=%d weight_tensors=%zu weight_bytes_fp32=%zu "
                 "modalities=[%s] text_trunk=device=privateANE+CPU profile=%s "
                 "note=lazy-load-on-first-image-video-request-or-preload-before-readiness\n",
                 kProgramName, s.info.vision_profile.c_str(), s.info.vision_compute_units.c_str(),
                 s.info.vision_blocks, s.info.vision_hidden, s.info.vision_out_hidden,
                 s.info.vision_weight_tensors, s.info.vision_weight_bytes_fp32,
                 serving_modalities.c_str(), s.info.effective_profile.c_str());
  } else {
    std::fprintf(stderr,
                 "%s: wemm vision tower: state=unavailable available=no reason=\"%s\" "
                 "modalities=[%s] (text-or-audio serving remains available; image/video requests are rejected "
                 "with an explicit 501 diagnostic)\n",
                 kProgramName, s.info.vision_detail.c_str(), serving_modalities.c_str());
  }
  if (s.info.audio_available && s.audio != nullptr) {
    std::fprintf(stderr,
                 "%s: wemm audio tower: state=loaded available=yes profile=%s compute_units=%s "
                 "format=%s source_dtype=%s weight_source=%s resource=%s "
                 "device_scope=audio_cpu_fp32 execution=accelerate-cblas-sgemm+scalar-fp32 "
                 "whisper_layers=%d qformer_layers=%d hidden=%d out_hidden=%d weight_tensors=%zu "
                 "weight_bytes_fp32=%zu resource_bytes=%zu load_ms=%.1f peak_rss_mb=%.1f modalities=[%s] "
                 "text_trunk=device=privateANE+CPU profile=%s load_origin=preloaded\n",
                 kProgramName, s.info.audio_profile.c_str(), s.info.audio_compute_units.c_str(),
                 s.info.audio_format.c_str(), s.info.audio_source_dtype.c_str(),
                 s.info.audio_weight_source.c_str(), s.info.audio_resource_path.c_str(),
                 s.info.audio_whisper_layers, s.info.audio_qformer_layers, s.info.audio_hidden,
                 s.info.audio_out_hidden, s.info.audio_weight_tensors, s.info.audio_weight_bytes_fp32,
                 s.info.audio_resource_bytes,
                 s.info.audio_load_ms,
                 static_cast<double>(s.info.audio_peak_rss_bytes) / (1024.0 * 1024.0),
                 serving_modalities.c_str(),
                 s.info.effective_profile.c_str());
  } else if (s.info.audio_available) {
    std::fprintf(stderr,
                 "%s: wemm audio tower: state=lazy-unloaded available=yes profile=%s compute_units=%s "
                 "format=%s source_dtype=%s weight_source=%s resource=%s "
                 "device_scope=audio_cpu_fp32 execution=accelerate-cblas-sgemm+scalar-fp32 "
                 "whisper_layers=%d qformer_layers=%d hidden=%d out_hidden=%d weight_tensors=%zu "
                 "weight_bytes_fp32=%zu resource_bytes=%zu modalities=[%s] "
                 "text_trunk=device=privateANE+CPU profile=%s "
                 "note=lazy-load-on-first-audio-request-or-preload-before-readiness\n",
                 kProgramName, s.info.audio_profile.c_str(), s.info.audio_compute_units.c_str(),
                 s.info.audio_format.c_str(), s.info.audio_source_dtype.c_str(),
                 s.info.audio_weight_source.c_str(), s.info.audio_resource_path.c_str(),
                 s.info.audio_whisper_layers, s.info.audio_qformer_layers, s.info.audio_hidden,
                 s.info.audio_out_hidden, s.info.audio_weight_tensors, s.info.audio_weight_bytes_fp32,
                 s.info.audio_resource_bytes,
                 serving_modalities.c_str(),
                 s.info.effective_profile.c_str());
  } else {
    std::fprintf(stderr,
                 "%s: wemm audio tower: state=unavailable available=no reason=\"%s\" "
                 "(other modalities remain available; audio requests are rejected with an explicit "
                 "501 diagnostic)\n",
                 kProgramName, s.info.audio_detail.c_str());
  }
  std::fprintf(stderr,
               "%s: wemm ane quant: requested_quant=%s source_dtype=%s effective_profile=%s "
               "profile=%s weight_conversion=%s weight_precision=%s activation_precision=%s weight_storage=%s "
               "weight_quantization=%s activation_calibration=%s\n",
               kProgramName, s.info.requested_quant.c_str(), s.info.source_dtype.c_str(),
               s.info.effective_profile.c_str(), s.info.effective_profile.c_str(),
               s.info.weight_conversion.c_str(), prepare.weight_precision.c_str(),
               prepare.activation_precision.c_str(), prepare.weight_storage.c_str(),
               prepare.weight_quantization.c_str(),
               prepare.activation_calibration.empty() ? "none" : prepare.activation_calibration.c_str());
  std::fprintf(stderr,
               "%s: wemm task prompts: source=config_sentence_transformers.json configured=%zu "
               "mode=raw/query/document+prompt_name\n",
               kProgramName, s.task_prompts.entries.size());
  return engine;
}

const std::string &WemmEmbeddingEngine::model_name() const { return impl_->info.model_name; }
const ModelMetadata &WemmEmbeddingEngine::metadata() const { return impl_->metadata; }
ModelMetadata WemmEmbeddingEngine::metadata_copy() const {
  std::lock_guard<std::mutex> lock(impl_->state_mutex);
  return impl_->metadata;
}
std::size_t WemmEmbeddingEngine::embedding_dimension() const {
  return static_cast<std::size_t>(impl_->info.output_dimension);
}
const WemmEmbeddingInfo &WemmEmbeddingEngine::info() const { return impl_->info; }
const WemmConfig &WemmEmbeddingEngine::config() const { return impl_->model->config(); }

EmbedResultKind WemmEmbeddingEngine::embed_text(const TextRequest &request, EmbeddingVector *out,
                                                std::string *error) const {
  if (!impl_) {
    if (error != nullptr) *error = "WeMM embedding engine is not loaded";
    return EmbedResultKind::kInternalError;
  }
  WemmPromptResult routed;
  std::string routing_error;
  if (!apply_wemm_task_prompt(impl_->task_prompts, request.text, request.input_type, request.prompt_name,
                              &routed, &routing_error)) {
    if (error != nullptr) *error = routing_error;
    return EmbedResultKind::kRejected;
  }
  const std::size_t dim = request.dimensions == 0 ? impl_->metadata.default_dimensions : request.dimensions;
  return embed_raw_text_at_dimension(routed.effective_text, dim, out, error);
}

EmbedResultKind WemmEmbeddingEngine::embed_raw_text(const std::string &text, EmbeddingVector *out,
                                                    std::string *error) const {
  TextRequest request;
  request.text = text;
  request.input_type = TextInputType::kRaw;
  request.dimensions = impl_ ? impl_->metadata.default_dimensions : 0;
  return embed_text(request, out, error);
}

EmbedResultKind WemmEmbeddingEngine::prepare_text_locked(const std::string &text,
                                                         std::vector<int> *token_ids,
                                                         int *original_count, bool *truncated,
                                                         std::string *error) const {
  Impl &s = *impl_;
  token_ids->clear();
  if (original_count != nullptr) *original_count = 0;
  if (truncated != nullptr) *truncated = false;
  std::string tokenize_error;
  if (!s.tokenizer.encode_prompt(text, token_ids, &tokenize_error)) {
    if (error != nullptr) *error = "WeMM tokenization failed: " + tokenize_error;
    return EmbedResultKind::kInternalError;
  }
  const int count = static_cast<int>(token_ids->size());
  if (original_count != nullptr) *original_count = count;
  if (count <= 0) {
    if (error != nullptr) *error = "WeMM tokenization produced no tokens";
    return EmbedResultKind::kInternalError;
  }
  if (token_ids->back() != s.info.embedding_token_id) {
    if (error != nullptr) {
      *error = "tokenized input does not end with <embedding> token id " +
               std::to_string(s.info.embedding_token_id);
    }
    return EmbedResultKind::kInternalError;
  }
  const WemmTextRunPlan plan =
      plan_wemm_text_run(*token_ids, s.info.context_length, s.info.allow_truncate);
  if (!plan.ok) {
    token_ids->clear();
    if (error != nullptr) *error = plan.error;
    return EmbedResultKind::kRejected;
  }
  *token_ids = plan.token_ids;
  if (truncated != nullptr) *truncated = plan.truncated;
  return EmbedResultKind::kOk;
}

EmbedResultKind WemmEmbeddingEngine::forward_text_locked(const std::vector<int> &token_ids,
                                                         double tokenize_ms, double request_start,
                                                         std::size_t requested_dimension,
                                                         int original_token_count, bool truncated,
                                                         EmbeddingVector *out,
                                                         std::string *error) const {
  Impl &s = *impl_;
  WemmRequestStats stats;
  std::vector<float> values;
  const int token_count = static_cast<int>(token_ids.size());
  const bool chunked = token_count > kWemmShortBucketTokens;
  try {
    if (chunked) {
      WemmSequenceInput input;
      input.input_ids = token_ids;
      s.model->forward_sequence(input, &values, &stats, static_cast<int>(requested_dimension));
    } else {
      s.model->forward_short(token_ids, &values, &stats, static_cast<int>(requested_dimension));
    }
  } catch (const std::exception &e) {
    if (error != nullptr) *error = std::string("WeMM ANE forward failed: ") + e.what();
    std::fprintf(stderr, "%s: wemm request error: %s\n", kProgramName, e.what());
    return EmbedResultKind::kInternalError;
  }
  if (values.size() != requested_dimension) {
    if (error != nullptr) *error = "WeMM forward returned a wrong-sized or non-finite embedding";
    return EmbedResultKind::kInternalError;
  }
  for (const float value : values) {
    if (!std::isfinite(value)) {
      if (error != nullptr) *error = "WeMM forward returned a non-finite embedding";
      return EmbedResultKind::kInternalError;
    }
  }
  const std::size_t chunks =
      stats.sequence_chunks > 0
          ? static_cast<std::size_t>(stats.sequence_chunks)
          : (chunked ? (static_cast<std::size_t>(token_count) + kWemmShortBucketTokens - 1) /
                           kWemmShortBucketTokens
                     : std::size_t{1});
  out->values = std::move(values);
  out->token_count = static_cast<std::size_t>(token_count);
  out->original_token_count =
      original_token_count > 0 ? static_cast<std::size_t>(original_token_count) : out->token_count;
  out->truncated = truncated;
  out->function_name = s.metadata.function_name;
  out->bucket_tokens = static_cast<std::size_t>(kWemmShortBucketTokens);
  out->chunk_count = chunks;
  const double total_ms = now_ms() - request_start;
  std::fprintf(stderr,
               "%s: wemm native pooling: strategy=last marker=%s marker_token_id=%d final_token_id=%d "
               "final_token_matches=true normalization=%s\n",
               kProgramName, s.metadata.pooling_marker.c_str(), s.info.embedding_token_id,
               static_cast<int>(token_ids.back()), s.metadata.pooling_normalization.c_str());
  const double accounted = stats.ane_eval_ms + stats.ane_pack_ms + stats.ane_unpack_ms +
                           stats.cpu_aux_ms + stats.embedding_lookup_ms +
                           stats.final_norm_pool_ms;
  std::fprintf(stderr,
               "%s: wemm request ok: tokens=%d dim=%d ane_layers=%d ane_kernels=%d "
               "tokenize_ms=%.3f forward_ms=%.3f total_ms=%.3f ane_eval_ms=%.3f ane_pack_ms=%.3f "
               "ane_unpack_ms=%.3f cpu_aux_ms=%.3f embedding_lookup_ms=%.3f final_norm_pool_ms=%.3f "
               "other_ms=%.3f peak_rss_mb=%.1f profile=%s weight_precision=%s activation_precision=%s "
               "chunks=%zu truncated=%s original_tokens=%d context_limit=%zu chunk_tokens=%d\n",
               kProgramName, token_count, static_cast<int>(requested_dimension), stats.ane_layers,
               stats.ane_kernel_evaluations, tokenize_ms, stats.forward_ms, total_ms,
               stats.ane_eval_ms, stats.ane_pack_ms, stats.ane_unpack_ms, stats.cpu_aux_ms,
               stats.embedding_lookup_ms, stats.final_norm_pool_ms,
               stats.forward_ms - accounted, peak_rss_mb(), s.info.effective_profile.c_str(),
               s.info.weight_precision.c_str(), s.info.activation_precision.c_str(), chunks,
               truncated ? "true" : "false", original_token_count, s.info.context_length,
               kWemmShortBucketTokens);
  return EmbedResultKind::kOk;
}

EmbedResultKind WemmEmbeddingEngine::embed_raw_text_at_dimension(const std::string &text,
                                                                 std::size_t dimension,
                                                                 EmbeddingVector *out,
                                                                 std::string *error) const {
  Impl &s = *impl_;
  std::size_t requested_dimension = 0;
  if (!resolve_wemm_dimension(s.metadata, dimension, &requested_dimension, error)) {
    return EmbedResultKind::kRejected;
  }
  std::lock_guard<std::mutex> inference_lock(s.inference_mutex);
  const double request_start = now_ms();
  std::vector<int> token_ids;
  int original_tokens = 0;
  bool truncated = false;
  std::string tokenize_error;
  const EmbedResultKind prepared =
      prepare_text_locked(text, &token_ids, &original_tokens, &truncated, &tokenize_error);
  const double tokenize_ms = now_ms() - request_start;
  if (prepared != EmbedResultKind::kOk) {
    if (prepared == EmbedResultKind::kRejected) {
      std::fprintf(stderr,
                   "%s: wemm request rejected: tokens=%d limit=%zu allow_truncate=%s tokenize_ms=%.3f "
                   "total_ms=%.3f\n",
                   kProgramName, original_tokens, s.info.context_length,
                   s.info.allow_truncate ? "true" : "false", tokenize_ms, now_ms() - request_start);
    }
    if (error != nullptr) *error = tokenize_error;
    return prepared;
  }
  return forward_text_locked(token_ids, tokenize_ms, request_start, requested_dimension,
                             original_tokens, truncated, out, error);
}

EmbedResultKind WemmEmbeddingEngine::embed_text_batch(const std::vector<TextRequest> &requests,
                                                     std::vector<EmbeddingVector> *out,
                                                     std::string *error) const {
  if (out == nullptr) {
    if (error != nullptr) *error = "null WeMM batch embedding output";
    return EmbedResultKind::kInternalError;
  }
  out->clear();
  if (!impl_) {
    if (error != nullptr) *error = "WeMM embedding engine is not loaded";
    return EmbedResultKind::kInternalError;
  }
  Impl &s = *impl_;
  if (requests.empty()) return EmbedResultKind::kOk;
  // The HTTP layer sends one validated MRL width for the whole batch; direct
  // callers must keep the same homogeneous width (mixed per-item dims are not
  // part of the batch contract).
  std::size_t requested_dimension = 0;
  if (!resolve_wemm_dimension(s.metadata, requests.front().dimensions, &requested_dimension, error)) {
    return EmbedResultKind::kRejected;
  }
  for (std::size_t i = 1; i < requests.size(); ++i) {
    std::size_t other_dimension = 0;
    std::string dimension_error;
    if (!resolve_wemm_dimension(s.metadata, requests[i].dimensions, &other_dimension, &dimension_error)) {
      if (error != nullptr) *error = "batch element at index " + std::to_string(i) + ": " + dimension_error;
      return EmbedResultKind::kRejected;
    }
    if (other_dimension != requested_dimension) {
      if (error != nullptr) {
        *error = "batch requests must all use one MRL dimension (" + std::to_string(requested_dimension) +
                 " vs " + std::to_string(other_dimension) + " at index " + std::to_string(i) +
                 "); mixed dimensions inside one batch are not supported";
      }
      return EmbedResultKind::kRejected;
    }
  }
  // One inference lock covers task routing, preparation and every forward in
  // the batch: concurrent HTTP lanes cannot interleave with an in-progress batch
  // and each item's forward uses only fresh per-call state (no shared layer state).
  std::lock_guard<std::mutex> inference_lock(s.inference_mutex);
  const double batch_start = now_ms();
  struct PreparedItem {
    std::vector<int> token_ids;
    int token_count = 0;
    int original_token_count = 0;
    bool truncated = false;
    double tokenize_ms = 0.0;
    std::string task_label;
  };
  std::vector<PreparedItem> prepared;
  prepared.reserve(requests.size());
  std::size_t total_tokens = 0;
  double tokenize_total_ms = 0.0;
  // Phase 1: apply task routing (raw/query/document/prompt_name) and tokenize
  // every element before touching the model. One rejected item rejects the
  // whole batch with its index and no earlier element is evaluated or returned.
  for (std::size_t i = 0; i < requests.size(); ++i) {
    PreparedItem item;
    const double tokenize_start = now_ms();
    WemmPromptResult routed;
    std::string routing_error;
    if (!apply_wemm_task_prompt(s.task_prompts, requests[i].text, requests[i].input_type,
                                requests[i].prompt_name, &routed, &routing_error)) {
      const double elapsed_ms = now_ms() - tokenize_start;
      std::fprintf(stderr,
                   "%s: wemm batch rejected: index=%zu reason=task_routing input_type=%s prompt_name=%s "
                   "tokenize_ms=%.3f total_ms=%.3f\n",
                   kProgramName, i, text_input_type_name(requests[i].input_type),
                   requests[i].prompt_name.empty() ? "-" : requests[i].prompt_name.c_str(), elapsed_ms,
                   now_ms() - batch_start);
      if (error != nullptr) *error = "batch element at index " + std::to_string(i) + ": " + routing_error;
      out->clear();
      return EmbedResultKind::kRejected;
    }
    item.task_label = text_input_type_name(requests[i].input_type);
    if (!routed.prompt_name.empty()) item.task_label += "+" + routed.prompt_name;
    std::string item_error;
    const EmbedResultKind kind = prepare_text_locked(
        routed.effective_text, &item.token_ids, &item.original_token_count, &item.truncated, &item_error);
    item.token_count = static_cast<int>(item.token_ids.size());
    item.tokenize_ms = now_ms() - tokenize_start;
    tokenize_total_ms += item.tokenize_ms;
    if (kind != EmbedResultKind::kOk) {
      if (kind == EmbedResultKind::kRejected) {
        std::fprintf(stderr,
                     "%s: wemm batch rejected: index=%zu tokens=%d limit=%zu allow_truncate=%s "
                     "task=%s tokenize_ms=%.3f total_ms=%.3f\n",
                     kProgramName, i, item.original_token_count, s.info.context_length,
                     s.info.allow_truncate ? "true" : "false", item.task_label.c_str(),
                     item.tokenize_ms, now_ms() - batch_start);
      } else {
        std::fprintf(stderr, "%s: wemm batch element error: index=%zu tokenize_ms=%.3f\n", kProgramName, i,
                     item.tokenize_ms);
      }
      if (error != nullptr) {
        *error = "batch element at index " + std::to_string(i) + ": " + item_error;
      }
      out->clear();
      return kind;
    }
    total_tokens += static_cast<std::size_t>(item.token_count);
    prepared.push_back(std::move(item));
  }
  // Phase 2: each sample is a fresh request. Short samples use the 64-token
  // short bucket; longer samples run stateful 64-token chunks with fresh
  // zero-initialized GDN conv/recurrence and attention KV state. No state
  // survives from one element to the next.
  out->reserve(prepared.size());
  for (std::size_t i = 0; i < prepared.size(); ++i) {
    EmbeddingVector item_out;
    std::string item_error;
    const double total_start = now_ms() - prepared[i].tokenize_ms;
    const EmbedResultKind kind =
        forward_text_locked(prepared[i].token_ids, prepared[i].tokenize_ms, total_start,
                            requested_dimension, prepared[i].original_token_count,
                            prepared[i].truncated, &item_out, &item_error);
    if (kind != EmbedResultKind::kOk) {
      std::fprintf(stderr, "%s: wemm batch element error: index=%zu\n", kProgramName, i);
      if (error != nullptr) {
        *error = "batch element at index " + std::to_string(i) + ": " + item_error;
      }
      out->clear();
      return kind;
    }
    out->push_back(std::move(item_out));
  }
  std::string task_summary;
  for (const PreparedItem &item : prepared) {
    if (!task_summary.empty()) task_summary.push_back(',');
    task_summary += item.task_label;
  }
  std::fprintf(stderr,
               "%s: wemm batch ok: samples=%zu total_tokens=%zu dim=%zu "
               "isolation=fresh_zero_state_per_item gdn_layers=%d attention_layers=%d "
               "tokenize_ms=%.3f total_ms=%.3f peak_rss_mb=%.1f tasks=%s\n",
               kProgramName, prepared.size(), total_tokens, requested_dimension, s.info.gdn_layers,
               s.info.full_attention_layers, tokenize_total_ms, now_ms() - batch_start, peak_rss_mb(),
               task_summary.c_str());
  return EmbedResultKind::kOk;
}

EmbedResultKind WemmEmbeddingEngine::embed_multimodal(const MultimodalRequest &request,
                                                      EmbeddingVector *out,
                                                      std::string *error) const {
  Impl &s = *impl_;
  std::size_t requested_dimension = 0;
  if (!resolve_wemm_dimension(s.metadata, request.dimensions, &requested_dimension, error)) {
    return EmbedResultKind::kRejected;
  }
  // T54d lock order: media lease (media_mutex_) before inference_mutex. The
  // idle release callback holds media_mutex_ but never inference_mutex, so
  // media users cannot deadlock with release or be left with dangling towers.
  std::optional<ModalityIdleController::Lease> media_lease;
  if (s.idle) media_lease.emplace(s.idle->lock_media());
  std::lock_guard<std::mutex> inference_lock(s.inference_mutex);
  const bool has_image = !request.images.empty() || !request.image.empty();
  if (!request.video.empty()) {
    if (has_image) {
      if (error) *error = "simultaneous video and image inputs are not supported in this build";
      return EmbedResultKind::kRejected;
    }
    if (!request.audio.empty()) {
      if (error) *error = "simultaneous video and separate audio inputs are not supported in this build; omit 'audio' and use use_audio_in_video=true to encode the video's own audio track";
      return EmbedResultKind::kRejected;
    }
    bool audio_in_video = false;
    for (const MultimodalMediaItem &item : request.media) {
      if (item.kind == MultimodalMediaKind::kAudioInVideo) audio_in_video = true;
    }
    if (audio_in_video) return embed_video_audio_request(request, requested_dimension, out, error);
    return embed_video_request(request, requested_dimension, out, error);
  }
  // T43b: assemble the ordered media list in official placeholder order.
  // The HTTP layer canonicalizes ordered flat parts / messages content parts
  // into request.media (and mirrors the legacy single-media fields); direct
  // callers that only populate legacy fields keep the single-modality path.
  std::vector<WemmInterleaveMedia> interleave_media;
  if (!request.media.empty()) {
    interleave_media.reserve(request.media.size());
    for (const MultimodalMediaItem &item : request.media) {
      if (item.kind == MultimodalMediaKind::kImage) {
        interleave_media.push_back(WemmInterleaveMedia{WemmInterleaveMediaKind::kImage, item.source});
      } else if (item.kind == MultimodalMediaKind::kAudio) {
        interleave_media.push_back(WemmInterleaveMedia{WemmInterleaveMediaKind::kAudio, item.source});
      } else {
        if (error) {
          *error = "video inputs are not supported in the WeMM interleaved image/audio/text path; "
                   "send a video-only or video+text request";
        }
        return EmbedResultKind::kRejected;
      }
    }
  } else {
    if (!request.images.empty()) {
      for (const std::string &source : request.images) {
        interleave_media.push_back(WemmInterleaveMedia{WemmInterleaveMediaKind::kImage, source});
      }
    } else if (!request.image.empty()) {
      interleave_media.push_back(WemmInterleaveMedia{WemmInterleaveMediaKind::kImage, request.image});
    }
    if (!request.audio.empty()) {
      interleave_media.push_back(WemmInterleaveMedia{WemmInterleaveMediaKind::kAudio, request.audio});
    }
  }
  if (interleave_media.empty()) {
    if (error) *error = "multimodal request contains no image or audio media input";
    return EmbedResultKind::kRejected;
  }
  std::size_t image_count = 0, audio_count = 0;
  for (const WemmInterleaveMedia &media : interleave_media) {
    if (media.kind == WemmInterleaveMediaKind::kImage) ++image_count;
    else ++audio_count;
  }
  if (image_count == 0 && audio_count == 1) {
    if (request.audio == interleave_media[0].source) {
      return embed_audio_request(request, requested_dimension, out, error);
    }
    MultimodalRequest audio_request = request;
    audio_request.audio = interleave_media[0].source;
    return embed_audio_request(audio_request, requested_dimension, out, error);
  }
  if (!(image_count == 1 && audio_count == 0)) {
    return embed_interleaved_request(request, interleave_media, requested_dimension, out, error);
  }
  const std::string image_source = interleave_media[0].source;
  if (!s.info.vision_available) {
    if (error) {
      *error = "image input is not available: this WeMM instance has no vision tower loaded "
               "(no model.visual.* weights or --mmproj vision resource); text-only serving remains available";
    }
    return EmbedResultKind::kNotImplemented;
  }
  if (out == nullptr) {
    if (error) *error = "null multimodal embedding output";
    return EmbedResultKind::kInternalError;
  }
  if (!s.ensure_vision_loaded(error)) return EmbedResultKind::kInternalError;
  const std::shared_ptr<const WemmVisionTower> vision_tower = s.vision_tower();
  if (!vision_tower) {
    if (error) *error = "WeMM vision tower is not loaded";
    return EmbedResultKind::kInternalError;
  }
  const double request_start = now_ms();

  std::string before, after, prompt_error;
  if (!wemm_split_canonical_image_prompt(request.text, &before, &after, &prompt_error)) {
    if (error) *error = prompt_error;
    return EmbedResultKind::kRejected;
  }

  DecodedImage decoded;
  std::string decode_error;
  if (!decode_image_source(image_source, &decoded, &decode_error)) {
    if (error) *error = "image input rejected: " + decode_error;
    return EmbedResultKind::kRejected;
  }
  const double preprocess_start = now_ms();
  WemmImagePreprocessInfo prepared;
  std::string preprocess_error;
  if (!prepare_wemm_vision_inputs(decoded, &prepared, &preprocess_error)) {
    if (error) *error = "image input rejected: " + preprocess_error;
    return EmbedResultKind::kRejected;
  }
  const double preprocess_ms = now_ms() - preprocess_start;

  const double tokenize_start = now_ms();
  const std::string rendered = wemm_render_image_prompt(before, after, prepared.merged_tokens);
  std::vector<int> token_ids;
  std::string tokenize_error;
  if (!s.tokenizer.encode_rendered_prompt(rendered, &token_ids, &tokenize_error)) {
    if (error) *error = "WeMM multimodal tokenization failed: " + tokenize_error;
    return EmbedResultKind::kInternalError;
  }
  if (token_ids.empty() || token_ids.back() != s.info.embedding_token_id) {
    if (error) {
      *error = "native WeMM image template did not end with <embedding> token id " +
               std::to_string(s.info.embedding_token_id);
    }
    return EmbedResultKind::kInternalError;
  }
  WemmMediaRunPlan media_plan;
  {
    const EmbedResultKind planned = plan_wemm_multimodal_locked(s.info, "image", &token_ids, &media_plan,
                                                               request_start, error);
    if (planned != EmbedResultKind::kOk) return planned;
  }
  const int token_count = static_cast<int>(media_plan.evaluated_tokens);
  std::vector<int> pos_t, pos_h, pos_w;
  std::string position_error;
  if (!wemm_build_image_position_ids(token_ids, prepared.grid_t, prepared.grid_h, prepared.grid_w,
                                     &pos_t, &pos_h, &pos_w, &position_error)) {
    if (error) *error = "native WeMM image template positions failed: " + position_error;
    return EmbedResultKind::kInternalError;
  }
  const double tokenize_ms = now_ms() - tokenize_start;

  const double vision_start = now_ms();
  WemmVisionStats vision_stats;
  std::vector<float> image_embeddings;
  std::string vision_error;
  if (!vision_tower->project(prepared, &image_embeddings, &vision_stats, &vision_error)) {
    if (error) *error = "WeMM vision tower failed: " + vision_error;
    return EmbedResultKind::kInternalError;
  }
  if (image_embeddings.size() !=
      static_cast<std::size_t>(prepared.merged_tokens) * s.info.output_dimension) {
    if (error) *error = "WeMM vision tower returned an inconsistent projected embedding count";
    return EmbedResultKind::kInternalError;
  }
  vision_stats.preprocess_ms = preprocess_ms;
  vision_stats.total_ms = preprocess_ms + vision_stats.forward_ms;
  const double vision_ms = now_ms() - vision_start;

  WemmSequenceInput sequence;
  sequence.input_ids = token_ids;
  sequence.position_t = std::move(pos_t);
  sequence.position_h = std::move(pos_h);
  sequence.position_w = std::move(pos_w);
  sequence.image_token_id = kWemmImageTokenId;
  sequence.image_embeddings = std::move(image_embeddings);
  WemmRequestStats stats;
  std::vector<float> values;
  try {
    s.model->forward_sequence(sequence, &values, &stats, static_cast<int>(requested_dimension));
  } catch (const std::exception &e) {
    if (error) *error = std::string("WeMM ANE multimodal forward failed: ") + e.what();
    std::fprintf(stderr, "%s: wemm multimodal request error: %s\n", kProgramName, e.what());
    return EmbedResultKind::kInternalError;
  }
  if (values.size() != requested_dimension) {
    if (error) *error = "WeMM forward returned a wrong-sized or non-finite embedding";
    return EmbedResultKind::kInternalError;
  }
  for (const float value : values) {
    if (!std::isfinite(value)) {
      if (error) *error = "WeMM forward returned a non-finite embedding";
      return EmbedResultKind::kInternalError;
    }
  }
  out->values = std::move(values);
  out->token_count = media_plan.evaluated_tokens;
  out->original_token_count = media_plan.original_tokens;
  out->truncated = media_plan.truncated;
  out->function_name = s.metadata.function_name;
  out->bucket_tokens = static_cast<std::size_t>(kWemmShortBucketTokens);
  out->chunk_count = stats.sequence_chunks > 0 ? static_cast<std::size_t>(stats.sequence_chunks)
                                               : media_plan.chunks;
  const double total_ms = now_ms() - request_start;
  const double vision_forward_ms = vision_stats.patch_embed_ms + vision_stats.position_embed_ms +
                                   vision_stats.blocks_ms + vision_stats.merger_ms;
  std::fprintf(stderr,
               "%s: wemm vision ok: device=cpu profile=cpu-fp32 compute=accelerate-cblas-sgemm+scalar-fp32 "
               "blocks=%d original=%dx%d resized=%dx%d grid=%dx%d patches=%d merged_tokens=%d "
               "preprocess_ms=%.3f patch_embed_ms=%.3f position_embed_ms=%.3f blocks_ms=%.3f "
               "merger_ms=%.3f vision_forward_ms=%.3f vision_total_ms=%.3f\n",
               kProgramName, vision_stats.blocks, prepared.original_width, prepared.original_height,
               prepared.resized_width, prepared.resized_height, prepared.grid_h, prepared.grid_w,
               prepared.patches, prepared.merged_tokens, vision_stats.preprocess_ms,
               vision_stats.patch_embed_ms, vision_stats.position_embed_ms, vision_stats.blocks_ms,
               vision_stats.merger_ms, vision_forward_ms, vision_stats.total_ms);
  const double accounted = stats.ane_eval_ms + stats.ane_pack_ms + stats.ane_unpack_ms +
                           stats.cpu_aux_ms + stats.embedding_lookup_ms +
                           stats.final_norm_pool_ms;
  std::fprintf(stderr,
               "%s: wemm multimodal request ok: tokens=%d chunks=%d image_tokens=%d dim=%d "
               "text_trunk_device=privateANE+CPU text_profile=%s vision_device=cpu "
               "vision_profile=cpu-fp32 tokenize_ms=%.3f vision_ms=%.3f ane_forward_ms=%.3f "
               "total_ms=%.3f ane_layers=%d ane_kernels=%d ane_eval_ms=%.3f ane_pack_ms=%.3f "
               "ane_unpack_ms=%.3f cpu_aux_ms=%.3f embedding_lookup_ms=%.3f final_norm_pool_ms=%.3f "
               "other_ms=%.3f peak_rss_mb=%.1f truncated=%s original_tokens=%zu context_limit=%zu "
               "text_tokens_dropped=%zu media_blocks=%zu\n",
               kProgramName, token_count, stats.sequence_chunks, stats.image_tokens,
               static_cast<int>(requested_dimension), s.info.effective_profile.c_str(), tokenize_ms, vision_ms,
               stats.forward_ms, total_ms,
               stats.ane_layers, stats.ane_kernel_evaluations, stats.ane_eval_ms, stats.ane_pack_ms,
               stats.ane_unpack_ms, stats.cpu_aux_ms, stats.embedding_lookup_ms,
               stats.final_norm_pool_ms, stats.forward_ms - accounted, peak_rss_mb(),
               media_plan.truncated ? "true" : "false", media_plan.original_tokens, s.info.context_length,
               media_plan.text_tokens_dropped, media_plan.media_blocks);
  return EmbedResultKind::kOk;
}

EmbedResultKind WemmEmbeddingEngine::embed_interleaved_request(
    const MultimodalRequest &request, const std::vector<WemmInterleaveMedia> &media,
    std::size_t requested_dimension, EmbeddingVector *out, std::string *error) const {
  Impl &s = *impl_;
  bool need_image = false, need_audio = false;
  std::size_t image_count = 0, audio_count = 0;
  for (const WemmInterleaveMedia &item : media) {
    if (item.kind == WemmInterleaveMediaKind::kImage) {
      need_image = true;
      ++image_count;
    } else {
      need_audio = true;
      ++audio_count;
    }
  }
  // Capability checks cover every requested modality before any decode or
  // tower work, so a mixed request with a missing tower fails as an explicit
  // 501 without partially encoding the available media.
  if (need_image && !s.info.vision_available) {
    if (error) {
      *error = "image input is not available: this WeMM model directory has no vision weights "
               "(model.visual.* tensors); text-only serving remains available";
    }
    return EmbedResultKind::kNotImplemented;
  }
  if (need_audio && !s.info.audio_available) {
    if (error) {
      *error = "audio input is not available: this WeMM model directory has no audio tower weights "
               "(model.audio.* tensors); other modalities remain available";
    }
    return EmbedResultKind::kNotImplemented;
  }
  if (out == nullptr) {
    if (error) *error = "null interleaved multimodal embedding output";
    return EmbedResultKind::kInternalError;
  }
  if (need_image && !s.ensure_vision_loaded(error)) return EmbedResultKind::kInternalError;
  if (need_audio && !s.ensure_audio_loaded(error)) return EmbedResultKind::kInternalError;
  const std::shared_ptr<const WemmVisionTower> vision_tower = need_image ? s.vision_tower() : nullptr;
  const std::shared_ptr<const WemmAudioTower> audio_tower = need_audio ? s.audio_tower() : nullptr;
  if ((need_image && !vision_tower) || (need_audio && !audio_tower)) {
    if (error) *error = "WeMM media tower is not loaded";
    return EmbedResultKind::kInternalError;
  }
  const double request_start = now_ms();
  std::vector<WemmInterleaveToken> tokens;
  std::string prompt_error;
  if (!wemm_parse_interleaved_prompt(request.text, media, &tokens, &prompt_error)) {
    if (error) *error = "interleaved multimodal prompt rejected: " + prompt_error;
    return EmbedResultKind::kRejected;
  }
  const bool standalone_audio = need_audio && !need_image;
  std::vector<int> image_tokens;
  std::vector<std::vector<int>> image_grids;
  std::vector<float> all_image_embeddings;
  std::vector<int> audio_token_counts;
  std::vector<std::string> audio_blocks;
  WemmAudioFeatures combined_audio;
  if (audio_tower) {
    combined_audio.mel_bins = audio_tower->geometry().num_mel_bins;
    combined_audio.second_per_window = audio_tower->geometry().second_per_window;
  }
  double image_decode_ms = 0.0, image_preprocess_ms = 0.0, vision_forward_ms = 0.0;
  double audio_decode_ms = 0.0, audio_features_ms = 0.0, audio_forward_ms = 0.0;
  std::size_t image_seen = 0, audio_seen = 0;
  for (std::size_t i = 0; i < media.size(); ++i) {
    const WemmInterleaveMedia &item = media[i];
    if (item.kind == WemmInterleaveMediaKind::kImage) {
      const double decode_start = now_ms();
      DecodedImage decoded;
      std::string decode_error;
      if (!decode_image_source(item.source, &decoded, &decode_error)) {
        if (error) {
          *error = "image input rejected (image at index " + std::to_string(image_seen) +
                   " of " + std::to_string(image_count) + "): " + decode_error;
        }
        return EmbedResultKind::kRejected;
      }
      const double decode_ms = now_ms() - decode_start;
      image_decode_ms += decode_ms;
      const double preprocess_start = now_ms();
      WemmImagePreprocessInfo prepared;
      std::string preprocess_error;
      if (!prepare_wemm_vision_inputs(decoded, &prepared, &preprocess_error)) {
        if (error) {
          *error = "image input rejected (image at index " + std::to_string(image_seen) +
                   " of " + std::to_string(image_count) + "): " + preprocess_error;
        }
        return EmbedResultKind::kRejected;
      }
      const double preprocess_ms = now_ms() - preprocess_start;
      image_preprocess_ms += preprocess_ms;
      if (prepared.grid_t != 1) {
        if (error) *error = "WeMM still-image interleaving requires image_grid_thw[0] == 1";
        return EmbedResultKind::kInternalError;
      }
      const double vision_start = now_ms();
      WemmVisionStats vision_stats;
      std::vector<float> image_embeddings;
      std::string vision_error;
      if (!vision_tower->project(prepared, &image_embeddings, &vision_stats, &vision_error)) {
        if (error) *error = "WeMM vision tower failed: " + vision_error;
        return EmbedResultKind::kInternalError;
      }
      const double vision_ms = now_ms() - vision_start;
      vision_forward_ms += vision_ms;
      if (image_embeddings.size() !=
          static_cast<std::size_t>(prepared.merged_tokens) * s.info.output_dimension) {
        if (error) *error = "WeMM vision tower returned an inconsistent projected embedding count";
        return EmbedResultKind::kInternalError;
      }
      image_grids.push_back({prepared.grid_t, prepared.grid_h, prepared.grid_w});
      image_tokens.push_back(prepared.merged_tokens);
      all_image_embeddings.insert(all_image_embeddings.end(), image_embeddings.begin(),
                                  image_embeddings.end());
      std::fprintf(stderr,
                   "%s: wemm interleave image ok: image_index=%zu/%zu original=%dx%d resized=%dx%d "
                   "grid=%dx%d patches=%d merged_tokens=%d decode_ms=%.3f preprocess_ms=%.3f "
                   "vision_forward_ms=%.3f device=cpu profile=cpu-fp32 compute=accelerate-cblas-sgemm+scalar-fp32\n",
                   kProgramName, image_seen + 1, image_count, prepared.original_width, prepared.original_height,
                   prepared.resized_width, prepared.resized_height, prepared.grid_h, prepared.grid_w,
                   prepared.patches, prepared.merged_tokens, decode_ms, preprocess_ms, vision_ms);
      ++image_seen;
      continue;
    }
    const double decode_start = now_ms();
    DecodedAudio decoded;
    std::string decode_error;
    if (!decode_audio_source(item.source, &decoded, &decode_error)) {
      if (error) {
        *error = "audio input rejected (audio at index " + std::to_string(audio_seen) +
                 " of " + std::to_string(audio_count) + "): " + decode_error;
      }
      return EmbedResultKind::kRejected;
    }
    const double decode_ms = now_ms() - decode_start;
    audio_decode_ms += decode_ms;
    const double features_start = now_ms();
    WemmAudioFeatures features;
    std::string feature_error;
    const auto &audio_geom = audio_tower->geometry();
    if (!prepare_wemm_audio_features(decoded, audio_geom.num_mel_bins, audio_geom.second_per_window,
                                     &features, &feature_error)) {
      if (error) {
        *error = "audio input rejected (audio at index " + std::to_string(audio_seen) +
                 " of " + std::to_string(audio_count) + "): " + feature_error;
      }
      return EmbedResultKind::kRejected;
    }
    const double features_ms = now_ms() - features_start;
    audio_features_ms += features_ms;
    int group_count = 0;
    if (standalone_audio) {
      WemmAudioGroups groups;
      std::string group_error;
      if (!wemm_build_audio_groups(features.sample_count, features.chunks,
                                   audio_geom.second_per_window, audio_geom.tokens_per_chunk(),
                                   &groups, &group_error)) {
        if (error) *error = "WeMM audio grouping failed: " + group_error;
        return EmbedResultKind::kInternalError;
      }
      group_count = static_cast<int>(groups.group_tokens.size());
      audio_blocks.push_back(wemm_audio_prompt_block(groups));
    } else {
      audio_blocks.push_back(wemm_audio_mixed_prompt_block(features.audio_tokens));
    }
    combined_audio.chunks += features.chunks;
    combined_audio.audio_tokens += features.audio_tokens;
    combined_audio.sample_count += features.sample_count;
    combined_audio.duration_seconds += features.duration_seconds;
    combined_audio.input_features.insert(combined_audio.input_features.end(),
                                         features.input_features.begin(), features.input_features.end());
    audio_token_counts.push_back(features.audio_tokens);
    std::fprintf(stderr,
                 "%s: wemm interleave audio ok: audio_index=%zu/%zu source_kind=%s chunks=%d audio_tokens=%d "
                 "duration_s=%.4f samples=%d standalone_grouping=%s groups=%d decode_ms=%.3f features_ms=%.3f "
                 "device=cpu profile=cpu-fp32 compute=accelerate-cblas-sgemm+scalar-fp32\n",
                 kProgramName, audio_seen + 1, audio_count, decoded.source_kind.c_str(), features.chunks,
                 features.audio_tokens, features.duration_seconds, features.sample_count,
                 standalone_audio ? "true" : "false", group_count, decode_ms, features_ms);
    ++audio_seen;
  }
  std::vector<float> all_audio_embeddings;
  if (need_audio) {
    const double audio_start = now_ms();
    WemmAudioStats audio_stats;
    std::string audio_error;
    if (!audio_tower->project(combined_audio, &all_audio_embeddings, &audio_stats, &audio_error)) {
      if (error) *error = "WeMM audio tower failed: " + audio_error;
      return EmbedResultKind::kInternalError;
    }
    audio_forward_ms = now_ms() - audio_start;
    if (all_audio_embeddings.size() !=
        static_cast<std::size_t>(combined_audio.audio_tokens) * s.info.output_dimension) {
      if (error) *error = "WeMM audio tower returned an inconsistent projected embedding count";
      return EmbedResultKind::kInternalError;
    }
  }

  std::string rendered, render_error;
  if (!wemm_render_interleaved_prompt(tokens, image_tokens, audio_blocks, &rendered, &render_error)) {
    if (error) *error = "WeMM interleaved prompt render failed: " + render_error;
    return EmbedResultKind::kInternalError;
  }
  const double tokenize_start = now_ms();
  std::vector<int> token_ids;
  std::string tokenize_error;
  if (!s.tokenizer.encode_rendered_prompt(rendered, &token_ids, &tokenize_error)) {
    if (error) *error = "WeMM interleaved multimodal tokenization failed: " + tokenize_error;
    return EmbedResultKind::kInternalError;
  }
  if (token_ids.empty() || token_ids.back() != s.info.embedding_token_id) {
    if (error) {
      *error = "native WeMM interleaved template did not end with <embedding> token id " +
               std::to_string(s.info.embedding_token_id);
    }
    return EmbedResultKind::kInternalError;
  }
  WemmMediaRunPlan media_plan;
  {
    const EmbedResultKind planned = plan_wemm_multimodal_locked(s.info, "interleaved multimodal", &token_ids,
                                                               &media_plan, request_start, error);
    if (planned != EmbedResultKind::kOk) return planned;
  }
  const int token_count = static_cast<int>(media_plan.evaluated_tokens);
  int image_pads = 0, audio_pads = 0;
  for (const int id : token_ids) {
    if (id == kWemmImageTokenId) ++image_pads;
    if (id == kWemmAudioTokenId) ++audio_pads;
  }
  int expected_image_pads = 0, expected_audio_pads = 0;
  for (const int count : image_tokens) expected_image_pads += count;
  for (const int count : audio_token_counts) expected_audio_pads += count;
  if (image_pads != expected_image_pads || audio_pads != expected_audio_pads) {
    if (error) {
      *error = "native WeMM interleaved template placeholder counts do not match projected media "
               "(image_pad " + std::to_string(image_pads) + " vs " + std::to_string(expected_image_pads) +
               ", audio_pad " + std::to_string(audio_pads) + " vs " + std::to_string(expected_audio_pads) + ")";
    }
    return EmbedResultKind::kInternalError;
  }
  std::vector<int> pos_t, pos_h, pos_w;
  std::string position_error;
  if (!wemm_build_interleaved_position_ids(token_ids, image_grids, &pos_t, &pos_h, &pos_w,
                                            &position_error)) {
    if (error) *error = "native WeMM interleaved template positions failed: " + position_error;
    return EmbedResultKind::kInternalError;
  }
  const double tokenize_ms = now_ms() - tokenize_start;

  WemmSequenceInput sequence;
  sequence.input_ids = token_ids;
  sequence.position_t = std::move(pos_t);
  sequence.position_h = std::move(pos_h);
  sequence.position_w = std::move(pos_w);
  if (need_image) {
    sequence.image_token_id = kWemmImageTokenId;
    sequence.image_embeddings = std::move(all_image_embeddings);
  }
  if (need_audio) {
    sequence.audio_token_id = kWemmAudioTokenId;
    sequence.audio_embeddings = std::move(all_audio_embeddings);
  }
  WemmRequestStats stats;
  std::vector<float> values;
  try {
    s.model->forward_sequence(sequence, &values, &stats, static_cast<int>(requested_dimension));
  } catch (const std::exception &e) {
    if (error) *error = std::string("WeMM ANE interleaved multimodal forward failed: ") + e.what();
    std::fprintf(stderr, "%s: wemm interleave request error: %s\n", kProgramName, e.what());
    return EmbedResultKind::kInternalError;
  }
  if (values.size() != requested_dimension) {
    if (error) *error = "WeMM forward returned a wrong-sized or non-finite embedding";
    return EmbedResultKind::kInternalError;
  }
  for (const float value : values) {
    if (!std::isfinite(value)) {
      if (error) *error = "WeMM forward returned a non-finite embedding";
      return EmbedResultKind::kInternalError;
    }
  }
  out->values = std::move(values);
  out->token_count = media_plan.evaluated_tokens;
  out->original_token_count = media_plan.original_tokens;
  out->truncated = media_plan.truncated;
  out->function_name = s.metadata.function_name;
  out->bucket_tokens = static_cast<std::size_t>(kWemmShortBucketTokens);
  out->chunk_count = stats.sequence_chunks > 0 ? static_cast<std::size_t>(stats.sequence_chunks)
                                               : media_plan.chunks;
  const double total_ms = now_ms() - request_start;
  const double accounted = stats.ane_eval_ms + stats.ane_pack_ms + stats.ane_unpack_ms +
                           stats.cpu_aux_ms + stats.embedding_lookup_ms +
                           stats.final_norm_pool_ms;
  std::fprintf(stderr,
               "%s: wemm interleave request ok: tokens=%d chunks=%d images=%zu audios=%zu image_tokens=%d "
               "audio_tokens=%d standalone_audio=%s dim=%d text_trunk_device=privateANE+CPU text_profile=%s "
               "vision_device=cpu vision_profile=cpu-fp32 audio_device=cpu audio_profile=cpu-fp32 "
               "tokenize_ms=%.3f image_decode_ms=%.3f image_preprocess_ms=%.3f vision_forward_ms=%.3f "
               "audio_decode_ms=%.3f audio_features_ms=%.3f audio_forward_ms=%.3f ane_forward_ms=%.3f "
               "total_ms=%.3f ane_layers=%d ane_kernels=%d ane_eval_ms=%.3f ane_pack_ms=%.3f "
               "ane_unpack_ms=%.3f cpu_aux_ms=%.3f embedding_lookup_ms=%.3f final_norm_pool_ms=%.3f "
               "other_ms=%.3f peak_rss_mb=%.1f truncated=%s original_tokens=%zu context_limit=%zu "
               "text_tokens_dropped=%zu media_blocks=%zu\n",
               kProgramName, token_count, stats.sequence_chunks, image_count, audio_count,
               stats.image_tokens, stats.audio_tokens, standalone_audio ? "true" : "false",
               static_cast<int>(requested_dimension), s.info.effective_profile.c_str(), tokenize_ms,
               image_decode_ms, image_preprocess_ms, vision_forward_ms, audio_decode_ms,
               audio_features_ms, audio_forward_ms, stats.forward_ms, total_ms, stats.ane_layers,
               stats.ane_kernel_evaluations, stats.ane_eval_ms, stats.ane_pack_ms, stats.ane_unpack_ms,
               stats.cpu_aux_ms, stats.embedding_lookup_ms, stats.final_norm_pool_ms,
               stats.forward_ms - accounted, peak_rss_mb(),
               media_plan.truncated ? "true" : "false", media_plan.original_tokens, s.info.context_length,
               media_plan.text_tokens_dropped, media_plan.media_blocks);
  return EmbedResultKind::kOk;
}

EmbedResultKind WemmEmbeddingEngine::embed_video_request(const MultimodalRequest &request,
                                                       std::size_t requested_dimension,
                                                       EmbeddingVector *out, std::string *error) const {
  Impl &s = *impl_;
  if (!s.info.vision_available) {
    if (error) {
      *error = "video input is not available: this WeMM instance has no vision tower loaded "
               "(no model.visual.* weights or --mmproj vision resource); text-only serving remains available";
    }
    return EmbedResultKind::kNotImplemented;
  }
  if (out == nullptr) {
    if (error) *error = "null video embedding output";
    return EmbedResultKind::kInternalError;
  }
  if (!s.ensure_vision_loaded(error)) return EmbedResultKind::kInternalError;
  const std::shared_ptr<const WemmVisionTower> vision_tower = s.vision_tower();
  if (!vision_tower) {
    if (error) *error = "WeMM vision tower is not loaded";
    return EmbedResultKind::kInternalError;
  }
  const double request_start = now_ms();

  std::string before, after, prompt_error;
  if (!wemm_split_canonical_video_prompt(request.text, &before, &after, &prompt_error)) {
    if (error) *error = prompt_error;
    return EmbedResultKind::kRejected;
  }

  const double decode_start = now_ms();
  WemmDecodedVideo decoded;
  std::string decode_error;
  const WemmVideoRules &video_rules = s.model->config().video_rules;
  if (!decode_wemm_video_source(request.video, video_rules, &decoded, &decode_error)) {
    if (error) *error = "video input rejected: " + decode_error;
    return EmbedResultKind::kRejected;
  }
  const double decode_ms = now_ms() - decode_start;

  const double preprocess_start = now_ms();
  WemmVideoPreprocessInfo prepared;
  std::string preprocess_error;
  if (!prepare_wemm_video_inputs(decoded.frames, video_rules, &prepared, &preprocess_error)) {
    if (error) *error = "video input rejected: " + preprocess_error;
    return EmbedResultKind::kRejected;
  }
  const double preprocess_ms = now_ms() - preprocess_start;
  std::vector<double> token_timestamps;
  std::string timestamp_error;
  if (!wemm_video_token_timestamps(decoded.frame_timestamps, prepared.grid_t, &token_timestamps,
                                   &timestamp_error)) {
    if (error) *error = "video input rejected: " + timestamp_error;
    return EmbedResultKind::kRejected;
  }

  const double tokenize_start = now_ms();
  const std::string rendered =
      video_rules.qwen3vl_prompt
          ? wemm_render_video_prompt_qwen3vl(before, after, prepared.grid_t, prepared.grid_h,
                                             prepared.grid_w, token_timestamps)
          : wemm_render_video_prompt(before, after, prepared.grid_t, prepared.grid_h,
                                     prepared.grid_w, token_timestamps);
  std::vector<int> token_ids;
  std::string tokenize_error;
  if (!s.tokenizer.encode_rendered_prompt(rendered, &token_ids, &tokenize_error)) {
    if (error) *error = "WeMM video tokenization failed: " + tokenize_error;
    return EmbedResultKind::kInternalError;
  }
  if (token_ids.empty() || token_ids.back() != s.info.embedding_token_id) {
    if (error) {
      *error = "native WeMM video template did not end with <embedding> token id " +
               std::to_string(s.info.embedding_token_id);
    }
    return EmbedResultKind::kInternalError;
  }
  WemmMediaRunPlan media_plan;
  {
    const EmbedResultKind planned = plan_wemm_multimodal_locked(s.info, "video", &token_ids, &media_plan,
                                                               request_start, error);
    if (planned != EmbedResultKind::kOk) return planned;
  }
  const int token_count = static_cast<int>(media_plan.evaluated_tokens);
  std::vector<int> pos_t, pos_h, pos_w;
  std::string position_error;
  if (!wemm_build_video_position_ids(token_ids, prepared.grid_t, prepared.grid_h, prepared.grid_w,
                                     &pos_t, &pos_h, &pos_w, &position_error)) {
    if (error) *error = "native WeMM video template positions failed: " + position_error;
    return EmbedResultKind::kInternalError;
  }
  const double tokenize_ms = now_ms() - tokenize_start;

  const double vision_start = now_ms();
  WemmVisionStats vision_stats;
  std::vector<float> video_embeddings;
  std::string vision_error;
  if (!vision_tower->project(prepared, &video_embeddings, &vision_stats, &vision_error)) {
    if (error) *error = "WeMM vision tower failed: " + vision_error;
    return EmbedResultKind::kInternalError;
  }
  if (video_embeddings.size() !=
      static_cast<std::size_t>(prepared.merged_tokens) * s.info.output_dimension) {
    if (error) *error = "WeMM vision tower returned an inconsistent projected embedding count";
    return EmbedResultKind::kInternalError;
  }
  vision_stats.preprocess_ms = preprocess_ms;
  vision_stats.total_ms = preprocess_ms + vision_stats.forward_ms;
  const double vision_ms = now_ms() - vision_start;

  WemmSequenceInput sequence;
  sequence.input_ids = token_ids;
  sequence.position_t = std::move(pos_t);
  sequence.position_h = std::move(pos_h);
  sequence.position_w = std::move(pos_w);
  sequence.video_token_id = kWemmVideoTokenId;
  sequence.video_embeddings = std::move(video_embeddings);
  WemmRequestStats stats;
  std::vector<float> values;
  try {
    s.model->forward_sequence(sequence, &values, &stats, static_cast<int>(requested_dimension));
  } catch (const std::exception &e) {
    if (error) *error = std::string("WeMM ANE video multimodal forward failed: ") + e.what();
    std::fprintf(stderr, "%s: wemm video request error: %s\n", kProgramName, e.what());
    return EmbedResultKind::kInternalError;
  }
  if (values.size() != requested_dimension) {
    if (error) *error = "WeMM forward returned a wrong-sized or non-finite embedding";
    return EmbedResultKind::kInternalError;
  }
  for (const float value : values) {
    if (!std::isfinite(value)) {
      if (error) *error = "WeMM forward returned a non-finite embedding";
      return EmbedResultKind::kInternalError;
    }
  }
  out->values = std::move(values);
  out->token_count = media_plan.evaluated_tokens;
  out->original_token_count = media_plan.original_tokens;
  out->truncated = media_plan.truncated;
  out->function_name = s.metadata.function_name;
  out->bucket_tokens = static_cast<std::size_t>(kWemmShortBucketTokens);
  out->chunk_count = stats.sequence_chunks > 0 ? static_cast<std::size_t>(stats.sequence_chunks)
                                               : media_plan.chunks;
  const double total_ms = now_ms() - request_start;
  const double vision_forward_ms = vision_stats.patch_embed_ms + vision_stats.position_embed_ms +
                                   vision_stats.blocks_ms + vision_stats.merger_ms;
  std::string indices_text;
  for (std::size_t i = 0; i < decoded.frame_indices.size(); ++i) {
    if (i > 0) indices_text += ",";
    indices_text += std::to_string(decoded.frame_indices[i]);
  }
  std::string timestamp_text;
  for (std::size_t i = 0; i < token_timestamps.size(); ++i) {
    if (i > 0) timestamp_text += ",";
    char buffer[32]; std::snprintf(buffer, sizeof(buffer), "%.1f", token_timestamps[i]);
    timestamp_text += buffer;
  }
  std::string rendered_timestamps_text;
  for (std::size_t pos = 0; pos < rendered.size();) {
    if (rendered[pos] == '<') {
      const std::size_t seconds = rendered.find(" seconds>", pos + 1);
      if (seconds != std::string::npos && seconds > pos + 1) {
        const std::string inner = rendered.substr(pos + 1, seconds - pos - 1);
        bool numeric = !inner.empty();
        for (const char ch : inner) {
          if (!((ch >= '0' && ch <= '9') || ch == '.')) { numeric = false; break; }
        }
        if (numeric) {
          if (!rendered_timestamps_text.empty()) rendered_timestamps_text += ",";
          rendered_timestamps_text += inner;
          pos = seconds + 9;
          continue;
        }
      }
    }
    ++pos;
  }
  std::fprintf(stderr,
               "%s: wemm video ok: device=cpu profile=cpu-fp32 compute=accelerate-cblas-sgemm+scalar-fp32 "
               "source_frames=%d source_fps=%.6f duration_s=%.4f frame_indices=[%s] sampled_frames=%d "
               "padded_frames=%d grid=%dx%dx%d original=%dx%d resized=%dx%d patches=%d merged_tokens=%d "
               "token_timestamps=[%s] rendered_timestamps=[%s] blocks=%d decode_ms=%.3f preprocess_ms=%.3f patch_embed_ms=%.3f "
               "position_embed_ms=%.3f blocks_ms=%.3f merger_ms=%.3f vision_forward_ms=%.3f vision_total_ms=%.3f\n",
               kProgramName, decoded.metadata.total_frames, decoded.metadata.source_fps,
               decoded.metadata.duration_seconds, indices_text.c_str(), prepared.sampled_frames,
               prepared.padded_frames, prepared.grid_t, prepared.grid_h, prepared.grid_w,
               prepared.original_width, prepared.original_height, prepared.resized_width,
               prepared.resized_height, prepared.patches, prepared.merged_tokens, timestamp_text.c_str(),
               rendered_timestamps_text.c_str(), vision_stats.blocks, decode_ms, vision_stats.preprocess_ms,
               vision_stats.patch_embed_ms,
               vision_stats.position_embed_ms, vision_stats.blocks_ms, vision_stats.merger_ms,
               vision_forward_ms, vision_stats.total_ms);
  const double accounted = stats.ane_eval_ms + stats.ane_pack_ms + stats.ane_unpack_ms +
                           stats.cpu_aux_ms + stats.embedding_lookup_ms +
                           stats.final_norm_pool_ms;
  std::fprintf(stderr,
               "%s: wemm video request ok: tokens=%d chunks=%d video_tokens=%d dim=%d "
               "text_trunk_device=privateANE+CPU text_profile=ane-fp16+cpu-fp32 vision_device=cpu "
               "vision_profile=cpu-fp32 tokenize_ms=%.3f decode_ms=%.3f preprocess_ms=%.3f vision_ms=%.3f "
               "ane_forward_ms=%.3f total_ms=%.3f ane_layers=%d ane_kernels=%d ane_eval_ms=%.3f ane_pack_ms=%.3f "
               "ane_unpack_ms=%.3f cpu_aux_ms=%.3f embedding_lookup_ms=%.3f final_norm_pool_ms=%.3f "
               "other_ms=%.3f peak_rss_mb=%.1f truncated=%s original_tokens=%zu context_limit=%zu "
               "text_tokens_dropped=%zu media_blocks=%zu\n",
               kProgramName, token_count, stats.sequence_chunks, stats.video_tokens,
               static_cast<int>(requested_dimension), tokenize_ms, decode_ms, preprocess_ms, vision_ms,
               stats.forward_ms, total_ms, stats.ane_layers, stats.ane_kernel_evaluations,
               stats.ane_eval_ms, stats.ane_pack_ms, stats.ane_unpack_ms, stats.cpu_aux_ms,
               stats.embedding_lookup_ms, stats.final_norm_pool_ms, stats.forward_ms - accounted,
               peak_rss_mb(), media_plan.truncated ? "true" : "false", media_plan.original_tokens,
               s.info.context_length, media_plan.text_tokens_dropped, media_plan.media_blocks);
  return EmbedResultKind::kOk;
}

EmbedResultKind WemmEmbeddingEngine::embed_audio_request(const MultimodalRequest &request,
                                                       std::size_t requested_dimension,
                                                       EmbeddingVector *out,
                                                       std::string *error) const {
  Impl &s = *impl_;
  if (!s.info.audio_available) {
    if (error) {
      *error = "audio input is not available: no WeMM audio tower is loaded (a WeMM safetensors model directory "
               "is missing model.audio.* weights, or a WeMM GGUF text pack was started without "
               "-mm/--mmproj <audio.gguf> or --audio-mmproj <audio.gguf>); other modalities remain available";
    }
    return EmbedResultKind::kNotImplemented;
  }
  if (out == nullptr) {
    if (error) *error = "null audio embedding output";
    return EmbedResultKind::kInternalError;
  }
  if (!s.ensure_audio_loaded(error)) return EmbedResultKind::kInternalError;
  const std::shared_ptr<const WemmAudioTower> audio_tower = s.audio_tower();
  if (!audio_tower) {
    if (error) *error = "WeMM audio tower is not loaded";
    return EmbedResultKind::kInternalError;
  }
  const double request_start = now_ms();

  std::string before, after, prompt_error;
  if (!wemm_split_canonical_audio_prompt(request.text, &before, &after, &prompt_error)) {
    if (error) *error = prompt_error;
    return EmbedResultKind::kRejected;
  }

  const double decode_start = now_ms();
  DecodedAudio decoded;
  std::string decode_error;
  if (!decode_audio_source(request.audio, &decoded, &decode_error)) {
    if (error) *error = "audio input rejected: " + decode_error;
    return EmbedResultKind::kRejected;
  }
  const double decode_ms = now_ms() - decode_start;

  const double audio_start = now_ms();
  WemmAudioFeatures features;
  std::string feature_error;
  const auto &audio_geom = audio_tower->geometry();
  if (!prepare_wemm_audio_features(decoded, audio_geom.num_mel_bins, audio_geom.second_per_window,
                                   &features, &feature_error)) {
    if (error) *error = "audio input rejected: " + feature_error;
    return EmbedResultKind::kRejected;
  }
  const double features_ms = now_ms() - audio_start;
  WemmAudioGroups groups;
  std::string group_error;
  if (!wemm_build_audio_groups(features.sample_count, features.chunks,
                               audio_geom.second_per_window, audio_geom.tokens_per_chunk(),
                               &groups, &group_error)) {
    if (error) *error = "WeMM audio grouping failed: " + group_error;
    return EmbedResultKind::kInternalError;
  }

  const double tokenize_start = now_ms();
  const std::string rendered = wemm_render_audio_prompt(before, after, groups);
  std::vector<int> token_ids;
  std::string tokenize_error;
  if (!s.tokenizer.encode_rendered_prompt(rendered, &token_ids, &tokenize_error)) {
    if (error) *error = "WeMM audio tokenization failed: " + tokenize_error;
    return EmbedResultKind::kInternalError;
  }
  if (token_ids.empty() || token_ids.back() != s.info.embedding_token_id) {
    if (error) {
      *error = "native WeMM audio template did not end with <embedding> token id " +
               std::to_string(s.info.embedding_token_id);
    }
    return EmbedResultKind::kInternalError;
  }
  WemmMediaRunPlan media_plan;
  {
    const EmbedResultKind planned = plan_wemm_multimodal_locked(s.info, "audio", &token_ids, &media_plan,
                                                               request_start, error);
    if (planned != EmbedResultKind::kOk) return planned;
  }
  const int token_count = static_cast<int>(media_plan.evaluated_tokens);
  std::vector<int> pos_t, pos_h, pos_w;
  std::string position_error;
  if (!wemm_build_audio_position_ids(token_ids, features.audio_tokens, &pos_t, &pos_h, &pos_w,
                                     &position_error)) {
    if (error) *error = "native WeMM audio template positions failed: " + position_error;
    return EmbedResultKind::kInternalError;
  }
  const double tokenize_ms = now_ms() - tokenize_start;

  WemmAudioStats audio_stats;
  std::vector<float> audio_embeddings;
  std::string audio_error;
  if (!audio_tower->project(features, &audio_embeddings, &audio_stats, &audio_error)) {
    if (error) *error = "WeMM audio tower failed: " + audio_error;
    return EmbedResultKind::kInternalError;
  }
  if (audio_embeddings.size() != static_cast<std::size_t>(features.audio_tokens) *
                                       s.info.output_dimension) {
    if (error) *error = "WeMM audio tower returned an inconsistent projected embedding count";
    return EmbedResultKind::kInternalError;
  }
  audio_stats.preprocess_ms = features_ms;
  audio_stats.total_ms = features_ms + audio_stats.forward_ms;
  const double audio_ms = now_ms() - audio_start;

  WemmSequenceInput sequence;
  sequence.input_ids = token_ids;
  sequence.position_t = std::move(pos_t);
  sequence.position_h = std::move(pos_h);
  sequence.position_w = std::move(pos_w);
  sequence.audio_token_id = kWemmAudioTokenId;
  sequence.audio_embeddings = std::move(audio_embeddings);
  WemmRequestStats stats;
  std::vector<float> values;
  try {
    s.model->forward_sequence(sequence, &values, &stats, static_cast<int>(requested_dimension));
  } catch (const std::exception &e) {
    if (error) *error = std::string("WeMM ANE audio multimodal forward failed: ") + e.what();
    std::fprintf(stderr, "%s: wemm audio request error: %s\n", kProgramName, e.what());
    return EmbedResultKind::kInternalError;
  }
  if (values.size() != requested_dimension) {
    if (error) *error = "WeMM forward returned a wrong-sized or non-finite embedding";
    return EmbedResultKind::kInternalError;
  }
  for (const float value : values) {
    if (!std::isfinite(value)) {
      if (error) *error = "WeMM forward returned a non-finite embedding";
      return EmbedResultKind::kInternalError;
    }
  }
  out->values = std::move(values);
  out->token_count = media_plan.evaluated_tokens;
  out->original_token_count = media_plan.original_tokens;
  out->truncated = media_plan.truncated;
  out->function_name = s.metadata.function_name;
  out->bucket_tokens = static_cast<std::size_t>(kWemmShortBucketTokens);
  out->chunk_count = stats.sequence_chunks > 0 ? static_cast<std::size_t>(stats.sequence_chunks)
                                               : media_plan.chunks;
  const double total_ms = now_ms() - request_start;
  const double audio_forward_ms = audio_stats.conv_ms + audio_stats.whisper_ms +
                                  audio_stats.qformer_ms + audio_stats.project_ms;
  std::fprintf(stderr,
               "%s: wemm audio ok: device=cpu profile=cpu-fp32 compute=accelerate-cblas-sgemm+scalar-fp32 "
               "audio_format=%s audio_source_dtype=%s "
               "whisper_layers=%d qformer_layers=%d chunks=%d mel_frames=%d windows=%d audio_tokens=%d "
               "duration_s=%.4f samples=%d decode_ms=%.3f features_ms=%.3f conv_ms=%.3f whisper_ms=%.3f "
               "qformer_ms=%.3f project_ms=%.3f audio_forward_ms=%.3f audio_total_ms=%.3f\n",
               kProgramName, s.info.audio_format.c_str(), s.info.audio_source_dtype.c_str(),
               audio_stats.whisper_layers, audio_stats.qformer_layers, audio_stats.chunks,
               audio_stats.mel_frames, audio_stats.windows, audio_stats.tokens, features.duration_seconds,
               features.sample_count, decode_ms, features_ms, audio_stats.conv_ms, audio_stats.whisper_ms,
               audio_stats.qformer_ms, audio_stats.project_ms, audio_forward_ms, audio_stats.total_ms);
  const double accounted = stats.ane_eval_ms + stats.ane_pack_ms + stats.ane_unpack_ms +
                           stats.cpu_aux_ms + stats.embedding_lookup_ms +
                           stats.final_norm_pool_ms;
  std::fprintf(stderr,
               "%s: wemm audio request ok: tokens=%d chunks=%d audio_tokens=%d audio_groups=%d dim=%d "
               "text_trunk_device=privateANE+CPU text_profile=%s audio_device=cpu "
               "audio_profile=cpu-fp32 tokenize_ms=%.3f decode_ms=%.3f audio_ms=%.3f ane_forward_ms=%.3f "
               "total_ms=%.3f ane_layers=%d ane_kernels=%d ane_eval_ms=%.3f ane_pack_ms=%.3f "
               "ane_unpack_ms=%.3f cpu_aux_ms=%.3f embedding_lookup_ms=%.3f final_norm_pool_ms=%.3f "
               "other_ms=%.3f peak_rss_mb=%.1f truncated=%s original_tokens=%zu context_limit=%zu "
               "text_tokens_dropped=%zu media_blocks=%zu\n",
               kProgramName, token_count, stats.sequence_chunks, stats.audio_tokens,
               static_cast<int>(groups.group_tokens.size()), s.info.output_dimension,
               s.info.effective_profile.c_str(), tokenize_ms,
               decode_ms, audio_ms, stats.forward_ms, total_ms, stats.ane_layers,
               stats.ane_kernel_evaluations, stats.ane_eval_ms, stats.ane_pack_ms,
               stats.ane_unpack_ms, stats.cpu_aux_ms, stats.embedding_lookup_ms,
               stats.final_norm_pool_ms, stats.forward_ms - accounted, peak_rss_mb(),
               media_plan.truncated ? "true" : "false", media_plan.original_tokens, s.info.context_length,
               media_plan.text_tokens_dropped, media_plan.media_blocks);
  return EmbedResultKind::kOk;
}

EmbedResultKind WemmEmbeddingEngine::embed_video_audio_request(const MultimodalRequest &request,
                                                               std::size_t requested_dimension,
                                                               EmbeddingVector *out,
                                                               std::string *error) const {
  Impl &s = *impl_;
  if (!s.info.vision_available) {
    if (error) {
      *error = "video input is not available: this WeMM model directory has no vision weights "
               "(model.visual.* tensors); use_audio_in_video=true requires both vision and audio towers";
    }
    return EmbedResultKind::kNotImplemented;
  }
  if (!s.info.audio_available) {
    if (error) {
      *error = "video audio track input is not available: this WeMM model directory has no audio tower weights "
               "(model.audio.* tensors); use_audio_in_video=true requires both vision and audio towers; other modalities remain available";
    }
    return EmbedResultKind::kNotImplemented;
  }
  if (out == nullptr) {
    if (error) *error = "null video-audio embedding output";
    return EmbedResultKind::kInternalError;
  }
  if (!s.ensure_vision_loaded(error) || !s.ensure_audio_loaded(error)) {
    return EmbedResultKind::kInternalError;
  }
  const std::shared_ptr<const WemmVisionTower> vision_tower = s.vision_tower();
  const std::shared_ptr<const WemmAudioTower> audio_tower = s.audio_tower();
  if (!vision_tower || !audio_tower) {
    if (error) *error = "WeMM media tower is not loaded";
    return EmbedResultKind::kInternalError;
  }
  const double request_start = now_ms();

  std::string before, after, prompt_error;
  if (!wemm_split_canonical_video_audio_prompt(request.text, &before, &after, &prompt_error)) {
    if (error) *error = prompt_error;
    return EmbedResultKind::kRejected;
  }

  const double decode_start = now_ms();
  WemmDecodedVideoAudio decoded;
  std::string decode_error;
  const auto &audio_geom = audio_tower->geometry();
  if (!decode_wemm_video_audio_source(request.video, s.model->config().max_frames,
                                      kWemmJointVideoAudioMaxSeconds, audio_geom.second_per_window,
                                      audio_geom.tokens_per_chunk(), &decoded, &decode_error)) {
    if (error) *error = "video input rejected for use_audio_in_video=true: " + decode_error;
    return EmbedResultKind::kRejected;
  }
  const double decode_ms = now_ms() - decode_start;
  if (decoded.frames.empty() || decoded.frame_timestamps.size() != decoded.frames.size() ||
      decoded.frame_indices.size() != decoded.frames.size()) {
    if (error) *error = "joint video-audio decoder returned an inconsistent sampled frame list";
    return EmbedResultKind::kInternalError;
  }

  const double preprocess_start = now_ms();
  WemmVideoPreprocessInfo prepared;
  std::string preprocess_error;
  if (!prepare_wemm_joint_video_inputs(decoded.frames, decoded.plan.max_pixels, decoded.plan.total_pixels,
                                       &prepared, &preprocess_error)) {
    if (error) *error = "video input rejected: " + preprocess_error;
    return EmbedResultKind::kRejected;
  }
  const double preprocess_ms = now_ms() - preprocess_start;
  std::vector<double> token_timestamps;
  std::string timestamp_error;
  if (!wemm_video_token_timestamps(decoded.frame_timestamps, prepared.grid_t, &token_timestamps,
                                   &timestamp_error)) {
    if (error) *error = "video input rejected: " + timestamp_error;
    return EmbedResultKind::kRejected;
  }

  const double features_start = now_ms();
  DecodedAudio audio_source;
  audio_source.samples = std::move(decoded.audio_samples);
  audio_source.source_kind = "video-audio-track";
  WemmAudioFeatures features;
  std::string feature_error;
  if (!prepare_wemm_audio_features(audio_source, audio_geom.num_mel_bins, audio_geom.second_per_window,
                                   &features, &feature_error)) {
    if (error) *error = "video audio track rejected: " + feature_error;
    return EmbedResultKind::kRejected;
  }
  const double features_ms = now_ms() - features_start;
  if (features.audio_tokens != decoded.plan.audio_tokens || features.chunks != decoded.plan.audio_chunks) {
    if (error) *error = "joint video-audio audio budget and extracted feature chunks are inconsistent";
    return EmbedResultKind::kInternalError;
  }
  std::vector<int> audio_group_tokens;
  std::string group_error;
  // Official path video_audio (ReadVideoAudio) uses the regular
  // split_into_groups_3vl allocation across temporal blocks.
  const bool grouped = wemm_joint_audio_group_tokens(features.audio_tokens, prepared.grid_t,
                                                     decoded.plan.fps, audio_geom.second_per_window,
                                                     &audio_group_tokens, &group_error);
  if (!grouped) {
    if (error) *error = "WeMM joint audio grouping failed: " + group_error;
    return EmbedResultKind::kInternalError;
  }

  const double tokenize_start = now_ms();
  const std::string rendered = wemm_render_video_audio_prompt(before, after, prepared.grid_t,
                                                               prepared.grid_h, prepared.grid_w,
                                                               token_timestamps, audio_group_tokens);
  std::vector<int> token_ids;
  std::string tokenize_error;
  if (!s.tokenizer.encode_rendered_prompt(rendered, &token_ids, &tokenize_error)) {
    if (error) *error = "WeMM joint video-audio tokenization failed: " + tokenize_error;
    return EmbedResultKind::kInternalError;
  }
  if (token_ids.empty() || token_ids.back() != s.info.embedding_token_id) {
    if (error) {
      *error = "native WeMM joint video-audio template did not end with <embedding> token id " +
               std::to_string(s.info.embedding_token_id);
    }
    return EmbedResultKind::kInternalError;
  }
  WemmMediaRunPlan media_plan;
  {
    const EmbedResultKind planned = plan_wemm_multimodal_locked(s.info, "joint video-audio", &token_ids,
                                                               &media_plan, request_start, error);
    if (planned != EmbedResultKind::kOk) return planned;
  }
  const int token_count = static_cast<int>(media_plan.evaluated_tokens);
  std::vector<int> pos_t, pos_h, pos_w;
  std::string position_error;
  if (!wemm_build_video_audio_position_ids(token_ids, prepared.grid_t, prepared.grid_h, prepared.grid_w,
                                            audio_group_tokens, &pos_t, &pos_h, &pos_w,
                                            &position_error)) {
    if (error) *error = "native WeMM joint video-audio template positions failed: " + position_error;
    return EmbedResultKind::kInternalError;
  }
  const double tokenize_ms = now_ms() - tokenize_start;

  const double vision_start = now_ms();
  WemmVisionStats vision_stats;
  std::vector<float> video_embeddings;
  std::string vision_error;
  if (!vision_tower->project(prepared, &video_embeddings, &vision_stats, &vision_error)) {
    if (error) *error = "WeMM vision tower failed: " + vision_error;
    return EmbedResultKind::kInternalError;
  }
  if (video_embeddings.size() != static_cast<std::size_t>(prepared.merged_tokens) * s.info.output_dimension) {
    if (error) *error = "WeMM vision tower returned an inconsistent projected video embedding count";
    return EmbedResultKind::kInternalError;
  }
  vision_stats.preprocess_ms = preprocess_ms;
  vision_stats.total_ms = preprocess_ms + vision_stats.forward_ms;
  const double vision_ms = now_ms() - vision_start;

  const double audio_start = now_ms();
  WemmAudioStats audio_stats;
  std::vector<float> audio_embeddings;
  std::string audio_error;
  if (!audio_tower->project(features, &audio_embeddings, &audio_stats, &audio_error)) {
    if (error) *error = "WeMM audio tower failed: " + audio_error;
    return EmbedResultKind::kInternalError;
  }
  if (audio_embeddings.size() != static_cast<std::size_t>(features.audio_tokens) * s.info.output_dimension) {
    if (error) *error = "WeMM audio tower returned an inconsistent projected audio embedding count";
    return EmbedResultKind::kInternalError;
  }
  audio_stats.preprocess_ms = features_ms;
  audio_stats.total_ms = features_ms + audio_stats.forward_ms;
  const double audio_ms = now_ms() - audio_start;

  WemmSequenceInput sequence;
  sequence.input_ids = token_ids;
  sequence.position_t = std::move(pos_t);
  sequence.position_h = std::move(pos_h);
  sequence.position_w = std::move(pos_w);
  sequence.video_token_id = kWemmVideoTokenId;
  sequence.video_embeddings = std::move(video_embeddings);
  sequence.audio_token_id = kWemmAudioTokenId;
  sequence.audio_embeddings = std::move(audio_embeddings);
  WemmRequestStats stats;
  std::vector<float> values;
  try {
    s.model->forward_sequence(sequence, &values, &stats, static_cast<int>(requested_dimension));
  } catch (const std::exception &e) {
    if (error) *error = std::string("WeMM ANE joint video-audio forward failed: ") + e.what();
    std::fprintf(stderr, "%s: wemm video audio request error: %s\n", kProgramName, e.what());
    return EmbedResultKind::kInternalError;
  }
  if (values.size() != requested_dimension) {
    if (error) *error = "WeMM forward returned a wrong-sized or non-finite embedding";
    return EmbedResultKind::kInternalError;
  }
  for (const float value : values) {
    if (!std::isfinite(value)) {
      if (error) *error = "WeMM forward returned a non-finite embedding";
      return EmbedResultKind::kInternalError;
    }
  }
  out->values = std::move(values);
  out->token_count = media_plan.evaluated_tokens;
  out->original_token_count = media_plan.original_tokens;
  out->truncated = media_plan.truncated;
  out->function_name = s.metadata.function_name;
  out->bucket_tokens = static_cast<std::size_t>(kWemmShortBucketTokens);
  out->chunk_count = stats.sequence_chunks > 0 ? static_cast<std::size_t>(stats.sequence_chunks)
                                               : media_plan.chunks;
  const double total_ms = now_ms() - request_start;

  auto join_ints = [](const std::vector<int> &items) {
    std::string text;
    for (std::size_t i = 0; i < items.size(); ++i) {
      if (i > 0) text += ",";
      text += std::to_string(items[i]);
    }
    return text;
  };
  auto join_doubles = [](const std::vector<double> &items, const char *format) {
    std::string text;
    for (std::size_t i = 0; i < items.size(); ++i) {
      if (i > 0) text += ",";
      char buffer[64];
      std::snprintf(buffer, sizeof(buffer), format, items[i]);
      text += buffer;
    }
    return text;
  };
  std::string rendered_timestamps_text;
  for (std::size_t pos = 0; pos < rendered.size();) {
    if (rendered[pos] == '<') {
      const std::size_t seconds = rendered.find(" seconds>", pos + 1);
      if (seconds != std::string::npos && seconds > pos + 1) {
        const std::string inner = rendered.substr(pos + 1, seconds - pos - 1);
        bool numeric = !inner.empty();
        for (const char ch : inner) {
          if (!((ch >= '0' && ch <= '9') || ch == '.')) { numeric = false; break; }
        }
        if (numeric) {
          if (!rendered_timestamps_text.empty()) rendered_timestamps_text += ",";
          rendered_timestamps_text += inner;
          pos = seconds + 9;
          continue;
        }
      }
    }
    ++pos;
  }
  const double vision_forward_ms = vision_stats.patch_embed_ms + vision_stats.position_embed_ms +
                                   vision_stats.blocks_ms + vision_stats.merger_ms;
  const double audio_forward_ms = audio_stats.conv_ms + audio_stats.whisper_ms +
                                  audio_stats.qformer_ms + audio_stats.project_ms;

  std::fprintf(stderr,
               "%s: wemm video audio ok: toggle=use_audio_in_video=true device=cpu profile=cpu-fp32 "
               "compute=accelerate-cblas-sgemm+scalar-fp32 vision_device=cpu audio_device=cpu "
               "source_frames=%d source_fps=%.6f duration_s=%.4f window_start_s=%.6f window_end_s=%.6f "
               "torch_fps=%.9f sampled_frames=%d padded_frames=%d grid=%dx%dx%d original=%dx%d resized=%dx%d "
               "patches=%d merged_tokens=%d frame_indices=[%s] frame_timestamps=[%s] token_timestamps=[%s] "
               "rendered_timestamps=[%s] audio_samples=%d audio_chunks=%d audio_tokens=%d audio_group_tokens=[%s] "
               "vision_blocks=%d audio_whisper_layers=%d audio_qformer_layers=%d "
               "decode_ms=%.3f preprocess_ms=%.3f features_ms=%.3f vision_forward_ms=%.3f audio_forward_ms=%.3f "
               "vision_total_ms=%.3f audio_total_ms=%.3f\n",
               kProgramName, decoded.source_total_frames, decoded.source_fps, decoded.source_duration_seconds,
               decoded.plan.start_seconds, decoded.plan.end_seconds, decoded.plan.fps,
               static_cast<int>(decoded.frame_indices.size()), prepared.padded_frames,
               prepared.grid_t, prepared.grid_h, prepared.grid_w, prepared.original_width,
               prepared.original_height, prepared.resized_width, prepared.resized_height, prepared.patches,
               prepared.merged_tokens, join_ints(decoded.frame_indices).c_str(),
               join_doubles(decoded.frame_timestamps, "%.6f").c_str(),
               join_doubles(token_timestamps, "%.6f").c_str(), rendered_timestamps_text.c_str(),
               static_cast<int>(audio_source.samples.size()), features.chunks, features.audio_tokens,
               join_ints(audio_group_tokens).c_str(),
               vision_stats.blocks, audio_stats.whisper_layers, audio_stats.qformer_layers, decode_ms,
               preprocess_ms, features_ms, vision_forward_ms, audio_forward_ms, vision_stats.total_ms,
               audio_stats.total_ms);
  const double accounted = stats.ane_eval_ms + stats.ane_pack_ms + stats.ane_unpack_ms +
                           stats.cpu_aux_ms + stats.embedding_lookup_ms +
                           stats.final_norm_pool_ms;
  std::fprintf(stderr,
               "%s: wemm video audio request ok: toggle=use_audio_in_video=true tokens=%d chunks=%d "
               "video_tokens=%d audio_tokens=%d audio_groups=%d dim=%d text_trunk_device=privateANE+CPU "
               "text_profile=%s vision_device=cpu vision_profile=cpu-fp32 audio_device=cpu "
               "audio_profile=cpu-fp32 tokenize_ms=%.3f decode_ms=%.3f preprocess_ms=%.3f features_ms=%.3f "
               "vision_ms=%.3f audio_ms=%.3f ane_forward_ms=%.3f total_ms=%.3f ane_layers=%d "
               "ane_kernels=%d ane_eval_ms=%.3f ane_pack_ms=%.3f ane_unpack_ms=%.3f cpu_aux_ms=%.3f "
               "embedding_lookup_ms=%.3f final_norm_pool_ms=%.3f other_ms=%.3f peak_rss_mb=%.1f "
               "truncated=%s original_tokens=%zu context_limit=%zu text_tokens_dropped=%zu media_blocks=%zu\n",
               kProgramName, token_count, stats.sequence_chunks, stats.video_tokens, stats.audio_tokens,
               static_cast<int>(audio_group_tokens.size()), static_cast<int>(requested_dimension),
               s.info.effective_profile.c_str(), tokenize_ms, decode_ms, preprocess_ms, features_ms,
               vision_ms, audio_ms, stats.forward_ms, total_ms, stats.ane_layers,
               stats.ane_kernel_evaluations, stats.ane_eval_ms, stats.ane_pack_ms, stats.ane_unpack_ms,
               stats.cpu_aux_ms, stats.embedding_lookup_ms, stats.final_norm_pool_ms,
               stats.forward_ms - accounted, peak_rss_mb(),
               media_plan.truncated ? "true" : "false", media_plan.original_tokens, s.info.context_length,
               media_plan.text_tokens_dropped, media_plan.media_blocks);
  return EmbedResultKind::kOk;
}

}  // namespace ghostane
