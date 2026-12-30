#pragma once

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

#include "ane_quant.h"
#include "pooling.h"

namespace ghostane {

constexpr const char *kProgramName = "ghost-ane-embed";
constexpr const char *kDefaultHost = "127.0.0.1";
constexpr std::uint16_t kDefaultPort = 8080;
// Per-connection HTTP request-read and response-write timeout (-to/--timeout).
constexpr int kDefaultTimeoutSeconds = 600;
constexpr int kMinTimeoutSeconds = 1;
constexpr int kMaxTimeoutSeconds = 86400;
// Serving context size (-c/--ctx-size). 0 selects the model default. The CLI
// accepts up to the largest supported model maximum (WeMM 32768 tokens); each
// model then enforces its own real maximum at load (WeMM config max_tokens,
// EmbeddingGemma 2 package bucket maximum 8192).
constexpr int kMaxContextTokens = 32768;
// HTTP dispatch worker lanes (-np/--parallel).
constexpr int kDefaultParallelism = 1;
constexpr int kMinParallelism = 1;
constexpr int kMaxParallelism = 64;

struct CliOptions {
  std::string host = kDefaultHost;
  std::uint16_t port = kDefaultPort;
  int timeout_seconds = kDefaultTimeoutSeconds;  // -to/--timeout <seconds> (1-86400)
  bool timeout_explicit = false;                // true when -to/--timeout was supplied
  int parallelism = kDefaultParallelism;         // -np/--parallel <n> (1-64)
  bool parallel_explicit = false;                // true when -np/--parallel was supplied
  // Path passed via -m/--model: GGUF tokenizer file, Core ML model directory in serving mode,
  // or official model directory with --self-check.
  std::string model;
  bool embeddings_flag = false;   // --embedding / --embeddings (llama-server compatibility)
  bool metrics = false;           // --metrics (enable Prometheus GET /metrics; default disabled)
  // T39a/T54d --preload-all: serving only. Default false keeps modality towers lazy;
  // true compiles/loads all available media towers before readiness. Both model
  // families (EmbeddingGemma 2 Core ML and WeMM private ANE) honor it.
  // --preload-modalities is accepted as a compatibility alias.
  bool preload_all = false;
  bool preload_all_explicit = false;
  // T39b --idle-unload-seconds: serving only. Default 0 disables automatic
  // release of idle EmbeddingGemma 2 media towers; positive integer seconds
  // enables the idle timer. off/disabled/none/0 are explicit disable spellings.
  // --modality-idle-timeout is accepted as a compatibility alias.
  int modality_idle_timeout_seconds = 0;
  bool modality_idle_timeout_explicit = false;
  std::string cache_dir;          // --cache-dir <dir> (compiled Core ML cache root)
  std::string mmproj;             // -mm/--mmproj <path> (explicit Gemma vision Core ML package)
  // T54b: explicit WeMM GGUF audio projection resource (wemm_audio). Alone it
  // is equivalent to -mm <audio.gguf>; combined with -mm <vision.gguf> it
  // mounts both vision and audio towers on one WeMM GGUF text pack.
  std::string audio_mmproj;       // --audio-mmproj <path> (WeMM GGUF audio resource)
  // T04 -a/--alias <name>: instance-scoped external model id (serving only).
  // Empty means the instance exposes its canonical underlying model id.
  std::string alias;
  std::vector<std::string> api_keys;  // --api-key <key> (repeatable; never logged)
  std::string api_key_file;       // --api-key-file <path> (line-separated keys, loaded by main)
  bool self_check = false;        // --self-check
  bool ane_segment = false;       // --ane-segment (with --self-check)
  bool pack_only = false;         // --pack-only (T13b offline preparation; no listener)
  bool coreai_cache = false;      // --coreai-cache status|prepare|rebuild|clear
  std::string coreai_cache_action;
  std::string reference_dir;      // --reference-dir <dir> (optional)
  std::string self_check_output;  // --self-check-output <path> (optional)
  int chunk_size = 0;             // --chunk-size <tokens> (optional, --self-check only)
  std::string chunk_state_check;  // --chunk-state-check <cases.json> (long-sequence mode)
  std::vector<int> chunk_sizes;   // --chunk-sizes <n[,n...]> (long-sequence schedules)
  std::string chunk_reference_dir;  // --chunk-reference-dir <dir> (optional official vectors)
  AneQuantMode ane_quant = AneQuantMode::kOriginal;  // --ane-quant <mode> (serving)
  bool ane_quant_explicit = false;   // true when --ane-quant was supplied
  std::string ane_quant_records;     // --ane-quant-records <path> (serving; consulted by auto)
  bool ane_quant_records_explicit = false;  // true when --ane-quant-records was supplied
  std::size_t ctx_size = 0;       // -c/--ctx-size <tokens>; 0 = model default
  bool ctx_size_explicit = false; // true when -c/--ctx-size was supplied
  bool allow_truncate = false;    // --allow-truncate (serving mode)
  // T05b: --pooling <mode> (serving). Explicit values are checked against the
  // loaded model's real native pooling strategy before preparation/listening;
  // omitting the option always selects the native strategy.
  PoolingMode pooling = PoolingMode::kMean;
  bool pooling_explicit = false;     // true when --pooling was supplied
  bool show_help = false;
  bool show_version = false;
};

struct CliParseResult {
  CliOptions options;
  std::string error;
  // Process exit code for a usage/option error: 2 = malformed CLI usage,
  // 1 = known but unimplemented --ane-quant mode.
  int error_exit_code = 2;
  bool ok() const { return error.empty(); }
};

// Parses arguments without the program name.
CliParseResult parse_cli(const std::vector<std::string> &args);

std::string help_text();
std::string version_text();

}  // namespace ghostane
