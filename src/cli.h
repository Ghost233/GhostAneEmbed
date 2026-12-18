#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace ghostane {

constexpr const char *kProgramName = "ghost-ane-embed";
constexpr const char *kDefaultHost = "127.0.0.1";
constexpr std::uint16_t kDefaultPort = 8080;

struct CliOptions {
  std::string host = kDefaultHost;
  std::uint16_t port = kDefaultPort;
  // Path passed via -m/--model: GGUF tokenizer file, Core ML model directory in serving mode,
  // or official model directory with --self-check.
  std::string model;
  bool embeddings_flag = false;   // --embedding / --embeddings (llama-server compatibility)
  std::string cache_dir;          // --cache-dir <dir> (compiled Core ML cache root)
  bool self_check = false;        // --self-check
  std::string reference_dir;      // --reference-dir <dir> (optional)
  std::string self_check_output;  // --self-check-output <path> (optional)
  bool show_help = false;
  bool show_version = false;
};

struct CliParseResult {
  CliOptions options;
  std::string error;
  bool ok() const { return error.empty(); }
};

// Parses arguments without the program name.
CliParseResult parse_cli(const std::vector<std::string> &args);

std::string help_text();
std::string version_text();

}  // namespace ghostane
