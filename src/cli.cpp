#include "cli.h"

#include <charconv>
#include <system_error>

#ifndef GHOSTANE_VERSION
#define GHOSTANE_VERSION "0.0.0"
#endif

namespace ghostane {
namespace {

bool parse_port(const std::string &value, std::uint16_t *port) {
  unsigned parsed = 0;
  const char *const begin = value.data();
  const char *const end = begin + value.size();
  const auto [position, error] = std::from_chars(begin, end, parsed);
  if (error != std::errc() || position != end || parsed < 1 || parsed > 65535) return false;
  *port = static_cast<std::uint16_t>(parsed);
  return true;
}

}  // namespace

CliParseResult parse_cli(const std::vector<std::string> &args) {
  CliParseResult result;
  for (std::size_t index = 0; index < args.size(); ++index) {
    const std::string &argument = args[index];
    if (argument == "-h" || argument == "--help") {
      result.options.show_help = true;
    } else if (argument == "--version") {
      result.options.show_version = true;
    } else if (argument == "--host" || argument == "--port" || argument == "-m" || argument == "--model") {
      if (index + 1 >= args.size() || args[index + 1].empty()) {
        result.error = "option '" + argument + "' requires a value";
        return result;
      }
      const std::string &value = args[++index];
      if (argument == "--host") {
        result.options.host = value;
      } else if (argument == "--port") {
        if (!parse_port(value, &result.options.port)) {
          result.error = "invalid value for '--port': '" + value + "' (expected 1-65535)";
          return result;
        }
      } else {
        if (!result.options.model.empty()) {
          result.error = "option '" + argument + "' cannot be given more than once";
          return result;
        }
        result.options.model = value;
      }
    } else if (!argument.empty() && argument[0] == '-') {
      result.error = "unknown option '" + argument + "'";
      return result;
    } else {
      result.error = "unexpected argument '" + argument + "'";
      return result;
    }
  }
  return result;
}

std::string help_text() {
  return std::string(kProgramName) + " " + GHOSTANE_VERSION +
         " - ANE-first native multimodal embedding service\n"
         "\n"
         "Usage: " + kProgramName + " [options]\n"
         "\n"
         "Options:\n"
         "  -m, --model <path>  Load the tokenizer embedded in a GGUF model file (read-only).\n"
         "                      Currently supports EmbeddingGemma 2 GGUF files with\n"
         "                      tokenizer.ggml.model=gemma4. Inference is not implemented yet,\n"
         "                      so /health stays 503 not_loaded even after -m is loaded.\n"
         "      --host <addr>   Listen address (default: 127.0.0.1)\n"
         "      --port <port>   Listen port (default: 8080)\n"
         "  -h, --help          Show this help and exit\n"
         "      --version       Show version and exit\n"
         "\n"
         "Endpoints:\n"
         "  GET  /health        Readiness probe: 200 {\"status\":\"ok\"} once the model is\n"
         "                      loaded, 503 while it is not loaded or still loading\n"
         "  POST /tokenize      {\"content\": \"text\", \"add_special\": true, \"parse_special\": true,\n"
         "                       \"with_pieces\": false} -> {\"tokens\": [ids]}\n"
         "                      Defaults match the official EmbeddingGemma 2 tokenizer:\n"
         "                      add_special=true adds <bos>/<eos>, parse_special=true\n"
         "                      recognizes added tokens. with_pieces=true returns\n"
         "                      {\"id\", \"piece\"} objects with raw vocabulary pieces.\n"
         "                      Returns 503 when the service was started without -m.\n"
         "  POST /detokenize    {\"tokens\": [ids], \"skip_special_tokens\": true} -> {\"content\": \"text\"}\n"
         "                      skip_special_tokens defaults to true (official default),\n"
         "                      so a default round trip restores the original text.\n"
         "                      Returns 503 when the service was started without -m.\n"
         "\n"
         "Notes:\n"
         "  /tokenize add_special defaults to true, unlike llama-server (false), to match\n"
         "  the official EmbeddingGemma 2 tokenizer defaults. Pass add_special=false to\n"
         "  omit the automatic <bos>/<eos>.\n";
}

std::string version_text() { return std::string(kProgramName) + " " + GHOSTANE_VERSION; }

}  // namespace ghostane
