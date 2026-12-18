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
    } else if (argument == "--host" || argument == "--port") {
      if (index + 1 >= args.size() || args[index + 1].empty()) {
        result.error = "option '" + argument + "' requires a value";
        return result;
      }
      const std::string &value = args[++index];
      if (argument == "--host") {
        result.options.host = value;
      } else if (!parse_port(value, &result.options.port)) {
        result.error = "invalid value for '--port': '" + value + "' (expected 1-65535)";
        return result;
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
         "      --host <addr>   Listen address (default: 127.0.0.1)\n"
         "      --port <port>   Listen port (default: 8080)\n"
         "  -h, --help          Show this help and exit\n"
         "      --version       Show version and exit\n"
         "\n"
         "Endpoints:\n"
         "  GET /health         Readiness probe: 200 {\"status\":\"ok\"} once the model is\n"
         "                      loaded, 503 while it is not loaded or still loading\n";
}

std::string version_text() { return std::string(kProgramName) + " " + GHOSTANE_VERSION; }

}  // namespace ghostane
