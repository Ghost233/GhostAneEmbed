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
    } else if (argument == "--self-check") {
      result.options.self_check = true;
    } else if (argument == "--host" || argument == "--port" || argument == "-m" || argument == "--model" ||
               argument == "--reference-dir" || argument == "--self-check-output") {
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
      } else if (argument == "-m" || argument == "--model") {
        result.options.model = value;
      } else if (argument == "--reference-dir") {
        result.options.reference_dir = value;
      } else if (argument == "--self-check-output") {
        result.options.self_check_output = value;
      }
    } else if (!argument.empty() && argument[0] == '-') {
      result.error = "unknown option '" + argument + "'";
      return result;
    } else {
      result.error = "unexpected argument '" + argument + "'";
      return result;
    }
  }
  if (result.options.show_help || result.options.show_version) return result;
  if (result.options.self_check) {
    if (result.options.model.empty()) {
      result.error = "option '--self-check' requires '-m' / '--model <model-dir>'";
      return result;
    }
  } else {
    if (!result.options.reference_dir.empty()) {
      result.error = "option '--reference-dir' is only valid with '--self-check'";
      return result;
    }
    if (!result.options.self_check_output.empty()) {
      result.error = "option '--self-check-output' is only valid with '--self-check'";
      return result;
    }
    if (!result.options.model.empty()) {
      result.error = "serving a loaded model is not available in this build; use '--self-check' to validate a model offline";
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
         "  -m, --model <dir>          Model directory (read-only weight source)\n"
         "      --self-check           Run offline golden-vector self-check and exit\n"
         "      --reference-dir <dir>  Golden reference directory (default: repo tools/wemm_reference/references)\n"
         "      --self-check-output <path>  Write the JSON self-check report to <path> (default: stdout)\n"
         "      --host <addr>          Listen address (default: 127.0.0.1)\n"
         "      --port <port>          Listen port (default: 8080)\n"
         "  -h, --help                 Show this help and exit\n"
         "      --version              Show version and exit\n"
         "\n"
         "Self-check semantics (shared with offline T12 self-checks):\n"
         "  Runs <model-dir> through the CPU FP32 reference path (GDN FP32 recurrence,\n"
         "  full attention, last <embedding> token, bf16_prefix MRL pooling) and\n"
         "  validates tokenization, layered checkpoints and final vectors against the\n"
         "  golden reference set. It exits without listening on any port.\n"
         "  Exit codes: 0 = reference check passed; 1 = validation failed;\n"
         "  2 = usage, missing input or malformed config/reference.\n"
         "  The report keeps results:[{case,dimension,embedding}] for\n"
         "  wemm_reference compare and states device=cpu, profile=cpu-fp32-reference,\n"
         "  ane_used=false, formal_ane_success=false. CPU reference path only: passing\n"
         "  is not a formal ANE acceleration result.\n"
         "\n"
         "Endpoints (serving mode):\n"
         "  GET /health         Readiness probe: 200 {\"status\":\"ok\"} once the model is\n"
         "                      loaded, 503 while it is not loaded or still loading\n";
}

std::string version_text() { return std::string(kProgramName) + " " + GHOSTANE_VERSION; }

}  // namespace ghostane
