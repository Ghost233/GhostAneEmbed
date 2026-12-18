#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "cli.h"
#include "health.h"
#include "http_server.h"
#include "readiness.h"
#include "self_check.h"
#include "signals.h"

int main(int argc, char **argv) {
  const std::vector<std::string> args(argv + 1, argv + argc);
  const ghostane::CliParseResult parsed = ghostane::parse_cli(args);
  if (!parsed.ok()) {
    std::fprintf(stderr, "%s: %s\n", ghostane::kProgramName, parsed.error.c_str());
    std::fprintf(stderr, "Try '%s --help' for more information.\n", ghostane::kProgramName);
    return 2;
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
    return ghostane::run_self_check(options);
  }

  ghostane::install_shutdown_handlers();

  // T01 brings up the service shell only. No model loader exists yet, so the
  // gate stays at not_loaded and /health must keep answering 503: readiness is
  // never synthesized for the real service.
  ghostane::ReadinessGate readiness;

  ghostane::HttpServer server(
      parsed.options.host, parsed.options.port,
      [&readiness](const ghostane::HttpRequest &request) -> ghostane::HttpResponse {
        if (request.path() == "/health") {
          const ghostane::HealthPayload payload = ghostane::make_health_payload(readiness.state());
          return {payload.http_status, "application/json", payload.body};
        }
        return {404, "application/json", R"({"error":"not found"})"};
      });

  try {
    server.listen();
  } catch (const std::exception &error) {
    std::fprintf(stderr, "%s: %s\n", ghostane::kProgramName, error.what());
    return 1;
  }

  std::fprintf(stderr,
               "%s listening on http://%s:%u (model not loaded; /health returns 503)\n",
               ghostane::kProgramName, server.host().c_str(),
               static_cast<unsigned>(server.port()));

  try {
    server.serve([] { return ghostane::shutdown_requested(); });
  } catch (const std::exception &error) {
    std::fprintf(stderr, "%s: %s\n", ghostane::kProgramName, error.what());
    return 1;
  }
  return 0;
}
