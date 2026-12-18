#include <cstdio>
#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "cli.h"
#include "health.h"
#include "http_server.h"
#include "readiness.h"
#include "self_check.h"
#include "signals.h"
#include "tokenizer.h"
#include "tokenizer_http.h"
#include "wemm_chunk_check.h"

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

  // T02 loads only the tokenizer from GGUF metadata. No inference model is
  // loaded yet, so the readiness gate stays at not_loaded and /health keeps
  // answering 503: tokenizer availability never synthesizes inference
  // readiness for the real service.
  std::shared_ptr<const ghostane::GemmaTokenizer> tokenizer;
  if (!parsed.options.model.empty()) {
    std::string error;
    tokenizer = ghostane::GemmaTokenizer::load_from_gguf(parsed.options.model, &error);
    if (!tokenizer) {
      std::fprintf(stderr, "%s: failed to load tokenizer from '%s': %s\n", ghostane::kProgramName,
                   parsed.options.model.c_str(), error.c_str());
      return 1;
    }
    std::fprintf(stderr, "%s: tokenizer loaded from '%s' (gemma4, vocab=%zu, merges=%zu, added=%zu)\n",
                 ghostane::kProgramName, parsed.options.model.c_str(), tokenizer->vocabulary_size(),
                 tokenizer->merge_count(), tokenizer->added_token_count());
  }

  ghostane::install_shutdown_handlers();
  ghostane::ReadinessGate readiness;

  ghostane::HttpServer server(
      parsed.options.host, parsed.options.port,
      [&readiness, &tokenizer](const ghostane::HttpRequest &request) -> ghostane::HttpResponse {
        if (request.path() == "/health") {
          if (request.method != "GET" && request.method != "HEAD") {
            return {405, "application/json", R"({"error":"method not allowed"})"};
          }
          const ghostane::HealthPayload payload = ghostane::make_health_payload(readiness.state());
          return {payload.http_status, "application/json", payload.body};
        }
        if (auto response = ghostane::handle_tokenizer_request(request, tokenizer.get())) {
          return *response;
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
               "%s listening on http://%s:%u (%s; inference model not loaded; /health returns 503)\n",
               ghostane::kProgramName, server.host().c_str(), static_cast<unsigned>(server.port()),
               tokenizer ? "tokenizer loaded" : "tokenizer not loaded");

  try {
    server.serve([] { return ghostane::shutdown_requested(); });
  } catch (const std::exception &error) {
    std::fprintf(stderr, "%s: %s\n", ghostane::kProgramName, error.what());
    return 1;
  }
  return 0;
}
