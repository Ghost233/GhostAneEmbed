// Test-only harness for the readiness probe.
//
// It runs the same HTTP/health plumbing as the real service but with a
// scripted readiness source (SIGUSR1), so tests can observe the 503 -> 200
// transition. It is built only for tests and never installed; the real
// service never uses it, and it never stands in for the real service in
// acceptance checks.

#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

#include "health.h"
#include "http_server.h"
#include "readiness.h"
#include "signals.h"

namespace {

volatile std::sig_atomic_t g_ready_requested = 0;

extern "C" void request_ready(int) { g_ready_requested = 1; }

void install_ready_signal() {
  struct sigaction action {};
  action.sa_handler = request_ready;
  sigemptyset(&action.sa_mask);
  action.sa_flags = 0;
  ::sigaction(SIGUSR1, &action, nullptr);
}

}  // namespace

int main(int argc, char **argv) {
  std::string host = "127.0.0.1";
  std::uint16_t port = 0;
  bool ready_on_signal = false;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--host" && index + 1 < argc) {
      host = argv[++index];
    } else if (argument == "--port" && index + 1 < argc) {
      port = static_cast<std::uint16_t>(std::atoi(argv[++index]));
    } else if (argument == "--ready-on-signal") {
      ready_on_signal = true;
    } else {
      std::fprintf(stderr, "health_fixture: unknown argument '%s'\n", argument.c_str());
      return 2;
    }
  }
  if (port == 0) {
    std::fprintf(stderr, "health_fixture: --port is required\n");
    return 2;
  }
  if (ready_on_signal) install_ready_signal();

  ghostane::install_shutdown_handlers();
  ghostane::ReadinessGate readiness;

  ghostane::HttpServer server(
      host, port,
      [&readiness](const ghostane::HttpRequest &request) -> ghostane::HttpResponse {
        if (request.path() != "/health") {
          return {404, "application/json", R"({"error":"not found"})"};
        }
        // The signal handler only sets a flag; the state machine runs here.
        if (g_ready_requested != 0 && !readiness.is_ready()) {
          readiness.transition_to(ghostane::ReadinessState::kLoading);
          readiness.transition_to(ghostane::ReadinessState::kReady);
        }
        const ghostane::HealthPayload payload = ghostane::make_health_payload(readiness.state());
        return {payload.http_status, "application/json", payload.body};
      });

  try {
    server.listen();
  } catch (const std::exception &error) {
    std::fprintf(stderr, "health_fixture: %s\n", error.what());
    return 1;
  }
  std::fprintf(stderr, "health_fixture (test harness) listening on http://%s:%u\n",
               server.host().c_str(), static_cast<unsigned>(server.port()));

  try {
    server.serve([] { return ghostane::shutdown_requested(); });
  } catch (const std::exception &error) {
    std::fprintf(stderr, "health_fixture: %s\n", error.what());
    return 1;
  }
  return 0;
}
