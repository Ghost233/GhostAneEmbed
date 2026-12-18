#include "signals.h"

#include <csignal>

namespace ghostane {
namespace {

volatile std::sig_atomic_t g_shutdown_requested = 0;

extern "C" void handle_shutdown_signal(int) { g_shutdown_requested = 1; }

}  // namespace

void install_shutdown_handlers() {
  struct sigaction action {};
  action.sa_handler = handle_shutdown_signal;
  sigemptyset(&action.sa_mask);
  action.sa_flags = 0;  // No SA_RESTART: poll() must return EINTR.
  ::sigaction(SIGINT, &action, nullptr);
  ::sigaction(SIGTERM, &action, nullptr);
}

bool shutdown_requested() { return g_shutdown_requested != 0; }

}  // namespace ghostane
