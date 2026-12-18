#pragma once

namespace ghostane {

// Installs SIGINT/SIGTERM handlers that only record the request; the server
// loop observes it and shuts down, releasing its listening socket.
void install_shutdown_handlers();

bool shutdown_requested();

}  // namespace ghostane
