// Unit tests for T09b read/write timeouts and recovery.
//
// Two independent layers are exercised in-process: the CLI contract for
// -to/--timeout, and a real loopback HttpServer with a deterministic handler.
// Slow-read header, body and trickle clients must be closed by the server at
// the configured deadline; a slow writer that never reads a large response
// must be aborted at the write deadline without blocking the next request.
// The real ghost-ane-embed service is covered separately by
// http_timeout_blackbox_tests.

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "cli.h"
#include "http_server.h"

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool condition, const std::string &what) {
  ++g_checks;
  if (condition) {
    std::printf("ok   %s\n", what.c_str());
  } else {
    ++g_failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

using Clock = std::chrono::steady_clock;

long long elapsed_ms(Clock::time_point since) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - since).count();
}

bool has(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}

// ---------------------------------------------------------------------------
// CLI contract
// ---------------------------------------------------------------------------

void test_cli_timeout_option() {
  std::printf("\n[CLI -to/--timeout contract]\n");
  {
    const auto parsed = ghostane::parse_cli({});
    check(parsed.ok() && parsed.options.timeout_seconds == 600,
          "default timeout is 600 seconds");
  }
  {
    const auto parsed = ghostane::parse_cli({"-to", "1"});
    check(parsed.ok() && parsed.options.timeout_seconds == 1 && parsed.options.timeout_explicit,
          "-to 1 selects a one-second timeout");
  }
  {
    const auto parsed = ghostane::parse_cli({"--timeout", "30"});
    check(parsed.ok() && parsed.options.timeout_seconds == 30 && parsed.options.timeout_explicit,
          "--timeout 30 selects thirty seconds");
  }
  for (const char *value : {"1", "86400"}) {
    const auto parsed = ghostane::parse_cli({"--timeout", value});
    check(parsed.ok() && parsed.options.timeout_seconds == std::atoi(value),
          std::string("boundary timeout value is accepted: ") + value);
  }
  struct InvalidCase {
    const char *value;
    const char *label;
  };
  for (const InvalidCase &c : std::vector<InvalidCase>{
           {"0", "zero"}, {"-1", "negative"}, {"-600", "large negative"}, {"abc", "text"},
           {"1.5", "fractional"}, {"1s", "unit suffix"}, {"86401", "above range"},
           {"999999999999999999999", "overflow"}}) {
    const auto parsed = ghostane::parse_cli({"--timeout", c.value});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "--timeout") &&
              has(parsed.error, "1-86400"),
          std::string("invalid --timeout value is a usage error (exit 2): ") + c.label);
  }
  {
    const auto parsed = ghostane::parse_cli({"-to", "0"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "--timeout"),
          "-to 0 is rejected with exit code 2");
  }
  for (const std::vector<std::string> &args :
       std::vector<std::vector<std::string>>{{"--timeout"}, {"-to"}, {"--timeout", ""}, {"-to", ""}}) {
    const auto parsed = ghostane::parse_cli(args);
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "requires a value"),
          "missing timeout value is a usage error (exit 2): " + args[0]);
  }
  for (const std::vector<std::string> &args :
       std::vector<std::vector<std::string>>{{"-to", "1", "--timeout", "2"},
                                             {"--timeout", "1", "-to", "1"}}) {
    const auto parsed = ghostane::parse_cli(args);
    check(!parsed.ok() && parsed.error_exit_code == 2 &&
              has(parsed.error, "cannot be given more than once"),
          "duplicate timeout options are a usage error (exit 2)");
  }
  {
    const auto parsed = ghostane::parse_cli({"-to", "2", "--host", "127.0.0.1", "--port", "9000"});
    check(parsed.ok() && parsed.options.timeout_seconds == 2 && parsed.options.port == 9000,
          "timeout option composes with existing CLI options");
  }
  const std::string help = ghostane::help_text();
  check(has(help, "-to, --timeout <seconds>"), "--help documents -to/--timeout");
  check(has(help, "default: 600"), "--help documents the default timeout");
  check(has(help, "1-86400"), "--help documents the accepted timeout range");
  check(has(help, "exit 2") || has(help, "exit code 2"), "--help documents invalid timeout exit code 2");
}

// ---------------------------------------------------------------------------
// In-process loopback HTTP server
// ---------------------------------------------------------------------------

int raw_connect(std::uint16_t port, bool small_receive_buffer = false) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  const int one = 1;
  ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
  if (small_receive_buffer) {
    const int size = 1024;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &size, sizeof(size));
  }
  timeval timeout{5, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
    ::close(fd);
    return -1;
  }
  return fd;
}

bool send_text(int fd, const std::string &data) {
  std::size_t sent = 0;
  while (sent < data.size()) {
    const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, 0);
    if (n <= 0) return false;
    sent += static_cast<std::size_t>(n);
  }
  return true;
}

struct RawHttpResult {
  bool connected = false;
  int status = 0;
  std::string body;
  std::string raw;
  long long elapsed_ms = 0;
};

RawHttpResult raw_request(std::uint16_t port, const std::string &method, const std::string &path) {
  RawHttpResult result;
  const auto started = Clock::now();
  const int fd = raw_connect(port);
  if (fd < 0) return result;
  result.connected = true;
  send_text(fd, method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n");
  char buffer[8192];
  for (;;) {
    const ssize_t n = ::recv(fd, buffer, sizeof(buffer), 0);
    if (n <= 0) break;
    result.raw.append(buffer, static_cast<std::size_t>(n));
  }
  result.elapsed_ms = elapsed_ms(started);
  ::close(fd);
  const std::size_t header_end = result.raw.find("\r\n\r\n");
  if (header_end != std::string::npos) {
    const std::string header = result.raw.substr(0, header_end);
    const std::size_t space = header.find(' ');
    if (header.rfind("HTTP/1.", 0) == 0 && space != std::string::npos) {
      result.status = std::atoi(header.c_str() + space + 1);
    }
    result.body = result.raw.substr(header_end + 4);
  }
  return result;
}

struct CloseObservation {
  bool closed = false;
  bool received_data = false;
  long long elapsed_ms = 0;
  std::size_t bytes_received = 0;
};

CloseObservation wait_for_server_close(int fd, Clock::time_point started, int max_ms = 4000) {
  CloseObservation observation;
  char buffer[4096];
  for (;;) {
    const ssize_t n = ::recv(fd, buffer, sizeof(buffer), 0);
    if (n > 0) {
      observation.received_data = true;
      observation.bytes_received += static_cast<std::size_t>(n);
      continue;
    }
    if (n == 0) {
      observation.closed = true;
      observation.elapsed_ms = elapsed_ms(started);
      return observation;
    }
    if (errno == EINTR) continue;
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      observation.elapsed_ms = elapsed_ms(started);
      if (observation.elapsed_ms > max_ms) return observation;
      continue;
    }
    // ECONNRESET and similar report that the server tore the connection down.
    observation.closed = true;
    observation.elapsed_ms = elapsed_ms(started);
    return observation;
  }
}

class TestServer {
 public:
  explicit TestServer(int timeout_seconds)
      : server_("127.0.0.1", 0,
                [this](const ghostane::HttpRequest &request) -> ghostane::HttpResponse {
                  if (request.path() == "/ok") {
                    ok_calls_.fetch_add(1);
                    return {200, "application/json", R"({"ok":true})"};
                  }
                  if (request.path() == "/large") {
                    large_calls_.fetch_add(1);
                    return {200, "application/octet-stream", std::string(4u << 20, 'x')};
                  }
                  return {404, "application/json", R"({"error":"not found"})"};
                },
                timeout_seconds) {
    server_.listen();
    port_ = server_.port();
    thread_ = std::thread([this] {
      try {
        server_.serve([this] { return stop_.load(); });
      } catch (const std::exception &error) {
        error_ = error.what();
      }
    });
  }

  void stop_and_join() {
    stop_.store(true);
    if (thread_.joinable()) thread_.join();
  }

  ~TestServer() { stop_and_join(); }

  std::uint16_t port() const { return port_; }
  int ok_calls() const { return ok_calls_.load(); }
  int large_calls() const { return large_calls_.load(); }
  const std::string &error() const { return error_; }

 private:
  ghostane::HttpServer server_;
  std::thread thread_;
  std::uint16_t port_ = 0;
  std::atomic<bool> stop_{false};
  std::atomic<int> ok_calls_{0};
  std::atomic<int> large_calls_{0};
  std::string error_;
};

bool timeout_in_expected_window(const CloseObservation &observation) {
  return observation.closed && observation.elapsed_ms >= 700 && observation.elapsed_ms <= 2500 &&
         !observation.received_data;
}

void print_observation(const char *label, const CloseObservation &observation) {
  std::printf("     %s: closed=%d elapsed_ms=%lld bytes_received=%zu received_data=%d\n", label,
              observation.closed ? 1 : 0, observation.elapsed_ms, observation.bytes_received,
              observation.received_data ? 1 : 0);
}

void test_live_read_timeouts(TestServer *server) {
  std::printf("\n[live server: slow reads end at the configured 1s deadline]\n");
  {
    const RawHttpResult normal = raw_request(server->port(), "GET", "/ok");
    check(normal.connected && normal.status == 200 && has(normal.body, "\"ok\":true"),
          "baseline normal request succeeds before any slow client");
  }
  {
    const int fd = raw_connect(server->port());
    check(fd >= 0, "slow-header client connected");
    const auto started = Clock::now();
    send_text(fd,
              "POST /v1/embeddings HTTP/1.1\r\nHost: 127.0.0.1\r\n"
              "Content-Type: application/json\r\nContent-Length: 64\r\n");
    const CloseObservation observation = wait_for_server_close(fd, started);
    print_observation("slow header", observation);
    ::close(fd);
    check(timeout_in_expected_window(observation),
          "server closes a half-header client at the configured timeout");
  }
  {
    const RawHttpResult recovery = raw_request(server->port(), "GET", "/ok");
    check(recovery.connected && recovery.status == 200 && has(recovery.body, "\"ok\":true"),
          "next normal request succeeds immediately after the header timeout");
    std::printf("     recovery latency_ms=%lld\n", recovery.elapsed_ms);
  }
  {
    const int fd = raw_connect(server->port());
    check(fd >= 0, "slow-body client connected");
    const auto started = Clock::now();
    send_text(fd,
              "POST /v1/embeddings HTTP/1.1\r\nHost: 127.0.0.1\r\n"
              "Content-Type: application/json\r\nContent-Length: 64\r\n\r\n{\"input\":\"");
    const CloseObservation observation = wait_for_server_close(fd, started);
    print_observation("slow body", observation);
    ::close(fd);
    check(timeout_in_expected_window(observation),
          "server closes a half-body client at the configured timeout");
  }
  {
    const RawHttpResult recovery = raw_request(server->port(), "GET", "/ok");
    check(recovery.connected && recovery.status == 200 && has(recovery.body, "\"ok\":true"),
          "next normal request succeeds immediately after the body timeout");
    std::printf("     recovery latency_ms=%lld\n", recovery.elapsed_ms);
  }
  {
    // A byte every 100ms never triggers a per-recv idle timeout. Only an
    // absolute deadline from connection start bounds this trickle client.
    const int fd = raw_connect(server->port());
    check(fd >= 0, "slow-trickle client connected");
    ::fcntl(fd, F_SETFL, ::fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
    const auto started = Clock::now();
    const std::string prefix = "GET /ok HTTP/1.1\r\nHost: x\r\nX-Pad: ";
    send_text(fd, prefix);
    bool closed = false;
    int bytes_sent = static_cast<int>(prefix.size());
    for (int i = 0; i < 25 && !closed; ++i) {
      ::usleep(100 * 1000);
      char probe[256];
      const ssize_t n = ::recv(fd, probe, sizeof(probe), 0);
      if (n == 0) {
        closed = true;
        break;
      }
      if (n > 0) continue;
      if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
        closed = true;
        break;
      }
      const ssize_t sent = ::send(fd, "a", 1, 0);
      if (sent <= 0) {
        closed = true;
        break;
      }
      ++bytes_sent;
    }
    const long long elapsed = elapsed_ms(started);
    ::close(fd);
    std::printf("     slow trickle: closed=%d elapsed_ms=%lld bytes_sent=%d\n", closed ? 1 : 0, elapsed,
                bytes_sent);
    check(closed && elapsed >= 700 && elapsed <= 2500 && bytes_sent < static_cast<int>(prefix.size()) + 15,
          "trickling client is bounded by the absolute request-read deadline");
  }
  {
    const RawHttpResult recovery = raw_request(server->port(), "GET", "/ok");
    check(recovery.connected && recovery.status == 200 && has(recovery.body, "\"ok\":true"),
          "next normal request succeeds immediately after the trickle timeout");
  }
  check(server->error().empty(), "server loop did not fail: " + server->error());
}

void test_live_write_timeout(TestServer *server) {
  std::printf("\n[live server: slow writer is aborted at the configured 1s deadline]\n");
  const int ok_before = server->ok_calls();
  const int large_before = server->large_calls();
  const int slow = raw_connect(server->port(), true);
  check(slow >= 0, "slow-writer client connected with a small receive buffer");
  check(send_text(slow, "GET /large HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"),
        "slow-writer request sent; client deliberately does not read the response");
  const auto started = Clock::now();
  // This normal request queues behind the slow writer and can only complete
  // once the write deadline aborts the blocked response.
  const RawHttpResult recovery = raw_request(server->port(), "GET", "/ok");
  const long long elapsed = elapsed_ms(started);
  check(recovery.connected && recovery.status == 200 && has(recovery.body, "\"ok\":true"),
        "normal request queued behind the slow writer recovers after the write timeout");
  check(elapsed >= 700 && elapsed <= 3000,
        "write timeout released the server at the configured deadline");
  std::printf("     slow writer recovery elapsed_ms=%lld\n", elapsed);
  check(server->large_calls() == large_before + 1, "large response handler ran once");
  check(server->ok_calls() == ok_before + 1, "recovery handler ran once");

  // Drain whatever the kernel buffered for the slow reader; the response must
  // be truncated and the connection closed by the server.
  timeval drain_timeout{1, 0};
  ::setsockopt(slow, SOL_SOCKET, SO_RCVTIMEO, &drain_timeout, sizeof(drain_timeout));
  std::string drained;
  char buffer[16384];
  bool peer_closed = false;
  for (;;) {
    const ssize_t n = ::recv(slow, buffer, sizeof(buffer), 0);
    if (n > 0) {
      drained.append(buffer, static_cast<std::size_t>(n));
      continue;
    }
    if (n == 0) {
      peer_closed = true;
      break;
    }
    if (errno == EINTR) continue;
    if (errno == EAGAIN || errno == EWOULDBLOCK) break;
    peer_closed = true;
    break;
  }
  ::close(slow);
  std::printf("     drained_bytes=%zu peer_closed=%d\n", drained.size(), peer_closed ? 1 : 0);
  check(peer_closed, "server closed the slow-writer connection after aborting the write");
  check(!drained.empty() && drained.size() < (4u << 20),
        "slow writer received only a truncated prefix of the 4 MiB response");
  check(drained.rfind("HTTP/1.1 200 OK\r\n", 0) == 0, "truncated slow response starts with valid headers");
  check(server->error().empty(), "server loop did not fail after write timeout: " + server->error());
}

void test_shutdown_interrupts_slow_reader() {
  std::printf("\n[live server: stop is prompt while a slow client is attached]\n");
  TestServer server(60);
  const int fd = raw_connect(server.port());
  check(fd >= 0, "slow-reader client connected to a 60s-timeout server");
  send_text(fd, "POST / HTTP/1.1\r\nHost: x\r\n");
  ::usleep(100 * 1000);
  const auto started = Clock::now();
  server.stop_and_join();
  const long long stop_ms = elapsed_ms(started);
  ::close(fd);
  std::printf("     stop latency_ms=%lld\n", stop_ms);
  check(stop_ms <= 1000, "server stop ends an attached slow reader instead of waiting for its 60s timeout");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_cli_timeout_option();
  try {
    {
      TestServer server(1);
      test_live_read_timeouts(&server);
      test_live_write_timeout(&server);
    }
    test_shutdown_interrupts_slow_reader();
  } catch (const std::exception &error) {
    std::printf("FAIL unit test harness threw: %s\n", error.what());
    return 1;
  }
  std::printf("\nhttp_timeout_tests: %d checks, %d failure(s)\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}