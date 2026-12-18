// Unit tests for T09a concurrency isolation (-np/--parallel).
//
// Covers the CLI contract, a real loopback HttpServer with multiple dispatch
// workers, accurate in-flight/queue-depth accounting through HttpServerHooks
// and MetricsRegistry, slow connections not blocking health, and distinct
// concurrent responses never being cross-wired. The real ghost-ane-embed
// process with concurrent embeddings is covered by concurrency_blackbox_tests.

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "cli.h"
#include "http_server.h"
#include "metrics.h"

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

bool has(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}

using Clock = std::chrono::steady_clock;

long long elapsed_ms(Clock::time_point since) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - since).count();
}

// ---------------------------------------------------------------------------
// CLI contract
// ---------------------------------------------------------------------------

void test_cli_parallel_option() {
  std::printf("\n[CLI -np/--parallel contract]\n");
  {
    const auto parsed = ghostane::parse_cli({});
    check(parsed.ok() && parsed.options.parallelism == 1 && !parsed.options.parallel_explicit,
          "default parallelism is 1 and not explicit");
  }
  for (const char *flag : {"-np", "--parallel"}) {
    const auto parsed = ghostane::parse_cli({flag, "4"});
    check(parsed.ok() && parsed.options.parallelism == 4 && parsed.options.parallel_explicit,
          std::string(flag) + " 4 selects four dispatch lanes");
    for (const char *value : {"1", "64"}) {
      const auto boundary = ghostane::parse_cli({flag, value});
      check(boundary.ok() && boundary.options.parallelism == std::atoi(value) &&
                boundary.options.parallel_explicit,
            std::string("boundary parallelism accepted: ") + value);
    }
  }
  for (const char *flag : {"-np", "--parallel"}) {
    struct InvalidCase {
      const char *value;
      const char *label;
    };
    for (const InvalidCase &c : std::vector<InvalidCase>{
             {"0", "zero"}, {"-1", "negative"}, {"abc", "text"}, {"1.5", "fractional"},
             {"2x", "unit suffix"}, {"65", "above range"}, {"999999999999999999999", "overflow"}}) {
      const auto parsed = ghostane::parse_cli({flag, c.value});
      check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "--parallel") &&
                has(parsed.error, "1-64"),
            std::string("invalid ") + flag + " value is a usage error (exit 2): " + c.label);
    }
  }
  for (const std::vector<std::string> &args :
       std::vector<std::vector<std::string>>{{"-np"}, {"--parallel"}, {"-np", ""}, {"--parallel", ""}}) {
    const auto parsed = ghostane::parse_cli(args);
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "requires a value"),
          "missing parallelism value is a usage error (exit 2): " + args[0]);
  }
  for (const std::vector<std::string> &args :
       std::vector<std::vector<std::string>>{{"-np", "2", "--parallel", "3"},
                                             {"--parallel", "2", "-np", "1"}}) {
    const auto parsed = ghostane::parse_cli(args);
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "cannot be given more than once"),
          "duplicate parallelism options are a usage error (exit 2)");
  }
  {
    const auto parsed =
        ghostane::parse_cli({"-np", "3", "-to", "30", "--port", "9001", "--metrics"});
    check(parsed.ok() && parsed.options.parallelism == 3 && parsed.options.timeout_seconds == 30 &&
              parsed.options.port == 9001 && parsed.options.metrics,
          "parallelism composes with timeout, port and metrics options");
  }
  {
    const auto parsed = ghostane::parse_cli({"--self-check", "-m", "some-model-dir", "-np", "2"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "--parallel") &&
              has(parsed.error, "only valid in serving mode"),
          "-np is rejected outside serving mode (--self-check)");
  }
  {
    const auto parsed = ghostane::parse_cli({"--chunk-state-check", "cases.json", "-m", "some-model-dir",
                                              "--chunk-sizes", "8", "--parallel", "2"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "--parallel") &&
              has(parsed.error, "only valid in serving mode"),
          "--parallel is rejected outside serving mode (--chunk-state-check)");
  }
  const std::string help = ghostane::help_text();
  check(has(help, "-np, --parallel <n>"), "--help documents -np/--parallel");
  check(has(help, "default: 1"), "--help documents the default parallelism 1");
  check(has(help, "1-64"), "--help documents the accepted parallelism range");
  check(has(help, "POST /v1/embeddings"), "--help scopes parallelism to concurrent embedding requests");
  check(has(help, "queue-depth counts only parsed"), "--help documents that direct control requests do not inflate queue depth");
  check(has(help, "exit code 2"), "--help documents the invalid parallelism exit code 2");
}

// ---------------------------------------------------------------------------
// Loopback server helpers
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
  timeval send_timeout{5, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &send_timeout, sizeof(send_timeout));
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

RawHttpResult raw_request(std::uint16_t port, const std::string &method, const std::string &path,
                         const std::string &body = {}) {
  RawHttpResult result;
  const auto started = Clock::now();
  const int fd = raw_connect(port);
  if (fd < 0) return result;
  result.connected = true;
  std::string request = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
  if (!body.empty() || method == "POST") {
    request += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
  }
  request += "\r\n" + body;
  send_text(fd, request);
  char buffer[16384];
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

bool wait_for_close(int fd, long long max_ms, long long *closed_ms, bool *received_data) {
  const auto started = Clock::now();
  char buffer[4096];
  for (;;) {
    const ssize_t n = ::recv(fd, buffer, sizeof(buffer), 0);
    if (n > 0) {
      if (received_data) *received_data = true;
      continue;
    }
    if (n == 0) {
      if (closed_ms) *closed_ms = elapsed_ms(started);
      return true;
    }
    if (errno == EINTR) continue;
    if (errno == EAGAIN || errno == EWOULDBLOCK) {
      if (elapsed_ms(started) > max_ms) return false;
      continue;
    }
    if (closed_ms) *closed_ms = elapsed_ms(started);
    return true;
  }
}

class TestServer {
 public:
  using Handler = ghostane::HttpHandler;

  explicit TestServer(Handler handler, int parallelism = 1, int timeout_seconds = 5,
                      ghostane::HttpServerHooks hooks = {})
      : server_("127.0.0.1", 0, std::move(handler), timeout_seconds, parallelism, std::move(hooks)) {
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
  int parallelism() const { return server_.parallelism(); }
  const std::string &error() const { return error_; }

 private:
  ghostane::HttpServer server_;
  std::thread thread_;
  std::uint16_t port_ = 0;
  std::atomic<bool> stop_{false};
  std::string error_;
};

bool wait_until(const std::function<bool()> &predicate, int max_ms) {
  const auto started = Clock::now();
  while (elapsed_ms(started) < max_ms) {
    if (predicate()) return true;
    ::usleep(1000);
  }
  return predicate();
}

double metric_sample(const std::string &prometheus, const std::string &name) {
  const std::string needle = name + " ";
  std::size_t pos = prometheus.find("\n" + needle);
  if (pos == std::string::npos) {
    if (prometheus.rfind(needle, 0) == 0) pos = 0;
    else return -1.0;
  }
  pos = prometheus.find(needle, pos);
  if (pos == std::string::npos) return -1.0;
  return std::atof(prometheus.c_str() + pos + needle.size());
}

// ---------------------------------------------------------------------------
// Parallel dispatch and isolation
// ---------------------------------------------------------------------------

void test_parallel_handlers_overlap() {
  std::printf("\n[parallel dispatch: two workers execute handlers simultaneously]\n");
  std::mutex mutex;
  std::condition_variable cv;
  int entered = 0;
  std::atomic<int> active{0};
  std::atomic<int> max_active{0};
  TestServer server(
      [&](const ghostane::HttpRequest &) -> ghostane::HttpResponse {
        const int now = active.fetch_add(1) + 1;
        int previous = max_active.load();
        while (now > previous && !max_active.compare_exchange_weak(previous, now)) {}
        bool overlap = false;
        {
          std::unique_lock<std::mutex> lock(mutex);
          ++entered;
          cv.notify_all();
          cv.wait_for(lock, std::chrono::seconds(2), [&] { return entered >= 2; });
          overlap = entered >= 2;
        }
        active.fetch_sub(1);
        return {200, "application/json", overlap ? R"({"overlap":true})" : R"({"overlap":false})"};
      },
      2);
  check(server.parallelism() == 2, "server reports configured parallelism 2");
  std::vector<RawHttpResult> results(2);
  std::vector<std::thread> clients;
  for (int i = 0; i < 2; ++i) {
    clients.emplace_back([&, i] { results[i] = raw_request(server.port(), "GET", "/probe"); });
  }
  for (std::thread &client : clients) client.join();
  check(results[0].status == 200 && results[1].status == 200, "both parallel requests answer HTTP 200");
  check(results[0].body == R"({"overlap":true})" && results[1].body == R"({"overlap":true})",
        "both handlers observed each other in flight (true concurrent dispatch)");
  check(max_active.load() == 2, "peak concurrent handler executions is exactly 2");
  check(server.error().empty(), "server loop stayed healthy: " + server.error());
}

void test_default_parallelism_is_serial() {
  std::printf("\n[default parallelism 1: handlers stay serialized]\n");
  std::atomic<int> active{0};
  std::atomic<int> max_active{0};
  TestServer server(
      [&](const ghostane::HttpRequest &) -> ghostane::HttpResponse {
        const int now = active.fetch_add(1) + 1;
        int previous = max_active.load();
        while (now > previous && !max_active.compare_exchange_weak(previous, now)) {}
        ::usleep(120 * 1000);
        active.fetch_sub(1);
        return {200, "application/json", R"({"ok":true})"};
      });
  check(server.parallelism() == 1, "default server reports parallelism 1");
  std::vector<RawHttpResult> results(4);
  std::vector<std::thread> clients;
  for (int i = 0; i < 4; ++i) {
    clients.emplace_back([&, i] { results[i] = raw_request(server.port(), "GET", "/serial"); });
  }
  for (std::thread &client : clients) client.join();
  bool all_ok = true;
  for (const RawHttpResult &result : results) all_ok = all_ok && result.status == 200;
  check(all_ok, "all four requests succeed under default parallelism 1");
  check(max_active.load() == 1, "default parallelism 1 never runs more than one handler at once");
  check(server.error().empty(), "server loop stayed healthy: " + server.error());
}

struct Gate {
  std::mutex mutex;
  std::condition_variable cv;
  int entered = 0;
  int active = 0;
  int max_active = 0;
  bool released = false;
};

void test_queue_depth_and_in_flight_accounting() {
  std::printf("\n[metrics: real dispatch queue and in-flight gauges while requests wait]\n");
  ghostane::MetricsRegistry registry(true);
  Gate gate;
  ghostane::HttpServerHooks hooks;
  hooks.request_enqueued = [&registry] { registry.enqueue_request(); };
  hooks.request_dequeued = [&registry] { registry.dequeue_request(); };
  TestServer server(
      [&](const ghostane::HttpRequest &request) -> ghostane::HttpResponse {
        ghostane::RequestTimer timer(registry, request);
        {
          std::unique_lock<std::mutex> lock(gate.mutex);
          ++gate.entered;
          ++gate.active;
          if (gate.active > gate.max_active) gate.max_active = gate.active;
          gate.cv.notify_all();
          gate.cv.wait(lock, [&] { return gate.released; });
          --gate.active;
        }
        ghostane::HttpResponse response{200, "application/json", R"({"status":"ok"})"};
        timer.finish(response);
        return response;
      },
      2, 5, hooks);

  std::vector<RawHttpResult> results(5);
  std::vector<std::thread> clients;
  for (int i = 0; i < 5; ++i) {
    clients.emplace_back([&, i] { results[i] = raw_request(server.port(), "GET", "/gate"); });
  }
  long long max_in_flight = 0;
  long long max_queue_depth = 0;
  bool reached = wait_until(
      [&] {
        const long long in_flight = static_cast<long long>(registry.in_flight_requests());
        const long long queued = static_cast<long long>(registry.queue_depth());
        if (in_flight > max_in_flight) max_in_flight = in_flight;
        if (queued > max_queue_depth) max_queue_depth = queued;
        return in_flight == 2 && queued == 3;
      },
      4000);
  check(reached, "five waiting requests observe in-flight=2 and queue-depth=3 with two lanes");
  std::printf("     observed max_in_flight=%lld max_queue_depth=%lld\n", max_in_flight, max_queue_depth);
  check(max_in_flight <= 2, "in-flight never exceeds the configured lane count");
  const std::string live = registry.render_prometheus();
  check(metric_sample(live, "ghostane_requests_in_flight") == 2.0,
        "Prometheus exposition reports in-flight=2 while handlers are blocked");
  check(metric_sample(live, "ghostane_request_queue_depth") == 3.0,
        "Prometheus exposition reports queue_depth=3 while three requests wait");
  {
    std::lock_guard<std::mutex> lock(gate.mutex);
    gate.released = true;
    gate.cv.notify_all();
  }
  for (std::thread &client : clients) client.join();
  bool all_ok = true;
  for (const RawHttpResult &result : results) {
    all_ok = all_ok && result.status == 200 && result.body == R"({"status":"ok"})";
  }
  check(all_ok, "all five requests complete with their own successful response");
  check(gate.max_active == 2, "exactly two handlers were simultaneously active");
  check(wait_until([&] { return registry.in_flight_requests() == 0 && registry.queue_depth() == 0; }, 2000),
        "in-flight and queue-depth gauges drain to zero after all requests finish");
  const std::string drained = registry.render_prometheus();
  check(metric_sample(drained, "ghostane_requests_in_flight") == 0.0 &&
            metric_sample(drained, "ghostane_request_queue_depth") == 0.0,
        "drained exposition reports zero in-flight and zero queue depth");
  check(has(drained, "ghostane_request_queue_depth 0\n"), "drained exposition contains the zero queue sample");
  check(has(drained, "ghostane_http_request_duration_seconds_count{endpoint=\"other\"} 5"),
        "all five completed requests were recorded exactly once");
  check(server.error().empty(), "server loop stayed healthy: " + server.error());
}

void test_direct_control_requests_bypass_saturated_workers() {
  std::printf("\n[direct control endpoints stay responsive while inference lanes are saturated]\n");
  ghostane::MetricsRegistry registry(true);
  Gate gate;
  ghostane::HttpServerHooks hooks;
  hooks.request_enqueued = [&registry] { registry.enqueue_request(); };
  hooks.request_dequeued = [&registry] { registry.dequeue_request(); };
  hooks.bypass_dispatch_queue = [](const ghostane::HttpRequest &request) {
    return request.path() != "/infer";
  };
  TestServer server(
      [&](const ghostane::HttpRequest &request) -> ghostane::HttpResponse {
        ghostane::RequestTimer timer(registry, request);
        if (request.path() == "/health") {
          ghostane::HttpResponse response{200, "application/json", R"({"status":"ok"})"};
          timer.finish(response);
          return response;
        }
        {
          std::unique_lock<std::mutex> lock(gate.mutex);
          ++gate.entered;
          ++gate.active;
          if (gate.active > gate.max_active) gate.max_active = gate.active;
          gate.cv.notify_all();
          gate.cv.wait(lock, [&] { return gate.released; });
          --gate.active;
        }
        ghostane::HttpResponse response{200, "application/json", R"({"embedded":true})"};
        timer.finish(response);
        return response;
      },
      2, 5, hooks);

  std::vector<RawHttpResult> infer_results(4);
  std::vector<std::thread> clients;
  for (int i = 0; i < 4; ++i) {
    clients.emplace_back([&, i] { infer_results[i] = raw_request(server.port(), "POST", "/infer", "{}"); });
  }
  const bool saturated = wait_until(
      [&] { return registry.in_flight_requests() == 2 && registry.queue_depth() == 2; }, 4000);
  check(saturated, "two inference lanes are busy and two more requests wait in the queue");
  const RawHttpResult health = raw_request(server.port(), "GET", "/health");
  check(health.status == 200 && health.body == R"({"status":"ok"})",
        "health handler runs directly while all inference lanes are blocked");
  check(health.elapsed_ms < 500, "health is not queued behind inference: elapsed_ms=" +
                                     std::to_string(health.elapsed_ms));
  const std::string live = registry.render_prometheus();
  check(metric_sample(live, "ghostane_requests_in_flight") == 2.0,
        "after health finishes only the two blocked inference handlers remain in flight");
  check(metric_sample(live, "ghostane_request_queue_depth") == 2.0,
        "the direct /health request did not inflate queue depth (still 2 queued)");
  check(gate.max_active == 2, "only the two inference workers executed blocked handlers");
  {
    std::lock_guard<std::mutex> lock(gate.mutex);
    gate.released = true;
    gate.cv.notify_all();
  }
  for (std::thread &client : clients) client.join();
  bool all_ok = true;
  for (const RawHttpResult &result : infer_results) {
    all_ok = all_ok && result.status == 200 && result.body == R"({"embedded":true})";
  }
  check(all_ok, "all four queued inference requests complete with their own responses");
  check(wait_until([&] { return registry.in_flight_requests() == 0 && registry.queue_depth() == 0; }, 2000),
        "gauges drain after direct and queued requests finish");
  check(server.error().empty(), "server loop stayed healthy: " + server.error());
}

void test_slow_connections_do_not_block_health() {
  std::printf("\n[slow readers never occupy dispatch workers, even at default parallelism 1]\n");
  TestServer server(
      [](const ghostane::HttpRequest &request) -> ghostane::HttpResponse {
        if (request.path() == "/health") return {200, "application/json", R"({"status":"ok"})"};
        return {404, "application/json", R"({"error":"not found"})"};
      },
      1, 1);
  const int slow_a = raw_connect(server.port());
  const int slow_b = raw_connect(server.port());
  check(slow_a >= 0 && slow_b >= 0, "two slow connections accepted");
  send_text(slow_a, "GET /health HTTP/1.1\r\nHost: x\r\nX-Pad: ");
  send_text(slow_b, "POST /health HTTP/1.1\r\nHost: x\r\nContent-Length: 64\r\n");
  ::usleep(120 * 1000);
  const RawHttpResult health = raw_request(server.port(), "GET", "/health");
  check(health.status == 200 && health.body == R"({"status":"ok"})", "health succeeds while two slow readers hang");
  check(health.elapsed_ms < 500, "health latency is not held to the 1s read timeout: elapsed_ms=" +
                                     std::to_string(health.elapsed_ms));
  std::printf("     health elapsed_ms=%lld while slow readers attached\n", health.elapsed_ms);
  const int slow_c = raw_connect(server.port());
  send_text(slow_c, "GET /props HTTP/1.1\r\nHost: x\r\n");
  ::close(slow_c);
  long long closed_a = 0;
  long long closed_b = 0;
  bool data_a = false;
  bool data_b = false;
  bool closed_a_ok = false;
  bool closed_b_ok = false;
  // Wait on both sockets concurrently so each closure is timed from the same
  // moment; waiting sequentially would see the second already-closed socket.
  std::thread wait_a([&] { closed_a_ok = wait_for_close(slow_a, 3000, &closed_a, &data_a); });
  std::thread wait_b([&] { closed_b_ok = wait_for_close(slow_b, 3000, &closed_b, &data_b); });
  wait_a.join();
  wait_b.join();
  ::close(slow_a);
  ::close(slow_b);
  check(closed_a_ok && closed_b_ok && !data_a && !data_b,
        "both slow readers are closed without a response body");
  check(closed_a >= 700 && closed_a <= 2800, "slow reader A still obeys the configured 1s timeout: " +
                                                 std::to_string(closed_a) + "ms");
  check(closed_b >= 700 && closed_b <= 2800, "slow reader B still obeys the configured 1s timeout: " +
                                                 std::to_string(closed_b) + "ms");
  const RawHttpResult recovery = raw_request(server.port(), "GET", "/health");
  check(recovery.status == 200 && recovery.body == R"({"status":"ok"})", "health recovers after timeout");
  check(server.error().empty(), "server loop stayed healthy: " + server.error());
}

void test_slow_writer_occupies_only_one_lane() {
  std::printf("\n[slow writer occupies one dispatch lane; another lane serves health]\n");
  TestServer server(
      [](const ghostane::HttpRequest &request) -> ghostane::HttpResponse {
        if (request.path() == "/large") {
          return {200, "application/octet-stream", std::string(4u << 20, 'x')};
        }
        if (request.path() == "/health") return {200, "application/json", R"({"status":"ok"})"};
        return {404, "application/json", R"({"error":"not found"})"};
      },
      2, 1);
  const int slow = raw_connect(server.port(), true);
  check(slow >= 0 && send_text(slow, "GET /large HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n"),
        "slow writer requested a large response and stops reading");
  ::usleep(150 * 1000);
  const RawHttpResult health = raw_request(server.port(), "GET", "/health");
  check(health.status == 200 && health.body == R"({"status":"ok"})",
        "health succeeds on the second lane while the slow writer fills one lane");
  check(health.elapsed_ms < 700, "health is not blocked behind the slow writer: elapsed_ms=" +
                                     std::to_string(health.elapsed_ms));
  std::printf("     health elapsed_ms=%lld while slow writer blocked one of two lanes\n", health.elapsed_ms);
  long long closed_ms = 0;
  const bool closed = wait_for_close(slow, 3000, &closed_ms, nullptr);
  ::close(slow);
  check(closed, "slow writer is aborted and closed at the write deadline");
  check(server.error().empty(), "server loop stayed healthy: " + server.error());
}

void test_concurrent_responses_not_cross_wired() {
  std::printf("\n[concurrent request/response pairs stay isolated]\n");
  TestServer server(
      [](const ghostane::HttpRequest &request) -> ghostane::HttpResponse {
        if (request.path() == "/health") return {200, "application/json", R"({"status":"ok"})"};
        if (request.path() == "/echo") return {200, "application/json", request.body};
        return {404, "application/json", R"({"error":"not found"})"};
      },
      4, 5);
  constexpr int kClients = 24;
  std::vector<RawHttpResult> results(kClients);
  std::vector<std::string> sent(kClients);
  std::vector<std::thread> clients;
  for (int i = 0; i < kClients; ++i) {
    if (i % 4 == 3) {
      clients.emplace_back([&, i] { results[i] = raw_request(server.port(), "GET", "/health"); });
    } else {
      sent[i] = "{\"client\":" + std::to_string(i) + ",\"payload\":\"" +
                std::string(static_cast<std::size_t>(200 + i * 37), static_cast<char>('a' + i % 26)) + "\"}";
      clients.emplace_back([&, i] { results[i] = raw_request(server.port(), "POST", "/echo", sent[i]); });
    }
  }
  for (std::thread &client : clients) client.join();
  bool all_ok = true;
  for (int i = 0; i < kClients; ++i) {
    if (i % 4 == 3) {
      all_ok = all_ok && results[i].status == 200 && results[i].body == R"({"status":"ok"})";
    } else {
      all_ok = all_ok && results[i].status == 200 && results[i].body == sent[i];
    }
  }
  check(all_ok, "24 concurrent clients each received their own response body without cross-wiring");
  check(server.error().empty(), "server loop stayed healthy: " + server.error());
}

void test_parallel_shutdown_is_prompt() {
  std::printf("\n[shutdown joins parallel readers promptly]\n");
  TestServer server(
      [](const ghostane::HttpRequest &) -> ghostane::HttpResponse {
        return {200, "application/json", R"({"ok":true})"};
      },
      4, 60);
  std::vector<int> slow;
  for (int i = 0; i < 3; ++i) {
    slow.push_back(raw_connect(server.port()));
    send_text(slow.back(), "POST / HTTP/1.1\r\nHost: x\r\n");
  }
  ::usleep(120 * 1000);
  const auto started = Clock::now();
  server.stop_and_join();
  const long long stop_ms = elapsed_ms(started);
  for (int fd : slow) ::close(fd);
  check(stop_ms <= 1000, "server stop with three attached slow readers completes promptly: " +
                              std::to_string(stop_ms) + "ms");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_cli_parallel_option();
  try {
    test_parallel_handlers_overlap();
    test_default_parallelism_is_serial();
    test_queue_depth_and_in_flight_accounting();
    test_direct_control_requests_bypass_saturated_workers();
    test_slow_connections_do_not_block_health();
    test_slow_writer_occupies_only_one_lane();
    test_concurrent_responses_not_cross_wired();
    test_parallel_shutdown_is_prompt();
  } catch (const std::exception &error) {
    std::printf("FAIL unit test harness threw: %s\n", error.what());
    return 1;
  }
  std::printf("\nconcurrency_tests: %d checks, %d failure(s)\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
