#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace ghostane {

struct HttpRequest {
  std::string method;
  std::string target;
  std::string body;
  // Request headers in wire order, names lowercased and values trimmed of
  // surrounding spaces/tabs. Duplicates are preserved for the auth layer.
  std::vector<std::pair<std::string, std::string>> headers;
  int dispatch_slot = -1;  // Bypass and transport requests have no worker slot.

  HttpRequest() = default;
  HttpRequest(std::string method_value, std::string target_value, std::string body_value,
              std::vector<std::pair<std::string, std::string>> headers_value = {})
      : method(std::move(method_value)),
        target(std::move(target_value)),
        body(std::move(body_value)),
        headers(std::move(headers_value)) {}

  // Request target without the query string.
  std::string path() const {
    const std::size_t query = target.find('?');
    return query == std::string::npos ? target : target.substr(0, query);
  }
};

struct HttpResponse {
  int status = 200;
  std::string content_type = "application/json";
  std::string body;
  // Extra response headers (e.g. WWW-Authenticate), emitted in order.
  std::vector<std::pair<std::string, std::string>> headers;

  HttpResponse() = default;
  HttpResponse(int status_value, std::string content_type_value, std::string body_value,
                std::vector<std::pair<std::string, std::string>> headers_value = {})
      : status(status_value),
        content_type(std::move(content_type_value)),
        body(std::move(body_value)),
        headers(std::move(headers_value)) {}
};

using HttpHandler = std::function<HttpResponse(const HttpRequest &)>;

// Optional hooks for the in-process dispatch queue. request_enqueued fires
// once per queued request when it is pushed for a dispatch worker;
// request_dequeued fires when a worker pops it, immediately before the handler
// runs. Both callbacks are invoked while the queue lock is held, so queue
// observations are ordered; they must not call back into the server. Requests
// handled by bypass_dispatch_queue never enter the queue and fire no hook.
struct HttpServerHooks {
  std::function<void()> request_enqueued;
  std::function<void()> request_dequeued;
  // Optional fast path: return true to run the handler and write the
  // response directly on the connection's I/O thread without entering the
  // dispatch queue. Control endpoints (/health, /props, /metrics, tokenizer)
  // use this so they never wait behind saturated inference lanes and never
  // inflate queue_depth. The predicate must be thread-safe. Empty queues all.
  std::function<bool(const HttpRequest &)> bypass_dispatch_queue;
};

// Minimal HTTP/1.1 server for loopback probes and JSON endpoints. Accepted
// connections are read/written concurrently on bounded I/O threads; every
// accepted connection is bounded by timeout_seconds for both reading the
// request (headers and body share one absolute deadline from accept) and
// writing the response (one absolute deadline from the start of the response).
// A slow or non-reading client is closed and logged when its deadline expires;
// a slow request reader never occupies a dispatch worker. Fully parsed
// requests not opted into the direct fast path wait in-process for one of
// parallelism dispatch workers (default 1), which execute the handler and
// write the response. Request bodies are bounded by kMaxBodyBytes; concurrently
// attached connections are bounded by an internal cap so stalled clients cannot
// create unbounded threads.
class HttpServer {
 public:
  static constexpr std::size_t kMaxBodyBytes = 16u << 20;
  static constexpr int kDefaultTimeoutSeconds = 600;
  static constexpr int kDefaultParallelism = 1;

  HttpServer(std::string host, std::uint16_t port, HttpHandler handler,
             int timeout_seconds = kDefaultTimeoutSeconds,
             int parallelism = kDefaultParallelism, HttpServerHooks hooks = {});
  ~HttpServer();

  HttpServer(const HttpServer &) = delete;
  HttpServer &operator=(const HttpServer &) = delete;

  // Resolves, binds and listens; throws std::runtime_error on failure.
  void listen();

  // Accepts connections until stop_requested() returns true.
  void serve(const std::function<bool()> &stop_requested);

  const std::string &host() const { return host_; }
  std::uint16_t port() const { return port_; }
  int timeout_seconds() const { return timeout_seconds_; }
  int parallelism() const { return parallelism_; }

 private:
  std::string host_;
  std::uint16_t port_;
  HttpHandler handler_;
  int timeout_seconds_;
  int parallelism_;
  HttpServerHooks hooks_;
  int listen_fd_ = -1;
};

}  // namespace ghostane
