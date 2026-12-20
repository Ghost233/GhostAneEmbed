#include "http_server.h"

#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace ghostane {
namespace {

constexpr std::size_t kMaxHeaderBytes = 16384;
constexpr std::size_t kMaxConcurrentConnections = 256;
using Clock = std::chrono::steady_clock;

std::string http_status_text(int status) {
  switch (status) {
    case 200:
      return "OK";
    case 401:
      return "Unauthorized";
    case 400:
      return "Bad Request";
    case 404:
      return "Not Found";
    case 405:
      return "Method Not Allowed";
    case 411:
      return "Length Required";
    case 413:
      return "Payload Too Large";
    case 500:
      return "Internal Server Error";
    case 503:
      return "Service Unavailable";
    default:
      return "Unknown";
  }
}

enum class WaitResult { kReady, kTimeout, kError };
enum class IoStatus { kOk, kTimeout, kEof, kError };

// Waits for a socket event until one absolute steady-clock deadline. The
// deadline is never reset by partial progress, so a client that trickles one
// byte at a time is still bounded by the same timeout.
WaitResult wait_for_fd(int fd, short events, Clock::time_point deadline,
                       const std::function<bool()> &stop_requested) {
  for (;;) {
    // Preserve prompt SIGINT/SIGTERM shutdown while a slow client is attached:
    // the signal handler sets the stop flag without SA_RESTART, so an in-flight
    // poll() returns EINTR and the next iteration observes the flag here.
    if (stop_requested && stop_requested()) return WaitResult::kError;
    const auto now = Clock::now();
    if (now >= deadline) return WaitResult::kTimeout;
    const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
    long long wait_ms = remaining.count();
    if (wait_ms < 0) wait_ms = 0;
    // Short poll slices also let a stop request flag (not only a signal
    // EINTR) end an attached slow connection promptly.
    if (wait_ms > 200) wait_ms = 200;
    pollfd descriptor{fd, events, 0};
    const int rc = ::poll(&descriptor, 1, static_cast<int>(wait_ms));
    if (rc > 0) return WaitResult::kReady;
    if (rc == 0) {
      if (stop_requested && stop_requested()) return WaitResult::kError;
      if (Clock::now() >= deadline) return WaitResult::kTimeout;
      continue;
    }
    if (errno == EINTR) {
      if (stop_requested && stop_requested()) return WaitResult::kError;
      continue;
    }
    return WaitResult::kError;
  }
}

IoStatus recv_with_deadline(int fd, char *buffer, std::size_t capacity, Clock::time_point deadline,
                            ssize_t *received, const std::function<bool()> &stop_requested) {
  for (;;) {
    const WaitResult wait = wait_for_fd(fd, POLLIN, deadline, stop_requested);
    if (wait == WaitResult::kTimeout) return IoStatus::kTimeout;
    if (wait == WaitResult::kError) return IoStatus::kError;
    const ssize_t n = ::recv(fd, buffer, capacity, 0);
    if (n > 0) {
      *received = n;
      return IoStatus::kOk;
    }
    if (n == 0) return IoStatus::kEof;
    if (errno == EINTR) continue;
    if (errno == EAGAIN || errno == EWOULDBLOCK) continue;
    return IoStatus::kError;
  }
}

struct SendResult {
  IoStatus status = IoStatus::kOk;
  std::size_t bytes_sent = 0;
};

SendResult send_all_with_deadline(int fd, std::string_view data, Clock::time_point deadline,
                                  const std::function<bool()> &stop_requested) {
  std::size_t sent = 0;
  while (sent < data.size()) {
    if (stop_requested && stop_requested()) return {IoStatus::kError, sent};
    const WaitResult wait = wait_for_fd(fd, POLLOUT, deadline, stop_requested);
    if (wait == WaitResult::kTimeout) return {IoStatus::kTimeout, sent};
    if (wait == WaitResult::kError) return {IoStatus::kError, sent};
    const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, 0);
    if (n > 0) {
      sent += static_cast<std::size_t>(n);
      continue;
    }
    if (n == 0) return {IoStatus::kError, sent};
    if (errno == EINTR) continue;
    if (errno == EAGAIN || errno == EWOULDBLOCK) continue;
    return {IoStatus::kError, sent};
  }
  return {IoStatus::kOk, sent};
}

void log_timeout(const char *phase, int timeout_seconds, Clock::time_point started) {
  const long long elapsed =
      std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - started).count();
  std::fprintf(stderr,
               "http_server: connection timeout phase=%s timeout_s=%d elapsed_ms=%lld; closing connection\n",
               phase, timeout_seconds, elapsed);
  std::fflush(stderr);
}

void log_write_timeout(int timeout_seconds, Clock::time_point started, std::size_t bytes_sent,
                       std::size_t bytes_total) {
  const long long elapsed =
      std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - started).count();
  std::fprintf(stderr,
               "http_server: connection timeout phase=response_write timeout_s=%d elapsed_ms=%lld "
               "bytes_sent=%zu bytes_total=%zu; closing connection\n",
               timeout_seconds, elapsed, bytes_sent, bytes_total);
  std::fflush(stderr);
}

std::string to_lower(std::string value) {
  for (char &c : value) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return value;
}

std::string trim(const std::string &value) {
  std::size_t begin = 0;
  std::size_t end = value.size();
  while (begin < end && (value[begin] == ' ' || value[begin] == '\t')) ++begin;
  while (end > begin && (value[end - 1] == ' ' || value[end - 1] == '\t')) --end;
  return value.substr(begin, end - begin);
}

bool parse_content_length(const std::string &value, std::size_t *out) {
  if (value.empty()) return false;
  std::size_t result = 0;
  for (const char c : value) {
    if (c < '0' || c > '9') return false;
    const std::size_t digit = static_cast<std::size_t>(c - '0');
    if (result > (static_cast<std::size_t>(-1) - digit) / 10) return false;
    result = result * 10 + digit;
  }
  *out = result;
  return true;
}

}  // namespace

HttpServer::HttpServer(std::string host, std::uint16_t port, HttpHandler handler, int timeout_seconds,
                       int parallelism, HttpServerHooks hooks)
    : host_(std::move(host)), port_(port), handler_(std::move(handler)),
      timeout_seconds_(timeout_seconds), parallelism_(parallelism), hooks_(std::move(hooks)) {
  if (timeout_seconds <= 0) {
    throw std::invalid_argument("HTTP timeout must be a positive number of seconds");
  }
  if (parallelism <= 0) {
    throw std::invalid_argument("HTTP parallelism must be a positive number of dispatch workers");
  }
}

HttpServer::~HttpServer() {
  if (listen_fd_ >= 0) ::close(listen_fd_);
}

void HttpServer::listen() {
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_PASSIVE;

  addrinfo *addresses = nullptr;
  const std::string port_text = std::to_string(port_);
  const int rc = ::getaddrinfo(host_.empty() ? nullptr : host_.c_str(), port_text.c_str(), &hints, &addresses);
  if (rc != 0) {
    throw std::runtime_error("cannot resolve host '" + host_ + "': " + ::gai_strerror(rc));
  }

  std::string last_error = "no usable address";
  for (addrinfo *address = addresses; address != nullptr; address = address->ai_next) {
    const int fd = ::socket(address->ai_family, address->ai_socktype, address->ai_protocol);
    if (fd < 0) {
      last_error = std::strerror(errno);
      continue;
    }
    const int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    if (::bind(fd, address->ai_addr, address->ai_addrlen) == 0 && ::listen(fd, 64) == 0) {
      listen_fd_ = fd;
      sockaddr_storage bound{};
      socklen_t length = sizeof(bound);
      if (::getsockname(fd, reinterpret_cast<sockaddr *>(&bound), &length) == 0) {
        if (bound.ss_family == AF_INET) {
          port_ = ntohs(reinterpret_cast<sockaddr_in *>(&bound)->sin_port);
        } else if (bound.ss_family == AF_INET6) {
          port_ = ntohs(reinterpret_cast<sockaddr_in6 *>(&bound)->sin6_port);
        }
      }
      ::freeaddrinfo(addresses);
      return;
    }
    last_error = std::strerror(errno);
    ::close(fd);
  }
  ::freeaddrinfo(addresses);
  throw std::runtime_error("cannot listen on " + host_ + ":" + port_text + ": " + last_error);
}

namespace {

std::string json_error_body(const char *message) {
  return std::string("{\"error\":\"") + message + "\"}";
}

struct DispatchJob {
  int fd = -1;
  HttpRequest request;
  std::mutex mutex;
  std::condition_variable cv;
  bool done = false;
};

struct DispatchQueue {
  std::mutex mutex;
  std::condition_variable cv;
  std::deque<std::shared_ptr<DispatchJob>> jobs;
  bool closed = false;
};

void write_response(int fd, const std::string &method, const HttpResponse &response,
                    int timeout_seconds, const std::function<bool()> &stop_requested) {
  std::string outgoing = "HTTP/1.1 " + std::to_string(response.status) + " " +
                         http_status_text(response.status) + "\r\n";
  outgoing += "Content-Type: " + response.content_type + "\r\n";
  outgoing += "Content-Length: " + std::to_string(response.body.size()) + "\r\n";
  for (const auto &[name, value] : response.headers) {
    if (name.empty() || name.find_first_of("\r\n") != std::string::npos ||
        value.find_first_of("\r\n") != std::string::npos) {
      continue;
    }
    outgoing += name + ": " + value + "\r\n";
  }
  outgoing += "Connection: close\r\n\r\n";
  if (method != "HEAD") outgoing += response.body;

  // A fresh absolute deadline bounds the whole response write. If the client
  // stops reading and the socket buffers fill, poll() wakes at the deadline
  // and the caller closes the connection, releasing the dispatch worker.
  const auto write_started = Clock::now();
  const auto write_deadline = write_started + std::chrono::seconds(timeout_seconds);
  const SendResult sent = send_all_with_deadline(fd, outgoing, write_deadline, stop_requested);
  if (sent.status == IoStatus::kTimeout) {
    log_write_timeout(timeout_seconds, write_started, sent.bytes_sent, outgoing.size());
  }
}

// Reads, parses and frames one connection. Complete requests matching the
// bypass_dispatch_queue fast path run the handler and write the response on
// this connection's I/O thread. Other complete application requests are handed
// to the shared dispatch queue (one of parallelism_ worker threads runs the
// handler and writes the response); transport/malformed-request responses are
// written directly here. A slow reader never blocks a dispatch worker.
void serve_connection(int fd, int timeout_seconds, DispatchQueue &queue, const HttpServerHooks &hooks,
                      const HttpHandler &handler,
                      const std::function<bool()> &stop_requested) {
  if (stop_requested()) return;
  const int one = 1;
  ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
  const int flags = ::fcntl(fd, F_GETFL, 0);
  if (flags >= 0) ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);

  // One absolute deadline covers the whole request read (headers and body).
  const auto read_started = Clock::now();
  const auto read_deadline = read_started + std::chrono::seconds(timeout_seconds);

  std::string request;
  char buffer[8192];
  bool headers_too_large = false;
  bool read_timed_out = false;
  const char *timeout_phase = "";
  while (request.find("\r\n\r\n") == std::string::npos) {
    if (request.size() > kMaxHeaderBytes) {
      headers_too_large = true;
      break;
    }
    ssize_t n = 0;
    const IoStatus status = recv_with_deadline(fd, buffer, sizeof(buffer), read_deadline, &n, stop_requested);
    if (status == IoStatus::kTimeout) {
      read_timed_out = true;
      timeout_phase = "request_headers";
      break;
    }
    if (status != IoStatus::kOk) break;
    request.append(buffer, static_cast<std::size_t>(n));
  }
  if (read_timed_out) {
    log_timeout(timeout_phase, timeout_seconds, read_started);
    return;
  }
  if (stop_requested()) return;

  HttpResponse response;
  std::string method;
  std::optional<HttpRequest> dispatch_request;
  const std::size_t header_end = request.find("\r\n\r\n");
  if (headers_too_large) {
    response = {413, "application/json", json_error_body("request headers too large")};
  } else if (header_end == std::string::npos) {
    response = {400, "application/json", json_error_body("malformed request")};
  } else {
    const std::string request_line = request.substr(0, request.find("\r\n"));
    const std::size_t first_space = request_line.find(' ');
    const std::size_t second_space =
        first_space == std::string::npos ? std::string::npos : request_line.find(' ', first_space + 1);
    if (first_space == std::string::npos || second_space == std::string::npos) {
      response = {400, "application/json", json_error_body("malformed request line")};
    } else {
      HttpRequest parsed;
      parsed.method = request_line.substr(0, first_space);
      parsed.target = request_line.substr(first_space + 1, second_space - first_space - 1);
      method = parsed.method;

      bool header_error = false;
      std::optional<std::size_t> content_length;
      bool expect_continue = false;
      const std::string headers = request.substr(request.find("\r\n") + 2, header_end - request.find("\r\n") - 2);
      std::size_t line_start = 0;
      while (line_start < headers.size()) {
        const std::size_t line_end = headers.find("\r\n", line_start);
        const std::string line =
            headers.substr(line_start, line_end == std::string::npos ? std::string::npos : line_end - line_start);
        const std::size_t colon = line.find(':');
        if (colon != std::string::npos) {
          const std::string name = to_lower(trim(line.substr(0, colon)));
          const std::string value = trim(line.substr(colon + 1));
          if (!name.empty()) parsed.headers.emplace_back(name, value);
          if (name == "content-length") {
            std::size_t length = 0;
            if (!parse_content_length(value, &length) || (content_length.has_value() && *content_length != length)) {
              header_error = true;
            } else {
              content_length = length;
            }
          } else if (name == "transfer-encoding") {
            // Only identity bodies are supported; JSON clients send Content-Length.
            if (to_lower(value) != "identity") header_error = true;
          } else if (name == "expect" && to_lower(value) == "100-continue") {
            expect_continue = true;
          }
        }
        if (line_end == std::string::npos) break;
        line_start = line_end + 2;
      }

      if (parsed.method != "GET" && parsed.method != "HEAD" && parsed.method != "POST") {
        response = {405, "application/json", json_error_body("method not allowed")};
      } else if (header_error) {
        response = {400, "application/json", json_error_body("invalid request headers")};
      } else if (parsed.method == "POST" && !content_length.has_value()) {
        response = {411, "application/json", json_error_body("Content-Length is required for POST")};
      } else if (content_length.has_value() && *content_length > HttpServer::kMaxBodyBytes) {
        response = {413, "application/json", json_error_body("request body too large")};
      } else {
        if (parsed.method == "POST" && *content_length > 0) {
          if (expect_continue) {
            const SendResult interim = send_all_with_deadline(
                fd, "HTTP/1.1 100 Continue\r\n\r\n", read_deadline, stop_requested);
            if (interim.status == IoStatus::kTimeout) {
              log_timeout("continue_write", timeout_seconds, read_started);
              return;
            }
            if (interim.status != IoStatus::kOk) return;
          }
          const std::size_t body_start = header_end + 4;
          const std::string initial_body = request.substr(body_start);
          if (initial_body.size() >= *content_length) {
            parsed.body = initial_body.substr(0, *content_length);
          } else {
            parsed.body = initial_body;
            parsed.body.reserve(*content_length);
            while (parsed.body.size() < *content_length) {
              const std::size_t remaining = *content_length - parsed.body.size();
              ssize_t n = 0;
              const IoStatus status = recv_with_deadline(
                  fd, buffer, std::min(sizeof(buffer), remaining), read_deadline, &n, stop_requested);
              if (status == IoStatus::kTimeout) {
                read_timed_out = true;
                timeout_phase = "request_body";
                break;
              }
              if (status != IoStatus::kOk) break;
              parsed.body.append(buffer, static_cast<std::size_t>(n));
            }
            if (read_timed_out) {
              log_timeout(timeout_phase, timeout_seconds, read_started);
              return;
            }
            if (parsed.body.size() != *content_length) {
              response = {400, "application/json", json_error_body("request body shorter than Content-Length")};
            }
          }
        }
        if (response.status == 200) dispatch_request = std::move(parsed);
      }
    }
  }

  if (dispatch_request.has_value()) {
    if (hooks.bypass_dispatch_queue && hooks.bypass_dispatch_queue(*dispatch_request)) {
      HttpResponse direct_response;
      try {
        direct_response = handler(*dispatch_request);
      } catch (...) {
        direct_response = {500, "application/json", json_error_body("internal error")};
      }
      write_response(fd, dispatch_request->method, direct_response, timeout_seconds, stop_requested);
      return;
    }
    auto job = std::make_shared<DispatchJob>();
    job->fd = fd;
    job->request = std::move(*dispatch_request);
    bool queued = false;
    {
      std::lock_guard<std::mutex> lock(queue.mutex);
      if (!queue.closed && !stop_requested()) {
        queue.jobs.push_back(job);
        if (hooks.request_enqueued) hooks.request_enqueued();
        queue.cv.notify_one();
        queued = true;
      }
    }
    if (!queued) return;
    std::unique_lock<std::mutex> lock(job->mutex);
    job->cv.wait(lock, [&] { return job->done; });
    return;
  }
  write_response(fd, method, response, timeout_seconds, stop_requested);
}

}  // namespace

void HttpServer::serve(const std::function<bool()> &stop_requested) {
  DispatchQueue queue;
  std::atomic<bool> abort{false};
  auto stop_all = [&]() -> bool {
    return abort.load(std::memory_order_acquire) || (stop_requested && stop_requested());
  };

  std::vector<std::thread> workers;
  workers.reserve(static_cast<std::size_t>(parallelism_));
  struct ConnectionEntry {
    std::thread thread;
    std::shared_ptr<std::atomic<bool>> done;
  };
  std::vector<ConnectionEntry> connections;
  connections.reserve(kMaxConcurrentConnections);
  std::exception_ptr failure;

  try {
    for (int i = 0; i < parallelism_; ++i) {
      workers.emplace_back([this, &queue, &stop_all, i]() {
        for (;;) {
          std::shared_ptr<DispatchJob> job;
          {
            std::unique_lock<std::mutex> lock(queue.mutex);
            queue.cv.wait(lock, [&] { return queue.closed || !queue.jobs.empty(); });
            if (queue.jobs.empty()) return;  // closed and fully drained/cancelled
            job = std::move(queue.jobs.front());
            queue.jobs.pop_front();
            if (hooks_.request_dequeued) hooks_.request_dequeued();
          }
          if (stop_all()) {
            std::lock_guard<std::mutex> lock(job->mutex);
            job->done = true;
            job->cv.notify_all();
            continue;
          }
          HttpResponse response;
          try {
            job->request.dispatch_slot = i;
            response = handler_(job->request);
          } catch (...) {
            response = {500, "application/json", json_error_body("internal error")};
          }
          write_response(job->fd, job->request.method, response, timeout_seconds_, stop_all);
          {
            std::lock_guard<std::mutex> lock(job->mutex);
            job->done = true;
          }
          job->cv.notify_all();
        }
      });
    }

    for (;;) {
      if (stop_all()) break;
      for (auto it = connections.begin(); it != connections.end();) {
        if (it->done->load(std::memory_order_acquire)) {
          if (it->thread.joinable()) it->thread.join();
          it = connections.erase(it);
        } else {
          ++it;
        }
      }
      pollfd descriptor{listen_fd_, POLLIN, 0};
      const int rc = ::poll(&descriptor, 1, 200);
      if (rc < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error(std::string("poll failed: ") + std::strerror(errno));
      }
      if (rc == 0) continue;

      sockaddr_storage peer{};
      socklen_t peer_length = sizeof(peer);
      const int fd = ::accept(listen_fd_, reinterpret_cast<sockaddr *>(&peer), &peer_length);
      if (fd < 0) {
        if (errno == EINTR || errno == ECONNABORTED) continue;
        throw std::runtime_error(std::string("accept failed: ") + std::strerror(errno));
      }
      if (connections.size() >= kMaxConcurrentConnections) {
        std::fprintf(stderr,
                     "http_server: concurrent connection cap reached (%zu); closing accepted connection\n",
                     connections.size());
        std::fflush(stderr);
        ::close(fd);
        continue;
      }
      auto done = std::make_shared<std::atomic<bool>>(false);
      try {
        std::thread thread([fd, done, this, &queue, &stop_all]() {
          serve_connection(fd, timeout_seconds_, queue, hooks_, handler_, stop_all);
          ::close(fd);
          done->store(true, std::memory_order_release);
        });
        connections.push_back(ConnectionEntry{std::move(thread), done});
      } catch (...) {
        ::close(fd);
        throw;
      }
    }
  } catch (...) {
    failure = std::current_exception();
  }

  // Stop accepting, let connection threads finish/cancel their queued jobs
  // (workers stay alive until every connection thread has returned), then
  // close the queue so idle workers exit and all threads are joined.
  abort.store(true, std::memory_order_release);
  queue.cv.notify_all();
  for (auto &connection : connections) {
    if (connection.thread.joinable()) connection.thread.join();
  }
  connections.clear();
  {
    std::lock_guard<std::mutex> lock(queue.mutex);
    queue.closed = true;
  }
  queue.cv.notify_all();
  for (auto &worker : workers) {
    if (worker.joinable()) worker.join();
  }
  if (failure) std::rethrow_exception(failure);
}

}  // namespace ghostane
