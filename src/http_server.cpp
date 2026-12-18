#include "http_server.h"

#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <utility>

namespace ghostane {
namespace {

constexpr std::size_t kMaxHeaderBytes = 16384;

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

bool send_all(int fd, const std::string &data) {
  std::size_t sent = 0;
  while (sent < data.size()) {
    const ssize_t written = ::send(fd, data.data() + sent, data.size() - sent, 0);
    if (written <= 0) {
      if (written < 0 && errno == EINTR) continue;
      return false;
    }
    sent += static_cast<std::size_t>(written);
  }
  return true;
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

HttpServer::HttpServer(std::string host, std::uint16_t port, HttpHandler handler)
    : host_(std::move(host)), port_(port), handler_(std::move(handler)) {}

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

void HttpServer::serve(const std::function<bool()> &stop_requested) {
  while (!stop_requested()) {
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
    handle_connection(fd);
    ::close(fd);
  }
}

void HttpServer::handle_connection(int fd) {
  const int one = 1;
  ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
  timeval timeout{10, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));

  std::string request;
  char buffer[8192];
  bool headers_too_large = false;
  while (request.find("\r\n\r\n") == std::string::npos) {
    if (request.size() > kMaxHeaderBytes) {
      headers_too_large = true;
      break;
    }
    const ssize_t n = ::recv(fd, buffer, sizeof(buffer), 0);
    if (n <= 0) break;
    request.append(buffer, static_cast<std::size_t>(n));
  }

  HttpResponse response;
  std::string method;
  const std::size_t header_end = request.find("\r\n\r\n");
  if (headers_too_large) {
    response = {413, "application/json", R"({"error":"request headers too large"})"};
  } else if (header_end == std::string::npos) {
    response = {400, "application/json", R"({"error":"malformed request"})"};
  } else {
    const std::string request_line = request.substr(0, request.find("\r\n"));
    const std::size_t first_space = request_line.find(' ');
    const std::size_t second_space =
        first_space == std::string::npos ? std::string::npos : request_line.find(' ', first_space + 1);
    if (first_space == std::string::npos || second_space == std::string::npos) {
      response = {400, "application/json", R"({"error":"malformed request line"})"};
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
        response = {405, "application/json", R"({"error":"method not allowed"})"};
      } else if (header_error) {
        response = {400, "application/json", R"({"error":"invalid request headers"})"};
      } else if (parsed.method == "POST" && !content_length.has_value()) {
        response = {411, "application/json", R"({"error":"Content-Length is required for POST"})"};
      } else if (content_length.has_value() && *content_length > kMaxBodyBytes) {
        response = {413, "application/json", R"({"error":"request body too large"})"};
      } else {
        if (parsed.method == "POST" && *content_length > 0) {
          if (expect_continue) {
            const char *proceed = "HTTP/1.1 100 Continue\r\n\r\n";
            send_all(fd, std::string(proceed));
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
              const ssize_t n = ::recv(fd, buffer, std::min(sizeof(buffer), remaining), 0);
              if (n <= 0) break;
              parsed.body.append(buffer, static_cast<std::size_t>(n));
            }
            if (parsed.body.size() != *content_length) {
              response = {400, "application/json", R"({"error":"request body shorter than Content-Length"})"};
            }
          }
        }
        if (response.status == 200) {
          try {
            response = handler_(parsed);
          } catch (...) {
            response = {500, "application/json", R"({"error":"internal error"})"};
          }
        }
      }
    }
  }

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
  send_all(fd, outgoing);
}

}  // namespace ghostane
