#include "http_server.h"

#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace ghostane {
namespace {

std::string http_status_text(int status) {
  switch (status) {
    case 200:
      return "OK";
    case 400:
      return "Bad Request";
    case 404:
      return "Not Found";
    case 405:
      return "Method Not Allowed";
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
  timeval timeout{2, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));

  std::string request;
  char buffer[1024];
  while (request.find("\r\n\r\n") == std::string::npos && request.size() < 8192) {
    const ssize_t n = ::recv(fd, buffer, sizeof(buffer), 0);
    if (n <= 0) break;
    request.append(buffer, static_cast<std::size_t>(n));
  }

  HttpResponse response;
  std::string method;
  const std::size_t header_end = request.find("\r\n\r\n");
  if (header_end == std::string::npos) {
    response = {400, "application/json", R"({"error":"malformed request"})"};
  } else {
    const std::string request_line = request.substr(0, request.find("\r\n"));
    const std::size_t first_space = request_line.find(' ');
    const std::size_t second_space =
        first_space == std::string::npos ? std::string::npos : request_line.find(' ', first_space + 1);
    if (first_space == std::string::npos || second_space == std::string::npos) {
      response = {400, "application/json", R"({"error":"malformed request line"})"};
    } else {
      const HttpRequest parsed{request_line.substr(0, first_space),
                               request_line.substr(first_space + 1, second_space - first_space - 1)};
      method = parsed.method;
      if (parsed.method != "GET" && parsed.method != "HEAD") {
        response = {405, "application/json", R"({"error":"method not allowed"})"};
      } else {
        try {
          response = handler_(parsed);
        } catch (...) {
          response = {500, "application/json", R"({"error":"internal error"})"};
        }
      }
    }
  }

  std::string outgoing = "HTTP/1.1 " + std::to_string(response.status) + " " +
                         http_status_text(response.status) + "\r\n";
  outgoing += "Content-Type: " + response.content_type + "\r\n";
  outgoing += "Content-Length: " + std::to_string(response.body.size()) + "\r\n";
  outgoing += "Connection: close\r\n\r\n";
  if (method != "HEAD") outgoing += response.body;
  send_all(fd, outgoing);
}

}  // namespace ghostane
