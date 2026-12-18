#include "http_auth.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <utility>

namespace ghostane {
namespace {

constexpr char kUnauthorizedBody[] = R"({"error":"missing or invalid API key"})";

bool is_ascii_space(char c) {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}

char ascii_lower(char c) {
  return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

bool ascii_iequals(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (ascii_lower(a[i]) != ascii_lower(b[i])) return false;
  }
  return true;
}

std::string_view trim_ascii_space(std::string_view value) {
  std::size_t begin = 0;
  std::size_t end = value.size();
  while (begin < end && is_ascii_space(value[begin])) ++begin;
  while (end > begin && is_ascii_space(value[end - 1])) --end;
  return value.substr(begin, end - begin);
}

HttpResponse unauthorized_response() {
  HttpResponse response;
  response.status = 401;
  response.content_type = "application/json";
  response.body = kUnauthorizedBody;
  response.headers.emplace_back("WWW-Authenticate", "Bearer");
  return response;
}

bool is_public_readiness_probe(const HttpRequest &request) {
  if (request.method != "GET" && request.method != "HEAD") return false;
  return request.path() == "/health";
}

}  // namespace

bool is_valid_api_key(std::string_view key) {
  if (key.empty()) return false;
  for (const char c : key) {
    const unsigned char byte = static_cast<unsigned char>(c);
    if (byte <= 0x20 || byte == 0x7f) return false;
  }
  return true;
}

bool constant_time_equal(std::string_view a, std::string_view b) {
  const std::size_t max_length = std::max(a.size(), b.size());
  std::size_t diff = a.size() ^ b.size();
  const unsigned char *const left = reinterpret_cast<const unsigned char *>(a.data());
  const unsigned char *const right = reinterpret_cast<const unsigned char *>(b.data());
  for (std::size_t i = 0; i < max_length; ++i) {
    const unsigned char l = i < a.size() ? left[i] : 0;
    const unsigned char r = i < b.size() ? right[i] : 0;
    diff |= static_cast<std::size_t>(static_cast<unsigned char>(l ^ r));
  }
  return diff == 0;
}

ApiKeyFileResult load_api_key_file(const std::string &path) {
  ApiKeyFileResult result;
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    result.error = "cannot read API key file '" + path + "': " + std::strerror(errno);
    return result;
  }
  struct stat info {};
  if (::fstat(fd, &info) != 0) {
    result.error = "cannot read API key file '" + path + "': " + std::strerror(errno);
    ::close(fd);
    return result;
  }
  if (!S_ISREG(info.st_mode)) {
    result.error = "API key file '" + path + "' is not a regular file";
    ::close(fd);
    return result;
  }
  std::string content;
  char buffer[4096];
  for (;;) {
    const ssize_t n = ::read(fd, buffer, sizeof(buffer));
    if (n > 0) {
      content.append(buffer, static_cast<std::size_t>(n));
      continue;
    }
    if (n == 0) break;
    if (errno == EINTR) continue;
    result.error = "cannot read API key file '" + path + "': " + std::strerror(errno);
    ::close(fd);
    return result;
  }
  ::close(fd);

  std::vector<std::string> keys;
  std::size_t line_number = 0;
  std::size_t start = 0;
  while (start <= content.size()) {
    ++line_number;
    const std::size_t newline = content.find('\n', start);
    const std::size_t length = newline == std::string::npos ? content.size() - start : newline - start;
    const std::string_view trimmed = trim_ascii_space(std::string_view(content).substr(start, length));
    if (!trimmed.empty() && trimmed.front() != '#') {
      if (!is_valid_api_key(trimmed)) {
        result.error = "invalid API key in file '" + path + "' at line " + std::to_string(line_number) +
                       ": keys must be non-empty single tokens without whitespace or control characters";
        return result;
      }
      keys.emplace_back(trimmed);
    }
    if (newline == std::string::npos) break;
    start = newline + 1;
  }
  if (keys.empty()) {
    result.error = "API key file '" + path + "' contains no usable keys";
    return result;
  }
  result.keys = std::move(keys);
  return result;
}

HttpAuthMiddleware::HttpAuthMiddleware(std::vector<std::string> keys) : keys_(std::move(keys)) {}

std::optional<HttpResponse> HttpAuthMiddleware::authorize(const HttpRequest &request) const {
  if (keys_.empty()) return std::nullopt;
  if (is_public_readiness_probe(request)) return std::nullopt;

  std::size_t authorization_count = 0;
  std::string_view authorization_value;
  for (const auto &[name, value] : request.headers) {
    if (ascii_iequals(name, "authorization")) {
      ++authorization_count;
      authorization_value = value;
    }
  }
  if (authorization_count != 1) return unauthorized_response();

  // RFC 7235: auth-scheme is case-insensitive and followed by one or more
  // spaces/tabs before the credential. Reject anything that is not Bearer.
  std::string_view remaining = trim_ascii_space(authorization_value);
  const std::size_t scheme_end = remaining.find_first_of(" \t");
  if (scheme_end == std::string_view::npos || !ascii_iequals(remaining.substr(0, scheme_end), "bearer")) {
    return unauthorized_response();
  }
  remaining = trim_ascii_space(remaining.substr(scheme_end));
  if (remaining.empty()) return unauthorized_response();

  bool matched = false;
  for (const std::string &key : keys_) {
    // No short-circuit: every configured key is compared for every request.
    matched = constant_time_equal(remaining, key) | matched;
  }
  if (!matched) return unauthorized_response();
  return std::nullopt;
}

}  // namespace ghostane
