#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "http_server.h"

namespace ghostane {

// A CLI/file API key must be a non-empty single token: no ASCII whitespace or
// control bytes, so it can be carried verbatim as an HTTP Bearer credential and
// as one trimmed line of a key file.
bool is_valid_api_key(std::string_view key);

// Constant-time equality: the loop never exits early on content and touches
// every byte of both inputs (padded to the longer length). No byte value
// influences control flow; the iteration count depends only on the lengths.
bool constant_time_equal(std::string_view a, std::string_view b);

struct ApiKeyFileResult {
  std::vector<std::string> keys;
  // Safe startup diagnostic: names the path and line number, never key material.
  std::string error;
  bool ok() const { return error.empty(); }
};

// Loads API keys from a UTF-8/ASCII text file: one key per line, surrounding
// spaces/tabs/CR/LF trimmed, empty lines and lines starting with '#' ignored.
// Missing/unreadable/non-regular files, invalid key lines and files without a
// usable key are rejected. Keys are cleared on any error.
ApiKeyFileResult load_api_key_file(const std::string &path);

// HTTP API-key authentication middleware (llama-server compatible subset):
//   - disabled (no configured keys): every request is allowed unchanged;
//   - enabled: GET/HEAD /health stays public for readiness probes; every other
//     request must carry exactly one "Authorization: Bearer <key>" header whose
//     token matches a configured key in constant time. Everything else is
//     rejected with HTTP 401, "WWW-Authenticate: Bearer", and a fixed JSON error
//     body that never echoes credentials.
class HttpAuthMiddleware {
 public:
  explicit HttpAuthMiddleware(std::vector<std::string> keys = {});

  bool enabled() const { return !keys_.empty(); }
  std::size_t key_count() const { return keys_.size(); }

  // Returns nullopt when the request may proceed; otherwise the 401 response.
  std::optional<HttpResponse> authorize(const HttpRequest &request) const;

 private:
  std::vector<std::string> keys_;
};

}  // namespace ghostane
