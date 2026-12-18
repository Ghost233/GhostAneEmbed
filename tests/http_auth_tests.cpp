// Unit tests for T10 service authentication: API key validation, key-file
// loading, constant-time comparison, the HTTP auth middleware and CLI parsing.
// No model weights or Core ML runtime are required.

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "cli.h"
#include "http_auth.h"
#include "http_server.h"
#include "json.h"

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

char ascii_lower(char c) {
  return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

bool ascii_iequals(const std::string &a, const std::string &b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (ascii_lower(a[i]) != ascii_lower(b[i])) return false;
  }
  return true;
}

struct TempDir {
  std::string path;
  TempDir() {
    const char *tmpdir = std::getenv("TMPDIR");
    std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/ghostane-http-auth-unit-XXXXXX";
    std::vector<char> buffer(pattern.begin(), pattern.end());
    buffer.push_back('\0');
    char *created = ::mkdtemp(buffer.data());
    if (created == nullptr) {
      std::perror("mkdtemp");
      std::exit(2);
    }
    path = created;
  }
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
  std::string file(const std::string &name) const { return path + "/" + name; }
};

void write_text(const std::string &path, const std::string &content) {
  std::ofstream out(path, std::ios::binary);
  out << content;
  if (!out) {
    std::perror("write_text");
    std::exit(2);
  }
}

ghostane::HttpRequest make_request(
    const std::string &method, const std::string &target,
    std::vector<std::pair<std::string, std::string>> headers = {}) {
  ghostane::HttpRequest request;
  request.method = method;
  request.target = target;
  request.headers = std::move(headers);
  return request;
}

bool has_response_header(const ghostane::HttpResponse &response, const std::string &name,
                         const std::string &value) {
  for (const auto &[key, header_value] : response.headers) {
    if (ascii_iequals(key, name) && header_value == value) return true;
  }
  return false;
}

bool is_json_error(const std::string &body) {
  std::string error;
  const auto parsed = ghostane::json::parse(body, &error);
  if (!parsed || parsed->type != ghostane::json::Value::Type::Object) return false;
  const auto *value = parsed->find("error");
  return value != nullptr && value->type == ghostane::json::Value::Type::String && !value->string.empty();
}

bool is_unauthorized_response(const ghostane::HttpResponse &response) {
  return response.status == 401 && response.content_type == "application/json" &&
         has_response_header(response, "WWW-Authenticate", "Bearer") &&
         is_json_error(response.body);
}

void test_constant_time_and_key_validation() {
  std::printf("\n[constant-time comparison and key token validation]\n");
  check(ghostane::constant_time_equal("", ""), "empty credentials compare equal");
  check(ghostane::constant_time_equal("t10-secret-key", "t10-secret-key"),
        "identical keys compare equal");
  check(!ghostane::constant_time_equal("t10-secret-key", "t10-secret-keY"),
        "single differing byte is rejected");
  check(!ghostane::constant_time_equal("t10-secret-key", "t10-secret-key "),
        "trailing byte is rejected");
  check(!ghostane::constant_time_equal("short", "a-longer-candidate"),
        "different lengths are rejected");
  check(!ghostane::constant_time_equal("prefix", "prefix-suffix"),
        "prefix of a key is rejected");
  const char embedded_nul[] = {'a', '\0', 'b'};
  check(!ghostane::constant_time_equal(std::string_view(embedded_nul, 3), std::string_view("a\0c", 3)),
        "embedded NUL bytes are compared rather than truncated");
  check(!ghostane::constant_time_equal("", "x"), "empty against non-empty is rejected");

  check(ghostane::is_valid_api_key("t10-secret-key"), "plain token is a valid key");
  check(ghostane::is_valid_api_key("sk_123.abc-DEF~+/=456"), "visible ASCII token punctuation is valid");
  check(!ghostane::is_valid_api_key(""), "empty key is invalid");
  check(!ghostane::is_valid_api_key(" "), "space-only key is invalid");
  check(!ghostane::is_valid_api_key("two words"), "key containing a space is invalid");
  check(!ghostane::is_valid_api_key("tab\tkey"), "key containing a tab is invalid");
  check(!ghostane::is_valid_api_key("line\nbreak"), "key containing a newline is invalid");
  check(!ghostane::is_valid_api_key("cr\rkey"), "key containing a carriage return is invalid");
  check(!ghostane::is_valid_api_key(std::string("nul\0byte", 8)), "key containing NUL is invalid");
  check(!ghostane::is_valid_api_key("del\x7fkey"), "key containing DEL is invalid");
  check(!ghostane::is_valid_api_key("ctl\x01key"), "key containing a control byte is invalid");
}

void test_key_file_loading() {
  std::printf("\n[API key file loading]\n");
  TempDir temp;
  {
    const std::string path = temp.file("keys.txt");
    write_text(path, "# comment line\n\n  first-key  \r\n\tsecond-key\t\n# another comment\nthird.key~\n");
    const auto loaded = ghostane::load_api_key_file(path);
    check(loaded.ok(), "valid key file loads successfully");
    check(loaded.keys.size() == 3, "key file keeps every non-empty non-comment line");
    check(loaded.keys.size() == 3 && loaded.keys[0] == "first-key" && loaded.keys[1] == "second-key" &&
              loaded.keys[2] == "third.key~",
          "key file trims surrounding whitespace/CR and ignores comments and blank lines");
  }
  {
    const std::string path = temp.file("empty.txt");
    write_text(path, "");
    const auto loaded = ghostane::load_api_key_file(path);
    check(!loaded.ok() && loaded.keys.empty(),
          "zero-byte key file is rejected with no keys returned");
    check(has(loaded.error, "API key file") && has(loaded.error, "no usable keys"),
          "empty key file error identifies the file and missing usable keys");
    check(has(loaded.error, path), "empty key file error names the path for diagnosis");
  }
  {
    const std::string path = temp.file("comments.txt");
    write_text(path, "# only comments\n   \n\t# indented comment\r\n\n");
    const auto loaded = ghostane::load_api_key_file(path);
    check(!loaded.ok() && loaded.keys.empty(),
          "comment/blank-only key file is rejected with no keys returned");
    check(has(loaded.error, "no usable keys"), "comments-only key file reports no usable keys");
  }
  {
    const std::string line_with_secret = "bad key material-t10-never-print";
    const std::string path = temp.file("invalid-token.txt");
    write_text(path, std::string("valid-first-key\n") + line_with_secret + "\n");
    const auto loaded = ghostane::load_api_key_file(path);
    check(!loaded.ok() && loaded.keys.empty(), "file line containing whitespace inside a key is rejected");
    check(has(loaded.error, "line 2"), "invalid key file error names the offending line number");
    check(!has(loaded.error, "t10-never-print") && !has(loaded.error, line_with_secret),
          "invalid key file error never echoes the rejected key material");
  }
  {
    const std::string path = temp.file("invalid-control.txt");
    write_text(path, "bad\x01control-secret-t10\n");
    const auto loaded = ghostane::load_api_key_file(path);
    check(!loaded.ok() && loaded.keys.empty(), "file line containing a control byte is rejected");
    check(!has(loaded.error, "control-secret-t10"),
          "control-byte rejection error never echoes key material");
  }
  {
    const std::string path = temp.file("does-not-exist.txt");
    const auto loaded = ghostane::load_api_key_file(path);
    check(!loaded.ok() && loaded.keys.empty(), "missing key file is rejected");
    check(has(loaded.error, "cannot read API key file") && has(loaded.error, path),
          "missing key file error names the path and failure");
  }
  {
    const auto loaded = ghostane::load_api_key_file(temp.path);
    check(!loaded.ok() && loaded.keys.empty(), "directory passed as key file is rejected");
    check(has(loaded.error, "not a regular file"),
          "directory key file error explains that the path is not a regular file");
  }
}

void test_middleware_disabled() {
  std::printf("\n[auth middleware: disabled]\n");
  const ghostane::HttpAuthMiddleware auth;
  check(!auth.enabled() && auth.key_count() == 0, "no configured keys leaves authentication disabled");
  const std::vector<std::tuple<std::string, std::string, std::vector<std::pair<std::string, std::string>>>> requests = {
      {"POST", "/v1/embeddings", {}},
      {"POST", "/v1/embeddings", {{"Authorization", "Bearer wrong-key"}}},
      {"GET", "/props", {}},
      {"GET", "/v1/models", {}},
      {"POST", "/tokenize", {}},
      {"POST", "/detokenize", {}},
      {"GET", "/health", {}},
      {"GET", "/does-not-exist", {}},
  };
  for (const auto &[method, target, headers] : requests) {
    const auto response = auth.authorize(make_request(method, target, headers));
    check(!response.has_value(), "disabled auth allows " + method + " " + target +
                                     (headers.empty() ? " without credentials" : " with arbitrary header"));
  }
}

void test_middleware_enabled() {
  std::printf("\n[auth middleware: enabled]\n");
  const std::string key = "inline-test-key-a1b2c3";
  const ghostane::HttpAuthMiddleware auth({key});
  check(auth.enabled() && auth.key_count() == 1, "configured key enables authentication");

  // Positive: standard Authorization: Bearer <key>, scheme case-insensitive.
  for (const std::string &value : {std::string("Bearer ") + key, std::string("bearer ") + key,
                                   std::string("BEARER ") + key, std::string("Bearer   ") + key,
                                   std::string("Bearer\t") + key}) {
    const auto response = auth.authorize(make_request("POST", "/v1/embeddings", {{"Authorization", value}}));
    check(!response.has_value(), "valid Authorization header value '" +
                                     std::string(value.rfind("Bearer   ", 0) == 0 ? "Bearer <OWS><key>" : value.rfind("Bearer\t", 0) == 0 ? "Bearer<TAB><key>" : value.substr(0, 6) + "<key>") +
                                     "' is authorized");
  }
  {
    const auto response =
        auth.authorize(make_request("GET", "/props", {{"authorization", std::string("Bearer ") + key}}));
    check(!response.has_value(), "header name matching is case-insensitive while server names are lowercase");
  }
  {
    const auto response =
        auth.authorize(make_request("GET", "/props", {{"Authorization", std::string("Bearer ") + key}}));
    check(!response.has_value(), "canonical mixed-case Authorization header name is accepted");
  }

  // Negative responses are uniform 401 + WWW-Authenticate + JSON error, no key echo.
  struct Negative {
    std::string label;
    ghostane::HttpRequest request;
  };
  std::vector<Negative> negatives;
  negatives.push_back({"POST /v1/embeddings without Authorization", make_request("POST", "/v1/embeddings")});
  negatives.push_back({"POST /v1/embeddings with wrong Bearer key",
                       make_request("POST", "/v1/embeddings", {{"Authorization", "Bearer wrong-test-key-000000"}})});
  negatives.push_back({"POST /v1/embeddings with key prefix",
                       make_request("POST", "/v1/embeddings", {{"Authorization", "Bearer inline-test-key-a1b2c"}})});
  negatives.push_back({"POST /v1/embeddings with uppercase key",
                       make_request("POST", "/v1/embeddings", {{"Authorization", "Bearer INLINE-TEST-KEY-A1B2C3"}})});
  negatives.push_back({"POST /v1/embeddings with Basic scheme",
                       make_request("POST", "/v1/embeddings", {{"Authorization", "Basic aW5saW5lLXRlc3Qta2V5"}})});
  negatives.push_back({"POST /v1/embeddings with raw key without scheme",
                       make_request("POST", "/v1/embeddings", {{"Authorization", key}})});
  negatives.push_back({"POST /v1/embeddings with empty Bearer token",
                       make_request("POST", "/v1/embeddings", {{"Authorization", "Bearer "}})});
  negatives.push_back({"POST /v1/embeddings with scheme only",
                       make_request("POST", "/v1/embeddings", {{"Authorization", "Bearer"}})});
  negatives.push_back({"POST /v1/embeddings with empty Authorization value",
                       make_request("POST", "/v1/embeddings", {{"Authorization", ""}})});
  negatives.push_back({"POST /v1/embeddings with duplicate Authorization headers",
                       make_request("POST", "/v1/embeddings",
                                    {{"Authorization", std::string("Bearer ") + key},
                                     {"Authorization", "Bearer wrong-test-key-000000"}})});
  negatives.push_back({"POST /v1/embeddings with two valid Authorization headers",
                       make_request("POST", "/v1/embeddings",
                                    {{"Authorization", std::string("Bearer ") + key},
                                     {"Authorization", std::string("Bearer ") + key}})});
  negatives.push_back({"POST /v1/embeddings with x-api-key only",
                       make_request("POST", "/v1/embeddings", {{"x-api-key", key}})});
  negatives.push_back({"GET /props without Authorization", make_request("GET", "/props")});
  negatives.push_back({"GET /v1/models without Authorization", make_request("GET", "/v1/models")});
  negatives.push_back({"POST /tokenize without Authorization", make_request("POST", "/tokenize")});
  negatives.push_back({"POST /detokenize without Authorization", make_request("POST", "/detokenize")});
  negatives.push_back({"GET /unknown path without Authorization", make_request("GET", "/not-a-route")});
  negatives.push_back({"POST /health without Authorization", make_request("POST", "/health")});
  negatives.push_back({"GET /healthz without Authorization", make_request("GET", "/healthz")});
  negatives.push_back({"GET /health/ without Authorization", make_request("GET", "/health/")});
  negatives.push_back({"GET /v1/embeddings without Authorization", make_request("GET", "/v1/embeddings")});

  std::string baseline_body;
  for (const auto &negative : negatives) {
    const auto response = auth.authorize(negative.request);
    const bool rejected = response.has_value() && is_unauthorized_response(*response);
    check(rejected, negative.label + " is rejected with 401 + WWW-Authenticate: Bearer + JSON error");
    if (response.has_value()) {
      if (baseline_body.empty()) baseline_body = response->body;
      check(response->body == baseline_body,
            negative.label + " uses the same error body (no credential oracle)");
      check(!has(response->body, key) && !has(response->body, "wrong-test-key-000000") &&
                !has(response->body, "aW5saW5lLXRlc3Qta2V5"),
            negative.label + " response never echoes supplied or configured credentials");
      check(!has_response_header(*response, "WWW-Authenticate", "Basic"),
            negative.label + " advertises only Bearer authentication");
    }
  }

  // Public readiness probe: GET/HEAD /health ignores credentials entirely.
  for (const auto &request : {make_request("GET", "/health"),
                              make_request("HEAD", "/health"),
                              make_request("GET", "/health?probe=1"),
                              make_request("GET", "/health", {{"Authorization", "Bearer wrong-key"}}),
                              make_request("GET", "/health", {{"Authorization", "Bearer " + key}})}) {
    check(!auth.authorize(request).has_value(), "public readiness probe " + request.method + " " + request.target +
                                                    " bypasses API key authentication");
  }

  // Multiple keys: every configured key works, comparison never short-circuits on first mismatch.
  const std::string second = "second-test-key-9z8y7x";
  const ghostane::HttpAuthMiddleware multi({key, second});
  check(multi.enabled() && multi.key_count() == 2, "two configured keys are both retained");
  check(!multi.authorize(make_request("POST", "/v1/embeddings", {{"Authorization", std::string("Bearer ") + key}})).has_value(),
        "first configured key is accepted when multiple keys exist");
  check(!multi.authorize(make_request("POST", "/v1/embeddings", {{"Authorization", std::string("Bearer ") + second}})).has_value(),
        "second configured key is accepted when multiple keys exist");
  const auto multi_bad =
      multi.authorize(make_request("POST", "/v1/embeddings", {{"Authorization", "Bearer neither-key-valid"}}));
  check(multi_bad.has_value() && is_unauthorized_response(*multi_bad),
        "unknown key is rejected when multiple keys exist");
  check(multi_bad && !has(multi_bad->body, key) && !has(multi_bad->body, second),
        "multi-key rejection never echoes any configured key");
}

void test_cli_api_key_options() {
  std::printf("\n[CLI --api-key / --api-key-file]\n");
  {
    const auto parsed = ghostane::parse_cli({"--api-key", "t10-cli-secret"});
    check(parsed.ok(), "single --api-key parses successfully");
    check(parsed.options.api_keys.size() == 1 && parsed.options.api_keys[0] == "t10-cli-secret",
          "--api-key stores the supplied key");
    check(parsed.options.api_key_file.empty(), "--api-key leaves the key-file option unset");
  }
  {
    const auto parsed = ghostane::parse_cli({"--api-key=t10-equals-secret"});
    check(parsed.ok() && parsed.options.api_keys.size() == 1 &&
              parsed.options.api_keys[0] == "t10-equals-secret",
          "--api-key=<key> equals form is accepted");
  }
  {
    const auto parsed = ghostane::parse_cli({"--api-key", "first-cli-key", "--api-key", "second-cli-key"});
    check(parsed.ok() && parsed.options.api_keys.size() == 2 && parsed.options.api_keys[0] == "first-cli-key" &&
              parsed.options.api_keys[1] == "second-cli-key",
          "repeated --api-key accumulates multiple keys");
  }
  {
    const auto parsed = ghostane::parse_cli({"--api-key-file", "/tmp/t10-keys.txt"});
    check(parsed.ok(), "--api-key-file parses successfully");
    check(parsed.options.api_key_file == "/tmp/t10-keys.txt" && parsed.options.api_keys.empty(),
          "--api-key-file stores the file path without reading it during parsing");
  }
  {
    const auto parsed = ghostane::parse_cli({"--api-key-file=/tmp/t10-keys-equals.txt"});
    check(parsed.ok() && parsed.options.api_key_file == "/tmp/t10-keys-equals.txt",
          "--api-key-file=<path> equals form is accepted");
  }
  {
    const auto parsed = ghostane::parse_cli({"--api-key", "combined-key", "--api-key-file", "/tmp/t10-keys.txt"});
    check(parsed.ok() && parsed.options.api_keys.size() == 1 && parsed.options.api_keys[0] == "combined-key" &&
              parsed.options.api_key_file == "/tmp/t10-keys.txt",
          "--api-key and --api-key-file can be combined");
  }
  {
    const auto parsed = ghostane::parse_cli({"--api-key"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "--api-key") && has(parsed.error, "value"),
          "missing --api-key value is a usage error (exit 2) naming the option");
  }
  {
    const auto parsed = ghostane::parse_cli({"--api-key", "--model", "some-model"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "--api-key") && has(parsed.error, "value"),
          "--api-key followed by another option is rejected as a missing value");
  }
  {
    const auto parsed = ghostane::parse_cli({"--api-key", ""});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "--api-key") && has(parsed.error, "value"),
          "empty --api-key value is a usage error (exit 2)");
  }
  {
    const auto parsed = ghostane::parse_cli({"--api-key="});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "--api-key") && has(parsed.error, "value"),
          "empty --api-key= value is a usage error (exit 2)");
  }
  {
    const std::string secret = "t10-cli-secret-with space";
    const auto parsed = ghostane::parse_cli({"--api-key", secret});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "invalid value for '--api-key'"),
          "--api-key value containing whitespace is rejected as an invalid key");
    check(!has(parsed.error, "t10-cli-secret-with") && !has(parsed.error, " space"),
          "invalid --api-key error never echoes the supplied secret");
  }
  {
    const std::string secret = "t10-newline-secret\nsecond-line";
    const auto parsed = ghostane::parse_cli({"--api-key", secret});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "invalid value for '--api-key'"),
          "--api-key value containing a newline is rejected as an invalid key");
    check(!has(parsed.error, "t10-newline-secret") && !has(parsed.error, "second-line"),
          "newline-containing --api-key error never echoes any part of the key");
  }
  {
    const auto parsed = ghostane::parse_cli({"--api-key", "  "});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "invalid value for '--api-key'") &&
              !has(parsed.error, "   "),
          "whitespace-only --api-key is rejected without echoing the raw value");
  }
  {
    const auto parsed = ghostane::parse_cli({"--api-key-file"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "--api-key-file") &&
              has(parsed.error, "value"),
          "missing --api-key-file path is a usage error (exit 2)");
  }
  {
    const auto parsed = ghostane::parse_cli({"--api-key-file", ""});
    const auto parsed_equals = ghostane::parse_cli({"--api-key-file="});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "--api-key-file") &&
              has(parsed.error, "value") && !parsed_equals.ok() && parsed_equals.error_exit_code == 2 &&
              has(parsed_equals.error, "--api-key-file"),
          "empty --api-key-file path is a usage error (exit 2)");
  }
  {
    const auto parsed = ghostane::parse_cli(
        {"--api-key-file", "/tmp/first-keys.txt", "--api-key-file", "/tmp/second-keys.txt"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "--api-key-file") &&
              has(parsed.error, "more than once"),
          "duplicate --api-key-file is rejected as a usage error");
  }
  {
    const auto parsed = ghostane::parse_cli({"--api-key-extra=t10-unknown-secret-value"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "unknown option"),
          "unknown option sharing the --api-key prefix is rejected");
    check(!has(parsed.error, "t10-unknown-secret-value"),
          "unknown --api-key-prefixed option error redacts its value");
  }
  {
    const auto parsed = ghostane::parse_cli({"--api-key", "t10-nonserving-secret", "--self-check", "-m", "model"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "only valid in serving mode"),
          "--api-key is rejected with --self-check");
    check(!has(parsed.error, "t10-nonserving-secret"),
          "--self-check --api-key error never echoes the secret");
  }
  {
    const auto parsed = ghostane::parse_cli(
        {"--api-key-file", "/tmp/t10-nonserving-keys.txt", "--chunk-state-check", "cases.json"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "only valid in serving mode"),
          "--api-key-file is rejected with --chunk-state-check");
  }
  {
    const std::string help = ghostane::help_text();
    check(has(help, "--api-key <key>"), "--help lists --api-key <key>");
    check(has(help, "--api-key-file <path>"), "--help lists --api-key-file <path>");
    check(has(help, "Authorization: Bearer"), "--help documents the Bearer authorization header");
    check(has(help, "WWW-Authenticate: Bearer") && has(help, "401"),
          "--help documents the 401 challenge response");
    check(has(help, "/health") && has(help, "public"),
          "--help states that the /health probe stays public");
  }
  {
    const auto parsed = ghostane::parse_cli({"--api-key", "t10-repeat-secret-123", "t10-repeat-secret-123"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "unexpected argument"),
          "unexpected positional argument after --api-key is a usage error");
    check(!has(parsed.error, "t10-repeat-secret-123"),
          "unexpected argument that repeats a configured key is redacted");
  }
  {
    const auto parsed = ghostane::parse_cli({"--api-key=-t10-dash-key", "-t10-dash-key"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "unknown option"),
          "unknown option matching a configured dash-prefixed key is rejected");
    check(!has(parsed.error, "-t10-dash-key"),
          "unknown option that repeats a configured key is redacted");
  }
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_constant_time_and_key_validation();
  test_key_file_loading();
  test_middleware_disabled();
  test_middleware_enabled();
  test_cli_api_key_options();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
