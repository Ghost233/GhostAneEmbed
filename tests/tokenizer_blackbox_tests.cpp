// Black-box acceptance tests for the native Gemma tokenizer endpoints (T02).
//
// The real service process is driven through its public CLI and HTTP
// interfaces. Expected token ids, raw pieces and decoded text come from the
// pinned official google/embeddinggemma-2 tokenizer reference in
// tools/gemma_tokenizer_reference/cases.json; no expectation is invented here.

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include "json.h"

extern char **environ;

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

std::string make_temp_path() {
  const char *tmpdir = std::getenv("TMPDIR");
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/ghostane-tok-test-XXXXXX";
  std::vector<char> buffer(pattern.begin(), pattern.end());
  buffer.push_back('\0');
  const int fd = ::mkstemp(buffer.data());
  if (fd < 0) {
    std::perror("mkstemp");
    std::exit(2);
  }
  ::close(fd);
  return std::string(buffer.data());
}

std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

bool gguf_has_tensors(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  char header[24] = {};
  in.read(header, sizeof(header));
  if (in.gcount() != static_cast<std::streamsize>(sizeof(header)) || std::memcmp(header, "GGUF", 4) != 0) return false;
  std::uint64_t tensor_count = 0;
  for (int i = 7; i >= 0; --i) tensor_count = (tensor_count << 8) | static_cast<unsigned char>(header[8 + i]);
  return tensor_count > 0;
}

void write_file(const std::string &path, const std::string &content) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
}

struct Child {
  pid_t pid = -1;
  std::string output_path;
};

Child spawn_child(const std::string &exe, const std::vector<std::string> &args) {
  Child child;
  child.output_path = make_temp_path();
  const int out_fd = ::open(child.output_path.c_str(), O_WRONLY | O_TRUNC);
  if (out_fd < 0) {
    std::perror("open");
    std::exit(2);
  }

  std::vector<std::string> storage;
  storage.push_back(exe);
  storage.insert(storage.end(), args.begin(), args.end());
  std::vector<char *> argv;
  for (std::string &value : storage) argv.push_back(value.data());
  argv.push_back(nullptr);

  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_adddup2(&actions, out_fd, STDOUT_FILENO);
  posix_spawn_file_actions_adddup2(&actions, out_fd, STDERR_FILENO);
  posix_spawn_file_actions_addclose(&actions, out_fd);

  const int rc = posix_spawn(&child.pid, exe.c_str(), &actions, nullptr, argv.data(), environ);
  posix_spawn_file_actions_destroy(&actions);
  ::close(out_fd);
  if (rc != 0) {
    std::fprintf(stderr, "cannot spawn %s: %s\n", exe.c_str(), std::strerror(rc));
    std::exit(2);
  }
  return child;
}

int wait_for_exit(pid_t pid, int timeout_ms) {
  constexpr int kStepMs = 20;
  int waited = 0;
  int status = 0;
  for (;;) {
    const pid_t result = ::waitpid(pid, &status, WNOHANG);
    if (result == pid) return status;
    if (result < 0 && errno != EINTR) return -1;
    if (waited >= timeout_ms) {
      ::kill(pid, SIGKILL);
      ::waitpid(pid, &status, 0);
      return status;
    }
    ::usleep(kStepMs * 1000);
    waited += kStepMs;
  }
}

int stop_child(Child &child) {
  if (child.pid <= 0) return -1;
  ::kill(child.pid, SIGTERM);
  const int status = wait_for_exit(child.pid, 5000);
  child.pid = -1;
  return status;
}

struct Capture {
  int status = -1;
  std::string output;
};

Capture run_capture(const std::string &exe, const std::vector<std::string> &args, int timeout_ms = 15000) {
  Child child = spawn_child(exe, args);
  const int status = wait_for_exit(child.pid, timeout_ms);
  child.pid = -1;
  Capture capture{status, read_file(child.output_path)};
  ::unlink(child.output_path.c_str());
  return capture;
}

bool exited_ok(int status) { return WIFEXITED(status) && WEXITSTATUS(status) == 0; }

std::uint16_t reserve_free_port() {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  if (::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
    std::perror("bind");
    std::exit(2);
  }
  socklen_t length = sizeof(addr);
  ::getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &length);
  const std::uint16_t port = ntohs(addr.sin_port);
  ::close(fd);
  return port;
}

bool try_connect(std::uint16_t port, int timeout_ms) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return false;
  ::fcntl(fd, F_SETFL, ::fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  bool connected = false;
  if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0) {
    connected = true;
  } else if (errno == EINPROGRESS) {
    pollfd descriptor{fd, POLLOUT, 0};
    if (::poll(&descriptor, 1, timeout_ms) > 0) {
      int error = 0;
      socklen_t length = sizeof(error);
      ::getsockopt(fd, SOL_SOCKET, SO_ERROR, &error, &length);
      connected = error == 0;
    }
  }
  ::close(fd);
  return connected;
}

bool port_accepting(std::uint16_t port, int timeout_ms) {
  constexpr int kStepMs = 20;
  int waited = 0;
  while (waited <= timeout_ms) {
    if (try_connect(port, 100)) return true;
    ::usleep(kStepMs * 1000);
    waited += kStepMs;
  }
  return false;
}

struct HttpResult {
  bool connected = false;
  int status = 0;
  std::string body;
  std::string raw;
};

HttpResult http_request(std::uint16_t port, const std::string &method, const std::string &path,
                        const std::string &body) {
  HttpResult result;
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return result;
  timeval timeout{10, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0) {
    result.connected = true;
    std::string request = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
    if (method == "POST") {
      request += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    }
    request += "\r\n";
    request += body;
    std::size_t sent = 0;
    while (sent < request.size()) {
      const ssize_t n = ::send(fd, request.data() + sent, request.size() - sent, 0);
      if (n <= 0) break;
      sent += static_cast<std::size_t>(n);
    }
    char buffer[8192];
    for (;;) {
      const ssize_t n = ::recv(fd, buffer, sizeof(buffer), 0);
      if (n <= 0) break;
      result.raw.append(buffer, static_cast<std::size_t>(n));
    }
  }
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

HttpResult http_post_json(std::uint16_t port, const std::string &path, const std::string &body) {
  return http_request(port, "POST", path, body);
}

std::string json_bool(bool value) { return value ? "true" : "false"; }

std::string tokens_to_json_array(const std::vector<int64_t> &ids) {
  std::string out = "[";
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (i != 0) out += ",";
    out += std::to_string(ids[i]);
  }
  out += "]";
  return out;
}

std::vector<int64_t> json_array_to_ints(const ghostane::json::Value &value) {
  std::vector<int64_t> ids;
  if (value.type != ghostane::json::Value::Type::Array) return ids;
  for (const ghostane::json::Value &item : value.array) {
    if (item.type == ghostane::json::Value::Type::Number && item.number_is_integer) {
      ids.push_back(item.integer);
    }
  }
  return ids;
}

// Minimal GGUF v3 writer used only to synthesize malformed or incomplete test
// resources in a temporary directory.
void put_u32(std::string &out, std::uint32_t value) {
  for (int shift = 0; shift < 32; shift += 8) out.push_back(static_cast<char>((value >> shift) & 0xFF));
}
void put_u64(std::string &out, std::uint64_t value) {
  for (int shift = 0; shift < 64; shift += 8) out.push_back(static_cast<char>((value >> shift) & 0xFF));
}
void put_string(std::string &out, const std::string &value) {
  put_u64(out, value.size());
  out += value;
}
void put_key_string(std::string &out, const std::string &key, const std::string &value) {
  put_string(out, key);
  put_u32(out, 8);
  put_string(out, value);
}
void put_key_bool(std::string &out, const std::string &key, bool value) {
  put_string(out, key);
  put_u32(out, 7);
  out.push_back(value ? 1 : 0);
}
void put_key_i32(std::string &out, const std::string &key, std::int32_t value) {
  put_string(out, key);
  put_u32(out, 5);
  put_u32(out, static_cast<std::uint32_t>(value));
}
void put_key_string_array(std::string &out, const std::string &key, const std::vector<std::string> &values) {
  put_string(out, key);
  put_u32(out, 9);
  put_u32(out, 8);
  put_u64(out, values.size());
  for (const std::string &value : values) put_string(out, value);
}
void put_key_i32_array(std::string &out, const std::string &key, const std::vector<std::int32_t> &values) {
  put_string(out, key);
  put_u32(out, 9);
  put_u32(out, 5);
  put_u64(out, values.size());
  for (std::int32_t value : values) put_u32(out, static_cast<std::uint32_t>(value));
}

std::string gguf_with_kv(const std::string &kv, std::uint64_t kv_count) {
  std::string out = "GGUF";
  put_u32(out, 3);
  put_u64(out, 0);  // tensor count
  put_u64(out, kv_count);
  out += kv;
  return out;
}

// Checks one startup failure: non-zero exit and diagnostic substring.
void expect_startup_failure(const std::string &exe, const std::string &path, const std::string &what,
                            const std::vector<std::string> &needles, const std::vector<std::string> &extra_args = {}) {
  std::vector<std::string> args = {"-m", path, "--port", std::to_string(reserve_free_port())};
  args.insert(args.end(), extra_args.begin(), extra_args.end());
  const Capture capture = run_capture(exe, args, 15000);
  const bool exited_nonzero =
      capture.status != -1 && WIFEXITED(capture.status) && WEXITSTATUS(capture.status) != 0;
  check(exited_nonzero, what + ": exits non-zero");
  for (const std::string &needle : needles) {
    check(capture.output.find(needle) != std::string::npos,
          what + ": diagnostic mentions '" + needle + "' (output: " + capture.output.substr(0, 300) + ")");
  }
}

void test_cli(const std::string &exe) {
  std::printf("\n[CLI: -m/--model and help]\n");
  const Capture help = run_capture(exe, {"--help"});
  check(exited_ok(help.status), "--help exits 0");
  for (const char *needle : {"-m", "--model", "/tokenize", "/detokenize", "GGUF", "add_special", "skip_special_tokens"}) {
    check(help.output.find(needle) != std::string::npos, std::string("--help mentions ") + needle);
  }
  const Capture missing_short = run_capture(exe, {"-m"});
  check(!exited_ok(missing_short.status) && missing_short.output.find("-m") != std::string::npos,
        "-m without a value is rejected with a diagnostic naming -m");
  const Capture missing_long = run_capture(exe, {"--model"});
  check(!exited_ok(missing_long.status) && missing_long.output.find("--model") != std::string::npos,
        "--model without a value is rejected with a diagnostic naming --model");
}

void test_missing_and_bad_resources(const std::string &exe, const std::string &real_model) {
  std::printf("\n[missing and malformed tokenizer resources]\n");
  const std::string nonexistent = "/tmp/ghostane-tok-missing-" + std::to_string(::getpid()) + ".gguf";
  ::unlink(nonexistent.c_str());
  expect_startup_failure(exe, nonexistent, "nonexistent -m path", {nonexistent, "cannot open"});

  const std::string dir = make_temp_path();
  ::unlink(dir.c_str());
  ::mkdir(dir.c_str(), 0700);
  expect_startup_failure(exe, dir, "-m directory", {dir, "directory"});

  const std::string plain = make_temp_path();
  write_file(plain, "this is not a gguf file\n");
  expect_startup_failure(exe, plain, "non-GGUF file", {plain, "not a GGUF file"});
  ::unlink(plain.c_str());

  const std::string truncated = make_temp_path();
  {
    std::ifstream model(real_model, std::ios::binary);
    std::string prefix(64, '\0');
    model.read(prefix.data(), static_cast<std::streamsize>(prefix.size()));
    prefix.resize(static_cast<std::size_t>(model.gcount()));
    write_file(truncated, prefix);
  }
  expect_startup_failure(exe, truncated, "truncated GGUF header", {truncated, "unexpected end of file"});
  ::unlink(truncated.c_str());

  const std::string no_tokens = make_temp_path();
  {
    std::string kv;
    put_key_string(kv, "general.name", "missing-tokenizer");
    put_key_string(kv, "tokenizer.ggml.model", "gemma4");
    put_key_string(kv, "tokenizer.ggml.tokens2", "typo");
    put_key_bool(kv, "tokenizer.ggml.add_bos_token", true);
    write_file(no_tokens, gguf_with_kv(kv, 4));
  }
  expect_startup_failure(exe, no_tokens, "GGUF missing tokenizer.ggml.tokens", {no_tokens, "tokenizer.ggml.tokens"});
  ::unlink(no_tokens.c_str());

  const std::string no_merges = make_temp_path();
  {
    std::string kv;
    put_key_string(kv, "tokenizer.ggml.model", "gemma4");
    put_key_string_array(kv, "tokenizer.ggml.tokens", {"<pad>", "<eos>", "<bos>", "<unk>", "▁", "a", "b", "ab"});
    put_key_i32_array(kv, "tokenizer.ggml.token_type", {3, 3, 3, 3, 1, 1, 1, 1});
    put_key_i32(kv, "tokenizer.ggml.bos_token_id", 2);
    put_key_i32(kv, "tokenizer.ggml.eos_token_id", 1);
    put_key_bool(kv, "tokenizer.ggml.add_bos_token", true);
    write_file(no_merges, gguf_with_kv(kv, 6));
  }
  expect_startup_failure(exe, no_merges, "GGUF missing tokenizer.ggml.merges", {no_merges, "tokenizer.ggml.merges"});
  ::unlink(no_merges.c_str());

  const std::string bad_merge = make_temp_path();
  {
    std::string kv;
    put_key_string(kv, "tokenizer.ggml.model", "gemma4");
    put_key_string_array(kv, "tokenizer.ggml.tokens", {"<pad>", "<eos>", "<bos>", "<unk>", "▁", "a", "b", "ab"});
    put_key_i32_array(kv, "tokenizer.ggml.token_type", {3, 3, 3, 3, 1, 1, 1, 1});
    put_key_string_array(kv, "tokenizer.ggml.merges", {"a missing-token"});
    put_key_i32(kv, "tokenizer.ggml.bos_token_id", 2);
    put_key_i32(kv, "tokenizer.ggml.eos_token_id", 1);
    put_key_bool(kv, "tokenizer.ggml.add_bos_token", true);
    write_file(bad_merge, gguf_with_kv(kv, 7));
  }
  expect_startup_failure(exe, bad_merge, "GGUF merge referencing unknown token", {bad_merge, "merge"});
  ::unlink(bad_merge.c_str());

  const std::string bad_type = make_temp_path();
  {
    std::string kv;
    put_key_string(kv, "tokenizer.ggml.model", "llama");
    put_key_string_array(kv, "tokenizer.ggml.tokens", {"<pad>", "<eos>", "<bos>", "<unk>", "▁", "a", "b", "ab"});
    put_key_i32_array(kv, "tokenizer.ggml.token_type", {3, 3, 3, 3, 1, 1, 1, 1});
    put_key_string_array(kv, "tokenizer.ggml.merges", {"a b"});
    write_file(bad_type, gguf_with_kv(kv, 4));
  }
  expect_startup_failure(exe, bad_type, "unsupported tokenizer.ggml.model", {bad_type, "gemma4"});
  ::unlink(bad_type.c_str());

  const std::string bad_type_count = make_temp_path();
  {
    std::string kv;
    put_key_string(kv, "tokenizer.ggml.model", "gemma4");
    put_key_string_array(kv, "tokenizer.ggml.tokens", {"<pad>", "<eos>", "<bos>", "<unk>", "▁", "a", "b", "ab"});
    put_key_i32_array(kv, "tokenizer.ggml.token_type", {3, 3, 3});
    put_key_string_array(kv, "tokenizer.ggml.merges", {"a b"});
    write_file(bad_type_count, gguf_with_kv(kv, 4));
  }
  expect_startup_failure(exe, bad_type_count, "token_type length mismatch", {bad_type_count, "token_type"});
  ::unlink(bad_type_count.c_str());

  const std::string bad_config = make_temp_path();
  {
    std::string kv;
    put_key_string(kv, "tokenizer.ggml.model", "gemma4");
    put_key_string_array(kv, "tokenizer.ggml.tokens", {"<pad>", "<eos>", "<bos>", "<unk>", "▁", "a", "b", "ab"});
    put_key_i32_array(kv, "tokenizer.ggml.token_type", {3, 3, 3, 3, 1, 1, 1, 1});
    put_key_string_array(kv, "tokenizer.ggml.merges", {"a b"});
    put_key_i32(kv, "tokenizer.ggml.bos_token_id", 2);
    put_key_i32(kv, "tokenizer.ggml.eos_token_id", 1);
    put_key_bool(kv, "tokenizer.ggml.add_bos_token", true);
    put_key_bool(kv, "tokenizer.ggml.add_eos_token", false);
    write_file(bad_config, gguf_with_kv(kv, 8));
  }
  expect_startup_failure(exe, bad_config, "GGUF declaring add_eos_token=false", {bad_config, "add_eos_token"});
  ::unlink(bad_config.c_str());
}

void test_unloaded_service(const std::string &exe) {
  std::printf("\n[service without -m: tokenizer endpoints are not ready]\n");
  const std::uint16_t port = reserve_free_port();
  Child child = spawn_child(exe, {"--host", "127.0.0.1", "--port", std::to_string(port)});
  check(port_accepting(port, 5000), "service without -m listens");
  const HttpResult tok = http_post_json(port, "/tokenize", R"({"content":"hello"})");
  check(tok.status == 503, "unloaded /tokenize returns 503");
  check(tok.body.find("tokenizer not loaded") != std::string::npos,
        "unloaded /tokenize explains that no tokenizer is loaded");
  const HttpResult detok = http_post_json(port, "/detokenize", R"({"tokens":[2,23391,1902,1]})");
  check(detok.status == 503, "unloaded /detokenize returns 503");
  check(detok.body.find("tokenizer not loaded") != std::string::npos,
        "unloaded /detokenize explains that no tokenizer is loaded");
  const HttpResult health = http_request(port, "GET", "/health", "");
  check(health.status == 503 && health.body.find("not_loaded") != std::string::npos,
        "unloaded /health stays 503 not_loaded");
  const int status = stop_child(child);
  check(exited_ok(status), "unloaded service shuts down cleanly");
  ::unlink(child.output_path.c_str());
}

void test_metadata_only_gguf_legacy_mode(const std::string &exe) {
  std::printf("\n[metadata-only GGUF keeps the T02 tokenizer-only contract]\n");
  std::vector<std::string> tokens = {"<pad>", "<eos>", "<bos>", "<unk>"};
  std::vector<std::int32_t> types = {3, 3, 3, 3};
  for (int b = 0; b < 256; ++b) {
    char code[8];
    std::snprintf(code, sizeof(code), "<0x%02X>", static_cast<unsigned>(b));
    tokens.push_back(code);
    types.push_back(6);
  }
  std::string kv;
  put_key_string(kv, "tokenizer.ggml.model", "gemma4");
  put_key_string_array(kv, "tokenizer.ggml.tokens", tokens);
  put_key_i32_array(kv, "tokenizer.ggml.token_type", types);
  put_key_string_array(kv, "tokenizer.ggml.merges", {});
  put_key_i32(kv, "tokenizer.ggml.bos_token_id", 2);
  put_key_i32(kv, "tokenizer.ggml.eos_token_id", 1);
  put_key_bool(kv, "tokenizer.ggml.add_bos_token", true);
  put_key_bool(kv, "tokenizer.ggml.add_eos_token", true);
  put_key_bool(kv, "tokenizer.ggml.add_sep_token", false);
  put_key_bool(kv, "tokenizer.ggml.add_space_prefix", false);
  const std::string model = make_temp_path();
  write_file(model, gguf_with_kv(kv, 10));
  const std::uint16_t port = reserve_free_port();
  Child child = spawn_child(exe, {"-m", model, "--host", "127.0.0.1", "--port", std::to_string(port)});
  check(port_accepting(port, 15000), "metadata-only GGUF (tensor_count=0) listens in legacy tokenizer mode");
  const HttpResult health = http_request(port, "GET", "/health", "");
  check(health.status == 503 && health.body.find("not_loaded") != std::string::npos,
        "metadata-only GGUF keeps /health 503 not_loaded");
  const HttpResult tok = http_post_json(port, "/tokenize", R"({"content":"a"})");
  check(tok.status == 200 && tok.body.find("[2,101,1]") != std::string::npos,
        "metadata-only GGUF /tokenize uses byte-fallback vocabulary [2,101,1]");
  const HttpResult detok = http_post_json(port, "/detokenize", R"({"tokens":[2,101,1]})");
  check(detok.status == 200 && detok.body.find("\"content\":\"a\"") != std::string::npos,
        "metadata-only GGUF /detokenize restores byte-fallback text");
  const HttpResult emb = http_post_json(port, "/v1/embeddings", R"({"input":"a"})");
  check(emb.status == 503, "metadata-only GGUF does not claim an embedding model (/v1/embeddings 503)");
  const std::string log = read_file(child.output_path);
  check(log.find("tokenizer loaded from") != std::string::npos && log.find("not loaded") != std::string::npos,
        "metadata-only GGUF log reports tokenizer loaded while inference model is not loaded");
  const int status = stop_child(child);
  check(exited_ok(status), "metadata-only tokenizer-only service shuts down cleanly");
  ::unlink(child.output_path.c_str());
  ::unlink(model.c_str());
}

struct ReferenceCases {
  std::vector<std::pair<std::string, std::vector<int64_t>>> tokenize_ids;
  std::vector<ghostane::json::Value> tokenize_cases;
  std::vector<ghostane::json::Value> detokenize_cases;
};

const std::vector<int64_t> *lookup_ids(const ReferenceCases &refs, const std::string &id) {
  for (const auto &entry : refs.tokenize_ids) {
    if (entry.first == id) return &entry.second;
  }
  return nullptr;
}

void test_reference_cases(const std::string &exe, const std::string &cases_path, const std::string &model) {
  std::printf("\n[official tokenizer reference cases over live HTTP]\n");
  std::string error;
  const std::string raw_cases = read_file(cases_path);
  const auto parsed = ghostane::json::parse(raw_cases, &error);
  check(parsed.has_value(), "cases.json parses: " + error);
  if (!parsed.has_value()) return;
  const ghostane::json::Value *tokenize_cases = parsed->find("tokenize_cases");
  const ghostane::json::Value *detokenize_cases = parsed->find("detokenize_cases");
  const ghostane::json::Value *reference = parsed->find("reference");
  check(tokenize_cases && tokenize_cases->type == ghostane::json::Value::Type::Array,
        "cases.json has tokenize_cases array");
  check(detokenize_cases && detokenize_cases->type == ghostane::json::Value::Type::Array,
        "cases.json has detokenize_cases array");
  check(reference && reference->find("model") && reference->find("model")->string == "google/embeddinggemma-2",
        "reference is pinned to google/embeddinggemma-2");
  check(reference && reference->find("revision") &&
            reference->find("revision")->string == "f9972ac22e696a105c482202646979e33e4b5a1e",
        "reference is pinned to revision f9972ac22e696a105c482202646979e33e4b5a1e");
  if (!tokenize_cases || !detokenize_cases) return;

  ReferenceCases refs;
  refs.tokenize_cases = tokenize_cases->array;
  refs.detokenize_cases = detokenize_cases->array;
  for (const auto &item : refs.tokenize_cases) {
    const auto *id = item.find("id");
    const auto *ids = item.find("expected_ids");
    if (id && ids) refs.tokenize_ids.emplace_back(id->string, json_array_to_ints(*ids));
  }

  struct stat before {};
  const bool stat_before_ok = ::stat(model.c_str(), &before) == 0;

  const std::uint16_t port = reserve_free_port();
  const bool complete_gguf = gguf_has_tensors(model);
  Child child = spawn_child(exe, {"-m", model, "--host", "127.0.0.1", "--port", std::to_string(port)});
  check(port_accepting(port, 15000), "service with -m listens");
  const HttpResult health = http_request(port, "GET", "/health", "");
  if (complete_gguf) {
    // T15: a complete F16/BF16 GGUF loads the real embedding engine; /health is
    // 503 loading (or already 200) and reaches 200 ok once the model is ready.
    HttpResult ready = health;
    for (int waited = 0; ready.status != 200 && waited < 240000; waited += 100) {
      if (ready.status == 0) {
        check(false, "complete GGUF service exited before becoming ready");
        break;
      }
      ::usleep(100 * 1000);
      ready = http_request(port, "GET", "/health", "");
    }
    check((health.status == 503 && health.body.find("loading") != std::string::npos) || health.status == 200,
          "complete GGUF reports loading (503) or ready (200) during startup, never not_loaded");
    check(ready.status == 200 && ready.body.find("\"ok\"") != std::string::npos,
          "complete GGUF with embedded tokenizer reaches /health 200 ok after native conversion");
  } else {
    check(health.status == 503 && health.body.find("not_loaded") != std::string::npos,
          "tokenizer loaded but inference model not loaded: /health remains 503 not_loaded");
    check(health.body.find("\"ok\"") == std::string::npos, "/health never claims ok without inference model");
  }

  int tokenize_failures = 0;
  int piece_failures = 0;
  int detokenize_failures = 0;
  int tokenize_default_failures = 0;
  int detokenize_default_failures = 0;
  for (const auto &item : refs.tokenize_cases) {
    const std::string id = item.find("id")->string;
    const std::string text = item.find("text")->string;
    const bool add_special = item.find("add_special")->boolean;
    const bool parse_special = item.find("parse_special")->boolean;
    const std::vector<int64_t> expected_ids = json_array_to_ints(*item.find("expected_ids"));
    const std::string request = "{\"content\":" + ghostane::json::quote(text) +
                                ",\"add_special\":" + json_bool(add_special) +
                                ",\"parse_special\":" + json_bool(parse_special) + "}";
    const HttpResult response = http_post_json(port, "/tokenize", request);
    bool ok = response.status == 200;
    std::vector<int64_t> actual_ids;
    if (ok) {
      std::string parse_error;
      const auto body = ghostane::json::parse(response.body, &parse_error);
      if (body && body->find("tokens")) actual_ids = json_array_to_ints(*body->find("tokens"));
      ok = body.has_value() && actual_ids == expected_ids;
    }
    if (!ok) {
      ++tokenize_failures;
      if (tokenize_failures <= 5) {
        std::printf("  mismatch %s: status=%d expected=%zu ids actual=%zu ids body=%.200s\n", id.c_str(),
                    response.status, expected_ids.size(), actual_ids.size(), response.body.c_str());
      }
    }
    if (item.find("add_special")->boolean && item.find("parse_special")->boolean) {
      const HttpResult default_response =
          http_post_json(port, "/tokenize", "{\"content\":" + ghostane::json::quote(text) + "}");
      std::vector<int64_t> default_ids;
      if (default_response.status == 200) {
        std::string parse_error;
        const auto body = ghostane::json::parse(default_response.body, &parse_error);
        if (body && body->find("tokens")) default_ids = json_array_to_ints(*body->find("tokens"));
      }
      if (default_response.status != 200 || default_ids != expected_ids) {
        ++tokenize_default_failures;
        if (tokenize_default_failures <= 5) {
          std::printf("  default mismatch %s: status=%d body=%.200s\n", id.c_str(), default_response.status,
                      default_response.body.c_str());
        }
      }
    }
    const ghostane::json::Value *pieces = item.find("expected_pieces");
    if (pieces && pieces->type == ghostane::json::Value::Type::Array) {
      const std::string piece_request = "{\"content\":" + ghostane::json::quote(text) +
                                        ",\"add_special\":" + json_bool(add_special) +
                                        ",\"parse_special\":" + json_bool(parse_special) +
                                        ",\"with_pieces\":true}";
      const HttpResult piece_response = http_post_json(port, "/tokenize", piece_request);
      bool pieces_ok = piece_response.status == 200;
      std::vector<int64_t> piece_ids;
      std::vector<std::string> actual_pieces;
      if (pieces_ok) {
        std::string parse_error;
        const auto body = ghostane::json::parse(piece_response.body, &parse_error);
        const auto *tokens = body ? body->find("tokens") : nullptr;
        if (!tokens || tokens->type != ghostane::json::Value::Type::Array) {
          pieces_ok = false;
        } else {
          for (const auto &token : tokens->array) {
            const auto *tid = token.find("id");
            const auto *piece = token.find("piece");
            if (!tid || !piece || tid->type != ghostane::json::Value::Type::Number || !tid->number_is_integer ||
                piece->type != ghostane::json::Value::Type::String) {
              pieces_ok = false;
              break;
            }
            piece_ids.push_back(tid->integer);
            actual_pieces.push_back(piece->string);
          }
          pieces_ok = pieces_ok && piece_ids == expected_ids;
          std::vector<std::string> expected_pieces;
          for (const auto &piece : pieces->array) expected_pieces.push_back(piece.string);
          pieces_ok = pieces_ok && actual_pieces == expected_pieces;
        }
      }
      if (!pieces_ok) {
        ++piece_failures;
        if (piece_failures <= 5) {
          std::printf("  pieces mismatch %s: status=%d body=%.200s\n", id.c_str(), piece_response.status,
                      piece_response.body.c_str());
        }
      }
    }
  }
  check(tokenize_failures == 0,
        "all " + std::to_string(refs.tokenize_cases.size()) + " official tokenize cases match exactly (" +
            std::to_string(tokenize_failures) + " mismatches)");
  check(tokenize_default_failures == 0,
        "default /tokenize (add_special=true, parse_special=true) matches official defaults (" +
            std::to_string(tokenize_default_failures) + " mismatches)");
  check(piece_failures == 0,
        "with_pieces=true raw vocabulary pieces match official decode_tokens (" +
            std::to_string(piece_failures) + " mismatches)");

  for (const auto &item : refs.detokenize_cases) {
    const std::string id = item.find("id")->string;
    const bool skip = item.find("skip_special_tokens")->boolean;
    const std::string expected_text = item.find("expected_text")->string;
    std::vector<int64_t> ids;
    if (const auto *from = item.find("from_tokenize")) {
      const auto *found = lookup_ids(refs, from->string);
      if (!found) {
        ++detokenize_failures;
        continue;
      }
      ids = *found;
    } else if (const auto *explicit_ids = item.find("ids")) {
      ids = json_array_to_ints(*explicit_ids);
    }
    const std::string request = "{\"tokens\":" + tokens_to_json_array(ids) +
                                ",\"skip_special_tokens\":" + json_bool(skip) + "}";
    const HttpResult response = http_post_json(port, "/detokenize", request);
    bool ok = response.status == 200;
    std::string actual_text;
    if (ok) {
      std::string parse_error;
      const auto body = ghostane::json::parse(response.body, &parse_error);
      if (body && body->find("content")) actual_text = body->find("content")->string;
      ok = body.has_value() && body->find("content") && actual_text == expected_text;
    }
    if (ok && skip) {
      const HttpResult default_response =
          http_post_json(port, "/detokenize", "{\"tokens\":" + tokens_to_json_array(ids) + "}");
      std::string default_text;
      if (default_response.status == 200) {
        std::string parse_error;
        const auto body = ghostane::json::parse(default_response.body, &parse_error);
        if (body && body->find("content")) default_text = body->find("content")->string;
      }
      if (default_response.status != 200 || default_text != expected_text) {
        ++detokenize_default_failures;
        if (detokenize_default_failures <= 5) {
          std::printf("  detokenize default mismatch %s: status=%d body=%.200s\n", id.c_str(),
                      default_response.status, default_response.body.c_str());
        }
      }
    }
    if (!ok) {
      ++detokenize_failures;
      if (detokenize_failures <= 5) {
        std::printf("  detokenize mismatch %s: status=%d body=%.200s\n", id.c_str(), response.status,
                    response.body.c_str());
      }
    }
  }
  check(detokenize_failures == 0,
        "all " + std::to_string(refs.detokenize_cases.size()) + " official detokenize cases match exactly (" +
            std::to_string(detokenize_failures) + " mismatches)");
  check(detokenize_default_failures == 0,
        "default /detokenize (skip_special_tokens=true) matches official defaults (" +
            std::to_string(detokenize_default_failures) + " mismatches)");

  // Round-trip check of plain text without literal special markers.
  for (const char *text : {"hello world", "中文分词测试", "Hello, 世界! 🌍", "  hello   world  ", "def f():\n\treturn 1\n"}) {
    const HttpResult tok = http_post_json(port, "/tokenize", "{\"content\":" + ghostane::json::quote(text) + "}");
    bool ok = tok.status == 200;
    std::vector<int64_t> ids;
    if (ok) {
      std::string parse_error;
      const auto body = ghostane::json::parse(tok.body, &parse_error);
      if (body && body->find("tokens")) ids = json_array_to_ints(*body->find("tokens"));
    }
    const HttpResult detok = http_post_json(port, "/detokenize", "{\"tokens\":" + tokens_to_json_array(ids) + "}");
    std::string decoded;
    if (detok.status == 200) {
      std::string parse_error;
      const auto body = ghostane::json::parse(detok.body, &parse_error);
      if (body && body->find("content")) decoded = body->find("content")->string;
    }
    check(tok.status == 200 && detok.status == 200 && decoded == text,
          std::string("plain-text round trip restores exact text: ") + text);
  }

  std::printf("\n[malformed HTTP requests and unsupported methods]\n");
  {
    const HttpResult r = http_post_json(port, "/tokenize", R"({"content":)");
    check(r.status == 400 && r.body.find("error") != std::string::npos, "invalid JSON returns 400");
    const HttpResult r2 = http_post_json(port, "/tokenize", R"({})");
    check(r2.status == 400 && r2.body.find("content") != std::string::npos, "missing content returns 400 naming content");
    const HttpResult r3 = http_post_json(port, "/tokenize", R"({"content":123})");
    check(r3.status == 400 && r3.body.find("content") != std::string::npos, "non-string content returns 400");
    const HttpResult r4 = http_post_json(port, "/tokenize", R"({"content":"hello","add_special":"yes"})");
    check(r4.status == 400 && r4.body.find("add_special") != std::string::npos,
          "non-boolean add_special returns 400 naming add_special");
    const HttpResult r5 = http_post_json(port, "/tokenize", R"({"content":"hello","parse_special":1})");
    check(r5.status == 400 && r5.body.find("parse_special") != std::string::npos,
          "non-boolean parse_special returns 400 naming parse_special");
    const HttpResult r6 = http_post_json(port, "/tokenize", R"({"content":"hello","with_pieces":null})");
    check(r6.status == 400 && r6.body.find("with_pieces") != std::string::npos,
          "non-boolean with_pieces returns 400 naming with_pieces");
    const HttpResult r7 = http_post_json(port, "/tokenize", R"({"content":"hello","bogus":true})");
    check(r7.status == 400 && r7.body.find("bogus") != std::string::npos, "unknown field returns 400 naming it");
    const HttpResult r8 = http_post_json(port, "/tokenize", std::string("{\"content\":\"a\xFF") + "b\"}");
    check(r8.status == 400, "invalid UTF-8 in request returns 400");
    const HttpResult r9 = http_post_json(port, "/tokenize", "{\"content\":\"\\uD800\"}");
    check(r9.status == 400, "lone UTF-16 surrogate escape returns 400");
    const HttpResult r10 = http_post_json(port, "/detokenize", R"({})");
    check(r10.status == 400 && r10.body.find("tokens") != std::string::npos,
          "missing tokens returns 400 naming tokens");
    const HttpResult r11 = http_post_json(port, "/detokenize", R"({"tokens":"hello"})");
    check(r11.status == 400 && r11.body.find("tokens") != std::string::npos,
          "non-array tokens returns 400 naming tokens");
    const HttpResult r12 = http_post_json(port, "/detokenize", R"({"tokens":[2,1.5,1]})");
    check(r12.status == 400, "non-integer token id returns 400");
    const HttpResult r13 = http_post_json(port, "/detokenize", R"({"tokens":[2,"23391"]})");
    check(r13.status == 400, "string token id returns 400");
    const HttpResult r14 = http_post_json(port, "/detokenize", R"({"tokens":[2,262144]})");
    check(r14.status == 400 && r14.body.find("262144") != std::string::npos,
          "out-of-range token id returns 400 naming the id");
    const HttpResult r15 = http_post_json(port, "/detokenize", R"({"tokens":[-1]})");
    check(r15.status == 400 && r15.body.find("-1") != std::string::npos, "negative token id returns 400 naming the id");
    const HttpResult r16 = http_post_json(port, "/detokenize", R"({"tokens":[2],"skip_special_tokens":"no"})");
    check(r16.status == 400 && r16.body.find("skip_special_tokens") != std::string::npos,
          "non-boolean skip_special_tokens returns 400 naming it");
    const HttpResult r17 = http_request(port, "GET", "/tokenize", "");
    check(r17.status == 405, "GET /tokenize returns 405");
    const HttpResult r18 = http_request(port, "GET", "/detokenize", "");
    check(r18.status == 405, "GET /detokenize returns 405");
    const HttpResult r19 = http_post_json(port, "/does-not-exist", "{}");
    check(r19.status == 404, "POST unknown route returns 404");
    const HttpResult r20 = http_post_json(port, "/health", "{}");
    check(r20.status == 405, "POST /health returns 405");
  }

  const std::string log = read_file(child.output_path);
  if (complete_gguf) {
    check(log.find("tokenizer loaded") != std::string::npos && log.find("embedding engine ready") != std::string::npos,
          "complete GGUF service log reports tokenizer plus native conversion and ready embedding engine");
  } else {
    check(log.find("tokenizer") != std::string::npos && log.find("not loaded") != std::string::npos,
          "service log reports tokenizer loaded while inference model is not loaded");
  }
  const int status = stop_child(child);
  check(exited_ok(status), "service with -m shuts down cleanly on SIGTERM");
  ::unlink(child.output_path.c_str());

  struct stat after {};
  const bool stat_after_ok = ::stat(model.c_str(), &after) == 0;
  check(stat_before_ok && stat_after_ok && before.st_size == after.st_size &&
            before.st_mtimespec.tv_sec == after.st_mtimespec.tv_sec &&
            before.st_mtimespec.tv_nsec == after.st_mtimespec.tv_nsec,
        "source GGUF file size and mtime are unchanged after loading");
}

}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc != 4) {
    std::fprintf(stderr, "usage: tokenizer_blackbox_tests <ghost-ane-embed> <cases.json> <model.gguf>\n");
    return 2;
  }
  const std::string exe = argv[1];
  const std::string cases_path = argv[2];
  const std::string model = argv[3];
  if (::access(exe.c_str(), X_OK) != 0) {
    std::fprintf(stderr, "not executable: %s\n", exe.c_str());
    return 2;
  }
  if (::access(cases_path.c_str(), R_OK) != 0) {
    std::fprintf(stderr, "cannot read reference cases: %s\n", cases_path.c_str());
    return 2;
  }
  if (::access(model.c_str(), R_OK) != 0) {
    std::printf("SKIP GGUF model with embedded tokenizer metadata is not available at %s\n", model.c_str());
    return 77;
  }

  test_cli(exe);
  test_missing_and_bad_resources(exe, model);
  test_unloaded_service(exe);
  test_metadata_only_gguf_legacy_mode(exe);
  test_reference_cases(exe, cases_path, model);

  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
