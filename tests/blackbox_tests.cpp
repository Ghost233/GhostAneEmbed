// Black-box acceptance tests for the native service readiness probe (T01).
//
// The real service and the test fixture are driven as separate processes over
// their public CLI and HTTP interfaces. The fixture exercises the 503 -> 200
// transition; the real service must stay 503 until a model is actually loaded.

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <spawn.h>
#include <sys/socket.h>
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
#include <vector>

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

std::string make_temp_file() {
  const char *tmpdir = std::getenv("TMPDIR");
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/ghostane-test-XXXXXX";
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

struct Child {
  pid_t pid = -1;
  std::string output_path;
};

Child spawn_child(const std::string &exe, const std::vector<std::string> &args) {
  Child child;
  child.output_path = make_temp_file();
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

// Non-blocking connect so an unroutable address cannot hang the test.
bool try_connect(std::uint16_t port, const char *host, int timeout_ms) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return false;
  ::fcntl(fd, F_SETFL, ::fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, host, &addr.sin_addr);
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

bool port_accepting(std::uint16_t port, const char *host, int timeout_ms) {
  constexpr int kStepMs = 20;
  int waited = 0;
  while (waited <= timeout_ms) {
    if (try_connect(port, host, 100)) return true;
    ::usleep(kStepMs * 1000);
    waited += kStepMs;
  }
  return false;
}

bool port_bindable(std::uint16_t port, const char *host = "127.0.0.1") {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  const int one = 1;
  ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, host, &addr.sin_addr);
  const bool ok = ::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0 && ::listen(fd, 1) == 0;
  ::close(fd);
  return ok;
}

bool port_released(std::uint16_t port, const char *host = "127.0.0.1") {
  for (int attempt = 0; attempt < 100; ++attempt) {
    if (port_bindable(port, host)) return true;
    ::usleep(20 * 1000);
  }
  return false;
}

struct HttpResult {
  bool connected = false;
  int status = 0;
  std::string body;
  std::string raw;
};

HttpResult http_get(std::uint16_t port, const std::string &path, const char *host = "127.0.0.1") {
  HttpResult result;
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return result;
  timeval timeout{2, 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, host, &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0) {
    result.connected = true;
    const std::string request =
        "GET " + path + " HTTP/1.1\r\nHost: " + host + "\r\nConnection: close\r\n\r\n";
    std::size_t sent = 0;
    while (sent < request.size()) {
      const ssize_t n = ::send(fd, request.data() + sent, request.size() - sent, 0);
      if (n <= 0) break;
      sent += static_cast<std::size_t>(n);
    }
    char buffer[4096];
    for (;;) {
      const ssize_t n = ::recv(fd, buffer, sizeof(buffer), 0);
      if (n <= 0) break;
      result.raw.append(buffer, static_cast<std::size_t>(n));
    }
  }
  ::close(fd);

  const std::size_t header_end = result.raw.find("\r\n\r\n");
  const std::string header = result.raw.substr(0, header_end);
  if (header.rfind("HTTP/1.", 0) == 0) {
    const std::size_t space = header.find(' ');
    if (space != std::string::npos) result.status = std::atoi(header.c_str() + space + 1);
  }
  if (header_end != std::string::npos) result.body = result.raw.substr(header_end + 4);
  return result;
}

bool exited_ok(int status) { return WIFEXITED(status) && WEXITSTATUS(status) == 0; }

void test_help(const std::string &exe) {
  std::printf("\n[help and version]\n");
  const Capture help = run_capture(exe, {"--help"});
  check(exited_ok(help.status), "--help exits 0");
  for (const char *needle : {"--host", "--port", "--help", "--version", "127.0.0.1", "8080"}) {
    check(help.output.find(needle) != std::string::npos, std::string("--help mentions ") + needle);
  }

  const Capture short_help = run_capture(exe, {"-h"});
  check(exited_ok(short_help.status) && short_help.output == help.output, "-h matches --help");

  const Capture version = run_capture(exe, {"--version"});
  check(exited_ok(version.status), "--version exits 0");
  check(version.output.find("ghost-ane-embed") != std::string::npos, "--version names the program");
  check(version.output.find('.') != std::string::npos, "--version prints a version number");
}

void test_invalid_options(const std::string &exe) {
  std::printf("\n[invalid options]\n");
  struct Case {
    std::vector<std::string> args;
    const char *needle;
  };
  const std::vector<Case> cases = {
      {{"--port", "70000"}, "port"},
      {{"--port", "abc"}, "port"},
      {{"--port"}, "port"},
      {{"--bogus"}, "--bogus"},
      {{"--host", "999.999.999.999"}, "999.999.999.999"},
  };
  for (const Case &test_case : cases) {
    const Capture capture = run_capture(exe, test_case.args, 10000);
    const std::string args = [&] {
      std::string joined;
      for (const std::string &arg : test_case.args) joined += (joined.empty() ? "" : " ") + arg;
      return joined;
    }();
    check(capture.status != -1 && WIFEXITED(capture.status) && WEXITSTATUS(capture.status) != 0,
          "rejects '" + args + "' with a non-zero exit");
    check(capture.output.find(test_case.needle) != std::string::npos,
          "rejection of '" + args + "' names " + test_case.needle);
  }
}

void test_host_binding(const std::string &exe) {
  std::printf("\n[--host / --port]\n");
  const std::uint16_t port = reserve_free_port();
  Child child = spawn_child(exe, {"--host", "127.0.0.1", "--port", std::to_string(port)});
  check(port_accepting(port, "127.0.0.1", 5000), "service binds the address given by --host and --port");
  const HttpResult health = http_get(port, "/health");
  check(health.connected && health.status == 503, "health on the configured host is 503 while unloaded");
  const int status = stop_child(child);
  check(exited_ok(status), "service on an explicit host shuts down cleanly");
  check(port_released(port), "service on an explicit host releases its port");
  ::unlink(child.output_path.c_str());

  // An address that cannot be bound proves --host reaches bind(2) instead of
  // being silently ignored.
  const Capture capture = run_capture(exe, {"--host", "192.0.2.1", "--port", std::to_string(reserve_free_port())});
  check(!exited_ok(capture.status), "unbindable --host is rejected");
  check(capture.output.find("192.0.2.1") != std::string::npos, "bind error names the requested host");
}

void test_real_service(const std::string &exe) {
  std::printf("\n[real service readiness]\n");
  const std::uint16_t port = reserve_free_port();
  Child child = spawn_child(exe, {"--host", "127.0.0.1", "--port", std::to_string(port)});
  check(port_accepting(port, "127.0.0.1", 5000), "real service listens on the requested loopback port");

  const HttpResult health = http_get(port, "/health");
  check(health.connected && health.status == 503, "unloaded /health returns 503");
  check(health.body.find("\"status\":\"not_loaded\"") != std::string::npos,
        "unloaded /health reports not_loaded");
  check(health.body.find("\"ok\"") == std::string::npos, "unloaded /health never claims ok");
  for (const char *path : {"/props", "/v1/models"}) {
    const HttpResult metadata = http_get(port, path);
    check(metadata.connected && metadata.status == 503,
          std::string("unloaded ") + path + " returns 503");
    check(metadata.body.find("\"status\":\"not_loaded\"") != std::string::npos &&
              metadata.body.find("\"ready\":false") != std::string::npos,
          std::string("unloaded ") + path + " reports status=not_loaded ready=false");
    check(metadata.body.find("index_signature") == std::string::npos,
          std::string("unloaded ") + path + " never emits model signatures");
  }

  bool became_ready = false;
  for (int attempt = 0; attempt < 10; ++attempt) {
    ::usleep(40 * 1000);
    if (http_get(port, "/health").status == 200) became_ready = true;
  }
  check(!became_ready, "real service never reports ready without a loaded model");

  const HttpResult missing = http_get(port, "/does-not-exist");
  check(missing.status == 404, "unknown route returns 404");

  const std::string log_before_exit = read_file(child.output_path);
  check(log_before_exit.find("listening") != std::string::npos, "service logs its listen address");
  check(log_before_exit.find("not loaded") != std::string::npos, "service log states the model is not loaded");

  const int status = stop_child(child);
  check(exited_ok(status), "SIGTERM shuts the service down cleanly");
  check(port_released(port), "exiting service releases its port");
  ::unlink(child.output_path.c_str());
}

void test_fixture(const std::string &exe) {
  std::printf("\n[health fixture]\n");
  const std::uint16_t port = reserve_free_port();
  Child child = spawn_child(exe, {"--host", "127.0.0.1", "--port", std::to_string(port), "--ready-on-signal"});
  check(port_accepting(port, "127.0.0.1", 5000), "fixture listens on the requested loopback port");
  check(http_get(port, "/health").status == 503, "fixture starts unready");

  ::kill(child.pid, SIGUSR1);
  bool ready = false;
  for (int attempt = 0; attempt < 100; ++attempt) {
    const HttpResult health = http_get(port, "/health");
    if (health.status == 200) {
      ready = true;
      check(health.body.find("\"status\":\"ok\"") != std::string::npos, "ready /health returns ok");
      break;
    }
    ::usleep(20 * 1000);
  }
  check(ready, "fixture reports ready after the scripted readiness signal");

  const int status = stop_child(child);
  check(exited_ok(status), "fixture shuts down cleanly");
  check(port_released(port), "fixture releases its port");
  ::unlink(child.output_path.c_str());
}

void test_defaults(const std::string &exe) {
  std::printf("\n[default host and port]\n");
  if (!port_bindable(8080)) {
    std::printf("SKIP 127.0.0.1:8080 is already in use in this environment\n");
    return;
  }
  Child child = spawn_child(exe, {});
  check(port_accepting(8080, "127.0.0.1", 5000), "service listens on default 127.0.0.1:8080");
  check(http_get(8080, "/health").status == 503, "default instance is not ready without a model");
  const int status = stop_child(child);
  check(exited_ok(status), "default instance shuts down cleanly");
  check(port_released(8080), "default instance releases port 8080");
  ::unlink(child.output_path.c_str());
}

}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc != 3) {
    std::fprintf(stderr, "usage: blackbox_tests <ghost-ane-embed> <health_fixture>\n");
    return 2;
  }
  const std::string real_service = argv[1];
  const std::string fixture = argv[2];
  for (const std::string *exe : {&real_service, &fixture}) {
    if (::access(exe->c_str(), X_OK) != 0) {
      std::fprintf(stderr, "not executable: %s\n", exe->c_str());
      return 2;
    }
  }

  test_help(real_service);
  test_invalid_options(real_service);
  test_host_binding(real_service);
  test_real_service(real_service);
  test_fixture(fixture);
  test_defaults(real_service);

  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
