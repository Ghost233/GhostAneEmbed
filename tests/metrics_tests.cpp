// Unit tests for optional runtime metrics (T11).
// Pure unit coverage for the metrics registry, Prometheus text exposition,
// /metrics gating and the --metrics CLI switch; real process behavior is
// covered by metrics_blackbox_tests.

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "cli.h"
#include "http_server.h"
#include "json_dom.h"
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

// Returns the value token for an exact sample name/label prefix, or an empty
// string when the sample is absent. Prometheus samples render as "<name> <v>".
std::string sample_token(const std::string &text, const std::string &sample) {
  const std::string prefix = sample + " ";
  std::size_t start = 0;
  while (start < text.size()) {
    std::size_t end = text.find('\n', start);
    if (end == std::string::npos) end = text.size();
    if (text.compare(start, prefix.size(), prefix) == 0) {
      return text.substr(start + prefix.size(), end - start - prefix.size());
    }
    start = end + 1;
  }
  return "";
}

bool sample_number(const std::string &text, const std::string &sample, double *out) {
  const std::string token = sample_token(text, sample);
  if (token.empty()) return false;
  char *end = nullptr;
  const double value = std::strtod(token.c_str(), &end);
  if (end == token.c_str() || *end != '\0' || !std::isfinite(value)) return false;
  *out = value;
  return true;
}

bool sample_is(const std::string &text, const std::string &sample, double expected) {
  double value = 0.0;
  return sample_number(text, sample, &value) && std::fabs(value - expected) < 1e-9;
}

std::string embedding_body(int prompt_tokens, int total_tokens) {
  return "{\"model\":\"embeddinggemma-2\",\"object\":\"list\",\"usage\":{\"prompt_tokens\":" +
         std::to_string(prompt_tokens) + ",\"total_tokens\":" + std::to_string(total_tokens) +
         "},\"data\":[{\"object\":\"embedding\",\"index\":0,\"embedding\":[0.1]}]}";
}

ghostane::HttpResponse response(int status, const std::string &body = "{}") {
  return ghostane::HttpResponse{status, "application/json", body};
}

bool has_family(const std::string &text, const std::string &name, const std::string &type) {
  return has(text, "# HELP " + name + " ") && has(text, "# TYPE " + name + " " + type + "\n");
}

void test_cli_metrics_flag() {
  std::printf("\n[cli --metrics]\n");
  {
    const auto parsed = ghostane::parse_cli({});
    check(parsed.ok() && !parsed.options.metrics, "--metrics defaults to disabled");
  }
  {
    const auto parsed = ghostane::parse_cli({"--metrics"});
    check(parsed.ok() && parsed.options.metrics, "--metrics enables metrics collection");
  }
  {
    const auto parsed = ghostane::parse_cli({"-m", "model-dir", "--metrics", "--ane-quant", "fp16"});
    check(parsed.ok() && parsed.options.metrics && parsed.options.model == "model-dir" &&
              parsed.options.ane_quant == ghostane::AneQuantMode::kFp16,
          "--metrics composes with serving options");
  }
  {
    const auto parsed = ghostane::parse_cli({"--metrics", "--metrics"});
    check(parsed.ok() && parsed.options.metrics, "--metrics is idempotent when repeated");
  }
  {
    const auto parsed = ghostane::parse_cli({"--self-check", "-m", "model-dir", "--metrics"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "--metrics") &&
              has(parsed.error, "serving mode"),
          "--metrics is rejected outside serving mode (--self-check) with exit code 2");
  }
  {
    const auto parsed = ghostane::parse_cli(
        {"--metrics", "--chunk-state-check", "cases.json", "-m", "model-dir", "--chunk-sizes", "64"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && has(parsed.error, "--metrics"),
          "--metrics is rejected outside serving mode (--chunk-state-check) with exit code 2");
  }
  {
    const std::string help = ghostane::help_text();
    check(has(help, "--metrics") && has(help, "Prometheus") && has(help, "GET /metrics") &&
              has(help, "disabled") && has(help, "version=0.0.4"),
          "--help documents --metrics, default-off behavior and Prometheus content type");
  }
}

void test_endpoint_normalization() {
  std::printf("\n[endpoint normalization]\n");
  check(ghostane::MetricsRegistry::normalize_endpoint("/v1/embeddings") == "/v1/embeddings",
        "/v1/embeddings keeps its own endpoint label");
  check(ghostane::MetricsRegistry::normalize_endpoint("/health") == "/health", "/health is a known endpoint");
  check(ghostane::MetricsRegistry::normalize_endpoint("/props") == "/props", "/props is a known endpoint");
  check(ghostane::MetricsRegistry::normalize_endpoint("/v1/models") == "/v1/models",
        "/v1/models is a known endpoint");
  check(ghostane::MetricsRegistry::normalize_endpoint("/tokenize") == "/tokenize",
        "/tokenize is a known endpoint");
  check(ghostane::MetricsRegistry::normalize_endpoint("/detokenize") == "/detokenize",
        "/detokenize is a known endpoint");
  check(ghostane::MetricsRegistry::normalize_endpoint("/does-not-exist") == "other",
        "unknown paths collapse to endpoint=other to bound label cardinality");
  {
    ghostane::MetricsRegistry registry(true);
    ghostane::HttpRequest request;
    request.method = "GET";
    request.target = "/metrics";
    const auto response = ghostane::handle_metrics_request(request, registry);
    check(response.has_value() && sample_is(registry.render_prometheus(), "ghostane_requests_in_flight", 0) &&
              registry.render_prometheus().find("ghostane_http_requests_total{") == std::string::npos,
          "scraping /metrics itself is not recorded as an application request");
  }
}

void test_metrics_endpoint_gating() {
  std::printf("\n[/metrics endpoint gating]\n");
  ghostane::HttpRequest get;
  get.method = "GET";
  get.target = "/metrics";
  {
    ghostane::MetricsRegistry disabled(false);
    const auto response = ghostane::handle_metrics_request(get, disabled);
    check(response.has_value(), "GET /metrics is owned by the metrics handler");
    if (response) {
      check(response->status == 404, "disabled metrics return HTTP 404");
      check(response->content_type == "application/json", "disabled metrics error uses application/json");
      check(has(response->body, "--metrics") && has(response->body, "disabled") && has(response->body, "\"error\""),
            "disabled /metrics error explicitly names --metrics");
      check(!has(response->body, "# HELP") && !has(response->body, "ghostane_"),
            "disabled /metrics leaks no metric samples");
    }
  }
  {
    ghostane::MetricsRegistry enabled(true);
    const auto response = ghostane::handle_metrics_request(get, enabled);
    check(response.has_value() && response->status == 200, "enabled GET /metrics returns HTTP 200");
    if (response) {
      check(response->content_type == ghostane::kPrometheusContentType &&
                response->content_type == "text/plain; version=0.0.4; charset=utf-8",
            "enabled /metrics uses exact Prometheus 0.0.4 content type");
      check(!response->body.empty() && response->body.back() == '\n', "enabled /metrics body ends with newline");
    }
  }
  {
    ghostane::MetricsRegistry enabled(true);
    ghostane::HttpRequest post = get;
    post.method = "POST";
    const auto response = ghostane::handle_metrics_request(post, enabled);
    check(response && response->status == 405, "POST /metrics returns 405 method not allowed");
  }
  {
    ghostane::MetricsRegistry enabled(true);
    ghostane::HttpRequest other = get;
    other.target = "/v1/embeddings";
    check(!ghostane::handle_metrics_request(other, enabled).has_value(),
          "non-/metrics paths are not handled by the metrics endpoint");
  }
}

void test_embedding_slots() {
  const ghostane::HttpRequest query{"GET", "/slots", {}};
  ghostane::MetricsRegistry disabled(false, 4);
  check(ghostane::handle_slots_request(query, disabled)->status == 404, "slots obey --metrics");
  ghostane::MetricsRegistry registry(true, 4);
  auto rows = [&]() { return ghostane::Json::parse(ghostane::handle_slots_request(query, registry)->body).as_array(); };
  check(rows().size() == 4 && !rows()[2].at("is_processing").as_bool(), "all workers start idle");
  ghostane::HttpRequest request{"POST", "/v1/embeddings", "not-in-telemetry"};
  request.dispatch_slot = 2;
  {
    ghostane::RequestTimer timer(registry, request);
    timer.embedding_stage(ghostane::EmbeddingStage::kPreparing);
    const auto active = rows()[2];
    check(active.at("is_processing").as_bool() && active.at("phase").as_string() == "preparing",
          "active observation belongs to the real worker");
    timer.embedding_stage(ghostane::EmbeddingStage::kEmbedding);
    const auto updated = rows()[2];
    check(active.at("id_task").as_int64() == updated.at("id_task").as_int64() &&
              updated.at("phase").as_string() == "embedding" && updated.at("elapsed_ms").as_int64() >= 0,
          "phase updates preserve request identity and elapsed time");
    check(!has(registry.render_slots(), request.body), "monitoring never exposes request data");
  }
  check(!rows()[2].at("is_processing").as_bool(), "aborted request releases its worker observation");
}

void test_empty_registry_format() {
  std::printf("\n[empty registry exposition]\n");
  ghostane::MetricsRegistry registry(true);
  const std::string text = registry.render_prometheus();
  check(has_family(text, "ghostane_http_requests_total", "counter"), "request counter family is declared");
  check(has_family(text, "ghostane_http_request_duration_seconds", "histogram"),
        "request duration histogram family is declared");
  check(has_family(text, "ghostane_embedding_prompt_tokens_total", "counter"),
        "prompt token counter family is declared");
  check(has_family(text, "ghostane_embedding_total_tokens_total", "counter"),
        "total token counter family is declared");
  check(has_family(text, "ghostane_requests_in_flight", "gauge"), "in-flight gauge family is declared");
  check(has_family(text, "ghostane_request_queue_depth", "gauge"), "queue depth gauge family is declared");
  check(has_family(text, "ghostane_process_resident_memory_bytes", "gauge"), "process RSS gauge family is declared");
  check(has_family(text, "ghostane_process_physical_footprint_bytes", "gauge"),
        "process physical footprint gauge family is declared");
  check(has_family(text, "ghostane_modality_tower_loaded", "gauge"), "modality tower loaded gauge family is declared");
  check(has_family(text, "ghostane_modality_tower_info", "gauge"), "modality tower info gauge family is declared");
  check(has_family(text, "ghostane_modality_tower_memory_bytes", "gauge"),
        "modality tower memory gauge family is declared");
  check(has_family(text, "ghostane_modality_tower_process_rss_bytes", "gauge"),
        "modality tower RSS observation gauge family is declared");
  check(sample_is(text, "ghostane_embedding_prompt_tokens_total", 0), "empty registry reports zero prompt tokens");
  check(sample_is(text, "ghostane_embedding_total_tokens_total", 0), "empty registry reports zero total tokens");
  check(sample_is(text, "ghostane_requests_in_flight", 0), "empty registry reports zero in-flight requests");
  check(sample_is(text, "ghostane_request_queue_depth", 0), "empty registry reports zero queue depth");
  check(sample_is(text, "ghostane_http_request_duration_seconds_count{endpoint=\"/v1/embeddings\"}", 0),
        "embedding duration histogram is pre-registered at zero count");
  check(sample_is(text, "ghostane_http_request_duration_seconds_sum{endpoint=\"/v1/embeddings\"}", 0),
        "embedding duration histogram is pre-registered at zero sum");
  check(sample_is(text, "ghostane_http_request_duration_seconds_bucket{endpoint=\"/v1/embeddings\",le=\"+Inf\"}", 0),
        "embedding duration histogram +Inf bucket starts at zero");
  for (const double bound : ghostane::MetricsRegistry::duration_buckets()) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.9g", bound);
    const std::string sample =
        std::string("ghostane_http_request_duration_seconds_bucket{endpoint=\"/v1/embeddings\",le=\"") + buffer +
        "\"}";
    check(sample_is(text, sample, 0), std::string("embedding histogram bucket le=") + buffer + " starts at zero");
  }
  double rss = 0.0;
  double footprint = 0.0;
  check(sample_number(text, "ghostane_process_resident_memory_bytes", &rss) && rss > 0.0,
        "empty registry still samples a positive live process RSS");
  check(sample_number(text, "ghostane_process_physical_footprint_bytes", &footprint) && footprint > 0.0,
        "empty registry reports a positive live physical footprint");
  check(!has(text, "NaN") && !has(text, "nan"), "exposition contains no NaN values");
  check(text.find("ghostane_http_requests_total{") == std::string::npos,
        "no request series exists before any request");
}

void test_request_counters_tokens_and_histogram() {
  std::printf("\n[request counters, tokens and histogram]\n");
  ghostane::MetricsRegistry registry(true);
  registry.record_http_request("/health", "GET", 200, 0.004, "{\"status\":\"ok\"}");
  std::string text = registry.render_prometheus();
  check(sample_is(text, "ghostane_http_requests_total{endpoint=\"/health\",method=\"GET\",status=\"200\"}", 1),
        "health GET 200 increments the health request counter");
  check(sample_is(text, "ghostane_embedding_prompt_tokens_total", 0) &&
            sample_is(text, "ghostane_embedding_total_tokens_total", 0),
        "non-embedding requests never touch embedding token counters");
  check(sample_is(text, "ghostane_http_request_duration_seconds_count{endpoint=\"/health\"}", 1),
        "health request increments the health duration histogram count");

  registry.record_http_request("/v1/embeddings", "POST", 200, 0.004, embedding_body(4, 4));
  text = registry.render_prometheus();
  check(sample_is(text, "ghostane_http_requests_total{endpoint=\"/v1/embeddings\",method=\"POST\",status=\"200\"}", 1),
        "successful embedding increments endpoint/method/status counter");
  check(sample_is(text, "ghostane_embedding_prompt_tokens_total", 4) &&
            sample_is(text, "ghostane_embedding_total_tokens_total", 4),
        "successful embedding accumulates actual prompt/total tokens from usage");
  check(sample_is(text, "ghostane_http_request_duration_seconds_count{endpoint=\"/v1/embeddings\"}", 1),
        "embedding duration histogram count records the request");
  check(sample_is(text, "ghostane_http_request_duration_seconds_sum{endpoint=\"/v1/embeddings\"}", 0.004),
        "embedding duration histogram sum records the duration");
  check(sample_is(text, "ghostane_http_request_duration_seconds_bucket{endpoint=\"/v1/embeddings\",le=\"0.01\"}", 1),
        "0.004s observation is counted in the 0.01 cumulative bucket");
  check(sample_is(text, "ghostane_http_request_duration_seconds_bucket{endpoint=\"/v1/embeddings\",le=\"+Inf\"}", 1),
        "+Inf bucket matches the observation count");

  registry.record_http_request("/v1/embeddings", "POST", 200, 0.02, embedding_body(7, 7));
  registry.record_http_request("/v1/embeddings", "POST", 400, 0.006, "{\"error\":\"rejected\"}");
  registry.record_http_request("/v1/embeddings", "POST", 503, 0.001, "{\"error\":\"model not loaded\"}");
  registry.record_http_request("/unknown", "POST", 404, 0.002, "{\"error\":\"not found\"}");
  text = registry.render_prometheus();
  check(sample_is(text, "ghostane_http_requests_total{endpoint=\"/v1/embeddings\",method=\"POST\",status=\"200\"}", 2),
        "repeated successful embeddings accumulate in the same status series");
  check(sample_is(text, "ghostane_http_requests_total{endpoint=\"/v1/embeddings\",method=\"POST\",status=\"400\"}", 1),
        "client rejection is classified as status=400");
  check(sample_is(text, "ghostane_http_requests_total{endpoint=\"/v1/embeddings\",method=\"POST\",status=\"503\"}", 1),
        "not-ready rejection is classified as status=503");
  check(sample_is(text, "ghostane_http_requests_total{endpoint=\"other\",method=\"POST\",status=\"404\"}", 1),
        "unknown endpoint is counted under endpoint=other");
  check(sample_is(text, "ghostane_embedding_prompt_tokens_total", 11) &&
            sample_is(text, "ghostane_embedding_total_tokens_total", 11),
        "only successful embeddings add tokens; rejected requests leave counters unchanged");
  check(sample_is(text, "ghostane_http_request_duration_seconds_count{endpoint=\"/v1/embeddings\"}", 4),
        "duration histogram counts every classified embedding response");
  double sum = 0.0;
  sample_number(text, "ghostane_http_request_duration_seconds_sum{endpoint=\"/v1/embeddings\"}", &sum);
  check(std::fabs(sum - (0.004 + 0.02 + 0.006 + 0.001)) < 1e-9, "duration histogram sum adds all durations");
  check(sample_is(text, "ghostane_http_request_duration_seconds_bucket{endpoint=\"/v1/embeddings\",le=\"0.01\"}", 3),
        "cumulative bucket le=0.01 counts 0.004, 0.006 and 0.001 observations");
  check(sample_is(text, "ghostane_http_request_duration_seconds_bucket{endpoint=\"/v1/embeddings\",le=\"0.025\"}", 4),
        "cumulative bucket le=0.025 additionally counts the 0.02 observation");
  check(sample_is(text, "ghostane_http_request_duration_seconds_bucket{endpoint=\"/v1/embeddings\",le=\"+Inf\"}", 4),
        "+Inf bucket equals total histogram count");
  check(sample_is(text, "ghostane_http_request_duration_seconds_bucket{endpoint=\"/v1/embeddings\",le=\"0.1\"}", 4),
        "larger cumulative buckets retain all observations");
  check(has(text, "# TYPE ghostane_http_request_duration_seconds histogram"),
        "histogram family is rendered with type histogram");

  // Malformed or non-qualifying usage bodies never invent token increments.
  registry.record_http_request("/v1/embeddings", "POST", 200, 0.001, "not json");
  registry.record_http_request("/v1/embeddings", "POST", 200, 0.001, "{\"usage\":{\"prompt_tokens\":9}}");
  registry.record_http_request("/v1/embeddings", "POST", 200, 0.001,
                               "{\"usage\":{\"prompt_tokens\":-1,\"total_tokens\":2}}");
  registry.record_http_request("/v1/embeddings", "POST", 200, 0.001,
                               "{\"usage\":{\"prompt_tokens\":1.5,\"total_tokens\":2}}");
  registry.record_http_request("/v1/embeddings", "POST", 400, 0.001, embedding_body(99, 99));
  text = registry.render_prometheus();
  check(sample_is(text, "ghostane_embedding_prompt_tokens_total", 11) &&
            sample_is(text, "ghostane_embedding_total_tokens_total", 11),
        "malformed, missing, negative, fractional or non-200 usage never changes token counters");
  check(sample_is(text, "ghostane_http_requests_total{endpoint=\"/v1/embeddings\",method=\"POST\",status=\"200\"}", 6),
        "all 200 embeddings still count even when usage cannot be observed");

  // Invalid measurements are clamped to zero duration rather than emitted as NaN/negative.
  registry.record_http_request("/health", "GET", 500, -1.0, "");
  registry.record_http_request("/health", "GET", 500, std::nan(""), "");
  text = registry.render_prometheus();
  check(sample_is(text, "ghostane_http_requests_total{endpoint=\"/health\",method=\"GET\",status=\"500\"}", 2),
        "negative/NaN durations still record the request classification");
  double health_sum = 0.0;
  sample_number(text, "ghostane_http_request_duration_seconds_sum{endpoint=\"/health\"}", &health_sum);
  check(std::fabs(health_sum - 0.004) < 1e-9, "negative or non-finite durations are clamped to zero, never NaN");
  check(!has(text, "NaN") && !has(text, "nan"), "rendered exposition contains no NaN after bad durations");
}

void test_modality_towers_and_escaping() {
  std::printf("\n[modality tower observations]\n");
  ghostane::MetricsRegistry registry(true);
  check(!registry.set_modality_tower("", "loaded", true), "empty tower name is rejected");
  check(!registry.set_modality_tower("text", "bogus", true), "unknown tower state is rejected");
  check(registry.set_modality_tower("text", "loaded", true, 123456),
        "loaded tower with backend-supplied memory accounting is accepted");
  check(registry.set_modality_tower("vision", "unloaded", true), "unloaded available tower is accepted");
  check(registry.set_modality_tower("audio", "unavailable", false), "unavailable tower is accepted");
  std::string text = registry.render_prometheus();
  check(sample_is(text, "ghostane_modality_tower_loaded{tower=\"text\"}", 1), "loaded tower exports loaded=1");
  check(sample_is(text, "ghostane_modality_tower_loaded{tower=\"vision\"}", 0), "unloaded tower exports loaded=0");
  check(sample_is(text, "ghostane_modality_tower_loaded{tower=\"audio\"}", 0), "unavailable tower exports loaded=0");
  check(sample_is(text, "ghostane_modality_tower_info{tower=\"text\",state=\"loaded\",available=\"yes\"}", 1),
        "tower info exposes loaded state and availability");
  check(sample_is(text, "ghostane_modality_tower_info{tower=\"vision\",state=\"unloaded\",available=\"yes\"}", 1),
        "unloaded tower info exposes state and availability");
  check(sample_is(text, "ghostane_modality_tower_info{tower=\"audio\",state=\"unavailable\",available=\"no\"}", 1),
        "unavailable tower info exposes state and availability");
  check(sample_is(text, "ghostane_modality_tower_memory_bytes{tower=\"text\"}", 123456),
        "backend-supplied tower memory observation is exported");
  check(text.find("ghostane_modality_tower_memory_bytes{tower=\"vision\"}") == std::string::npos &&
            text.find("ghostane_modality_tower_memory_bytes{tower=\"audio\"}") == std::string::npos,
        "tower memory is omitted rather than invented when the backend has no measurement");
  double rss = 0.0;
  check(sample_number(text, "ghostane_modality_tower_process_rss_bytes{tower=\"text\"}", &rss) && rss > 0.0,
        "tower state update samples the real process RSS");
  check(sample_number(text, "ghostane_modality_tower_process_rss_bytes{tower=\"vision\"}", &rss) && rss > 0.0,
        "each observed tower carries its process RSS observation sample");
  check(registry.set_modality_tower("text", "unloading", true), "unloading transition accepted");
  text = registry.render_prometheus();
  check(sample_is(text, "ghostane_modality_tower_loaded{tower=\"text\"}", 0), "unloading tower exports loaded=0");
  check(sample_is(text, "ghostane_modality_tower_info{tower=\"text\",state=\"unloading\",available=\"yes\"}", 1),
        "unloading state is observable for release verification");
  check(text.find("ghostane_modality_tower_memory_bytes{tower=\"text\"}") == std::string::npos,
        "previously reported memory is cleared when a later observation has no measurement");
  check(registry.set_modality_tower("text", "unloaded", true), "unloaded transition accepted");
  check(registry.set_modality_tower("text", "loaded", true), "reload transition accepted");
  text = registry.render_prometheus();
  check(sample_is(text, "ghostane_modality_tower_loaded{tower=\"text\"}", 1),
        "reloaded tower returns to loaded=1");
  check(has(text, "# HELP ghostane_modality_tower_process_rss_bytes "),
        "tower RSS family carries HELP text for T39a/T39b correlation");

  ghostane::MetricsRegistry escaped(true);
  check(escaped.set_modality_tower("vi\"s\\ion\nx", "loaded", true), "label escaping test tower accepted");
  text = escaped.render_prometheus();
  check(has(text, "ghostane_modality_tower_loaded{tower=\"vi\\\"s\\\\ion\\nx\"} 1"),
        "Prometheus label values escape backslash, quote and newline");
}

void test_in_flight_queue_and_raii() {
  std::printf("\n[in-flight, queue depth and RAII]\n");
  ghostane::MetricsRegistry registry(true);
  registry.enqueue_request();
  registry.enqueue_request();
  registry.enqueue_request();
  std::string text = registry.render_prometheus();
  check(sample_is(text, "ghostane_request_queue_depth", 3), "queued requests are reflected by queue depth gauge");
  registry.dequeue_request();
  registry.dequeue_request();
  registry.dequeue_request();
  registry.dequeue_request();
  check(sample_is(registry.render_prometheus(), "ghostane_request_queue_depth", 0),
        "queue depth returns to zero and cannot underflow");

  {
    ghostane::HttpRequest request;
    request.method = "POST";
    request.target = "/v1/embeddings";
    ghostane::RequestTimer timer(registry, request);
    text = registry.render_prometheus();
    check(sample_is(text, "ghostane_requests_in_flight", 1), "active RequestTimer exposes in-flight=1");
    timer.finish(response(200, embedding_body(3, 3)));
    timer.finish(response(200, embedding_body(3, 3)));
    text = registry.render_prometheus();
    check(sample_is(text, "ghostane_requests_in_flight", 0), "finished RequestTimer returns in-flight to zero");
    check(sample_is(text, "ghostane_http_requests_total{endpoint=\"/v1/embeddings\",method=\"POST\",status=\"200\"}", 1),
          "calling finish twice does not double-count the request");
    check(sample_is(text, "ghostane_embedding_prompt_tokens_total", 3),
          "calling finish twice does not double-count tokens");
  }
  {
    ghostane::HttpRequest request;
    request.method = "GET";
    request.target = "/health";
    {
      ghostane::RequestTimer timer(registry, request);
    }
    text = registry.render_prometheus();
    check(sample_is(text, "ghostane_requests_in_flight", 0), "unfinished RequestTimer releases in-flight on scope exit");
    check(sample_is(text, "ghostane_http_requests_total{endpoint=\"/health\",method=\"GET\",status=\"500\"}", 1),
          "unfinished RequestTimer records an internal error classification on scope exit");
  }

  // Four concurrent requests: all remain in flight until released, then drain.
  std::mutex mutex;
  std::condition_variable ready;
  std::condition_variable release;
  int entered = 0;
  bool let_go = false;
  std::vector<std::thread> threads;
  for (int i = 0; i < 4; ++i) {
    threads.emplace_back([&] {
      ghostane::HttpRequest request;
      request.method = "POST";
      request.target = "/v1/embeddings";
      ghostane::RequestTimer timer(registry, request);
      registry.enqueue_request();
      {
        std::lock_guard<std::mutex> lock(mutex);
        ++entered;
        ready.notify_all();
      }
      {
        std::unique_lock<std::mutex> lock(mutex);
        release.wait(lock, [&] { return let_go; });
      }
      registry.dequeue_request();
      timer.finish(response(200, embedding_body(2, 2)));
    });
  }
  {
    std::unique_lock<std::mutex> lock(mutex);
    ready.wait(lock, [&] { return entered == 4; });
    text = registry.render_prometheus();
    check(sample_is(text, "ghostane_requests_in_flight", 4), "four concurrent in-flight requests are observed as gauge=4");
    check(sample_is(text, "ghostane_request_queue_depth", 4), "four concurrent queued observations are observed as gauge=4");
    let_go = true;
  }
  release.notify_all();
  for (auto &thread : threads) thread.join();
  text = registry.render_prometheus();
  check(sample_is(text, "ghostane_requests_in_flight", 0) && sample_is(text, "ghostane_request_queue_depth", 0),
        "in-flight and queue gauges return to zero after concurrent requests drain");
  check(sample_is(text, "ghostane_http_requests_total{endpoint=\"/v1/embeddings\",method=\"POST\",status=\"200\"}", 5),
        "concurrent completions accumulate exactly (1 earlier + 4 concurrent)");
  check(sample_is(text, "ghostane_embedding_prompt_tokens_total", 3 + 4 * 2),
        "concurrent completions accumulate prompt tokens exactly");
  double after_concurrent = 0.0;
  sample_number(text, "ghostane_http_request_duration_seconds_count{endpoint=\"/v1/embeddings\"}", &after_concurrent);
  check(after_concurrent == 5.0, "concurrent completions accumulate histogram count exactly");
}

void test_multithreaded_accumulation() {
  std::printf("\n[multithreaded accumulation]\n");
  ghostane::MetricsRegistry registry(true);
  constexpr int kThreads = 8;
  constexpr int kIterations = 200;
  std::vector<std::thread> threads;
  for (int i = 0; i < kThreads; ++i) {
    threads.emplace_back([&registry, i] {
      ghostane::HttpRequest request;
      request.method = "POST";
      request.target = "/v1/embeddings";
      for (int j = 0; j < kIterations; ++j) {
        ghostane::RequestTimer timer(registry, request);
        if ((i + j) % 2 == 0) {
          timer.finish(response(200, embedding_body(3, 3)));
        } else {
          timer.finish(response(400, "{\"error\":\"rejected\"}"));
        }
      }
    });
  }
  for (auto &thread : threads) thread.join();
  const std::string text = registry.render_prometheus();
  const int total = kThreads * kIterations;
  const int successes = total / 2;
  check(sample_is(text, "ghostane_http_requests_total{endpoint=\"/v1/embeddings\",method=\"POST\",status=\"200\"}",
                  successes),
        "multithreaded 200 counter matches exact success count");
  check(sample_is(text, "ghostane_http_requests_total{endpoint=\"/v1/embeddings\",method=\"POST\",status=\"400\"}",
                  total - successes),
        "multithreaded 400 counter matches exact rejection count");
  check(sample_is(text, "ghostane_embedding_prompt_tokens_total", successes * 3) &&
            sample_is(text, "ghostane_embedding_total_tokens_total", successes * 3),
        "multithreaded token counters match exact encoded token sum");
  check(sample_is(text, "ghostane_http_request_duration_seconds_count{endpoint=\"/v1/embeddings\"}", total) &&
            sample_is(text, "ghostane_http_request_duration_seconds_bucket{endpoint=\"/v1/embeddings\",le=\"+Inf\"}",
                      total),
        "multithreaded histogram count and +Inf bucket match exact total");
  check(sample_is(text, "ghostane_requests_in_flight", 0), "multithreaded in-flight gauge ends at zero");
}

void test_process_memory_live() {
  std::printf("\n[process memory]\n");
  const ghostane::ProcessMemoryObservation memory = ghostane::read_process_memory();
  check(memory.rss_valid && memory.rss_bytes > 0, "mach task memory reports positive resident size");
  check(memory.rss_bytes < (1ull << 40), "resident size is a plausible byte quantity (below 1 TiB)");
  check(memory.physical_footprint_valid && memory.physical_footprint_bytes > 0,
        "task_vm_info reports positive physical footprint");
  const ghostane::ProcessMemoryObservation second = ghostane::read_process_memory();
  check(second.rss_valid && second.rss_bytes > 0, "repeated memory reads remain valid");
  ghostane::MetricsRegistry registry(true);
  const std::string text = registry.render_prometheus();
  double rss = 0.0;
  check(sample_number(text, "ghostane_process_resident_memory_bytes", &rss) && rss > 0.0,
        "rendered process RSS gauge carries the live mach reading");
  check(rss < 10.0 * static_cast<double>(1ull << 30), "rendered RSS is in bytes and under 10 GiB for the test process");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_cli_metrics_flag();
  test_endpoint_normalization();
  test_metrics_endpoint_gating();
  test_embedding_slots();
  test_empty_registry_format();
  test_request_counters_tokens_and_histogram();
  test_modality_towers_and_escaping();
  test_in_flight_queue_and_raii();
  test_multithreaded_accumulation();
  test_process_memory_live();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
