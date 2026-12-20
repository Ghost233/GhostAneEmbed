#pragma once

#include <chrono>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "http_server.h"

namespace ghostane {

// Exact HTTP Content-Type for Prometheus text exposition format version 0.0.4.
inline constexpr const char *kPrometheusContentType =
    "text/plain; version=0.0.4; charset=utf-8";

// Live process memory observation read from the kernel. rss_bytes is
// MACH_TASK_BASIC_INFO.resident_size, the same resident-size quantity reported
// by ps -o rss= (bytes vs KiB); physical_footprint_bytes is
// TASK_VM_INFO.phys_footprint. Failed reads leave the corresponding valid flag
// false so callers never publish an invented zero.
struct ProcessMemoryObservation {
  bool rss_valid = false;
  std::uint64_t rss_bytes = 0;
  bool physical_footprint_valid = false;
  std::uint64_t physical_footprint_bytes = 0;
};

// Reads the current process memory using mach_task_basic_info and task_vm_info.
ProcessMemoryObservation read_process_memory();

enum class EmbeddingStage { kPreparing, kEmbedding, kResponding };

// Thread-safe collection and Prometheus rendering of optional runtime metrics
// (T11, enabled only by --metrics). Counters, duration histograms, in-flight
// and queue gauges are updated by the HTTP dispatch path through RequestTimer;
// modality tower observations are reported by the tower lifecycle owner
// (T39a/T39b hooks) and never inferred from request paths. /metrics scrapes
// themselves are not application traffic and are excluded from all counters.
class MetricsRegistry {
 public:
  explicit MetricsRegistry(bool enabled = false, int parallelism = 0);

  bool enabled() const { return enabled_; }

  // Duration histogram upper bounds in seconds; the +Inf bucket is implicit.
  static const std::vector<double> &duration_buckets();

  // Normalizes a request path to one of the bounded endpoint labels
  // (/v1/embeddings, /health, /props, /v1/models, /tokenize, /detokenize);
  // everything else collapses to "other".
  static std::string normalize_endpoint(const std::string &path);

  // Thread-safe request lifecycle gauges. request_started() increments the
  // in-flight gauge; request_finished() decrements it without underflow.
  void request_started();
  void request_finished();
  // In-process queue observation for fully parsed POST /v1/embeddings requests
  // waiting for a dispatch worker (-np/--parallel). HttpServerHooks in main.cpp calls these
  // when HttpServer pushes/pops its real request queue; default -np 1 has one
  // dispatch worker, so the gauge is normally zero except concurrent arrivals
  // waiting while that single worker is occupied. OS listen backlog and
  // connections still sending headers/body are never counted.
  void enqueue_request();
  void dequeue_request();

  // Records one classified application response (without touching in-flight).
  // For a 200 POST /v1/embeddings response the actual usage.prompt_tokens and
  // usage.total_tokens are read from the response JSON; malformed or
  // non-success responses never change the token counters. Negative or
  // non-finite durations are clamped to zero.
  void record_http_request(const std::string &path, const std::string &method, int status,
                           double duration_seconds, const std::string &response_body);

  // Reports the latest modality tower observation. state must be one of
  // "unavailable", "unloaded", "loading", "loaded", "unloading". memory_bytes
  // is optional backend-supplied tower memory accounting (omitted when unknown
  // rather than emitting zero). The registry samples the real process RSS at
  // each state update for coarse external correlation.
  bool set_modality_tower(const std::string &tower, const std::string &state, bool available,
                          std::optional<std::uint64_t> memory_bytes = std::nullopt);

  std::uint64_t in_flight_requests() const;
  std::uint64_t queue_depth() const;

  // Renders the complete Prometheus 0.0.4 exposition text (ending in newline),
  // sampling the live process memory gauges at scrape time.
  std::string render_prometheus() const;
  std::string render_slots() const;

 private:
  friend class RequestTimer;
  struct SlotObservation {
    std::uint64_t task_id;
    EmbeddingStage stage;
    std::chrono::steady_clock::time_point started;
  };
  void update_slot(int slot, EmbeddingStage stage, std::chrono::steady_clock::time_point started);
  void clear_slot(int slot);
  struct TowerObservation {
    std::string state;
    bool available = false;
    bool has_memory_bytes = false;
    std::uint64_t memory_bytes = 0;
    bool has_rss_sample = false;
    std::uint64_t rss_bytes = 0;
  };
  struct Histogram {
    explicit Histogram(std::size_t buckets) : bucket_counts(buckets, 0) {}
    std::vector<std::uint64_t> bucket_counts;
    std::uint64_t count = 0;
    double sum = 0.0;
  };

  bool enabled_;
  mutable std::mutex mutex_;
  std::map<std::tuple<std::string, std::string, int>, std::uint64_t> request_totals_;
  std::map<std::string, Histogram> request_durations_;
  std::uint64_t prompt_tokens_ = 0;
  std::uint64_t total_tokens_ = 0;
  std::uint64_t in_flight_ = 0;
  std::uint64_t queue_depth_ = 0;
  std::uint64_t next_task_id_ = 0;
  std::vector<std::optional<SlotObservation>> slots_;
  std::map<std::string, TowerObservation> towers_;
};

// RAII lifecycle for one application request dispatched to the HTTP handler.
// Construction marks the request in flight; finish() records the response and
// releases it. Destruction without finish() records an internal-error
// classification so exceptions never leak the in-flight gauge. finish() is
// idempotent.
class RequestTimer {
 public:
  RequestTimer(MetricsRegistry &metrics, const HttpRequest &request);
  ~RequestTimer();
  RequestTimer(const RequestTimer &) = delete;
  RequestTimer &operator=(const RequestTimer &) = delete;

  void finish(const HttpResponse &response);
  void embedding_stage(EmbeddingStage stage);

 private:
  MetricsRegistry &metrics_;
  std::string path_;
  std::string method_;
  std::chrono::steady_clock::time_point started_;
  int slot_;
  bool finished_ = false;
};

// Handles GET/HEAD /metrics. Returns nullopt for other paths. When metrics are
// disabled GET/HEAD answer HTTP 404 with an explicit diagnostic naming
// --metrics; enabled requests return the Prometheus text exposition format
// with kPrometheusContentType. Non-GET/HEAD methods answer 405.
std::optional<HttpResponse> handle_metrics_request(const HttpRequest &request,
                                                   const MetricsRegistry &metrics);
std::optional<HttpResponse> handle_slots_request(const HttpRequest &request,
                                                 const MetricsRegistry &metrics);

}  // namespace ghostane
