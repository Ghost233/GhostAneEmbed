#include "metrics.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <mach/mach.h>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "json.h"
#include "json_dom.h"

namespace ghostane {
namespace {

constexpr const char *kTowerStates[] = {"unavailable", "unloaded", "loading", "loaded", "unloading"};

const char *embedding_stage_name(EmbeddingStage stage) {
  switch (stage) {
    case EmbeddingStage::kPreparing: return "preparing";
    case EmbeddingStage::kEmbedding: return "embedding";
    case EmbeddingStage::kResponding: return "responding";
  }
  return "embedding";
}

bool is_valid_tower_state(const std::string &state) {
  for (const char *candidate : kTowerStates) {
    if (state == candidate) return true;
  }
  return false;
}

std::string escape_label_value(const std::string &value) {
  std::string escaped;
  escaped.reserve(value.size());
  for (const char c : value) {
    switch (c) {
      case '\\':
        escaped += "\\\\";
        break;
      case '"':
        escaped += "\\\"";
        break;
      case '\n':
        escaped += "\\n";
        break;
      default:
        escaped.push_back(c);
        break;
    }
  }
  return escaped;
}

std::string format_bound(double value) {
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "%.9g", value);
  return buffer;
}

std::string format_metric_double(double value) {
  if (!std::isfinite(value) || value < 0.0) value = 0.0;
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "%.9g", value);
  return buffer;
}

bool parse_usage_tokens(const std::string &body, std::uint64_t *prompt_tokens, std::uint64_t *total_tokens) {
  std::string error;
  const std::optional<json::Value> root = json::parse(body, &error);
  if (!root.has_value() || root->type != json::Value::Type::Object) return false;
  const json::Value *usage = root->find("usage");
  if (usage == nullptr || usage->type != json::Value::Type::Object) return false;
  const json::Value *prompt = usage->find("prompt_tokens");
  const json::Value *total = usage->find("total_tokens");
  if (prompt == nullptr || total == nullptr) return false;
  if (prompt->type != json::Value::Type::Number || total->type != json::Value::Type::Number) return false;
  if (!prompt->number_is_integer || !total->number_is_integer) return false;
  if (prompt->integer < 0 || total->integer < 0) return false;
  *prompt_tokens = static_cast<std::uint64_t>(prompt->integer);
  *total_tokens = static_cast<std::uint64_t>(total->integer);
  return true;
}

}  // namespace

ProcessMemoryObservation read_process_memory() {
  ProcessMemoryObservation observation;
  mach_task_basic_info_data_t basic{};
  mach_msg_type_number_t basic_count = MACH_TASK_BASIC_INFO_COUNT;
  if (::task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&basic), &basic_count) ==
      KERN_SUCCESS) {
    observation.rss_valid = true;
    observation.rss_bytes = static_cast<std::uint64_t>(basic.resident_size);
  }
  task_vm_info_data_t vm{};
  mach_msg_type_number_t vm_count = TASK_VM_INFO_COUNT;
  if (::task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm), &vm_count) == KERN_SUCCESS) {
    observation.physical_footprint_valid = true;
    observation.physical_footprint_bytes = static_cast<std::uint64_t>(vm.phys_footprint);
  }
  return observation;
}

MetricsRegistry::MetricsRegistry(bool enabled, int parallelism)
    : enabled_(enabled), slots_(enabled && parallelism > 0 ? parallelism : 0) {
  request_durations_.emplace("/v1/embeddings", Histogram(duration_buckets().size() + 1));
}

const std::vector<double> &MetricsRegistry::duration_buckets() {
  static const std::vector<double> buckets = {0.01, 0.025, 0.05, 0.1,  0.25, 0.5,
                                              1.0,  2.5,   5.0,  10.0, 30.0, 60.0};
  return buckets;
}

std::string MetricsRegistry::normalize_endpoint(const std::string &path) {
  if (path == "/v1/embeddings" || path == "/health" || path == "/props" || path == "/v1/models" ||
      path == "/tokenize" || path == "/detokenize") {
    return path;
  }
  return "other";
}

void MetricsRegistry::request_started() {
  std::lock_guard<std::mutex> lock(mutex_);
  ++in_flight_;
}

void MetricsRegistry::request_finished() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (in_flight_ > 0) --in_flight_;
}

void MetricsRegistry::enqueue_request() {
  std::lock_guard<std::mutex> lock(mutex_);
  ++queue_depth_;
}

void MetricsRegistry::dequeue_request() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (queue_depth_ > 0) --queue_depth_;
}

void MetricsRegistry::record_http_request(const std::string &path, const std::string &method, int status,
                                          double duration_seconds, const std::string &response_body) {
  if (!std::isfinite(duration_seconds) || duration_seconds < 0.0) duration_seconds = 0.0;
  const std::string endpoint = normalize_endpoint(path);
  std::uint64_t prompt_tokens = 0;
  std::uint64_t total_tokens = 0;
  const bool observed_tokens = endpoint == "/v1/embeddings" && method == "POST" && status == 200 &&
                               parse_usage_tokens(response_body, &prompt_tokens, &total_tokens);
  const std::vector<double> &bounds = duration_buckets();

  std::lock_guard<std::mutex> lock(mutex_);
  ++request_totals_[std::make_tuple(endpoint, method, status)];
  auto histogram = request_durations_.find(endpoint);
  if (histogram == request_durations_.end()) {
    histogram = request_durations_.emplace(endpoint, Histogram(bounds.size() + 1)).first;
  }
  Histogram &duration = histogram->second;
  for (std::size_t i = 0; i < bounds.size(); ++i) {
    if (duration_seconds <= bounds[i]) ++duration.bucket_counts[i];
  }
  ++duration.bucket_counts[bounds.size()];
  ++duration.count;
  duration.sum += duration_seconds;
  if (observed_tokens) {
    prompt_tokens_ += prompt_tokens;
    total_tokens_ += total_tokens;
  }
}

bool MetricsRegistry::set_modality_tower(const std::string &tower, const std::string &state, bool available,
                                         std::optional<std::uint64_t> memory_bytes) {
  if (tower.empty() || !is_valid_tower_state(state)) return false;
  const ProcessMemoryObservation memory = read_process_memory();
  std::lock_guard<std::mutex> lock(mutex_);
  TowerObservation &observation = towers_[tower];
  observation.state = state;
  observation.available = available;
  observation.has_memory_bytes = memory_bytes.has_value();
  observation.memory_bytes = memory_bytes.value_or(0);
  observation.has_rss_sample = memory.rss_valid;
  observation.rss_bytes = memory.rss_valid ? memory.rss_bytes : 0;
  return true;
}

std::uint64_t MetricsRegistry::in_flight_requests() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return in_flight_;
}

std::uint64_t MetricsRegistry::queue_depth() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return queue_depth_;
}

std::string MetricsRegistry::render_prometheus() const {
  const ProcessMemoryObservation process_memory = read_process_memory();
  std::string out;
  out.reserve(4096);
  auto heading = [&out](const char *name, const char *type, const char *help) {
    out += "# HELP ";
    out += name;
    out += " ";
    out += help;
    out += "\n# TYPE ";
    out += name;
    out += " ";
    out += type;
    out += "\n";
  };

  heading("ghostane_http_requests_total", "counter",
          "Total application HTTP requests dispatched to the handler, classified by normalized endpoint, method and "
          "final status code. /metrics scrapes are excluded.");
  heading("ghostane_http_request_duration_seconds", "histogram",
          "Application request handler processing duration in seconds, measured with the monotonic steady clock, "
          "classified by normalized endpoint. /metrics scrapes are excluded.");
  heading("ghostane_embedding_prompt_tokens_total", "counter",
          "Sum of actual encoded prompt tokens reported by successful POST /v1/embeddings responses "
          "(usage.prompt_tokens). Rejected and failed requests never increment this counter.");
  heading("ghostane_embedding_total_tokens_total", "counter",
          "Sum of actual encoded total tokens reported by successful POST /v1/embeddings responses "
          "(usage.total_tokens).");
  heading("ghostane_requests_in_flight", "gauge",
          "Application requests currently executing in an HTTP handler (blocking POST /v1/embeddings requests run "
          "on the -np dispatch workers; lightweight control endpoints run directly on connection threads).");
  heading("ghostane_request_queue_depth", "gauge",
          "Fully parsed POST /v1/embeddings requests queued in-process waiting for one of the dispatch workers "
          "selected by -np/--parallel. HTTP connection readers, direct control endpoints and the OS listen "
          "backlog are not counted.");
  heading("ghostane_process_resident_memory_bytes", "gauge",
          "Live process resident set size in bytes from mach_task_basic_info.resident_size (same quantity as "
          "ps -o rss=, which reports KiB).");
  heading("ghostane_process_physical_footprint_bytes", "gauge",
          "Live process physical footprint in bytes from task_vm_info.phys_footprint.");
  heading("ghostane_modality_tower_loaded", "gauge",
          "Whether the named modality tower is currently loaded (1) or not (0), as last reported by the tower "
          "lifecycle owner. Absent tower names are unknown rather than unloaded.");
  heading("ghostane_modality_tower_info", "gauge",
          "Info-style gauge (always 1) carrying the last reported modality tower state and availability labels for "
          "T39a load and T39b release verification.");
  heading("ghostane_modality_tower_memory_bytes", "gauge",
          "Optional backend-supplied modality tower memory observation in bytes; omitted when the backend has no "
          "measurement, never invented as zero.");
  heading("ghostane_modality_tower_process_rss_bytes", "gauge",
          "Process resident set size sampled with mach_task_basic_info at the last modality tower state report; a "
          "coarse whole-process memory observation for external correlation, not isolated per-tower accounting.");

  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto &entry : request_totals_) {
      const std::string &endpoint = std::get<0>(entry.first);
      const std::string &method = std::get<1>(entry.first);
      const int status = std::get<2>(entry.first);
      out += "ghostane_http_requests_total{endpoint=\"";
      out += escape_label_value(endpoint);
      out += "\",method=\"";
      out += escape_label_value(method);
      out += "\",status=\"";
      out += std::to_string(status);
      out += "\"} ";
      out += std::to_string(entry.second);
      out += "\n";
    }
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const std::vector<double> &bounds = duration_buckets();
    for (const auto &entry : request_durations_) {
      const std::string escaped_endpoint = escape_label_value(entry.first);
      const Histogram &histogram = entry.second;
      for (std::size_t i = 0; i < bounds.size(); ++i) {
        out += "ghostane_http_request_duration_seconds_bucket{endpoint=\"";
        out += escaped_endpoint;
        out += "\",le=\"";
        out += format_bound(bounds[i]);
        out += "\"} ";
        out += std::to_string(histogram.bucket_counts[i]);
        out += "\n";
      }
      out += "ghostane_http_request_duration_seconds_bucket{endpoint=\"";
      out += escaped_endpoint;
      out += "\",le=\"+Inf\"} ";
      out += std::to_string(histogram.bucket_counts.back());
      out += "\n";
      out += "ghostane_http_request_duration_seconds_sum{endpoint=\"";
      out += escaped_endpoint;
      out += "\"} ";
      out += format_metric_double(histogram.sum);
      out += "\n";
      out += "ghostane_http_request_duration_seconds_count{endpoint=\"";
      out += escaped_endpoint;
      out += "\"} ";
      out += std::to_string(histogram.count);
      out += "\n";
    }
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    out += "ghostane_embedding_prompt_tokens_total ";
    out += std::to_string(prompt_tokens_);
    out += "\n";
    out += "ghostane_embedding_total_tokens_total ";
    out += std::to_string(total_tokens_);
    out += "\n";
    out += "ghostane_requests_in_flight ";
    out += std::to_string(in_flight_);
    out += "\n";
    out += "ghostane_request_queue_depth ";
    out += std::to_string(queue_depth_);
    out += "\n";
  }
  if (process_memory.rss_valid) {
    out += "ghostane_process_resident_memory_bytes ";
    out += std::to_string(process_memory.rss_bytes);
    out += "\n";
  }
  if (process_memory.physical_footprint_valid) {
    out += "ghostane_process_physical_footprint_bytes ";
    out += std::to_string(process_memory.physical_footprint_bytes);
    out += "\n";
  }
  std::map<std::string, TowerObservation> towers;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    towers = towers_;
  }
  for (const auto &entry : towers) {
    out += "ghostane_modality_tower_loaded{tower=\"";
    out += escape_label_value(entry.first);
    out += "\"} ";
    out += entry.second.state == "loaded" ? "1" : "0";
    out += "\n";
  }
  for (const auto &entry : towers) {
    out += "ghostane_modality_tower_info{tower=\"";
    out += escape_label_value(entry.first);
    out += "\",state=\"";
    out += escape_label_value(entry.second.state);
    out += "\",available=\"";
    out += entry.second.available ? "yes" : "no";
    out += "\"} 1\n";
  }
  for (const auto &entry : towers) {
    if (!entry.second.has_memory_bytes) continue;
    out += "ghostane_modality_tower_memory_bytes{tower=\"";
    out += escape_label_value(entry.first);
    out += "\"} ";
    out += std::to_string(entry.second.memory_bytes);
    out += "\n";
  }
  for (const auto &entry : towers) {
    if (!entry.second.has_rss_sample) continue;
    out += "ghostane_modality_tower_process_rss_bytes{tower=\"";
    out += escape_label_value(entry.first);
    out += "\"} ";
    out += std::to_string(entry.second.rss_bytes);
    out += "\n";
  }
  return out;
}

void MetricsRegistry::update_slot(int slot, EmbeddingStage stage, std::chrono::steady_clock::time_point started) {
  if (slot < 0 || static_cast<std::size_t>(slot) >= slots_.size()) return;
  std::lock_guard<std::mutex> lock(mutex_);
  auto &observation = slots_[slot];
  if (!observation) {
    observation = SlotObservation{++next_task_id_, stage, started};
  } else {
    observation->stage = stage;
  }
}

void MetricsRegistry::clear_slot(int slot) {
  if (slot < 0 || static_cast<std::size_t>(slot) >= slots_.size()) return;
  std::lock_guard<std::mutex> lock(mutex_);
  slots_[slot].reset();
}

std::string MetricsRegistry::render_slots() const {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto now = std::chrono::steady_clock::now();
  Json rows = Json::array();
  for (std::size_t i = 0; i < slots_.size(); ++i) {
    const auto &observation = slots_[i];
    Json row = Json::object();
    row.set("id", Json(static_cast<long long>(i)));
    row.set("is_processing", Json(observation.has_value()));
    if (observation) {
      row.set("id_task", Json(static_cast<long long>(observation->task_id)));
      row.set("phase", Json(embedding_stage_name(observation->stage)));
      row.set("elapsed_ms", Json(static_cast<long long>(
          std::chrono::duration_cast<std::chrono::milliseconds>(now - observation->started).count())));
    }
    rows.push(std::move(row));
  }
  return rows.dump(-1);
}

RequestTimer::RequestTimer(MetricsRegistry &metrics, const HttpRequest &request)
    : metrics_(metrics),
      path_(request.path()),
      method_(request.method),
      started_(std::chrono::steady_clock::now()),
      slot_(request.dispatch_slot) {
  metrics_.request_started();
}

RequestTimer::~RequestTimer() {
  if (!finished_) {
    finish(HttpResponse{500, "application/json", "{\"error\":\"internal error\"}"});
  }
}

void RequestTimer::finish(const HttpResponse &response) {
  if (finished_) return;
  finished_ = true;
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count();
  metrics_.clear_slot(slot_);
  metrics_.request_finished();
  metrics_.record_http_request(path_, method_, response.status, seconds, response.body);
}

void RequestTimer::embedding_stage(EmbeddingStage stage) {
  if (!finished_) metrics_.update_slot(slot_, stage, started_);
}

std::optional<HttpResponse> handle_metrics_request(const HttpRequest &request,
                                                   const MetricsRegistry &metrics) {
  if (request.path() != "/metrics") return std::nullopt;
  if (request.method != "GET" && request.method != "HEAD") {
    return HttpResponse{405, "application/json", "{\"error\":\"method not allowed: use GET /metrics\"}"};
  }
  if (!metrics.enabled()) {
    return HttpResponse{404, "application/json",
                        "{\"error\":\"metrics are disabled; start the service with --metrics to enable GET /metrics\"}"};
  }
  return HttpResponse{200, kPrometheusContentType, metrics.render_prometheus()};
}

std::optional<HttpResponse> handle_slots_request(const HttpRequest &request,
                                                 const MetricsRegistry &metrics) {
  if (request.path() != "/slots") return std::nullopt;
  if (request.method != "GET" && request.method != "HEAD") {
    return HttpResponse{405, "application/json", R"({"error":"method not allowed: use GET /slots"})"};
  }
  if (!metrics.enabled()) {
    return HttpResponse{404, "application/json", R"({"error":"slots are disabled; start with --metrics"})"};
  }
  return HttpResponse{200, "application/json", metrics.render_slots()};
}

}  // namespace ghostane
