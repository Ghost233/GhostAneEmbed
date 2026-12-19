// Unit tests for T39b idle unload and on-demand reload contracts:
// CLI --idle-unload-seconds (with --modality-idle-timeout alias), metadata
// modality_towers transitions, /metrics tower lifecycle transitions, and the
// ModalityIdleController idle-timer / cancellation / release-lock state machine.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "cli.h"
#include "json_dom.h"
#include "metrics.h"
#include "model_metadata.h"
#include "modality_idle.h"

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
bool has(const std::string &text, const std::string &needle) { return text.find(needle) != std::string::npos; }

void test_cli_idle_unload() {
  std::printf("\n[CLI --idle-unload-seconds]\n");
  const auto defaults = ghostane::parse_cli({"-m", "/model"});
  check(defaults.ok() && defaults.options.modality_idle_timeout_seconds == 0 &&
            !defaults.options.modality_idle_timeout_explicit,
        "default serving startup disables idle unload (0 seconds, not explicit)");

  const auto canonical = ghostane::parse_cli({"-m", "/model", "--idle-unload-seconds", "2"});
  check(canonical.ok() && canonical.options.modality_idle_timeout_seconds == 2 &&
            canonical.options.modality_idle_timeout_explicit,
        "--idle-unload-seconds <positive seconds> enables idle unload");
  const auto canonical_eq = ghostane::parse_cli({"-m", "/model", "--idle-unload-seconds=5"});
  check(canonical_eq.ok() && canonical_eq.options.modality_idle_timeout_seconds == 5,
        "--idle-unload-seconds=<seconds> equals form is accepted");
  const auto alias = ghostane::parse_cli({"-m", "/model", "--modality-idle-timeout", "3"});
  check(alias.ok() && alias.options.modality_idle_timeout_seconds == 3,
        "--modality-idle-timeout is accepted as a compatibility alias");
  const auto alias_eq = ghostane::parse_cli({"-m", "/model", "--modality-idle-timeout=4"});
  check(alias_eq.ok() && alias_eq.options.modality_idle_timeout_seconds == 4,
        "--modality-idle-timeout=<seconds> equals form is accepted");

  const auto off = ghostane::parse_cli({"-m", "/model", "--idle-unload-seconds", "off"});
  const auto disabled = ghostane::parse_cli({"-m", "/model", "--idle-unload-seconds", "disabled"});
  const auto none = ghostane::parse_cli({"-m", "/model", "--idle-unload-seconds", "none"});
  const auto zero = ghostane::parse_cli({"-m", "/model", "--idle-unload-seconds", "0"});
  check(off.ok() && disabled.ok() && none.ok() && zero.ok() &&
            off.options.modality_idle_timeout_seconds == 0 &&
            disabled.options.modality_idle_timeout_seconds == 0 &&
            none.options.modality_idle_timeout_seconds == 0 &&
            zero.options.modality_idle_timeout_seconds == 0 &&
            off.options.modality_idle_timeout_explicit && zero.options.modality_idle_timeout_explicit,
        "disable spellings off/disabled/none/0 are accepted and select 0 seconds");

  const std::vector<std::vector<std::string>> invalid = {
      {"-m", "/model", "--idle-unload-seconds", "-1"},
      {"-m", "/model", "--idle-unload-seconds", "1.5"},
      {"-m", "/model", "--idle-unload-seconds", "abc"},
      {"-m", "/model", "--idle-unload-seconds", "86401"},
      {"-m", "/model", "--idle-unload-seconds"},
      {"-m", "/model", "--idle-unload-seconds="},
      {"-m", "/model", "--idle-unload-seconds", "2", "--idle-unload-seconds", "3"},
      {"-m", "/model", "--idle-unload-seconds", "2", "--modality-idle-timeout", "3"},
  };
  bool all_rejected = true;
  for (const auto &args : invalid) {
    const auto parsed = ghostane::parse_cli(args);
    if (parsed.ok() || parsed.error_exit_code != 2 || !has(parsed.error, "--idle-unload-seconds")) {
      all_rejected = false;
      std::printf("  unexpected parse result for invalid args: %s\n", parsed.error.c_str());
    }
  }
  check(all_rejected,
        "negative, fractional, non-numeric, out-of-range, missing, empty and duplicate idle timeout values exit 2");

  const auto self_check = ghostane::parse_cli({"-m", "/model", "--self-check", "--idle-unload-seconds", "2"});
  const auto chunk_check = ghostane::parse_cli(
      {"-m", "/model", "--chunk-state-check", "/cases.json", "--chunk-sizes", "64", "--idle-unload-seconds", "2"});
  const auto pack_only = ghostane::parse_cli({"-m", "/model", "--pack-only", "--idle-unload-seconds", "2"});
  const auto alias_self_check =
      ghostane::parse_cli({"-m", "/model", "--self-check", "--modality-idle-timeout", "2"});
  check(!self_check.ok() && self_check.error_exit_code == 2 && has(self_check.error, "--idle-unload-seconds") &&
            has(self_check.error, "serving mode"),
        "--idle-unload-seconds is rejected with exit 2 outside serving mode (--self-check)");
  check(!chunk_check.ok() && chunk_check.error_exit_code == 2 && has(chunk_check.error, "--idle-unload-seconds") &&
            has(chunk_check.error, "serving mode"),
        "--idle-unload-seconds is rejected with exit 2 outside serving mode (--chunk-state-check)");
  check(!pack_only.ok() && pack_only.error_exit_code == 2 && has(pack_only.error, "--idle-unload-seconds") &&
            has(pack_only.error, "serving mode"),
        "--idle-unload-seconds is rejected with exit 2 outside serving mode (--pack-only)");
  check(!alias_self_check.ok() && alias_self_check.error_exit_code == 2 &&
            has(alias_self_check.error, "serving mode"),
        "alias --modality-idle-timeout is also rejected with exit 2 outside serving mode");

  const auto composed = ghostane::parse_cli(
      {"-m", "/model", "--metrics", "--preload-all", "-np", "2", "--idle-unload-seconds", "3"});
  check(composed.ok() && composed.options.modality_idle_timeout_seconds == 3 && composed.options.preload_all &&
            composed.options.metrics && composed.options.parallelism == 2,
        "--idle-unload-seconds composes with --metrics, --preload-all and --parallel");

  const std::string help = ghostane::help_text();
  check(has(help, "--idle-unload-seconds") && has(help, "--modality-idle-timeout") && has(help, "serving mode") &&
            has(help, "disabled") && has(help, "unloaded") && has(help, "compile_calls"),
        "help documents --idle-unload-seconds as canonical, compatibility alias, disable default and reload semantics");
}

void test_modality_tower_metadata_and_metrics() {
  std::printf("\n[metadata and metrics release state]\n");
  ghostane::ModelMetadata metadata;
  metadata.modalities = {"text", "image", "audio"};
  metadata.modality_towers = {
      {"text", true, true, "loaded"},
      {"vision", true, true, "loaded"},
      {"audio", true, true, "loaded"},
  };
  const std::string baseline_signature = ghostane::compute_index_signature(metadata, 768);
  const std::string baseline = ghostane::render_model_metadata_json(metadata);
  metadata.modality_towers[1] = {"vision", true, false, "unloaded"};
  metadata.modality_towers[2] = {"audio", true, false, "unloaded"};
  metadata.function_name = "embed_64";
  const std::string released = ghostane::render_model_metadata_json(metadata);
  bool parse_ok = true;
  ghostane::Json root;
  try {
    root = ghostane::Json::parse(released);
  } catch (const std::exception &) {
    parse_ok = false;
  }
  const ghostane::Json *towers = root.find("modality_towers");
  auto tower_field = [&](const std::string &name, const std::string &field) -> const ghostane::Json * {
    const ghostane::Json *tower = towers != nullptr ? towers->find(name) : nullptr;
    return tower != nullptr ? tower->find(field) : nullptr;
  };
  const ghostane::Json *text_loaded = tower_field("text", "loaded");
  const ghostane::Json *vision_loaded = tower_field("vision", "loaded");
  const ghostane::Json *vision_state = tower_field("vision", "state");
  const ghostane::Json *audio_loaded = tower_field("audio", "loaded");
  const ghostane::Json *audio_state = tower_field("audio", "state");
  check(parse_ok && text_loaded != nullptr && text_loaded->is_bool() && text_loaded->as_bool(),
        "released /props keeps text tower loaded=true");
  check(vision_loaded != nullptr && vision_loaded->is_bool() && !vision_loaded->as_bool() &&
            vision_state != nullptr && vision_state->is_string() && vision_state->as_string() == "unloaded" &&
            audio_loaded != nullptr && !audio_loaded->as_bool() && audio_state != nullptr &&
            audio_state->as_string() == "unloaded",
        "released /props reports vision/audio loaded=false state=unloaded while available stays true");
  check(ghostane::compute_index_signature(metadata, 768) == baseline_signature && released != baseline &&
            has(released, "\"available\":true") && has(released, "\"vision\":{\"available\":true,\"loaded\":false"),
        "release state changes /props but never IndexSignature or availability; no invented memory_bytes");
  const ghostane::Json list = ghostane::Json::parse(ghostane::render_model_list_json(metadata));
  const ghostane::Json *data = list.find("data");
  check(data != nullptr && data->is_array() && data->as_array().size() == 1 &&
            data->as_array()[0].find("modality_towers") != nullptr,
        "/v1/models shares the released modality_towers view");

  ghostane::MetricsRegistry registry(true);
  check(registry.set_modality_tower("text", "loaded", true), "text loaded accepted");
  check(registry.set_modality_tower("vision", "loading", true), "vision loading accepted");
  std::string prom = registry.render_prometheus();
  check(has(prom, "ghostane_modality_tower_loaded{tower=\"vision\"} 0") &&
            has(prom, "ghostane_modality_tower_info{tower=\"vision\",state=\"loading\",available=\"yes\"} 1"),
        "reload transition reports vision loading with loaded=0");
  check(registry.set_modality_tower("vision", "loaded", true), "vision loaded accepted");
  check(registry.set_modality_tower("vision", "unloading", true), "vision unloading accepted");
  prom = registry.render_prometheus();
  check(has(prom, "ghostane_modality_tower_loaded{tower=\"vision\"} 0") &&
            has(prom, "ghostane_modality_tower_info{tower=\"vision\",state=\"unloading\",available=\"yes\"} 1"),
        "release transition reports vision unloading with loaded=0");
  check(registry.set_modality_tower("vision", "unloaded", true), "vision unloaded accepted");
  check(registry.set_modality_tower("audio", "unloading", true) && registry.set_modality_tower("audio", "unloaded", true),
        "audio unloading and unloaded accepted");
  prom = registry.render_prometheus();
  check(has(prom, "ghostane_modality_tower_loaded{tower=\"text\"} 1") &&
            has(prom, "ghostane_modality_tower_info{tower=\"text\",state=\"loaded\",available=\"yes\"} 1") &&
            has(prom, "ghostane_modality_tower_loaded{tower=\"vision\"} 0") &&
            has(prom, "ghostane_modality_tower_info{tower=\"vision\",state=\"unloaded\",available=\"yes\"} 1") &&
            has(prom, "ghostane_modality_tower_loaded{tower=\"audio\"} 0") &&
            has(prom, "ghostane_modality_tower_info{tower=\"audio\",state=\"unloaded\",available=\"yes\"} 1") &&
            has(prom, "ghostane_modality_tower_process_rss_bytes{tower=\"vision\"}") &&
            !has(prom, "ghostane_modality_tower_memory_bytes{tower=\"vision\"}"),
        "released /metrics keeps text loaded=1 and reports vision/audio unloaded with real RSS and no invented memory");
  check(registry.set_modality_tower("text", "loading", true) && registry.set_modality_tower("text", "loaded", true),
        "text tower returns to loaded after reload cycle without affecting release contract");
}

using Controller = ghostane::ModalityIdleController;
using Resource = Controller::Resource;

struct ManualFixture {
  std::chrono::steady_clock::time_point now{std::chrono::seconds(1000)};
  std::vector<Resource> released;
  int callbacks = 0;
  Controller controller;
  explicit ManualFixture(std::chrono::milliseconds timeout) : controller(make_options(timeout, *this)) {}
  static Controller::Options make_options(std::chrono::milliseconds timeout, ManualFixture &self) {
    Controller::Options options;
    options.timeout = timeout;
    options.background_thread = false;
    options.clock = [&self] { return self.now; };
    options.on_release = [&self](const std::vector<Resource> &resources) {
      ++self.callbacks;
      self.released.insert(self.released.end(), resources.begin(), resources.end());
    };
    return options;
  }
};

std::string resources_string(const std::vector<Resource> &resources) {
  std::string out;
  for (const Resource resource : resources) {
    if (!out.empty()) out += ",";
    switch (resource) {
      case Resource::kVision: out += "vision"; break;
      case Resource::kAudio: out += "audio"; break;
      case Resource::kMultimodalText: out += "embed_512"; break;
    }
  }
  return out;
}

void test_controller_timing_and_cancellation() {
  std::printf("\n[idle controller timing/cancel/reload]\n");
  {
    ManualFixture f(std::chrono::milliseconds(0));
    f.controller.note_loaded(Resource::kVision, true);
    f.controller.note_loaded(Resource::kAudio, true);
    f.controller.note_loaded(Resource::kMultimodalText, true);
    f.now += std::chrono::hours(1);
    check(!f.controller.enabled() && f.controller.timeout().count() == 0 && f.controller.run_due().empty() &&
              f.callbacks == 0,
          "timeout 0 disables automatic unload even after an arbitrarily long idle period");
    check(f.controller.is_loaded(Resource::kVision) && f.controller.is_loaded(Resource::kAudio) &&
              f.controller.is_loaded(Resource::kMultimodalText),
          "disabled controller keeps loaded flags unchanged");
  }
  {
    ManualFixture f(std::chrono::milliseconds(3000));
    f.controller.note_loaded(Resource::kVision, true);
    f.controller.note_loaded(Resource::kAudio, true);
    f.controller.note_loaded(Resource::kMultimodalText, true);
    f.now += std::chrono::milliseconds(2999);
    check(f.controller.run_due().empty() && f.callbacks == 0,
          "no tower is released one millisecond before the idle timeout");
    f.now += std::chrono::milliseconds(1);
    const std::vector<Resource> due = f.controller.run_due();
    check(resources_string(due) == "vision,audio,embed_512" && f.callbacks == 1 &&
              resources_string(f.released) == "vision,audio,embed_512",
          "at the idle deadline all loaded media towers and shared embed_512 are released in order");
    check(!f.controller.is_loaded(Resource::kVision) && !f.controller.is_loaded(Resource::kAudio) &&
              !f.controller.is_loaded(Resource::kMultimodalText) && f.controller.run_due().empty() &&
              f.callbacks == 1,
          "released resources are marked unloaded and not released a second time");
  }
  {
    ManualFixture f(std::chrono::milliseconds(3000));
    f.controller.note_loaded(Resource::kAudio, true);
    f.now += std::chrono::milliseconds(1500);
    f.controller.note_loaded(Resource::kVision, true);
    f.controller.note_loaded(Resource::kMultimodalText, true);
    f.now += std::chrono::milliseconds(1500);
    const std::vector<Resource> held = f.controller.run_due();
    check(resources_string(held) == "audio" && f.callbacks == 1 && !f.controller.is_loaded(Resource::kAudio) &&
              f.controller.is_loaded(Resource::kVision) && f.controller.is_loaded(Resource::kMultimodalText),
          "older idle audio tower is released alone while the shared media text bucket stays loaded for the younger tower");
    f.now += std::chrono::milliseconds(1500);
    const std::vector<Resource> due = f.controller.run_due();
    check(resources_string(due) == "vision,embed_512" && f.callbacks == 2,
          "younger vision tower and shared text bucket are released once no media tower remains loaded");
  }
  {
    ManualFixture f(std::chrono::milliseconds(3000));
    check(f.controller.run_due().empty() && !f.controller.is_loaded(Resource::kVision) &&
              !f.controller.is_loaded(Resource::kAudio) && !f.controller.is_loaded(Resource::kMultimodalText),
          "unloaded or unavailable towers are never released and absent text bucket is not invented");
  }
  {
    ManualFixture f(std::chrono::milliseconds(3000));
    f.controller.note_loaded(Resource::kVision, true);
    f.now += std::chrono::milliseconds(2000);
    f.controller.touch(Resource::kVision);
    f.now += std::chrono::milliseconds(1500);
    check(f.controller.run_due().empty() && f.callbacks == 0 && f.controller.is_loaded(Resource::kVision),
          "new media activity before the deadline cancels the pending release");
    f.now += std::chrono::milliseconds(1500);
    const std::vector<Resource> due = f.controller.run_due();
    check(resources_string(due) == "vision" && f.callbacks == 1,
          "release fires only after a full idle window following the latest activity");
    f.controller.note_loaded(Resource::kVision, true);
    f.now += std::chrono::milliseconds(3000);
    const std::vector<Resource> second = f.controller.run_due();
    check(resources_string(second) == "vision" && f.callbacks == 2 && !f.controller.is_loaded(Resource::kVision),
          "a reloaded tower can be idled and released again");
    { Controller::Lease lease = f.controller.lock_media(); (void)lease; }
  }
  {
    ManualFixture f(std::chrono::milliseconds(3000));
    f.controller.note_loaded(Resource::kVision, true);
    f.controller.note_loaded(Resource::kAudio, true);
    f.now += std::chrono::milliseconds(2500);
    {
      Controller::Lease lease = f.controller.lock_media();
      (void)lease;
      f.now += std::chrono::milliseconds(1000);
    }
    f.now += std::chrono::milliseconds(1000);
    check(f.controller.run_due().empty() && f.callbacks == 0,
          "media lease acquisition and completion both refresh idle deadlines");
    f.now += std::chrono::milliseconds(2000);
    const std::vector<Resource> due = f.controller.run_due();
    check(resources_string(due) == "vision,audio", "release happens a full window after the last lease ended");
  }
}

bool wait_until(const std::function<bool()> &predicate, int timeout_ms) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (std::chrono::steady_clock::now() < deadline) {
    if (predicate()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  return predicate();
}

void test_controller_thread_mutex_and_release_order() {
  std::printf("\n[idle controller thread safety]\n");
  using namespace std::chrono_literals;
  {
    std::atomic<int> released{0};
    std::atomic<bool> lease_active{false};
    std::atomic<bool> overlap{false};
    Controller::Options options;
    options.timeout = 80ms;
    options.on_release = [&](const std::vector<Resource> &) {
      if (lease_active.load()) overlap.store(true);
      released.fetch_add(1);
    };
    Controller controller(options);
    controller.note_loaded(Resource::kVision, true);
    controller.start();
    {
      Controller::Lease lease = controller.lock_media();
      lease_active.store(true);
      std::this_thread::sleep_for(150ms);
      check(released.load() == 0 && !overlap.load() && controller.is_loaded(Resource::kVision),
            "release timer does not fire while a media request lease is in flight");
      lease_active.store(false);
    }
    check(wait_until([&] { return released.load() == 1; }, 2000),
          "release fires after the in-flight media lease completes and the idle timeout elapses");
    check(!controller.is_loaded(Resource::kVision) && !overlap.load() && released.load() == 1,
          "background release marks tower unloaded without overlapping the earlier lease");
    controller.stop();
  }
  {
    std::atomic<int> released{0};
    Controller::Options options;
    options.timeout = 90ms;
    options.on_release = [&](const std::vector<Resource> &) { released.fetch_add(1); };
    Controller controller(options);
    controller.note_loaded(Resource::kAudio, true);
    controller.start();
    for (int i = 0; i < 8; ++i) {
      std::this_thread::sleep_for(25ms);
      Controller::Lease lease = controller.lock_media();
      controller.note_loaded(Resource::kAudio, true);
    }
    check(released.load() == 0 && controller.is_loaded(Resource::kAudio),
          "repeated media activity below the timeout keeps the tower loaded (timer cancellation)");
    controller.stop();
    check(controller.is_loaded(Resource::kAudio),
          "stopping the controller does not fabricate an unload");
  }
  {
    std::mutex gate_mutex;
    std::condition_variable gate_cv;
    bool release_entered = false;
    bool allow_release = false;
    bool release_done = false;
    std::atomic<bool> lease_entered{false};
    std::atomic<bool> overlap{false};
    std::atomic<bool> reload_inside_release{false};
    Controller::Options options;
    options.timeout = 40ms;
    options.on_release = [&](const std::vector<Resource> &) {
      {
        std::unique_lock<std::mutex> lock(gate_mutex);
        release_entered = true;
        gate_cv.notify_all();
        gate_cv.wait(lock, [&] { return allow_release; });
      }
      if (lease_entered.load()) overlap.store(true);
    };
    Controller controller(options);
    controller.note_loaded(Resource::kVision, true);
    controller.start();
    {
      std::unique_lock<std::mutex> lock(gate_mutex);
      check(gate_cv.wait_for(lock, 2000ms, [&] { return release_entered; }),
            "background worker enters release callback at the idle deadline");
    }
    std::thread requester([&] {
      Controller::Lease lease = controller.lock_media();
      if (!release_done) overlap.store(true);
      lease_entered.store(true);
      controller.note_loaded(Resource::kVision, true);
      if (!release_done) overlap.store(true);
      reload_inside_release.store(controller.is_loaded(Resource::kVision));
    });
    std::this_thread::sleep_for(80ms);
    check(!lease_entered.load() && !overlap.load(),
          "a new media request waits while the release callback owns the media lock (no dangling handle access)");
    {
      std::lock_guard<std::mutex> lock(gate_mutex);
      allow_release = true;
      release_done = true;
      gate_cv.notify_all();
    }
    requester.join();
    check(lease_entered.load() && !overlap.load() && reload_inside_release.load(),
          "after release completes the waiting request reloads its tower with no overlap or dangling use");
    controller.stop();
  }
  {
    Controller::Options options;
    options.timeout = 50ms;
    options.on_release = [](const std::vector<Resource> &) {};
    auto controller = std::make_unique<Controller>(options);
    controller->note_loaded(Resource::kMultimodalText, true);
    controller->start();
    controller->stop();
    controller.reset();
    check(true, "controller stops and joins its worker cleanly");
  }
}

}  // namespace

int main() {
  test_cli_idle_unload();
  test_modality_tower_metadata_and_metrics();
  test_controller_timing_and_cancellation();
  test_controller_thread_mutex_and_release_order();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
