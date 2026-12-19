// Unit tests for T39a modality tower preloading: CLI --preload-all, metadata
// modality_towers status rendering and metrics lifecycle observation contract.
#include <cstdio>
#include <string>
#include <vector>

#include "cli.h"
#include "json_dom.h"
#include "metrics.h"
#include "model_metadata.h"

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

void test_cli_preload_all() {
  std::printf("\n[CLI --preload-all]\n");
  const auto defaults = ghostane::parse_cli({"-m", "/model"});
  check(defaults.ok() && !defaults.options.preload_all,
        "default serving startup leaves --preload-all disabled (lazy media towers)");
  const auto enabled = ghostane::parse_cli({"-m", "/model", "--preload-all"});
  check(enabled.ok() && enabled.options.preload_all,
        "--preload-all is accepted in serving mode and sets preload_all=true");
  const auto with_metrics = ghostane::parse_cli({"-m", "/model", "--metrics", "--preload-all"});
  check(with_metrics.ok() && with_metrics.options.preload_all && with_metrics.options.metrics,
        "--preload-all composes with --metrics");
  const auto self_check = ghostane::parse_cli({"-m", "/model", "--self-check", "--preload-all"});
  check(!self_check.ok() && self_check.error_exit_code == 2 && has(self_check.error, "--preload-all") &&
            has(self_check.error, "serving mode"),
        "--preload-all is rejected with exit 2 outside serving mode (--self-check)");
  const auto chunk_check =
      ghostane::parse_cli({"-m", "/model", "--chunk-state-check", "/cases.json", "--chunk-sizes", "64", "--preload-all"});
  check(!chunk_check.ok() && chunk_check.error_exit_code == 2 && has(chunk_check.error, "--preload-all") &&
            has(chunk_check.error, "serving mode"),
        "--preload-all is rejected with exit 2 outside serving mode (--chunk-state-check)");
  const auto alias = ghostane::parse_cli({"-m", "/model", "--preload-modalities"});
  check(alias.ok() && alias.options.preload_all,
        "--preload-modalities is accepted as a compatibility alias for --preload-all");
  const auto alias_self_check = ghostane::parse_cli({"-m", "/model", "--self-check", "--preload-modalities"});
  check(!alias_self_check.ok() && alias_self_check.error_exit_code == 2 &&
            has(alias_self_check.error, "serving mode"),
        "alias --preload-modalities is rejected with exit 2 outside serving mode");
  const auto duplicate = ghostane::parse_cli({"-m", "/model", "--preload-all", "--preload-modalities"});
  check(!duplicate.ok() && duplicate.error_exit_code == 2 && has(duplicate.error, "--preload-all"),
        "combining --preload-all with --preload-modalities is rejected as a duplicate usage error");
  const std::string help = ghostane::help_text();
  check(has(help, "--preload-all") && has(help, "--preload-modalities") && has(help, "preload") &&
            has(help, "default") && has(help, "unavailable"),
        "help documents --preload-all, its compatibility alias, explicit/default semantics and unavailable towers");
}

void test_modality_tower_metadata() {
  std::printf("\n[metadata modality_towers state]\n");
  ghostane::ModelMetadata metadata;
  metadata.modality_towers = {
      {"text", true, true, "loaded"},
      {"vision", true, false, "unloaded"},
      {"audio", false, false, "unavailable"},
  };
  bool parse_ok = true;
  const ghostane::Json root = [&]() {
    try {
      return ghostane::Json::parse(ghostane::render_model_metadata_json(metadata));
    } catch (const std::exception &e) {
      parse_ok = false;
      std::printf("parse error: %s\n", e.what());
      return ghostane::Json::object();
    }
  }();
  check(parse_ok && root.is_object(), "/props with modality_towers is strict JSON");
  const ghostane::Json *towers = root.find("modality_towers");
  check(towers != nullptr && towers->is_object() && towers->as_object().size() == 3,
        "/props exposes modality_towers for text, vision and audio");
  auto bool_is = [](const ghostane::Json *v, const std::string &key, bool expected) {
    const ghostane::Json *m = v != nullptr ? v->find(key) : nullptr;
    return m != nullptr && m->is_bool() && m->as_bool() == expected;
  };
  auto string_is = [](const ghostane::Json *v, const std::string &key, const std::string &expected) {
    const ghostane::Json *m = v != nullptr ? v->find(key) : nullptr;
    return m != nullptr && m->is_string() && m->as_string() == expected;
  };
  const ghostane::Json *text = towers != nullptr ? towers->find("text") : nullptr;
  const ghostane::Json *vision = towers != nullptr ? towers->find("vision") : nullptr;
  const ghostane::Json *audio = towers != nullptr ? towers->find("audio") : nullptr;
  check(string_is(text, "state", "loaded") && bool_is(text, "loaded", true) &&
            bool_is(text, "available", true),
        "text tower reports state=loaded, loaded=true, available=true");
  check(string_is(vision, "state", "unloaded") && bool_is(vision, "loaded", false) &&
            bool_is(vision, "available", true),
        "lazy vision tower reports state=unloaded, loaded=false, available=true");
  check(string_is(audio, "state", "unavailable") && bool_is(audio, "loaded", false) &&
            bool_is(audio, "available", false),
        "missing audio tower reports state=unavailable, loaded=false, available=false without false claim");
  check(text != nullptr && text->find("memory_bytes") == nullptr,
        "/props does not invent tower memory_bytes when no measurement exists");
  bool list_ok = false;
  try {
    const ghostane::Json list = ghostane::Json::parse(ghostane::render_model_list_json(metadata));
    const ghostane::Json *data = list.find("data");
    list_ok = data != nullptr && data->is_array() && data->as_array().size() == 1 &&
              data->as_array()[0].find("modality_towers") != nullptr;
  } catch (const std::exception &) {
    list_ok = false;
  }
  check(list_ok, "/v1/models data[0] shares the same modality_towers state document as /props");
  ghostane::ModelMetadata loaded = metadata;
  loaded.modality_towers[1].loaded = true;
  loaded.modality_towers[1].state = "loaded";
  check(ghostane::compute_index_signature(loaded, 768) == ghostane::compute_index_signature(metadata, 768),
        "tower lifecycle state does not alter IndexSignature");
}
}  // namespace

int main() {
  test_cli_preload_all();
  test_modality_tower_metadata();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}