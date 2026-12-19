// T54f external offline probe: native rendered prompt/token ids/3-D MRoPE
// positions vs the official Omni-5B processor-only preflight manifest.
// Pure CPU tokenizer/text code; no model weights, no ANE, no engine process.
//
// Build (from worktree root after `cmake --build build --target ghost-ane-embed`):
//   /usr/bin/c++ -std=c++20 -O2 -I src tools/t54f_reference/native_prompt_probe.cpp \
//     -o /tmp/t54f_native_prompt_probe build/libghostane_core.a \
//     -framework Accelerate -framework AudioToolbox -framework AVFoundation \
//     -framework CoreMedia -framework CoreVideo -framework CoreFoundation \
//     -framework CoreGraphics -framework CoreML -framework Foundation \
//     -framework ImageIO -framework IOSurface \
//     /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/lib/libicucore.tbd \
//     /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/lib/libz.tbd
// Run:
//   /tmp/t54f_native_prompt_probe --preflight <preflight-geometry.json> \
//     --tokenizer <model-dir>/tokenizer.json
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "json_dom.h"
#include "wemm_tokenizer.h"
#include "wemm_video.h"

namespace {
std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}
bool same_ids(const std::vector<int> &actual, const ghostane::Json &expected) {
  const auto &rows = expected.as_array();
  if (actual.size() != rows.size()) return false;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    if (actual[i] != rows[i].as_int()) return false;
  }
  return true;
}
bool same_positions(const std::vector<int> &pt, const std::vector<int> &ph,
                    const std::vector<int> &pw, const ghostane::Json &expected) {
  const auto &rows = expected.as_array();
  if (rows.size() != 3) return false;
  const auto &t = rows[0].as_array();
  const auto &h = rows[1].as_array();
  const auto &w = rows[2].as_array();
  if (pt.size() != t.size() || pt.size() != h.size() || pt.size() != w.size()) return false;
  for (std::size_t i = 0; i < pt.size(); ++i) {
    if (pt[i] != t[i].as_int() || ph[i] != h[i].as_int() || pw[i] != w[i].as_int()) return false;
  }
  return true;
}
}  // namespace

int main(int argc, char **argv) {
  std::string preflight_path, tokenizer_path;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string key = argv[i];
    if (key == "--preflight") preflight_path = argv[i + 1];
    else if (key == "--tokenizer") tokenizer_path = argv[i + 1];
    else { std::fprintf(stderr, "unknown argument: %s\n", key.c_str()); return 2; }
  }
  if (preflight_path.empty() || tokenizer_path.empty()) {
    std::fprintf(stderr, "usage: %s --preflight <json> --tokenizer <tokenizer.json>\n", argv[0]);
    return 2;
  }
  const ghostane::Json root = ghostane::Json::parse(read_file(preflight_path));
  const ghostane::WemmTokenizer tokenizer = ghostane::WemmTokenizer::load(tokenizer_path);
  int checks = 0, failures = 0;
  for (const char *kind : {"pure_video_cases", "video_audio_cases"}) {
    for (const auto &c : root.at(kind).as_array()) {
      const std::string id = c.at("id").as_string();
      const std::string canonical = c.at("canonical_text").as_string();
      const auto &g = c.at("video_grid_thw").as_array();
      const int grid_t = g[0].as_int(), grid_h = g[1].as_int(), grid_w = g[2].as_int();
      std::vector<double> frame_times;
      for (const auto &x : c.at("frame_timestamps").as_array()) frame_times.push_back(x.as_number());
      std::vector<double> token_times;
      std::string error;
      bool ok = ghostane::wemm_video_token_timestamps(frame_times, grid_t, &token_times, &error);
      std::string before, after;
      std::vector<int> ids;
      std::vector<int> pt, ph, pw;
      if (std::string(kind) == "pure_video_cases") {
        ok = ok && ghostane::wemm_split_canonical_video_prompt(canonical, &before, &after, &error);
        const std::string rendered = ok ? ghostane::wemm_render_video_prompt(before, after, grid_t, grid_h, grid_w, token_times) : std::string();
        ok = ok && tokenizer.encode_rendered_prompt(rendered, &ids, &error);
        ok = ok && ghostane::wemm_build_video_position_ids(ids, grid_t, grid_h, grid_w, &pt, &ph, &pw, &error);
      } else {
        std::vector<int> groups;
        for (const auto &x : c.at("audio_group_tokens").as_array()) groups.push_back(x.as_int());
        ok = ok && ghostane::wemm_split_canonical_video_audio_prompt(canonical, &before, &after, &error);
        const std::string rendered = ok ? ghostane::wemm_render_video_audio_prompt(before, after, grid_t, grid_h, grid_w, token_times, groups) : std::string();
        ok = ok && tokenizer.encode_rendered_prompt(rendered, &ids, &error);
        ok = ok && ghostane::wemm_build_video_audio_position_ids(ids, grid_t, grid_h, grid_w, groups, &pt, &ph, &pw, &error);
      }
      const bool ids_ok = ok && same_ids(ids, c.at("input_ids"));
      const bool pos_ok = ok && ids_ok && same_positions(pt, ph, pw, c.at("position_ids"));
      ++checks;
      if (!(ids_ok && pos_ok)) ++failures;
      std::printf("%s %-32s kind=%s tokens=%zu ids=%s positions=%s %s\n",
                  (ids_ok && pos_ok) ? "ok  " : "FAIL", id.c_str(),
                  std::string(kind) == "pure_video_cases" ? "pure" : "va", ids.size(),
                  ids_ok ? "equal" : "DIFF", pos_ok ? "equal" : "DIFF", error.c_str());
    }
  }
  std::printf("%d checks, %d failures\n", checks, failures);
  return failures == 0 ? 0 : 1;
}
