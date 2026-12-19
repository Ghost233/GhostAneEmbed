// Offline T54j acceptance tests for WeMM-Embedding-9B audio-less video/media.
//
// Pure CPU/native: no ghost-ane-embed process, no private ANE. In full mode
// loads the read-only official 9B checkpoint through the native config/
// tokenizer/vision tower and checks AVFoundation decoding, qwen_vl_utils
// sampling, qwen3vl preprocessing/tokenization/MRoPE and CPU FP32 27-block
// vision tower (out_hidden=4096) against the externally collected official
// PyTorch CPU FP32 9B reference. --frontend-only uses the committed
// AutoProcessor probe manifest (no model weights) to compare native decode,
// sampling, resize/grid, temporal-pair timestamps and prompt token ids.
// Exits 77 when the required read-only inputs are absent.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "json_dom.h"
#include "wemm_model.h"
#include "wemm_npz.h"
#include "wemm_tokenizer.h"
#include "wemm_video.h"
#include "wemm_vision.h"

namespace fs = std::filesystem;
namespace {
int g_checks = 0;
int g_failures = 0;
void check(bool condition, const std::string &what) {
  ++g_checks;
  if (condition) std::printf("ok   %s\n", what.c_str());
  else { ++g_failures; std::printf("FAIL %s\n", what.c_str()); }
}
bool contains(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}
std::string read_file(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}
double cosine(const float *a, const float *b, std::size_t n) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  if (na <= 0.0 || nb <= 0.0) return -2.0;
  return dot / std::sqrt(na * nb);
}
}  // namespace

int main(int argc, char **argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: %s <model_dir> <reference_dir> <videos_dir> <images_dir> [--frontend-only]\n", argv[0]);
    return 2;
  }
  const std::string model_dir = argv[1];
  const std::string ref_dir = argv[2];
  const std::string videos_dir = argv[3];
  const std::string images_dir = argv[4];
  bool frontend_only = false;
  for (int i = 5; i < argc; ++i) {
    if (std::string(argv[i]) == "--frontend-only") frontend_only = true;
  }
  std::error_code ec;
  const bool have_full = fs::is_directory(model_dir, ec) && fs::is_regular_file(ref_dir + "/manifest.json", ec);
  const bool have_processor = fs::is_directory(model_dir, ec) &&
                              fs::is_regular_file(ref_dir + "/processor_manifest.json", ec);
  if (!fs::is_directory(videos_dir, ec) || !fs::is_directory(images_dir, ec) ||
      (!have_full && !(frontend_only && have_processor))) {
    std::printf("SKIP: 9B model dir or reference manifest absent (or --frontend-only without processor manifest)\n");
    return 77;
  }
  const std::string manifest_file = (frontend_only && have_processor) ? "/processor_manifest.json" : "/manifest.json";
  const bool full = manifest_file == "/manifest.json";
  std::printf("[offline T54j: WeMM-Embedding-9B audio-less video native front end%s]\n",
              full ? " + CPU FP32 vision tower vs official 9B FP32 reference" : " vs official 9B AutoProcessor probe (no weights)");
  std::string error;
  ghostane::WemmConfig config;
  try {
    config = ghostane::load_wemm_config(model_dir);
  } catch (const std::exception &e) {
    check(false, std::string("load_wemm_config failed: ") + e.what());
    return 1;
  }
  const ghostane::WemmVideoRules &rules = config.video_rules;
  check(config.has_audio == false && rules.sampler == ghostane::WemmVideoSampler::kQwenVlSmartNframes &&
            rules.resize_kernel == ghostane::WemmVideoResizeKernel::kTorchvisionAntialias && rules.qwen3vl_prompt &&
            rules.sample_fps == 2.0 && rules.min_frames == 4 && rules.max_frames == 768 && rules.resize_factor == 32 &&
            rules.min_pixels == 131072 && rules.max_pixels == 786432.0 && rules.total_pixels == 128000.0 * 1024.0 * 0.9 &&
            rules.max_pixels_floor == 137625 && rules.processor_resize_factor == 32 &&
            rules.processor_min_pixels == 4096 && rules.processor_max_pixels == 25165824LL,
        "9B config selects non-audio VL video rules: qwen_vl_utils fps=2/min4/max768 + 9B processor stage 4096..25165824");
  check(ghostane::wemm_model_name(config) == "wemm-embedding-9b", "model identity is wemm-embedding-9b");
  check(config.hidden_size == 4096 && config.num_hidden_layers == 32 && config.output_dimension == 4096 &&
            config.mrl_dimensions == std::vector<int>({64, 128, 256, 512, 1024, 2048, 4096}) && config.max_tokens == 32768 &&
            config.embedding_token_id == 248077,
        "9B config: 32-layer H=4096 trunk, output_dim=4096, MRL [64,128,256,512,1024,2048,4096], max_tokens=32768, embedding id=248077");
  ghostane::WemmVisionGeometry geometry;
  error.clear();
  check(ghostane::parse_wemm_vision_config_json(model_dir, &geometry, &error) && geometry.depth == 27 &&
            geometry.hidden_size == 1152 && geometry.num_heads == 16 && geometry.intermediate_size == 4304 &&
            geometry.out_hidden_size == 4096 && geometry.num_position_embeddings == 2304 &&
            geometry.weight_tensor_count() == 333 && geometry.weight_bytes_fp32() == 1824041920ULL,
        "official 9B vision_config parses as 27 blocks H=1152 I=4304 out=4096, 333 tensors / 1824041920 FP32 bytes: " + error);

  const ghostane::Json manifest = ghostane::Json::parse(read_file(ref_dir + manifest_file));
  check(manifest.contains("source_readonly_unchanged") && manifest.at("source_readonly_unchanged").as_bool(),
        "official read-only source directory recorded unchanged by external collector");
  check(manifest.contains("model_id") && manifest.at("model_id").as_string() == "tencent/WeMM-Embedding-9B",
        "reference manifest identifies official tencent/WeMM-Embedding-9B");
  check(manifest.contains("cases") && manifest.at("cases").as_array().size() >= 8,
        "video reference manifest contains all 8 forward cases");
  check(manifest.contains("sampling_only_cases") && manifest.at("sampling_only_cases").as_array().size() >= 1,
        "reference manifest contains the 768-frame cap sampling-only case");
  check(manifest.contains("image_cases") && manifest.at("image_cases").as_array().size() >= 4,
        "reference manifest contains the 4 T50 image-text cases re-collected on 9B");
  if (full) {
    check(manifest.contains("reference_dtype") && manifest.at("reference_dtype").as_string() == "float32" &&
              manifest.contains("reference_device") && manifest.at("reference_device").as_string() == "cpu" &&
              manifest.contains("output_dimension") && manifest.at("output_dimension").as_int() == 4096,
          "full reference is official PyTorch CPU FP32 with 9B output_dimension=4096");
    const auto &vr = manifest.at("video_rules").at("processor_stage");
    check(vr.at("factor").as_int() == rules.processor_resize_factor &&
              vr.at("min_pixels").as_int() == rules.processor_min_pixels &&
              vr.at("max_pixels").as_int() == rules.processor_max_pixels,
          "processor_config.json video_processor stage values match reference");
  } else {
    check(manifest.contains("video_token_id") && manifest.at("video_token_id").as_int() == 248057 &&
              manifest.contains("embedding_token_id") && manifest.at("embedding_token_id").as_int() == 248077,
          "frontend-only 9B processor manifest declares video token 248057 and embedding token 248077");
    bool legacy_newline_strip = false;
    if (manifest.contains("tokenizer_normalizer") && manifest.at("tokenizer_normalizer").is_object()) {
      const auto &norm = manifest.at("tokenizer_normalizer");
      if (norm.contains("type") && norm.at("type").as_string() == "Sequence" && norm.contains("normalizers")) {
        for (const auto &item : norm.at("normalizers").as_array()) {
          if (item.contains("type") && item.at("type").as_string() == "Replace" &&
              item.contains("pattern") && item.at("pattern").contains("Regex") &&
              item.at("pattern").at("Regex").as_string() == "\\n$") legacy_newline_strip = true;
        }
      }
    }
    check(manifest.contains("model_weights_loaded") && !manifest.at("model_weights_loaded").as_bool() &&
              manifest.contains("source_readonly_unchanged") && manifest.at("source_readonly_unchanged").as_bool() &&
              legacy_newline_strip,
          "frontend-only 9B manifest was produced without weights and attests the official legacy newline-strip + NFC normalizer");
  }

  ghostane::WemmDecodedVideo probe;
  error.clear();
  check(!ghostane::decode_wemm_video_source(videos_dir + "/audio_only_2s.m4a", rules, &probe, &error) &&
            contains(error, "no decodable video track"),
        "VL decode rejects audio-only container with no video track");
  error.clear();
  check(!ghostane::decode_wemm_video_source("http://example.com/a.mp4", rules, &probe, &error) &&
            contains(error, "remote") && contains(error, "never downloads"),
        "VL decode rejects remote video URL without downloading");
  error.clear();
  check(!ghostane::decode_wemm_video_source("data:video/mp4;base64,bm90IGEgdmlkZW8=", rules, &probe, &error) &&
            contains(error, "video data URI"),
        "VL decode rejects corrupt video data URI");

  ghostane::WemmTokenizer tokenizer = ghostane::WemmTokenizer::load(model_dir + "/tokenizer.json");
  std::shared_ptr<const ghostane::WemmVisionTower> tower;
  if (full) {
    error.clear();
    tower = ghostane::WemmVisionTower::load(model_dir, &error);
    check(tower != nullptr && tower->load_info().available, "native CPU FP32 vision tower loads: " + error);
    if (!tower) return 1;
    const ghostane::WemmVisionLoadInfo &li = tower->load_info();
    check(li.profile == "cpu-fp32" && li.compute_units == "cpu" && li.blocks == 27 && li.hidden == 1152 &&
              li.out_hidden == 4096 && li.weight_tensors == 333 && li.weight_bytes_fp32 == 1824041920ULL,
          "honest CPU FP32 9B vision tower: 27 blocks, hidden=1152, out=4096, 333 BF16 tensors widened to 1824041920 bytes");
  }
  bool all_ok = true;

  for (const ghostane::Json &c : manifest.at("cases").as_array()) {
    const std::string id = c.at("id").as_string();
    const std::string video_path = videos_dir + "/" + c.at("video").as_string();
    const auto &grid_json = c.at("video_grid_thw").as_array();
    const int grid_t = grid_json[0].as_int(), grid_h = grid_json[1].as_int(), grid_w = grid_json[2].as_int();
    const int token_count = c.at("token_count").as_int();
    const int video_tokens = c.at("video_tokens").as_int();
    check(video_tokens == grid_t * grid_h * grid_w / 4 && video_tokens <= token_count && token_count <= config.max_tokens &&
              c.at("patches").as_int() == grid_t * grid_h * grid_w,
          id + ": budget invariants video_tokens=patches/4=" + std::to_string(video_tokens) +
              ", prompt tokens=" + std::to_string(token_count) + " <= context 32768, no token over-count");
    ghostane::WemmDecodedVideo decoded;
    error.clear();
    const bool decoded_ok = ghostane::decode_wemm_video_source(video_path, rules, &decoded, &error);
    check(decoded_ok, id + ": native AVFoundation VL decode succeeds" + (decoded_ok ? "" : ": " + error));
    all_ok = all_ok && decoded_ok;
    if (!decoded_ok) continue;
    bool meta_ok = decoded.metadata.total_frames == c.at("source_total_frames").as_int() &&
                   std::fabs(decoded.metadata.source_fps - c.at("source_fps").as_number()) <= 1e-4 &&
                   static_cast<int>(decoded.frames.size()) == c.at("frame_count").as_int() &&
                   decoded.frame_indices.size() == c.at("frame_indices").as_array().size();
    for (std::size_t i = 0; meta_ok && i < decoded.frame_indices.size(); ++i) {
      meta_ok = decoded.frame_indices[i] == c.at("frame_indices").as_array()[i].as_int();
    }
    check(meta_ok, id + ": source " + std::to_string(decoded.metadata.total_frames) + " frames @ " +
                       std::to_string(decoded.metadata.source_fps) + " fps -> sampled indices [" +
                       [&] { std::string s; for (int x : decoded.frame_indices) { if (!s.empty()) s += ","; s += std::to_string(x); } return s; }() +
                       "] match official 9B qwen_vl_utils trace (" + std::to_string(c.at("frame_count").as_int()) + " frames)");
    all_ok = all_ok && meta_ok;

    ghostane::WemmVideoPreprocessInfo prepared;
    error.clear();
    const bool prep_ok = ghostane::prepare_wemm_video_inputs(decoded.frames, rules, &prepared, &error);
    const bool grid_ok = prep_ok && prepared.grid_t == grid_t && prepared.grid_h == grid_h && prepared.grid_w == grid_w &&
                         prepared.patches == grid_t * grid_h * grid_w && prepared.merged_tokens == video_tokens &&
                         prepared.resized_width == c.at("resized_width").as_int() &&
                         prepared.resized_height == c.at("resized_height").as_int();
    check(grid_ok, id + ": native preprocess -> " + std::to_string(prepared.resized_width) + "x" +
                       std::to_string(prepared.resized_height) + " grid " + std::to_string(prepared.grid_t) + "x" +
                       std::to_string(prepared.grid_h) + "x" + std::to_string(prepared.grid_w) + " patches=" +
                       std::to_string(prepared.patches) + " video_tokens=" + std::to_string(prepared.merged_tokens) +
                       (prep_ok ? "" : " error=" + error));
    all_ok = all_ok && prep_ok;
    if (!prep_ok) continue;

    std::vector<double> token_ts;
    const bool ts_ok = ghostane::wemm_video_token_timestamps(decoded.frame_timestamps, prepared.grid_t, &token_ts, &error);
    bool ts_equal = ts_ok && token_ts.size() == c.at("token_timestamps").as_array().size();
    for (std::size_t i = 0; ts_equal && i < token_ts.size(); ++i) {
      ts_equal = std::fabs(token_ts[i] - c.at("token_timestamps").as_array()[i].as_number()) <= 1e-9;
    }
    check(ts_equal, id + ": temporal-pair source timestamps match official source frame index / source fps averages");
    all_ok = all_ok && ts_equal;

    std::string before, after;
    const std::string canonical = c.at("canonical_text").as_string();
    const bool split_ok = ghostane::wemm_split_canonical_video_prompt(canonical, &before, &after, &error);
    std::vector<int> ids;
    const std::string rendered = ts_ok ? ghostane::wemm_render_video_prompt_qwen3vl(before, after, prepared.grid_t,
                                                                                   prepared.grid_h, prepared.grid_w,
                                                                                   token_ts) : std::string();
    const bool tok_ok = split_ok && ts_ok && tokenizer.encode_rendered_prompt(rendered, &ids, &error);
    bool ids_equal = tok_ok && static_cast<int>(ids.size()) == token_count;
    for (std::size_t i = 0; ids_equal && i < ids.size(); ++i) {
      if (ids[i] != c.at("input_ids").as_array()[i].as_int()) ids_equal = false;
    }
    check(ids_equal && !ids.empty() && ids.back() == 248077,
          id + ": native Qwen3VL video prompt tokenizes to official 9B input_ids exactly (" +
              std::to_string(ids.size()) + " tokens, order + timestamps + trailing <embedding>=248077)");
    all_ok = all_ok && ids_equal;
    if (!ids_equal) continue;

    if (full) {
      std::vector<int> pt, ph, pw;
      const bool pos_built = ghostane::wemm_build_video_position_ids(ids, grid_t, grid_h, grid_w, &pt, &ph, &pw, &error);
      bool pos_equal = pos_built && static_cast<int>(pt.size()) == token_count;
      for (std::size_t i = 0; pos_equal && i < pt.size(); ++i) {
        if (pt[i] != c.at("position_ids").as_array()[0].as_array()[i].as_int() ||
            ph[i] != c.at("position_ids").as_array()[1].as_array()[i].as_int() ||
            pw[i] != c.at("position_ids").as_array()[2].as_array()[i].as_int()) pos_equal = false;
      }
      check(pos_equal, id + ": T/H/W 3-D MRoPE position ids match official 9B Qwen3.5 get_rope_index [3," +
                           std::to_string(token_count) + "]");
      all_ok = all_ok && pos_equal;
    }

    const std::string tower_file = c.contains("tower_file") && c.at("tower_file").is_string()
                                       ? c.at("tower_file").as_string() : std::string();
    if (!full || tower_file.empty()) continue;
    const auto tower_npz = ghostane::read_npz(ref_dir + "/" + tower_file);
    const auto &pv_ref = tower_npz.at("pixel_values_videos");
    const auto &ve_ref = tower_npz.at("video_embeds");
    const int out_dim = config.output_dimension;
    if (pv_ref.values.size() != prepared.pixel_values.size() || ve_ref.values.size() != static_cast<std::size_t>(video_tokens) * out_dim) {
      check(false, id + ": official 9B tower reference shape mismatch");
      all_ok = false; continue;
    }
    double pixel_max_abs = 0.0;
    std::size_t pixel_different = 0;
    for (std::size_t i = 0; i < prepared.pixel_values.size(); ++i) {
      const double d = std::fabs(double(prepared.pixel_values[i]) - double(pv_ref.values[i]));
      pixel_max_abs = std::max(pixel_max_abs, d);
      if (d > 0.0) ++pixel_different;
    }
    const double pixel_cos = cosine(prepared.pixel_values.data(), pv_ref.values.data(), prepared.pixel_values.size());
    double min_slice_cos = 1.0;
    const int slice_values = grid_h * grid_w * 1536;
    for (int t = 0; t < grid_t; ++t) {
      const std::size_t offset = static_cast<std::size_t>(t) * slice_values;
      min_slice_cos = std::min(min_slice_cos, cosine(prepared.pixel_values.data() + offset,
                                                    pv_ref.values.data() + offset, slice_values));
    }
    const bool pixel_ok = pixel_max_abs <= 0.06 && pixel_cos >= 0.9999 && min_slice_cos >= 0.9999;
    check(pixel_ok, id + ": native AVFoundation+torchvision pixels vs official 9B PyAV+torchvision max_abs=" +
                        std::to_string(pixel_max_abs) + " differing=" + std::to_string(pixel_different) + "/" +
                        std::to_string(prepared.pixel_values.size()) + " cos=" + std::to_string(pixel_cos) +
                        " slice_min_cos=" + std::to_string(min_slice_cos));
    all_ok = all_ok && pixel_ok;

    ghostane::WemmVisionStats stats;
    std::vector<float> video_embeds;
    error.clear();
    const bool projected = tower->project(prepared, &video_embeds, &stats, &error);
    const bool shape_ok = projected && video_embeds.size() == ve_ref.values.size() && stats.temporal_slices == grid_t &&
                          stats.merged_tokens == video_tokens && stats.blocks == 27;
    check(shape_ok, id + ": 27-block CPU FP32 9B vision tower output shape matches official out_hidden=4096" + (projected ? "" : " error=" + error));
    if (!shape_ok) { all_ok = false; continue; }
    const double flat_cos = cosine(video_embeds.data(), ve_ref.values.data(), video_embeds.size());
    double min_token_cos = 1.0;
    for (int r = 0; r < video_tokens; ++r) {
      min_token_cos = std::min(min_token_cos,
          cosine(video_embeds.data() + static_cast<std::size_t>(r) * out_dim,
                 ve_ref.values.data() + static_cast<std::size_t>(r) * out_dim, out_dim));
    }
    const bool tower_ok = flat_cos >= 0.995 && min_token_cos >= 0.85;
    check(tower_ok, id + ": cross-decoder pixels -> 9B video_embeds flat cosine=" + std::to_string(flat_cos) +
                        " token_min=" + std::to_string(min_token_cos) + " temporal_slices=" + std::to_string(stats.temporal_slices));
    all_ok = all_ok && tower_ok;

    ghostane::WemmVideoPreprocessInfo ref_prepared;
    ref_prepared.grid_t = grid_t; ref_prepared.grid_h = grid_h; ref_prepared.grid_w = grid_w;
    ref_prepared.patches = grid_t * grid_h * grid_w; ref_prepared.merged_tokens = video_tokens;
    ref_prepared.pixel_values.assign(pv_ref.values.begin(), pv_ref.values.end());
    std::vector<float> ref_out; ghostane::WemmVisionStats ref_stats;
    const bool ref_ok = tower->project(ref_prepared, &ref_out, &ref_stats, &error) && ref_out.size() == ve_ref.values.size();
    const double ref_flat = ref_ok ? cosine(ref_out.data(), ve_ref.values.data(), ref_out.size()) : -2.0;
    double ref_min_token = 1.0, ref_max_abs = 0.0;
    for (int r = 0; ref_ok && r < video_tokens; ++r) {
      ref_min_token = std::min(ref_min_token,
          cosine(ref_out.data() + static_cast<std::size_t>(r) * out_dim,
                 ve_ref.values.data() + static_cast<std::size_t>(r) * out_dim, out_dim));
    }
    for (std::size_t i = 0; ref_ok && i < ref_out.size(); ++i) {
      ref_max_abs = std::max(ref_max_abs, std::fabs(double(ref_out[i]) - double(ve_ref.values[i])));
    }
    const bool compute_ok = ref_ok && ref_flat >= 0.9999 && ref_min_token >= 0.9999;
    check(compute_ok, id + ": isolated compute segment (official 9B pixel_values -> native 27-block tower) flat cosine=" +
                          std::to_string(ref_flat) + " token_min=" + std::to_string(ref_min_token) +
                          " max_abs=" + std::to_string(ref_max_abs));
    all_ok = all_ok && compute_ok;
  }

  for (const ghostane::Json &c : manifest.at("sampling_only_cases").as_array()) {
    const std::string id = c.at("id").as_string();
    ghostane::WemmDecodedVideo decoded;
    error.clear();
    const bool ok = ghostane::decode_wemm_video_source(videos_dir + "/" + c.at("video").as_string(), rules, &decoded, &error);
    bool match = ok && decoded.metadata.total_frames == c.at("source_total_frames").as_int() &&
                 std::fabs(decoded.metadata.source_fps - c.at("source_fps").as_number()) <= 1e-4 &&
                 static_cast<int>(decoded.frame_indices.size()) == c.at("sampled_frames").as_int() &&
                 decoded.frame_indices.size() == c.at("frame_indices").as_array().size();
    for (std::size_t i = 0; match && i < decoded.frame_indices.size(); ++i) {
      match = decoded.frame_indices[i] == c.at("frame_indices").as_array()[i].as_int();
    }
    check(match, id + ": AVFoundation decode selects " + std::to_string(decoded.frame_indices.size()) +
                       " indices capped at max_frames=768 on " + std::to_string(decoded.metadata.total_frames) +
                       " source frames and matches official 9B sampling-only trace" + (ok ? "" : " error=" + error));
    all_ok = all_ok && match;
  }
  if (full) {
    for (const ghostane::Json &c : manifest.at("image_cases").as_array()) {
      const auto &ids = c.at("input_ids").as_array();
      check(!ids.empty() && ids.back().as_int() == 248077 && c.at("finite").as_bool(),
            c.at("id").as_string() + ": official 9B image-text reference ends with <embedding>=248077 and is finite (" +
                std::to_string(c.at("token_count").as_int()) + " tokens)");
    }
  }
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return all_ok && g_failures == 0 ? 0 : 1;
}
