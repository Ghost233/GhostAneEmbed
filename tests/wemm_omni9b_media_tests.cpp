// Offline T52c Omni-9B media adaptation checks: native config parsing, header-only
// tower probes, and processor parity for image/audio front ends against an external
// official PyTorch processor manifest. No model weights are decoded, no ANE or
// service process is used.
//
// usage: wemm_omni9b_media_tests <model_dir> <processor_manifest.json> <images_dir> <audio_dir>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#include "audio_decode.h"
#include "image_decode.h"
#include "json_dom.h"
#include "wemm_audio.h"
#include "wemm_npz.h"
#include "wemm_vision.h"

namespace {
namespace fs = std::filesystem;
int g_checks = 0;
int g_failures = 0;
void check(bool condition, const std::string &what) {
  ++g_checks;
  if (condition) std::printf("ok   %s\n", what.c_str());
  else { ++g_failures; std::printf("FAIL %s\n", what.c_str()); }
}
std::string read_text(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}
struct DiffStats {
  bool finite = true;
  double max_abs = 0.0;
  double mean_abs = 0.0;
  double rmse = 0.0;
};
DiffStats diff_stats(const std::vector<float> &a, const std::vector<float> &b) {
  DiffStats s;
  if (a.size() != b.size()) {
    s.finite = false;
    s.max_abs = s.mean_abs = s.rmse = 1e30;
    return s;
  }
  double sum_abs = 0.0, sum_sq = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) s.finite = false;
    const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    s.max_abs = std::max(s.max_abs, d);
    sum_abs += d;
    sum_sq += d * d;
  }
  if (!a.empty()) {
    s.mean_abs = sum_abs / static_cast<double>(a.size());
    s.rmse = std::sqrt(sum_sq / static_cast<double>(a.size()));
  }
  return s;
}

void check_geometry(const fs::path &model_dir, const ghostane::Json &manifest) {
  std::printf("\n[Omni 9B actual config & native geometry]\n");
  const std::string dir = model_dir.string();
  ghostane::WemmVisionGeometry vg;
  std::string error;
  const bool vok = ghostane::parse_wemm_vision_config_json(dir, &vg, &error);
  check(vok, "native vision config parser accepts official Omni-9B config.json: " + error);
  check(vok && vg.depth == 27 && vg.hidden_size == 1152 && vg.num_heads == 16 &&
            vg.intermediate_size == 4304 && vg.out_hidden_size == 4096 &&
            vg.in_channels == 3 && vg.patch_size == 16 && vg.temporal_patch_size == 2 &&
            vg.spatial_merge_size == 2 && vg.num_position_embeddings == 2304,
        "vision geometry 27x1152, 16 heads (head_dim 72), ffn 4304, merger 4608->4608->4096, pos 2304");
  check(vg.head_dim() == 72 && vg.pos_grid_side() == 48 && vg.merged_dim() == 4608 &&
            vg.weight_tensor_count() == 333 && vg.weight_bytes_fp32() == 1824041920u,
        "vision derived geometry/header inventory: 333 tensors, 1824041920 FP32 bytes");

  const ghostane::Json root = ghostane::Json::parse(read_text((model_dir / "config.json").string()));
  ghostane::WemmAudioGeometry ag;
  const bool aok = root.contains("audio_config") && root.at("audio_config").is_object() &&
                   ghostane::parse_wemm_audio_config_json(root.at("audio_config"), &ag, &error);
  check(aok, "native audio config parser accepts official Omni-9B audio_config: " + error);
  check(aok && ag.encoder_layers == 32 && ag.d_model == 1280 && ag.encoder_attention_heads == 20 &&
            ag.encoder_ffn_dim == 5120 && ag.num_mel_bins == 128 && ag.max_source_positions == 1500 &&
            ag.second_per_window == 0.1 && ag.second_stride == 0.1,
        "audio geometry: Whisper 32x1280, 20 heads, ffn 5120, 128 mel bins, 1500 positions, 0.1 s/token");
  check(aok && ag.qformer_layers == 2 && ag.qformer_hidden_size == 4104 &&
            ag.qformer_attention_heads == 12 && ag.qformer_intermediate_size == 12288 &&
            ag.qformer_encoder_width == 1280 && ag.qformer_query_length == 1 &&
            ag.qformer_cross_attention_freq == 1 && ag.out_hidden_size == 4096,
        "Q-Former geometry: 2 layers, hidden 4104 (12 heads, head_dim 342), encoder width 1280, ffn 12288, out 4096");
  check(ag.mel_frames() == 3000 && ag.window_frames() == 5 && ag.window_stride() == 5 &&
            ag.tokens_per_chunk() == 300 && ag.weight_tensor_count() == 544 &&
            ag.weight_bytes_fp32() == 4315156512u,
        "audio derived geometry/header inventory: 300 windows/chunk, 544 tensors, 4315156512 FP32 bytes");

  // The external official manifest must describe the same model configuration.
  const auto &mv = manifest.at("vision_config");
  const auto &ma = manifest.at("audio_config");
  const auto &mq = manifest.at("qformer_config");
  check(manifest.at("output_dimension").as_int() == 4096 &&
            manifest.at("mrl_dimensions").as_int_vector() == std::vector<int>({64, 128, 256, 512, 1024, 2048, 4096}),
        "reference manifest: output_dimension 4096, MRL [64,128,256,512,1024,2048,4096]");
  check(static_cast<int>(mv.at("depth").as_int()) == vg.depth &&
            static_cast<int>(mv.at("hidden_size").as_int()) == vg.hidden_size &&
            static_cast<int>(mv.at("num_heads").as_int()) == vg.num_heads &&
            static_cast<int>(mv.at("intermediate_size").as_int()) == vg.intermediate_size &&
            static_cast<int>(mv.at("out_hidden_size").as_int()) == vg.out_hidden_size &&
            static_cast<int>(mv.at("num_position_embeddings").as_int()) == vg.num_position_embeddings &&
            static_cast<int>(mv.at("patch_size").as_int()) == vg.patch_size &&
            static_cast<int>(mv.at("spatial_merge_size").as_int()) == vg.spatial_merge_size &&
            static_cast<int>(mv.at("temporal_patch_size").as_int()) == vg.temporal_patch_size,
        "reference manifest vision_config matches native parsed geometry");
  check(static_cast<int>(ma.at("encoder_layers").as_int()) == ag.encoder_layers &&
            static_cast<int>(ma.at("d_model").as_int()) == ag.d_model &&
            static_cast<int>(ma.at("encoder_attention_heads").as_int()) == ag.encoder_attention_heads &&
            static_cast<int>(ma.at("encoder_ffn_dim").as_int()) == ag.encoder_ffn_dim &&
            static_cast<int>(ma.at("num_mel_bins").as_int()) == ag.num_mel_bins &&
            static_cast<int>(ma.at("max_source_positions").as_int()) == ag.max_source_positions &&
            ma.at("second_per_window").as_number() == ag.second_per_window &&
            ma.at("second_stride").as_number() == ag.second_stride &&
            static_cast<int>(manifest.at("audio_tokens_per_chunk").as_int()) == ag.tokens_per_chunk(),
        "reference manifest audio_config matches native parsed geometry");
  check(static_cast<int>(mq.at("hidden_size").as_int()) == ag.qformer_hidden_size &&
            static_cast<int>(mq.at("num_hidden_layers").as_int()) == ag.qformer_layers &&
            static_cast<int>(mq.at("num_attention_heads").as_int()) == ag.qformer_attention_heads &&
            static_cast<int>(mq.at("intermediate_size").as_int()) == ag.qformer_intermediate_size &&
            static_cast<int>(mq.at("encoder_width").as_int()) == ag.qformer_encoder_width &&
            static_cast<int>(mq.at("out_hidden_size").as_int()) == ag.out_hidden_size &&
            static_cast<int>(mq.at("query_length").as_int()) == ag.qformer_query_length &&
            static_cast<int>(mq.at("cross_attention_freq").as_int()) == ag.qformer_cross_attention_freq,
        "reference manifest qformer_config matches native parsed geometry");

  ghostane::WemmVisionLoadInfo vi;
  error.clear();
  const bool vpok = ghostane::WemmVisionTower::probe(dir, &vi, &error);
  check(vpok, "header-only vision probe succeeds on read-only official model dir: " + error);
  check(vpok && vi.available && vi.state == "unloaded" && vi.profile == "cpu-fp32" &&
            vi.compute_units == "cpu" && vi.blocks == 27 && vi.hidden == 1152 &&
            vi.out_hidden == 4096 && vi.weight_tensors == 333 && vi.source_tensors == 333 &&
            vi.weight_bytes_fp32 == 1824041920u && vi.source_file == "model-00004-of-00004.safetensors" &&
            vi.architecture == "qwen3_5" && vi.projector_type == "qwen3vl_merger",
        "vision probe reports 27x1152->4096, 333 tensors from shard4, cpu-fp32, lazy unloaded");
  ghostane::WemmAudioLoadInfo ai;
  error.clear();
  const bool apok = ghostane::WemmAudioTower::probe(dir, &ai, &error);
  check(apok, "header-only audio probe succeeds on read-only official model dir: " + error);
  const std::string audio_suffix = "model-00001-of-00004.safetensors";
  const bool audio_path_ok = ai.resource_path.size() >= audio_suffix.size() &&
      ai.resource_path.compare(ai.resource_path.size() - audio_suffix.size(), audio_suffix.size(), audio_suffix) == 0;
  check(apok && ai.available && ai.state == "unloaded" && ai.profile == "cpu-fp32" &&
            ai.compute_units == "cpu" && ai.format == "safetensors" &&
            ai.whisper_layers == 32 && ai.qformer_layers == 2 && ai.hidden == 1280 &&
            ai.encoder_width == 1280 && ai.qformer_hidden == 4104 && ai.out_hidden == 4096 &&
            ai.mel_bins == 128 && ai.second_per_window == 0.1 && ai.tokens_per_chunk == 300 &&
            ai.weight_tensors == 544 && ai.weight_bytes_fp32 == 4315156512u && audio_path_ok,
        "audio probe reports 32x1280/128-mel + 2-layer 4104 Q-Former -> 4096, 544 tensors from shard1, cpu-fp32, lazy unloaded");
}

void check_image_parity(const ghostane::Json &manifest, const fs::path &manifest_dir, const fs::path &images_dir) {
  std::printf("\n[official processor vs native image preprocessing]\n");
  for (const auto &entry : manifest.at("image_cases").as_array()) {
    const std::string id = entry.at("id").as_string();
    const std::string image = entry.at("image").as_string();
    ghostane::DecodedImage decoded;
    std::string error;
    const bool decoded_ok = ghostane::decode_image_file((images_dir / image).string(), &decoded, &error);
    check(decoded_ok, "image/" + id + ": native ImageIO decodes lossless PNG fixture: " + error);
    if (!decoded_ok) continue;
    ghostane::WemmImagePreprocessInfo prep;
    const bool prep_ok = ghostane::prepare_wemm_vision_inputs(decoded, &prep, &error);
    check(prep_ok, "image/" + id + ": native smart_resize/bicubic/patchify succeeds: " + error);
    if (!prep_ok) continue;
    const std::vector<int> grid = entry.at("image_grid_thw").as_int_vector();
    const int image_tokens = static_cast<int>(entry.at("image_tokens").as_int());
    check(grid.size() == 3 && prep.grid_t == grid[0] && prep.grid_h == grid[1] && prep.grid_w == grid[2] &&
              prep.merged_tokens == image_tokens && prep.patches == grid[0] * grid[1] * grid[2],
          "image/" + id + ": grid/tokens tailor " + std::to_string(prep.original_width) + "x" +
              std::to_string(prep.original_height) + " -> " + std::to_string(prep.resized_width) + "x" +
              std::to_string(prep.resized_height) + " grid [" + std::to_string(prep.grid_t) + "," +
              std::to_string(prep.grid_h) + "," + std::to_string(prep.grid_w) + "] merged=" +
              std::to_string(prep.merged_tokens) + " match official");
    const std::map<std::string, ghostane::NpyArray> npz = ghostane::read_npz((manifest_dir / entry.at("vector_file").as_string()).string());
    const auto it = npz.find("pixel_values");
    const bool found = it != npz.end() && it->second.dtype == "<f4";
    check(found && it->second.shape.size() == 2 && it->second.shape[0] == static_cast<std::size_t>(prep.patches) &&
              it->second.shape[1] == 1536 && it->second.values.size() == prep.pixel_values.size(),
          "image/" + id + ": official pixel_values shape [" + std::to_string(prep.patches) + ",1536] matches native");
    if (!found || it->second.values.size() != prep.pixel_values.size()) continue;
    const DiffStats d = diff_stats(prep.pixel_values, it->second.values);
    const bool ok = d.finite && d.max_abs <= 1e-4;
    check(ok, "image/" + id + ": normalized patch values match official within 1e-4 (max_abs=" +
                  std::to_string(d.max_abs) + ", mean_abs=" + std::to_string(d.mean_abs) +
                  ", rmse=" + std::to_string(d.rmse) + ")");
  }
}

void check_audio_parity(const ghostane::Json &manifest, const fs::path &manifest_dir, const fs::path &audio_dir) {
  std::printf("\n[official processor vs native 128-mel audio features]\n");
  const double spw = manifest.at("audio_config").at("second_per_window").as_number();
  for (const auto &entry : manifest.at("audio_cases").as_array()) {
    const std::string id = entry.at("id").as_string();
    const std::string audio = entry.at("audio").as_string();
    ghostane::DecodedAudio decoded;
    std::string error;
    const bool decoded_ok = ghostane::decode_audio_source((audio_dir / audio).string(), &decoded, &error);
    check(decoded_ok, "audio/" + id + ": native AudioToolbox decodes PCM16 WAV fixture: " + error);
    if (!decoded_ok) continue;
    ghostane::WemmAudioFeatures features;
    const bool feat_ok = ghostane::prepare_wemm_audio_features(decoded, 128, spw, &features, &error);
    check(feat_ok, "audio/" + id + ": native 128-mel log-mel succeeds: " + error);
    if (!feat_ok) continue;
    const int chunks = static_cast<int>(entry.at("audio_chunks").as_int());
    const int audio_tokens = static_cast<int>(entry.at("audio_tokens").as_int());
    const int samples = static_cast<int>(entry.at("samples").as_int());
    check(features.chunks == chunks && features.mel_bins == 128 && features.audio_tokens == audio_tokens &&
              features.sample_count == samples && features.second_per_window == spw &&
              features.input_features.size() == static_cast<std::size_t>(chunks) * 128 * 3000,
          "audio/" + id + ": samples=" + std::to_string(features.sample_count) + " chunks=" +
              std::to_string(features.chunks) + " mel_bins=" + std::to_string(features.mel_bins) +
              " tokens=" + std::to_string(features.audio_tokens) + " features=[" +
              std::to_string(features.chunks) + ",128,3000] match official");
    const std::map<std::string, ghostane::NpyArray> npz = ghostane::read_npz((manifest_dir / entry.at("vector_file").as_string()).string());
    const auto it = npz.find("audio_features");
    const bool found = it != npz.end() && it->second.dtype == "<f4";
    check(found && it->second.values.size() == features.input_features.size(),
          "audio/" + id + ": official audio_features [" + std::to_string(chunks) + ",128,3000] matches native size");
    if (!found || it->second.values.size() != features.input_features.size()) continue;
    const DiffStats d = diff_stats(features.input_features, it->second.values);
    const bool ok = d.finite && d.max_abs <= 1e-4;
    check(ok, "audio/" + id + ": log-mel feature values match official within 1e-4 (max_abs=" +
                  std::to_string(d.max_abs) + ", mean_abs=" + std::to_string(d.mean_abs) +
                  ", rmse=" + std::to_string(d.rmse) + ")");
  }
}
}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc != 5) {
    std::fprintf(stderr, "usage: wemm_omni9b_media_tests <model_dir> <processor_manifest.json> <images_dir> <audio_dir>\n");
    return 2;
  }
  const fs::path model_dir = argv[1];
  const fs::path manifest_path = argv[2];
  const fs::path images_dir = argv[3];
  const fs::path audio_dir = argv[4];
  if (!fs::is_directory(model_dir) || !fs::is_regular_file(manifest_path) || !fs::is_directory(images_dir) ||
      !fs::is_directory(audio_dir)) {
    std::fprintf(stderr, "missing model dir, manifest, images dir or audio dir\n");
    return 2;
  }
  const ghostane::Json manifest = ghostane::Json::parse(read_text(manifest_path.string()));
  check(manifest.at("processor_only").as_bool(), "manifest was collected with --processor-only (no weights loaded)");
  check_geometry(model_dir, manifest);
  check_image_parity(manifest, manifest_path.parent_path(), images_dir);
  check_audio_parity(manifest, manifest_path.parent_path(), audio_dir);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
