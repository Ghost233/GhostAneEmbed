// Unit tests for T40 WeMM vision preprocessing, native image prompt template
// and 3-D MRoPE position construction. These tests do not load the model or
// run ANE; real tower/projector and service checks live in
// wemm_vision_blackbox_tests.

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <unistd.h>

#include "wemm_vision.h"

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

void test_smart_resize() {
  std::printf("\n[smart_resize]\n");
  struct Case { int w, h, ew, eh; };
  const Case cases[] = {
      {96, 96, 256, 256},       // small square below min_pixels upscaled
      {32, 32, 256, 256},
      {640, 240, 640, 256},     // wide landscape, h/32 = 7.5 -> banker's round 8
      {180, 480, 192, 480},     // portrait
      {333, 197, 352, 224},     // asymmetric odd dims, min-pixel ceil path
      {608, 144, 608, 128},     // 144/32 = 4.5 -> banker's round 4 (not 5)
      {8192, 8192, 2880, 2880}, // max_pixels downscale path
      {256, 256, 256, 256},     // exact min bound unchanged
  };
  for (const Case &c : cases) {
    int tw = 0, th = 0; std::string error;
    const bool ok = ghostane::wemm_vision_smart_resize(c.w, c.h, &tw, &th, &error);
    check(ok && tw == c.ew && th == c.eh,
          std::to_string(c.w) + "x" + std::to_string(c.h) + " -> " + std::to_string(tw) + "x" +
              std::to_string(th) + " (expected " + std::to_string(c.ew) + "x" + std::to_string(c.eh) + ")");
  }
  int tw = 0, th = 0; std::string error;
  check(!ghostane::wemm_vision_smart_resize(0, 32, &tw, &th, &error) && contains(error, "positive"),
        "zero dimension rejected");
  check(!ghostane::wemm_vision_smart_resize(201 * 32, 32, &tw, &th, &error) && contains(error, "aspect"),
        "aspect ratio > 200 rejected");
  check(ghostane::wemm_vision_smart_resize(200 * 32, 32, &tw, &th, &error),
        "aspect ratio == 200 accepted");
}

void test_patch_layout_and_normalization() {
  std::printf("\n[patchify and normalization]\n");
  ghostane::DecodedImage image;
  image.width = 256; image.height = 256;
  image.rgb.assign(static_cast<std::size_t>(256) * 256 * 3, 0);
  for (int y = 0; y < 256; ++y) {
    for (int x = 0; x < 256; ++x) {
      const std::size_t p = (static_cast<std::size_t>(y) * 256 + x) * 3;
      if (x < 128) { image.rgb[p] = 255; image.rgb[p + 1] = 0; image.rgb[p + 2] = 0; }
      else { image.rgb[p] = 0; image.rgb[p + 1] = 0; image.rgb[p + 2] = 255; }
    }
  }
  ghostane::WemmImagePreprocessInfo info; std::string error;
  const bool ok = ghostane::prepare_wemm_vision_inputs(image, &info, &error);
  check(ok, "prepare 256x256 RGB image succeeds: " + error);
  if (!ok) return;
  check(info.resized_width == 256 && info.resized_height == 256 && info.grid_h == 16 &&
            info.grid_w == 16 && info.grid_t == 1 && info.patches == 256 && info.merged_tokens == 64,
        "resized 256x256, grid 1x16x16, 256 patches, 64 merged tokens");
  check(info.pixel_values.size() == static_cast<std::size_t>(256) * 1536,
        "pixel_values has [256,1536] floats");
  if (info.pixel_values.size() != static_cast<std::size_t>(256) * 1536) return;
  auto row_value = [&](int token, int c, int t, int ph, int pw) {
    return info.pixel_values[static_cast<std::size_t>(token) * 1536 +
                             ((c * 2 + t) * 16 + ph) * 16 + pw];
  };
  bool norm_ok = true;
  for (int token : {0, 15, 16, 31, 32, 63, 64, 127, 255}) {
    // Token order is merged blocks row-major, then 2x2 intra-patch order.
    const int br = token / 64, bc = (token / 4) % 8, ic = token % 2;
    const int patch_col = bc * 2 + ic;
    const bool red = patch_col < 8;
    (void)br;
    if (red) {
      norm_ok = norm_ok && row_value(token, 0, 0, 0, 0) == 1.0f &&
                row_value(token, 1, 1, 15, 15) == -1.0f && row_value(token, 2, 0, 7, 8) == -1.0f;
    } else {
      norm_ok = norm_ok && row_value(token, 0, 0, 0, 0) == -1.0f &&
                row_value(token, 2, 1, 15, 15) == 1.0f && row_value(token, 1, 0, 7, 8) == -1.0f;
    }
  }
  check(norm_ok, "2x2 merged token ordering, temporal duplicate and (v-127.5)/127.5 normalization");
  const float first = row_value(0, 0, 0, 0, 0);
  const float last = row_value(0, 2, 1, 15, 15);
  check(first == row_value(0, 0, 1, 0, 0) && last == row_value(0, 2, 0, 15, 15),
        "temporal_patch_size=2 duplicates the single image frame across both temporal slots");
}

void test_native_image_prompt() {
  std::printf("\n[native WeMM image template]\n");
  std::string before, after, error;
  check(ghostane::wemm_split_canonical_image_prompt("left side <|image|> right side", &before, &after, &error) &&
            before == "left side " && after == " right side",
        "canonical <|image|> split keeps text on both sides");
  check(ghostane::wemm_split_canonical_image_prompt("\xE3\x80\x80hello\xE3\x80\x80<|image|>", &before, &after, &error),
        "unicode whitespace around placeholder accepted");
  const std::string rendered = ghostane::wemm_render_image_prompt(before, after, 4);
  check(rendered == "\n<|im_start|>user\nhello<|vision_start|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|vision_end|><|im_end|>\n",
        "native template: python-stripped text + vision_start/image_pad*N/vision_end + im_end");
  check(ghostane::wemm_split_canonical_image_prompt("<|image|>", &before, &after, &error) &&
            ghostane::wemm_render_image_prompt(before, after, 2) ==
                "\n<|im_start|>user\n<|vision_start|><|image_pad|><|image_pad|><|vision_end|><|im_end|>\n",
        "image-only prompt has no text between user newline and vision_start");
  check(ghostane::wemm_split_canonical_image_prompt("hello <|image|>", &before, &after, &error) &&
            ghostane::wemm_render_image_prompt(before, after, 1) ==
                "\n<|im_start|>user\nhello<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n",
        "text-then-image keeps text before vision_start");
  check(!ghostane::wemm_split_canonical_image_prompt("no placeholder", &before, &after, &error) &&
            contains(error, "exactly one"),
        "missing placeholder rejected");
  check(!ghostane::wemm_split_canonical_image_prompt("<|image|> and <|image|>", &before, &after, &error) &&
            contains(error, "exactly one"),
        "multiple placeholders rejected");
  check(!ghostane::wemm_render_image_prompt("a", "b", 0).empty() &&
            ghostane::wemm_render_image_prompt("a", "b", 0).find("<|image_pad|>") == std::string::npos,
        "zero image tokens produces no image_pad placeholder");
}

void test_image_positions() {
  std::printf("\n[3-D MRoPE image positions]\n");
  std::vector<int> ids = {248045, 846, 248053};
  for (int i = 0; i < 64; ++i) ids.push_back(248056);
  ids.push_back(248054); ids.push_back(14556); ids.push_back(248046); ids.push_back(248077);
  std::vector<int> pt, ph, pw; std::string error;
  const bool ok = ghostane::wemm_build_image_position_ids(ids, 1, 16, 16, &pt, &ph, &pw, &error);
  check(ok && pt.size() == ids.size() && ph.size() == ids.size() && pw.size() == ids.size(),
        "position arrays built for L=" + std::to_string(ids.size()) + ": " + error);
  if (!ok || pt.size() != ids.size()) return;
  check(pt[0] == 0 && pt[1] == 1 && pt[2] == 2, "prefix text positions 0,1,2");
  check(pt[3] == 3 && pt[66] == 3, "all image tokens have temporal position = first image token index (3)");
  check(ph[3] == 3 && ph[10] == 3 && ph[11] == 4 && ph[18] == 4 && ph[19] == 5 && ph[66] == 10,
        "image height positions increase per merged row from prefix len (3..10)");
  check(pw[3] == 3 && pw[4] == 4 && pw[10] == 10 && pw[11] == 3 && pw[66] == 10,
        "image width positions cycle per merged column (3..10)");
  check(pt[67] == 11 && ph[67] == 11 && pw[67] == 11 && pt[69] == 13 && pt[70] == 14,
        "suffix text positions start at prefix_len + max(llm_h,llm_w)=11");
  std::vector<int> bad = {1, 2, 3, 4};
  check(!ghostane::wemm_build_image_position_ids(bad, 1, 16, 16, &pt, &ph, &pw, &error) &&
            contains(error, "vision_start"),
        "missing vision_start rejected");
  std::vector<int> bad2 = {248053, 248056, 248054};
  check(!ghostane::wemm_build_image_position_ids(bad2, 1, 16, 16, &pt, &ph, &pw, &error),
        "image pad count inconsistent with grid rejected");
}


namespace fs = std::filesystem;

void write_text(const fs::path &p, const std::string &content) {
  std::ofstream out(p, std::ios::binary);
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
}

void write_safetensors_f32(const fs::path &p,
                           const std::vector<std::pair<std::string, std::vector<long long>>> &specs,
                           float fill_value = 0.01f) {
  std::string header = "{";
  std::size_t offset = 0;
  std::vector<float> payload;
  for (std::size_t i = 0; i < specs.size(); ++i) {
    if (i > 0) header += ",";
    std::size_t elems = 1;
    std::string shape = "[";
    for (std::size_t d = 0; d < specs[i].second.size(); ++d) {
      if (d > 0) shape += ",";
      shape += std::to_string(specs[i].second[d]);
      elems *= static_cast<std::size_t>(specs[i].second[d]);
    }
    shape += "]";
    const std::size_t bytes = elems * sizeof(float);
    header += "\"" + specs[i].first + "\":{\"dtype\":\"F32\",\"shape\":" + shape +
              ",\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + bytes) + "]}";
    offset += bytes;
    for (std::size_t k = 0; k < elems; ++k) {
      payload.push_back(fill_value * static_cast<float>(static_cast<int>(k % 7) - 3));
    }
  }
  header += "}";
  const std::uint64_t hlen = header.size();
  std::ofstream out(p, std::ios::binary);
  out.write(reinterpret_cast<const char *>(&hlen), sizeof(hlen));
  out.write(header.data(), static_cast<std::streamsize>(header.size()));
  out.write(reinterpret_cast<const char *>(payload.data()),
            static_cast<std::streamsize>(payload.size() * sizeof(float)));
}

std::string make_vision_config(int depth, int hidden, int heads, int inter, int out_hidden,
                               int pos_rows = 2304, int text_hidden = -1,
                               const std::string &act = "gelu_pytorch_tanh",
                               const std::string &deepstack = "[]") {
  if (text_hidden < 0) text_hidden = out_hidden;
  return "{\"vision_config\":{\"model_type\":\"qwen3_5\",\"depth\":" + std::to_string(depth) +
         ",\"hidden_size\":" + std::to_string(hidden) + ",\"in_channels\":3,\"intermediate_size\":" +
         std::to_string(inter) + ",\"num_heads\":" + std::to_string(heads) + ",\"out_hidden_size\":" +
         std::to_string(out_hidden) + ",\"patch_size\":16,\"spatial_merge_size\":2,\"temporal_patch_size\":2," +
         "\"num_position_embeddings\":" + std::to_string(pos_rows) + ",\"hidden_act\":\"" + act +
         "\",\"deepstack_visual_indexes\":" + deepstack + "},\"text_config\":{\"hidden_size\":" +
         std::to_string(text_hidden) + "},\"embedding_dimension\":" + std::to_string(text_hidden) +
         ",\"image_token_id\":248056,\"vision_start_token_id\":248053,\"vision_end_token_id\":248054,\"embedding_token_id\":248077}";
}

void test_dynamic_vision_config_and_multishard() {
  std::printf("\n[dynamic vision config & multi-shard]\n");
  const fs::path base = fs::temp_directory_path() / ("ghostane-t52a-vis-" + std::to_string(::getpid()));
  fs::remove_all(base);
  fs::create_directories(base);

  // Valid Omni-0.9B, Omni-3B, Omni-5B, Omni-9B configs.
  struct CfgCase { const char *name; int depth, h, heads, inter, out_h; std::size_t tensors; };
  const CfgCase cases[] = {
      {"omni-0.9b", 12, 768, 12, 3072, 1024, 153},
      {"omni-3b", 24, 1024, 16, 4096, 2048, 297},
      {"omni-5b", 24, 1024, 16, 4096, 2560, 297},
      {"omni-9b", 27, 1152, 16, 4304, 4096, 333},
  };
  for (const CfgCase &c : cases) {
    const fs::path d = base / c.name;
    fs::create_directories(d);
    write_text(d / "config.json", make_vision_config(c.depth, c.h, c.heads, c.inter, c.out_h));
    ghostane::WemmVisionGeometry g;
    std::string err;
    const bool ok = ghostane::parse_wemm_vision_config_json(d.string(), &g, &err);
    check(ok && g.depth == c.depth && g.hidden_size == c.h && g.num_heads == c.heads &&
              g.intermediate_size == c.inter && g.out_hidden_size == c.out_h &&
              g.weight_tensor_count() == c.tensors && g.head_dim() == c.h / c.heads,
          std::string("parse vision config ") + c.name + " (tensors=" + std::to_string(c.tensors) + "): " + err);
  }

  // Invalid config rejections.
  {
    const fs::path d = base / "bad-act";
    fs::create_directories(d);
    write_text(d / "config.json", make_vision_config(24, 1024, 16, 4096, 2048, 2304, 2048, "gelu"));
    ghostane::WemmVisionGeometry g; std::string err;
    check(!ghostane::parse_wemm_vision_config_json(d.string(), &g, &err), "wrong hidden_act rejected");
  }
  {
    const fs::path d = base / "bad-deepstack";
    fs::create_directories(d);
    write_text(d / "config.json", make_vision_config(24, 1024, 16, 4096, 2048, 2304, 2048, "gelu_pytorch_tanh", "[8]"));
    ghostane::WemmVisionGeometry g; std::string err;
    check(!ghostane::parse_wemm_vision_config_json(d.string(), &g, &err), "non-empty deepstack rejected");
  }
  {
    const fs::path d = base / "bad-out-mismatch";
    fs::create_directories(d);
    write_text(d / "config.json", make_vision_config(24, 1024, 16, 4096, 2048, 2304, 1024));
    ghostane::WemmVisionGeometry g; std::string err;
    check(!ghostane::parse_wemm_vision_config_json(d.string(), &g, &err), "out_hidden != text hidden rejected");
  }
  {
    const fs::path d = base / "bad-head-dim";
    fs::create_directories(d);
    write_text(d / "config.json", make_vision_config(2, 18, 3, 32, 24, 16));
    ghostane::WemmVisionGeometry g; std::string err;
    check(!ghostane::parse_wemm_vision_config_json(d.string(), &g, &err), "head_dim not divisible by 4 rejected");
  }

  // WeMM VL (non-audio 2B/4B/9B) omits embedding_token_id and embedding_dimension from config.json.
  {
    const fs::path d = base / "vl-2b-no-emb-field";
    fs::create_directories(d);
    write_text(d / "config.json",
               R"({"architectures":["Qwen3_5ForConditionalGeneration"],"auto_map":{"AutoModel":"modeling_wemm_embedding.WeMMEmbedding"},"model_type":"qwen3_5","image_token_id":248056,"vision_start_token_id":248053,"vision_end_token_id":248054,"text_config":{"hidden_size":2048},"vision_config":{"model_type":"qwen3_5","depth":24,"hidden_size":1024,"in_channels":3,"intermediate_size":4096,"num_heads":16,"out_hidden_size":2048,"patch_size":16,"spatial_merge_size":2,"temporal_patch_size":2,"num_position_embeddings":2304,"hidden_act":"gelu_pytorch_tanh","deepstack_visual_indexes":[]}})");
    write_text(d / "tokenizer.json",
               R"({"added_tokens":[{"id":248044,"content":"<|endoftext|>"},{"id":248077,"content":"<embedding>"}]})");
    ghostane::WemmVisionGeometry g; std::string err;
    check(ghostane::parse_wemm_vision_config_json(d.string(), &g, &err) &&
              g.depth == 24 && g.hidden_size == 1024 && g.out_hidden_size == 2048,
          "VL 2B vision config accepted when <embedding>=248077 is in tokenizer.json: " + err);
  }
  {
    const fs::path d = base / "vl-2b-wrong-tok";
    fs::create_directories(d);
    write_text(d / "config.json",
               R"({"architectures":["Qwen3_5ForConditionalGeneration"],"auto_map":{"AutoModel":"modeling_wemm_embedding.WeMMEmbedding"},"model_type":"qwen3_5","image_token_id":248056,"vision_start_token_id":248053,"vision_end_token_id":248054,"text_config":{"hidden_size":2048},"vision_config":{"model_type":"qwen3_5","depth":24,"hidden_size":1024,"in_channels":3,"intermediate_size":4096,"num_heads":16,"out_hidden_size":2048,"patch_size":16,"spatial_merge_size":2,"temporal_patch_size":2,"num_position_embeddings":2304,"hidden_act":"gelu_pytorch_tanh","deepstack_visual_indexes":[]}})");
    write_text(d / "tokenizer.json",
               R"({"added_tokens":[{"id":248099,"content":"<embedding>"}]})");
    ghostane::WemmVisionGeometry g; std::string err;
    check(!ghostane::parse_wemm_vision_config_json(d.string(), &g, &err),
          "VL 2B vision config rejected when tokenizer <embedding> id mismatches");
  }
  // T50: WeMM-Embedding-4B shares the 24-block ViT but projects to the 2560-d text trunk.
  {
    const fs::path d = base / "vl-4b-projects-to-2560";
    fs::create_directories(d);
    write_text(d / "config.json",
               R"({"architectures":["Qwen3_5ForConditionalGeneration"],"auto_map":{"AutoModel":"modeling_wemm_embedding.WeMMEmbedding","AutoModelForCausalLM":"modeling_wemm_embedding.WeMMEmbedding"},"model_type":"qwen3_5","image_token_id":248056,"vision_start_token_id":248053,"vision_end_token_id":248054,"matryoshka_dimensions":[64,128,256,512,1024,2560],"text_config":{"hidden_size":2560,"num_hidden_layers":32},"vision_config":{"model_type":"qwen3_5","depth":24,"hidden_size":1024,"in_channels":3,"intermediate_size":4096,"num_heads":16,"out_hidden_size":2560,"patch_size":16,"spatial_merge_size":2,"temporal_patch_size":2,"num_position_embeddings":2304,"hidden_act":"gelu_pytorch_tanh","deepstack_visual_indexes":[]}})");
    write_text(d / "tokenizer.json",
               R"({"added_tokens":[{"id":248044,"content":"<​|endoftext|>"},{"id":248077,"content":"<embedding>"}]})");
    ghostane::WemmVisionGeometry g; std::string err;
    check(ghostane::parse_wemm_vision_config_json(d.string(), &g, &err) &&
              g.depth == 24 && g.hidden_size == 1024 && g.num_heads == 16 &&
              g.intermediate_size == 4096 && g.out_hidden_size == 2560 &&
              g.head_dim() == 64 && g.weight_tensor_count() == 297,
          "VL 4B vision config: 24 blocks, h=1024, heads=16, ffn=4096, out=2560, 297 tensors: " + err);
  }
  {
    const fs::path d = base / "omni-missing-emb-id";
    fs::create_directories(d);
    write_text(d / "config.json",
               R"({"architectures":["WeMMEmbeddingOmniModel"],"image_token_id":248056,"vision_start_token_id":248053,"vision_end_token_id":248054,"text_config":{"hidden_size":2048},"vision_config":{"model_type":"qwen3_5","depth":24,"hidden_size":1024,"in_channels":3,"intermediate_size":4096,"num_heads":16,"out_hidden_size":2048,"patch_size":16,"spatial_merge_size":2,"temporal_patch_size":2,"num_position_embeddings":2304,"hidden_act":"gelu_pytorch_tanh","deepstack_visual_indexes":[]}})");
    write_text(d / "tokenizer.json",
               R"({"added_tokens":[{"id":248077,"content":"<embedding>"}]})");
    ghostane::WemmVisionGeometry g; std::string err;
    check(!ghostane::parse_wemm_vision_config_json(d.string(), &g, &err),
          "non-VL vision config missing embedding_token_id rejected");
  }

  // Tiny synthetic 2-shard vision tower load + probe + project.
  {
    const fs::path d = base / "sharded-tiny";
    fs::create_directories(d);
    const int D = 2, H = 16, Heads = 4, I = 32, O = 24, P = 16;
    write_text(d / "config.json", make_vision_config(D, H, Heads, I, O, P));
    std::vector<std::pair<std::string, std::vector<long long>>> s1 = {
        {"model.visual.patch_embed.proj.weight", {H, 3, 2, 16, 16}},
        {"model.visual.patch_embed.proj.bias", {H}},
        {"model.visual.pos_embed.weight", {P, H}},
    };
    std::vector<std::pair<std::string, std::vector<long long>>> s2;
    auto add_blk = [&](std::vector<std::pair<std::string, std::vector<long long>>> &v, int li) {
      const std::string b = "model.visual.blocks." + std::to_string(li) + ".";
      v.push_back({b + "norm1.weight", {H}});
      v.push_back({b + "norm1.bias", {H}});
      v.push_back({b + "attn.qkv.weight", {3 * H, H}});
      v.push_back({b + "attn.qkv.bias", {3 * H}});
      v.push_back({b + "attn.proj.weight", {H, H}});
      v.push_back({b + "attn.proj.bias", {H}});
      v.push_back({b + "norm2.weight", {H}});
      v.push_back({b + "norm2.bias", {H}});
      v.push_back({b + "mlp.linear_fc1.weight", {I, H}});
      v.push_back({b + "mlp.linear_fc1.bias", {I}});
      v.push_back({b + "mlp.linear_fc2.weight", {H, I}});
      v.push_back({b + "mlp.linear_fc2.bias", {H}});
    };
    add_blk(s1, 0);
    add_blk(s2, 1);
    s2.push_back({"model.visual.merger.norm.weight", {H}});
    s2.push_back({"model.visual.merger.norm.bias", {H}});
    s2.push_back({"model.visual.merger.linear_fc1.weight", {4 * H, 4 * H}});
    s2.push_back({"model.visual.merger.linear_fc1.bias", {4 * H}});
    s2.push_back({"model.visual.merger.linear_fc2.weight", {O, 4 * H}});
    s2.push_back({"model.visual.merger.linear_fc2.bias", {O}});
    write_safetensors_f32(d / "model-00001-of-00002.safetensors", s1);
    write_safetensors_f32(d / "model-00002-of-00002.safetensors", s2);
    std::string wm = "{\"metadata\":{},\"weight_map\":{";
    bool first = true;
    for (const auto &kv : s1) {
      if (!first) wm += ","; first = false;
      wm += "\"" + kv.first + "\":\"model-00001-of-00002.safetensors\"";
    }
    for (const auto &kv : s2) {
      wm += ",\"" + kv.first + "\":\"model-00002-of-00002.safetensors\"";
    }
    wm += "}}";
    write_text(d / "model.safetensors.index.json", wm);

    std::string detail, err;
    check(ghostane::wemm_vision_weights_present(d.string(), &detail),
          "multi-shard wemm_vision_weights_present succeeds: " + detail);
    ghostane::WemmVisionLoadInfo info;
    check(ghostane::WemmVisionTower::probe(d.string(), &info, &err) &&
              info.blocks == D && info.hidden == H && info.out_hidden == O &&
              info.weight_tensors == s1.size() + s2.size(),
          "multi-shard probe reports dynamic geometry: " + err);
    auto tower = ghostane::WemmVisionTower::load(d.string(), &err);
    check(tower != nullptr && tower->geometry().hidden_size == H && tower->geometry().out_hidden_size == O,
          "multi-shard WemmVisionTower::load succeeds: " + err);
    if (tower) {
      ghostane::WemmImagePreprocessInfo prep;
      prep.grid_t = 1; prep.grid_h = 4; prep.grid_w = 4; prep.patches = 16; prep.merged_tokens = 4;
      prep.pixel_values.assign(16 * 1536, 0.25f);
      std::vector<float> embeds;
      ghostane::WemmVisionStats stats;
      const bool pok = tower->project(prep, &embeds, &stats, &err);
      bool finite = pok && embeds.size() == static_cast<std::size_t>(4 * O);
      for (float v : embeds) finite = finite && std::isfinite(v);
      check(finite, "multi-shard custom-geometry project produces finite [4,24] embeddings: " + err);
    }

    // Missing last block rejected by wemm_vision_weights_present.
    const fs::path d_miss = base / "sharded-missing-last";
    fs::create_directories(d_miss);
    write_text(d_miss / "config.json", make_vision_config(D, H, Heads, I, O, P));
    s2.erase(s2.begin() + 10);  // drop blocks.1.mlp.linear_fc2.weight
    write_safetensors_f32(d_miss / "model-00001-of-00002.safetensors", s1);
    write_safetensors_f32(d_miss / "model-00002-of-00002.safetensors", s2);
    std::string wm2 = "{\"metadata\":{},\"weight_map\":{";
    first = true;
    for (const auto &kv : s1) { if (!first) wm2 += ","; first = false; wm2 += "\"" + kv.first + "\":\"model-00001-of-00002.safetensors\""; }
    for (const auto &kv : s2) { wm2 += ",\"" + kv.first + "\":\"model-00002-of-00002.safetensors\""; }
    wm2 += "}}";
    write_text(d_miss / "model.safetensors.index.json", wm2);
    check(!ghostane::wemm_vision_weights_present(d_miss.string(), &detail),
          "missing last block tensor detected by wemm_vision_weights_present");
  }
  fs::remove_all(base);
}

}  // namespace

int main() {
  test_dynamic_vision_config_and_multishard();
  test_smart_resize();
  test_patch_layout_and_normalization();
  test_native_image_prompt();
  test_image_positions();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
