// Unit tests for T41 WeMM audio grouping, native prompt template, position
// construction and log-mel feature framing. No model weights or ANE required;
// real tower/projector and service checks live in wemm_audio_blackbox_tests.

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include <filesystem>
#include <fstream>
#include <unistd.h>

#include "json_dom.h"
#include "wemm_audio.h"
#include "wemm_tokenizer.h"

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
std::string repeat(const std::string &s, int n) {
  std::string out; for (int i = 0; i < n; ++i) out += s; return out;
}

void test_audio_groups() {
  std::printf("\n[standalone audio grouping]\n");
  struct Case { int samples, chunks; std::vector<int> tokens; std::vector<double> ts; };
  const Case cases[] = {
      {12800, 1, {150}, {0.0}},                       // 0.8 s short audio -> padded single group
      {80000, 1, {150}, {0.0}},                       // exactly 5.0 s boundary stays one group
      {83200, 1, {25, 125}, {0.0, 5.0}},              // 5.2 s crosses boundary at 5.0 s
      {163200, 1, {25, 25, 100}, {0.0, 5.0, 10.0}},   // 10.2 s crosses at 5.0/10.0 s
      {480000, 1, {25, 25, 25, 25, 25, 25}, {0.0, 5.0, 10.0, 15.0, 20.0, 25.0}},  // 30 s one chunk
      {483200, 2, {25, 25, 25, 25, 25, 25, 150}, {0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0}},  // 30.2 s two chunks
      {5760000, 12, {25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25, 25}, {}},
  };
  for (const Case &c : cases) {
    ghostane::WemmAudioGroups g; std::string error;
    const bool ok = ghostane::wemm_build_audio_groups(c.samples, c.chunks, &g, &error);
    const std::string label = std::to_string(c.samples) + " samples / " + std::to_string(c.chunks) + " chunks";
    check(ok, label + " groups succeed: " + error);
    if (!ok) continue;
    bool tokens_ok = g.group_tokens == c.tokens;
    bool ts_ok = g.timestamps.size() == (c.ts.size() ? c.ts.size() : 72);
    if (!c.ts.empty()) {
      for (std::size_t i = 0; i < ts_ok && i < c.ts.size(); ++i) ts_ok = ts_ok && g.timestamps[i] == c.ts[i];
    } else {
      for (std::size_t i = 0; i < g.timestamps.size(); ++i) ts_ok = ts_ok && g.timestamps[i] == 5.0 * static_cast<double>(i);
    }
    check(tokens_ok && ts_ok && g.audio_tokens == c.chunks * 150 && g.chunks == c.chunks && g.sample_count == c.samples,
          label + " -> audio_tokens=" + std::to_string(g.audio_tokens) + " groups=" + std::to_string(g.group_tokens.size()));
  }
  ghostane::WemmAudioGroups g; std::string error;
  check(!ghostane::wemm_build_audio_groups(12800, 0, &g, &error), "zero chunks rejected");
  check(!ghostane::wemm_build_audio_groups(0, 1, &g, &error), "zero samples rejected");
  check(!ghostane::wemm_build_audio_groups(-1, 1, &g, &error), "negative samples rejected");
  check(!ghostane::wemm_build_audio_groups(5760001, 13, &g, &error) && contains(error, "360"), "more than 360 seconds rejected");
}

void test_prompt_template() {
  std::printf("\n[native <|audio|> prompt template]\n");
  std::string before, after, error;
  check(ghostane::wemm_split_canonical_audio_prompt("<|audio|>", &before, &after, &error) && before.empty() && after.empty(),
        "audio-only canonical placeholder splits into empty text sides");
  check(ghostane::wemm_split_canonical_audio_prompt("before the tone <|audio|> after the tone", &before, &after, &error) &&
            before == "before the tone " && after == " after the tone", "explicit middle placeholder keeps position");
  check(!ghostane::wemm_split_canonical_audio_prompt("no placeholder", &before, &after, &error) && contains(error, "0"), "missing placeholder rejected");
  check(!ghostane::wemm_split_canonical_audio_prompt("<|audio|> and <|audio|>", &before, &after, &error) && contains(error, "multiple"), "multiple placeholders rejected");

  ghostane::WemmAudioGroups g52, g08;
  check(ghostane::wemm_build_audio_groups(83200, 1, &g52, &error) && ghostane::wemm_build_audio_groups(12800, 1, &g08, &error), "groups for template cases");
  const std::string pad = "<|audio_pad|>";
  check(ghostane::wemm_audio_prompt_block(g52) ==
            "<|audio_start|><0.0 seconds>" + repeat(pad, 25) + "<5.0 seconds>" + repeat(pad, 125) + "<|audio_end|>",
        "5.2 s prompt block has timestamp 0.0/5.0 and 25/125 pads");
  std::string rendered = ghostane::wemm_render_audio_prompt("left side ", " right side", g52);
  const std::string expected = "\n<|im_start|>user\nleft side<|audio_start|><0.0 seconds>" + repeat(pad, 25) +
                               "<5.0 seconds>" + repeat(pad, 125) + "<|audio_end|>right side<|im_end|>\n";
  check(rendered == expected, "rendered 5.2 s joint prompt matches official full template string");
  const std::string only = ghostane::wemm_render_audio_prompt("", "", g08);
  check(only == "\n<|im_start|>user\n<|audio_start|><0.0 seconds>" + repeat(pad, 150) + "<|audio_end|><|im_end|>\n",
        "audio-only render has one 0.0 s timestamp and 150 pads");
  const std::string spaced = ghostane::wemm_render_audio_prompt("  leading  ", "  trailing \t", g08);
  check(spaced == "\n<|im_start|>user\nleading<|audio_start|><0.0 seconds>" + repeat(pad, 150) + "<|audio_end|>trailing<|im_end|>\n",
        "text around the audio block is Python-stripped");
}

void test_positions() {
  std::printf("\n[audio 3-D MRoPE positions]\n");
  ghostane::WemmAudioGroups g;
  std::string error;
  check(ghostane::wemm_build_audio_groups(83200, 1, &g, &error), "groups for positions");
  std::vector<int> ids = {248045, 846, 198, 100, 248070, 27, 15, 13, 15, 6283, 29};
  for (int i = 0; i < 25; ++i) ids.push_back(248076);
  ids.push_back(27); ids.push_back(20); for (int t : {13, 15, 6283, 29}) ids.push_back(t);
  for (int i = 0; i < 125; ++i) ids.push_back(248076);
  ids.push_back(248071); ids.push_back(248046); ids.push_back(248077);
  std::vector<int> pt, ph, pw;
  const bool ok = ghostane::wemm_build_audio_position_ids(ids, 150, &pt, &ph, &pw, &error);
  bool sequential = ok && pt.size() == ids.size() && ph.size() == ids.size() && pw.size() == ids.size();
  for (std::size_t i = 0; sequential && i < ids.size(); ++i) {
    sequential = pt[i] == static_cast<int>(i) && ph[i] == static_cast<int>(i) && pw[i] == static_cast<int>(i);
  }
  check(sequential, "audio tokens use sequential 0..L-1 positions on T/H/W like official get_rope_index");
  check(!ghostane::wemm_build_audio_position_ids(ids, 149, &pt, &ph, &pw, &error) && contains(error, "audio_pad"), "audio_pad count mismatch rejected");
  std::vector<int> no_start = ids; no_start[4] = 100;
  check(!ghostane::wemm_build_audio_position_ids(no_start, 150, &pt, &ph, &pw, &error) && contains(error, "audio_start"), "missing audio_start rejected");
  std::vector<int> extra = ids; extra[3] = 248070;  // second audio_start before the real block
  check(!ghostane::wemm_build_audio_position_ids(extra, 150, &pt, &ph, &pw, &error) && contains(error, "multiple"), "multiple audio_start rejected");
  std::vector<int> trailing = ids; trailing.pop_back();
  check(!ghostane::wemm_build_audio_position_ids(trailing, 150, &pt, &ph, &pw, &error), "template without trailing <embedding> rejected");
}

void test_whisper_features() {
  std::printf("\n[whisper log-mel feature framing]\n");
  ghostane::DecodedAudio zero;
  zero.samples.assign(3200, 0.0f);  // 0.2 s -> padded to 1 s then 30 s chunk
  ghostane::WemmAudioFeatures f;
  std::string error;
  const bool ok = ghostane::prepare_wemm_audio_features(zero, &f, &error);
  check(ok, "silent 0.2 s audio features succeed: " + error);
  check(ok && f.chunks == 1 && f.audio_tokens == 150 && f.sample_count == 3200 &&
            f.input_features.size() == static_cast<std::size_t>(80) * 3000,
        "features are [1,80,3000] and 150 audio tokens");
  bool all_floor = ok;
  for (float v : f.input_features) all_floor = all_floor && std::isfinite(v) && v == -1.5f;
  check(all_floor, "silent input gives the log10(1e-10) floor scaled to (x+4)/4 = -1.5");

  ghostane::DecodedAudio too_long;
  too_long.samples.assign(static_cast<std::size_t>(ghostane::kWemmAudioMaxSeconds) * 16000 + 1, 0.0f);
  check(!ghostane::prepare_wemm_audio_features(too_long, &f, &error) && contains(error, "360"), "audio longer than 360 s rejected");
  ghostane::DecodedAudio bad;
  bad.samples = {0.0f, NAN, 0.0f};
  check(!ghostane::prepare_wemm_audio_features(bad, &f, &error) && contains(error, "finite"), "non-finite samples rejected");
  ghostane::DecodedAudio empty;
  check(!ghostane::prepare_wemm_audio_features(empty, &f, &error), "empty audio rejected");

  ghostane::DecodedAudio chunked;
  chunked.samples.assign(483200, 0.0f);  // 30.2 s -> two 30 s feature chunks
  check(ghostane::prepare_wemm_audio_features(chunked, &f, &error) && f.chunks == 2 &&
            f.audio_tokens == 300 && f.input_features.size() == static_cast<std::size_t>(2) * 80 * 3000,
        "30.2 s audio produces two chunks / 300 tokens");
  bool second_floor = f.input_features.size() == static_cast<std::size_t>(2) * 80 * 3000;
  for (std::size_t i = static_cast<std::size_t>(80) * 3000; second_floor && i < f.input_features.size(); ++i) second_floor = f.input_features[i] == -1.5f;
  check(second_floor, "mostly-zero second chunk reflects the floor");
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
      payload.push_back(fill_value * static_cast<float>(static_cast<int>(k % 5) - 2));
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

std::string make_audio_cfg(int enc_layers, int d_model, int enc_heads, int enc_ffn, int mel_bins,
                           double spw, int q_layers, int q_hidden, int q_heads, int q_inter,
                           int out_hidden, int enc_width = -1) {
  if (enc_width < 0) enc_width = d_model;
  return "{\"model_type\":\"whisper\",\"activation_function\":\"gelu\",\"scale_embedding\":false,"
         "\"encoder_layers\":" + std::to_string(enc_layers) + ",\"d_model\":" + std::to_string(d_model) +
         ",\"encoder_attention_heads\":" + std::to_string(enc_heads) + ",\"encoder_ffn_dim\":" + std::to_string(enc_ffn) +
         ",\"num_mel_bins\":" + std::to_string(mel_bins) + ",\"max_source_positions\":1500,"
         "\"second_per_window\":" + std::to_string(spw) + ",\"second_stride\":" + std::to_string(spw) +
         ",\"qformer_config\":{\"hidden_size\":" + std::to_string(q_hidden) +
         ",\"num_hidden_layers\":" + std::to_string(q_layers) + ",\"num_attention_heads\":" + std::to_string(q_heads) +
         ",\"intermediate_size\":" + std::to_string(q_inter) + ",\"query_length\":1,\"cross_attention_freq\":1,"
         "\"out_hidden_size\":" + std::to_string(out_hidden) + ",\"encoder_width\":" + std::to_string(enc_width) +
         ",\"hidden_act\":\"gelu\",\"position_embedding_type\":\"absolute\",\"layer_norm_eps\":1e-12}}";
}

void test_dynamic_audio_config_mel_and_multishard() {
  std::printf("\n[dynamic audio config, 128-mel & multi-shard]\n");
  struct CfgCase {
    const char *name;
    int el, dm, eh, ef, mel, ql, qh, qheads, qi, out_h, tok;
    double spw;
    std::size_t tensors;
    bool strict_09b;
  };
  const CfgCase cases[] = {
      {"omni-0.9b", 12, 768, 12, 3072, 80, 2, 768, 12, 3072, 1024, 150, 0.2, 244, true},
      {"omni-3b", 32, 1280, 20, 5120, 128, 2, 4104, 12, 12288, 2048, 150, 0.2, 544, false},
      {"omni-5b", 32, 1280, 20, 5120, 128, 2, 4104, 12, 12288, 2560, 300, 0.1, 544, false},
      {"omni-9b", 32, 1280, 20, 5120, 128, 2, 4104, 12, 12288, 4096, 300, 0.1, 544, false},
  };
  for (const CfgCase &c : cases) {
    const ghostane::Json j = ghostane::Json::parse(
        make_audio_cfg(c.el, c.dm, c.eh, c.ef, c.mel, c.spw, c.ql, c.qh, c.qheads, c.qi, c.out_h));
    ghostane::WemmAudioGeometry g;
    std::string err;
    const bool ok = ghostane::parse_wemm_audio_config_json(j, &g, &err);
    check(ok && g.encoder_layers == c.el && g.d_model == c.dm && g.num_mel_bins == c.mel &&
              g.qformer_hidden_size == c.qh && g.qformer_encoder_width == c.dm &&
              g.out_hidden_size == c.out_h && g.tokens_per_chunk() == c.tok &&
              g.weight_tensor_count() == c.tensors && g.qformer_head_dim() == c.qh / c.qheads,
          std::string("parse audio config ") + c.name + " (mel=" + std::to_string(c.mel) +
              ", tokens=" + std::to_string(c.tok) + "): " + err);
    const bool gguf_ok = ghostane::validate_wemm_audio_config_json(j, &err);
    check(gguf_ok == c.strict_09b,
          std::string("strict 0.9B GGUF audio validator ") + (c.strict_09b ? "accepts " : "rejects ") + c.name);
  }

  // 128-mel features and 0.1 s grouping.
  ghostane::DecodedAudio zero;
  zero.samples.assign(3200, 0.0f);
  ghostane::WemmAudioFeatures f128;
  std::string err;
  const bool ok128 = ghostane::prepare_wemm_audio_features(zero, 128, 0.2, &f128, &err);
  check(ok128 && f128.mel_bins == 128 && f128.chunks == 1 && f128.audio_tokens == 150 &&
            f128.input_features.size() == static_cast<std::size_t>(128) * 3000,
        "128-mel features produce [1,128,3000] and 150 tokens: " + err);
  bool floor_ok = ok128;
  for (float v : f128.input_features) floor_ok = floor_ok && std::isfinite(v) && v == -1.5f;
  check(floor_ok, "128-mel silent input equals -1.5 floor");
  {
    ghostane::WemmAudioFeatures bad_out;
    check(!ghostane::prepare_wemm_audio_features(zero, 0, 0.2, &bad_out, &err), "zero mel_bins rejected");
  }
  ghostane::WemmAudioGroups g01;
  check(ghostane::wemm_build_audio_groups(83200, 1, 0.1, 300, &g01, &err) &&
            g01.group_tokens == std::vector<int>({50, 250}) && g01.audio_tokens == 300 &&
            g01.timestamps.size() == 2 && g01.timestamps[0] == 0.0 && g01.timestamps[1] == 5.0,
        "0.1 s/token grouping yields {50,250} for 5.2 s audio");
  // T52b Omni-5B: 0.1 s/token means 300 tokens per 30 s chunk; 30.2 s spans two chunks
  // and the trailing group carries the remaining 2 tokens plus 298 padded tokens.
  {
    ghostane::WemmAudioFeatures f128_01;
    const bool ok128_01 = ghostane::prepare_wemm_audio_features(zero, 128, 0.1, &f128_01, &err);
    check(ok128_01 && f128_01.mel_bins == 128 && f128_01.chunks == 1 && f128_01.audio_tokens == 300 &&
              f128_01.second_per_window == 0.1 &&
              f128_01.input_features.size() == static_cast<std::size_t>(128) * 3000,
          "128-mel features with 0.1 s window produce [1,128,3000] and 300 tokens: " + err);
    ghostane::WemmAudioGroups g01_long;
    const bool ok_long = ghostane::wemm_build_audio_groups(483200, 2, 0.1, 300, &g01_long, &err);
    const std::vector<double> long_ts = {0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0};
    check(ok_long && g01_long.audio_tokens == 600 && g01_long.chunks == 2 &&
              g01_long.group_tokens == std::vector<int>({50, 50, 50, 50, 50, 50, 300}) &&
              g01_long.timestamps == long_ts,
          "0.1 s/token grouping yields 2 chunks / 600 tokens and {50x6,300} for 30.2 s audio");
  }

  // Tiny synthetic multi-shard audio tower with encoder_width != qformer_hidden_size.
  const fs::path base = fs::temp_directory_path() / ("ghostane-t52a-aud-" + std::to_string(::getpid()));
  fs::remove_all(base);
  const fs::path d = base / "sharded-tiny";
  fs::create_directories(d);
  const int EL = 1, H = 16, EH = 2, EF = 32, MEL = 128, QL = 1, QH = 24, QHeads = 3, QI = 48, O = 20;
  write_text(d / "config.json",
             "{\"audio_config\":" + make_audio_cfg(EL, H, EH, EF, MEL, 0.2, QL, QH, QHeads, QI, O, H) +
                 ",\"audio_token_id\":248076,\"embedding_dimension\":" + std::to_string(O) + "}");
  std::vector<std::pair<std::string, std::vector<long long>>> s1 = {
      {"model.audio.conv1.weight", {H, MEL, 3}},
      {"model.audio.conv1.bias", {H}},
      {"model.audio.conv2.weight", {H, H, 3}},
      {"model.audio.conv2.bias", {H}},
      {"model.audio.embed_positions.weight", {1500, H}},
      {"model.audio.layers.0.self_attn.q_proj.weight", {H, H}},
      {"model.audio.layers.0.self_attn.q_proj.bias", {H}},
      {"model.audio.layers.0.self_attn.k_proj.weight", {H, H}},
      {"model.audio.layers.0.self_attn.v_proj.weight", {H, H}},
      {"model.audio.layers.0.self_attn.v_proj.bias", {H}},
      {"model.audio.layers.0.self_attn.out_proj.weight", {H, H}},
      {"model.audio.layers.0.self_attn.out_proj.bias", {H}},
      {"model.audio.layers.0.self_attn_layer_norm.weight", {H}},
      {"model.audio.layers.0.self_attn_layer_norm.bias", {H}},
      {"model.audio.layers.0.fc1.weight", {EF, H}},
      {"model.audio.layers.0.fc1.bias", {EF}},
      {"model.audio.layers.0.fc2.weight", {H, EF}},
      {"model.audio.layers.0.fc2.bias", {H}},
      {"model.audio.layers.0.final_layer_norm.weight", {H}},
      {"model.audio.layers.0.final_layer_norm.bias", {H}},
      {"model.audio.layer_norm.weight", {H}},
      {"model.audio.layer_norm.bias", {H}},
  };
  const std::string qb = "model.audio.qformer.bert.";
  const std::string ql = qb + "encoder.layer.0.";
  std::vector<std::pair<std::string, std::vector<long long>>> s2 = {
      {"model.audio.q_tokens", {1, 1, QH}},
      {qb + "embeddings.LayerNorm.weight", {QH}},
      {qb + "embeddings.LayerNorm.bias", {QH}},
      {ql + "attention.self.query.weight", {QH, QH}},
      {ql + "attention.self.query.bias", {QH}},
      {ql + "attention.self.key.weight", {QH, QH}},
      {ql + "attention.self.key.bias", {QH}},
      {ql + "attention.self.value.weight", {QH, QH}},
      {ql + "attention.self.value.bias", {QH}},
      {ql + "attention.output.dense.weight", {QH, QH}},
      {ql + "attention.output.dense.bias", {QH}},
      {ql + "attention.output.LayerNorm.weight", {QH}},
      {ql + "attention.output.LayerNorm.bias", {QH}},
      {ql + "crossattention.self.query.weight", {QH, QH}},
      {ql + "crossattention.self.query.bias", {QH}},
      {ql + "crossattention.self.key.weight", {QH, H}},
      {ql + "crossattention.self.key.bias", {QH}},
      {ql + "crossattention.self.value.weight", {QH, H}},
      {ql + "crossattention.self.value.bias", {QH}},
      {ql + "crossattention.output.dense.weight", {QH, QH}},
      {ql + "crossattention.output.dense.bias", {QH}},
      {ql + "crossattention.output.LayerNorm.weight", {QH}},
      {ql + "crossattention.output.LayerNorm.bias", {QH}},
      {ql + "intermediate_query.dense.weight", {QI, QH}},
      {ql + "intermediate_query.dense.bias", {QI}},
      {ql + "output_query.dense.weight", {QH, QI}},
      {ql + "output_query.dense.bias", {QH}},
      {ql + "output_query.LayerNorm.weight", {QH}},
      {ql + "output_query.LayerNorm.bias", {QH}},
      {"model.audio.audio_proj.weight", {O, QH}},
      {"model.audio.audio_proj.bias", {O}},
  };
  write_safetensors_f32(d / "model-00001-of-00002.safetensors", s1);
  write_safetensors_f32(d / "model-00002-of-00002.safetensors", s2);
  std::string wm = "{\"metadata\":{},\"weight_map\":{";
  bool first = true;
  for (const auto &kv : s1) { if (!first) wm += ","; first = false; wm += "\"" + kv.first + "\":\"model-00001-of-00002.safetensors\""; }
  for (const auto &kv : s2) { wm += ",\"" + kv.first + "\":\"model-00002-of-00002.safetensors\""; }
  wm += "}}";
  write_text(d / "model.safetensors.index.json", wm);

  std::string detail;
  check(ghostane::wemm_audio_weights_present(d.string(), &detail),
        "multi-shard wemm_audio_weights_present succeeds: " + detail);
  ghostane::WemmAudioLoadInfo info;
  check(ghostane::WemmAudioTower::probe(d.string(), &info, &err) &&
            info.whisper_layers == EL && info.qformer_layers == QL &&
            info.hidden == H && info.qformer_hidden == QH &&
            info.out_hidden == O && info.mel_bins == MEL &&
            info.weight_tensors == s1.size() + s2.size(),
        "multi-shard audio probe reports dynamic geometry: " + err);
  auto tower = ghostane::WemmAudioTower::load(d.string(), &err);
  check(tower != nullptr && tower->geometry().qformer_hidden_size == QH &&
            tower->geometry().qformer_encoder_width == H && tower->geometry().num_mel_bins == MEL,
        "multi-shard WemmAudioTower::load with encoder_width != qformer_hidden succeeds: " + err);
  if (tower) {
    std::vector<float> embeds;
    ghostane::WemmAudioStats stats;
    const bool pok = tower->project(f128, &embeds, &stats, &err);
    bool finite = pok && embeds.size() == static_cast<std::size_t>(150 * O);
    for (float v : embeds) finite = finite && std::isfinite(v);
    check(finite, "multi-shard 128-mel cross-dim project produces finite [150,20] embeddings: " + err);

    ghostane::WemmAudioFeatures bad_mel = f128;
    bad_mel.mel_bins = 80;
    bad_mel.input_features.assign(static_cast<std::size_t>(80) * 3000, 0.0f);
    check(!tower->project(bad_mel, &embeds, &stats, &err), "mismatched mel_bins rejected by project");
  }
  fs::remove_all(base);
}

}  // namespace

int main() {
  test_dynamic_audio_config_mel_and_multishard();
  test_audio_groups();
  test_prompt_template();
  test_positions();
  test_whisper_features();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}