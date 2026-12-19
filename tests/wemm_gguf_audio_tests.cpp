// Unit tests for T44b WeMM audio GGUF projection resource import:
// metadata/config validation, exact 244-tensor canonical<->GGUF mapping,
// read-only inventory diagnostics, F32/F16/BF16/Q8_0 decode reuse and
// provenance reporting. No official model file, ANE or real process required
// for the synthetic cases; an optional read-only probe validates the official
// audio.gguf when GHOSTANE_T44B_AUDIO_GGUF is set.

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "gguf.h"
#include "json_dom.h"
#include "wemm_audio.h"
#include "wemm_gguf_audio.h"
#include "wemm_weights.h"

namespace fs = std::filesystem;
using ghostane::Json;
using ghostane::gguf::MappedModel;
namespace gguf = ghostane::gguf;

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

std::string make_temp_dir() {
  const char *tmpdir = std::getenv("TMPDIR");
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/ghostane-t44b-unit-XXXXXX";
  std::vector<char> buffer(pattern.begin(), pattern.end());
  buffer.push_back('\0');
  char *created = ::mkdtemp(buffer.data());
  if (created == nullptr) {
    std::perror("mkdtemp");
    std::exit(2);
  }
  return std::string(created);
}

bool write_bytes(const std::string &path, const std::vector<std::uint8_t> &bytes) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  return static_cast<bool>(out);
}

// ------------------------- metadata helpers --------------------------------
gguf::MetaValue str_value(const std::string &value) {
  gguf::MetaValue v;
  v.kind = gguf::MetaValue::Kind::String;
  v.string = value;
  return v;
}

Json make_audio_config() {
  Json q = Json::object();
  q.set("hidden_size", Json(768));
  q.set("num_hidden_layers", Json(2));
  q.set("num_attention_heads", Json(12));
  q.set("intermediate_size", Json(3072));
  q.set("query_length", Json(1));
  q.set("cross_attention_freq", Json(1));
  q.set("out_hidden_size", Json(1024));
  q.set("encoder_width", Json(768));
  q.set("hidden_act", Json("gelu"));
  q.set("position_embedding_type", Json("absolute"));
  Json a = Json::object();
  a.set("model_type", Json("whisper"));
  a.set("encoder_layers", Json(12));
  a.set("d_model", Json(768));
  a.set("encoder_attention_heads", Json(12));
  a.set("encoder_ffn_dim", Json(3072));
  a.set("num_mel_bins", Json(80));
  a.set("max_source_positions", Json(1500));
  a.set("second_per_window", Json(0.2));
  a.set("second_stride", Json(0.2));
  a.set("activation_function", Json("gelu"));
  a.set("scale_embedding", Json(false));
  a.set("qformer_config", q);
  return a;
}

gguf::Metadata valid_audio_metadata() {
  gguf::Metadata metadata;
  metadata.version = 3;
  metadata.values["general.architecture"] = str_value("wemm_audio");
  metadata.values["wemm.audio.protocol"] = str_value("wemm_embedding_whisper30_qformer_v1");
  metadata.values["wemm.audio.config"] = str_value(make_audio_config().dump(-1));
  metadata.values["wemm.audio.source_config_sha256"] =
      str_value("5964df503a1b487f9e9c184d2e7805da029578095295616f8d29de05de366c93");
  return metadata;
}

bool parse_ok(const gguf::Metadata &metadata, std::string *error) {
  return ghostane::wemm_gguf_audio_parse_config(metadata, error);
}

template <typename Fn>
bool parse_rejected(const std::string &what, Fn mutate, const std::string &needle) {
  gguf::Metadata metadata = valid_audio_metadata();
  mutate(&metadata);
  std::string error;
  const bool ok = parse_ok(metadata, &error);
  (void)what;
  return !ok && has(error, needle);
}

// ------------------------- synthetic GGUF writer ----------------------------
struct Kv {
  std::string key;
  std::uint32_t type = 4;  // 4 int32, 6 float32, 7 bool, 8 string
  std::int64_t integer = 0;
  bool boolean = false;
  std::string string;
};

void append_u32(std::vector<std::uint8_t> &out, std::uint32_t v) {
  for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xffu));
}
void append_u64(std::vector<std::uint8_t> &out, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xffu));
}
void append_string(std::vector<std::uint8_t> &out, const std::string &s) {
  append_u64(out, s.size());
  out.insert(out.end(), s.begin(), s.end());
}

Kv kv_string(const std::string &key, const std::string &value) {
  Kv kv;
  kv.key = key;
  kv.type = 8;
  kv.string = value;
  return kv;
}

std::vector<Kv> metadata_kvs(const gguf::Metadata &metadata) {
  std::vector<Kv> out;
  for (const auto &entry : metadata.values) {
    if (entry.second.kind == gguf::MetaValue::Kind::String) {
      out.push_back(kv_string(entry.first, entry.second.string));
    } else if (entry.second.kind == gguf::MetaValue::Kind::Integer) {
      Kv kv;
      kv.key = entry.first;
      kv.type = 4;
      kv.integer = entry.second.integer;
      out.push_back(kv);
    }
  }
  return out;
}

struct TensorDesc {
  std::string name;
  std::vector<std::uint64_t> dims;
  std::uint32_t type = 1;
  std::uint64_t payload_bytes = 0;
  std::vector<std::uint8_t> payload;  // when empty a sparse zero hole is used
};

std::uint64_t type_block_bytes(std::uint32_t type) {
  switch (type) {
    case 8: return 34;
    case 10: return 84;
    case 11: return 110;
    case 12: return 144;
    case 13: return 176;
    case 14: return 210;
    default: return 0;
  }
}

std::uint64_t payload_bytes_for(std::uint32_t type, const std::vector<std::uint64_t> &dims) {
  std::uint64_t elements = 1;
  for (std::uint64_t d : dims) elements *= d;
  if (type == 0) return elements * 4;
  if (type == 1 || type == 30) return elements * 2;
  if (type == 8) return (elements / 32) * 34;
  if (ghostane::gguf::is_k_quant_type(type)) return (elements / 256) * type_block_bytes(type);
  return elements * 16;  // intentionally odd unsupported type payload
}

// Writes a sparse GGUF v3 file: complete metadata/tensor-info header followed
// by zero-filled tensor payload holes (or inline explicit payloads). Reading it
// through MappedModel validates layout and yields all-zero tensors.
bool write_sparse_gguf(const std::string &path, const std::vector<Kv> &kvs, std::vector<TensorDesc> tensors) {
  std::vector<std::uint8_t> header;
  header.insert(header.end(), {'G', 'G', 'U', 'F'});
  append_u32(header, 3);
  append_u64(header, tensors.size());
  append_u64(header, kvs.size());
  for (const Kv &kv : kvs) {
    append_string(header, kv.key);
    append_u32(header, kv.type);
    if (kv.type == 4) append_u32(header, static_cast<std::uint32_t>(kv.integer));
    else if (kv.type == 6) {
      const float f = static_cast<float>(kv.integer) / 1000000.0f;
      std::uint32_t bits = 0;
      std::memcpy(&bits, &f, 4);
      append_u32(header, bits);
    } else if (kv.type == 7) header.push_back(kv.boolean ? 1 : 0);
    else append_string(header, kv.string);
  }
  std::vector<std::size_t> offset_patch_pos;
  for (TensorDesc &t : tensors) {
    if (t.payload_bytes == 0) t.payload_bytes = payload_bytes_for(t.type, t.dims);
    append_string(header, t.name);
    append_u32(header, static_cast<std::uint32_t>(t.dims.size()));
    for (std::uint64_t d : t.dims) append_u64(header, d);
    append_u32(header, t.type);
    offset_patch_pos.push_back(header.size());
    append_u64(header, 0);
  }
  while (header.size() % 32 != 0) header.push_back(0);
  const std::uint64_t data_start = header.size();
  std::uint64_t offset = 0;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    while (offset % 32 != 0) ++offset;
    const std::uint64_t rel = offset;
    for (int b = 0; b < 8; ++b) {
      header[offset_patch_pos[i] + b] = static_cast<std::uint8_t>((rel >> (8 * b)) & 0xffu);
    }
    offset += tensors[i].payload_bytes;
  }
  const std::uint64_t final_size = data_start + offset;
  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) return false;
  ssize_t written = 0;
  std::size_t total = 0;
  while (total < header.size()) {
    written = ::write(fd, header.data() + total, header.size() - total);
    if (written <= 0) { ::close(fd); return false; }
    total += static_cast<std::size_t>(written);
  }
  // Write explicit inline payloads when present; everything else stays a hole.
  std::uint64_t cursor = 0;
  for (const TensorDesc &t : tensors) {
    while (cursor % 32 != 0) ++cursor;
    if (!t.payload.empty()) {
      if (::lseek(fd, static_cast<off_t>(data_start + cursor), SEEK_SET) < 0 || t.payload.size() != t.payload_bytes) {
        ::close(fd);
        return false;
      }
      std::size_t done = 0;
      while (done < t.payload.size()) {
        written = ::write(fd, t.payload.data() + done, t.payload.size() - done);
        if (written <= 0) { ::close(fd); return false; }
        done += static_cast<std::size_t>(written);
      }
    }
    cursor += t.payload_bytes;
  }
  const bool ok = ::ftruncate(fd, static_cast<off_t>(final_size)) == 0;
  ::close(fd);
  return ok;
}

std::vector<TensorDesc> full_audio_descriptors() {
  std::vector<TensorDesc> out;
  for (const auto &mapping : ghostane::wemm_gguf_audio_tensor_mappings()) {
    TensorDesc t;
    t.name = mapping.gguf;
    t.dims = mapping.gguf_shape;
    t.type = mapping.auxiliary ? 0 : 1;  // F32 aux + F16 weights (official-like)
    out.push_back(std::move(t));
  }
  return out;
}

// ------------------------- fp16 helpers ------------------------------------
std::uint16_t f32_to_f16(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, 4);
  const std::uint32_t sign = (bits >> 16) & 0x8000u;
  int exp = static_cast<int>((bits >> 23) & 0xffu) - 127 + 15;
  std::uint32_t mantissa = bits & 0x7fffffu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<std::uint16_t>(sign);
    mantissa |= 0x800000u;
    const int shift = 14 - exp;
    std::uint32_t half = mantissa >> shift;
    if ((mantissa >> (shift - 1)) & 1u) ++half;
    return static_cast<std::uint16_t>(sign | half);
  }
  if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
  std::uint32_t half = mantissa >> 13;
  if (mantissa & 0x1000u) ++half;
  if (half == 0x400u) { half = 0; ++exp; if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u); }
  return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | half);
}

void append_u16(std::vector<std::uint8_t> &out, std::uint16_t v) {
  out.push_back(static_cast<std::uint8_t>(v & 0xffu));
  out.push_back(static_cast<std::uint8_t>(v >> 8));
}

// ------------------------- tests -------------------------------------------
void test_metadata_config() {
  std::printf("\n[audio GGUF metadata/config validation]\n");
  gguf::Metadata valid = valid_audio_metadata();
  check(ghostane::wemm_gguf_audio_metadata_is_candidate(valid), "wemm_audio architecture is recognized as candidate");
  std::string error;
  check(parse_ok(valid, &error), "valid wemm_audio protocol + config accepted: " + error);
  check(!ghostane::wemm_gguf_audio_metadata_is_candidate(gguf::Metadata{}), "empty metadata is not an audio candidate");

  check(parse_rejected("non-audio architecture rejected", [](gguf::Metadata *m) {
    (*m).values["general.architecture"] = str_value("wemm_vision");
  }, "unsupported WeMM audio GGUF architecture"), "vision/other architecture rejected naming expected wemm_audio");
  check(parse_rejected("missing architecture rejected", [](gguf::Metadata *m) {
    (*m).values.erase("general.architecture");
  }, "general.architecture"), "missing general.architecture rejected");
  check(parse_rejected("missing protocol rejected", [](gguf::Metadata *m) {
    (*m).values.erase("wemm.audio.protocol");
  }, "wemm.audio.protocol"), "missing wemm.audio.protocol rejected");
  check(parse_rejected("wrong protocol rejected", [](gguf::Metadata *m) {
    (*m).values["wemm.audio.protocol"] = str_value("wemm_vision_protocol_v1");
  }, "unsupported WeMM audio GGUF protocol"), "wrong protocol rejected with actual/expected diagnostic");
  check(parse_rejected("missing config rejected", [](gguf::Metadata *m) {
    (*m).values.erase("wemm.audio.config");
  }, "wemm.audio.config"), "missing wemm.audio.config rejected");
  check(parse_rejected("malformed config JSON rejected", [](gguf::Metadata *m) {
    (*m).values["wemm.audio.config"] = str_value("{not json");
  }, "not valid JSON"), "malformed wemm.audio.config JSON rejected");
  check(parse_rejected("bad source_config hash rejected", [](gguf::Metadata *m) {
    (*m).values["wemm.audio.source_config_sha256"] = str_value("xyz");
  }, "source_config_sha256"), "malformed source_config_sha256 rejected");

  auto reject_config = [&](const std::string &label, std::function<void(Json &)> mutate,
                           const std::string &needle) {
    Json cfg = make_audio_config();
    mutate(cfg);
    gguf::Metadata metadata = valid_audio_metadata();
    metadata.values["wemm.audio.config"] = str_value(cfg.dump(-1));
    std::string err;
    const bool ok = parse_ok(metadata, &err);
    check(!ok && has(err, needle), label + ": " + (ok ? "unexpectedly accepted" : err));
  };
  reject_config("encoder_layers mismatch", [](Json &c) { c.set("encoder_layers", Json(6)); }, "audio_config geometry");
  reject_config("d_model mismatch", [](Json &c) { c.set("d_model", Json(512)); }, "audio_config geometry");
  reject_config("mel bins mismatch", [](Json &c) { c.set("num_mel_bins", Json(128)); }, "audio_config geometry");
  reject_config("max positions mismatch", [](Json &c) { c.set("max_source_positions", Json(750)); }, "audio_config geometry");
  reject_config("second_per_window mismatch", [](Json &c) { c.set("second_per_window", Json(0.25)); }, "audio_config geometry");
  reject_config("second_stride mismatch", [](Json &c) { c.set("second_stride", Json(0.4)); }, "audio_config geometry");
  reject_config("activation_function mismatch", [](Json &c) { c.set("activation_function", Json("relu")); }, "activation_function");
  reject_config("scale_embedding true rejected", [](Json &c) { c.set("scale_embedding", Json(true)); }, "scale_embedding");
  reject_config("missing qformer_config rejected", [](Json &c) {
    Json copy = Json::object();
    for (const auto &entry : c.as_object()) {
      if (entry.first != "qformer_config") copy.set(entry.first, entry.second);
    }
    c = copy;
  }, "qformer_config");
  reject_config("qformer layers mismatch", [](Json &c) {
    Json q = c.at("qformer_config");
    q.set("num_hidden_layers", Json(4));
    c.set("qformer_config", q);
  }, "qformer_config geometry");
  reject_config("qformer query_length mismatch", [](Json &c) {
    Json q = c.at("qformer_config");
    q.set("query_length", Json(2));
    c.set("qformer_config", q);
  }, "qformer_config geometry");
  reject_config("qformer out_hidden mismatch", [](Json &c) {
    Json q = c.at("qformer_config");
    q.set("out_hidden_size", Json(768));
    c.set("qformer_config", q);
  }, "qformer_config geometry");
  reject_config("qformer hidden_act mismatch", [](Json &c) {
    Json q = c.at("qformer_config");
    q.set("hidden_act", Json("relu"));
    c.set("qformer_config", q);
  }, "activation/position");
}

void test_mapping() {
  std::printf("\n[244-tensor canonical <-> official wemm_audio GGUF mapping]\n");
  const auto &mappings = ghostane::wemm_gguf_audio_tensor_mappings();
  check(mappings.size() == 244, "mapping contains exactly 244 audio tensors (got " + std::to_string(mappings.size()) + ")");
  std::set<std::string> canonical_names, gguf_names;
  bool prefix_ok = true, unique_ok = true, elements_ok = true, aux_ok = true;
  std::size_t aux_count = 0;
  for (const auto &m : mappings) {
    if (m.canonical.rfind("model.audio.", 0) != 0 || m.gguf.rfind("a.", 0) != 0) prefix_ok = false;
    if (!canonical_names.insert(m.canonical).second || !gguf_names.insert(m.gguf).second) unique_ok = false;
    std::uint64_t c = 1, g = 1;
    for (std::int64_t d : m.canonical_shape) c *= static_cast<std::uint64_t>(d);
    for (std::uint64_t d : m.gguf_shape) g *= d;
    if (c != g || c == 0) elements_ok = false;
    const bool weight = m.canonical.size() >= 7 && m.canonical.compare(m.canonical.size() - 7, 7, ".weight") == 0;
    std::string lower = m.canonical;
    for (char &c : lower) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    const bool norm_weight = weight && lower.find("norm") != std::string::npos;
    if (m.auxiliary != (!weight || norm_weight)) aux_ok = false;
    if (m.auxiliary) ++aux_count;
  }
  check(prefix_ok, "every canonical name starts model.audio. and every GGUF name starts a.");
  check(unique_ok, "canonical names and GGUF names are each unique");
  check(elements_ok, "canonical and GGUF shapes have equal non-zero element counts");
  check(aux_ok && aux_count == 148, "148 auxiliary high-precision tensors (biases/norm weights/q_tokens) and 96 2-D weights (got " +
                                      std::to_string(aux_count) + " auxiliary)");

  auto by_c = [&](const std::string &n) { return ghostane::wemm_gguf_audio_find_by_canonical(n); };
  auto by_g = [&](const std::string &n) { return ghostane::wemm_gguf_audio_find_by_gguf(n); };
  auto shape_is = [&](const std::vector<std::uint64_t> &actual, std::initializer_list<std::uint64_t> expected) {
    return actual == std::vector<std::uint64_t>(expected);
  };
  const auto *conv1 = by_c("model.audio.conv1.weight");
  check(conv1 != nullptr && conv1->gguf == "a.conv1.weight" && conv1->canonical_shape == std::vector<std::int64_t>({768, 80, 3}) &&
            shape_is(conv1->gguf_shape, {3, 80, 768}) && !conv1->auxiliary,
        "conv1.weight canonical [768,80,3] <-> GGUF [3,80,768] a.conv1.weight");
  const auto *conv1b = by_g("a.conv1.bias");
  check(conv1b != nullptr && conv1b->canonical == "model.audio.conv1.bias" && conv1b->auxiliary &&
            conv1b->canonical_shape == std::vector<std::int64_t>({768}) && shape_is(conv1b->gguf_shape, {1, 768}),
        "conv1.bias official GGUF shape [1,768] maps to canonical [768] auxiliary tensor");
  const auto *embed = by_c("model.audio.embed_positions.weight");
  check(embed != nullptr && embed->gguf == "a.embed_positions.weight" &&
            shape_is(embed->gguf_shape, {768, 1500}) && !embed->auxiliary,
        "embed_positions.weight canonical [1500,768] <-> GGUF [768,1500]");
  const auto *qt = by_g("a.q_tokens");
  check(qt != nullptr && qt->canonical == "model.audio.q_tokens" && qt->auxiliary &&
            qt->canonical_shape == std::vector<std::int64_t>({1, 1, 768}) && shape_is(qt->gguf_shape, {768, 1, 1}),
        "q_tokens canonical [1,1,768] <-> GGUF [768,1,1] high precision");
  const auto *proj = by_c("model.audio.audio_proj.weight");
  check(proj != nullptr && proj->gguf == "a.audio_proj.weight" && shape_is(proj->gguf_shape, {768, 1024}),
        "audio_proj.weight canonical [1024,768] <-> GGUF [768,1024]");
  const auto *fc2 = by_g("a.layers.11.fc2.weight");
  check(fc2 != nullptr && fc2->canonical == "model.audio.layers.11.fc2.weight" &&
            fc2->canonical_shape == std::vector<std::int64_t>({768, 3072}) && shape_is(fc2->gguf_shape, {3072, 768}),
        "layers.11.fc2.weight canonical [768,3072] <-> GGUF [3072,768]");
  check(by_g("a.layers.0.self_attn.k_proj.weight") != nullptr &&
            ghostane::wemm_gguf_audio_find_by_canonical("model.audio.layers.0.self_attn.k_proj.bias") == nullptr,
        "Whisper k_proj has weight only (no bias), matching official audio.gguf");
  const auto *qnorm = by_c("model.audio.qformer.bert.embeddings.LayerNorm.weight");
  check(qnorm != nullptr && qnorm->gguf == "a.qf.embeddings.LayerNorm.weight" && qnorm->auxiliary &&
            shape_is(qnorm->gguf_shape, {768}),
        "qformer.bert.* compacts to a.qf.* in the GGUF mapping");
  const auto *crossk = by_g("a.qf.encoder.layer.1.crossattention.self.key.weight");
  check(crossk != nullptr && crossk->canonical == "model.audio.qformer.bert.encoder.layer.1.crossattention.self.key.weight" &&
            shape_is(crossk->gguf_shape, {768, 768}),
        "Q-Former layer 1 cross-attention key weight maps to compact a.qf.* name");
}

void test_inventory_validation() {
  std::printf("\n[read-only audio GGUF inventory validation and diagnostics]\n");
  const std::string dir = make_temp_dir();
  auto path_for = [&](const std::string &name) { return dir + "/" + name + ".gguf"; };
  const auto kvs = metadata_kvs(valid_audio_metadata());
  auto validate_file = [&](const std::string &name, const std::vector<Kv> &meta, const std::vector<TensorDesc> &tensors,
                           bool expect_ok, const std::string &needle) {
    const std::string path = path_for(name);
    const bool wrote = write_sparse_gguf(path, meta, tensors);
    std::string error;
    const bool ok = ghostane::validate_wemm_gguf_audio_file(path, &error);
    const bool pass = wrote && ok == expect_ok && (expect_ok || has(error, needle));
    check(pass, name + ": " + (ok ? "accepted" : error));
  };
  validate_file("synthetic-full", kvs, full_audio_descriptors(), true, "");

  auto missing = full_audio_descriptors();
  missing.pop_back();  // a.audio_proj.bias
  validate_file("missing-tensor", kvs, missing, false, "missing tensor 'a.audio_proj.bias'");

  auto extra = full_audio_descriptors();
  TensorDesc bonus;
  bonus.name = "v.blk.0.attn_q.weight";
  bonus.dims = {16, 16};
  bonus.type = 1;
  extra.push_back(std::move(bonus));
  validate_file("extra-vision-tensor", kvs, extra, false, "unexpected tensor 'v.blk.0.attn_q.weight'");

  auto wrong_shape = full_audio_descriptors();
  for (auto &t : wrong_shape) {
    if (t.name == "a.conv1.weight") t.dims = {3, 80, 512};
  }
  validate_file("wrong-shape", kvs, wrong_shape, false, "tensor 'a.conv1.weight' (canonical 'model.audio.conv1.weight') has shape [3, 80, 512]");

  auto wrong_aux_type = full_audio_descriptors();
  for (auto &t : wrong_aux_type) {
    if (t.name == "a.layer_norm.bias") { t.type = 8; t.payload_bytes = 0; }
  }
  validate_file("quantized-bias-rejected", kvs, wrong_aux_type, false, "norm/bias/auxiliary tensor and must remain high precision");

  auto bad_type = full_audio_descriptors();
  for (auto &t : bad_type) {
    if (t.name == "a.audio_proj.weight") { t.type = 99; t.payload_bytes = 0; }
  }
  validate_file("unsupported-type", kvs, bad_type, false, "a.audio_proj.weight");

  auto swapped = full_audio_descriptors();
  for (auto &t : swapped) {
    if (t.name == "a.q_tokens") { t.type = 8; t.payload_bytes = 0; }
  }
  validate_file("quantized-q-tokens-rejected", kvs, swapped, false, "q_tokens");

  auto wrong_arch = metadata_kvs(valid_audio_metadata());
  for (Kv &kv : wrong_arch) {
    if (kv.key == "general.architecture") kv.string = "qwen35";
  }
  validate_file("wrong-architecture", wrong_arch, {}, false, "unsupported WeMM audio GGUF architecture");

  auto wrong_protocol = metadata_kvs(valid_audio_metadata());
  for (Kv &kv : wrong_protocol) {
    if (kv.key == "wemm.audio.protocol") kv.string = "wemm_embedding_whisper30_qformer_v2";
  }
  validate_file("wrong-protocol", wrong_protocol, {}, false, "unsupported WeMM audio GGUF protocol");

  // Corrupt/truncated files are rejected by the read-only GGUF reader naming the
  // resource; a language pack passed as --mmproj also fails the architecture check.
  {
    const std::string path = path_for("bad-magic");
    std::vector<std::uint8_t> bytes(128, 0);
    std::memcpy(bytes.data(), "BAD!", 4);
    write_bytes(path, bytes);
    std::string error;
    const bool ok = ghostane::validate_wemm_gguf_audio_file(path, &error);
    check(!ok && has(error, "WeMM audio GGUF resource rejected"), "bad magic rejected: " + error);
  }
  {
    const std::string path = path_for("truncated");
    const std::string full = path_for("synthetic-full");
    std::error_code ec;
    fs::copy_file(full, path, fs::copy_options::overwrite_existing, ec);
    const auto size = fs::file_size(path, ec);
    fs::resize_file(path, size > 4096 ? size - 4096 : 1, ec);
    std::string error;
    const bool ok = ghostane::validate_wemm_gguf_audio_file(path, &error);
    check(!ok && has(error, "rejected"), "truncated audio GGUF rejected: " + error);
  }
  {
    std::string error;
    const auto tower = ghostane::WemmAudioTower::load_gguf(dir + "/missing.gguf", &error);
    check(!tower && has(error, "WeMM audio GGUF resource rejected"), "missing --mmproj path rejected clearly: " + error);
  }
  {
    const std::string path = path_for("wrong-arch-load");
    write_sparse_gguf(path, wrong_arch, {});
    std::string error;
    const auto tower = ghostane::WemmAudioTower::load_gguf(path, &error);
    check(!tower && has(error, "unsupported WeMM audio GGUF architecture"),
          "load_gguf rejects a non-audio GGUF (e.g. vision mmproj) clearly");
  }
  std::error_code ec;
  fs::remove_all(dir, ec);
}

void test_decode() {
  std::printf("\n[audio GGUF decode reuse: F32/F16/Q8_0, shape and finite guards]\n");
  const std::string dir = make_temp_dir();
  const auto kvs = metadata_kvs(valid_audio_metadata());
  {
    const std::string path = dir + "/f16.gguf";
    TensorDesc t;
    t.name = "a.layers.0.self_attn.q_proj.weight";
    t.dims = {768, 768};
    t.type = 1;
    const std::size_t n = 768u * 768u;
    for (std::size_t i = 0; i < n; ++i) {
      const float v = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f;
      append_u16(t.payload, f32_to_f16(v));
    }
    t.payload_bytes = t.payload.size();
    check(write_sparse_gguf(path, kvs, {t}), "synthetic F16 q_proj GGUF written");
    MappedModel model;
    std::string error;
    check(ghostane::gguf::read_model(path, &model, &error), "synthetic F16 GGUF read-only mmap succeeds: " + error);
    const auto *mapping = ghostane::wemm_gguf_audio_find_by_canonical("model.audio.layers.0.self_attn.q_proj.weight");
    std::vector<float> values;
    const bool ok = mapping != nullptr && ghostane::wemm_gguf_audio_decode_tensor(model, *mapping, &values, &error);
    bool exact = ok && values.size() == n;
    for (std::size_t i = 0; exact && i < n; ++i) {
      const float expected = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f;
      exact = values[i] == expected;
    }
    check(exact, "F16 q_proj decoded row-major FP32 values widen exactly as expected");
  }
  {
    const std::string path = dir + "/f32.gguf";
    TensorDesc t;
    t.name = "a.conv1.bias";
    t.dims = {1, 768};
    t.type = 0;
    for (std::uint32_t i = 0; i < 768; ++i) {
      const float v = static_cast<float>(i) * 0.5f - 100.0f;
      std::uint32_t bits = 0;
      std::memcpy(&bits, &v, 4);
      append_u32(t.payload, bits);
    }
    t.payload_bytes = t.payload.size();
    write_sparse_gguf(path, kvs, {t});
    MappedModel model;
    std::string error;
    const bool read = ghostane::gguf::read_model(path, &model, &error);
    const auto *mapping = ghostane::wemm_gguf_audio_find_by_canonical("model.audio.conv1.bias");
    std::vector<float> values;
    const bool ok = read && mapping != nullptr && ghostane::wemm_gguf_audio_decode_tensor(model, *mapping, &values, &error);
    bool exact = ok && values.size() == 768;
    for (std::size_t i = 0; exact && i < 768; ++i) exact = values[i] == static_cast<float>(i) * 0.5f - 100.0f;
    check(exact, "F32 conv1.bias GGUF shape [1,768] decodes to canonical 768 FP32 values");
  }
  {
    const std::string path = dir + "/q8.gguf";
    TensorDesc t;
    t.name = "a.layers.0.self_attn.q_proj.weight";
    t.dims = {768, 768};
    t.type = 8;
    const std::size_t blocks = (768u * 768u) / 32u;
    for (std::size_t b = 0; b < blocks; ++b) {
      append_u16(t.payload, f32_to_f16(0.5f));  // d = 0.5
      for (int j = 0; j < 32; ++j) {
        const std::int8_t q = static_cast<std::int8_t>((j + static_cast<int>(b % 5)) % 7 - 3);
        t.payload.push_back(static_cast<std::uint8_t>(q));
      }
    }
    t.payload_bytes = t.payload.size();
    write_sparse_gguf(path, kvs, {t});
    MappedModel model;
    std::string error;
    const bool read = ghostane::gguf::read_model(path, &model, &error);
    const auto *mapping = ghostane::wemm_gguf_audio_find_by_canonical("model.audio.layers.0.self_attn.q_proj.weight");
    std::vector<float> values;
    const bool ok = read && mapping != nullptr && ghostane::wemm_gguf_audio_decode_tensor(model, *mapping, &values, &error);
    bool exact = ok && values.size() == blocks * 32u;
    for (std::size_t i = 0; exact && i < values.size(); ++i) {
      const std::size_t b = i / 32u;
      const std::int8_t q = static_cast<std::int8_t>((static_cast<int>(i % 32u) + static_cast<int>(b % 5)) % 7 - 3);
      exact = values[i] == 0.5f * static_cast<float>(q);
    }
    check(exact, "Q8_0 weight decodes through shared gguf::q8_0_dequantize path with exact block values");
  }
  {
    const std::string path = dir + "/nan.gguf";
    TensorDesc t;
    t.name = "a.audio_proj.weight";
    t.dims = {768, 1024};
    t.type = 1;
    for (std::size_t i = 0; i < 768u * 1024u; ++i) append_u16(t.payload, f32_to_f16(0.0f));
    t.payload[0] = 0x00;
    t.payload[1] = 0x7c;  // +Inf
    t.payload_bytes = t.payload.size();
    write_sparse_gguf(path, kvs, {t});
    MappedModel model;
    std::string error;
    const bool read = ghostane::gguf::read_model(path, &model, &error);
    const auto *mapping = ghostane::wemm_gguf_audio_find_by_canonical("model.audio.audio_proj.weight");
    std::vector<float> values;
    const bool ok = read && mapping != nullptr && ghostane::wemm_gguf_audio_decode_tensor(model, *mapping, &values, &error);
    check(!ok && has(error, "non-finite"), "non-finite F16 payload rejected naming the tensor");
  }
  {
    const std::string path = dir + "/shape.gguf";
    TensorDesc t;
    t.name = "a.audio_proj.bias";
    t.dims = {512};
    t.type = 0;
    write_sparse_gguf(path, kvs, {t});
    MappedModel model;
    std::string error;
    const bool read = ghostane::gguf::read_model(path, &model, &error);
    const auto *mapping = ghostane::wemm_gguf_audio_find_by_canonical("model.audio.audio_proj.bias");
    std::vector<float> values;
    const bool ok = read && mapping != nullptr && ghostane::wemm_gguf_audio_decode_tensor(model, *mapping, &values, &error);
    check(!ok && has(error, "has shape") && has(error, "a.audio_proj.bias"),
          "wrong shape rejected naming both GGUF tensor and expected shape");
  }
  std::error_code ec;
  fs::remove_all(dir, ec);
}

void test_optional_official_probe() {
  const char *probe = std::getenv("GHOSTANE_T44B_AUDIO_GGUF");
  if (probe == nullptr || probe[0] == '\0') {
    std::printf("\n[optional official audio.gguf probe skipped; set GHOSTANE_T44B_AUDIO_GGUF to run]\n");
    return;
  }
  std::printf("\n[official read-only audio.gguf probe: %s]\n", probe);
  MappedModel model;
  std::string error;
  const bool read = ghostane::gguf::read_model(probe, &model, &error);
  check(read, "official audio.gguf mmap/header read succeeds: " + error);
  if (!read) return;
  check(ghostane::wemm_gguf_audio_validate_model(model, &error), "official 244-tensor wemm_audio inventory validates: " + error);
  check(ghostane::wemm_gguf_audio_source_dtype(model) == "f16-gguf", "official source dtype is f16-gguf (F16 weights + F32 aux)");
  std::map<std::string, int> counts;
  for (const auto &t : model.tensors()) counts[t.type_name]++;
  check(counts["F16"] == 97 && counts["F32"] == 147 && model.tensors().size() == 244,
        "official type counts F16=97, F32=147, total=244");
  bool all_mapped = true;
  for (const auto &t : model.tensors()) if (ghostane::wemm_gguf_audio_find_by_gguf(t.name) == nullptr) all_mapped = false;
  check(all_mapped, "every official audio.gguf tensor name resolves through the audio mapping");
  const auto details = ghostane::wemm_gguf_audio_manifest_details(model);
  check(details.at("format").as_string() == "gguf" && details.at("general_architecture").as_string() == "wemm_audio" &&
            details.at("protocol").as_string() == "wemm_embedding_whisper30_qformer_v1" &&
            details.at("tensor_count").as_int() == 244 && details.at("audio_tensor_count").as_int() == 244 &&
            details.at("tensor_type_counts").at("F16").as_int() == 97 &&
            details.at("tensor_type_counts").at("F32").as_int() == 147 &&
            details.at("tensors").as_array().size() == 244,
        "manifest details report architecture, protocol, source dtype, type counts and full 244 mapping");
  check(details.at("config_sha256").as_string().size() == 64 &&
            details.at("source_config_sha256").as_string() == "5964df503a1b487f9e9c184d2e7805da029578095295616f8d29de05de366c93",
        "manifest records wemm.audio.config SHA-256 and upstream source_config_sha256");
  struct Sample { const char *canonical; std::size_t expected; };
  const Sample samples[] = {
      {"model.audio.conv1.bias", 768},
      {"model.audio.q_tokens", 768},
      {"model.audio.embed_positions.weight", 1500u * 768u},
      {"model.audio.layers.11.fc2.weight", 768u * 3072u},
      {"model.audio.qformer.bert.encoder.layer.1.crossattention.self.key.weight", 768u * 768u},
      {"model.audio.audio_proj.weight", 1024u * 768u},
  };
  for (const Sample &s : samples) {
    const auto *mapping = ghostane::wemm_gguf_audio_find_by_canonical(s.canonical);
    std::vector<float> values;
    std::string decode_error;
    const bool ok = mapping != nullptr && ghostane::wemm_gguf_audio_decode_tensor(model, *mapping, &values, &decode_error);
    bool finite_nonzero = ok && values.size() == s.expected;
    bool any_nonzero = false;
    for (float v : values) {
      if (!std::isfinite(v)) finite_nonzero = false;
      if (v != 0.0f) any_nonzero = true;
    }
    check(finite_nonzero && any_nonzero, std::string("official decode ") + s.canonical + ": " + std::to_string(values.size()) + " finite non-zero values");
  }
}

}  // namespace

int main() {
  test_metadata_config();
  test_mapping();
  test_inventory_validation();
  test_decode();
  test_optional_official_probe();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
