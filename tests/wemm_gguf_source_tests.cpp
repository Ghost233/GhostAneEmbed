// Unit tests for T26 WeMM-Embedding-Omni-0.9B GGUF text-pack import:
// qwen35 metadata -> WemmConfig validation, 320-entry canonical->GGUF tensor
// mapping, per-tensor high-precision/quantized logical decoding with
// llama.cpp qwen35 transforms (RMSNorm +1, ssm_a = -exp(A_log)), WemmWeightSource
// logical view over gguf::MappedModel, source_dtype classification and
// bf16_prefix IndexSignature isolation. No model file or ANE required.

#include <sys/stat.h>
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
#include "model_metadata.h"
#include "wemm_gguf_source.h"
#include "wemm_mlx_source.h"
#include "wemm_model.h"
#include "wemm_tokenizer.h"
#include "wemm_weights.h"
#include "t16b_k_quant_golden.h"

namespace fs = std::filesystem;
using ghostane::Json;
using ghostane::gguf::MappedModel;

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

std::string make_temp_dir() {
  const char *tmpdir = std::getenv("TMPDIR");
  std::string pattern = std::string(tmpdir ? tmpdir : "/tmp") + "/ghostane-t26-unit-XXXXXX";
  std::vector<char> buffer(pattern.begin(), pattern.end());
  buffer.push_back('\0');
  char *created = ::mkdtemp(buffer.data());
  if (created == nullptr) {
    std::perror("mkdtemp");
    std::exit(2);
  }
  return std::string(created);
}

// Minimal little-endian GGUF v3 writer for synthetic test inputs.
struct Kv {
  std::string key;
  std::uint32_t type = 0;  // 4 int32, 6 float32, 7 bool, 8 string, 9 array
  std::int64_t integer = 0;
  float floating = 0.0f;
  bool boolean = false;
  std::string string;
  std::uint32_t array_type = 0;
  std::vector<std::int64_t> integers;
  std::vector<std::string> strings;
};

Kv k_string(const std::string &key, const std::string &value) {
  Kv kv; kv.key = key; kv.type = 8; kv.string = value; return kv;
}
Kv k_bool(const std::string &key, bool value) {
  Kv kv; kv.key = key; kv.type = 7; kv.boolean = value; return kv;
}
Kv k_int(const std::string &key, std::int64_t value) {
  Kv kv; kv.key = key; kv.type = 4; kv.integer = value; return kv;
}
Kv k_float(const std::string &key, float value) {
  Kv kv; kv.key = key; kv.type = 6; kv.floating = value; return kv;
}
Kv k_ints(const std::string &key, const std::vector<std::int64_t> &values) {
  Kv kv; kv.key = key; kv.type = 9; kv.array_type = 4; kv.integers = values; return kv;
}
Kv k_bools(const std::string &key, const std::vector<std::int64_t> &values) {
  Kv kv; kv.key = key; kv.type = 9; kv.array_type = 7; kv.integers = values; return kv;
}
Kv k_strings(const std::string &key, const std::vector<std::string> &values) {
  Kv kv; kv.key = key; kv.type = 9; kv.array_type = 8; kv.strings = values; return kv;
}

void append_u32(std::vector<std::uint8_t> &out, std::uint32_t v) {
  for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xffu));
}
void append_u64(std::vector<std::uint8_t> &out, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xffu));
}
void append_f32(std::vector<std::uint8_t> &out, float v) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, 4);
  append_u32(out, bits);
}
void append_string(std::vector<std::uint8_t> &out, const std::string &s) {
  append_u64(out, s.size());
  out.insert(out.end(), s.begin(), s.end());
}

struct TensorSpec {
  std::string name;
  std::vector<std::uint64_t> dims;  // GGUF ne order
  std::uint32_t type = 0;
  std::vector<std::uint8_t> payload;
};

void write_gguf(const std::string &path, const std::vector<Kv> &kvs, const std::vector<TensorSpec> &tensors) {
  std::vector<std::uint8_t> bytes;
  bytes.insert(bytes.end(), {'G', 'G', 'U', 'F'});
  append_u32(bytes, 3);
  append_u64(bytes, tensors.size());
  append_u64(bytes, kvs.size());
  for (const Kv &kv : kvs) {
    append_string(bytes, kv.key);
    append_u32(bytes, kv.type);
    if (kv.type == 4) {
      append_u32(bytes, static_cast<std::uint32_t>(kv.integer));
    } else if (kv.type == 6) {
      append_f32(bytes, kv.floating);
    } else if (kv.type == 7) {
      bytes.push_back(kv.boolean ? 1 : 0);
    } else if (kv.type == 8) {
      append_string(bytes, kv.string);
    } else if (kv.type == 9) {
      append_u32(bytes, kv.array_type);
      append_u64(bytes, kv.array_type == 8 ? kv.strings.size() : kv.integers.size());
      if (kv.array_type == 8) {
        for (const std::string &s : kv.strings) append_string(bytes, s);
      } else if (kv.array_type == 7) {
        for (const std::int64_t v : kv.integers) bytes.push_back(v != 0 ? 1 : 0);
      } else {
        for (const std::int64_t v : kv.integers) append_u32(bytes, static_cast<std::uint32_t>(v));
      }
    }
  }
  for (const TensorSpec &t : tensors) {
    append_string(bytes, t.name);
    append_u32(bytes, static_cast<std::uint32_t>(t.dims.size()));
    for (std::uint64_t d : t.dims) append_u64(bytes, d);
    append_u32(bytes, t.type);
    append_u64(bytes, 0);  // computed below
  }
  while (bytes.size() % 32 != 0) bytes.push_back(0);
  const std::size_t data_start = bytes.size();
  std::size_t offset = 0;
  for (const TensorSpec &t : tensors) {
    while ((data_start + offset) % 32 != 0) {
      bytes.push_back(0);
      ++offset;
    }
    bytes.insert(bytes.end(), t.payload.begin(), t.payload.end());
    offset += t.payload.size();
  }
  // Patch tensor offsets in the info region.
  std::size_t pos = 24;
  for (const Kv &kv : kvs) {
    // skip key and value in serialized form
    const std::uint64_t key_len = kv.type;  // silence unused; actual parse below
    (void)key_len;
    pos += 8 + kv.key.size() + 4;
    if (kv.type == 4) pos += 4;
    else if (kv.type == 6) pos += 4;
    else if (kv.type == 7) pos += 1;
    else if (kv.type == 8) pos += 8 + kv.string.size();
    else if (kv.type == 9) {
      pos += 12;
      if (kv.array_type == 8) {
        for (const std::string &s : kv.strings) pos += 8 + s.size();
      } else if (kv.array_type == 7) pos += kv.integers.size();
      else pos += kv.integers.size() * 4;
    }
  }
  offset = 0;
  for (const TensorSpec &t : tensors) {
    while ((data_start + offset) % 32 != 0) ++offset;
    (void)t;
    pos += 8 + t.name.size() + 4 + 8 * t.dims.size() + 4;
    // offset field follows
    std::uint64_t rel = offset;
    for (int i = 0; i < 8; ++i) bytes[pos + i] = static_cast<std::uint8_t>((rel >> (8 * i)) & 0xffu);
    pos += 8;
    offset += t.payload.size();
  }
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  if (!out) {
    std::fprintf(stderr, "cannot write %s\n", path.c_str());
    std::exit(2);
  }
}

std::vector<Kv> valid_weMM_kvs() {
  std::vector<std::int64_t> recurrent;
  for (int i = 0; i < 24; ++i) recurrent.push_back((i % 4) == 3 ? 0 : 1);
  return {
      k_string("general.architecture", "qwen35"),
      k_string("general.type", "model"),
      k_string("general.name", "WeMM-Embedding-Omni-0.9B"),
      k_int("qwen35.block_count", 24),
      k_int("qwen35.context_length", 262144),
      k_int("qwen35.embedding_length", 1024),
      k_int("qwen35.feed_forward_length", 3584),
      k_int("qwen35.attention.head_count", 8),
      k_int("qwen35.attention.head_count_kv", 2),
      k_int("qwen35.attention.layer_norm_rms_epsilon", 0),  // replaced below
      k_float("qwen35.rope.freq_base", 1e7f),
      k_int("qwen35.attention.key_length", 256),
      k_int("qwen35.attention.value_length", 256),
      k_int("qwen35.ssm.conv_kernel", 4),
      k_int("qwen35.ssm.state_size", 128),
      k_int("qwen35.ssm.group_count", 16),
      k_int("qwen35.ssm.time_step_rank", 16),
      k_int("qwen35.ssm.inner_size", 2048),
      k_bools("qwen35.attention.recurrent_layers", recurrent),
      k_int("qwen35.full_attention_interval", 4),
      k_int("qwen35.rope.dimension_count", 64),
      k_int("qwen35.vocab_size", 248078),
      k_int("wemm.embedding_token_id", 248077),
  };
}

// Builds valid metadata with the RMS epsilon float key patched in place.
std::vector<Kv> valid_metadata() {
  std::vector<Kv> kvs = valid_weMM_kvs();
  for (Kv &kv : kvs) {
    if (kv.key == "qwen35.attention.layer_norm_rms_epsilon") {
      kv.type = 6;
      kv.floating = 1e-6f;
    }
  }
  return kvs;
}

template <typename Fn>
void mutate_kv(std::vector<Kv> *kvs, const std::string &key, Fn mutate) {
  bool found = false;
  for (Kv &kv : *kvs) {
    if (kv.key == key) {
      mutate(&kv);
      found = true;
      break;
    }
  }
  if (!found) std::fprintf(stderr, "missing test key %s\n", key.c_str());
}

void erase_kv(std::vector<Kv> *kvs, const std::string &key) {
  kvs->erase(std::remove_if(kvs->begin(), kvs->end(), [&](const Kv &kv) { return kv.key == key; }), kvs->end());
}

bool parse_cfg(const std::vector<Kv> &kvs, const std::string &dir_name, ghostane::WemmConfig *out,
               std::string *error) {
  const std::string dir = make_temp_dir();
  const std::string path = dir + "/" + dir_name + ".gguf";
  write_gguf(path, kvs, {});
  MappedModel model;
  std::string read_error;
  const bool ok = ghostane::gguf::read_model(path, &model, &read_error);
  bool result = false;
  if (!ok) {
    if (error) *error = read_error;
  } else {
    result = ghostane::wemm_gguf_parse_config(model.metadata(), out, error);
  }
  std::error_code ec;
  fs::remove_all(dir, ec);
  return result;
}

std::uint16_t f32_to_bf16(float value);
std::uint16_t f32_to_f16(float value);

std::uint16_t f32_to_bf16(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, 4);
  const std::uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7fffu + lsb;
  return static_cast<std::uint16_t>(bits >> 16);
}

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

std::vector<std::uint8_t> f32_payload(const std::vector<float> &values) {
  std::vector<std::uint8_t> out;
  for (float v : values) append_f32(out, v);
  return out;
}
std::vector<std::uint8_t> bf16_payload(const std::vector<float> &values) {
  std::vector<std::uint8_t> out;
  for (float v : values) {
    const std::uint16_t bits = f32_to_bf16(v);
    out.push_back(static_cast<std::uint8_t>(bits & 0xff));
    out.push_back(static_cast<std::uint8_t>(bits >> 8));
  }
  return out;
}
std::vector<std::uint8_t> f16_payload(const std::vector<float> &values) {
  std::vector<std::uint8_t> out;
  for (float v : values) {
    const std::uint16_t bits = f32_to_f16(v);
    out.push_back(static_cast<std::uint8_t>(bits & 0xff));
    out.push_back(static_cast<std::uint8_t>(bits >> 8));
  }
  return out;
}

std::vector<std::uint8_t> hex_bytes(const std::string &hex) {
  std::vector<std::uint8_t> out;
  auto nib = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  for (std::size_t i = 0; i + 1 < hex.size(); i += 2) {
    const int hi = nib(hex[i]);
    const int lo = nib(hex[i + 1]);
    if (hi < 0 || lo < 0) return {};
    out.push_back(static_cast<std::uint8_t>((hi << 4) | lo));
  }
  return out;
}

// Opens a one-tensor synthetic GGUF with the valid WeMM tensor name/shape and
// returns a logical WemmWeightSource. Caller keeps model + dir alive.
struct SingleTensorFixture {
  std::string dir;
  std::string path;
  MappedModel model;
  std::unique_ptr<ghostane::WemmWeightSource> source;
};

std::unique_ptr<SingleTensorFixture> make_single_tensor_fixture(const std::string &name,
                                                                const std::vector<std::uint64_t> &dims,
                                                                std::uint32_t type,
                                                                std::vector<std::uint8_t> payload) {
  auto fixture = std::make_unique<SingleTensorFixture>();
  fixture->dir = make_temp_dir();
  fixture->path = fixture->dir + "/single.gguf";
  TensorSpec spec;
  spec.name = name;
  spec.dims = dims;
  spec.type = type;
  spec.payload = std::move(payload);
  write_gguf(fixture->path, {}, {spec});
  std::string error;
  if (!ghostane::gguf::read_model(fixture->path, &fixture->model, &error)) {
    std::fprintf(stderr, "single fixture read_model failed: %s\n", error.c_str());
    std::exit(2);
  }
  fixture->source = ghostane::WemmWeightSource::open_gguf(fixture->model, &error);
  if (!fixture->source) {
    std::fprintf(stderr, "single fixture open_gguf failed: %s\n", error.c_str());
    std::exit(2);
  }
  return fixture;
}

void test_config_parse() {
  std::printf("\n[GGUF qwen35 metadata -> WeMM config]\n");
  ghostane::WemmConfig cfg;
  std::string error;
  const bool ok = parse_cfg(valid_metadata(), "valid", &cfg, &error);
  check(ok, "valid official qwen35 metadata accepted: " + error);
  check(cfg.hidden_size == 1024 && cfg.num_hidden_layers == 24 && cfg.num_attention_heads == 8 &&
            cfg.num_key_value_heads == 2 && cfg.head_dim == 256 && cfg.linear_num_key_heads == 16 &&
            cfg.linear_num_value_heads == 16 && cfg.linear_key_head_dim == 128 && cfg.linear_value_head_dim == 128 &&
            cfg.linear_conv_kernel_dim == 4 && cfg.intermediate_size == 3584 && cfg.vocab_size == 248078,
        "geometry fields mapped from qwen35 metadata");
  check(cfg.linear_layers() == 18 && cfg.full_attention_layers() == 6 && cfg.layer_types.size() == 24 &&
            cfg.layer_types[0] == "linear_attention" && cfg.layer_types[3] == "full_attention" &&
            cfg.layer_types[23] == "full_attention",
        "recurrent_layers -> 18 linear_attention + 6 full_attention in official every-4th pattern");
  check(cfg.embedding_token_id == 248077 && cfg.output_dimension == 1024 &&
            cfg.mrl_dimensions == std::vector<int>({64, 128, 256, 512, 1024}),
        "wemm.embedding_token_id and WeMM-0.9B bf16_prefix MRL contract populated");
  check(cfg.pooling_type == "LAST" && cfg.pooling_normalization == "bf16_prefix" && cfg.max_tokens == 32768 &&
            cfg.attn_output_gate && !cfg.attention_bias && cfg.hidden_act == "silu" && cfg.rotary_dim == 64,
        "pooling/normalization/max_tokens/attention gate/rope contract populated");
  check(std::fabs(cfg.rope_theta - 1e7f) < 1.0f && std::fabs(cfg.rms_norm_eps - 1e-6f) < 1e-10f,
        "rope.freq_base and RMS epsilon carried from metadata");

  auto reject = [&](const std::string &label, std::function<void(std::vector<Kv> &)> mutate,
                    const std::vector<std::string> &needles) {
    std::vector<Kv> kvs = valid_metadata();
    mutate(kvs);
    ghostane::WemmConfig out;
    std::string err;
    const bool accepted = parse_cfg(kvs, "bad", &out, &err);
    bool matched = !accepted;
    for (const std::string &needle : needles) matched = matched && has(err, needle);
    check(matched, label + ": " + err);
  };
  reject("non-qwen35 architecture rejected", [](std::vector<Kv> &k) {
    mutate_kv(&k, "general.architecture", [](Kv *v) { v->string = "gemma-embedding2"; });
  }, {"general.architecture", "qwen35", "WeMM"});
  reject("missing wemm.embedding_token_id rejected", [](std::vector<Kv> &k) { erase_kv(&k, "wemm.embedding_token_id"); },
         {"wemm.embedding_token_id", "missing"});
  reject("wrong block_count rejected", [](std::vector<Kv> &k) {
    mutate_kv(&k, "qwen35.block_count", [](Kv *v) { v->integer = 23; });
  }, {"qwen35.block_count", "23", "24"});
  reject("wrong embedding_length rejected", [](std::vector<Kv> &k) {
    mutate_kv(&k, "qwen35.embedding_length", [](Kv *v) { v->integer = 512; });
  }, {"qwen35.embedding_length", "512", "1024"});
  reject("wrong head_count rejected", [](std::vector<Kv> &k) {
    mutate_kv(&k, "qwen35.attention.head_count", [](Kv *v) { v->integer = 16; });
  }, {"head_count", "16", "8"});
  reject("wrong ssm.group_count rejected", [](std::vector<Kv> &k) {
    mutate_kv(&k, "qwen35.ssm.group_count", [](Kv *v) { v->integer = 8; });
  }, {"ssm.group_count", "8", "16"});
  reject("wrong ssm.inner_size rejected", [](std::vector<Kv> &k) {
    mutate_kv(&k, "qwen35.ssm.inner_size", [](Kv *v) { v->integer = 1024; });
  }, {"ssm.inner_size", "1024", "2048"});
  reject("wrong rope.dimension_count rejected", [](std::vector<Kv> &k) {
    mutate_kv(&k, "qwen35.rope.dimension_count", [](Kv *v) { v->integer = 128; });
  }, {"rope.dimension_count", "128", "64"});
  reject("wrong vocab_size rejected", [](std::vector<Kv> &k) {
    mutate_kv(&k, "qwen35.vocab_size", [](Kv *v) { v->integer = 151936; });
  }, {"vocab_size", "151936", "248078"});
  reject("wrong full_attention_interval rejected", [](std::vector<Kv> &k) {
    mutate_kv(&k, "qwen35.full_attention_interval", [](Kv *v) { v->integer = 2; });
  }, {"full_attention_interval", "2", "4"});
  reject("recurrent pattern mismatch rejected", [](std::vector<Kv> &k) {
    mutate_kv(&k, "qwen35.attention.recurrent_layers", [](Kv *v) {
      for (std::size_t i = 0; i < v->integers.size(); ++i) v->integers[i] = (i % 2 == 0) ? 1 : 0;
    });
  }, {"recurrent_layers", "pattern"});
  reject("wrong recurrent array length rejected", [](std::vector<Kv> &k) {
    mutate_kv(&k, "qwen35.attention.recurrent_layers", [](Kv *v) { v->integers.resize(23, 1); });
  }, {"recurrent_layers", "24"});
  reject("non-finite epsilon rejected", [](std::vector<Kv> &k) {
    mutate_kv(&k, "qwen35.attention.layer_norm_rms_epsilon", [](Kv *v) { v->floating = NAN; });
  }, {"layer_norm_rms_epsilon"});
  reject("embedding_token_id outside vocab rejected", [](std::vector<Kv> &k) {
    mutate_kv(&k, "wemm.embedding_token_id", [](Kv *v) { v->integer = 248078; });
  }, {"embedding_token_id", "range"});
}

void test_tensor_mapping() {
  std::printf("\n[Canonical WeMM <-> llama.cpp qwen35 GGUF tensor mapping]\n");
  const auto &mappings = ghostane::wemm_gguf_tensor_mappings();
  check(mappings.size() == 320, "mapping table lists all 320 WeMM-0.9B text-trunk tensors");
  std::set<std::string> canonical_names;
  std::set<std::string> gguf_names;
  bool shapes_ok = true;
  for (const auto &m : mappings) {
    canonical_names.insert(m.canonical);
    gguf_names.insert(m.gguf);
    if (m.canonical_shape.empty() || m.gguf_shape.empty()) shapes_ok = false;
    const auto *by_c = ghostane::wemm_gguf_find_by_canonical(m.canonical);
    const auto *by_g = ghostane::wemm_gguf_find_by_gguf(m.gguf);
    if (by_c != &m || by_g != &m) shapes_ok = false;
  }
  check(canonical_names.size() == 320 && gguf_names.size() == 320 && shapes_ok,
        "canonical and GGUF names are unique and round-trip lookup resolves the same entry");
  auto shape_is = [&](const std::string &canonical, const std::vector<std::int64_t> &shape,
                      const std::vector<std::uint64_t> &gguf_dims, const std::string &gguf_name) {
    const auto *m = ghostane::wemm_gguf_find_by_canonical(canonical);
    return m != nullptr && m->canonical_shape == shape && m->gguf_shape == gguf_dims && m->gguf == gguf_name;
  };
  check(shape_is("model.language_model.embed_tokens.weight", {248078, 1024}, {1024, 248078}, "token_embd.weight"),
        "embed_tokens -> token_embd.weight with reversed ne dims");
  check(shape_is("model.language_model.norm.weight", {1024}, {1024}, "output_norm.weight"),
        "final norm -> output_norm.weight");
  check(shape_is("model.language_model.layers.0.input_layernorm.weight", {1024}, {1024}, "blk.0.attn_norm.weight") &&
            shape_is("model.language_model.layers.23.post_attention_layernorm.weight", {1024}, {1024},
                     "blk.23.post_attention_norm.weight"),
        "input/post-attention layernorms -> attn_norm/post_attention_norm");
  check(shape_is("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", {6144, 1024}, {1024, 6144},
                 "blk.0.attn_qkv.weight") &&
            shape_is("model.language_model.layers.0.linear_attn.in_proj_z.weight", {2048, 1024}, {1024, 2048},
                     "blk.0.attn_gate.weight") &&
            shape_is("model.language_model.layers.0.linear_attn.in_proj_b.weight", {16, 1024}, {1024, 16},
                     "blk.0.ssm_beta.weight") &&
            shape_is("model.language_model.layers.0.linear_attn.in_proj_a.weight", {16, 1024}, {1024, 16},
                     "blk.0.ssm_alpha.weight") &&
            shape_is("model.language_model.layers.0.linear_attn.out_proj.weight", {1024, 2048}, {2048, 1024},
                     "blk.0.ssm_out.weight"),
        "GDN quantized/attention projections mapped to qwen35 attn_qkv/attn_gate/ssm_beta/ssm_alpha/ssm_out");
  check(shape_is("model.language_model.layers.2.linear_attn.conv1d.weight", {6144, 1, 4}, {4, 6144},
                 "blk.2.ssm_conv1d.weight") &&
            shape_is("model.language_model.layers.2.linear_attn.A_log", {16}, {16}, "blk.2.ssm_a") &&
            shape_is("model.language_model.layers.2.linear_attn.dt_bias", {16}, {16}, "blk.2.ssm_dt.bias") &&
            shape_is("model.language_model.layers.2.linear_attn.norm.weight", {128}, {128},
                     "blk.2.ssm_norm.weight"),
        "conv1d/A_log/dt_bias/gated norm mapped to ssm_conv1d/ssm_a/ssm_dt.bias/ssm_norm");
  check(shape_is("model.language_model.layers.3.self_attn.q_proj.weight", {4096, 1024}, {1024, 4096},
                 "blk.3.attn_q.weight") &&
            shape_is("model.language_model.layers.3.self_attn.k_proj.weight", {512, 1024}, {1024, 512},
                     "blk.3.attn_k.weight") &&
            shape_is("model.language_model.layers.3.self_attn.v_proj.weight", {512, 1024}, {1024, 512},
                     "blk.3.attn_v.weight") &&
            shape_is("model.language_model.layers.3.self_attn.o_proj.weight", {1024, 2048}, {2048, 1024},
                     "blk.3.attn_output.weight") &&
            shape_is("model.language_model.layers.3.self_attn.q_norm.weight", {256}, {256},
                     "blk.3.attn_q_norm.weight") &&
            shape_is("model.language_model.layers.3.self_attn.k_norm.weight", {256}, {256},
                     "blk.3.attn_k_norm.weight"),
        "full-attention q/k/v/o/q_norm/k_norm mapped to attn_q/attn_k/attn_v/attn_output/attn_q_norm/attn_k_norm");
  check(shape_is("model.language_model.layers.23.mlp.gate_proj.weight", {3584, 1024}, {1024, 3584},
                 "blk.23.ffn_gate.weight") &&
            shape_is("model.language_model.layers.23.mlp.up_proj.weight", {3584, 1024}, {1024, 3584},
                     "blk.23.ffn_up.weight") &&
            shape_is("model.language_model.layers.23.mlp.down_proj.weight", {1024, 3584}, {3584, 1024},
                     "blk.23.ffn_down.weight"),
        "MLP gate/up/down mapped to ffn_gate/ffn_up/ffn_down");
  auto transform_is = [&](const std::string &canonical, ghostane::WemmGgufTensorMapping::Transform t) {
    const auto *m = ghostane::wemm_gguf_find_by_canonical(canonical);
    return m != nullptr && m->transform == t;
  };
  bool transforms_ok = true;
  for (int layer = 0; layer < 24; ++layer) {
    const std::string base = "model.language_model.layers." + std::to_string(layer) + ".";
    transforms_ok = transforms_ok && transform_is(base + "input_layernorm.weight", ghostane::WemmGgufTensorMapping::Transform::kPlusOneSubtract);
    transforms_ok = transforms_ok && transform_is(base + "post_attention_layernorm.weight", ghostane::WemmGgufTensorMapping::Transform::kPlusOneSubtract);
    if ((layer % 4) == 3) {
      transforms_ok = transforms_ok && transform_is(base + "self_attn.q_norm.weight", ghostane::WemmGgufTensorMapping::Transform::kPlusOneSubtract);
      transforms_ok = transforms_ok && transform_is(base + "self_attn.k_norm.weight", ghostane::WemmGgufTensorMapping::Transform::kPlusOneSubtract);
    } else {
      transforms_ok = transforms_ok && transform_is(base + "linear_attn.A_log", ghostane::WemmGgufTensorMapping::Transform::kNegExpALogToLog);
      transforms_ok = transforms_ok && transform_is(base + "linear_attn.norm.weight", ghostane::WemmGgufTensorMapping::Transform::kNone);
    }
  }
  transforms_ok = transforms_ok && transform_is("model.language_model.norm.weight", ghostane::WemmGgufTensorMapping::Transform::kPlusOneSubtract);
  check(transforms_ok, "only zero-centered RMSNorm weights use +1 subtraction; gated ssm_norm stays direct; ssm_a uses log(-v)");
  check(ghostane::wemm_gguf_find_by_canonical("model.visual.blocks.0.weight") == nullptr &&
            ghostane::wemm_gguf_find_by_gguf("blk.0.attn_k.weight") == nullptr,
        "non-text and off-pattern tensor names are not mapped");
}

void test_logical_decoding() {
  std::printf("\n[WemmWeightSource GGUF logical decoding + per-tensor transforms]\n");
  // 1) F32 norm +1 -> logical zero-centered weight.
  {
    std::vector<float> stored(1024);
    for (int i = 0; i < 1024; ++i) stored[i] = 1.0f + (static_cast<float>(i % 17) - 8.0f) * 0.125f;
    auto fx = make_single_tensor_fixture("blk.0.attn_norm.weight", {1024}, 0, f32_payload(stored));
    std::vector<float> got;
    std::string error;
    check(fx->source->to_float32("model.language_model.layers.0.input_layernorm.weight", &got, &error),
          "F32 attn_norm decoded through logical canonical name: " + error);
    bool exact = got.size() == 1024;
    for (int i = 0; exact && i < 1024; ++i) exact = got[i] == stored[i] - 1.0f;
    check(exact, "RMSNorm +1 source offset subtracted exactly in FP32");
    std::string dtype;
    std::vector<std::int64_t> shape;
    check(fx->source->describe("model.language_model.layers.0.input_layernorm.weight", &dtype, &shape, &error) &&
              dtype == "F32" && shape == std::vector<std::int64_t>({1024}),
          "describe reports canonical 1-D shape and source dtype");
    check(fx->source->source_dtype() == "f32-gguf", "all-F32 synthetic tensor classifies as f32-gguf: " + fx->source->source_dtype());
    std::error_code ec;
    fs::remove_all(fx->dir, ec);
  }
  // 2) ssm_norm direct (no +1).
  {
    std::vector<float> stored(128);
    for (int i = 0; i < 128; ++i) stored[i] = 1.0f + static_cast<float>(i) * 0.001f;
    auto fx = make_single_tensor_fixture("blk.4.ssm_norm.weight", {128}, 0, f32_payload(stored));
    std::vector<float> got;
    std::string error;
    check(fx->source->to_float32("model.language_model.layers.4.linear_attn.norm.weight", &got, &error) &&
              got == stored,
          "Qwen3_5RMSNormGated ssm_norm.weight is read directly without subtracting one");
    std::error_code ec;
    fs::remove_all(fx->dir, ec);
  }
  // 3) ssm_a = -exp(A_log) -> logical A_log = log(-v).
  {
    std::vector<float> a_log = {0.2578125f, -2.03125f, -2.609375f, 1.5f};
    std::vector<float> stored(16);
    for (int i = 0; i < 16; ++i) stored[i] = -std::exp(a_log[static_cast<std::size_t>(i % 4)]);
    auto fx = make_single_tensor_fixture("blk.6.ssm_a", {16}, 0, f32_payload(stored));
    std::vector<float> got;
    std::string error;
    check(fx->source->to_float32("model.language_model.layers.6.linear_attn.A_log", &got, &error), "ssm_a decoded: " + error);
    bool close = got.size() == 16;
    for (int i = 0; close && i < 16; ++i) close = std::fabs(got[i] - a_log[static_cast<std::size_t>(i % 4)]) < 1e-5f;
    check(close, "ssm_a -exp(A_log) inverted to A_log within FP32 exp/log rounding");
    std::error_code ec;
    fs::remove_all(fx->dir, ec);
  }
  // 4) Non-negative ssm_a rejected with diagnostic.
  {
    std::vector<float> stored(16, 1.0f);
    auto fx = make_single_tensor_fixture("blk.1.ssm_a", {16}, 0, f32_payload(stored));
    std::vector<float> got;
    std::string error;
    check(!fx->source->to_float32("model.language_model.layers.1.linear_attn.A_log", &got, &error) &&
              has(error, "ssm_a") && has(error, "negative"),
          "non-negative ssm_a rejected as invalid llama.cpp qwen35 -exp(A_log) transform: " + error);
    std::error_code ec;
    fs::remove_all(fx->dir, ec);
  }
  // 5) F16 and BF16 high-precision 2-D decode.
  for (int mode = 0; mode < 2; ++mode) {
    std::vector<float> values(1024 * 16);
    for (std::size_t i = 0; i < values.size(); ++i) values[i] = static_cast<float>(static_cast<int>(i % 31) - 15) * (mode == 0 ? 0.125f : 0.25f);
    auto fx = make_single_tensor_fixture("blk.0.ssm_beta.weight", {1024, 16}, mode == 0 ? 1 : 30,
                                         mode == 0 ? f16_payload(values) : bf16_payload(values));
    std::vector<float> got;
    std::string error;
    const bool ok = fx->source->to_float32("model.language_model.layers.0.linear_attn.in_proj_b.weight", &got, &error);
    check(ok && got.size() == values.size() && got == values,
          std::string(mode == 0 ? "F16" : "BF16") + " 2-D tensor decoded exactly and reversed GGUF dims treated row-major: " + error);
    const std::string want_dtype = mode == 0 ? "f16-gguf" : "bf16-gguf";
    check(fx->source->source_dtype() == want_dtype, std::string(mode == 0 ? "F16" : "BF16") + " classification = " + want_dtype + ", got " + fx->source->source_dtype());
    std::error_code ec;
    fs::remove_all(fx->dir, ec);
  }
  // 6) Q8_0 synthetic blocks decode exact.
  {
    const int cols = 1024, rows = 16;
    const int blocks_per_row = cols / 32;
    std::vector<std::uint8_t> payload;
    std::vector<float> expected(static_cast<std::size_t>(rows) * cols);
    for (int r = 0; r < rows; ++r) {
      for (int b = 0; b < blocks_per_row; ++b) {
        const float d = 0.5f * static_cast<float>((r % 3) + 1);
        const std::uint16_t dbits = f32_to_f16(d);
        payload.push_back(static_cast<std::uint8_t>(dbits & 0xff));
        payload.push_back(static_cast<std::uint8_t>(dbits >> 8));
        for (int j = 0; j < 32; ++j) {
          const int q = ((r * 7 + b * 3 + j) % 17) - 8;
          payload.push_back(static_cast<std::uint8_t>(static_cast<std::int8_t>(q)));
          expected[static_cast<std::size_t>(r) * cols + b * 32 + j] = d * static_cast<float>(q);
        }
      }
    }
    auto fx = make_single_tensor_fixture("blk.0.ssm_beta.weight", {1024, 16}, 8, payload);
    std::vector<float> got;
    std::string error;
    check(fx->source->to_float32("model.language_model.layers.0.linear_attn.in_proj_b.weight", &got, &error) &&
              got == expected,
          "Q8_0 blocks decoded through gguf::q8_0_dequantize row-major canonical shape: " + error);
    check(fx->source->source_dtype() == "q8_0-gguf", "Q8_0 classification = q8_0-gguf, got " + fx->source->source_dtype());
    std::vector<float> row;
    check(fx->source->row_to_float32("model.language_model.layers.0.linear_attn.in_proj_b.weight", 0, &row, &error) &&
              row.size() == static_cast<std::size_t>(cols) &&
              std::equal(row.begin(), row.end(), expected.begin()),
          "row_to_float32 decodes only the requested Q8_0 canonical row");
    std::error_code ec;
    fs::remove_all(fx->dir, ec);
  }
  // 7) K-quant golden blocks through logical source for each supported type.
  struct KCase { std::uint32_t type; const char *hex0; const char *hex1; const float *exp0; const float *exp1; const char *dtype; };
  const KCase kcases[] = {
      {10, t16b_golden::kQ2_KBlock0Hex, t16b_golden::kQ2_KBlock1Hex, t16b_golden::kQ2_KExpected0, t16b_golden::kQ2_KExpected1, "q2_k-gguf"},
      {11, t16b_golden::kQ3_KBlock0Hex, t16b_golden::kQ3_KBlock1Hex, t16b_golden::kQ3_KExpected0, t16b_golden::kQ3_KExpected1, "q3_k-gguf"},
      {12, t16b_golden::kQ4_KBlock0Hex, t16b_golden::kQ4_KBlock1Hex, t16b_golden::kQ4_KExpected0, t16b_golden::kQ4_KExpected1, "q4_k-gguf"},
      {13, t16b_golden::kQ5_KBlock0Hex, t16b_golden::kQ5_KBlock1Hex, t16b_golden::kQ5_KExpected0, t16b_golden::kQ5_KExpected1, "q5_k-gguf"},
      {14, t16b_golden::kQ6_KBlock0Hex, t16b_golden::kQ6_KBlock1Hex, t16b_golden::kQ6_KExpected0, t16b_golden::kQ6_KExpected1, "q6_k-gguf"},
  };
  const std::uint64_t kBlockBytes[] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 84, 110, 144, 176, 210};
  for (const KCase &kc : kcases) {
    // blk.0.ffn_down.weight: canonical [1024, 3584] -> GGUF [3584, 1024], 14336 blocks.
    const std::uint64_t block_bytes = kBlockBytes[kc.type];
    const std::vector<std::uint8_t> b0 = hex_bytes(kc.hex0);
    const std::vector<std::uint8_t> b1 = hex_bytes(kc.hex1);
    const std::uint64_t total_blocks = 14336;
    std::vector<std::uint8_t> payload;
    payload.reserve(total_blocks * block_bytes);
    payload.insert(payload.end(), b0.begin(), b0.end());
    payload.insert(payload.end(), b1.begin(), b1.end());
    payload.resize(total_blocks * block_bytes, 0);
    auto fx = make_single_tensor_fixture("blk.0.ffn_down.weight", {3584, 1024}, kc.type, std::move(payload));
    std::vector<float> got;
    std::string error;
    const bool ok = fx->source->to_float32("model.language_model.layers.0.mlp.down_proj.weight", &got, &error);
    bool first_ok = ok && got.size() == 1024ull * 3584;
    for (int i = 0; first_ok && i < 256; ++i) first_ok = got[static_cast<std::size_t>(i)] == kc.exp0[i] && got[static_cast<std::size_t>(256 + i)] == kc.exp1[i];
    bool tail_ok = ok;
    for (std::size_t i = 512; tail_ok && i < got.size(); ++i) tail_ok = got[i] == 0.0f;
    check(first_ok, std::string(kc.dtype) + " golden first two super-blocks decoded exactly through logical MLP down projection: " + error);
    check(tail_ok, std::string(kc.dtype) + " remaining zero-scaled super-blocks decode to zero across full matrix");
    check(fx->source->source_dtype() == kc.dtype, std::string(kc.dtype) + " classification matches, got " + fx->source->source_dtype());
    std::error_code ec;
    fs::remove_all(fx->dir, ec);
  }
  // 8) quantized auxiliary tensor rejected.
  {
    std::vector<std::uint8_t> payload(128 * 34, 0);
    auto fx = make_single_tensor_fixture("blk.0.ssm_norm.weight", {128}, 8, payload);
    std::vector<float> got;
    std::string error;
    check(!fx->source->to_float32("model.language_model.layers.0.linear_attn.norm.weight", &got, &error) &&
              has(error, "ssm_norm.weight") && has(error, "high precision"),
          "quantized auxiliary/norm tensor rejected with tensor name and high-precision requirement: " + error);
    std::error_code ec;
    fs::remove_all(fx->dir, ec);
  }
  // 8b) T53a: shared-decoder IQ4_NL/IQ4_XS are not accepted for WeMM text-pack
  // tensors. Auxiliary norms must fail inventory validation as non-high-precision
  // (not merely later in raw decoding), and 2-D weights must name unsupported type.
  {
    std::vector<std::uint8_t> payload(128 / 32 * 18, 0);  // 4 IQ4_NL blocks
    auto fx = make_single_tensor_fixture("blk.0.ssm_norm.weight", {128}, 20, payload);
    std::vector<float> got;
    std::string error;
    check(!fx->source->to_float32("model.language_model.layers.0.linear_attn.norm.weight", &got, &error) &&
              has(error, "ssm_norm.weight") && has(error, "IQ4_NL") && has(error, "high precision"),
          "IQ4_NL auxiliary/norm tensor rejected as non-high-precision naming tensor and type: " + error);
    std::error_code ec;
    fs::remove_all(fx->dir, ec);
  }
  {
    std::vector<std::uint8_t> payload(1024 / 256 * 136, 0);  // 4 IQ4_XS super-blocks
    auto fx = make_single_tensor_fixture("blk.0.attn_norm.weight", {1024}, 23, payload);
    std::vector<float> got;
    std::string error;
    check(!fx->source->to_float32("model.language_model.layers.0.input_layernorm.weight", &got, &error) &&
              has(error, "attn_norm.weight") && has(error, "IQ4_XS") && has(error, "high precision"),
          "IQ4_XS auxiliary/norm tensor rejected as non-high-precision naming tensor and type: " + error);
    std::error_code ec;
    fs::remove_all(fx->dir, ec);
  }
  {
    std::vector<std::uint8_t> payload(1024 * 16 / 32 * 18, 0);
    auto fx = make_single_tensor_fixture("blk.0.ssm_beta.weight", {1024, 16}, 20, payload);
    std::vector<float> got;
    std::string error;
    check(!fx->source->to_float32("model.language_model.layers.0.linear_attn.in_proj_b.weight", &got, &error) &&
              has(error, "ssm_beta.weight") && has(error, "IQ4_NL") && has(error, "unsupported type"),
          "IQ4_NL 2-D weight rejected by WeMM importer naming tensor and unsupported type: " + error);
    std::error_code ec;
    fs::remove_all(fx->dir, ec);
  }
  // 9) wrong shape/missing tensor rejected.
  {
    std::vector<std::uint8_t> payload(1024 * 4, 0);
    auto fx = make_single_tensor_fixture("blk.0.attn_norm.weight", {512}, 0, payload);
    std::vector<float> got;
    std::string error;
    check(!fx->source->to_float32("model.language_model.layers.0.input_layernorm.weight", &got, &error) &&
              has(error, "blk.0.attn_norm.weight") && has(error, "expected") && has(error, "1024"),
          "shape mismatch rejected naming tensor, expected and actual: " + error);
    check(!fx->source->to_float32("model.language_model.layers.1.input_layernorm.weight", &got, &error) &&
              has(error, "blk.1.attn_norm.weight") && has(error, "missing"),
          "missing mapped tensor rejected naming GGUF tensor: " + error);
    std::error_code ec;
    fs::remove_all(fx->dir, ec);
  }
}

void test_inventory_and_source_dtype() {
  std::printf("\n[GGUF text-pack inventory validation + mixed source_dtype]\n");
  // Metadata-only GGUF (tensor_count=0): read_model succeeds, inventory rejects missing tensors.
  {
    const std::string dir = make_temp_dir();
    const std::string path = dir + "/empty.gguf";
    write_gguf(path, valid_metadata(), {});
    MappedModel model;
    std::string error;
    const bool opened = ghostane::gguf::read_model(path, &model, &error);
    check(opened, "metadata-only synthetic GGUF opens read-only: " + error);
    if (opened) {
      ghostane::WemmConfig cfg;
      check(ghostane::wemm_gguf_parse_config(model.metadata(), &cfg, &error), "config parsed from metadata-only GGUF: " + error);
      auto source = ghostane::WemmWeightSource::open_gguf(model, &error);
      check(source != nullptr && !source->validate_gguf_inventory(cfg, &error) && has(error, "missing") &&
                has(error, "token_embd.weight"),
            "inventory rejects missing text-trunk tensors naming token_embd.weight: " + error);
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
  // Media/non-text tensor present: rejected naming it before completeness checks.
  {
    const std::string dir = make_temp_dir();
    const std::string path = dir + "/media.gguf";
    TensorSpec visual;
    visual.name = "model.visual.blocks.0.attn.qkv.weight";
    visual.dims = {16, 16};
    visual.type = 30;
    visual.payload.assign(16 * 16 * 2, 0);
    write_gguf(path, valid_metadata(), {visual});
    MappedModel model;
    std::string error;
    const bool opened = ghostane::gguf::read_model(path, &model, &error);
    check(opened, "synthetic media GGUF opens: " + error);
    if (opened) {
      ghostane::WemmConfig cfg;
      ghostane::wemm_gguf_parse_config(model.metadata(), &cfg, &error);
      auto source = ghostane::WemmWeightSource::open_gguf(model, &error);
      check(source != nullptr && !source->validate_gguf_inventory(cfg, &error) &&
                has(error, "model.visual.blocks.0.attn.qkv.weight") && has(error, "non-text"),
            "vision/media tensor rejected as non-text outside T26 language pack scope: " + error);
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
  // Mixed source dtype classification from tensor type counts on partial synthetic
  // models (MappedModel validates the supported type set; classification is over all tensors).
  {
    TensorSpec ffn;
    ffn.name = "blk.0.ffn_gate.weight";
    ffn.dims = {1024, 3584};
    ffn.type = 14;  // Q6_K
    const std::size_t blocks = (1024ull * 3584ull) / 256ull;
    ffn.payload.assign(blocks * 210ull, 0);
    TensorSpec embed;
    embed.name = "token_embd.weight";
    embed.dims = {1024, 248078};
    embed.type = 30;  // BF16
    embed.payload.assign(1024ull * 248078ull * 2ull, 0);
    TensorSpec norm;
    norm.name = "output_norm.weight";
    norm.dims = {1024};
    norm.type = 0;
    norm.payload.assign(1024 * 4, 0);
    const std::string dir = make_temp_dir();
    const std::string path = dir + "/mixed.gguf";
    write_gguf(path, {}, {ffn, embed, norm});
    MappedModel model;
    std::string error;
    const bool opened = ghostane::gguf::read_model(path, &model, &error);
    check(opened, "mixed Q6_K + BF16 + F32 synthetic model opens: " + error);
    if (opened) {
      check(ghostane::wemm_gguf_source_dtype(model) == "q6_k-gguf",
            "mixed source_dtype summarises quantized tensor types as q6_k-gguf (embedding stays BF16), got " +
                ghostane::wemm_gguf_source_dtype(model));
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
  {
    TensorSpec a;
    a.name = "blk.0.ffn_gate.weight";
    a.dims = {1024, 3584};
    a.type = 12;  // Q4_K
    a.payload.assign(((1024ull * 3584ull) / 256ull) * 144ull, 0);
    TensorSpec b;
    b.name = "blk.1.ffn_gate.weight";
    b.dims = {1024, 3584};
    b.type = 14;  // Q6_K
    b.payload.assign(((1024ull * 3584ull) / 256ull) * 210ull, 0);
    const std::string dir = make_temp_dir();
    const std::string path = dir + "/mixedk.gguf";
    write_gguf(path, {}, {a, b});
    MappedModel model;
    std::string error;
    if (ghostane::gguf::read_model(path, &model, &error)) {
      check(ghostane::wemm_gguf_source_dtype(model) == "q4_k+q6_k-gguf",
            "mixed K layout reports actual composition q4_k+q6_k-gguf, got " + ghostane::wemm_gguf_source_dtype(model));
    } else {
      check(false, "mixed K synthetic model opens: " + error);
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
}

void test_index_signature_isolation() {
  std::printf("\n[WeMM GGUF source_dtype IndexSignature isolation across 5 bf16_prefix dimensions]\n");
  ghostane::ModelMetadata base;
  base.model = "wemm-embedding-omni-0.9b";
  base.default_dimensions = 1024;
  base.mrl_dimensions = {64, 128, 256, 512, 1024};
  base.normalization = "bf16_prefix";
  base.profile = "ane-fp16+cpu-fp32";
  base.effective_profile = "ane-fp16+cpu-fp32";
  base.compute_units = "privateANE+CPU";
  base.weight_source_sha256 = "same-source-sha-for-isolation-test";
  base.source_dtype = "bf16-safetensors";
  const std::string legacy = ghostane::index_signature_preimage(base, 1024);
  check(!has(legacy, "|source_dtype="), "default BF16 safetensors keeps the legacy preimage without source_dtype");
  ghostane::ModelMetadata bf16_gguf = base;
  bf16_gguf.source_dtype = "bf16-gguf";
  ghostane::ModelMetadata q6 = base;
  q6.source_dtype = "q6_k-gguf";
  ghostane::ModelMetadata q4mix = base;
  q4mix.source_dtype = "q4_k+q6_k-gguf";
  const std::string bf16_pre = ghostane::index_signature_preimage(bf16_gguf, 1024);
  check(bf16_pre == legacy + "|source_dtype=bf16-gguf", "BF16 GGUF preimage appends |source_dtype=bf16-gguf");
  check(q6.source_dtype == "q6_k-gguf" && has(ghostane::index_signature_preimage(q6, 1024), "|source_dtype=q6_k-gguf"),
        "Q6_K GGUF preimage appends |source_dtype=q6_k-gguf");
  bool all_differ = true;
  for (std::size_t dim : base.mrl_dimensions) {
    const std::string s_base = ghostane::compute_index_signature(base, dim);
    const std::string s_bf16 = ghostane::compute_index_signature(bf16_gguf, dim);
    const std::string s_q6 = ghostane::compute_index_signature(q6, dim);
    const std::string s_mix = ghostane::compute_index_signature(q4mix, dim);
    all_differ = all_differ && s_base != s_bf16 && s_q6 != s_bf16 && s_q6 != s_base && s_mix != s_q6 &&
                 s_q6.size() == 64 && ghostane::index_signature_preimage(q6, dim).size() ==
                     legacy.size() - std::string("1024").size() + std::to_string(dim).size() +
                         std::string("|source_dtype=q6_k-gguf").size();
  }
  check(all_differ, "all 5 MRL dimensions (64/128/256/512/1024) isolate BF16 safetensors / BF16 GGUF / Q6_K GGUF / mixed K");
  ghostane::ModelMetadata q6_fp16 = q6;
  q6_fp16.requested_quant = "fp16";
  check(ghostane::index_signature_preimage(q6_fp16, 1024) ==
            ghostane::index_signature_preimage(q6, 1024) + "|requested_quant=fp16",
        "explicit fp16 adds requested_quant after GGUF source_dtype");
}

void test_tokenizer_from_metadata() {
  std::printf("\n[WeMM tokenizer from GGUF tokenizer.ggml.* metadata]\n");
  // Tiny synthetic BPE: printable ASCII bytes map to direct chars; vocab has
  // 'a','b','ab' + specials; merges "a b" => 1 token; specials are added tokens.
  std::vector<std::string> tokens = {
      "a", "b", "u", "ab", " ", "Ċ", "{", "}", "|", "i", "m", "s", "t", "r", "e", "n", "d", "<", ">",
      "<|im_start|>", "<|im_end|>", "<embedding>"};
  std::vector<std::int64_t> types(tokens.size(), 1);
  types[19] = 3; types[20] = 3; types[21] = 3;
  std::vector<std::string> merges = {"a b"};
  auto kvs = std::vector<Kv>{
      k_string("tokenizer.ggml.model", "gpt2"),
      k_string("tokenizer.ggml.pre", "qwen35"),
      k_bool("tokenizer.ggml.normalizer.nfc", true),
      k_strings("tokenizer.ggml.tokens", tokens),
      k_ints("tokenizer.ggml.token_type", types),
      k_strings("tokenizer.ggml.merges", merges),
      k_int("tokenizer.ggml.eos_token_id", 21),
  };
  const std::string dir = make_temp_dir();
  const std::string path = dir + "/tok.gguf";
  write_gguf(path, kvs, {});
  std::string meta_error;
  auto metadata = ghostane::gguf::read_metadata(path, &meta_error);
  check(metadata.has_value(), "synthetic tokenizer metadata GGUF reads: " + meta_error);
  if (metadata) {
    ghostane::WemmTokenizer tokenizer;
    std::string error;
    const bool built = ghostane::WemmTokenizer::from_gguf_metadata(*metadata, &tokenizer, &error);
    check(built, "tokenizer built from GGUF metadata: " + error);
    check(tokenizer.embedding_token_id() == 21 && tokenizer.vocab_size() == 22,
          "embedding token id and vocab size derived from tokenizer metadata");
    std::vector<int> ids;
    const bool prompt_ok = tokenizer.encode_prompt("ab", &ids, &error);
    check(prompt_ok && ids == std::vector<int>({19, 2, 11, 14, 13, 5, 3, 20, 21}),
          "prompt template uses added special tokens and BPE merge 'a b' -> id 3, trailing <embedding>");
    // Added-token longest match: '<embedding>' must stay one token, not BPE of '<' etc.
    ids.clear();
    check(tokenizer.encode_rendered_prompt("a<embedding>b", &ids, &error) && ids == std::vector<int>({0, 21, 1, 21}),
          "longest added-token match recognizes <embedding> and appends trailing marker");
  }
  // Rejections.
  auto bad_tokenizer = [&](const std::string &label, std::function<void(std::vector<Kv> &)> mutate,
                           const std::vector<std::string> &needles) {
    std::vector<Kv> bad = kvs;
    mutate(bad);
    const std::string d = make_temp_dir();
    const std::string p = d + "/bad.gguf";
    write_gguf(p, bad, {});
    std::string e;
    auto md = ghostane::gguf::read_metadata(p, &e);
    bool matched = md.has_value();
    std::string err;
    ghostane::WemmTokenizer tok;
    if (matched) matched = !ghostane::WemmTokenizer::from_gguf_metadata(*md, &tok, &err);
    for (const std::string &n : needles) matched = matched && has(err, n);
    check(matched, label + ": " + err);
    std::error_code ec;
    fs::remove_all(d, ec);
  };
  bad_tokenizer("unknown tokenizer.ggml.pre rejected", [](std::vector<Kv> &k) {
    mutate_kv(&k, "tokenizer.ggml.pre", [](Kv *v) { v->string = "llama3"; });
  }, {"tokenizer.ggml.pre", "qwen35"});
  bad_tokenizer("unsupported tokenizer model rejected", [](std::vector<Kv> &k) {
    mutate_kv(&k, "tokenizer.ggml.model", [](Kv *v) { v->string = "llama"; });
  }, {"tokenizer.ggml.model", "gpt2"});
  bad_tokenizer("missing <embedding> token rejected", [](std::vector<Kv> &k) {
    mutate_kv(&k, "tokenizer.ggml.tokens", [](Kv *v) { v->strings[21] = "<other>"; });
  }, {"<embedding>"});
  bad_tokenizer("token_type size mismatch rejected", [](std::vector<Kv> &k) {
    mutate_kv(&k, "tokenizer.ggml.token_type", [](Kv *v) { v->integers.pop_back(); });
  }, {"token_type", "tokens"});
  bad_tokenizer("malformed merge rejected", [](std::vector<Kv> &k) {
    mutate_kv(&k, "tokenizer.ggml.merges", [](Kv *v) { v->strings[0] = "ab"; });
  }, {"merges", "space"});
  bad_tokenizer("eos/embedding disagreement rejected", [](std::vector<Kv> &k) {
    mutate_kv(&k, "tokenizer.ggml.eos_token_id", [](Kv *v) { v->integer = 20; });
  }, {"eos_token_id", "embedding"});
  std::error_code ec;
  fs::remove_all(dir, ec);
}

void probe_official_gguf(const std::string &path) {
  std::printf("\n[Optional read-only probe: %s]\n", path.c_str());
  std::string error;
  const bool valid = ghostane::validate_wemm_gguf_file(path, &error);
  check(valid, "validate_wemm_gguf_file accepts the official WeMM GGUF text pack: " + error);
  if (!valid) return;
  ghostane::WemmConfig cfg;
  check(ghostane::wemm_gguf_load_config(path, &cfg, &error),
        "wemm_gguf_load_config succeeds for the official pack: " + error);
  MappedModel model;
  if (!ghostane::gguf::read_model(path, &model, &error)) {
    check(false, "read_model official pack: " + error);
    return;
  }
  auto source = ghostane::WemmWeightSource::open_gguf(model, &error);
  std::string expected_dtype = "q6_k-gguf";
  if (path.find("BF16") != std::string::npos) expected_dtype = "bf16-gguf";
  else if (path.find("F16") != std::string::npos) expected_dtype = "f16-gguf";
  else if (path.find("Q8_0") != std::string::npos) expected_dtype = "q8_0-gguf";
  else if (path.find("Q5_K") != std::string::npos) expected_dtype = "q5_k+q6_k-gguf";
  else if (path.find("Q4_K") != std::string::npos && path.find("Q6_K") == std::string::npos) expected_dtype = "q4_k+q6_k-gguf";
  else if (path.find("Q3_K") != std::string::npos) expected_dtype = "q3_k+q4_k+q5_k+q6_k-gguf";
  else if (path.find("Q2_K") != std::string::npos) expected_dtype = "q2_k+q3_k+q4_k+q6_k-gguf";
  check(source != nullptr && source->source_dtype() == expected_dtype,
        "official pack classifies as " + expected_dtype + ", got " + (source ? source->source_dtype() : error));
  check(source != nullptr && source->validate_gguf_inventory(cfg, &error),
        "official pack validates exact 320-tensor text-trunk inventory: " + error);
  if (source != nullptr) {
    std::vector<float> norm, gdn_norm, a_log, embed_row;
    check(source->to_float32("model.language_model.norm.weight", &norm, &error) && norm.size() == 1024 &&
              std::fabs(norm[0] + 0.77734375f) < 1e-6f,
          "official output_norm +1 transformed back to canonical -0.77734375 first weight");
    check(source->to_float32("model.language_model.layers.0.linear_attn.norm.weight", &gdn_norm, &error) &&
              gdn_norm.size() == 128 && std::fabs(gdn_norm[0] - 0.96484375f) < 1e-6f,
          "official ssm_norm remains direct 0.96484375 first weight");
    check(source->to_float32("model.language_model.layers.0.linear_attn.A_log", &a_log, &error) &&
              a_log.size() == 16 && std::fabs(a_log[0] - 0.2578125f) < 1e-5f,
          "official ssm_a -exp(A_log) inverted to canonical 0.2578125 first value");
    check(source->row_to_float32("model.language_model.embed_tokens.weight", 0, &embed_row, &error) &&
              embed_row.size() == 1024,
          "official BF16 token embedding row 0 decoded through read-only mmap");
    const Json details = ghostane::wemm_gguf_manifest_details(model);
    check(details.find("source_dtype") != nullptr && details.find("tensor_type_counts") != nullptr &&
              details.find("tensors") != nullptr,
          "manifest details expose source_dtype, tensor_type_counts and per-tensor mapping");
  }
}

}  // namespace

int main() {
  test_config_parse();
  test_tensor_mapping();
  test_logical_decoding();
  test_inventory_and_source_dtype();
  test_index_signature_isolation();
  test_tokenizer_from_metadata();
  if (const char *probe = std::getenv("GHOSTANE_T26_PROBE_GGUF"); probe != nullptr && *probe != '\0') {
    probe_official_gguf(probe);
  }
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
