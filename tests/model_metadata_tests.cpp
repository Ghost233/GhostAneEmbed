// Unit tests for model metadata, source fingerprints and index signatures (T06).
// Expected SHA-256 values in this file were computed independently with Python
// hashlib from the literal preimages recorded in the assertions.

#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "embedding_http.h"
#include "json.h"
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

bool has(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}

const std::vector<std::pair<std::string, std::string>> kFixtureComponents = {
    {"EmbeddingGemma2Text.mlpackage/Manifest.json",
     "d1e7de8b974456250e398a86cdb62b9c2bfc6fd41bc63da63c311a3a386d1dc3"},
    {"EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/model.mlmodel",
     "2f6f3333c9c6e6ac6d5fc15c7c8cb0c866c463cf34ad75b1cf0fd44355d6d430"},
    {"EmbeddingGemma2Text.mlpackage/Data/com.apple.CoreML/weights/weight.bin",
     "44cdb8da93ec8c128e4a00972179a9551773a3c14b7db06374fa79deca01583d"},
    {"embeddings.bf16", "56ebbdbfd706c827f3fae1d97aa39135c7ddc0f1e6d9b12f8565f84bbfbda877"},
    {"tokenizer.json", "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4"},
};

constexpr const char *kFixtureAggregate =
    "e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8";
constexpr const char *kFixturePreimage768 =
    "GhostAneEmbed|index-signature-v1|model=embeddinggemma-2|dimensions=768|normalization=l2|"
    "weight_source_sha256=e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8|"
    "profile=fp16|compute_units=cpuAndNeuralEngine";
constexpr const char *kFixtureSignature768 =
    "0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403";
constexpr const char *kFixtureSignature128 =
    "93a595e10a0ba34e6344c224b94ba49ba4147af820e54d54bee076ebbc04c283";
constexpr const char *kFixtureSignature256 =
    "0f3ccfc4796c80d2cd9bdebb68a8f8d3c1ae8d24ae4d9fa8fa1105c45bcd39fc";
constexpr const char *kFixtureSignature512 =
    "d9e55ece003da4ef35c77ea73645245ded04516d8b77d048898743cf1ba88859";

ghostane::ModelMetadata fixture_metadata() {
  ghostane::ModelMetadata m;
  m.weight_source_files = kFixtureComponents;
  m.weight_source_sha256 = ghostane::compute_weight_source_sha256(kFixtureComponents);
  return m;
}

void test_weight_source_fingerprint() {
  std::printf("\n[weight source fingerprint]\n");
  const std::string aggregate = ghostane::compute_weight_source_sha256(kFixtureComponents);
  check(aggregate == kFixtureAggregate, "weight source aggregate matches independent SHA-256 fixture");
  std::vector<std::pair<std::string, std::string>> reversed(kFixtureComponents.rbegin(), kFixtureComponents.rend());
  check(ghostane::compute_weight_source_sha256(reversed) == aggregate,
        "weight source aggregate is independent of component ordering");
  auto changed = kFixtureComponents;
  changed[3].second = "0000000000000000000000000000000000000000000000000000000000000000";
  check(ghostane::compute_weight_source_sha256(changed) != aggregate,
        "changing one weight source component changes the aggregate deterministically");
}

void test_index_signature() {
  std::printf("\n[index signature]\n");
  const ghostane::ModelMetadata metadata = fixture_metadata();
  check(metadata.model == "embeddinggemma-2", "default model id is embeddinggemma-2");
  check(metadata.context_length == 64, "default context length is the 64-token short bucket");
  check(metadata.normalization == "l2", "default normalization is l2");
  check(metadata.default_dimensions == 768, "default output dimensions are 768");
  check((metadata.mrl_dimensions == std::vector<std::size_t>{128, 256, 512, 768}),
        "MRL dimensions are [128, 256, 512, 768] in ascending order");
  check(metadata.profile == "fp16", "default execution profile is fp16");
  check(metadata.compute_units == "cpuAndNeuralEngine", "default compute units are cpuAndNeuralEngine");
  check(ghostane::index_signature_preimage(metadata, 768) == kFixturePreimage768,
        "signature preimage covers model, dimension, normalization, source fingerprint and profile");
  check(ghostane::compute_index_signature(metadata, 768) == kFixtureSignature768,
        "768-dim index signature matches independent SHA-256 fixture");
  check(ghostane::compute_index_signature(metadata, 128) == kFixtureSignature128,
        "128-dim index signature matches independent SHA-256 fixture");
  check(ghostane::compute_index_signature(metadata, 256) == kFixtureSignature256,
        "256-dim index signature matches independent SHA-256 fixture");
  check(ghostane::compute_index_signature(metadata, 512) == kFixtureSignature512,
        "512-dim index signature matches independent SHA-256 fixture");
  check(ghostane::compute_index_signature(metadata, 768) == ghostane::compute_index_signature(metadata, 768),
        "index signature is deterministic for repeated calls");
  for (const std::size_t dim : metadata.mrl_dimensions) {
    const std::string signature = ghostane::compute_index_signature(metadata, dim);
    check(signature.size() == 64, "signature for dimension " + std::to_string(dim) + " is a 64-char SHA-256 hex");
  }
  {
    ghostane::ModelMetadata other = metadata;
    other.model = "other-model";
    check(ghostane::compute_index_signature(other, 768) != kFixtureSignature768,
          "model change changes the index signature");
  }
  check(ghostane::compute_index_signature(metadata, 256) != ghostane::compute_index_signature(metadata, 768),
        "dimension change changes the index signature");
  {
    ghostane::ModelMetadata other = metadata;
    other.normalization = "none";
    check(ghostane::compute_index_signature(other, 768) != kFixtureSignature768,
          "normalization change changes the index signature");
  }
  {
    ghostane::ModelMetadata other = metadata;
    other.weight_source_sha256 = std::string(64, '0');
    check(ghostane::compute_index_signature(other, 768) != kFixtureSignature768,
          "source fingerprint change changes the index signature");
  }
  {
    ghostane::ModelMetadata other = metadata;
    other.profile = "w8a16";
    check(ghostane::compute_index_signature(other, 768) != kFixtureSignature768,
          "execution profile change changes the index signature");
  }
  {
    ghostane::ModelMetadata other = metadata;
    other.compute_units = "cpu";
    check(ghostane::compute_index_signature(other, 768) != kFixtureSignature768,
          "compute-unit change changes the index signature");
  }
}

void test_dimension_validation() {
  std::printf("\n[dimension validation]\n");
  const ghostane::ModelMetadata metadata = fixture_metadata();
  for (const long long valid : {128LL, 256LL, 512LL, 768LL}) {
    std::size_t parsed = 0;
    std::string error;
    check(ghostane::validate_dimensions(metadata, valid, &parsed, &error) && parsed == static_cast<std::size_t>(valid),
          "dimensions=" + std::to_string(valid) + " is accepted");
    check(ghostane::is_supported_dimensions(metadata, static_cast<std::size_t>(valid)),
          "is_supported_dimensions accepts " + std::to_string(valid));
  }
  for (const long long invalid : {0LL, -1LL, -128LL, 64LL, 127LL, 257LL, 384LL, 513LL, 1024LL, 4096LL}) {
    std::size_t parsed = 7;
    std::string error;
    const bool rejected = !ghostane::validate_dimensions(metadata, invalid, &parsed, &error);
    check(rejected && error.find("dimensions") != std::string::npos && parsed == 7,
          "dimensions=" + std::to_string(invalid) + " is rejected with an error naming dimensions");
  }
}

void test_mrl_normalization() {
  std::printf("\n[MRL truncation and re-normalization]\n");
  const std::vector<float> native = {3.0f, 4.0f, 5.0f, 12.0f};
  {
    std::vector<float> out;
    std::string error;
    check(ghostane::normalize_mrl(native, 2, &out, &error) && out.size() == 2,
          "truncating to 2 dimensions returns a 2-dimensional vector");
    if (out.size() == 2) {
      check(std::fabs(out[0] - 0.6f) < 1e-6f && std::fabs(out[1] - 0.8f) < 1e-6f,
            "leading [3, 4] truncates to [3, 4] and re-normalizes to [0.6, 0.8]");
    }
  }
  {
    std::vector<float> out;
    std::string error;
    const double norm_squared = 3.0 * 3.0 + 4.0 * 4.0 + 5.0 * 5.0 + 12.0 * 12.0;
    const double norm = std::sqrt(norm_squared);
    check(ghostane::normalize_mrl(native, 4, &out, &error) && out.size() == 4,
          "native 4 dimensions return a 4-dimensional vector");
    if (out.size() == 4) {
      check(std::fabs(out[0] - 3.0 / norm) < 1e-6 && std::fabs(out[1] - 4.0 / norm) < 1e-6 &&
                std::fabs(out[2] - 5.0 / norm) < 1e-6 && std::fabs(out[3] - 12.0 / norm) < 1e-6,
            "native-dimension output is L2-normalized to unit length");
      const double unit = std::sqrt(out[0] * out[0] + out[1] * out[1] + out[2] * out[2] + out[3] * out[3]);
      check(std::fabs(unit - 1.0) < 1e-6, "normalized norm is 1");
    }
  }
  {
    std::vector<float> out;
    std::string error;
    check(!ghostane::normalize_mrl(native, 0, &out, &error) && has(error, "dimensions"),
          "zero dimensions fails normalization with a dimensions diagnostic");
  }
  {
    std::vector<float> out;
    std::string error;
    check(!ghostane::normalize_mrl(native, 5, &out, &error) && has(error, "dimensions"),
          "dimensions beyond the native vector fail normalization");
  }
  {
    std::vector<float> zero(768, 0.0f);
    std::vector<float> out;
    std::string error;
    check(!ghostane::normalize_mrl(zero, 128, &out, &error) && has(error, "zero"),
          "zero-norm leading slice is rejected instead of emitting NaNs");
  }
  {
    std::vector<float> bad(768, 0.1f);
    bad[3] = std::nanf("");
    std::vector<float> out;
    std::string error;
    check(!ghostane::normalize_mrl(bad, 128, &out, &error) && has(error, "finite"),
          "non-finite leading slice is rejected");
  }
}

const ghostane::json::Value *member(const ghostane::json::Value &root, const char *key) {
  return root.find(key);
}

bool is_string_value(const ghostane::json::Value *value, const std::string &expected) {
  return value != nullptr && value->type == ghostane::json::Value::Type::String && value->string == expected;
}

bool is_int_value(const ghostane::json::Value *value, int64_t expected) {
  return value != nullptr && value->type == ghostane::json::Value::Type::Number && value->number_is_integer &&
         value->integer == expected;
}

void test_metadata_documents() {
  std::printf("\n[model metadata documents]\n");
  const ghostane::ModelMetadata metadata = fixture_metadata();
  const std::string body = ghostane::render_model_metadata_json(metadata);
  std::string error;
  const auto root = ghostane::json::parse(body, &error);
  check(root.has_value(), "metadata document is strict JSON: " + error);
  if (!root.has_value()) return;
  check(is_string_value(member(*root, "object"), "model"), "metadata object is a model");
  check(is_string_value(member(*root, "id"), "embeddinggemma-2"), "metadata id is embeddinggemma-2");
  check(is_string_value(member(*root, "model"), "embeddinggemma-2"), "metadata model is embeddinggemma-2");
  check(is_string_value(member(*root, "owned_by"), "ghostane"), "metadata owned_by is ghostane");
  check(is_int_value(member(*root, "context_length"), 64), "context_length is 64 tokens");
  check(is_int_value(member(*root, "output_dimensions"), 768), "output_dimensions is 768");
  check(is_string_value(member(*root, "normalization"), "l2"), "normalization is l2");
  check(is_string_value(member(*root, "profile"), "fp16"), "profile is fp16");
  check(is_string_value(member(*root, "compute_units"), "cpuAndNeuralEngine"),
        "compute_units is cpuAndNeuralEngine");
  check(is_string_value(member(*root, "function"), "embed_64"), "function is embed_64");
  check(is_int_value(member(*root, "bucket_tokens"), 64), "bucket_tokens is 64");
  {
    const auto *modalities = member(*root, "modalities");
    check(modalities && modalities->type == ghostane::json::Value::Type::Array && modalities->array.size() == 1 &&
              is_string_value(&modalities->array[0], "text"),
          "modalities reports [text]");
  }
  {
    const auto *dims = member(*root, "mrl_dimensions");
    check(dims && dims->type == ghostane::json::Value::Type::Array && dims->array.size() == 4 &&
              is_int_value(&dims->array[0], 128) && is_int_value(&dims->array[1], 256) &&
              is_int_value(&dims->array[2], 512) && is_int_value(&dims->array[3], 768),
          "mrl_dimensions reports [128, 256, 512, 768]");
  }
  check(is_string_value(member(*root, "weight_source_sha256"), kFixtureAggregate),
        "weight_source_sha256 is the aggregate source fingerprint");
  {
    const auto *files = member(*root, "weight_source_files");
    check(files && files->type == ghostane::json::Value::Type::Object && files->object.size() == 5,
          "weight_source_files lists all five read-only source files");
    if (files && files->type == ghostane::json::Value::Type::Object) {
      bool all_match = true;
      for (const auto &entry : kFixtureComponents) {
        const auto *value = files->find(entry.first);
        if (!is_string_value(value, entry.second)) all_match = false;
      }
      check(all_match, "weight_source_files records the exact SHA-256 of each source file");
    }
  }
  check(is_string_value(member(*root, "index_signature"), kFixtureSignature768),
        "index_signature is the deterministic 768-dimension signature");
  check(is_string_value(member(*root, "index_signature_preimage"), kFixturePreimage768),
        "index_signature_preimage exposes the exact signed preimage");
  check(is_string_value(member(*root, "index_signature_algorithm"), "sha256"),
        "index_signature_algorithm is sha256");
  {
    const auto *signatures = member(*root, "index_signatures");
    check(signatures && signatures->type == ghostane::json::Value::Type::Object &&
              signatures->object.size() == 4,
          "index_signatures carries one signature per supported dimension");
    if (signatures && signatures->type == ghostane::json::Value::Type::Object) {
      check(is_string_value(signatures->find("128"), kFixtureSignature128), "index_signatures[128] matches fixture");
      check(is_string_value(signatures->find("256"), kFixtureSignature256), "index_signatures[256] matches fixture");
      check(is_string_value(signatures->find("512"), kFixtureSignature512), "index_signatures[512] matches fixture");
      check(is_string_value(signatures->find("768"), kFixtureSignature768), "index_signatures[768] matches fixture");
    }
  }
  {
    std::string error2;
    const auto list = ghostane::json::parse(ghostane::render_model_list_json(metadata), &error2);
    check(list.has_value(), "/v1/models document is strict JSON: " + error2);
    if (list.has_value()) {
      check(is_string_value(list->find("object"), "list"), "/v1/models object is list");
      const auto *data = list->find("data");
      check(data && data->type == ghostane::json::Value::Type::Array && data->array.size() == 1,
            "/v1/models has one model entry");
      if (data && data->type == ghostane::json::Value::Type::Array && data->array.size() == 1) {
        const auto &entry = data->array[0];
        check(is_string_value(entry.find("id"), "embeddinggemma-2"), "/v1/models data[0].id is embeddinggemma-2");
        check(is_int_value(entry.find("context_length"), 64), "/v1/models data[0].context_length is 64");
        check(is_string_value(entry.find("index_signature"), kFixtureSignature768),
              "/v1/models data[0].index_signature matches /props");
        check(entry.find("index_signatures") != nullptr, "/v1/models data[0] carries per-dimension signatures");
      }
    }
  }
}

class FakeMetadataBackend final : public ghostane::EmbeddingBackend {
 public:
  const std::string &model_name() const override { return metadata_.model; }
  const ghostane::ModelMetadata &metadata() const override { return metadata_; }
  ghostane::EmbedResultKind embed_raw_text(const std::string &, ghostane::EmbeddingVector *,
                                           std::string *) const override {
    return ghostane::EmbedResultKind::kInternalError;
  }
  ghostane::ModelMetadata metadata_ = fixture_metadata();
};

ghostane::HttpResponse metadata_request(const std::string &method, const std::string &target,
                                        const ghostane::EmbeddingBackend *backend,
                                        ghostane::ReadinessState state) {
  ghostane::HttpRequest request;
  request.method = method;
  request.target = target;
  auto response = ghostane::handle_model_metadata_request(request, backend, state);
  return response.value_or(ghostane::HttpResponse{0, "", ""});
}

void test_metadata_handler() {
  std::printf("\n[metadata HTTP handler]\n");
  FakeMetadataBackend backend;
  check(!ghostane::handle_model_metadata_request(
             ghostane::HttpRequest{"GET", "/health", ""}, &backend, ghostane::ReadinessState::kReady)
             .has_value(),
        "unrelated paths are left to other handlers");
  for (const std::string path : {"/props", "/v1/models"}) {
    const auto post = metadata_request("POST", path, &backend, ghostane::ReadinessState::kReady);
    check(post.status == 405 && has(post.body, "method not allowed") && has(post.body, "GET"),
          "POST " + path + " is rejected with 405 and names GET");
    const auto loading = metadata_request("GET", path, &backend, ghostane::ReadinessState::kLoading);
    std::string err;
    auto parsed = ghostane::json::parse(loading.body, &err);
    check(loading.status == 503 && parsed && is_string_value(parsed->find("status"), "loading") &&
              parsed->find("ready") && parsed->find("ready")->type == ghostane::json::Value::Type::Boolean &&
              !parsed->find("ready")->boolean,
          "GET " + path + " while loading returns 503 status=loading ready=false");
    const auto not_loaded = metadata_request("GET", path, nullptr, ghostane::ReadinessState::kNotLoaded);
    parsed = ghostane::json::parse(not_loaded.body, &err);
    check(not_loaded.status == 503 && parsed && is_string_value(parsed->find("status"), "not_loaded"),
          "GET " + path + " with no model loaded returns 503 status=not_loaded");
    const auto missing_backend = metadata_request("GET", path, nullptr, ghostane::ReadinessState::kReady);
    parsed = ghostane::json::parse(missing_backend.body, &err);
    check(missing_backend.status == 503 && parsed && is_string_value(parsed->find("status"), "not_loaded"),
          "GET " + path + " without an embedding backend never reports ready metadata");
    const auto ready = metadata_request("GET", path + "?verbose=1", &backend, ghostane::ReadinessState::kReady);
    check(ready.status == 200, "GET " + path + " ready returns 200 (query string ignored)");
    parsed = ghostane::json::parse(ready.body, &err);
    check(parsed.has_value(), "GET " + path + " ready body is strict JSON: " + err);
    if (parsed.has_value()) {
      if (path == "/props") {
        check(is_string_value(parsed->find("model"), "embeddinggemma-2") &&
                  parsed->find("mrl_dimensions") != nullptr &&
                  is_string_value(parsed->find("index_signature"), kFixtureSignature768),
              "/props ready returns full model capabilities and default index signature");
      } else {
        const auto *data = parsed->find("data");
        check(is_string_value(parsed->find("object"), "list") && data && data->array.size() == 1 &&
                  is_string_value(data->array[0].find("id"), "embeddinggemma-2") &&
                  is_string_value(data->array[0].find("index_signature"), kFixtureSignature768),
              "/v1/models ready wraps the same capability document as a model list");
      }
    }
  }
}

void test_wemm_mrl_metadata() {
  std::printf("\n[WeMM MRL dimensions and per-dimension IndexSignatures]\n");
  // Independent SHA-256 fixture over the pinned read-only WeMM-Embedding-Omni-0.9B
  // source (config.json / model.safetensors / tokenizer.json) and the canonical
  // bf16_prefix MRL preimages for [64, 128, 256, 512, 1024].
  const std::string aggregate =
      "047f7b43bf7face5fafb4e1843cf5cebea9424c4f7e2e2f3767afc51831b4557";
  ghostane::ModelMetadata wemm;
  wemm.model = "wemm-embedding-omni-0.9b";
  wemm.context_length = 64;
  wemm.default_dimensions = 1024;
  wemm.mrl_dimensions = {64, 128, 256, 512, 1024};
  wemm.normalization = "bf16_prefix";
  wemm.weight_source_sha256 = aggregate;
  wemm.profile = "ane-fp16+cpu-fp32";
  wemm.compute_units = "privateANE+CPU";
  wemm.function_name = "wemm_ane_24l_64";
  wemm.bucket_tokens = 64;
  wemm.requested_quant = "original";
  wemm.source_dtype = "bf16-safetensors";
  wemm.effective_profile = "ane-fp16+cpu-fp32";
  const std::pair<std::size_t, const char *> fixtures[] = {
      {64, "6576c169c254d5dcc082ee0962f6247d51867d75a0f849cb75bef2efec648d01"},
      {128, "65074b7eb93ee21ba96b9030571135c1c78187d413de53ed3f79f8f9df2f057e"},
      {256, "c178b36ded29938a3f7c5cda2a884c64956f10cec5548af0c8e8c22c01478fee"},
      {512, "c677ad8e15bf5c692421e80050226796d8876f4121740a460fc8e284291d174e"},
      {1024, "efe0c60bcebf5293c8da80e1d5f29b4a52580ea275249fb5753f70d3bf22b60e"},
  };
  const std::string expected_preimage_1024 =
      "GhostAneEmbed|index-signature-v1|model=wemm-embedding-omni-0.9b|dimensions=1024|"
      "normalization=bf16_prefix|weight_source_sha256=" + aggregate +
      "|profile=ane-fp16+cpu-fp32|compute_units=privateANE+CPU";
  check(ghostane::index_signature_preimage(wemm, 1024) == expected_preimage_1024,
        "WeMM 1024 preimage uses the canonical model id, bf16_prefix, weight source, profile and compute units");
  for (const auto &fixture : fixtures) {
    check(ghostane::compute_index_signature(wemm, fixture.first) == fixture.second,
          "WeMM dimension " + std::to_string(fixture.first) + " signature matches independent SHA-256 fixture");
    check(ghostane::is_supported_dimensions(wemm, fixture.first),
          "WeMM dimension " + std::to_string(fixture.first) + " is supported");
    std::size_t parsed = 0;
    std::string error;
    check(ghostane::validate_dimensions(wemm, static_cast<long long>(fixture.first), &parsed, &error) &&
              parsed == fixture.first,
          "WeMM dimension " + std::to_string(fixture.first) + " passes validate_dimensions");
  }
  for (const long long bad : {0LL, -64LL, 1LL, 32LL, 63LL, 65LL, 127LL, 129LL, 513LL, 768LL, 2048LL, 4096LL}) {
    std::size_t parsed = 7;
    std::string error;
    const bool rejected = !ghostane::validate_dimensions(wemm, bad, &parsed, &error);
    check(rejected && has(error, "dimensions") && has(error, "[64, 128, 256, 512, 1024]") && parsed == 7,
          "WeMM invalid dimension " + std::to_string(bad) + " is rejected naming the supported set");
  }
  ghostane::ModelMetadata fp16 = wemm;
  fp16.requested_quant = "fp16";
  check(ghostane::index_signature_preimage(fp16, 1024) == expected_preimage_1024 + "|requested_quant=fp16",
        "WeMM explicit fp16 appends |requested_quant=fp16 to every dimension preimage");
  check(ghostane::compute_index_signature(fp16, 1024) ==
            "5f752279841453cf37f43f6e929138643015a6ad61b0925218cdda240261790d" &&
            ghostane::compute_index_signature(fp16, 64) ==
                "32d121d5b4a3d8fef2f80760331e23851ab53f106de3e8d862a91acb5ed0c244",
        "WeMM fp16 per-dimension signatures match independent fixtures and differ from original");
  std::string error;
  const auto props = ghostane::json::parse(ghostane::render_model_metadata_json(wemm), &error);
  check(props.has_value(), "WeMM /props document is strict JSON: " + error);
  if (props.has_value()) {
    check(is_int_value(props->find("output_dimensions"), 1024) &&
              is_string_value(props->find("normalization"), "bf16_prefix") &&
              is_string_value(props->find("profile"), "ane-fp16+cpu-fp32") &&
              is_string_value(props->find("compute_units"), "privateANE+CPU"),
          "WeMM /props reports output_dimensions=1024, normalization=bf16_prefix and actual ANE/CPU profile");
    const auto *dims = props->find("mrl_dimensions");
    bool dims_ok = dims && dims->type == ghostane::json::Value::Type::Array && dims->array.size() == 5;
    if (dims_ok) {
      for (std::size_t i = 0; i < 5; ++i) {
        if (!dims->array[i].number_is_integer ||
            dims->array[i].integer != static_cast<int64_t>(fixtures[i].first)) dims_ok = false;
      }
    }
    check(dims_ok, "WeMM /props mrl_dimensions is [64, 128, 256, 512, 1024]");
    check(is_string_value(props->find("index_signature"), fixtures[4].second) &&
              is_string_value(props->find("index_signature_preimage"), expected_preimage_1024),
          "WeMM /props default 1024 index_signature and preimage match independent fixtures");
    const auto *signatures = props->find("index_signatures");
    bool signatures_ok = signatures && signatures->type == ghostane::json::Value::Type::Object &&
                         signatures->object.size() == 5;
    for (const auto &fixture : fixtures) {
      if (!signatures || !is_string_value(signatures->find(std::to_string(fixture.first)), fixture.second)) {
        signatures_ok = false;
      }
    }
    check(signatures_ok, "WeMM /props index_signatures carries independent fixtures for all five dimensions");
  }
  const auto models = ghostane::json::parse(ghostane::render_model_list_json(wemm), &error);
  const auto *data = models ? models->find("data") : nullptr;
  check(models.has_value() && data && data->type == ghostane::json::Value::Type::Array && data->array.size() == 1 &&
            is_int_value(data->array[0].find("output_dimensions"), 1024) &&
            is_string_value(data->array[0].find("normalization"), "bf16_prefix") &&
            is_string_value(data->array[0].find("index_signature"), fixtures[4].second) &&
            data->array[0].find("index_signatures") != nullptr,
        "WeMM /v1/models data[0] exposes the same dimensions, normalization and signatures");
}

void test_t07_bucket_and_truncation_metadata() {
  std::printf("\n[T07: length buckets, context limit and truncation metadata]\n");
  ghostane::ModelMetadata metadata = fixture_metadata();
  metadata.context_length = 128;
  metadata.max_context_length = 8192;
  metadata.allow_truncate = true;
  metadata.length_buckets = {
      {"embed_64", 64, 8, "packed_square"},
      {"embed_128", 128, 8, "packed_square"},
      {"winl8192_b512", 8192, 1, "long_window"},
  };
  const std::string body = ghostane::render_model_metadata_json(metadata);
  std::string error;
  const auto root = ghostane::json::parse(body, &error);
  check(root.has_value(), "T07 metadata JSON parses: " + error);
  if (!root.has_value()) return;
  check(is_int_value(root->find("context_length"), 128), "context_length reports the effective -c limit (128)");
  check(is_int_value(root->find("max_context_length"), 8192), "max_context_length reports the model maximum (8192)");
  check(root->find("allow_truncate") && root->find("allow_truncate")->type == ghostane::json::Value::Type::Boolean &&
            root->find("allow_truncate")->boolean,
        "allow_truncate reports the serving mode flag");
  check(is_string_value(root->find("truncation_policy"), "explicit-truncate-to-context-limit"),
        "truncation_policy reports explicit truncation when --allow-truncate is active");
  const auto *buckets = root->find("length_buckets");
  check(buckets && buckets->type == ghostane::json::Value::Type::Array && buckets->array.size() == 3,
        "length_buckets lists every discovered bucket");
  if (buckets && buckets->type == ghostane::json::Value::Type::Array && buckets->array.size() == 3) {
    const auto &first = buckets->array[0];
    const auto &last = buckets->array[2];
    check(is_string_value(first.find("function"), "embed_64") && is_int_value(first.find("tokens"), 64) &&
              is_int_value(first.find("slots"), 8) && is_string_value(first.find("schedule"), "packed_square"),
          "length_buckets[0] records function/tokens/slots/schedule for embed_64");
    check(is_string_value(last.find("function"), "winl8192_b512") && is_int_value(last.find("tokens"), 8192) &&
              is_int_value(last.find("slots"), 1) && is_string_value(last.find("schedule"), "long_window"),
          "length_buckets[last] records winl8192_b512");
  }
  metadata.allow_truncate = false;
  const auto reject_root = ghostane::json::parse(ghostane::render_model_metadata_json(metadata), &error);
  check(reject_root && reject_root->find("allow_truncate") && !reject_root->find("allow_truncate")->boolean &&
            is_string_value(reject_root->find("truncation_policy"), "reject-overlong"),
        "default truncation_policy is reject-overlong when --allow-truncate is off");
  // The same capability document is carried inside /v1/models.
  const auto list_root = ghostane::json::parse(ghostane::render_model_list_json(metadata), &error);
  const auto *data = list_root ? list_root->find("data") : nullptr;
  check(data && data->type == ghostane::json::Value::Type::Array && data->array.size() == 1 &&
            data->array[0].find("length_buckets") && data->array[0].find("max_context_length") &&
            data->array[0].find("allow_truncate"),
        "/v1/models data[0] carries length_buckets, max_context_length and allow_truncate");
  // WeMM/default metadata without Gemma length buckets stays free of Gemma bucket fields.
  const ghostane::ModelMetadata plain = fixture_metadata();
  const auto plain_root = ghostane::json::parse(ghostane::render_model_metadata_json(plain), &error);
  check(plain_root && plain_root->find("length_buckets") == nullptr,
        "metadata without declared buckets does not emit Gemma bucket fields");
  check(is_int_value(plain_root->find("max_context_length"), 64) &&
            plain_root->find("allow_truncate") && !plain_root->find("allow_truncate")->boolean,
        "default metadata reports max_context_length/allow_truncate without inventing length buckets");
}

void test_wemm_long_context_metadata() {
  std::printf("\n[T24: WeMM context limit and truncation metadata]\n");
  ghostane::ModelMetadata wemm;
  wemm.model = "wemm-embedding-omni-0.9b";
  wemm.context_length = 2048;
  wemm.max_context_length = 32768;
  wemm.default_dimensions = 1024;
  wemm.mrl_dimensions = {64, 128, 256, 512, 1024};
  wemm.normalization = "bf16_prefix";
  wemm.function_name = "wemm_ane_24l_64";
  wemm.bucket_tokens = 64;
  wemm.allow_truncate = true;
  std::string error;
  const auto props = ghostane::json::parse(ghostane::render_model_metadata_json(wemm), &error);
  check(props.has_value(), "WeMM long-context /props is strict JSON: " + error);
  if (!props.has_value()) return;
  check(is_int_value(props->find("context_length"), 2048) &&
            is_int_value(props->find("max_context_length"), 32768) &&
            is_int_value(props->find("bucket_tokens"), 64),
        "WeMM /props reports effective context 2048, real model maximum 32768 and real 64-token chunk kernels");
  check(props->find("allow_truncate") && props->find("allow_truncate")->type == ghostane::json::Value::Type::Boolean &&
            props->find("allow_truncate")->boolean &&
            is_string_value(props->find("truncation_policy"), "explicit-truncate-to-context-limit"),
        "WeMM /props reports allow_truncate=true and explicit-truncate-to-context-limit policy");
  check(props->find("length_buckets") == nullptr,
        "WeMM /props does not invent Gemma length buckets; it reports its real stateful chunk contract");
  wemm.allow_truncate = false;
  wemm.context_length = 32768;
  const auto reject_props = ghostane::json::parse(ghostane::render_model_metadata_json(wemm), &error);
  check(reject_props && is_int_value(reject_props->find("context_length"), 32768) &&
            reject_props->find("allow_truncate") && !reject_props->find("allow_truncate")->boolean &&
            is_string_value(reject_props->find("truncation_policy"), "reject-overlong"),
        "WeMM default /props reports context 32768, allow_truncate=false and reject-overlong policy");
  const auto models = ghostane::json::parse(ghostane::render_model_list_json(wemm), &error);
  const auto *data = models ? models->find("data") : nullptr;
  check(data && data->type == ghostane::json::Value::Type::Array && data->array.size() == 1 &&
            is_int_value(data->array[0].find("context_length"), 32768) &&
            is_int_value(data->array[0].find("max_context_length"), 32768) &&
            data->array[0].find("allow_truncate") && !data->array[0].find("allow_truncate")->boolean,
        "/v1/models data[0] exposes the same WeMM context maximum and truncation policy as /props");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_weight_source_fingerprint();
  test_index_signature();
  test_dimension_validation();
  test_mrl_normalization();
  test_metadata_documents();
  test_metadata_handler();
  test_wemm_mrl_metadata();
  test_t07_bucket_and_truncation_metadata();
  test_wemm_long_context_metadata();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
