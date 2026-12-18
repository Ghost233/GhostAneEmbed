// Unit tests for the /v1/embeddings HTTP contract (T03).
// A fake backend drives request validation and response formatting; real
// Core ML inference and official-reference comparison are covered by
// embedding_blackbox_tests against the live service process.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "embedding_http.h"
#include "json.h"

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

ghostane::ModelMetadata fake_metadata();

class FakeBackend final : public ghostane::EmbeddingBackend {
 public:
  const std::string &model_name() const override { return name; }
  const ghostane::ModelMetadata &metadata() const override { return metadata_; }
  ghostane::EmbedResultKind embed_raw_text(const std::string &text, ghostane::EmbeddingVector *out,
                                           std::string *error) const override {
    ++calls;
    last_text = text;
    *error = error_message;
    if (kind != ghostane::EmbedResultKind::kOk) return kind;
    out->values = values;
    out->token_count = token_count;
    return kind;
  }

  std::string name = "embeddinggemma-2";
  ghostane::ModelMetadata metadata_ = fake_metadata();
  std::vector<float> values = [] {
    std::vector<float> v(768, 0.0f);
    v[0] = -0.6f;
    v[1] = 0.8f;
    return v;
  }();
  std::size_t token_count = 6;
  ghostane::EmbedResultKind kind = ghostane::EmbedResultKind::kOk;
  std::string error_message = "rejected by backend";
  mutable int calls = 0;
  mutable std::string last_text;
};

ghostane::HttpResponse post(const std::string &body, const FakeBackend *backend,
                            ghostane::ReadinessState state = ghostane::ReadinessState::kReady) {
  ghostane::HttpRequest request;
  request.method = "POST";
  request.target = "/v1/embeddings";
  request.body = body;
  auto response = ghostane::handle_embedding_request(request, backend, state);
  return response.value_or(ghostane::HttpResponse{0, "", ""});
}

bool contains(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}

bool parses_with_error(const ghostane::HttpResponse &response, std::string *error) {
  const auto parsed = ghostane::json::parse(response.body, error);
  return parsed.has_value() && parsed->find("error") != nullptr &&
         parsed->find("error")->type == ghostane::json::Value::Type::String;
}

const ghostane::json::Value *data0(const ghostane::json::Value &root) {
  const auto *data = root.find("data");
  if (data == nullptr || data->type != ghostane::json::Value::Type::Array || data->array.empty()) return nullptr;
  return &data->array[0];
}

bool all_finite(const ghostane::json::Value *embedding) {
  if (embedding == nullptr || embedding->type != ghostane::json::Value::Type::Array) return false;
  for (const auto &item : embedding->array) {
    if (item.type != ghostane::json::Value::Type::Number || !std::isfinite(item.number)) return false;
  }
  return true;
}

ghostane::ModelMetadata fake_metadata() {
  ghostane::ModelMetadata metadata;
  metadata.weight_source_sha256 =
      "e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8";
  return metadata;
}

std::string expected_signature(std::size_t dimensions) {
  switch (dimensions) {
    case 128:
      return "93a595e10a0ba34e6344c224b94ba49ba4147af820e54d54bee076ebbc04c283";
    case 256:
      return "0f3ccfc4796c80d2cd9bdebb68a8f8d3c1ae8d24ae4d9fa8fa1105c45bcd39fc";
    case 512:
      return "d9e55ece003da4ef35c77ea73645245ded04516d8b77d048898743cf1ba88859";
    case 768:
      return "0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403";
    default:
      return "";
  }
}

std::vector<double> expected_mrl(const std::vector<float> &raw, std::size_t dimensions) {
  double norm_squared = 0.0;
  for (std::size_t i = 0; i < dimensions; ++i) {
    norm_squared += static_cast<double>(raw[i]) * static_cast<double>(raw[i]);
  }
  const double norm = std::sqrt(norm_squared);
  std::vector<double> out;
  out.reserve(dimensions);
  for (std::size_t i = 0; i < dimensions; ++i) out.push_back(static_cast<double>(raw[i]) / norm);
  return out;
}

std::vector<float> patterned_native_vector() {
  std::vector<float> values(768, 0.0f);
  for (std::size_t i = 0; i < values.size(); ++i) {
    const float magnitude = static_cast<float>(1 + (i % 9)) * 0.125f;
    values[i] = (i % 3 == 0) ? -magnitude : magnitude;
  }
  return values;
}

void test_routing_and_readiness() {
  std::printf("\n[routing and readiness]\n");
  FakeBackend backend;
  ghostane::HttpRequest other;
  other.method = "POST";
  other.target = "/tokenize";
  check(!ghostane::handle_embedding_request(other, &backend, ghostane::ReadinessState::kReady).has_value(),
        "non-embedding paths are left to other handlers");

  ghostane::HttpRequest get;
  get.method = "GET";
  get.target = "/v1/embeddings";
  auto get_response = ghostane::handle_embedding_request(get, &backend, ghostane::ReadinessState::kReady);
  check(get_response.has_value() && get_response->status == 405, "GET /v1/embeddings is 405");

  const auto loading = post(R"({"input":"hello"})", nullptr, ghostane::ReadinessState::kLoading);
  check(loading.status == 503 && contains(loading.body, "loading"), "loading backend returns 503 loading");
  const auto unloaded = post(R"({"input":"hello"})", nullptr, ghostane::ReadinessState::kNotLoaded);
  check(unloaded.status == 503 && contains(unloaded.body, "not loaded"),
        "unloaded backend returns 503 not loaded");
  const auto no_backend_ready = post(R"({"input":"hello"})", nullptr, ghostane::ReadinessState::kReady);
  check(no_backend_ready.status == 503, "missing backend never reports embedding success");
  check(backend.calls == 0, "unready requests never call the backend");
}

void test_success_shape() {
  std::printf("\n[success response shape]\n");
  FakeBackend backend;
  backend.values[0] = -0.125f;
  backend.values[1] = 0.33333334f;
  backend.token_count = 7;
  const auto response = post(R"({"input":"hello world"})", &backend);
  check(response.status == 200, "valid raw input returns 200");
  check(backend.calls == 1 && backend.last_text == "hello world", "backend receives the raw text unchanged");
  std::string error;
  const auto root = ghostane::json::parse(response.body, &error);
  check(root.has_value(), "response is strict JSON: " + error);
  if (!root.has_value()) return;
  const auto *model = root->find("model");
  check(model && model->type == ghostane::json::Value::Type::String && model->string == "embeddinggemma-2",
        "response model defaults to the model id");
  const auto *object = root->find("object");
  check(object && object->string == "list", "response object is 'list'");
  const auto *usage = root->find("usage");
  check(usage && usage->type == ghostane::json::Value::Type::Object, "response has usage object");
  if (usage) {
    const auto *prompt = usage->find("prompt_tokens");
    const auto *total = usage->find("total_tokens");
    check(prompt && prompt->number_is_integer && prompt->integer == 7, "usage.prompt_tokens is the evaluated token count");
    check(total && total->number_is_integer && total->integer == 7, "usage.total_tokens equals prompt_tokens");
  }
  const auto *data = root->find("data");
  check(data && data->type == ghostane::json::Value::Type::Array && data->array.size() == 1,
        "single input returns exactly one data entry");
  const auto *entry = data0(*root);
  check(entry != nullptr, "data[0] exists");
  if (entry == nullptr) return;
  const auto *index = entry->find("index");
  check(index && index->number_is_integer && index->integer == 0, "data[0].index is 0");
  const auto *obj = entry->find("object");
  check(obj && obj->string == "embedding", "data[0].object is 'embedding'");
  check(entry->find("encoding_format") == nullptr, "float response does not add a nonstandard encoding_format field");
  const auto *embedding = entry->find("embedding");
  check(all_finite(embedding) && embedding->array.size() == 768, "embedding has 768 finite numbers");
  const auto *dimensions = root->find("dimensions");
  check(dimensions && dimensions->number_is_integer && dimensions->integer == 768,
        "omitted dimensions defaults to 768 in the response");
  const auto *normalization = root->find("normalization");
  check(normalization && normalization->type == ghostane::json::Value::Type::String &&
            normalization->string == "l2",
        "response reports the l2 normalization protocol");
  const auto *signature = root->find("index_signature");
  check(signature && signature->type == ghostane::json::Value::Type::String &&
            signature->string == expected_signature(768),
        "response carries the 768-dimension index signature");
  if (embedding && embedding->array.size() == 768) {
    const std::vector<double> expected = expected_mrl(backend.values, 768);
    check(std::fabs(embedding->array[0].number - expected[0]) < 1e-7,
          "embedding[0] is the re-normalized leading dimension");
    check(std::fabs(embedding->array[1].number - expected[1]) < 2e-7,
          "embedding[1] round-trips float32 after host normalization");
  }
}

void test_request_options() {
  std::printf("\n[request options]\n");
  FakeBackend backend;
  const auto explicit_ok = post(
      R"({"input":"hi","model":"my-index-model","encoding_format":"float","input_type":"raw"})", &backend);
  check(explicit_ok.status == 200, "explicit model, encoding_format=float and input_type=raw are accepted");
  {
    std::string error;
    const auto root = ghostane::json::parse(explicit_ok.body, &error);
    check(root.has_value() && root->find("model") && root->find("model")->string == "my-index-model",
          "request model is echoed like llama-server");
  }
  const auto nullable = post(R"({"input":"hi","model":null})", &backend);
  check(nullable.status == 400, "model must be a string when present");
  const auto empty_model = post(R"({"input":"hi","model":""})", &backend);
  check(empty_model.status == 400, "empty model is rejected");
  const auto wrong_input_type = post(R"({"input":"hi","input_type":"query"})", &backend);
  check(wrong_input_type.status == 400 && contains(wrong_input_type.body, "raw"),
        "query input_type is explicitly rejected in this build");
}

void test_rejections() {
  std::printf("\n[request rejections]\n");
  FakeBackend backend;
  struct Case {
    std::string body;
    int expected_status;
    const char *needle;
    const char *label;
  };
  const std::vector<Case> cases = {
      {"", 400, "invalid JSON", "empty body"},
      {"{not json", 400, "invalid JSON", "malformed JSON"},
      {"[]", 400, "JSON object", "non-object body"},
      {R"({"model":"x"})", 400, "input", "missing input"},
      {R"({"input":["a","b"]})", 400, "single string", "batch string array rejected"},
      {R"({"input":[]})", 400, "single string", "empty array rejected"},
      {R"({"input":42})", 400, "string", "numeric input rejected"},
      {R"({"input":"a","encoding_format":"base64"})", 400, "only 'float'", "base64 encoding rejected"},
      {R"({"input":"a","encoding_format":"hex"})", 400, "encoding_format", "unknown encoding rejected"},
      {R"({"input":"a","encoding_format":1})", 400, "string", "non-string encoding_format rejected"},
      {R"({"input":"a","dimensions":384})", 400, "dimensions", "unsupported MRL dimensions rejected"},
      {R"({"input":"a","bogus":true})", 400, "unknown field", "unknown field rejected"},
      {R"({"input":"a","input_type":"document"})", 400, "raw", "document input_type rejected"},
  };
  for (const Case &c : cases) {
    const auto response = post(c.body, &backend);
    std::string parse_error;
    const bool ok = response.status == c.expected_status && parses_with_error(response, &parse_error) &&
                    contains(response.body, c.needle);
    check(ok, std::string(c.label) + " -> " + std::to_string(c.expected_status) + " error mentioning '" +
                  c.needle + "' (got " + std::to_string(response.status) + " " + response.body.substr(0, 160) + ")");
  }
  check(backend.calls == 0, "rejected requests never reach the backend");
}

void test_mrl_dimensions() {
  std::printf("\n[MRL dimensions and signatures]\n");
  FakeBackend backend;
  backend.values = patterned_native_vector();
  const std::vector<float> raw = backend.values;
  for (const std::size_t dimensions : {std::size_t{128}, std::size_t{256}, std::size_t{512}, std::size_t{768}}) {
    const std::string body =
        std::string(R"({"input":"hello world","dimensions":)") + std::to_string(dimensions) + "}";
    const auto response = post(body, &backend);
    const std::string label = "dimensions=" + std::to_string(dimensions);
    check(response.status == 200, label + ": explicit dimensions returns 200");
    std::string error;
    const auto root = ghostane::json::parse(response.body, &error);
    if (!root.has_value()) {
      check(false, label + ": response is strict JSON: " + error);
      continue;
    }
    const auto *entry = data0(*root);
    const auto *embedding = entry ? entry->find("embedding") : nullptr;
    check(embedding && embedding->type == ghostane::json::Value::Type::Array &&
              embedding->array.size() == dimensions,
          label + ": embedding has exactly " + std::to_string(dimensions) + " numbers");
    if (!embedding || embedding->array.size() != dimensions) continue;
    const std::vector<double> expected = expected_mrl(raw, dimensions);
    double max_diff = 0.0;
    double norm_squared = 0.0;
    for (std::size_t i = 0; i < dimensions; ++i) {
      const auto &value = embedding->array[i];
      if (value.type != ghostane::json::Value::Type::Number || !std::isfinite(value.number)) {
        max_diff = 1e9;
        break;
      }
      max_diff = std::max(max_diff, std::fabs(value.number - expected[i]));
      norm_squared += value.number * value.number;
    }
    check(max_diff < 1e-6, label + ": keeps leading dimensions and L2-normalizes again (max diff " +
                               std::to_string(max_diff) + ")");
    check(std::fabs(std::sqrt(norm_squared) - 1.0) < 1e-6, label + ": returned vector has unit L2 norm");
    const auto *dims_field = root->find("dimensions");
    check(dims_field && dims_field->number_is_integer && dims_field->integer == static_cast<int64_t>(dimensions),
          label + ": response dimensions echoes " + std::to_string(dimensions));
    const auto *normalization = root->find("normalization");
    check(normalization && normalization->type == ghostane::json::Value::Type::String &&
              normalization->string == "l2",
          label + ": response normalization is l2");
    const auto *signature = root->find("index_signature");
    check(signature && signature->type == ghostane::json::Value::Type::String &&
              signature->string == expected_signature(dimensions),
          label + ": response carries the dimension-specific index signature");
    const auto *model = root->find("model");
    check(model && model->string == "embeddinggemma-2", label + ": model id is unchanged");
    const auto *usage = root->find("usage");
    const auto *prompt = usage ? usage->find("prompt_tokens") : nullptr;
    check(prompt && prompt->number_is_integer && prompt->integer == 6, label + ": usage reports real token count");
  }
  {
    const auto omitted = post(R"({"input":"hello world"})", &backend);
    const auto explicit768 = post(R"({"input":"hello world","dimensions":768})", &backend);
    std::string error;
    const auto omitted_root = ghostane::json::parse(omitted.body, &error);
    const auto explicit_root = ghostane::json::parse(explicit768.body, &error);
    const auto *omitted_entry = omitted_root ? data0(*omitted_root) : nullptr;
    const auto *explicit_entry = explicit_root ? data0(*explicit_root) : nullptr;
    const auto *a = omitted_entry ? omitted_entry->find("embedding") : nullptr;
    const auto *b = explicit_entry ? explicit_entry->find("embedding") : nullptr;
    bool equal = a != nullptr && b != nullptr && a->array.size() == 768 && b->array.size() == 768;
    if (equal) {
      for (std::size_t i = 0; i < 768; ++i) {
        if (a->array[i].number != b->array[i].number) {
          equal = false;
          break;
        }
      }
    }
    check(omitted.status == 200 && explicit768.status == 200 && equal,
          "omitted dimensions defaults to 768 and matches explicit dimensions=768 exactly");
  }
  {
    backend.metadata_.weight_source_sha256 =
        "0000000000000000000000000000000000000000000000000000000000000000";
    const auto response = post(R"({"input":"hello world","dimensions":128})", &backend);
    std::string error;
    const auto root = ghostane::json::parse(response.body, &error);
    const auto *signature = root ? root->find("index_signature") : nullptr;
    check(response.status == 200 && signature && signature->string != expected_signature(128),
          "response signature follows the backend source fingerprint");
  }
}

void test_invalid_dimensions() {
  std::printf("\n[invalid dimensions]\n");
  FakeBackend backend;
  backend.values = patterned_native_vector();
  const auto baseline = post(R"({"input":"hello world","dimensions":128})", &backend);
  check(baseline.status == 200, "valid dimensions=128 baseline succeeds");
  check(backend.calls == 1, "baseline request reached the backend once");
  struct Case {
    const char *dimensions_json;
    const char *label;
  };
  const std::vector<Case> cases = {
      {"0", "zero"}, {"-1", "negative -1"}, {"-128", "negative -128"}, {"64", "below range 64"},
      {"127", "between 64 and 128"}, {"257", "between 256 and 512"}, {"384", "unsupported 384"},
      {"513", "above 512"}, {"1024", "beyond native 1024"}, {"128.0", "float literal 128.0"},
      {"256.5", "fractional 256.5"}, {R"("256")", "string 256"}, {"true", "boolean true"},
      {"false", "boolean false"}, {"null", "null"}, {"[256]", "array [256]"},
      {R"({"value":256})", "object"}, {"1e20", "very large integer"}, {"18446744073709551616", "int64 overflow"},
  };
  for (const Case &c : cases) {
    const std::string body = std::string(R"({"input":"hello world","dimensions":)") + c.dimensions_json + "}";
    const auto response = post(body, &backend);
    check(response.status == 400 && contains(response.body, "dimensions") &&
              contains(response.body, R"("error")"),
          std::string("dimensions=") + c.label + " is rejected with HTTP 400 naming dimensions");
  }
  check(backend.calls == 1, "all invalid dimensions are rejected before calling the backend");
  const auto after = post(R"({"input":"hello world","dimensions":128})", &backend);
  check(after.status == 200 && after.body == baseline.body,
        "valid request recovers exactly after dimension rejections");
}

void test_backend_failures() {
  std::printf("\n[backend failures]\n");
  FakeBackend backend;
  backend.kind = ghostane::EmbedResultKind::kRejected;
  backend.error_message = "input is too long: 65 tokens exceeds the 64-token short bucket";
  const auto rejected = post(R"({"input":"long"})", &backend);
  check(rejected.status == 400 && contains(rejected.body, "too long"),
        "backend token-limit rejection becomes HTTP 400 with the diagnostic");
  backend.kind = ghostane::EmbedResultKind::kInternalError;
  backend.error_message = "inference failed";
  const auto internal = post(R"({"input":"x"})", &backend);
  check(internal.status == 500 && contains(internal.body, "inference failed"),
        "backend inference failure becomes HTTP 500");
  backend.kind = ghostane::EmbedResultKind::kOk;
  backend.values[10] = std::nanf("");
  const auto nonfinite = post(R"({"input":"x"})", &backend);
  check(nonfinite.status == 500 && contains(nonfinite.body, "non-finite"),
        "non-finite model output is rejected instead of emitting invalid JSON");
  backend.values.assign(10, 0.1f);
  const auto short_vector = post(R"({"input":"x"})", &backend);
  check(short_vector.status == 500, "non-768 embedding is rejected");
  backend.values.assign(768, 0.0f);
  const auto zero_norm = post(R"({"input":"x","dimensions":128})", &backend);
  check(zero_norm.status == 500 && contains(zero_norm.body, "zero"),
        "zero-norm native output cannot be L2-normalized and returns 500");
  backend.values = patterned_native_vector();
  backend.values[5] = std::nanf("");
  const auto nonfinite_mrl = post(R"({"input":"x","dimensions":128})", &backend);
  check(nonfinite_mrl.status == 500 && contains(nonfinite_mrl.body, "non-finite"),
        "non-finite native output is rejected before MRL truncation");
}

void test_weMM_backend_dimension() {
  std::printf("\n[WeMM 1024-dimension backend contract]\n");
  FakeBackend backend;
  backend.name = "wemm-embedding-omni-0.9b";
  backend.metadata_.model = "wemm-embedding-omni-0.9b";
  backend.metadata_.default_dimensions = 1024;
  backend.metadata_.mrl_dimensions = {};
  backend.metadata_.normalization = "bf16_prefix";
  backend.values.assign(1024, 0.03125f);
  backend.token_count = 7;
  const auto ok = post(R"({"input":"hello world"})", &backend);
  check(ok.status == 200, "1024-dimension WeMM backend returns 200");
  std::string error;
  const auto root = ghostane::json::parse(ok.body, &error);
  check(root.has_value() && root->find("model") && root->find("model")->string == "wemm-embedding-omni-0.9b",
        "WeMM response model defaults to wemm-embedding-omni-0.9b");
  check(root.has_value() && data0(*root) && all_finite(data0(*root)->find("embedding")) &&
            data0(*root)->find("embedding")->array.size() == 1024,
        "WeMM response embeds 1024 finite values");
  backend.values.assign(768, 0.03125f);
  const auto wrong = post(R"({"input":"hello world"})", &backend);
  check(wrong.status == 500 && contains(wrong.body, "expected 1024"),
        "768-dimension response from a 1024-dimension backend is rejected");
  backend.values.assign(1024, 0.03125f);
  backend.kind = ghostane::EmbedResultKind::kRejected;
  backend.error_message = "input is too long: 85 tokens exceeds the 64-token short-text bucket";
  const auto overlong = post(R"({"input":"long"})", &backend);
  check(overlong.status == 400 && contains(overlong.body, "too long") && contains(overlong.body, "64"),
        "WeMM backend overlong rejection maps to HTTP 400 with real token count and bucket");
}

void test_native_pooling_overrides() {
  std::printf("\n[native pooling constraints at HTTP]\n");
  FakeBackend backend;
  const auto baseline = post(R"({"input":"hello world","encoding_format":"float"})", &backend);
  check(baseline.status == 200 && backend.calls == 1,
        "Gemma baseline request without pooling succeeds exactly once");
  {
    const auto response = post(R"({"input":"hello world","encoding_format":"float","pooling":"mean"})", &backend);
    check(response.status == 200 && response.body == baseline.body && backend.calls == 2,
          "Gemma explicit pooling=mean matches omitted pooling: HTTP 200 body byte-identical to baseline");
    std::string error;
    const auto root = ghostane::json::parse(response.body, &error);
    const auto *data = root ? root->find("data") : nullptr;
    check(root.has_value() && root->find("pooling") == nullptr && data &&
              data->type == ghostane::json::Value::Type::Array && data->array.size() == 1 &&
              data->array[0].find("index") && data->array[0].find("index")->integer == 0,
          "matching pooling keeps exactly one vector for the one input (data[0].index=0)");
  }
  const int calls_before_rejections = backend.calls;
  struct PoolingCase {
    const char *json;
    const char *label;
  };
  const std::vector<PoolingCase> bad_strings = {
      {R"("last")", "last"}, {R"("cls")", "cls"}, {R"("none")", "none"}, {R"("rank")", "rank"},
      {R"("bogus")", "bogus"}, {R"("MEAN")", "MEAN"}, {R"("")", "empty string"}};
  for (const auto &c : bad_strings) {
    const std::string body = std::string(R"({"input":"hello world","pooling":)") + c.json + "}";
    const auto response = post(body, &backend);
    const bool names_value = std::string(c.label) == "empty string" || contains(response.body, c.label);
    check(response.status == 400 && contains(response.body, "pooling") &&
              contains(response.body, "native") && contains(response.body, "'mean'") &&
              contains(response.body, "rejected") && names_value && contains(response.body, R"("error")"),
          std::string("Gemma pooling=") + c.label + " is rejected with HTTP 400 naming native mean pooling");
  }
  for (const char *json_value : {"null", "1", "true", "false", "[]", "{}"}) {
    const std::string body = std::string(R"({"input":"hello world","pooling":)") + json_value + "}";
    const auto response = post(body, &backend);
    check(response.status == 400 && contains(response.body, "'pooling' must be a string"),
          std::string("non-string pooling value ") + json_value + " is rejected with HTTP 400");
  }
  check(backend.calls == calls_before_rejections,
        "all rejected pooling overrides are refused before reaching the backend");
  const auto recovered = post(R"({"input":"hello world","encoding_format":"float"})", &backend);
  check(recovered.status == 200 && recovered.body == baseline.body && backend.calls == calls_before_rejections + 1,
        "valid request recovers exactly after pooling rejections");

  FakeBackend wemm;
  wemm.name = "wemm-embedding-omni-0.9b";
  wemm.metadata_.model = "wemm-embedding-omni-0.9b";
  wemm.metadata_.default_dimensions = 1024;
  wemm.metadata_.mrl_dimensions = {};
  wemm.metadata_.normalization = "bf16_prefix";
  wemm.metadata_.pooling = "last";
  wemm.metadata_.pooling_normalization = "bf16_prefix";
  wemm.metadata_.pooling_marker = "<embedding>";
  wemm.metadata_.pooling_marker_token_id = 248077;
  wemm.values.assign(1024, 0.03125f);
  wemm.token_count = 7;
  const auto wemm_baseline = post(R"({"input":"hello world"})", &wemm);
  check(wemm_baseline.status == 200 && wemm.calls == 1, "WeMM baseline request without pooling succeeds");
  {
    const auto response = post(R"({"input":"hello world","pooling":"last"})", &wemm);
    check(response.status == 200 && response.body == wemm_baseline.body && wemm.calls == 2,
          "WeMM explicit pooling=last matches omitted pooling: HTTP 200 body byte-identical to baseline");
    std::string error;
    const auto root = ghostane::json::parse(response.body, &error);
    const auto *data = root ? root->find("data") : nullptr;
    check(root.has_value() && data && data->type == ghostane::json::Value::Type::Array &&
              data->array.size() == 1 && data->array[0].find("embedding") &&
              data->array[0].find("embedding")->array.size() == 1024,
          "WeMM matching pooling still returns exactly one 1024-d vector for one input");
  }
  for (const char *value : {"mean", "cls", "none", "rank", "bogus"}) {
    const std::string body = std::string(R"({"input":"hello world","pooling":")") + value + R"("})";
    const auto response = post(body, &wemm);
    check(response.status == 400 && contains(response.body, "pooling") &&
              contains(response.body, value) && contains(response.body, "native") &&
              contains(response.body, "'last'") && contains(response.body, "<embedding>") &&
              contains(response.body, "248077"),
          std::string("WeMM pooling=") + value + " is rejected with HTTP 400 naming native last over <embedding>");
  }
  check(wemm.calls == 2, "rejected WeMM pooling overrides never reach the backend");
  const auto wemm_recovered = post(R"({"input":"hello world"})", &wemm);
  check(wemm_recovered.status == 200 && wemm_recovered.body == wemm_baseline.body && wemm.calls == 3,
        "WeMM valid request recovers exactly after pooling rejections");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_routing_and_readiness();
  test_success_shape();
  test_request_options();
  test_rejections();
  test_mrl_dimensions();
  test_invalid_dimensions();
  test_backend_failures();
  test_weMM_backend_dimension();
  test_native_pooling_overrides();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
