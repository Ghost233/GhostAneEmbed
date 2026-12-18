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
    last_input_type = ghostane::TextInputType::kRaw;
    last_prompt_name.clear();
    last_dimensions = metadata_.default_dimensions;
    return respond(out, error);
  }
  ghostane::EmbedResultKind embed_text(const ghostane::TextRequest &request, ghostane::EmbeddingVector *out,
                                       std::string *error) const override {
    if (request.input_type == ghostane::TextInputType::kRaw && request.prompt_name.empty()) {
      last_dimensions = request.dimensions;
      if (bf16_prefix_pooled) {
        // A bf16_prefix backend (WeMM) receives the requested MRL dimension
        // and returns the already-prefix-pooled vector of exactly that size.
        ++calls;
        last_text = request.text;
        last_input_type = request.input_type;
        last_prompt_name = request.prompt_name;
        return respond(out, error);
      }
      return embed_raw_text(request.text, out, error);
    }
    ++calls;
    last_text = request.text;
    last_input_type = request.input_type;
    last_prompt_name = request.prompt_name;
    if (!supports_task_routing) {
      if (error) {
        *error = request.input_type == ghostane::TextInputType::kRaw
                     ? "'prompt_name' is not supported by this backend; only 'raw' is supported"
                     : "'input_type' '" + std::string(ghostane::text_input_type_name(request.input_type)) +
                               "' is not supported by this backend; only 'raw' is supported";
      }
      return ghostane::EmbedResultKind::kRejected;
    }
    return respond(out, error);
  }
  ghostane::EmbedResultKind respond(ghostane::EmbeddingVector *out, std::string *error) const {
    if (error) *error = error_message;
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
  bool supports_task_routing = true;
  bool bf16_prefix_pooled = false;
  mutable int calls = 0;
  mutable std::size_t last_dimensions = 0;
  mutable std::string last_text;
  mutable ghostane::TextInputType last_input_type = ghostane::TextInputType::kRaw;
  mutable std::string last_prompt_name;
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
      R"({"input":"hi","model":"embeddinggemma-2","encoding_format":"float","input_type":"raw"})", &backend);
  check(explicit_ok.status == 200, "explicit model, encoding_format=float and input_type=raw are accepted");
  {
    std::string error;
    const auto root = ghostane::json::parse(explicit_ok.body, &error);
    check(root.has_value() && root->find("model") && root->find("model")->string == "embeddinggemma-2",
          "matching request model reports the instance-bound model id");
  }
  const auto mismatched = post(R"({"input":"hi","model":"my-index-model"})", &backend);
  check(mismatched.status == 400 && contains(mismatched.body, "only serves") &&
            contains(mismatched.body, "embeddinggemma-2"),
        "non-matching request model is explicitly rejected, never echoed or hot-switched");
  const auto nullable = post(R"({"input":"hi","model":null})", &backend);
  check(nullable.status == 400, "model must be a string when present");
  const auto empty_model = post(R"({"input":"hi","model":""})", &backend);
  check(empty_model.status == 400, "empty model is rejected");
  const auto query_ok = post(R"({"input":"hi","input_type":"query"})", &backend);
  check(query_ok.status == 200 && backend.last_text == "hi" &&
            backend.last_input_type == ghostane::TextInputType::kQuery && backend.last_prompt_name.empty(),
        "input_type=query is routed to the backend with the unchanged text");
  const auto document_ok = post(R"({"input":"hi","input_type":"document"})", &backend);
  check(document_ok.status == 200 && backend.last_text == "hi" &&
            backend.last_input_type == ghostane::TextInputType::kDocument && backend.last_prompt_name.empty(),
        "input_type=document is routed to the backend with the unchanged text");
  const int calls_before_bad_type = backend.calls;
  for (const std::string literal :
       {std::string(R"("Query")"), std::string(R"("search_query")"), std::string(R"("clustering")"),
        std::string(R"("raw ")"), std::string(R"("")"), std::string("null"), std::string("true"),
        std::string("1"), std::string(R"(["query"])")}) {
    const auto bad = post(std::string(R"({"input":"hi","input_type":)") + literal + "}", &backend);
    check(bad.status == 400 && contains(bad.body, "input_type") && contains(bad.body, "raw") &&
              contains(bad.body, "query") && contains(bad.body, "document"),
          "invalid input_type literal " + literal +
              " is rejected with 400 listing raw, query and document");
  }
  check(backend.calls == calls_before_bad_type, "invalid input_type values never reach the backend");
  const auto prompt_ok = post(R"({"input":"hi","prompt_name":"Classification"})", &backend);
  check(prompt_ok.status == 200 && backend.last_input_type == ghostane::TextInputType::kRaw &&
            backend.last_prompt_name == "Classification" && backend.last_text == "hi",
        "prompt_name is routed to the backend while omitted input_type remains raw");
  const auto prompt_with_raw = post(R"({"input":"hi","input_type":"raw","prompt_name":"STS"})", &backend);
  check(prompt_with_raw.status == 200 && backend.last_prompt_name == "STS",
        "prompt_name with explicit input_type=raw is accepted");
  const auto prompt_conflict =
      post(R"({"input":"hi","input_type":"query","prompt_name":"STS"})", &backend);
  check(prompt_conflict.status == 400 && contains(prompt_conflict.body, "prompt_name") &&
            contains(prompt_conflict.body, "input_type"),
        "prompt_name combined with non-raw input_type is rejected with 400");
  for (const std::string literal : {std::string("null"), std::string("true"), std::string("1"),
                                    std::string(R"(["STS"])"), std::string(R"({"name":"STS"})")}) {
    const auto bad = post(std::string(R"({"input":"hi","prompt_name":)") + literal + "}", &backend);
    check(bad.status == 400 && contains(bad.body, "prompt_name"),
          "non-string prompt_name literal " + literal + " is rejected with 400");
  }
  const auto empty_prompt = post(R"({"input":"hi","prompt_name":""})", &backend);
  check(empty_prompt.status == 400 && contains(empty_prompt.body, "prompt_name"),
        "empty prompt_name is rejected with 400");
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

void test_task_routing_and_flat_objects() {
  std::printf("\n[text task routing, omitted input_type and flat objects]\n");
  FakeBackend backend;
  const auto omitted = post(R"({"input":"hello world"})", &backend);
  check(omitted.status == 200 && backend.last_input_type == ghostane::TextInputType::kRaw &&
            backend.last_prompt_name.empty() && backend.last_text == "hello world",
        "omitted input_type routes to the backend as raw");
  const auto explicit_raw = post(R"({"input":"hello world","input_type":"raw"})", &backend);
  check(explicit_raw.status == 200 && explicit_raw.body == omitted.body &&
            backend.last_input_type == ghostane::TextInputType::kRaw,
        "explicit input_type=raw is indistinguishable from omission");

  // A backend without task routing (such as WeMM before T25a) keeps rejecting
  // non-raw semantics explicitly and still serves raw afterwards.
  FakeBackend legacy;
  legacy.supports_task_routing = false;
  const auto legacy_raw = post(R"({"input":"hello"})", &legacy);
  check(legacy_raw.status == 200, "backend without task routing still serves raw");
  const auto legacy_query = post(R"({"input":"hello","input_type":"query"})", &legacy);
  check(legacy_query.status == 400 && contains(legacy_query.body, "raw") && contains(legacy_query.body, "query"),
        "non-raw input_type on a legacy backend is rejected with 400 naming raw");
  const auto legacy_document = post(R"({"input":"hello","input_type":"document"})", &legacy);
  check(legacy_document.status == 400 && contains(legacy_document.body, "raw"),
        "document input_type on a legacy backend is rejected with 400 naming raw");
  const auto legacy_prompt = post(R"({"input":"hello","prompt_name":"STS"})", &legacy);
  check(legacy_prompt.status == 400 && contains(legacy_prompt.body, "prompt_name") &&
            contains(legacy_prompt.body, "raw"),
        "prompt_name on a legacy backend is rejected with 400 naming raw");
  const auto legacy_recovery = post(R"({"input":"hello"})", &legacy);
  check(legacy_recovery.status == 200, "legacy backend serves raw again after task rejections");

  // Flat text-only objects may carry input_type per object or inherit top-level.
  const auto flat_query =
      post(R"({"input":{"text":"hello","input_type":"query"}})", &backend);
  check(flat_query.status == 200 && backend.last_text == "hello" &&
            backend.last_input_type == ghostane::TextInputType::kQuery,
        "flat text-only object input_type=query is routed as query");
  const auto flat_doc =
      post(R"({"input":{"text":"hello","input_type":"document"}})", &backend);
  check(flat_doc.status == 200 && backend.last_input_type == ghostane::TextInputType::kDocument,
        "flat text-only object input_type=document is routed as document");
  const auto flat_agree =
      post(R"({"input":{"text":"hello","input_type":"query"},"input_type":"query"})", &backend);
  check(flat_agree.status == 200 && backend.last_input_type == ghostane::TextInputType::kQuery,
        "agreeing top-level and flat-object input_type are accepted");
  const auto flat_conflict =
      post(R"({"input":{"text":"hello","input_type":"query"},"input_type":"document"})", &backend);
  check(flat_conflict.status == 400 && contains(flat_conflict.body, "input_type"),
        "conflicting top-level and flat-object input_type are rejected with 400");
  const auto flat_bad =
      post(R"({"input":{"text":"hello","input_type":"clustering"}})", &backend);
  check(flat_bad.status == 400 && contains(flat_bad.body, "input_type"),
        "unsupported input_type inside a flat object is rejected with 400");
  const auto flat_prompt =
      post(R"({"input":{"text":"hello"},"prompt_name":"Classification"})", &backend);
  check(flat_prompt.status == 200 && backend.last_prompt_name == "Classification" &&
            backend.last_input_type == ghostane::TextInputType::kRaw && backend.last_text == "hello",
        "top-level prompt_name applies to a flat text-only object");

  // Task templates are text-only; image requests must not silently ignore them.
  const int calls_before_multimodal = backend.calls;
  const auto image_query = post(
      R"({"input":{"text":"cat","image":"/tmp/cat.png","input_type":"query"}})", &backend);
  check(image_query.status == 400 && contains(image_query.body, "text-only"),
        "image object with non-raw input_type is rejected with a text-only diagnostic");
  const auto top_image_query =
      post(R"({"input":{"text":"cat","image":"/tmp/cat.png"},"input_type":"document"})", &backend);
  check(top_image_query.status == 400 && contains(top_image_query.body, "text-only"),
        "top-level non-raw input_type with an image object is rejected with a text-only diagnostic");
  const auto image_prompt =
      post(R"({"input":{"text":"cat","image":"/tmp/cat.png"},"prompt_name":"STS"})", &backend);
  check(image_prompt.status == 400 && contains(image_prompt.body, "text-only"),
        "prompt_name with an image object is rejected with a text-only diagnostic");
  const auto ordered_image_query = post(
      R"({"input":[{"text":"before","input_type":"query"},{"image":"/tmp/cat.png"}]})", &backend);
  check(ordered_image_query.status == 400 && contains(ordered_image_query.body, "text-only"),
        "ordered image parts with non-raw input_type are rejected with a text-only diagnostic");
  check(backend.calls == calls_before_multimodal,
        "rejected multimodal task-prefix requests never reach the backend");
  const auto after_image_reject = post(R"({"input":"hello","input_type":"query"})", &backend);
  check(after_image_reject.status == 200 && backend.last_input_type == ghostane::TextInputType::kQuery,
        "valid query request recovers after multimodal task-prefix rejections");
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
  std::printf("\n[WeMM MRL bf16_prefix backend contract]\n");
  FakeBackend backend;
  backend.name = "wemm-embedding-omni-0.9b";
  backend.metadata_.model = "wemm-embedding-omni-0.9b";
  backend.metadata_.default_dimensions = 1024;
  backend.metadata_.mrl_dimensions = {64, 128, 256, 512, 1024};
  backend.metadata_.normalization = "bf16_prefix";
  backend.bf16_prefix_pooled = true;
  // Deliberately not unit norm: HTTP must pass the bf16_prefix backend's
  // already pooled vector through without a second FP64 re-normalization.
  backend.values.assign(1024, 0.0f);
  backend.values[0] = 0.5f;
  backend.values[1] = 0.5f;
  backend.token_count = 7;
  const auto ok = post(R"({"input":"hello world"})", &backend);
  check(ok.status == 200, "1024-dimension WeMM backend returns 200");
  check(backend.last_dimensions == 1024,
        "omitted dimensions passes the native default 1024 to the bf16_prefix backend");
  std::string error;
  const auto root = ghostane::json::parse(ok.body, &error);
  check(root.has_value() && root->find("model") && root->find("model")->string == "wemm-embedding-omni-0.9b",
        "WeMM response model defaults to wemm-embedding-omni-0.9b");
  check(root.has_value() && data0(*root) && all_finite(data0(*root)->find("embedding")) &&
            data0(*root)->find("embedding")->array.size() == 1024,
        "WeMM response embeds 1024 finite values");
  bool pass_through = root.has_value() && data0(*root) != nullptr;
  if (pass_through) {
    const auto *embedding = data0(*root)->find("embedding");
    pass_through = embedding->array.size() == 1024 && embedding->array[0].number == 0.5 &&
                   embedding->array[1].number == 0.5 && embedding->array[2].number == 0.0;
  }
  check(pass_through,
        "bf16_prefix native output is returned as-is (no extra HTTP-side renormalization)");
  check(root.has_value() && root->find("dimensions") && root->find("dimensions")->integer == 1024 &&
            root->find("normalization") && root->find("normalization")->string == "bf16_prefix" &&
            root->find("index_signature") && root->find("index_signature")->string ==
                ghostane::compute_index_signature(backend.metadata_, 1024),
        "WeMM 1024 response reports dimensions, bf16_prefix and the 1024 index signature");
  // Explicit MRL dimensions are forwarded to the backend and echoed.
  for (const std::size_t dimension : {std::size_t{64}, std::size_t{128}, std::size_t{256},
                                       std::size_t{512}, std::size_t{1024}}) {
    backend.values.assign(dimension, 0.0f);
    if (dimension >= 2) {
      backend.values[0] = 0.5f;
      backend.values[1] = 0.5f;
    } else {
      backend.values[0] = 1.0f;
    }
    const auto reply = post(
        std::string(R"({"input":"hello world","dimensions":)") + std::to_string(dimension) + "}",
        &backend);
    const std::string label = "WeMM dimensions=" + std::to_string(dimension);
    const auto parsed = ghostane::json::parse(reply.body, &error);
    check(backend.last_dimensions == dimension,
          label + ": requested MRL dimension is forwarded to the bf16_prefix backend");
    check(reply.status == 200 && parsed.has_value() && data0(*parsed) != nullptr &&
              data0(*parsed)->find("embedding")->array.size() == dimension &&
              all_finite(data0(*parsed)->find("embedding")),
          label + ": 200 with exactly " + std::to_string(dimension) + " finite values");
    check(parsed.has_value() && parsed->find("dimensions") && parsed->find("dimensions")->integer ==
                static_cast<int64_t>(dimension) &&
              parsed->find("normalization") && parsed->find("normalization")->string == "bf16_prefix" &&
              parsed->find("index_signature") && parsed->find("index_signature")->string ==
                  ghostane::compute_index_signature(backend.metadata_, dimension),
          label + ": response echoes dimensions, bf16_prefix and the dimension signature");
    if (dimension >= 2 && parsed.has_value()) {
      check(data0(*parsed)->find("embedding")->array[0].number == 0.5,
            label + ": backend pooled values pass through without HTTP renormalization");
    }
  }
  // Unsupported MRL dimensions are rejected before the backend is called.
  const int calls_before = backend.calls;
  for (const char *literal : {"0", "-1", "32", "63", "65", "2048", "4096", "1024.0",
                               "\"64\"", "true", "null"}) {
    const auto rejected = post(std::string(R"({"input":"hello world","dimensions":)") + literal + "}", &backend);
    check(rejected.status == 400 && contains(rejected.body, "dimensions") && parses_with_error(rejected, &error),
          std::string("WeMM invalid dimensions=") + literal + " is rejected with HTTP 400 naming dimensions");
  }
  check(backend.calls == calls_before, "all invalid WeMM dimensions are rejected before calling the backend");
  // A bf16_prefix backend returning the wrong width is a server error.
  backend.values.assign(1024, 0.03125f);
  const auto wrong_width = post(R"({"input":"hello world","dimensions":64})", &backend);
  check(wrong_width.status == 500 && contains(wrong_width.body, "expected 64"),
        "bf16_prefix backend returning 1024 values for dimensions=64 is rejected with 500 expected 64");
  backend.values.assign(1024, 0.03125f);
  backend.bf16_prefix_pooled = false;
  backend.metadata_.default_dimensions = 768;
  backend.metadata_.mrl_dimensions = {128, 256, 512, 768};
  backend.metadata_.normalization = "l2";
  const auto wrong = post(R"({"input":"hello world"})", &backend);
  check(wrong.status == 500 && contains(wrong.body, "expected 768"),
        "768-dimension l2 response is checked against the metadata default width");
  backend.metadata_.default_dimensions = 1024;
  backend.metadata_.mrl_dimensions = {64, 128, 256, 512, 1024};
  backend.metadata_.normalization = "bf16_prefix";
  backend.bf16_prefix_pooled = true;
  backend.values.assign(1024, 0.03125f);
  backend.kind = ghostane::EmbedResultKind::kRejected;
  backend.error_message = "input is too long: 85 tokens exceeds the 64-token short-text bucket";
  const auto overlong = post(R"({"input":"long"})", &backend);
  check(overlong.status == 400 && contains(overlong.body, "too long") && contains(overlong.body, "64"),
        "WeMM backend overlong rejection maps to HTTP 400 with real token count and bucket");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_routing_and_readiness();
  test_success_shape();
  test_request_options();
  test_rejections();
  test_task_routing_and_flat_objects();
  test_mrl_dimensions();
  test_invalid_dimensions();
  test_backend_failures();
  test_weMM_backend_dimension();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
