// Unit tests for single-process instance binding and -a/--alias (T04).
// Drives the public CLI parser, metadata renderer and HTTP handlers with a
// fake single-model backend; real dual-process behavior is covered by
// instance_alias_blackbox_tests against the actual service binary.

#include <cstdio>
#include <string>
#include <vector>

#include "cli.h"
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

bool contains(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}

ghostane::ModelMetadata fixture_metadata() {
  ghostane::ModelMetadata metadata;
  metadata.weight_source_sha256 =
      "e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8";
  return metadata;
}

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
  ghostane::ModelMetadata metadata_ = fixture_metadata();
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
                            const std::string &alias = {}) {
  ghostane::HttpRequest request;
  request.method = "POST";
  request.target = "/v1/embeddings";
  request.body = body;
  auto response = ghostane::handle_embedding_request(request, backend, ghostane::ReadinessState::kReady, alias);
  return response.value_or(ghostane::HttpResponse{0, "", ""});
}

ghostane::HttpResponse metadata_get(const std::string &path, const FakeBackend *backend,
                                    const std::string &alias = {}) {
  ghostane::HttpRequest request;
  request.method = "GET";
  request.target = path;
  auto response = ghostane::handle_model_metadata_request(request, backend, ghostane::ReadinessState::kReady, alias);
  return response.value_or(ghostane::HttpResponse{0, "", ""});
}

bool string_is(const ghostane::json::Value *value, const std::string &expected) {
  return value != nullptr && value->type == ghostane::json::Value::Type::String && value->string == expected;
}

void test_cli_alias() {
  std::printf("\n[CLI -a/--alias]\n");
  {
    const auto parsed = ghostane::parse_cli({"-a", "gemma-a", "-m", "/tmp/model", "--port", "9001"});
    check(parsed.ok(), "-a <name> is accepted in serving mode: " + parsed.error);
  }
  {
    const auto parsed = ghostane::parse_cli({"--alias", "wemm-b", "-m", "/tmp/model"});
    check(parsed.ok(), "--alias <name> is accepted in serving mode: " + parsed.error);
  }
  {
    const auto parsed = ghostane::parse_cli({"--alias", "gemma-a", "--help"});
    check(parsed.ok() && parsed.options.show_help, "--alias with --help is accepted and shows help");
  }
  {
    const auto parsed = ghostane::parse_cli({"-a"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && contains(parsed.error, "requires a value"),
          "-a without a value is usage error exit 2");
  }
  {
    const auto parsed = ghostane::parse_cli({"--alias", ""});
    check(!parsed.ok() && parsed.error_exit_code == 2 && contains(parsed.error, "alias"),
          "empty --alias value is usage error exit 2");
  }
  {
    const auto parsed = ghostane::parse_cli({"--alias", "   "});
    check(!parsed.ok() && parsed.error_exit_code == 2 && contains(parsed.error, "alias"),
          "whitespace-only alias is rejected with exit 2");
  }
  for (const std::string &bad : {std::string("a\nb"), std::string("a\rb"), std::string("a\tb"),
                                 std::string("a\x01" "b"), std::string("a\x7f" "b"),
                                 std::string("a\xC2\x80" "b"), std::string("a\xE2\x80\xA8" "b"),
                                 std::string("a\xE2\x80\xA9" "b"), std::string("a\xFF" "b")}) {
    const auto parsed = ghostane::parse_cli({"--alias", bad});
    const bool control = contains(parsed.error, "control");
    check(!parsed.ok() && parsed.error_exit_code == 2 && (control || contains(parsed.error, "UTF-8")),
          "alias containing a control character, line separator or invalid UTF-8 is rejected with exit 2");
  }
  for (const std::string &good : {std::string("gemma-a"), std::string("中文别名"), std::string("my alias")}) {
    const auto parsed = ghostane::parse_cli({"--alias", good});
    check(parsed.ok(), "valid alias value is accepted: " + good + (parsed.ok() ? "" : " (" + parsed.error + ")"));
  }
  {
    const auto parsed = ghostane::parse_cli({"-a", "first", "--alias", "second"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && contains(parsed.error, "more than once"),
          "duplicate -a/--alias is rejected with exit 2");
  }
  {
    const auto parsed = ghostane::parse_cli({"--alias", "first", "-a", "first"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && contains(parsed.error, "more than once"),
          "duplicate identical alias is rejected with exit 2");
  }
  {
    const auto parsed = ghostane::parse_cli({"--self-check", "-m", "/tmp/model", "--alias", "gemma-a"});
    check(!parsed.ok() && parsed.error_exit_code == 2 && contains(parsed.error, "serving"),
          "--alias is rejected outside serving mode");
  }
  {
    const std::string help = ghostane::help_text();
    check(contains(help, "-a, --alias <name>"), "help documents -a, --alias <name>");
    check(contains(help, "underlying_model") || contains(help, "underlying model"),
          "help explains the preserved underlying model information");
  }
}

void test_http_model_binding() {
  std::printf("\n[POST /v1/embeddings model binding without alias]\n");
  FakeBackend backend;
  {
    const auto response = post(R"({"input":"hi","model":"embeddinggemma-2","encoding_format":"float"})", &backend);
    std::string error;
    const auto root = ghostane::json::parse(response.body, &error);
    check(response.status == 200, "explicit matching instance model is accepted");
    check(root.has_value() && string_is(root->find("model"), "embeddinggemma-2"),
          "response model is the instance model id");
    check(backend.calls == 1 && backend.last_text == "hi", "matching model reaches the backend once");
  }
  {
    const int calls_before = backend.calls;
    const auto response = post(R"({"input":"hi","model":"not-this-model"})", &backend);
    std::string error;
    const auto root = ghostane::json::parse(response.body, &error);
    check(response.status == 400, "explicit mismatched model is rejected with HTTP 400");
    check(root.has_value() && root->find("error") != nullptr &&
              root->find("error")->type == ghostane::json::Value::Type::String &&
              contains(root->find("error")->string, "only serves") &&
              contains(root->find("error")->string, "embeddinggemma-2"),
          "mismatch error names the served model and states the instance only serves it");
    check(backend.calls == calls_before, "mismatched model never reaches the embedding backend");
  }
  {
    const auto omitted = post(R"({"input":"hi"})", &backend);
    std::string error;
    const auto root = ghostane::json::parse(omitted.body, &error);
    check(omitted.status == 200 && root.has_value() && string_is(root->find("model"), "embeddinggemma-2"),
          "omitted model still embeds and reports the instance model id");
  }
}

void test_metadata_default_instance() {
  std::printf("\n[metadata default instance]\n");
  FakeBackend backend;
  const auto props = metadata_get("/props", &backend);
  std::string error;
  const auto root = ghostane::json::parse(props.body, &error);
  check(props.status == 200 && root.has_value() && string_is(root->find("id"), "embeddinggemma-2") &&
            string_is(root->find("model"), "embeddinggemma-2") && string_is(root->find("alias"), "") &&
            string_is(root->find("underlying_model"), "embeddinggemma-2"),
        "/props exposes the canonical id, empty alias and underlying_model when no alias was given");
}

constexpr const char *kFixturePreimage768 =
    "GhostAneEmbed|index-signature-v1|model=embeddinggemma-2|dimensions=768|normalization=l2|"
    "weight_source_sha256=e8a4b78fdd9c3a6785e8a461477e59228fce48af8d72a9b7d6ba8053bb1baee8|"
    "profile=fp16|compute_units=cpuAndNeuralEngine";
constexpr const char *kFixtureSignature768 =
    "0eef29abb723974fdad0778fd1c15932f79d6047deff01edc7b6fffefb0ac403";

void test_metadata_aliased_instance() {
  std::printf("\n[metadata alias binding]\n");
  FakeBackend backend;
  backend.metadata_.alias = "gemma-a";
  check(ghostane::exposed_model_id(backend.metadata_) == "gemma-a",
        "exposed_model_id returns the configured alias");
  check(ghostane::exposed_model_id(fixture_metadata()) == "embeddinggemma-2",
        "exposed_model_id falls back to the canonical model id without an alias");
  check(ghostane::index_signature_preimage(backend.metadata_, 768) == kFixturePreimage768 &&
            ghostane::compute_index_signature(backend.metadata_, 768) == kFixtureSignature768,
        "alias does not change the IndexSignature preimage or value");
  const auto props = metadata_get("/props", &backend);
  std::string error;
  const auto root = ghostane::json::parse(props.body, &error);
  check(props.status == 200 && root.has_value(), "/props with alias is strict JSON: " + error);
  if (root.has_value()) {
    check(string_is(root->find("id"), "gemma-a") && string_is(root->find("model"), "gemma-a"),
          "/props id and model are bound to the alias");
    check(string_is(root->find("alias"), "gemma-a") &&
              string_is(root->find("underlying_model"), "embeddinggemma-2"),
          "/props preserves the alias and underlying_model fields");
    check(string_is(root->find("index_signature"), kFixtureSignature768) &&
              string_is(root->find("index_signature_preimage"), kFixturePreimage768),
          "/props signature stays keyed by the underlying canonical model");
    check(root->find("output_dimensions") && root->find("output_dimensions")->integer == 768 &&
              root->find("mrl_dimensions") && root->find("mrl_dimensions")->array.size() == 4,
          "alias binding preserves capability fields");
  }
  const auto models = metadata_get("/v1/models", &backend);
  const auto list = ghostane::json::parse(models.body, &error);
  check(models.status == 200 && list.has_value(), "/v1/models with alias is strict JSON: " + error);
  if (list.has_value()) {
    const auto *data = list->find("data");
    check(string_is(list->find("object"), "list") && data && data->array.size() == 1 &&
              string_is(data->array[0].find("id"), "gemma-a") &&
              string_is(data->array[0].find("model"), "gemma-a") &&
              string_is(data->array[0].find("alias"), "gemma-a") &&
              string_is(data->array[0].find("underlying_model"), "embeddinggemma-2") &&
              string_is(data->array[0].find("index_signature"), kFixtureSignature768),
          "/v1/models wraps the aliased capability document with preserved underlying model");
  }
}

void test_metadata_handler_alias_override() {
  std::printf("\n[metadata alias passed by serving process]\n");
  FakeBackend backend;
  const auto props = metadata_get("/props", &backend, "instance-z");
  std::string error;
  const auto root = ghostane::json::parse(props.body, &error);
  check(props.status == 200 && root.has_value() && string_is(root->find("id"), "instance-z") &&
            string_is(root->find("model"), "instance-z") &&
            string_is(root->find("underlying_model"), "embeddinggemma-2"),
        "handler alias binds /props to the alias while preserving the underlying model");
  check(backend.metadata_.alias.empty(), "handler alias never mutates the loaded backend metadata");
}

void test_http_aliased_model_binding() {
  std::printf("\n[POST /v1/embeddings alias binding]\n");
  {
    FakeBackend backend;
    backend.metadata_.alias = "gemma-a";
    const auto ok = post(R"({"input":"hello","model":"gemma-a","dimensions":128})", &backend);
    std::string error;
    const auto root = ghostane::json::parse(ok.body, &error);
    check(ok.status == 200 && root.has_value() && string_is(root->find("model"), "gemma-a"),
          "matching alias request embeds and reports the alias as model");
    check(root.has_value() && string_is(root->find("index_signature"),
                                          "93a595e10a0ba34e6344c224b94ba49ba4147af820e54d54bee076ebbc04c283"),
          "response index_signature stays keyed by underlying model and dimensions");
    const auto omitted = post(R"({"input":"hello"})", &backend);
    const auto omitted_root = ghostane::json::parse(omitted.body, &error);
    check(omitted.status == 200 && omitted_root.has_value() &&
              string_is(omitted_root->find("model"), "gemma-a"),
          "omitted model embeds and reports the alias as model");
  }
  {
    FakeBackend backend;
    backend.metadata_.alias = "gemma-a";
    const int calls_before = backend.calls;
    struct RejectCase {
      const char *body;
      const char *needle;
      const char *label;
    };
    const std::vector<RejectCase> cases = {
        {R"({"input":"hello","model":"wemm-b"})", "wemm-b", "cross-instance alias"},
        {R"({"input":"hello","model":"embeddinggemma-2"})", "embeddinggemma-2", "underlying canonical id on an aliased instance"},
        {R"({"input":"hello","model":"gemma-b"})", "gemma-b", "other alias"},
    };
    for (const RejectCase &c : cases) {
      const auto response = post(c.body, &backend);
      std::string error;
      const auto root = ghostane::json::parse(response.body, &error);
      const bool ok = response.status == 400 && root.has_value() &&
                      root->find("error") != nullptr &&
                      root->find("error")->type == ghostane::json::Value::Type::String &&
                      contains(root->find("error")->string, "only serves") &&
                      contains(root->find("error")->string, "gemma-a") &&
                      contains(root->find("error")->string, c.needle) &&
                      contains(root->find("error")->string, "never hot-switches") &&
                      root->find("data") == nullptr;
      check(ok, std::string(c.label) + " is rejected with HTTP 400 naming the served alias");
    }
    check(backend.calls == calls_before, "all mismatched model requests are rejected before the backend");
    const auto null_model = post(R"({"input":"hello","model":null})", &backend);
    const auto empty_model = post(R"({"input":"hello","model":""})", &backend);
    check(null_model.status == 400 && contains(null_model.body, "non-empty string") &&
              empty_model.status == 400 && contains(empty_model.body, "non-empty string"),
          "null and empty request model are still rejected as malformed");
    check(backend.calls == calls_before, "malformed model values never reach the backend");
  }
  {
    // Alias supplied by the serving process through the handler parameter
    // overrides the backend's canonical model name for this request only.
    FakeBackend backend;
    const auto ok = post(R"({"input":"hello","model":"wemm-b"})", &backend, "wemm-b");
    std::string error;
    const auto root = ghostane::json::parse(ok.body, &error);
    check(ok.status == 200 && root.has_value() && string_is(root->find("model"), "wemm-b"),
          "handler alias binds the accepted and reported model id");
    const auto wrong = post(R"({"input":"hello","model":"embeddinggemma-2"})", &backend, "wemm-b");
    check(wrong.status == 400 && contains(wrong.body, "only serves") && contains(wrong.body, "wemm-b") &&
              !contains(wrong.body, "\"data\""),
          "underlying model name is rejected when the instance is bound to an alias");
    check(backend.metadata_.alias.empty(), "handler alias does not mutate backend metadata");
  }
  {
    FakeBackend backend;
    backend.metadata_.model = "wemm-embedding-omni-0.9b";
    backend.metadata_.default_dimensions = 1024;
    backend.metadata_.mrl_dimensions = {64, 128, 256, 512, 1024};
    backend.metadata_.normalization = "bf16_prefix";
    backend.values.assign(1024, 0.03125f);
    backend.metadata_.alias = "wemm-b";
    const auto ok = post(R"({"input":"hello","model":"wemm-b"})", &backend);
    check(ok.status == 200 && contains(ok.body, "\"model\":\"wemm-b\""),
          "WeMM-shaped aliased instance accepts its alias and reports it");
    const auto wrong = post(R"({"input":"hello","model":"gemma-a"})", &backend);
    check(wrong.status == 400 && contains(wrong.body, "wemm-b") && contains(wrong.body, "gemma-a"),
          "WeMM-shaped aliased instance rejects another instance's alias");
  }
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_cli_alias();
  test_http_model_binding();
  test_metadata_default_instance();
  test_metadata_aliased_instance();
  test_metadata_handler_alias_override();
  test_http_aliased_model_binding();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
