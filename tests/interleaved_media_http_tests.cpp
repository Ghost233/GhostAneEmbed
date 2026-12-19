// Pure C++ unit tests for T43b interleaved image/audio/text HTTP request
// canonicalization: ordered flat parts, OpenAI-style messages content parts,
// nested message batches (one vector per group), input_audio conversion and
// explicit rejections before backend dispatch. Fake interleaved backend only.
#include <cstdio>
#include <string>
#include <vector>

#include "embedding_http.h"
#include "model_metadata.h"

namespace {
int g_checks = 0, g_failures = 0;
void check(bool ok, const std::string &what) {
  ++g_checks;
  if (ok) std::printf("ok   %s\n", what.c_str());
  else { ++g_failures; std::printf("FAIL %s\n", what.c_str()); }
}
bool contains(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}
ghostane::ModelMetadata make_metadata() {
  ghostane::ModelMetadata metadata;
  metadata.modalities = {"text", "image", "audio", "video"};
  return metadata;
}
class FakeInterleavedBackend final : public ghostane::EmbeddingBackend {
 public:
  const std::string &model_name() const override { return name_; }
  const ghostane::ModelMetadata &metadata() const override { return metadata_; }
  bool supports_interleaved_media() const override { return interleaved; }
  bool supports_ordered_message_audio() const override { return interleaved || ordered_message_audio; }
  ghostane::EmbedResultKind embed_raw_text(const std::string &text, ghostane::EmbeddingVector *out,
                                           std::string *error) const override {
    ++text_calls;
    seen_texts.push_back(text);
    return ok(text, out, error);
  }
  ghostane::EmbedResultKind embed_multimodal(const ghostane::MultimodalRequest &request,
                                             ghostane::EmbeddingVector *out, std::string *error) const override {
    ++multimodal_calls;
    last = request;
    requests.push_back(request);
    return ok(request.text, out, error);
  }
  ghostane::EmbedResultKind ok(const std::string &, ghostane::EmbeddingVector *out, std::string *error) const {
    if (kind != ghostane::EmbedResultKind::kOk) {
      if (error) *error = error_message;
      return kind;
    }
    out->values.assign(768, 0.0f);
    out->values[0] = -0.6f;
    out->values[1] = 0.8f;
    out->token_count = token_count;
    return ghostane::EmbedResultKind::kOk;
  }
  std::string name_ = "embeddinggemma-2";
  ghostane::ModelMetadata metadata_ = make_metadata();
  bool interleaved = true;
  bool ordered_message_audio = false;
  mutable int multimodal_calls = 0;
  mutable int text_calls = 0;
  mutable ghostane::MultimodalRequest last;
  mutable std::vector<ghostane::MultimodalRequest> requests;
  mutable std::vector<std::string> seen_texts;
  std::size_t token_count = 100;
  ghostane::EmbedResultKind kind = ghostane::EmbedResultKind::kOk;
  std::string error_message = "backend rejected";
};
ghostane::HttpResponse post(const std::string &body, const FakeInterleavedBackend *backend) {
  ghostane::HttpRequest request;
  request.method = "POST";
  request.target = "/v1/embeddings";
  request.body = body;
  auto response = ghostane::handle_embedding_request(request, backend, ghostane::ReadinessState::kReady);
  return response.value_or(ghostane::HttpResponse{0, "", ""});
}
using ghostane::MultimodalMediaKind;

void test_flat_ordered_interleaving() {
  std::printf("\n[ordered flat parts: image/audio/text interleaving]\n");
  FakeInterleavedBackend backend;
  auto r = post(R"({"input":[{"text":"before"},{"image":"/tmp/a.png"},{"text":"between"},{"audio":"/tmp/a.wav"},{"text":"after"}]})", &backend);
  check(r.status == 200 && backend.multimodal_calls == 1 && backend.requests.size() == 1,
        "image-text-audio ordered parts call multimodal backend once for one vector");
  check(backend.last.text == "before <|image|> between <|audio|> after",
        "image-text-audio canonical prompt preserves exact part order");
  check(backend.last.media.size() == 2 && backend.last.media[0].kind == MultimodalMediaKind::kImage &&
            backend.last.media[0].source == "/tmp/a.png" && backend.last.media[1].kind == MultimodalMediaKind::kAudio &&
            backend.last.media[1].source == "/tmp/a.wav",
        "ordered media list mirrors image then audio placeholder order");

  r = post(R"({"input":[{"text":"before"},{"audio":"/tmp/a.wav"},{"text":"between"},{"image":"/tmp/a.png"},{"text":"after"}]})", &backend);
  check(r.status == 200 && backend.last.text == "before <|audio|> between <|image|> after" &&
            backend.last.media.size() == 2 && backend.last.media[0].kind == MultimodalMediaKind::kAudio &&
            backend.last.media[1].kind == MultimodalMediaKind::kImage,
        "swapping media positions swaps canonical placeholders and ordered media list");

  r = post(R"({"input":[{"text":"A"},{"image":"/tmp/i1.png"},{"text":"B"},{"audio":"/tmp/a1.wav"},{"text":"C"},{"image":"/tmp/i2.webp"},{"text":"D"},{"audio":"/tmp/a2.wav"},{"text":"E"}]})", &backend);
  check(r.status == 200 && backend.last.text == "A <|image|> B <|audio|> C <|image|> D <|audio|> E",
        "multi-image multi-audio interleaved document keeps one canonical prompt");
  bool order_ok = backend.last.media.size() == 4;
  const MultimodalMediaKind kinds[] = {MultimodalMediaKind::kImage, MultimodalMediaKind::kAudio,
                                       MultimodalMediaKind::kImage, MultimodalMediaKind::kAudio};
  const char *sources[] = {"/tmp/i1.png", "/tmp/a1.wav", "/tmp/i2.webp", "/tmp/a2.wav"};
  for (int i = 0; order_ok && i < 4; ++i) {
    order_ok = backend.last.media[i].kind == kinds[i] && backend.last.media[i].source == sources[i];
  }
  check(order_ok, "multi-media ordered list keeps all four sources in placeholder order");
  check(backend.last.images == std::vector<std::string>({"/tmp/i1.png", "/tmp/i2.webp"}),
        "legacy ordered images vector mirrors image placeholder order");

  r = post(R"({"input":[{"text":"left"},{"image":"/tmp/i1.png"},{"text":"middle"},{"image":"/tmp/i2.png"},{"text":"right"}]})", &backend);
  check(r.status == 200 && backend.last.text == "left <|image|> middle <|image|> right" &&
            backend.last.media.size() == 2 && backend.last.media[0].source == "/tmp/i1.png" &&
            backend.last.media[1].source == "/tmp/i2.png",
        "multi-image-only ordered document is forwarded with both images in order");
  r = post(R"({"input":[{"text":"begin"},{"audio":"/tmp/a1.wav"},{"text":"between"},{"audio":"/tmp/a2.wav"},{"text":"end"}]})", &backend);
  check(r.status == 200 && backend.last.text == "begin <|audio|> between <|audio|> end" &&
            backend.last.media.size() == 2 && backend.last.media[0].source == "/tmp/a1.wav" &&
            backend.last.media[1].source == "/tmp/a2.wav" && backend.last.audio.empty(),
        "multi-audio-only ordered document carries both audio sources without single-audio mirror ambiguity");

  // Single flat object with both image and audio fields keeps field order and explicit markers.
  r = post(R"({"input":{"image":"/tmp/a.png","audio":"/tmp/a.wav","text":"mixed"}})", &backend);
  check(r.status == 200 && backend.last.text == "mixed <|image|> <|audio|>" && backend.last.media.size() == 2,
        "single flat object with image+audio+text builds ordered shared prompt");
  r = post(R"({"input":{"image":"/tmp/a.png","audio":"/tmp/a.wav","text":"<|audio|> then <|image|>"}})", &backend);
  check(r.status == 200 && backend.last.text == "<|audio|> then <|image|>" &&
            backend.last.media.size() == 2 && backend.last.media[0].kind == MultimodalMediaKind::kAudio &&
            backend.last.media[1].kind == MultimodalMediaKind::kImage,
        "explicit placeholder order drives media order even when JSON fields differ");
  r = post(R"({"input":{"image":"/tmp/a.png","audio":"/tmp/a.wav","text":"image: <|image|> describe"}})", &backend);
  check(r.status == 200 && backend.last.text == "image: <|image|> describe <|audio|>" &&
            backend.last.media.size() == 2 && backend.last.media[0].kind == MultimodalMediaKind::kImage &&
            backend.last.media[1].kind == MultimodalMediaKind::kAudio,
        "explicit image placeholder plus implicitly appended audio placeholder stay aligned");

  // Mixed flat batch: each object is an independent sample, including image+audio object.
  backend.requests.clear(); backend.multimodal_calls = 0; backend.text_calls = 0;
  r = post(R"({"input":["plain one",{"image":"/tmp/a.png","audio":"/tmp/a.wav","text":"mix"},{"text":"plain two"}]})", &backend);
  check(r.status == 200 && backend.multimodal_calls == 1 && backend.text_calls == 2 && backend.requests.size() == 1 &&
            backend.requests[0].text == "mix <|image|> <|audio|>" && backend.requests[0].media.size() == 2 &&
            contains(r.body, "\"index\":0") && contains(r.body, "\"index\":2") &&
            contains(r.body, "\"prompt_tokens\":300"),
        "mixed flat batch evaluates plain text and interleaved image+audio object as three isolated samples");
}

void test_messages_interleaving_and_batches() {
  std::printf("\n[messages content parts, OpenAI-style audio and nested batches]\n");
  FakeInterleavedBackend backend;
  auto r = post(R"({"messages":[{"role":"user","content":[{"type":"text","text":"before"},{"type":"image","image":"/tmp/a.png"},{"type":"text","text":"between"},{"type":"audio","audio":"/tmp/a.wav"},{"type":"text","text":"after"}]}]})", &backend);
  check(r.status == 200 && backend.multimodal_calls == 1 && backend.last.text == "before <|image|> between <|audio|> after" &&
            backend.last.media.size() == 2 && backend.last.media[0].kind == MultimodalMediaKind::kImage &&
            backend.last.media[1].kind == MultimodalMediaKind::kAudio,
        "messages text+image+text+audio+text forms one interleaved multimodal sample");

  r = post(R"({"messages":[{"role":"user","content":[{"type":"audio","audio":"/tmp/a.wav"},{"type":"text","text":"and"},{"type":"image_url","image_url":{"url":"/tmp/a.png"}}]}]})", &backend);
  check(r.status == 200 && backend.last.text == "<|audio|> and <|image|>" &&
            backend.last.media[0].kind == MultimodalMediaKind::kAudio && backend.last.media[0].source == "/tmp/a.wav" &&
            backend.last.media[1].kind == MultimodalMediaKind::kImage && backend.last.media[1].source == "/tmp/a.png",
        "messages audio-first with image_url swaps media order and preserves canonical prompt");

  r = post(R"({"messages":[{"role":"user","content":[{"type":"text","text":"A"},{"type":"image","image":"/tmp/i1.png"},{"type":"text","text":"B"},{"type":"audio","audio":"/tmp/a1.wav"},{"type":"text","text":"C"},{"type":"image","image":"/tmp/i2.png"},{"type":"text","text":"D"},{"type":"audio","audio":"/tmp/a2.wav"},{"type":"text","text":"E"}]}]})", &backend);
  check(r.status == 200 && backend.last.text == "A <|image|> B <|audio|> C <|image|> D <|audio|> E" &&
            backend.last.media.size() == 4 && backend.last.media[2].kind == MultimodalMediaKind::kImage &&
            backend.last.media[3].source == "/tmp/a2.wav",
        "messages multi-image multi-audio interleaving keeps exact part sequence");

  r = post(R"({"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"UklGRg==","format":"wav"}},{"type":"text","text":"plus tone"}]}]})", &backend);
  check(r.status == 200 && backend.last.text == "<|audio|> plus tone" && backend.last.media.size() == 1 &&
            backend.last.media[0].source == "data:audio/wav;base64,UklGRg==",
        "OpenAI input_audio data+format converts to a local data:audio URI without network");
  r = post(R"({"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"url":"/tmp/a.wav"}},{"type":"input_audio","input_audio":"/tmp/b.wav"}]}]})", &backend);
  check(r.status == 200 && backend.last.media.size() == 2 && backend.last.media[0].source == "/tmp/a.wav" &&
            backend.last.media[1].source == "/tmp/b.wav",
        "input_audio accepts local url/path and string source forms for multiple audio parts");

  // Nested batch: interleaved group, text-only group, swapped interleaved group -> 3 vectors.
  backend.multimodal_calls = 0; backend.text_calls = 0; backend.requests.clear(); backend.seen_texts.clear();
  r = post(R"({"messages":[[{"role":"user","content":[{"type":"text","text":"before"},{"type":"image","image":"/tmp/a.png"},{"type":"text","text":"between"},{"type":"audio","audio":"/tmp/a.wav"},{"type":"text","text":"after"}]}],[{"role":"user","content":"plain group"}],[{"role":"user","content":[{"type":"text","text":"before"},{"type":"audio","audio":"/tmp/a.wav"},{"type":"text","text":"between"},{"type":"image","image":"/tmp/a.png"},{"type":"text","text":"after"}]}]]})", &backend);
  bool nested_ok = r.status == 200 && backend.multimodal_calls == 2 && backend.text_calls == 1 &&
                   backend.seen_texts == std::vector<std::string>({"plain group"}) &&
                   backend.requests.size() == 2 &&
                   backend.requests[0].text == "before <|image|> between <|audio|> after" &&
                   backend.requests[1].text == "before <|audio|> between <|image|> after" &&
                   backend.requests[0].media.size() == 2 && backend.requests[1].media.size() == 2 &&
                   backend.requests[0].media[0].source == "/tmp/a.png" && backend.requests[0].media[1].source == "/tmp/a.wav" &&
                   backend.requests[1].media[0].source == "/tmp/a.wav" && backend.requests[1].media[1].source == "/tmp/a.png";
  check(nested_ok, "nested messages batch evaluates interleaved, plain-text and swapped groups in order");
  check(r.status == 200 && contains(r.body, "\"index\":0") && contains(r.body, "\"index\":1") &&
            contains(r.body, "\"index\":2") && contains(r.body, "\"prompt_tokens\":300"),
        "nested batch returns one indexed vector per group (3 vectors, summed usage 300)");

  // Nested batch with audio-only group interleaved with text group.
  backend.multimodal_calls = 0; backend.text_calls = 0; backend.requests.clear();
  r = post(R"({"messages":[[{"role":"user","content":[{"type":"audio","audio":"/tmp/a.wav"}]}],[{"role":"user","content":[{"type":"text","text":"caption"}]}]]})", &backend);
  check(r.status == 200 && backend.text_calls == 1 && backend.multimodal_calls == 1 &&
            backend.requests.size() == 1 && backend.requests[0].media.size() == 1 &&
            backend.requests[0].media[0].kind == MultimodalMediaKind::kAudio &&
            backend.requests[0].audio == "/tmp/a.wav" && backend.requests[0].text == "<|audio|>",
        "audio-only message group routes as one audio multimodal sample alongside text groups");

  // Multi-message group: text pieces from separate role messages keep order with media parts.
  r = post(R"({"messages":[{"role":"system","content":"intro"},{"role":"user","content":[{"type":"text","text":"look"},{"type":"image","image":"/tmp/a.png"}]},{"role":"assistant","content":[{"type":"audio","audio":"/tmp/a.wav"}]}]})", &backend);
  check(r.status == 200 && backend.last.text == "intro look <|image|> <|audio|>" && backend.last.media.size() == 2,
        "message roles join text pieces in order and keep media placeholders at their part positions");
}

void test_ordered_message_audio_without_full_interleaving() {
  std::printf("\n[Gemma-like backend: ordered audio messages without arbitrary media interleaving]\n");
  FakeInterleavedBackend backend;
  backend.interleaved = false;
  backend.ordered_message_audio = true;

  auto r = post(R"({"messages":[{"role":"user","content":[{"type":"audio","audio":"/tmp/a.wav"},{"type":"text","text":"steady tone"}]}]})", &backend);
  check(r.status == 200 && backend.multimodal_calls == 1 && backend.text_calls == 0 &&
            backend.last.text == "<|audio|> steady tone" && backend.last.media.size() == 1 &&
            backend.last.media[0].kind == MultimodalMediaKind::kAudio && backend.last.media[0].source == "/tmp/a.wav" &&
            backend.last.audio == "/tmp/a.wav",
        "audio-capable non-interleaved backend accepts audio-first messages group as one ordered sample");
  const std::string audio_first_body = r.body;

  r = post(R"({"messages":[{"role":"user","content":[{"type":"text","text":"steady tone"},{"type":"audio","audio":"/tmp/a.wav"}]}]})", &backend);
  check(r.status == 200 && backend.last.text == "steady tone <|audio|>" && backend.last.media.size() == 1 &&
            backend.last.media[0].kind == MultimodalMediaKind::kAudio && backend.last.audio == "/tmp/a.wav",
        "swapping text and audio parts swaps canonical placeholder position while carrying the ordered media item");

  r = post(R"({"messages":[{"role":"user","content":[{"type":"text","text":"before"},{"type":"image","image":"/tmp/a.png"},{"type":"text","text":"between"},{"type":"audio","audio":"/tmp/a.wav"},{"type":"text","text":"after"}]}]})", &backend);
  check(r.status == 200 && backend.last.text == "before <|image|> between <|audio|> after" &&
            backend.last.media.size() == 2 && backend.last.media[0].kind == MultimodalMediaKind::kImage &&
            backend.last.media[0].source == "/tmp/a.png" && backend.last.media[1].kind == MultimodalMediaKind::kAudio &&
            backend.last.media[1].source == "/tmp/a.wav" && backend.last.images == std::vector<std::string>({"/tmp/a.png"}) &&
            backend.last.audio == "/tmp/a.wav",
        "ordered image/audio/text message parts carry both media items in exact placeholder order");

  r = post(R"({"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"UklGRg==","format":"wav"}},{"type":"text","text":"plus tone"}]}]})", &backend);
  check(r.status == 200 && backend.last.text == "<|audio|> plus tone" && backend.last.media.size() == 1 &&
            backend.last.media[0].source == "data:audio/wav;base64,UklGRg==",
        "OpenAI input_audio data+format is converted to an offline data URI in ordered messages");

  r = post(R"({"messages":[{"role":"user","content":[{"type":"text","text":"x"},{"type":"image","image":"/tmp/a.png"},{"type":"text","text":"y"},{"type":"image","image":"/tmp/b.png"}]}]})", &backend);
  check(r.status == 200 && backend.last.text == "x <|image|> y <|image|>" &&
            backend.last.images == std::vector<std::string>({"/tmp/a.png", "/tmp/b.png"}) && backend.last.media.empty(),
        "pure multi-image messages keep the legacy ordered image list without claiming shared mixed-media support");

  backend.multimodal_calls = 0;
  backend.text_calls = 0;
  backend.requests.clear();
  backend.seen_texts.clear();
  r = post(R"({"messages":[[{"role":"user","content":[{"type":"audio","audio":"/tmp/a.wav"},{"type":"text","text":"first"}]}],[{"role":"user","content":"plain group"}],[{"role":"user","content":[{"type":"text","text":"third"},{"type":"audio","audio":"/tmp/a.wav"}]}]]})", &backend);
  check(r.status == 200 && backend.multimodal_calls == 2 && backend.text_calls == 1 &&
            backend.requests.size() == 2 && backend.requests[0].text == "<|audio|> first" &&
            backend.requests[1].text == "third <|audio|>" && backend.seen_texts == std::vector<std::string>({"plain group"}) &&
            contains(r.body, "\"index\":0") && contains(r.body, "\"index\":1") && contains(r.body, "\"index\":2") &&
            contains(r.body, "\"prompt_tokens\":300"),
        "nested ordered audio messages evaluate each group independently and return vectors in input order");

  const int calls = backend.multimodal_calls;
  const int text_calls = backend.text_calls;
  r = post(R"({"messages":[{"role":"user","content":[{"type":"audio","audio":"https://example.com/a.wav"}]}]})", &backend);
  check(r.status == 400 && contains(r.body, "remote") && contains(r.body, "never downloads") &&
            backend.multimodal_calls == calls && backend.text_calls == text_calls,
        "remote audio message URL is rejected before backend dispatch");
  r = post(R"({"messages":[{"role":"user","content":[{"type":"audio","audio":"file:///tmp/a.wav"}]}]})", &backend);
  check(r.status == 400 && contains(r.body, "scheme") && backend.multimodal_calls == calls,
        "non-offline file URI audio message is rejected before backend dispatch");
  r = post(R"({"input":"plain","messages":[{"role":"user","content":[{"type":"audio","audio":"/tmp/a.wav"}]}]})", &backend);
  check(r.status == 400 && contains(r.body, "mutually exclusive") && backend.multimodal_calls == calls &&
            backend.text_calls == text_calls,
        "mixing input and audio messages is rejected before backend dispatch");
  r = post(R"({"messages":[{"role":"user","content":[{"type":"audio","audio":"/tmp/a.wav"},{"type":"text","text":"<|image|>"}]}]})", &backend);
  check(r.status == 400 && contains(r.body, "placeholder") && contains(r.body, "image") &&
            backend.multimodal_calls == calls,
        "audio message with unmatched image placeholder is rejected before backend dispatch");
  auto recovered = post(R"({"messages":[{"role":"user","content":[{"type":"audio","audio":"/tmp/a.wav"},{"type":"text","text":"steady tone"}]}]})", &backend);
  check(recovered.status == 200 && recovered.body == audio_first_body,
        "valid ordered audio message recovers byte-identically after rejections");
}

void test_rejections_and_recovery() {
  std::printf("\n[rejections before backend and recovery]\n");
  FakeInterleavedBackend backend;
  auto baseline = post(R"({"input":[{"text":"before"},{"image":"/tmp/a.png"},{"text":"between"},{"audio":"/tmp/a.wav"},{"text":"after"}]})", &backend);
  check(baseline.status == 200, "valid interleaved baseline succeeds");
  const int calls = backend.multimodal_calls;
  struct Case { std::string body; std::vector<std::string> needles; std::string label; };
  const std::vector<Case> cases = {
    {R"({"input":[{"text":"only one <|image|>"},{"image":"/tmp/a.png"},{"image":"/tmp/b.png"}]})", {"placeholder", "1", "2"}, "flat explicit image placeholder count mismatch"},
    {R"({"input":[{"text":"only one <|audio|>"},{"audio":"/tmp/a.wav"},{"audio":"/tmp/b.wav"}]})", {"placeholder", "1", "2"}, "flat explicit audio placeholder count mismatch"},
    {R"({"input":[{"text":"missing audio <|audio|>"},{"image":"/tmp/a.png"}]})", {"placeholder", "audio"}, "placeholder for absent audio source rejected (missing modality)"},
    {R"({"input":[{"text":"missing image <|image|>"},{"audio":"/tmp/a.wav"}]})", {"placeholder", "image"}, "placeholder for absent image source rejected (missing modality)"},
    {R"({"input":[{"image":"https://example.com/a.png"},{"audio":"/tmp/a.wav"}]})", {"remote", "never downloads"}, "remote image in interleaved parts rejected before backend"},
    {R"({"input":[{"image":"/tmp/a.png"},{"audio":"http://example.com/a.wav"}]})", {"remote", "never downloads"}, "remote audio in interleaved parts rejected before backend"},
    {R"({"input":[{"image":"/tmp/a.png"},{"audio":"file:///tmp/a.wav"}]})", {"scheme"}, "file scheme audio in interleaved parts rejected"},
    {R"({"input":[{"image":"/tmp/a.png"},{"audio":""}]})", {"empty"}, "empty audio source rejected"},
    {R"({"input":{"image":["/tmp/a.png","/tmp/b.png"],"audio":"/tmp/a.wav"}})", {"multiple images"}, "array-valued image field remains rejected even with audio"},
    {R"({"input":{"audio":["/tmp/a.wav","/tmp/b.wav"],"image":"/tmp/a.png"}})", {"multiple audio"}, "array-valued audio field remains rejected even with image"},
    {R"({"input":[{"image":"/tmp/a.png"},{"audio":"/tmp/a.wav"}],"input_type":"query"})", {"text-only"}, "task prefix on interleaved media rejected"},
    {R"({"input":[{"image":"/tmp/a.png"},{"audio":"/tmp/a.wav"}],"prompt_name":"STS"})", {"text-only"}, "prompt_name on interleaved media rejected"},
    {R"({"messages":[{"role":"user","content":[{"type":"image","image":"/tmp/a.png"},{"type":"image","image":"/tmp/b.png"},{"type":"text","text":"one <|image|> only"}]}]})", {"placeholder"}, "messages explicit image placeholder mismatch"},
    {R"({"messages":[{"role":"user","content":[{"type":"audio","audio":"/tmp/a.wav"},{"type":"text","text":"<|image|>"}]}]})", {"placeholder", "image"}, "messages placeholder without matching media source rejected"},
    {R"({"messages":[{"role":"user","content":[{"type":"audio"}]}]})", {"audio", "requires"}, "messages audio part missing source rejected"},
    {R"({"messages":[{"role":"user","content":[{"type":"audio","audio":42}]}]})", {"audio"}, "messages audio part non-string source rejected"},
    {R"({"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"AA=="}}]}]})", {"format"}, "input_audio data without format rejected"},
    {R"({"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"data":"AA==","format":"wav;x"}}]}]})", {"unsupported characters"}, "input_audio unsafe format rejected"},
    {R"({"messages":[{"role":"user","content":[{"type":"input_audio","input_audio":{"url":"/tmp/a.wav","bogus":1}}]}]})", {"unknown field"}, "input_audio unknown field rejected"},
    {R"({"messages":[{"role":"user","content":[{"type":"video","video":"/tmp/a.mp4"}]}]})", {"unsupported content part type 'video'"}, "messages video part remains explicit 400"},
    {R"({"messages":[{"role":"user","content":[{"type":"file","file":"/tmp/a.pdf"}]}]})", {"unsupported content part type 'file'"}, "messages file part remains explicit 400"},
    {R"({"messages":[[{"role":"user","content":[{"type":"text","text":"x"},{"type":"audio","audio":"https://example.com/a.wav"}]}]]})", {"remote", "never downloads"}, "remote message audio in nested batch rejected before backend"},
  };
  for (const Case &c : cases) {
    auto r = post(c.body, &backend);
    bool ok = r.status == 400 && !contains(r.body, "\"data\"");
    for (const std::string &n : c.needles) ok = ok && contains(r.body, n);
    check(ok, c.label + " -> HTTP 400 " + std::to_string(r.status) + " body=" + r.body.substr(0, 180));
  }
  check(backend.multimodal_calls == calls, "all interleaved malformed/invalid requests rejected before backend dispatch");
  auto recovered = post(R"({"input":[{"text":"before"},{"image":"/tmp/a.png"},{"text":"between"},{"audio":"/tmp/a.wav"},{"text":"after"}]})", &backend);
  check(recovered.status == 200 && recovered.body == baseline.body,
        "valid interleaved request recovers byte-identically after rejections");

  // Missing modality tower maps to explicit 501 without partial data.
  backend.kind = ghostane::EmbedResultKind::kNotImplemented;
  backend.error_message = "audio input is not available: this WeMM model directory has no audio tower weights (model.audio.* tensors)";
  auto missing = post(R"({"input":[{"image":"/tmp/a.png"},{"audio":"/tmp/a.wav"}]})", &backend);
  check(missing.status == 501 && contains(missing.body, "audio input is not available") &&
            !contains(missing.body, "\"data\""),
        "missing audio modality tower on an interleaved request maps to explicit HTTP 501 with no data");
  backend.kind = ghostane::EmbedResultKind::kOk; backend.error_message.clear();
  auto after = post(R"({"input":[{"text":"before"},{"image":"/tmp/a.png"},{"text":"between"},{"audio":"/tmp/a.wav"},{"text":"after"}]})", &backend);
  check(after.status == 200 && after.body == baseline.body, "interleaved request recovers byte-identically after 501");

  // Legacy non-interleaved backends keep earlier messages-audio boundary.
  backend.interleaved = false;
  auto legacy = post(R"({"messages":[{"role":"user","content":[{"type":"audio","audio":"/tmp/a.wav"}]}]})", &backend);
  check(legacy.status == 400 && contains(legacy.body, "unsupported content part type 'audio'") &&
            contains(legacy.body, "text and image parts only"),
        "non-interleaved backend preserves explicit messages audio rejection");
  auto legacy_multi = post(R"({"input":[{"image":"/tmp/a.png"},{"image":"/tmp/b.png"},{"audio":"/tmp/a.wav"}]})", &backend);
  check(legacy_multi.status == 400 && contains(legacy_multi.body, "multiple images"),
        "non-interleaved backend preserves single-image-per-mixed-sample boundary");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_flat_ordered_interleaving();
  test_messages_interleaving_and_batches();
  test_ordered_message_audio_without_full_interleaving();
  test_rejections_and_recovery();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
