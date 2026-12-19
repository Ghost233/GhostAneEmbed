// Unit tests for T38 shared media HTTP request canonicalization: mixed
// modalities in one flat sample, explicit placeholders, use_audio_in_video and
// validation before backend dispatch. Fake backend only; no Core ML needed.

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "embedding_http.h"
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

ghostane::ModelMetadata make_metadata() {
  ghostane::ModelMetadata metadata;
  metadata.modalities = {"text", "image", "audio", "video"};
  return metadata;
}

class FakeBackend final : public ghostane::EmbeddingBackend {
 public:
  const std::string &model_name() const override { return name_; }
  const ghostane::ModelMetadata &metadata() const override { return metadata_; }
  ghostane::EmbedResultKind embed_raw_text(const std::string &, ghostane::EmbeddingVector *out,
                                           std::string *error) const override {
    if (!accept_raw) {
      if (error) *error = "unexpected raw text path";
      return ghostane::EmbedResultKind::kRejected;
    }
    out->values.assign(768, 0.0f);
    out->values[0] = 1.0f;
    out->token_count = token_count;
    return ghostane::EmbedResultKind::kOk;
  }
  ghostane::EmbedResultKind embed_multimodal(const ghostane::MultimodalRequest &request,
                                             ghostane::EmbeddingVector *out, std::string *error) const override {
    ++calls;
    last = request;
    if (kind != ghostane::EmbedResultKind::kOk) {
      if (error) *error = error_message;
      return kind;
    }
    out->values.assign(768, 0.0f);
    out->values[0] = -0.6f;
    out->values[1] = 0.8f;
    out->token_count = token_count;
    out->function_name = function_name;
    out->bucket_tokens = bucket_tokens;
    out->original_token_count = original_token_count;
    out->truncated = truncated;
    return ghostane::EmbedResultKind::kOk;
  }
  std::string name_ = "embeddinggemma-2";
  ghostane::ModelMetadata metadata_ = make_metadata();
  mutable int calls = 0;
  mutable ghostane::MultimodalRequest last;
  std::size_t token_count = 571;
  std::string function_name = "embed_768";
  std::size_t bucket_tokens = 768;
  std::size_t original_token_count = 571;
  bool truncated = false;
  bool accept_raw = false;
  ghostane::EmbedResultKind kind = ghostane::EmbedResultKind::kOk;
  std::string error_message = "backend rejected";
};

ghostane::HttpResponse post(const std::string &body, const FakeBackend *backend) {
  ghostane::HttpRequest request;
  request.method = "POST";
  request.target = "/v1/embeddings";
  request.body = body;
  auto response = ghostane::handle_embedding_request(request, backend, ghostane::ReadinessState::kReady);
  return response.value_or(ghostane::HttpResponse{0, "", ""});
}

using ghostane::MultimodalMediaKind;

void test_canonical_mixed_prompts() {
  std::printf("\n[canonical shared prompts for mixed modalities]\n");
  FakeBackend backend;
  auto response = post(R"({"input":{"image":"/tmp/a.png","audio":"/tmp/a.wav","text":"describe both"}})", &backend);
  check(response.status == 200 && backend.calls == 1, "image+audio+text flat object called multimodal backend once");
  check(backend.last.text == "describe both <|image|> <|audio|>",
        "flat object appends image then audio placeholders after text in media-field order");
  check(backend.last.image == "/tmp/a.png" && backend.last.audio == "/tmp/a.wav" && backend.last.video.empty() &&
            backend.last.media.size() == 2 && backend.last.media[0].kind == MultimodalMediaKind::kImage &&
            backend.last.media[1].kind == MultimodalMediaKind::kAudio,
        "mixed request carries ordered media list and legacy single-media fields");

  response = post(R"({"input":{"audio":"/tmp/a.wav","image":"/tmp/a.png","text":"both"}})", &backend);
  check(response.status == 200 && backend.last.text == "both <|audio|> <|image|>",
        "flat object media-field order is preserved when audio appears before image");
  check(backend.last.media.size() == 2 && backend.last.media[0].kind == MultimodalMediaKind::kAudio &&
            backend.last.media[1].kind == MultimodalMediaKind::kImage,
        "media list follows the same audio-before-image field order");

  response = post(R"({"input":[{"text":"before"},{"image":"/tmp/a.png"},{"text":"then"},{"audio":"/tmp/a.wav"},{"text":"then"},{"video":"/tmp/a.mp4"},{"text":"after"}]})", &backend);
  check(response.status == 200 &&
            backend.last.text == "before <|image|> then <|audio|> then <|video|> after",
        "ordered flat parts interleave text with image, audio and video in one shared prompt");
  check(backend.last.media.size() == 3 && backend.last.media[0].kind == MultimodalMediaKind::kImage &&
            backend.last.media[1].kind == MultimodalMediaKind::kAudio &&
            backend.last.media[2].kind == MultimodalMediaKind::kVideo,
        "all three direct modalities are listed once in ordered media order");

  response = post(R"({"input":{"image":"/tmp/a.png","audio":"/tmp/a.wav","video":"/tmp/a.mp4","text":"x"}})", &backend);
  check(response.status == 200 && backend.last.text == "x <|image|> <|audio|> <|video|>" &&
            backend.last.media.size() == 3,
        "one flat object accepts all three media kinds in one shared context");

  response = post(R"({"input":{"text":"mix <|audio|> and <|image|> and <|video|>","image":"/tmp/a.png","audio":"/tmp/a.wav","video":"/tmp/a.mp4"}})", &backend);
  check(response.status == 200 && backend.last.text == "mix <|audio|> and <|image|> and <|video|>",
        "explicit placeholders for all modalities keep their positions and order");

  response = post(R"({"input":{"text":"image: <|image|> describe","image":"/tmp/a.png","audio":"/tmp/a.wav"}})", &backend);
  check(response.status == 200 && backend.last.text == "image: <|image|> describe <|audio|>",
        "explicit image placeholder and implicit appended audio placeholder combine deterministically");

  response = post(R"({"input":{"text":"[<|audio|>] <|video|>","video":"/tmp/a.mp4","audio":"/tmp/a.wav"}})", &backend);
  check(response.status == 200 && backend.last.text == "[<|audio|>] <|video|>",
        "explicit audio/video markers are preserved when sent in reverse field order");

  response = post(R"({"input":{"image":"/tmp/a.png","audio":"/tmp/a.wav"},"dimensions":128})", &backend);
  check(response.status == 200 && backend.last.dimensions == 128 && contains(response.body, "\"dimensions\":128"),
        "mixed modality request carries validated MRL width through the backend seam");
}

void test_audio_in_video_prompt() {
  std::printf("\n[use_audio_in_video shared prompt pairing]\n");
  FakeBackend backend;
  auto response = post(R"({"input":{"video":"/tmp/clip.mp4","use_audio_in_video":true,"text":"watch and listen"}})", &backend);
  check(response.status == 200 && backend.last.text == "watch and listen <|video|> <|audio|>",
        "use_audio_in_video=true appends video placeholder then its audio placeholder after text");
  check(backend.last.media.size() == 2 && backend.last.media[0].kind == MultimodalMediaKind::kVideo &&
            backend.last.media[1].kind == MultimodalMediaKind::kAudioInVideo &&
            backend.last.media[1].source == "/tmp/clip.mp4" && backend.last.video == "/tmp/clip.mp4" &&
            backend.last.audio.empty(),
        "audio-in-video media item references the same video source without a separate audio field");
  response = post(R"({"input":{"text":"<|audio|> over <|video|>","video":"/tmp/clip.mp4","use_audio_in_video":true}})", &backend);
  check(response.status == 200 && backend.last.text == "<|audio|> over <|video|>",
        "explicit audio and video placeholders are preserved with use_audio_in_video=true");
  response = post(R"({"input":{"text":"video <|video|> only","video":"/tmp/clip.mp4","use_audio_in_video":true}})", &backend);
  check(response.status == 200 && backend.last.text == "video <|video|> only <|audio|>",
        "explicit video placeholder keeps audio track placeholder appended for use_audio_in_video=true");
  response = post(R"({"input":[{"text":"clip"},{"video":"/tmp/clip.mp4","use_audio_in_video":true}]})", &backend);
  check(response.status == 200 && backend.last.text == "clip <|video|> <|audio|>",
        "ordered array with use_audio_in_video=true builds one paired shared prompt");
  check(backend.last.media.size() == 2 && backend.last.media[0].kind == MultimodalMediaKind::kVideo &&
            backend.last.media[1].kind == MultimodalMediaKind::kAudioInVideo,
        "ordered all-object joint sample carries the same ordered video/audio-in-video media pair");
  backend.accept_raw = true;
  response = post(R"({"input":["plain text",{"video":"/tmp/clip.mp4","use_audio_in_video":true,"text":"watch and listen"}]})", &backend);
  check(response.status == 200 && backend.last.text == "watch and listen <|video|> <|audio|>" &&
            backend.last.media.size() == 2 && backend.last.media[0].kind == MultimodalMediaKind::kVideo &&
            backend.last.media[1].kind == MultimodalMediaKind::kAudioInVideo &&
            backend.last.media[1].source == "/tmp/clip.mp4",
        "mixed string/object batch preserves the joint audio-in-video media pair for the video sample");
}

void test_validation_and_boundaries() {
  std::printf("\n[rejections before backend and T35/T33 boundaries]\n");
  FakeBackend backend;
  int calls_before = backend.calls;
  auto response = post(R"({"input":{"image":"/tmp/a.png","audio":"http://example.com/a.wav"}})", &backend);
  check(response.status == 400 && contains(response.body, "remote audio URL") && contains(response.body, "never downloads"),
        "remote audio source in a mixed sample is rejected before backend dispatch");
  response = post(R"({"input":{"image":"/tmp/a.png","video":"https://example.com/a.mp4"}})", &backend);
  check(response.status == 400 && contains(response.body, "remote video URL"), "remote video in a mixed sample is 400");
  response = post(R"({"input":{"image":"http://example.com/a.png","audio":"/tmp/a.wav"}})", &backend);
  check(response.status == 400 && contains(response.body, "remote image URL"), "remote image in a mixed sample is 400");
  response = post(R"({"input":{"audio":"file:///tmp/a.wav","image":"/tmp/a.png"}})", &backend);
  check(response.status == 400 && contains(response.body, "scheme"), "unsupported audio URI scheme in mixed sample is 400");
  response = post(R"({"input":{"audio":"/tmp/a.wav","image":"data:image/png;base64,***"}})", &backend);
  check(response.status == 400 && contains(response.body, "base64"), "invalid base64 image in mixed sample is 400");
  check(backend.calls == calls_before, "all invalid mixed media sources were rejected before the backend");

  response = post(R"({"input":{"image":"/tmp/a.png","audio":"/tmp/b.wav","video":"/tmp/c.mp4"},"input_type":"query"})", &backend);
  check(response.status == 400 && contains(response.body, "input_type") && contains(response.body, "text-only"),
        "task prefix on mixed media remains explicit 400 (raw only)");
  response = post(R"({"input":{"image":"/tmp/a.png","audio":"/tmp/b.wav"},"prompt_name":"SearchQuery"})", &backend);
  check(response.status == 400 && contains(response.body, "prompt_name") && contains(response.body, "text-only"),
        "prompt_name on mixed media remains explicit 400");
  response = post(R"({"input":{"image":["/tmp/a.png","/tmp/b.png"],"audio":"/tmp/a.wav"}})", &backend);
  check(response.status == 400 && contains(response.body, "multiple images"),
        "multiple images remain explicit 400 even with audio (T35 owns multi-image interleaving)");
  response = post(R"({"input":[{"image":"/tmp/a.png"},{"image":"/tmp/b.png"},{"audio":"/tmp/a.wav"}]})", &backend);
  check(response.status == 400 && contains(response.body, "multiple images"),
        "multiple image parts remain explicit 400 in T38");
  response = post(R"({"input":{"audio":["/tmp/a.wav","/tmp/b.wav"],"image":"/tmp/a.png"}})", &backend);
  check(response.status == 400 && contains(response.body, "multiple audio"), "multiple audio values remain explicit 400");
  response = post(R"({"input":[{"video":"/tmp/a.mp4"},{"video":"/tmp/b.mp4"},{"image":"/tmp/a.png"}]})", &backend);
  check(response.status == 400 && contains(response.body, "multiple videos"), "multiple videos remain explicit 400");
  response = post(R"({"input":{"video":"/tmp/a.mp4","audio":"/tmp/a.wav","use_audio_in_video":true}})", &backend);
  check(response.status == 400 && contains(response.body, "use_audio_in_video") && contains(response.body, "omit"),
        "use_audio_in_video=true with separate audio is rejected explicitly");
  response = post(R"({"input":[{"video":"/tmp/a.mp4"},{"audio":"/tmp/a.wav","use_audio_in_video":true}]})", &backend);
  check(response.status == 400 && contains(response.body, "requires a 'video' field"),
        "use_audio_in_video on a non-video part is rejected");
  response = post(R"({"input":{"text":"hi","use_audio_in_video":false}})", &backend);
  check(response.status == 400 && contains(response.body, "requires a 'video' field"),
        "use_audio_in_video without a video field is rejected");
  response = post(R"({"messages":[{"role":"user","content":[{"type":"audio","audio":"/tmp/a.wav"}]}]})", &backend);
  check(response.status == 400 && contains(response.body, "unsupported content part type"),
        "non-image media parts inside messages remain explicit 400 (T43b boundary; T35 supports messages images)");
  check(backend.calls == calls_before, "all scope-boundary rejections avoided backend dispatch");

  // Missing tower 501 and rejection classification propagate for mixed requests.
  backend.kind = ghostane::EmbedResultKind::kNotImplemented;
  backend.error_message = "audio input is not available: this model instance has no audio resources";
  response = post(R"({"input":{"image":"/tmp/a.png","audio":"/tmp/a.wav"}})", &backend);
  check(response.status == 501 && contains(response.body, "audio input is not available"),
        "missing tower on a mixed request maps to explicit HTTP 501");
  backend.kind = ghostane::EmbedResultKind::kRejected;
  backend.error_message = "multimodal input is too long: 571 evaluated tokens exceeds the configured 512-token context limit";
  response = post(R"({"input":{"image":"/tmp/a.png","audio":"/tmp/a.wav"}})", &backend);
  check(response.status == 400 && contains(response.body, "too long") && !contains(response.body, "\"data\""),
        "backend over-budget rejection maps to HTTP 400 without partial data");
  backend.kind = ghostane::EmbedResultKind::kOk;
  backend.error_message.clear();
  response = post(R"({"input":{"image":"/tmp/a.png","audio":"/tmp/a.wav"}})", &backend);
  check(response.status == 200 && contains(response.body, "\"truncated\":false") &&
            contains(response.body, "\"function\":\"embed_768\"") &&
            contains(response.body, "\"original_tokens\":571") &&
            contains(response.body, "\"prompt_tokens\":571"),
        "valid mixed request recovers after rejections and reports shared-context observables");
  backend.truncated = true;
  backend.token_count = 510;
  backend.original_token_count = 571;
  response = post(R"({"input":{"image":"/tmp/a.png","audio":"/tmp/a.wav"}})", &backend);
  check(response.status == 200 && contains(response.body, "\"truncated\":true") &&
            contains(response.body, "\"original_tokens\":571") && contains(response.body, "\"prompt_tokens\":510"),
        "explicit truncation reports evaluated prompt_tokens and original_tokens for shared media context");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  test_canonical_mixed_prompts();
  test_audio_in_video_prompt();
  test_validation_and_boundaries();
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}
