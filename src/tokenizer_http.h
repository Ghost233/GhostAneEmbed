#pragma once

#include <optional>

#include "http_server.h"
#include "tokenizer.h"

namespace ghostane {

// Serves POST /tokenize and POST /detokenize. Returns std::nullopt when the
// request path is not a tokenizer endpoint. tokenizer may be null when the
// service was started without -m; the endpoints then answer 503.
std::optional<HttpResponse> handle_tokenizer_request(const HttpRequest &request,
                                                     const GemmaTokenizer *tokenizer);

}  // namespace ghostane
