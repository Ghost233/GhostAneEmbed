#include "cli.h"

#include "utf8.h"

#include <charconv>
#include <cctype>
#include <system_error>

#include "http_auth.h"

#ifndef GHOSTANE_VERSION
#define GHOSTANE_VERSION "0.0.0"
#endif

namespace ghostane {
namespace {

bool parse_port(const std::string &value, std::uint16_t *port) {
  unsigned parsed = 0;
  const char *const begin = value.data();
  const char *const end = begin + value.size();
  const auto [position, error] = std::from_chars(begin, end, parsed);
  if (error != std::errc() || position != end || parsed < 1 || parsed > 65535) return false;
  *port = static_cast<std::uint16_t>(parsed);
  return true;
}

bool parse_bounded_int(const std::string &value, int low, int high, int *out) {
  int parsed = 0;
  const char *const begin = value.data();
  const char *const end = begin + value.size();
  const auto [position, error] = std::from_chars(begin, end, parsed);
  if (error != std::errc() || position != end || parsed < low || parsed > high) return false;
  *out = parsed;
  return true;
}

bool parse_chunk_sizes(const std::string &value, std::vector<int> *sizes) {
  sizes->clear();
  if (value.empty()) return false;
  std::size_t start = 0;
  while (start <= value.size()) {
    const std::size_t comma = value.find(',', start);
    const std::string item = value.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
    int parsed = 0;
    if (!parse_bounded_int(item, 1, 32768, &parsed)) return false;
    sizes->push_back(parsed);
    if (comma == std::string::npos) break;
    start = comma + 1;
  }
  return !sizes->empty();
}

// T39b --idle-unload-seconds: positive integer seconds enables the idle timer;
// off/disabled/none/0 explicitly disable it. Negative, fractional, empty and
// out-of-range values are usage errors (exit code 2).
bool parse_idle_unload_seconds(const std::string &value, int *seconds) {
  if (value.empty()) return false;
  std::string lowered = value;
  for (char &c : lowered) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (lowered == "off" || lowered == "disabled" || lowered == "none" || lowered == "0") {
    *seconds = 0;
    return true;
  }
  int parsed = 0;
  if (!parse_bounded_int(value, 1, kMaxTimeoutSeconds, &parsed)) return false;
  *seconds = parsed;
  return true;
}

// T04 alias contract: a non-empty instance name with no control characters,
// line/paragraph separators or malformed UTF-8. Spaces are allowed inside a
// name (matched literally), but an all-space value counts as empty. Reuses
// the existing strict UTF-8 decoder from utf8.h.
bool validate_alias(const std::string &value, std::string *error) {
  auto fail = [&](const std::string &message) {
    if (error) *error = message;
    return false;
  };
  if (value.empty()) return fail("invalid value for '--alias': alias must not be empty");
  if (!utf8::is_valid(value)) {
    return fail("invalid value for '--alias': alias is not valid UTF-8");
  }
  bool has_name_character = false;
  std::size_t pos = 0;
  while (pos < value.size()) {
    const char32_t codepoint = utf8::next_code_point(value, pos);
    if (codepoint <= 0x1F || codepoint == 0x7F || (codepoint >= 0x80 && codepoint <= 0x9F) ||
        codepoint == 0x2028 || codepoint == 0x2029) {
      return fail("invalid value for '--alias': alias must not contain control characters or line breaks");
    }
    if (codepoint != ' ') has_name_character = true;
  }
  if (!has_name_character) {
    return fail("invalid value for '--alias': alias must not be empty or whitespace-only");
  }
  return true;
}

// True when text repeats any already-parsed key; such text must never be echoed.
bool contains_configured_key(const std::string &text, const std::vector<std::string> &keys) {
  for (const std::string &key : keys) {
    if (!key.empty() && text.find(key) != std::string::npos) return true;
  }
  return false;
}

}  // namespace

CliParseResult parse_cli(const std::vector<std::string> &args) {
  CliParseResult result;
  for (std::size_t index = 0; index < args.size(); ++index) {
    const std::string &argument = args[index];
    if (argument == "-h" || argument == "--help") {
      result.options.show_help = true;
    } else if (argument == "--version") {
      result.options.show_version = true;
    } else if (argument == "--self-check") {
      result.options.self_check = true;
    } else if (argument == "--pack-only") {
      result.options.pack_only = true;
    } else if (argument == "--coreai-cache" || argument.rfind("--coreai-cache=", 0) == 0) {
      if (result.options.coreai_cache) {
        result.error = "option '--coreai-cache' cannot be given more than once";
        return result;
      }
      std::string value;
      if (argument == "--coreai-cache") {
        if (index + 1 >= args.size() || args[index + 1].empty()) {
          result.error = "option '--coreai-cache' requires a value (status|prepare|rebuild|clear)";
          return result;
        }
        value = args[++index];
      } else {
        value = argument.substr(std::string("--coreai-cache=").size());
      }
      if (value != "status" && value != "prepare" && value != "rebuild" && value != "clear") {
        result.error = "invalid value for '--coreai-cache': '" + value +
                       "' (expected status, prepare, rebuild or clear)";
        return result;
      }
      result.options.coreai_cache = true;
      result.options.coreai_cache_action = value;
    } else if (argument == "--ane-segment") {
      result.options.ane_segment = true;
    } else if (argument == "--embedding" || argument == "--embeddings") {
      result.options.embeddings_flag = true;
    } else if (argument == "-a" || argument == "--alias") {
      if (index + 1 >= args.size() || args[index + 1].empty()) {
        result.error = "option '" + argument + "' requires a value (alias must be non-empty)";
        return result;
      }
      if (!result.options.alias.empty()) {
        result.error = "option '" + argument + "' cannot be given more than once";
        return result;
      }
      const std::string &value = args[++index];
      std::string alias_error;
      if (!validate_alias(value, &alias_error)) {
        result.error = alias_error;
        return result;
      }
      result.options.alias = value;
    } else if (argument == "--metrics") {
      result.options.metrics = true;
    } else if (argument == "--preload-all" || argument == "--preload-modalities") {
      if (result.options.preload_all_explicit) {
        result.error = "option '--preload-all' / '--preload-modalities' cannot be given more than once";
        return result;
      }
      result.options.preload_all = true;
      result.options.preload_all_explicit = true;
    } else if (argument == "--idle-unload-seconds" || argument == "--modality-idle-timeout" ||
               argument.rfind("--idle-unload-seconds=", 0) == 0 ||
               argument.rfind("--modality-idle-timeout=", 0) == 0) {
      if (result.options.modality_idle_timeout_explicit) {
        result.error = "option '--idle-unload-seconds' / '--modality-idle-timeout' cannot be given more than once";
        return result;
      }
      std::string value;
      if (argument == "--idle-unload-seconds" || argument == "--modality-idle-timeout") {
        if (index + 1 >= args.size() || args[index + 1].empty()) {
          result.error = "option '" + argument + "' requires a value";
          return result;
        }
        value = args[++index];
      } else {
        const std::size_t equals = argument.find('=');
        value = argument.substr(equals + 1);
        if (value.empty()) {
          result.error = "option '" + argument.substr(0, equals) + "' requires a non-empty value";
          return result;
        }
      }
      int parsed_seconds = 0;
      if (!parse_idle_unload_seconds(value, &parsed_seconds)) {
        result.error = "invalid value for '--idle-unload-seconds': '" + value +
                       "' (expected 'off', 'disabled', 'none', '0' or positive integer seconds 1-86400)";
        return result;
      }
      result.options.modality_idle_timeout_seconds = parsed_seconds;
      result.options.modality_idle_timeout_explicit = true;
    } else if (argument == "-np" || argument == "--parallel") {
      if (index + 1 >= args.size() || args[index + 1].empty()) {
        result.error = "option '" + argument + "' requires a value";
        return result;
      }
      if (result.options.parallel_explicit) {
        result.error = "option '--parallel' cannot be given more than once";
        return result;
      }
      const std::string &value = args[++index];
      if (!parse_bounded_int(value, kMinParallelism, kMaxParallelism, &result.options.parallelism)) {
        result.error = "invalid value for '--parallel': '" + value + "' (expected integer 1-64)";
        return result;
      }
      result.options.parallel_explicit = true;
    } else if (argument == "--chunk-state-check") {
      if (index + 1 >= args.size() || args[index + 1].empty()) {
        result.error = "option '--chunk-state-check' requires a value";
        return result;
      }
      result.options.chunk_state_check = args[++index];
    } else if (argument == "--ane-quant") {
      if (index + 1 >= args.size() || args[index + 1].empty()) {
        result.error = "option '--ane-quant' requires a value";
        return result;
      }
      if (result.options.ane_quant_explicit) {
        result.error = "option '--ane-quant' cannot be given more than once";
        return result;
      }
      const std::string &value = args[++index];
      const AneQuantParseResult quant = parse_ane_quant_mode(value);
      if (!quant.ok()) {
        result.error = quant.error;
        result.error_exit_code =
            quant.status == AneQuantParseStatus::kUnsupported ? 1 : 2;
        return result;
      }
      result.options.ane_quant = quant.mode;
      result.options.ane_quant_explicit = true;
    } else if (argument == "--ane-quant-records") {
      if (index + 1 >= args.size() || args[index + 1].empty()) {
        result.error = "option '--ane-quant-records' requires a value";
        return result;
      }
      if (result.options.ane_quant_records_explicit) {
        result.error = "option '--ane-quant-records' cannot be given more than once";
        return result;
      }
      result.options.ane_quant_records = args[++index];
      result.options.ane_quant_records_explicit = true;
    } else if (argument == "--allow-truncate") {
      result.options.allow_truncate = true;
    } else if (argument == "-c" || argument == "--ctx-size" || argument.rfind("--ctx-size=", 0) == 0 ||
               argument.rfind("-c=", 0) == 0 || (argument.size() > 2 && argument.rfind("-c", 0) == 0)) {
      if (result.options.ctx_size_explicit) {
        result.error = "option '-c' / '--ctx-size' cannot be given more than once";
        return result;
      }
      std::string value;
      if (argument == "-c" || argument == "--ctx-size") {
        if (index + 1 >= args.size() || args[index + 1].empty()) {
          result.error = "option '" + argument + "' requires a value";
          return result;
        }
        value = args[++index];
      } else if (argument.rfind("--ctx-size=", 0) == 0) {
        value = argument.substr(std::string("--ctx-size=").size());
      } else if (argument.rfind("-c=", 0) == 0) {
        value = argument.substr(std::string("-c=").size());
      } else {
        value = argument.substr(2);
      }
      if (value.empty()) {
        result.error = "option '-c' / '--ctx-size' requires a value";
        return result;
      }
      int parsed_ctx = 0;
      if (!parse_bounded_int(value, 0, kMaxContextTokens, &parsed_ctx)) {
        result.error = "invalid value for '-c' / '--ctx-size': '" + value +
                       "' (expected integer 0-" + std::to_string(kMaxContextTokens) +
                       "; 0 selects the model default)";
        return result;
      }
      result.options.ctx_size = static_cast<std::size_t>(parsed_ctx);
      result.options.ctx_size_explicit = true;
    } else if (argument == "--pooling" || argument.rfind("--pooling=", 0) == 0) {
      std::string value;
      if (argument == "--pooling") {
        if (index + 1 >= args.size() || args[index + 1].empty()) {
          result.error = "option '--pooling' requires a value";
          return result;
        }
        value = args[++index];
      } else {
        value = argument.substr(std::string("--pooling=").size());
        if (value.empty()) {
          result.error = "option '--pooling' requires a non-empty value";
          return result;
        }
      }
      if (result.options.pooling_explicit) {
        result.error = "option '--pooling' cannot be given more than once";
        return result;
      }
      const PoolingParseResult pooling = parse_pooling_mode(value);
      if (!pooling.ok()) {
        result.error = pooling.error;
        result.error_exit_code = 2;
        return result;
      }
      result.options.pooling = pooling.mode;
      result.options.pooling_explicit = true;
    } else if (argument == "--api-key" || argument.rfind("--api-key=", 0) == 0) {
      std::string value;
      if (argument == "--api-key") {
        if (index + 1 >= args.size() || args[index + 1].empty() || args[index + 1][0] == '-') {
          result.error =
              "option '--api-key' requires a non-empty value (use --api-key=<key> if the key starts with '-')";
          return result;
        }
        value = args[++index];
      } else {
        value = argument.substr(std::string("--api-key=").size());
        if (value.empty()) {
          result.error = "option '--api-key' requires a non-empty value";
          return result;
        }
      }
      if (!is_valid_api_key(value)) {
        // Never echo the supplied value: it is key material.
        result.error =
            "invalid value for '--api-key': keys must be non-empty single tokens without whitespace "
            "or control characters";
        return result;
      }
      result.options.api_keys.push_back(value);
    } else if (argument == "--api-key-file" || argument.rfind("--api-key-file=", 0) == 0) {
      if (!result.options.api_key_file.empty()) {
        result.error = "option '--api-key-file' cannot be given more than once";
        return result;
      }
      std::string value;
      if (argument == "--api-key-file") {
        if (index + 1 >= args.size() || args[index + 1].empty()) {
          result.error = "option '--api-key-file' requires a non-empty value";
          return result;
        }
        value = args[++index];
      } else {
        value = argument.substr(std::string("--api-key-file=").size());
        if (value.empty()) {
          result.error = "option '--api-key-file' requires a non-empty value";
          return result;
        }
      }
      result.options.api_key_file = value;
    } else if (argument == "--host" || argument == "--port" || argument == "-m" || argument == "--model" ||
               argument == "-mm" || argument == "--mmproj" ||
               argument == "--audio-mmproj" ||
               argument == "-to" || argument == "--timeout" ||
               argument == "--reference-dir" || argument == "--self-check-output" || argument == "--cache-dir" ||
               argument == "--chunk-size" || argument == "--chunk-sizes" ||
               argument == "--chunk-reference-dir") {
      if (index + 1 >= args.size() || args[index + 1].empty()) {
        result.error = "option '" + argument + "' requires a value";
        return result;
      }
      const std::string &value = args[++index];
      if (argument == "--host") {
        result.options.host = value;
      } else if (argument == "--port") {
        if (!parse_port(value, &result.options.port)) {
          result.error = "invalid value for '--port': '" + value + "' (expected 1-65535)";
          return result;
        }
      } else if (argument == "-to" || argument == "--timeout") {
        if (result.options.timeout_explicit) {
          result.error = "option '--timeout' cannot be given more than once";
          return result;
        }
        if (!parse_bounded_int(value, kMinTimeoutSeconds, kMaxTimeoutSeconds,
                               &result.options.timeout_seconds)) {
          result.error = "invalid value for '--timeout': '" + value +
                         "' (expected positive integer seconds 1-86400)";
          return result;
        }
        result.options.timeout_explicit = true;
      } else if (argument == "-m" || argument == "--model") {
        if (!result.options.model.empty()) {
          result.error = "option '" + argument + "' cannot be given more than once";
          return result;
        }
        result.options.model = value;
      } else if (argument == "--reference-dir") {
        result.options.reference_dir = value;
      } else if (argument == "--self-check-output") {
        result.options.self_check_output = value;
      } else if (argument == "--cache-dir") {
        result.options.cache_dir = value;
      } else if (argument == "-mm" || argument == "--mmproj") {
        if (!result.options.mmproj.empty()) {
          result.error = "option '--mmproj' cannot be given more than once";
          return result;
        }
        result.options.mmproj = value;
      } else if (argument == "--audio-mmproj") {
        if (!result.options.audio_mmproj.empty()) {
          result.error = "option '--audio-mmproj' cannot be given more than once";
          return result;
        }
        result.options.audio_mmproj = value;
      } else if (argument == "--chunk-size") {
        if (!parse_bounded_int(value, 1, 32768, &result.options.chunk_size)) {
          result.error = "invalid value for '--chunk-size': '" + value + "' (expected 1-32768)";
          return result;
        }
      } else if (argument == "--chunk-sizes") {
        if (!parse_chunk_sizes(value, &result.options.chunk_sizes)) {
          result.error = "invalid value for '--chunk-sizes': '" + value +
                         "' (expected comma-separated positive integers 1-32768)";
          return result;
        }
      } else if (argument == "--chunk-reference-dir") {
        result.options.chunk_reference_dir = value;
      }
    } else if (!argument.empty() && argument[0] == '-') {
      // Unknown options may carry secrets (for example a typo of --api-key=...).
      // Echo only a safe option name and redact any attached value.
      const std::size_t equals = argument.find('=');
      const bool api_key_prefixed = argument.rfind("--api-key", 0) == 0 || argument.rfind("-api-key", 0) == 0;
      if (contains_configured_key(argument, result.options.api_keys)) {
        result.error = "unknown option '<redacted because it repeats a configured API key>'";
      } else if (equals != std::string::npos) {
        result.error = "unknown option '" + argument.substr(0, equals) + "=<redacted>'";
      } else if (api_key_prefixed) {
        result.error = "unknown option '<api-key-prefixed option redacted>'";
      } else {
        result.error = "unknown option '" + argument + "'";
      }
      return result;
    } else {
      result.error = contains_configured_key(argument, result.options.api_keys)
                         ? std::string("unexpected argument '<redacted because it repeats a configured API key>'")
                         : "unexpected argument '" + argument + "'";
      return result;
    }
  }
  if (result.options.show_help || result.options.show_version) return result;
  if ((!result.options.api_keys.empty() || !result.options.api_key_file.empty()) &&
      (result.options.self_check || !result.options.chunk_state_check.empty() ||
       result.options.pack_only)) {
    result.error = "options '--api-key' / '--api-key-file' are only valid in serving mode";
    return result;
  }
  if (result.options.ane_segment && !result.options.self_check) {
    result.error = "option '--ane-segment' is only valid with '--self-check'";
    return result;
  }
  if (result.options.pack_only && result.options.self_check) {
    result.error = "options '--pack-only' and '--self-check' are mutually exclusive";
    return result;
  }
  if (result.options.coreai_cache) {
    if (result.options.self_check || result.options.pack_only || !result.options.chunk_state_check.empty()) {
      result.error = "option '--coreai-cache' cannot be combined with '--self-check', '--pack-only' or '--chunk-state-check'";
      return result;
    }
    if (result.options.model.empty()) {
      result.error = "option '--coreai-cache' requires '-m' / '--model <absolute-gguf-path>'";
      return result;
    }
    if (result.options.model.front() != '/') {
      result.error = "option '--coreai-cache' requires an absolute GGUF path for '--model'";
      return result;
    }
    if (result.options.allow_truncate) {
      result.error = "option '--allow-truncate' is not valid with '--coreai-cache'";
      return result;
    }
    if (!result.options.api_keys.empty() || !result.options.api_key_file.empty()) {
      result.error = "options '--api-key' / '--api-key-file' are only valid in serving mode";
      return result;
    }
    if (result.options.ane_quant_explicit || result.options.ane_quant_records_explicit ||
        result.options.pooling_explicit) {
      result.error = "options '--ane-quant', '--ane-quant-records' and '--pooling' are only valid in serving mode";
      return result;
    }
  }
  if ((result.options.ctx_size_explicit || result.options.allow_truncate) &&
      (result.options.self_check || !result.options.chunk_state_check.empty() || result.options.pack_only)) {
    result.error = "options '-c' / '--ctx-size' and '--allow-truncate' are only valid in serving mode";
    return result;
  }
  if (result.options.coreai_cache) return result;
  const bool chunk_state_mode = !result.options.chunk_state_check.empty();
  if (result.options.pack_only && chunk_state_mode) {
    result.error = "options '--pack-only' and '--chunk-state-check' are mutually exclusive";
    return result;
  }
  if (result.options.ane_quant_records_explicit &&
      (result.options.self_check || chunk_state_mode || result.options.pack_only)) {
    result.error = "option '--ane-quant-records' is only valid in serving mode";
    return result;
  }
  if (result.options.ane_quant_explicit &&
      (result.options.self_check || chunk_state_mode)) {
    result.error = "option '--ane-quant' is only valid in serving mode";
    return result;
  }
  if (result.options.pooling_explicit && (result.options.self_check || chunk_state_mode)) {
    result.error = "option '--pooling' is only valid in serving mode";
    return result;
  }
  if (result.options.self_check && chunk_state_mode) {
    result.error = "options '--self-check' and '--chunk-state-check' are mutually exclusive";
    return result;
  }
  if (result.options.self_check) {
    if (result.options.model.empty()) {
      result.error = "option '--self-check' requires '-m' / '--model <model-dir>'";
      return result;
    }
    if (!result.options.chunk_sizes.empty() || !result.options.chunk_reference_dir.empty()) {
      result.error = "options '--chunk-sizes' / '--chunk-reference-dir' are only valid with '--chunk-state-check'";
      return result;
    }
    // T12: --cache-dir is allowed with --self-check so the Gemma Core ML
    // self-check can select its compiled-model cache root (the WeMM CPU path
    // rejects it at runtime because it does not use a compiled cache).
    if (result.options.embeddings_flag) {
      result.error = "option '--embedding' / '--embeddings' is only valid in serving mode";
      return result;
    }
    if (!result.options.mmproj.empty()) {
      result.error = "option '--mmproj' is only valid in serving mode";
      return result;
    }
    if (!result.options.audio_mmproj.empty()) {
      result.error = "option '--audio-mmproj' is only valid in serving mode";
      return result;
    }
    if (!result.options.alias.empty()) {
      result.error = "option '--alias' is only valid in serving mode";
      return result;
    }
    if (result.options.metrics) {
      result.error = "option '--metrics' is only valid in serving mode";
      return result;
    }
    if (result.options.preload_all) {
      result.error = "option '--preload-all' is only valid in serving mode";
      return result;
    }
    if (result.options.modality_idle_timeout_explicit) {
      result.error = "option '--idle-unload-seconds' is only valid in serving mode";
      return result;
    }
    if (result.options.parallel_explicit) {
      result.error = "option '-np' / '--parallel' is only valid in serving mode";
      return result;
    }
  } else if (chunk_state_mode) {
    if (result.options.model.empty()) {
      result.error = "option '--chunk-state-check' requires '-m' / '--model <model-dir>'";
      return result;
    }
    if (result.options.chunk_sizes.empty()) {
      result.error = "option '--chunk-state-check' requires '--chunk-sizes <n[,n...]>'";
      return result;
    }
    if (!result.options.reference_dir.empty()) {
      result.error = "option '--reference-dir' is only valid with '--self-check'";
      return result;
    }
    if (result.options.chunk_size != 0) {
      result.error = "option '--chunk-size' is only valid with '--self-check'";
      return result;
    }
    if (!result.options.cache_dir.empty()) {
      result.error = "option '--cache-dir' is only valid in serving mode";
      return result;
    }
    if (result.options.embeddings_flag) {
      result.error = "option '--embedding' / '--embeddings' is only valid in serving mode";
      return result;
    }
    if (!result.options.mmproj.empty()) {
      result.error = "option '--mmproj' is only valid in serving mode";
      return result;
    }
    if (!result.options.audio_mmproj.empty()) {
      result.error = "option '--audio-mmproj' is only valid in serving mode";
      return result;
    }
    if (!result.options.alias.empty()) {
      result.error = "option '--alias' is only valid in serving mode";
      return result;
    }
    if (result.options.metrics) {
      result.error = "option '--metrics' is only valid in serving mode";
      return result;
    }
    if (result.options.preload_all) {
      result.error = "option '--preload-all' is only valid in serving mode";
      return result;
    }
    if (result.options.modality_idle_timeout_explicit) {
      result.error = "option '--idle-unload-seconds' is only valid in serving mode";
      return result;
    }
    if (result.options.parallel_explicit) {
      result.error = "option '-np' / '--parallel' is only valid in serving mode";
      return result;
    }
  } else if (result.options.pack_only) {
    if (result.options.model.empty()) {
      result.error = "option '--pack-only' requires '-m' / '--model <model-path>'";
      return result;
    }
    if (!result.options.reference_dir.empty()) {
      result.error = "option '--reference-dir' is only valid with '--self-check'";
      return result;
    }
    if (!result.options.self_check_output.empty()) {
      result.error = "option '--self-check-output' is only valid with '--self-check'";
      return result;
    }
    if (result.options.chunk_size != 0) {
      result.error = "option '--chunk-size' is only valid with '--self-check'";
      return result;
    }
    if (!result.options.chunk_sizes.empty() || !result.options.chunk_reference_dir.empty()) {
      result.error = "options '--chunk-sizes' / '--chunk-reference-dir' are only valid with '--chunk-state-check'";
      return result;
    }
    if (result.options.embeddings_flag) {
      result.error = "option '--embedding' / '--embeddings' is only valid in serving mode";
      return result;
    }
    if (result.options.metrics) {
      result.error = "option '--metrics' is only valid in serving mode";
      return result;
    }
    if (!result.options.alias.empty()) {
      result.error = "option '--alias' is only valid in serving mode";
      return result;
    }
    if (result.options.parallel_explicit) {
      result.error = "option '-np' / '--parallel' is only valid in serving mode";
      return result;
    }
    if (result.options.pooling_explicit) {
      result.error = "option '--pooling' is only valid in serving mode";
      return result;
    }
    if (result.options.preload_all) {
      result.error = "option '--preload-all' is only valid in serving mode";
      return result;
    }
    if (result.options.modality_idle_timeout_explicit) {
      result.error = "option '--idle-unload-seconds' is only valid in serving mode";
      return result;
    }
  } else {
    if (!result.options.reference_dir.empty()) {
      result.error = "option '--reference-dir' is only valid with '--self-check'";
      return result;
    }
    if (!result.options.self_check_output.empty()) {
      result.error = "option '--self-check-output' is only valid with '--self-check'";
      return result;
    }
    if (result.options.chunk_size != 0) {
      result.error = "option '--chunk-size' is only valid with '--self-check'";
      return result;
    }
    if (!result.options.chunk_sizes.empty() || !result.options.chunk_reference_dir.empty()) {
      result.error = "options '--chunk-sizes' / '--chunk-reference-dir' are only valid with '--chunk-state-check'";
      return result;
    }
    if (!result.options.mmproj.empty() && result.options.model.empty()) {
      result.error = "option '--mmproj' requires '-m' / '--model' naming a text model or WeMM GGUF text pack";
      return result;
    }
    if (!result.options.audio_mmproj.empty() && result.options.model.empty()) {
      result.error = "option '--audio-mmproj' requires '-m' / '--model' naming a WeMM GGUF text pack";
      return result;
    }
  }
  return result;
}

std::string help_text() {
  return std::string(kProgramName) + " " + GHOSTANE_VERSION +
         " - ANE-first native multimodal embedding service\n"
         "\n"
         "Usage: " + kProgramName + " [options]\n"
         "\n"
         "Options:\n"
         "  --coreai-cache <action>    Manage macOS 27+ Core AI persistent cache for EmbeddingGemma 2\n"
         "                             F16 GGUF text buckets (status|prepare|rebuild|clear). Prints\n"
         "                             sanitized progress to stderr and a single JSON line to stdout.\n"
         "  -m, --model <path>         Model path (read-only): EmbeddingGemma 2 GGUF file in serving\n"
         "                             mode (prepares text graphs up to -c/--ctx-size before readiness),\n"
         "                             a compatible Core ML package directory (EmbeddingGemma2Text.mlpackage,\n"
         "                             embeddings.bf16, tokenizer.json) for real EmbeddingGemma 2 text\n"
         "                             embeddings up to 8192 tokens (lazy length buckets, -c/--ctx-size),\n"
         "                             or an official read-only EmbeddingGemma 2 safetensors directory\n"
         "                             (config.json, model.safetensors, tokenizer.json; auto-detected):\n"
         "                             or an MLX quantized EmbeddingGemma 2 directory (config.json with\n"
         "                             quantization: affine bits 2/3/4/5/6/8 group_size 32/64/128 with\n"
         "                             scales/biases, mxfp4/mxfp8 group_size 32 with UE8M0 U8 shared\n"
         "                             scales and no biases, or nvfp4 bits=4 group_size=16 with FP8 E4M3FN\n"
         "                             U8 group scales, no biases and optional per-module F32 global_scale;\n"
         "                             per-module false/true/mode/global_scale overrides;\n"
         "                             packed U32 model.safetensors, tokenizer.json; auto-detected):\n"
         "                             native C++/ObjC++ conversion emits EmbeddingGemma2Text.mlpackage\n"
         "                             + external embeddings.bf16 into the content-addressed cache and\n"
         "                             checks FP16 overflow/non-finite weights (no Python required);\n"
         "                             complete F16/BF16/Q8_0, K-quant Q2_K..Q6_K or UD mixed GGUF\n"
         "                             files (per-tensor F32/F16/BF16/Q8_0/K/IQ4_NL/IQ4_XS) load\n"
         "                             the native text trunk via read-only mmap and native block\n"
         "                             dequantization (no Python), optionally paired with companion\n"
         "                             vision/audio media packages; UD recipes report a mixed\n"
         "                             ud-mixed-<types>-gguf source_dtype in cache keys, /props\n"
         "                             and Gemma GGUF IndexSignature,\n"
         "                             a WeMM-Embedding-Omni-0.9B directory (config.json, model.safetensors,\n"
         "                             tokenizer.json; auto-detected) or a single read-only WeMM GGUF\n"
         "                             text pack file such as language-Q6_K.gguf (general.architecture\n"
         "                             qwen35 + wemm.embedding_token_id + tokenizer.ggml.* metadata;\n"
         "                             F16/BF16/F32 unquantized tensors and Q8_0/Q2_K..Q6_K per-tensor\n"
         "                             quantized tensors read through O_RDONLY mmap, no Python) for\n"
         "                             the native 24-layer ANE text service (wemm-embedding-omni-0.9b,\n"
         "                             64-token short bucket, 1024-d), or official model directory\n"
         "                             when combined with --self-check.\n"
         "      --embedding             Compatibility flag (llama-server); embeddings are always enabled\n"
         "      --embeddings            Compatibility flag; equivalent to --embedding and omitting it.\n"
         "  -mm, --mmproj <path>       Explicit media resource path: EmbeddingGemma 2 companion media\n"
         "                             package or directory (EmbeddingGemma2Vision.mlpackage +\n"
         "                             position_embeddings.f16, EmbeddingGemma2Audio.mlpackage, or\n"
         "                             a directory with both towers), or paired with a WeMM GGUF\n"
         "                             text pack, a read-only WeMM vision mmproj.gguf or audio.gguf.\n"
         "                             For EmbeddingGemma 2: when omitted, companion packages in\n"
         "                             the -m directory (or beside a GGUF text pack) are\n"
         "                             auto-discovered; GGUF media sources bind into IndexSignature,\n"
         "                             missing towers return 501, and wrong/corrupt packages fail.\n"
         "                             When -m is an official read-only EmbeddingGemma 2 safetensors\n"
         "                             directory without a vision pack, native C++/ObjC++ detection of\n"
         "                             vision_tower/embed_vision weights auto-converts one content-\n"
         "                             addressed FP16 multi-function package (vision_280 for images,\n"
         "                             vision_140 for video frames) plus position_embeddings.f16\n"
         "                             (no Python); warm restarts reuse the generated package and\n"
         "                             compiled cache with compile_calls=0, source changes invalidate\n"
         "                             both entries, and text-only sources stay vision-unavailable\n"
         "                             (image/video requests return explicit HTTP 501).\n"
         "                             The vision tower stays unloaded at startup and is compiled,\n"
         "                             cached and loaded lazily on the first image/video request.\n"
         "                             For a WeMM GGUF text pack (-m language-*.gguf), --mmproj\n"
         "                             instead names a separate read-only WeMM-0.9B clip vision\n"
         "                             projection GGUF (general.architecture=clip, general.type=\n"
         "                             mmproj, clip.has_vision_encoder=true, clip.projector_type=\n"
         "                             qwen3vl_merger; official F16/F32 or per-tensor Q8_0/K-quant).\n"
         "                             It is mmap-read O_RDONLY, validates the 12-block 768-d vision\n"
         "                             geometry, [0.5,0.5,0.5] normalization and exact 154-GGUF /\n"
         "                             153-canonical tensor inventory; mismatched architecture,\n"
         "                             missing/extra/duplicate/corrupt/wrong-type tensors exit 1\n"
         "                             before ANE work. The vision tower runs CPU FP32 (never\n"
         "                             claimed on ANE/GPU); the text trunk stays on private ANE.\n"
         "                             Enables image and video encoding and declares modalities\n"
         "                             [text,image,video] (audio is never claimed); its SHA-256 and\n"
         "                             source metadata are reported in vision_source and fingerprinted\n"
         "                             into weight_source_sha256 / IndexSignatures. --mmproj is rejected\n"
         "                             for WeMM safetensors directories and without a text pack.\n"
         "      --audio-mmproj <path>  WeMM GGUF text pack only: explicit read-only WeMM audio GGUF\n"
         "                             projection resource (audio.gguf, general.architecture=wemm_audio,\n"
         "                             exact 244-tensor Whisper-12 + Q-Former audio tower loaded as\n"
         "                             CPU FP32). Alone it is equivalent to -mm/--mmproj <audio.gguf>.\n"
         "                             Paired with -mm/--mmproj <vision.gguf>, both companions mount\n"
         "                             together on one WeMM GGUF text pack (dual companion mounting):\n"
         "                             --mmproj must be the clip vision mmproj and --audio-mmproj\n"
         "                             must be the wemm_audio resource; mismatched kinds, a second\n"
         "                             audio resource, duplicates, corrupt/missing resources or\n"
         "                             non-WeMM-GGUF sources exit 1 before ANE work (duplicate\n"
         "                             --audio-mmproj is a usage error exit 2).\n"
         "  -a, --alias <name>         Instance-scoped model alias for serving mode (optional).\n"
         "                             The alias is this process's exposed external model id: it\n"
         "                             becomes id/model in GET /props and GET /v1/models, the\n"
         "                             model in POST /v1/embeddings responses, and the only\n"
         "                             model name accepted by POST /v1/embeddings. The canonical\n"
         "                             underlying model id stays visible as underlying_model in\n"
         "                             /props and /v1/models (alias is then set to <name>, or to\n"
         "                             \"\" when no alias was given); IndexSignatures always use\n"
         "                             the underlying model id and never change with an alias.\n"
         "                             A request naming any other model is rejected with HTTP 400:\n"
         "                             each process binds one model at startup and never hot-switches\n"
         "                             or loads another model. Empty/whitespace-only values, control\n"
         "                             characters or line breaks, malformed UTF-8 and duplicate\n"
         "                             -a/--alias are usage errors (exit code 2); alias is rejected\n"
         "                             outside serving mode (--self-check / --chunk-state-check).\n"
         "      --cache-dir <dir>       Cache root for compiled Core ML models and WeMM prepared\n"
         "                             weights (<dir>/wemm-ane-fp16 for original/fp16;\n"
         "                             <dir>/wemm-ane-w8a16 for w8a16; <dir>/wemm-ane-w8a8 for w8a8;\n"
         "                             <dir>/wemm-ane-w4a16 for w4a16). Precedence: --cache-dir >\n"
         "                             GHOST_ANE_EMBED_CACHE_DIR > $HOME/Library/Caches/GhostAneEmbed\n"
         "                             (default independent user cache; source model stays read-only)\n"
         "                             Accepted in serving mode and with Gemma Core ML --self-check\n"
         "                             (the offline self-check compiles/loads the same Core ML cache);\n"
         "                             rejected with exit code 2 for --chunk-state-check and WeMM\n"
         "                             CPU --self-check, which do not use a compiled cache.\n"
         "      --ane-quant <mode>      Serving quantization request mode (default: original).\n"
         "                             Implemented modes are 'original', 'fp16', 'auto', 'w8a16', 'w8a8' and 'w4a16':\n"
         "                             original (preserve source values; required dequantization/layout/compile\n"
         "                             conversions only, no proactive second quantization), explicit fp16,\n"
         "                             and explicit auto.\n"
         "                             w8a16 (T29a Core ML EmbeddingGemma 2 official safetensors + T29b WeMM\n"
         "                             private ANE: per-output-channel symmetric int8 weights natively\n"
         "                             dequantized via MIL constexpr_affine_dequantize with fp16 activations,\n"
         "                             separate weight_precision/activation_precision/weight_quantization/weight_storage,\n"
         "                             isolated wemm-ane-w8a16/.w8a16 and Core ML cache entries; Gemma\n"
         "                             prebuilt/GGUF/MLX/mmproj rejected with exit code 1).\n"
         "                             w8a8 (T30a Core ML EmbeddingGemma 2 official safetensors + T30b WeMM\n"
         "                             private ANE: per-output-channel symmetric int8 weights AND native MIL\n"
         "                             quantize(int8)/dequantize(fp16) activations with calibrated static\n"
         "                             per-input-channel symmetric fp16 scales; Core ML uses decomposed\n"
         "                             scalar QDQ + classic main; WeMM uses 96 conv + 3 shared unit-scale\n"
         "                             activation ANE kernels = 99 resident models / 192 evals per request,\n"
         "                             separate weight_precision/activation_precision/activation_quantization/\n"
         "                             weight_storage, effective_profile=w8a8 / ane-w8a8+cpu-fp32 and\n"
         "                             isolated wemm-ane-w8a8/.w8a8 and Core ML cache entries; Gemma\n"
         "                             prebuilt/GGUF/MLX/mmproj rejected with exit code 1).\n"
         "                             w4a16 (T31a Core ML EmbeddingGemma 2 official safetensors + T31b WeMM\n"
         "                             private ANE: signed-int4 nibble-packed per-output-channel symmetric\n"
         "                             weights with one fp16 scale per output channel, natively\n"
         "                             dequantized via MIL constexpr_blockwise_shift_scale with fp16\n"
         "                             activations; Core ML uses single-function classic description/main;\n"
         "                             separate weight_precision=int4-per-output-channel-symmetric,\n"
         "                             activation_precision=fp16, weight_quantization, weight_storage,\n"
         "                             effective_profile=w4a16 / ane-w4a16+cpu-fp32, isolated\n"
         "                             wemm-ane-w4a16/.w4a16 and Core ML cache entries; Gemma\n"
         "                             prebuilt/GGUF/MLX/mmproj rejected with exit code 1). Any unknown\n"
         "                             value, missing value or duplicate option exits with exit code 2. Serving mode only\n"
         "                             (rejected with --self-check / --chunk-state-check).\n"
         "                             auto (T32/T53d) selects only among actual execution profiles\n"
         "                             backed by replayable accuracy/performance measurement\n"
         "                             records for this backend, model, read-only input\n"
         "                             version and (on WeMM) runtime device; without verified\n"
         "                             records it stably falls back\n"
         "                             to the fidelity original path and reports the reason.\n"
         "                             WeMM private ANE implements all four auto candidates:\n"
         "                             ane-fp16+cpu-fp32, ane-w8a16+cpu-fp32, ane-w8a8+cpu-fp32\n"
         "                             and ane-w4a16+cpu-fp32; Core ML keeps its existing\n"
         "                             Gemma auto contract.\n"
         "                             Records are grouped by actual effective_profile, so\n"
         "                             original and fp16 names for the same actual fp16 profile\n"
         "                             count once (one candidate, conservative worst measured\n"
         "                             latency/lowest throughput). Accuracy failures are\n"
         "                             rejected by the common thresholds: FP16 against official\n"
         "                             PyTorch >= 0.999; W8A16/W8A8 against official >= 0.995;\n"
         "                             W4A16 or quantized source against same-source CPU FP32\n"
         "                             dequantized reference >= 0.995. Profiles not implemented\n"
         "                             by this build are excluded. Selection is fastest by\n"
         "                             highest measured throughput, ties broken by lower p50\n"
         "                             latency then effective_profile name.\n"
         "                             requested_quant stays auto and effective_profile reports\n"
         "                             the actual execution profile. Startup log, GET /props,\n"
         "                             GET /v1/models and POST /v1/embeddings report\n"
         "                             quant_selection {decision, reason, detail, input_version, device,\n"
         "                             records_source, records_total, matching_records,\n"
         "                             unique_profiles, selected_profile, qualified_candidates,\n"
         "                             rejected}; fallback reasons include no-records-source,\n"
         "                             no-records, no-matching-records, no-qualified-profiles\n"
         "                             and no-implemented-profiles. The mode is part of Core ML\n"
         "                             cache keys/manifests (requested_quant) and WeMM cache\n"
         "                             keys/index entries; a WeMM auto-selected quantized profile\n"
         "                             executes its real kernels/cache format under the actual\n"
         "                             profile root with requested_quant=auto in its own key/index\n"
         "                             isolated from explicit modes; auto IndexSignatures append\n"
         "                             |requested_quant=auto, isolated from original and fp16.\n"
         "                             T53c: Core ML official read-only safetensors\n"
         "                             sources admit all four actual profiles (fp16,\n"
         "                             w8a16, w8a8, w4a16) to auto selection using\n"
         "                             their real weight/activation policies and\n"
         "                             isolated requested_quant=auto cache entries and\n"
         "                             IndexSignatures; prebuilt Core ML packages and\n"
         "                             GGUF/MLX sources keep the honest fp16 fidelity\n"
         "                             range and fall back with profile-not-implemented.\n"
         "                             Records must match the execution device and\n"
         "                             read-only input version; mismatched, inaccurate,\n"
         "                             gate-failed or damaged records are excluded and\n"
         "                             auto falls back to the fidelity fp16 baseline.\n"
         "                             Explicit original/fp16/w8a16/w8a8/w4a16 always\n"
         "                             take precedence and ignore records.\n"
         "      --ane-quant-records <path>  Serving-mode replayable JSON measurement records\n"
         "                             (format GhostAneEmbed|quant-selection-records-v1) consulted\n"
         "                             only by --ane-quant auto; explicit original/fp16 always\n"
         "                             take precedence and ignore records. Missing, unreadable\n"
         "                             or malformed record files fail startup (exit 1); valid\n"
         "                             empty or non-matching records fall back to original and\n"
         "                             report the fallback reason.\n"
          "      --pooling <mode>         Serving mode only (rejected with --self-check /\n"
          "                             --chunk-state-check, exit code 2). Native pooling constraint:\n"
          "                             preserves each model's real pooling semantics and accepts\n"
          "                             only omitted or the model's native llama-server strategy\n"
          "                             name (known vocabulary: none, mean, cls, last, rank).\n"
          "                             EmbeddingGemma 2 (Core ML): native 'mean' pooling\n"
          "                             over all real sequence tokens (<bos>, raw input tokens,\n"
          "                             <eos>), then projection + L2. WeMM-Embedding-Omni-0.9B:\n"
          "                             native 'last' pooling over the final valid token, which\n"
          "                             must be the trailing <embedding> marker (id 248077),\n"
          "                             followed by bf16_prefix normalization. Other known\n"
          "                             strategies (none, cls, rank, or the other model family's\n"
          "                             strategy) change pooling semantics and are rejected\n"
          "                             before model preparation or listening with exit code 1.\n"
          "                             Unknown, missing, empty or duplicate values exit with\n"
          "                             exit code 2. Pooling can never be overridden at\n"
          "                             request time: POST /v1/embeddings accepts omitted or the\n"
          "                             same native 'pooling' value and rejects any other value\n"
          "                             with HTTP 400.\n"
        "      --metrics              Enable Prometheus runtime metrics at GET /metrics (default: disabled).\n"
        "                             GET /slots reports each embedding worker's active request and stage.\n"
        "                             Disabled: GET /metrics returns HTTP 404 explicitly noting that\n"
        "                             --metrics is required, and inference endpoints behave identically.\n"
        "                             Enabled: GET /metrics returns Prometheus text exposition format 0.0.4\n"
        "                             (Content-Type: text/plain; version=0.0.4; charset=utf-8) with request\n"
        "                             counts by normalized endpoint/method/status, actual encoded embedding\n"
        "                             prompt/total token counters from successful responses, request\n"
        "                             processing duration histogram (count/sum/cumulative buckets), current\n"
        "                             in-flight and in-process queue depth gauges, live process RSS from\n"
        "                             mach_task_basic_info and physical footprint from task_vm_info, and\n"
        "                             modality-tower loaded/info/memory/RSS observation fields reserved for\n"
        "                             T39a/T39b load and release verification. /metrics scrapes are\n"
        "                             excluded from request counters. Serving mode only (rejected with\n"
        "                             --self-check / --chunk-state-check).\n"
        "      --preload-all          Serving mode only (rejected with --self-check / --chunk-state-check,\n"
        "                             exit code 2). Explicitly preload every available media modality tower\n"
        "                             (EmbeddingGemma 2 vision/audio and shared multimodal text bucket;\n"
        "                             WeMM-Embedding-Omni vision/audio CPU towers) before /health becomes\n"
        "                             ready, so the first media request performs no tower compile/load.\n"
        "                             Default is disabled: media towers stay unloaded and compile/load\n"
        "                             lazily on first use. --preload-modalities is accepted as a\n"
        "                             compatibility alias; the option may be given at most once.\n"
        "                             Unavailable towers (for example a text-only package or missing\n"
        "                             audio/vision resources) stay explicitly reported as unavailable/no\n"
        "                             and are never claimed loaded or preloaded; a failure preparing an\n"
        "                             available tower fails startup rather than reporting ready. /props,\n"
        "                             /v1/models modality_towers and --metrics loaded/info fields report\n"
        "                             the real lifecycle state.\n"
        "      --idle-unload-seconds <seconds>\n"
        "                             Serving mode only (rejected with --self-check / --chunk-state-check /\n"
        "                             --pack-only, exit code 2). Idle-unload media towers for both model\n"
        "                             families (EmbeddingGemma 2 Core ML vision/audio + shared embed_512;\n"
        "                             WeMM-Embedding-Omni private ANE text trunk keeps running while its\n"
        "                             CPU vision/audio towers are released and lazily reloaded):\n"
        "                             positive integer seconds 1-86400 enable automatic release; 0, off,\n"
        "                             disabled or none disable it (default: disabled, no automatic release).\n"
        "                             --modality-idle-timeout is accepted as a compatibility alias; the\n"
        "                             option may be given at most once. After a full window without any\n"
        "                             media request and with no media request in flight, loaded vision/audio\n"
        "                             towers and the shared multimodal text bucket are released; /props and\n"
        "                             /metrics report loaded=false/state=unloaded (unloading while releasing).\n"
        "                             The text trunk stays online. The next media request reloads lazily from\n"
        "                             the validated compiled cache (compile_calls=0) and returns the same\n"
        "                             vectors; unavailable towers are never claimed loaded or released.\n"
        "                             Missing, empty, non-integer, negative, out-of-range or duplicate values\n"
        "                             exit with code 2.\n"
         "      --api-key <key>         Serving mode only. Require HTTP API key authentication:\n"
         "                             every request except the public GET/HEAD /health probe\n"
         "                             must send 'Authorization: Bearer <key>'. May be repeated\n"
         "                             to configure multiple keys and combined with\n"
         "                             --api-key-file. Keys must be non-empty single tokens without\n"
         "                             whitespace or control characters. Missing/empty/invalid\n"
         "                             values exit with code 2. Key values are never echoed in logs\n"
         "                             or errors; prefer --api-key-file to keep keys out of argv.\n"
         "      --api-key-file <path>   Serving mode only. Load additional API keys from a file, one\n"
         "                             per line; surrounding whitespace/CR/LF is trimmed and empty\n"
         "                             lines or lines starting with '#' are ignored. Missing,\n"
         "                             unreadable, non-regular, empty or invalid-key files fail\n"
         "                             startup with exit code 1 and a diagnostic that never echoes\n"
         "                             key material. When any key is configured, GET/HEAD /health\n"
         "                             stays public (llama-server compatibility) and every other\n"
         "                             request without exactly one valid Authorization: Bearer\n"
         "                             credential receives HTTP 401 with 'WWW-Authenticate: Bearer'\n"
         "                             and JSON body {\"error\":\"missing or invalid API key\"}.\n"
         "      --pack-only            Offline pre-packaging: prepare (convert/compile/publish) the\n"
         "                             reusable model artifacts in the selected cache root, verify\n"
         "                             source and cache-entry integrity, print a structured JSON\n"
         "                             report to stdout and exit without binding or listening on\n"
         "                             any service port. Accepts -m/--model, --cache-dir,\n"
         "                             GHOST_ANE_EMBED_CACHE_DIR, --ane-quant (original/fp16/auto/w8a16/w8a8/w4a16),\n"
         "                             -mm/--mmproj and ignores --host/--port. A complete pack\n"
         "                             is reused directly by a later serving process\n"
         "                             (cache decision=hit action=load compile_calls=0); an\n"
         "                             incomplete or failed source/cache pack exits 1 with a\n"
         "                             status=error valid=false report and leaves no valid\n"
         "                             manifest.json. Media towers stay lazy in serving mode.\n"
         "                             Exit codes: 0 = pack prepared/reused and integrity-verified;\n"
         "                             1 = source validation, conversion, compilation or cache\n"
         "                             verification failed; 2 = usage error.\n"
         "      --self-check           Run offline golden-vector self-check and exit (does not listen):\n"
         "                             WeMM-Embedding-Omni-0.9B CPU FP32 reference, or EmbeddingGemma 2\n"
         "                             Core ML fp16 ML Program (embed_64) on the cpuAndNeuralEngine path\n"
         "      --ane-segment          With --self-check, run the T22 WeMM layer-0 GDN ANE compute\n"
         "                             segment: private AppleNeuralEngine.framework dynamic load,\n"
         "                             MIL 1x1 projections over IOSurface, T20 CPU FP32 GDN\n"
         "                             recurrence reused, output projection on ANE\n"
         "      --reference-dir <dir>  Golden reference directory (default: repo tools/wemm_reference/references\n"
         "                             for WeMM, tools/gemma_embedding_reference/references for Gemma; auto-detected)\n"
         "      --self-check-output <path>  Write the JSON self-check report to <path> (default: stdout)\n"
         "      --chunk-size <tokens>  Run WeMM --self-check cases through chunked stateful execution (1-32768)\n"
         "      --chunk-state-check <cases.json>  Run long-sequence chunk-state continuity check on explicit cases\n"
         "      --chunk-sizes <n[,n...]>  Chunk sizes to exercise with --chunk-state-check (1-32768)\n"
         "      --chunk-reference-dir <dir>  Optional saved official long-sequence vectors for --chunk-state-check\n"
         "      --host <addr>          Listen address (default: 127.0.0.1)\n"
         "      --port <port>          Listen port (default: 8080)\n"
         "  -to, --timeout <seconds>  Per-connection HTTP read/write timeout in seconds\n"
         "                             (positive integer 1-86400, default: 600). Bounds how long\n"
         "                             one accepted client may hold the server while sending\n"
         "                             request headers/body or receiving the response. A slow\n"
         "                             connection that reaches the deadline is closed and logged\n"
         "                             (http_server: connection timeout phase=...) so the next\n"
         "                             request is served; timeout never truncates a normal response.\n"
         "                             Zero, negative, non-integer, out-of-range, missing or\n"
         "                             duplicate values are usage errors and exit code 2.\n"
         "  -c, --ctx-size <n>         Serving context size in tokens. 0 (default) selects the model\n"
         "                             default: WeMM uses config embedding_inference.max_tokens (32768\n"
         "                             for WeMM-Embedding-Omni-0.9B); EmbeddingGemma 2 uses its largest\n"
         "                             supported text bucket (8192 for the full multi-function package;\n"
         "                             64 for an embed_64-only package). Standalone Gemma GGUF defaults\n"
         "                             to 8192. Reachable text buckets are loaded before readiness,\n"
         "                             reusing compiled caches when possible. Explicit integers are\n"
         "                             0-32768 at the CLI; each model rejects values above its real\n"
         "                             maximum at load (WeMM max_tokens, EmbeddingGemma 2 package max).\n"
         "                             WeMM accepts 5-32768 (its native template needs 3 leading tokens\n"
         "                             plus <|im_end|> and trailing <embedding>) and evaluates longer\n"
         "                             text as 64-token chunks carrying GDN state and attention KV cache.\n"
         "                             Inputs longer than the effective context (real evaluated tokens\n"
         "                             including template/markers/task prompt) are rejected with HTTP 400\n"
         "                             reporting the real count and limit; never silently truncated.\n"
         "                             Missing/negative/non-integer/out-of-range/duplicate values or\n"
         "                             use outside serving mode exit with code 2.\n"
         "      --allow-truncate       EmbeddingGemma 2 / WeMM serving: explicitly allow truncating an\n"
         "                             overlong input token sequence to the effective context limit.\n"
         "                             Gemma keeps <bos>/<eos> and leading content tokens; WeMM keeps its\n"
         "                             3-token user-turn prefix plus <|im_end|> and trailing <embedding>\n"
         "                             and drops only content tokens from the tail. usage.prompt_tokens/\n"
         "                             total_tokens report the actual evaluated count and the response\n"
         "                             marks truncated=true with original_tokens; inputs already within\n"
         "                             context are unchanged (truncated=false). Without this flag overlong\n"
         "                             inputs stay HTTP 400. WeMM multimodal prompts (image, audio, video,\n"
         "                             joint video-audio, interleaved image/audio) apply the same policy:\n"
         "                             the native template, paired media markers and media pad tokens are\n"
         "                             protected and only ordinary text tokens are dropped from the tail.\n"
         "                             Gemma ordered multi-image documents use the same protected budget.\n"
         "  -np, --parallel <n>        Maximum number of concurrent POST /v1/embeddings requests\n"
         "                             executed by dispatch worker threads (integer 1-64, default: 1).\n"
         "                             Connections are read/written concurrently on bounded I/O\n"
         "                             threads; fully parsed embedding requests wait in-process for\n"
         "                             one of n dispatch workers, which runs the handler and writes\n"
         "                             the response. With 1 embedding inference is serial; with n>1\n"
         "                             up to n embedding handler lanes execute concurrently (WeMM\n"
         "                             serializes its stateful shared ANE kernels internally).\n"
         "                             /health, /props,\n"
         "                             /v1/models, /tokenize, /detokenize and /metrics run directly\n"
         "                             on connection threads so slow readers and saturated embedding\n"
         "                             lanes never block them. In-flight counts requests currently\n"
         "                             executing in any handler; queue-depth counts only parsed\n"
         "                             requests waiting for one of the n dispatch workers. Slow\n"
         "                             response writes remain bounded by -to/--timeout. Zero,\n"
         "                             negative, non-integer, out-of-range, missing or duplicate\n"
         "                             values are usage errors and exit code 2. Serving mode only\n"
         "                             (rejected with --self-check / --chunk-state-check).\n"
         "  -h, --help                 Show this help and exit\n"
         "      --version              Show version and exit\n"
         "\n"
         "Self-check semantics (shared with offline T12 self-checks; no listening socket):\n"
         "  Runs <model-dir> through the model-appropriate offline path and validates\n"
         "  finite values, L2 normalization, tokenization and per-bucket golden vectors,\n"
         "  then exits without listening on any port. The report is structured JSON with\n"
         "  model/case/bucket/profile/deviation fields, checks/failures and\n"
         "  results:[{case,dimension,embedding}]. Exit codes: 0 = self-check passed;\n"
         "  1 = validation failed (finite/L2/tokenization/cosine mismatch);\n"
         "  2 = usage, missing input or malformed config/reference.\n"
         "  WeMM CPU reference path: WeMM-Embedding-Omni-0.9B runs GDN FP32 recurrence,\n"
         "  full attention, last <embedding> token and bf16_prefix MRL pooling; states\n"
         "  device=cpu, profile=cpu-fp32-reference, ane_used=false,\n"
         "  formal_ane_success=false. CPU reference path only: passing is not a formal\n"
         "  ANE acceleration result.\n"
         "\n"
         "Gemma Core ML self-check (EmbeddingGemma 2 package, --self-check):\n"
         "  Runs the real Core ML fp16 ML Program function embed_64 (64-token bucket)\n"
         "  with MLComputeUnitsCPUAndNeuralEngine through the same native engine as the\n"
         "  service, then checks raw finite/unit-norm outputs, tokenization and every\n"
         "  official golden vector at native 768 and MRL 128/256/512/768 buckets.\n"
         "  Thresholds: cosine >= 0.999 against official PyTorch BF16/FP32 references\n"
         "  (high-precision source FP16), normalized |L2-1| <= 1e-5, raw |L2-1| <= 0.005.\n"
         "  Report states device=coreml-cpuAndNeuralEngine, profile=fp16,\n"
         "  requested_quant=original, ane_used=true, formal_ane_success=false,\n"
         "  offline_self_check=true, reference_only=false, plus the Core ML compute plan\n"
         "  and cache details. coreml offline self-check only: no runtime hardware\n"
         "  trace is collected and passing does not establish formal service or runtime\n"
         "  ANE occupancy. --ane-segment and --chunk-size are WeMM-only.\n"
         "\n"
         "ANE segment self-check (--self-check --ane-segment, T22):\n"
         "  Runs WeMM layer 0 in_proj_qkv on the private AppleNeuralEngine.framework backend\n"
         "  (dynamically loaded _ANEClient/_ANEInMemoryModel, MIL 1x1 conv, IOSurface I/O),\n"
         "  reuses T20 CPU FP32 GDN recurrence, then runs out_proj on the same ANE backend.\n"
         "  Checks finite values, cosine >= 0.999 against CPU FP32 and official T19 layer_00\n"
         "  mixer checkpoints, and records device/timing evidence. Unavailable private\n"
         "  interface exits non-zero with stage=dlopen/resolve_classes/resolve_selectors\n"
         "  diagnostics. Report: device=ane+cpu, profile=wemm-ane-fp16-segment-l0-gdn,\n"
         "  ane_used=true, formal_ane_success=false (offline single-layer segment only).\n"
         "  Gemma Core ML serving and T20 CPU reference paths never load the private framework;\n"
         "  the WeMM serving mode below dynamically loads it for its 24-layer ANE trunk.\n"
         "\n"
         "WeMM-Embedding-Omni-0.9B text serving mode (auto-detected model directory):\n"
         "  -m <dir> selects the single WeMM model per process (same --embedding / --embeddings\n"
         "  compatibility flags and omitted flag behave identically).\n"
         "  -m may alternatively be one self-contained WeMM GGUF text pack file\n"
         "  (language-Q6_K.gguf / language-Q8_0.gguf / F16/BF16/K-quant packs): qwen35.* and\n"
         "  wemm.embedding_token_id metadata define the same 24-layer config/pooling contract,\n"
         "  tokenizer.ggml.* metadata builds the native Qwen3.5 tokenizer without tokenizer.json,\n"
         "  and the exact 320 text-trunk tensors are mapped to canonical WeMM names. Quantized\n"
         "  tensors (Q8_0/Q2_K..Q6_K) reuse the GGUF block dequantizers; every unquantized\n"
         "  tensor is handled per its actual type (BF16/F16/F32) with llama.cpp qwen35\n"
         "  transforms restored (Qwen3_5RMSNorm 1+w -> w, ssm_a=-exp(A_log) -> A_log). Missing,\n"
         "  extra/non-text (vision/audio/media), wrong-shape/type or malformed GGUFs exit 1\n"
         "  before any ANE work. Without -mm/--mmproj, GGUF text packs declare modalities=[text]\n"
         "  only; vision and audio towers are unavailable and media requests return explicit 501.\n"
         "  With -mm/--mmproj <vision.gguf> (llama.cpp clip/qwen3vl_merger WeMM-0.9B vision\n"
         "  mmproj: official f16+f32 or quantized Q8_0/K-quant), the 12-block vision tower +\n"
         "  spatial merger load as CPU FP32, declaring modalities=[text,image,video] with\n"
         "  vision_source metadata (audio remains unavailable / 501). With -mm/--mmproj\n"
         "  <audio.gguf> (general.architecture=wemm_audio, 244-tensor Whisper-12 + Q-Former +\n"
         "  audio_proj), the audio tower loads as CPU FP32, declaring modalities=[text,audio]\n"
         "  with audio_resource metadata (image/video remain unavailable / 501). Companion\n"
         "  mmproj fingerprints enter weight_source_sha256 and every IndexSignature.\n"
         "  With dual companion mounting (-mm/--mmproj <vision.gguf> --audio-mmproj <audio.gguf>)\n"
         "  both towers load together as CPU FP32 and the same WeMM GGUF text pack declares\n"
         "  modalities=[text,image,video,audio]; image, audio, interleaved image+audio+text and\n"
         "  video requests (use_audio_in_video=true uses both video and audio towers; false or\n"
         "  omitted keeps the pure visual path) all run on the one process. vision_source and\n"
         "  audio_resource each report their own file/SHA-256/source_dtype/profile; all three\n"
         "  files (text pack, vision mmproj, audio GGUF) enter weight_source_files,\n"
         "  weight_source_sha256 and every IndexSignature, isolating dual-mount embeddings from\n"
         "  single-companion or text-only signatures. source_dtype\n"
         "  (f16-gguf/bf16-gguf/q8_0-gguf/q2_k..q6_k or mixed + -gguf) is recorded in cache keys,\n"
         "  manifest/index and all 5 bf16_prefix IndexSignature dimensions.\n"
         "  Tokenization uses the native WeMM tokenizer/user-turn template with the trailing\n"
         "  <embedding> marker (id 248077); inputs already rendered as one native user turn\n"
         "  (optional trailing <embedding>) are unwrapped once by the official _plain_text\n"
         "  rules and re-rendered without a duplicate wrapper or marker; a malformed wrapper\n"
         "  (missing <|im_end|> close) returns 400. The native bf16_prefix output is 1024-d\n"
         "  by default and supports the config-declared MRL dimensions 64, 128, 256, 512\n"
         "  and 1024 (truncated first, then L2-normalized in bf16).\n"
         "  All 24 mixed layers (18 GDN + 6 gated full attention) execute heavy linear\n"
         "  projections and MLP on the private AppleNeuralEngine backend as 96 persistent\n"
         "  FP16 MIL/IOSurface kernels; GDN FP32 recurrence state, full-attention softmax,\n"
         "  RoPE/RMSNorm/gating, residual adds, embedding lookup and pooling stay CPU FP32.\n"
         "  Preparation caches the two fused FP16 weight blobs per layer under\n"
         "  <cache-dir>/wemm-ane-fp16 keyed by config/weights SHA-256, requested_quant\n"
         "  (original or fp16), actual fp16 profile and bucket; warm startup verifies source\n"
         "  stat and all 96 blob sizes before reuse. original (default) and explicit fp16\n"
         "  use distinct keys, index files and manifests and never reuse each other's blobs.\n"
         "  Text samples up to the model context maximum are served (single string, ordered\n"
         "  text-only messages, or isolated all-text batch, T25c/T25d). Up to 64 evaluated tokens\n"
         "  use the original 64-token short bucket; longer inputs (T24) are evaluated as stateful\n"
         "  64-token chunks carrying GDN causal-conv/recurrent FP32 state, absolute RoPE positions\n"
         "  and six full-attention KV caches up to config embedding_inference.max_tokens (32768\n"
         "  for WeMM-Embedding-Omni-0.9B). -c/--ctx-size 0 selects that maximum; explicit 5-32768\n"
         "  sets the effective limit (5 protects the native 3-token user-turn prefix plus\n"
         "  <|im_end|> and trailing <embedding>). Overlong input returns HTTP 400 with the real\n"
         "  token count and limit unless --allow-truncate is on; explicit truncation keeps the\n"
         "  leading prefix/content and trailing <|im_end|> + <embedding>, dropping only trailing\n"
         "  content tokens; usage reports the evaluated count and /v1/embeddings exposes\n"
         "  context_length/max_context_length/allow_truncate/truncation_policy plus per-item\n"
         "  truncated/original_tokens/evaluated_tokens/chunks. Every request starts from fresh\n"
         "  zero-initialized state. Task semantics (T25a/T25d): prompts are read from the model's\n"
         "  config_sentence_transformers.json 'prompts' map (missing file = empty map); input_type\n"
         "  defaults to raw and adds no task prompt. query/document apply the configured\n"
         "  'query'/'document' prompt when present and otherwise keep the official empty-catalog\n"
         "  behavior (native template only; the official 0.9B config declares prompts={}).\n"
         "  prompt_name selects any configured non-empty key when input_type is raw/omitted;\n"
         "  unknown/unconfigured names and non-raw input_type + prompt_name conflicts return 400.\n"
         "  A selected instruction is injected once as instruction + newline + content and is not\n"
         "  stacked when already present. All instruction, user-turn and <embedding> tokens count\n"
         "  toward the effective context budget. Ordered text-only messages (T33) and all-text\n"
         "  batches (T25c/T25d: raw string arrays or text-only flat-object batches with per-item\n"
         "  input_type=raw/query/document, plus top-level prompt_name; one homogeneous MRL\n"
         "  dimensions per batch; every element routed and validated first; overlong/non-string\n"
         "  items reject the whole batch with HTTP 400 naming the failing index) are supported;\n"
         "  ordered text/image/audio messages (T33/T43b/T54a1) are supported; input/messages\n"
         "  mixing and non-text inputs with task semantics remain 400; unsupported dimensions\n"
         "  values return 400 naming [64..1024].\n"
         "  POST /v1/embeddings returns 503 while loading and 200 with a 1024-d vector by\n"
         "  default (or the requested supported MRL dimension) once ready; GET /health is\n"
         "  503 {\"status\":\"loading\"} then 200 {\"status\":\"ok\"}.\n"
         "  /tokenize and /detokenize are not implemented for WeMM serving in this build\n"
         "  (HTTP 501 with an explicit diagnostic).\n"
         "  If the private ANE backend is unavailable (e.g. dlopen/resolve_classes failure)\n"
         "  the service exits non-zero with stage diagnostics and never falls back to CPU to\n"
         "  masquerade as formal ANE success. Core ML Gemma and T20/T22 paths are unaffected.\n"
         "\n"
         "EmbeddingGemma 2 serving mode (Core ML package directory):\n"
         "  Loads tokenizer.json, the external BF16 embedding table and the fp16 ML Program\n"
         "  with MLComputeUnitsCPUAndNeuralEngine. embed_64 is loaded at startup; longer text\n"
         "  length buckets discovered in the same multi-function package (embed_128/256/512/768/\n"
         "  1024/1280, winp1536/2048_b512, winl3072/4096/6144/8192_b512) are loaded lazily on\n"
         "  first use. Each request picks the smallest available bucket covering its evaluated\n"
         "  token count. -c/--ctx-size caps the evaluated context (0 = model default, up to\n"
         "  8192); overlong inputs return HTTP 400 with the real token count unless\n"
         "  --allow-truncate is given, in which case the explicit truncation policy above applies\n"
         "  and usage reports the actual evaluated token count. /props lists every available\n"
         "  length bucket, the effective context_length, max_context_length and allow_truncate.\n"
         "  Startup compiles/caches the package under the selected cache root; /health answers 503\n"
         "  loading during that time and 200 {\"status\":\"ok\"} once the ANE plan is loaded.\n"
         "  Cache entries are content-addressed by the read-only source file SHA-256 fingerprint,\n"
         "  model/function, bucket, compute units, requested_quant (original/fp16), actual fp16\n"
         "  profile and OS version, and carry a\n"
         "  validated manifest.json. A verified entry loads on the next start without calling\n"
         "  compileModelAtURL again. Source or config changes select/rebuild a new entry; corrupt\n"
         "  cache state is safely rebuilt; an unwritable cache path fails with a clear diagnostic.\n"
         "  Optional image input (T34): with a vision pack, /props and /v1/models declare\n"
         "  modalities=[\"text\",\"image\"]; without one they declare [\"text\"] and text serving\n"
         "  remains fully available. POST /v1/embeddings accepts flat image or image+text input as\n"
         "  input:{\"image\":<source>,\"text\":<optional>} or an ordered array of flat objects;\n"
         "  <source> is a local image file path or data:image/{png,jpeg,webp};base64,... URI.\n"
         "  Remote http(s) image URLs are rejected with HTTP 400 and never downloaded. Image\n"
         "  requests require a vision pack; without one they return HTTP 501 with an explicit\n"
         "  diagnostic. T38 routes media through the shared context budget below.\n"
         "  /props reports modalities and the text contract.\n"
         "  Task prefixes (T05a): input_type defaults to raw (exact text, no task template);\n"
         "  query prepends the official SearchQuery template 'task: search result | query: '\n"
         "  and document prepends 'title: none | text: '. Inputs already beginning with an\n"
         "  official query-family or titled-document template are preserved unchanged so no\n"
         "  prefix is duplicated. Optional prompt_name selects any official EmbeddingGemma 2\n"
         "  config prompt key (e.g. SearchQuery, Document, Clustering, Classification, STS)\n"
         "  and cannot be combined with non-raw input_type. Task prefixes apply to text-only\n"
         "  inputs; image inputs with a task prefix return HTTP 400.\n"
         "  Optional video input (T37): with a vision pack, /props and /v1/models declare\n"
         "  modalities=[\"text\",\"image\",\"video\"]; POST /v1/embeddings accepts flat video or\n"
         "  video+text input as input:{\"video\":<source>,\"text\":<optional>} or ordered flat\n"
         "  objects. <source> is a local MP4/MOV/M4V file path or data:video/{mp4,mov,quicktime,m4v};base64,\n"
         "  URI decoded offline with AVFoundation/CoreMedia (no ffmpeg subprocess, remote URLs 400).\n"
         "  Official EmbeddingGemma2VideoProcessor rules: fps=1, max_frames=32, uniform overflow,\n"
         "  140 soft tokens per frame via vision_140; frames are inserted in order into one sequence\n"
         "  [<image> + frame soft tokens + <image|>] per frame and mean-pooled to one L2 vector.\n"
         "  Shared-context text rows select the smallest available fp16 bucket embed_64..1280,\n"
         "  winp1536/2048 or winl3072..8192 up to the effective context limit (<=8192).\n"
         "  use_audio_in_video=false (or omitted) is visual-only; true reads the audio track\n"
         "  from the same video source and pairs <|video|> with <|audio|> in the shared context\n"
         "  (omit any separate audio field); without a vision pack video returns HTTP 501.\n"
         "  Shared media context (T38): one flat embedding sample may combine text with one\n"
         "  image, one audio and/or one video (use_audio_in_video included) in a flat object or\n"
         "  ordered flat objects. Text tokens, special markers and all media soft tokens count\n"
         "  toward the same -c/--ctx-size budget; over-budget requests return HTTP 400. With\n"
         "  --allow-truncate only ordinary text tokens are dropped from the tail (bos/eos and\n"
         "  every paired media marker+soft-token block are never truncated); if protected media\n"
         "  alone exceeds the limit the request still returns HTTP 400. Ordered multi-image\n"
         "  documents (T35) share the same planner and explicit truncation policy. Beyond pure\n"
         "  multi-image, multiple same-modality flat mixed fields remain HTTP 400; ordered\n"
         "  messages accept text/image parts and, with an audio tower, audio/input_audio (T54a1).\n"
         "  On WeMM, image, audio, video, joint video-audio and ordered interleaved prompts\n"
         "  count text, template markers and media pad tokens against the same -c/--ctx-size\n"
         "  limit; exact-fit passes, over-limit returns HTTP 400, and --allow-truncate removes\n"
         "  only ordinary text tokens outside paired media marker blocks. Remaining unsupported\n"
         "  media layouts (e.g. multiple videos, mixed video+separate audio) remain HTTP 400.\n"
         "  Task prefixes/prompt_name remain text-only; mixed media requires raw/omitted input_type.\n"
         "\n"
         "Endpoints (serving mode):\n"
         "  GET  /props, /v1/models and POST /v1/embeddings report requested_quant\n"
         "  (original/fp16/w8a16/w8a8), source_dtype (actual read-only source dtype: fp16 ML Program +\n"
         "  bf16 embedding table for Gemma; bf16 safetensors for WeMM), effective_profile /\n"
         "  profile (actual execution profile: fp16 for Gemma; ane-fp16+cpu-fp32 for WeMM\n"
         "  original/fp16; ane-w8a16+cpu-fp32 for WeMM w8a16; ane-w8a8+cpu-fp32 for WeMM w8a8),\n"
         "  weight_conversion, weight_precision/activation_precision/weight_quantization/weight_storage. original never\n"
         "  claims an unconverted source: WeMM's\n"
         "  bf16 source is encoded to the FP16 weights its private ANE kernels require in\n"
         "  original/fp16 modes, with no lower-bit re-quantization; w8a16 explicitly stores\n"
         "  per-output-channel int8 weights with fp16 scales while keeping fp16 activations;\n"
         "  w8a8 stores the same int8 weights and additionally quantizes/dequantizes\n"
         "  activations to int8 with calibrated static per-input-channel symmetric scales\n"
         "  (host pre-scale + shared unit-scale ANE qdq + host post-dequant fp16 scale;\n"
         "  99 resident private ANE models, 192 ANE evaluations per request).\n"
         "  IndexSignature preimages append |requested_quant=fp16, |requested_quant=w8a16\n"
         "  or |requested_quant=w8a8 for explicit fp16/w8a16/w8a8, so signatures never collide (the default original\n"
         "  signature remains the v1 preimage unchanged).\n"
         "  GET  /health        Readiness probe: 200 {\"status\":\"ok\"} once the model is\n"
         "                      loaded, 503 while it is not loaded or still loading\n"
         "  POST /v1/embeddings {\"input\": \"text\", \"model\": \"embeddinggemma-2\",\n"
         "                       \"encoding_format\": \"float\", \"input_type\":\n"
         "                       \"raw|query|document\"} -> 768-d L2-normalized embedding\n"
         "                      for one input string (mean pooling + projection + L2 norm\n"
         "                      natively in the Core ML graph). input_type defaults to raw;\n"
         "                      query/document apply the official task templates as above and\n"
         "                      never duplicate an existing official template. Optional\n"
         "                      prompt_name selects an official EmbeddingGemma 2 prompt key.\n"
         "                      The served model id is the instance alias from -a/--alias when\n"
         "                      given, otherwise the canonical model id (embeddinggemma-2 for\n"
         "                      Gemma; wemm-embedding-omni-0.9b for WeMM). Omitting \"model\"\n"
         "                      embeds normally and reports that served id; supplying \"model\"\n"
         "                      is accepted only when it equals that id. Any other model name\n"
         "                      (including the underlying canonical id on an aliased instance,\n"
         "                      or another instance's alias) returns HTTP 400 stating that this\n"
         "                      instance only serves its bound model; it never hot-switches\n"
         "                      models or reaches the embedding backend. Only\n"
         "                      encoding_format=float is supported (base64 is rejected with 400).\n"
         "                      Response: model, object=list, usage.prompt_tokens/total_tokens\n"
         "                      (real evaluated token count including <bos>/<eos> and any\n"
         "                      applied template), data[0] with object=embedding, index=0 and\n"
         "                      embedding[768]. Batch string arrays are supported for raw\n"
         "                      text batches (T08). Ordered text-only messages (T33) are also\n"
         "                      accepted via \"messages\": one message-list group\n"
         "                      [{\"role\",\"content\"}] forms one embedding sample and a nested\n"
         "                      array of message-list groups forms an ordered batch of\n"
         "                      independent samples; content is a string or ordered\n"
         "                      [{\"type\":\"text\",\"text\":...}] parts joined in order.\n"
         "                      \"messages\" and \"input\" are mutually exclusive (400 otherwise);\n"
         "                      media parts inside messages, unsupported modal combinations and\n"
         "                      malformed structures return 400. Media inputs with task prefixes\n"
         "                      are rejected with 400 in this build; /v1/embeddings returns 503\n"
         "                      while loading or unloaded.\n"
         "  POST /tokenize      {\"content\": \"text\", \"add_special\": true, \"parse_special\": true,\n"
         "                       \"with_pieces\": false} -> {\"tokens\": [ids]}\n"
         "                      Defaults match the official EmbeddingGemma 2 tokenizer:\n"
         "                      add_special=true adds <bos>/<eos>, parse_special=true\n"
         "                      recognizes added tokens. with_pieces=true returns\n"
         "                      {\"id\", \"piece\"} objects with raw vocabulary pieces.\n"
         "                      Returns 503 when the service was started without -m.\n"
         "  POST /detokenize    {\"tokens\": [ids], \"skip_special_tokens\": true} -> {\"content\": \"text\"}\n"
         "                      skip_special_tokens defaults to true (official default),\n"
         "                      so a default round trip restores the original text.\n"
         "                      Returns 503 when the service was started without -m.\n"
         "\n"
         "Notes:\n"
         "  /tokenize add_special defaults to true, unlike llama-server (false), to match\n"
         "  the official EmbeddingGemma 2 tokenizer defaults. Pass add_special=false to\n"
         "  omit the automatic <bos>/<eos>.\n";
}

std::string version_text() { return std::string(kProgramName) + " " + GHOSTANE_VERSION; }

}  // namespace ghostane
