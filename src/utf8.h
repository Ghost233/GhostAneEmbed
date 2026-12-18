#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace ghostane::utf8 {

// Returns the byte length of the UTF-8 sequence starting at lead, or 0 when
// lead is not a valid lead byte.
inline std::size_t sequence_length(unsigned char lead) {
  if (lead < 0x80) return 1;
  if ((lead & 0xE0) == 0xC0) return 2;
  if ((lead & 0xF0) == 0xE0) return 3;
  if ((lead & 0xF8) == 0xF0) return 4;
  return 0;
}

// Decodes one UTF-8 code point from text at pos. On success advances pos and
// returns the code point; on invalid input advances pos by one byte and
// returns 0xFFFD (callers that need validation should use is_valid instead).
inline char32_t next_code_point(std::string_view text, std::size_t &pos) {
  const unsigned char lead = static_cast<unsigned char>(text[pos]);
  const std::size_t length = sequence_length(lead);
  if (length == 0 || pos + length > text.size()) {
    ++pos;
    return 0xFFFD;
  }
  char32_t code = 0;
  if (length == 1) {
    code = lead;
  } else if (length == 2) {
    code = lead & 0x1F;
  } else if (length == 3) {
    code = lead & 0x0F;
  } else {
    code = lead & 0x07;
  }
  for (std::size_t i = 1; i < length; ++i) {
    const unsigned char byte = static_cast<unsigned char>(text[pos + i]);
    if ((byte & 0xC0) != 0x80) {
      ++pos;
      return 0xFFFD;
    }
    code = (code << 6) | (byte & 0x3F);
  }
  bool valid = true;
  if (length == 2 && code < 0x80) valid = false;
  if (length == 3 && code < 0x800) valid = false;
  if (length == 4 && code < 0x10000) valid = false;
  if (code > 0x10FFFF || (code >= 0xD800 && code <= 0xDFFF)) valid = false;
  if (!valid) {
    ++pos;
    return 0xFFFD;
  }
  pos += length;
  return code;
}

inline bool is_valid(std::string_view text) {
  std::size_t pos = 0;
  while (pos < text.size()) {
    const unsigned char lead = static_cast<unsigned char>(text[pos]);
    const std::size_t length = sequence_length(lead);
    if (length == 0 || pos + length > text.size()) return false;
    if (length == 1) {
      ++pos;
      continue;
    }
    char32_t code = 0;
    if (length == 2) code = lead & 0x1F;
    else if (length == 3) code = lead & 0x0F;
    else code = lead & 0x07;
    for (std::size_t i = 1; i < length; ++i) {
      const unsigned char byte = static_cast<unsigned char>(text[pos + i]);
      if ((byte & 0xC0) != 0x80) return false;
      code = (code << 6) | (byte & 0x3F);
    }
    if (length == 2 && code < 0x80) return false;
    if (length == 3 && code < 0x800) return false;
    if (length == 4 && code < 0x10000) return false;
    if (code > 0x10FFFF || (code >= 0xD800 && code <= 0xDFFF)) return false;
    pos += length;
  }
  return true;
}

inline void append_code_point(std::string &out, char32_t code) {
  if (code <= 0x7F) {
    out.push_back(static_cast<char>(code));
  } else if (code <= 0x7FF) {
    out.push_back(static_cast<char>(0xC0 | (code >> 6)));
    out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
  } else if (code <= 0xFFFF) {
    out.push_back(static_cast<char>(0xE0 | (code >> 12)));
    out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (code >> 18)));
    out.push_back(static_cast<char>(0x80 | ((code >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((code >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
  }
}

}  // namespace ghostane::utf8
