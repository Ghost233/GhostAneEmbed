// Offline helper for T48 tokenizer parity evidence (not linked into ghost-ane-embed).
// Build: clang++ -std=c++17 -O2 -I src tools/t48_reference/tokenizer_probe.cpp \
//   -o /tmp/t48_tokenizer_probe build/libghostane_core.a \
//   -framework Accelerate -framework AudioToolbox -framework AVFoundation -framework CoreMedia \
//   -framework CoreVideo -framework CoreFoundation -framework CoreGraphics -framework CoreML \
//   -framework Foundation -framework ImageIO -framework IOSurface -licucore -lz
// Usage: /tmp/t48_tokenizer_probe <official_model_dir> <utf8_text_file>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#include "wemm_tokenizer.h"
int main(int argc, char **argv) {
  if (argc != 3) return 2;
  std::ifstream in(argv[2], std::ios::binary);
  std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  ghostane::WemmTokenizer tok = ghostane::WemmTokenizer::load(std::string(argv[1]) + "/tokenizer.json");
  std::vector<int> ids;
  std::string err;
  if (!tok.encode_prompt(text, &ids, &err)) { std::fprintf(stderr, "error %s\n", err.c_str()); return 1; }
  for (std::size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? "," : "", ids[i]);
  std::printf("\n");
  return 0;
}
