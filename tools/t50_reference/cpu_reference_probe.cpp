// T50 offline CPU-reference probe: runs the native WemmModel (CPU FP32, no ANE)
// on one text case and writes its pooled MRL vectors for comparison with the
// independent official PyTorch references from collect_official.py.
//
// Build (from the repo root, after building ghostane_core):
//   c++ -O2 -std=c++20 -I src tools/t50_reference/cpu_reference_probe.cpp \
//     -o /tmp/t50_cpu_probe build/libghostane_core.a \
//     -framework Accelerate -framework AudioToolbox -framework AVFoundation \
//     -framework CoreMedia -framework CoreVideo -framework CoreFoundation \
//     -framework CoreGraphics -framework CoreML -framework Foundation \
//     -framework ImageIO -framework IOSurface \
//     /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/lib/libicucore.tbd \
//     /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/lib/libz.tbd
// Usage: /tmp/t50_cpu_probe <model-dir> <text> <out.bin>

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "wemm_model.h"
#include "wemm_tokenizer.h"

int main(int argc, char **argv) {
  if (argc != 4) {
    std::fprintf(stderr, "usage: %s <model-dir> <text> <out.bin>\n", argv[0]);
    return 2;
  }
  try {
    const std::string model_dir = argv[1];
    ghostane::WemmTokenizer tokenizer = ghostane::WemmTokenizer::load(model_dir + "/tokenizer.json");
    std::vector<int> ids;
    std::string error;
    if (!tokenizer.encode_prompt(argv[2], &ids, &error)) {
      std::fprintf(stderr, "tokenize error: %s\n", error.c_str());
      return 1;
    }
    ghostane::WemmModel model(model_dir);
    ghostane::WemmForwardTrace trace;
    model.forward(ids, trace);
    std::ofstream out(argv[3], std::ios::binary);
    const int count = static_cast<int>(trace.pooled.size());
    out.write(reinterpret_cast<const char *>(&count), sizeof(count));
    for (const auto &entry : trace.pooled) {
      const int dim = entry.first;
      out.write(reinterpret_cast<const char *>(&dim), sizeof(dim));
      out.write(reinterpret_cast<const char *>(entry.second.data()),
                static_cast<std::streamsize>(entry.second.size() * sizeof(float)));
    }
    std::printf("tokens=%zu dims=%d out=%s\n", ids.size(), count, argv[3]);
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "ERROR %s\n", e.what());
    return 1;
  }
}