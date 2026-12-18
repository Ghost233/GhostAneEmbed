#pragma once

#include <string>

namespace ghostane {

// Command semantics shared by offline golden-vector self-checks (T12/T20):
//   ghost-ane-embed -m <model-dir> --self-check [--reference-dir <dir>]
//                   [--self-check-output <report.json>]
// Runs the check, prints/writes a JSON report containing
// `results: [{case, dimension, embedding}]` (directly consumable by
// wemm_reference compare) and exits without listening on any port.
// Exit codes: 0 = reference check passed, 1 = reference validation failed,
// 2 = usage / missing input / malformed config or reference error.
struct SelfCheckOptions {
  std::string model_dir;
  std::string reference_dir;  // optional; auto-discovered when empty
  std::string output_path;    // optional; stdout gets the JSON report when empty
  std::string cache_dir;      // optional; Gemma Core ML compiled cache root (--cache-dir)
  bool ane_segment = false;   // --ane-segment (T22 offline layer-0 ANE segment)
  int chunk_size = 0;         // 0 = whole-sequence forward; >0 = chunked stateful execution
};

int run_self_check(const SelfCheckOptions &options);

}  // namespace ghostane
