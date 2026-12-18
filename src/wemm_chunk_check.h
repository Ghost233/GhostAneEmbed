#pragma once
#include <string>
#include <vector>
namespace ghostane {
// Offline long-sequence chunk-state continuity check for the WeMM CPU FP32
// reference path. It drives explicit pre-tokenized cases (ending in <embedding>)
// through a fresh per-request chunk state, compares every chunk schedule with
// the single whole-sequence pass, optionally validates against externally
// collected official PyTorch vectors/boundaries, and replays the first case
// after all others to prove request-state clearing.
struct ChunkStateCheckOptions {
  std::string model_dir;
  std::string cases_path;
  std::vector<int> chunk_sizes;
  std::string reference_dir;  // optional saved official long-sequence reference
  std::string output_path;    // optional; stdout gets JSON when empty
};
int run_chunk_state_check(const ChunkStateCheckOptions &options);
}  // namespace ghostane