#pragma once

#include <atomic>

namespace ghostane {

enum class ReadinessState { kNotLoaded, kLoading, kReady };

// Tracks whether the service may truthfully answer /health with 200.
// Only a real load may move the gate to kReady: transitions are validated so
// a stray call cannot jump straight to ready.
class ReadinessGate {
 public:
  explicit ReadinessGate(ReadinessState initial = ReadinessState::kNotLoaded);

  ReadinessState state() const;
  bool is_ready() const { return state() == ReadinessState::kReady; }

  // Returns false when the transition is not allowed from the current state.
  bool transition_to(ReadinessState next);

 private:
  std::atomic<ReadinessState> state_;
};

}  // namespace ghostane
