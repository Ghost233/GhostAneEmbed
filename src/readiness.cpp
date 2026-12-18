#include "readiness.h"

namespace ghostane {
namespace {

bool is_legal_transition(ReadinessState from, ReadinessState to) {
  if (from == to) return true;
  switch (from) {
    case ReadinessState::kNotLoaded:
      return to == ReadinessState::kLoading;
    case ReadinessState::kLoading:
      return to == ReadinessState::kReady;
    case ReadinessState::kReady:
      return false;
  }
  return false;
}

}  // namespace

ReadinessGate::ReadinessGate(ReadinessState initial) : state_(initial) {}

ReadinessState ReadinessGate::state() const {
  return state_.load(std::memory_order_acquire);
}

bool ReadinessGate::transition_to(ReadinessState next) {
  ReadinessState current = state();
  for (;;) {
    if (!is_legal_transition(current, next)) return false;
    if (state_.compare_exchange_weak(current, next, std::memory_order_acq_rel,
                                    std::memory_order_acquire)) {
      return true;
    }
  }
}

}  // namespace ghostane
