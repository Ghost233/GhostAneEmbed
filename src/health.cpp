#include "health.h"

namespace ghostane {

HealthPayload make_health_payload(ReadinessState state) {
  switch (state) {
    case ReadinessState::kReady:
      return {200, R"({"status":"ok"})"};
    case ReadinessState::kLoading:
      return {503, R"({"status":"loading"})"};
    case ReadinessState::kNotLoaded:
      break;
  }
  return {503, R"({"status":"not_loaded"})"};
}

}  // namespace ghostane
