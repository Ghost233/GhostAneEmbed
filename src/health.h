#pragma once

#include <string>

#include "readiness.h"

namespace ghostane {

struct HealthPayload {
  int http_status = 503;
  std::string body;
};

// 200 with {"status":"ok"} only when the model is ready; every other state
// stays 503 so a client can never mistake "starting" for "ready".
HealthPayload make_health_payload(ReadinessState state);

}  // namespace ghostane
