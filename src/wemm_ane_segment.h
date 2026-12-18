#pragma once

#include "self_check.h"

namespace ghostane {

// Offline T22 self-check: runs WeMM layer 0's GDN linear input projection on the
// private ANE backend, reuses the T20 CPU FP32 GDN recurrence and gated norm,
// then runs the output projection on the private ANE backend. Emits the same
// report/exit-code family as the T20 self-check (0 pass, 1 validation failure,
// 2 usage/missing input/backend unavailable).
int run_wemm_ane_segment_self_check(const SelfCheckOptions &options);

}  // namespace ghostane
