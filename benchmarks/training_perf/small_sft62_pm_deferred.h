#pragma once

namespace small_sft62_pm {
// Decode throughout capture; evaluate the first ready guard and the fully
// stopped image. Sampling cadence, capacity and retained sample IDs stay fixed.
constexpr bool observe_batch(bool ready, bool stopped, bool fully_drained) {
    return !ready || (stopped && fully_drained);
}
}
