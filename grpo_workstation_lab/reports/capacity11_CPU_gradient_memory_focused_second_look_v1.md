# Capacity11 focused review

**Approved for one full32768 capacity diagnostic only. No actionable source bugs found.**

Marker: `APPROVED_CPU_ACCUMULATED_BACKWARD_V7_CAPACITY_DIAGNOSTIC`. Exact source and evidence SHA256 pins are in the companion JSON.

Attention7 inherits forward6, moves full Q/K/V gradient accumulators to CPU, splits backward into at most four query heads, and adds every shared-KV contribution in FP32 before one final cast. The source preserves positions, masks, scaling, original devices/dtypes and first-order checkpoint behavior. Factory8 changes only backend selection.

Saved CPU controls passed two tests. The six saved GPU9 global32768 primitives completed with exact outputs and each reduced cycle peak from7,877,001,216 to6,685,990,912 bytes (saving1,191,010,304 bytes, about1.11GiB). These results are bound to matching attention7 archive bytes.

**Numerical qualification remains closed.** Q/K/V all fail the unchanged mean<=3e-5/max<=3e-4 comparison gate on every rank. The largest recorded examples are adjacent BF16 values; this does not establish acceptance of all gradients, actor parity or a model update. Raw cross-sign integer bit distances are not ULP counts.

Root may bind this review for one exact32768 synthetic full-model BF16/rank32 backward attempt, with original ownership/resource controls and no optimizer. Actual model backward, frozen-base/finite-gradient evidence, host memory and latency remain unverified. No GPU, Docker, unit or lease action was performed by this reviewer.
