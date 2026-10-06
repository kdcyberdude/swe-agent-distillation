# Tiled CUDA v2: controlled numerical failure

Observed 2026-10-01 11:22 UTC. The independently reviewed GEMMATILEDKERNEL2 ran **once** after FP8 #18 interruption cleanup and fresh parent admission. Its original PID165260/start1618923/invocation `b959eae7c16643ebbf7b1b06ffe3d11e` passed the source/ownership/effective-bound handshake, then the first RTX5090 full-attention case failed the fixed primitive gradient gate. No model values or optimizer were used.

[Terminal audit](../experiments/GEMMATILEDKERNEL2/parent_terminal_summary_v1.json) checks all twelve original live/parent-archive source pins, exact original process/unit cleanup and reconciled lease. [First-case receipt](../experiments/GEMMATILEDKERNEL2/gpu_0_full_offset_tail.json) and [raw tensor archive](../experiments/GEMMATILEDKERNEL2/gpu_0_full_offset_tail.pt) preserve inputs/upstream/mask/output/reference/all gradients. The final `result.json` is absent; sliding and RTX4090 cases were not attempted. The unit failed with exit1, PID0 and no remaining cgroup/GPU lease. No automatic retry was launched.

| Quantity | Mean absolute difference | Maximum absolute difference | Fixed gate |
| --- | ---: | ---: | --- |
| Output | 0.000062169 | 0.03125 | 0.01 / 0.05: pass |
| Q gradient | 0.0142761 | 1.0 | 0.05 / 0.5: fail |
| K gradient | 0.0522251 | 1.0 | 0.05 / 0.5: fail |
| V gradient | 0.00276410 | 0.125 | 0.05 / 0.5: pass |

Dispatcher evidence shows four efficient forward calls, including recomputation, and two efficient backward calls for the two-tile case, with no prohibited math/flash fallback in the profiled candidate scope. CUDA allocated peak was 951340544 bytes for this primitive case. It establishes actual dispatch and the measured failure for one length1025/dimension512/32-query-head/4-KV-head case on GPU0, not full-model or 32k memory/time.

The unchanged numerical failure blocks this backend's model admission and the current typed BF16 replay prerequisite. Preserve the reviewed source12/source67/source58 packages and raw failed attempt. Independently audit terminal/tensors, inspect the captured discrepancies, and implement a separately reviewed arithmetic correction if the evidence supports one. No tolerance relaxation or global hardware/software infeasibility conclusion follows from this single case.
