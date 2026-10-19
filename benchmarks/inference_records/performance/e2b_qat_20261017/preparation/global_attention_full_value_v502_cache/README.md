# Compile-only full-value M64/K16 attention hypothesis

The independent V581closure rederives all original FP64 and timing gates for
the value-column-split M64candidate. Numerical checks pass on both architectures,
but qualifiedM32/candidate graph ratios are0.3263–0.3344on5090and0.3524–0.3535
on4090. The candidate is2.8–3.1times slower, so no model or serving follow-up is
admitted. Recomputing fullQK/softmax in each value half is additional work, but
these measurements do not isolate the cause of the slowdown.

The closed serving trace has no Marlin/attention grids smaller than the SM count.
Attention's large shared reservation remains a concrete limit. Earlier full-value
M64/K32compiles need131,072bytes at one stage, beyond101,376available per block.
The distinct hypothesis here keeps all512value columns and computes each QK tile
once, uses16keys per tile and8warps/one stage. A smaller key tile may fit without
duplicating QK; only actual offline compilation can establish the storage demand.

Exactly four initial native host fields change. The entire native kernel AST,
represented BF16operands, FP32accumulations/softmax, causal/page logic and final
normalization remain. Different key tiling and launch geometry still require the
original fresh represented-input FP64 and candidate/native limits before any
timing interpretation. This module is for a fixed compile-only host binding and
is never installed into serving.

One CPU job binds explicitSM89andSM120targets, with the qualifiedM32host as a
compiler control. CPU1/10GiB/240s whole; hidden-runcDocker1CPU/8GiB/180s plus15s
scoped cleanup, read-only/no network/no devices. All generated compiler outputs
and caches stay onAlex. Four original admission/cleanup regressions and exact
compiler/test source inverses are required before queue admission.

The next decision is shared-memory fit under101,376bytes, with original BF16/FP32
MMA and no loaded CUDA module. There is no automatic parameter sweep, numerical
GPU successor, model/serving integration, changed tolerance, quality result or
new MFU/power/bandwidth claim. No previous failure or input is deleted.
