# Default-off BF16 attention operation preparation

This is an executable private precision candidate and a retained global-fixture operation preparation, frozen before new numerical outputs. Source/descriptor checks passed; no framework import, tensor payload, GPU, compilation, reference rerun, queue operation or admission occurred. Numerical, pilot, speedup, broader-quality and sustained-MFU gates remain held. The target remains at least 25% average useful MFU across at least 600 continuous productive large-SFT learner seconds, with same-interval hardware evidence; this packet does not establish that milestone.

Exact source contract

The current native kernel is gemma_tiled_efficient_training_v4._attend, SHA256 d62efdf3efd75b077b0af3f14dbd7230703344b3aa589a4e86df0ddf90bcecb9. Current GPU-return R32 replica backward is c98d3405ad9ce8ed64850b63f8afffe7a7b4c131bfaebae8214ee225f3a5beef. Its inherited common streamed forward is native V6. Original forward uses its separate native eight-query-head grouping; the resident backward uses 32-query-head grouping. The candidate clones each kernel separately, avoiding an accidental forward8-to32 change.

A single bound _attention_dtype is BF16 across exact source seams: streamed forward full K/V casts, _attend Q casts, and R32 backward K/V casts. Q/K/V are required to be the original represented BF16 values, and incoming gO must remain BF16. The candidate changes common forward and partial VJP arithmetic. It preserves boolean causal/window masks, explicit scale, zero dropout, causalFalse internal SDPA invocation, QUERY_CHUNK1024, native forward grouping, reverse backward query/replica order, repeated-head geometry, outer FP32 gradK/gradV accumulation, final BF16 casts on CUDA and GPU returns. A private functional proxy asserts actual BF16 Q/K/V, BF16 efficient output and the original boolean-mask/scalar contract at every SDPA call. A backward identity hook asserts actual BF16 incoming nested VJP and returns the same gradient object. Its bounded runtime ledger must show 16 common-forward calls, 4 nested recomputes and 4 incoming-VJP hooks across the two complete BF16 operations on this exact global shape. These are checked actual runtime observations, not factory-existence claims; no such runtime observation has happened yet. The hook/proxy observer overhead remains inside diagnostic operation timing.

No synchronization, CPU staging, padding, new contraction format, reduction reorder or algorithm fallback is added. Efficient SDPA remains forced; unsupported BF16 efficient kernels fail rather than silently selecting another algorithm.

Global first and local scope

The retained global fixture is genuine D512 Q[1,32,1924,512], K/V[1,4,1924,512], gO[1,1924,32,512], groups8/windowNone/scale1. Its value-head512 is represented model data and cannot be removed as optional zeros. Neither native _attend nor the common streamed forward has a feature-padding seam. CPU46 found frontend efficient-mask bias alignment padding 1924-to1928, which is a mask stride allocation detail rather than a Q/K/V head-width change. The fmha sm80 and headDcap65536 kernel name does not prove local D512 or physical SM80 hardware.

The native source supports local D256/groups2/window1024 geometry, but this packet screens global only. Local BF16 and any alleged removable feature padding require an exact separate represented local input/layout/projection join and numerical screen. No local padding removal or 50-layer benefit is claimed.

Retained reference and numerical policy

Preparation pins the exact global capture metadata, represented Q/K/V/gO digests and strides, original caller scalars/mask, closed capture provenance, original reference AP and producer. Payload hashes are copied from frozen metadata and remain unopened by this proof. The existing independent FP32 canonical masked softmax/analytic-VJP reference may be reused only after those exact joins; there is no new FP64 contraction or new reference run.

The pre-output numerical-policy-v1.json declares separate forward/gradient BF16 operation screens. Y whole relative L2 is capped at 1%, nonzero rows 2%; gQ/gK/gV whole L2 at 2%, nonzero rows 5%. Every coordinate must fit four rounded-reference BF16 ULP plus 0.5% reference RMS plus 32 FP32 epsilon RMS; entirely zero reference rows remain exactly zero. Finite/shape/dtype/stride/scalar/mask joins and significant outlier distributions are mandatory. These are provisional operation-screen thresholds, not training-quality tolerances.

Report the original native FP32 absolute errors and legacy paired/repeat 1e-6 errors separately as diagnostics. Historical absolute/zero failures and reference uncertainty remain. A new screen pass never erases them or auto-promotes numerical/pilot/quality/speedup qualification. The changed common-forward cohort requires new matched downstream VJP/pilot endpoints after root review; similar losses do not justify reuse.

Bounded future operation

GPU0 (exact UUID in its preparation, SM120) and GPU3 (exact UUID, SM89 RTX4090, matching the measured rank2 hardware class) have separate default-off recipes. Root may admit either after source/cost/lease review. Four complete calls per card: FP32 control unprofiled/profiled, BF16 unprofiled/profiled. This is below the hard eight-call maximum. Each worker caps wall time at 60 seconds, whole queue job at 75, math/CPU threads at one, host RAM4GiB, allocator3GiB, incremental board memory4GiB, artifacts64MiB, per-file16MiB, with inherited exclusive UUID/lease guards and GPU6 excluded. No tensor outputs or references are exported. Operation results and two bounded traces are diagnostic artifacts only. First-use setup is charged to the first operation. Kernel availability, fit and completion time are unknown until an admitted run.

The retained operation scaffold includes original save_on_cpu and synchronized metric/timing hooks. That host staging differs from current GPU-resident large-SFT training; these diagnostic operation timings establish neither a production speedup nor learner MFU. Existing strict flag entry/restoration, original primary/secondary cleanup handling, device joins and allocator release are preserved by a whole-runner inverse. No eager tensor or extension compile is performed in source preparation.

Integration dependencies

Root must create exact protected admitted-plan-gpu0/gpu3-v1.json with its pinned source/cost review, preserve the prepared numerical policy and resource contract, and provide the corresponding exclusive lease. Root also verifies retained payload hashes before execution. Efficient BF16 kernel dispatch/operation finite results, actual precision metrics, runtime flags/cleanup and fit must be retained and reviewed. No production attention install is supplied: training integration would require a new common-forward/VJP cohort through current owner/FSDP/GPU-activation V4/MLP route and unchanged lease/P2P/count guards, followed by risk-scoped numerical and short pilot checks. Sustained V1 and decoder-cache V1 remain frozen.

Root's later sustained integration holds remain: use int64 nanoseconds/control integers in a successor and retain actual board counter/sample timestamps, coverage and uncertainty relative to common productive boundaries; unsupported coverage stays unknown. No frozen sustained V1 file was modified.
