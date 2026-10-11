# Default-off original Adam1 reverse-prefetch screen

This packet runs the existing current placement/replay warm/reset/Adam1 endpoint
with only reverse raw prefetch and its necessary first-backward FSDP drain added.
All arithmetic, placement, original batch0, warm/reset, genuine Adam, native
FSDP reduction, grouped gate/up reuse, fused attention, raw caps, byte checks,
consumer retirement, terminal joins and lease guards remain in place. Numerical
and training-quality qualification remain held.

`worker-v1.py` reuses the successful current-capture endpoint source and inserts
the rendered Ready `build_binding` into a private Ready function namespace before
the existing combined cache/placement factory composes it. Runtime reports expose
actual reverse counts. `controller-v1.py` retains the original selected-placement
N1 accounting and cache verifier, adds exact backward flags and first-backward
drains, and uses `observer-v1.py` to validate full raw-layer/slot/epoch order.
Native admission still validates the original earned AP. The new outer AP can
change only the existing capture envelope plus an exactly tightened budget.

Required outer contract has `productive_updates=1`, `backward_prefetch=true`,
phases forward/backward,237 gathers,236 asynchronous gathers,1 synchronous gather,
240 layer visits,1400 private VJPs,2 first-backward drains and478 layer device
joins including the original cache terminal joins. Two raw allocations remain
under3,346,366,464 B/rank. The historical source/count proof remains separately
retained; the new source check must prove actual factory installation and N1
controller composition without importing a framework or launching work.

There are no operand clones, tensor snapshots, traces or productive observer
hooks. Terminal export after original synchronization/common-clock accounting
reduces local parameter, final clipped gradient, first and second Adam moments
to finite/sum/sumsq/max-abs metadata. It requires220 unique names, all Adam step
counters1, and nonzero first moments. These are scheduling/finite diagnostics,
not a gradient-accuracy reference or a proof of preserved quality. A future
control must use this identical observer/timing scope. Existing same-input
absolute-reference qualification is a dependency; do not recapture319MB operands.

Root review/admission remains required. Build the AP from the original candidate
AP in PREP, set the original capture-envelope schema, new job label/source map,
the exact new `numerical_capture.contract`, and `worker.bounded_budget(earned[
'budget'])`. Reuse the established root source-review, cost and fresh authority
schemas and exact union logic in `worker.admission`. Only candidate AP is valid.
No new authority mechanism or historical qualification inheritance is introduced.

The queue manifest PREP is not enqueued by preparation. Root adds exact new AP,
source-review, cost and fresh authority pins, checks exclusive GPUs0-5 by UUID
and lease, and excludes GPU6. Hard queue cap180s; controller170s, child150s,
worker/rank150s,24 CPU threads/4 per worker,180GiB host RAM, existing per-GPU caps.
NUMEXPR thread variables are both4 in the controller before imports and in the
queue environment. Output and active directories are created by the inherited
native controller, verified by source preparation.

Cost decision: one warm/reset/genuine Adam1 scheduling screen, maximum180s of
exclusive six-GPU wall time (1080 GPU-seconds), metadata envelope32MiB. It resolves
whether the current route actually binds reverse prefetch, preserves exact
collective/retirement/cleanup counts, fits and produces finite native Adam state.
CPU proofs cannot establish CUDA/NCCL progress or memory fit, so this short runtime
screen is necessary. No matched speed claim, long quality evaluation or600s run
is admitted by this packet. Stop on source/order/fit/finite/cleanup failure and
retain failed receipts. The current profile, if useful, determines the next
matched control/candidate speed decision; no expected gain is fabricated here.
