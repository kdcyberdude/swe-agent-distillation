# Held isolated large-SFT cached6 performance pair

This job is prepared and default-off. It has no measured result and no controlled
performance best yet. Root owns source/resource admission, commits and dispatch.

Use `sft31-row-only-cached6-isolated-perf-resume-20261009-preparation-v1.json`
and `sft31-row-only-cached6-isolated-perf-resume-20261009-manifest-preparation-v1.json`.
The prospective admitted plan is
`sft31-row-only-cached6-isolated-perf-resume-20261009-admitted-plan-v1.json`.
The unique queue label is
`sft31_row_only_cached6_isolated_perf_pair_resume_20261009_v1`.

The decision is whether the unchanged row-only initializer improves original
cached6 **training-loop throughput**, **performance-only whole-child time**, and
**GPU-board energy** against a fresh matching control under isolation. The old
pair earned pilot NLL but overlapped a 1.799210-second host archive-hashing probe.
Its timings remain provisional; do not subtract that probe duration. The old
readout is `sft31-row-only-cached6-pair-readout-resume-20261009-result-v2.json`
(SHA256 `e720da36c84842514225a6dfcacbf660ee1d71c44d05479d39dcfbad0a0e90bc`).

Both new arms run the original six-update continuous AdamW trajectory after one
separate warmup: 58,910 input tokens and 2,365 target tokens, original batches,
seed, objective, masks, BF16/native arithmetic, caches, FSDP owners and export.
The original selected SFT source stays exact; the candidate's only training-source
seam is the already qualified initializer route. The lower SFT CLI already makes
`--quality-inputs` and its SHA optional. Those four argv tokens alone are omitted
from both new arms; `--trajectory`, `--export-adapters` and `--repeats 6` stay.
The new thin controller accepts no quality artifact, and the wrapper records
`fresh_initial_and_final_NLL=False`. Full-source inverses document these changes.

This creates a **new performance-only cohort**, explicitly excluding quality
evaluation. Compare the two fresh child intervals with each other. Never compare
their shorter whole-job times or energy against the old NLL-inclusive children,
the historical 838-second job, mapped8 or another workload. The loop interval
excludes setup/warmup/export; whole child includes launch/training/export/cleanup;
checkpoint conditioning is separate; outer pair includes both children and
conditioning. Six-board energy includes selected-board graphics/idle and excludes
CPU/RAM/PSU. Time and energy to equivalent quality remain unknown until scoped
reuse/quality and timing evidence supports that interpretation.

The exact original cost caps are retained: GPUs0–5 under one atomic exclusive
lease; 24 CPU threads, four math threads per rank, 208 GiB total RSS; GPU increment
caps `[30720,30720,22528,22528,22528,30720]` MiB and 1,024 MiB allocator reserve;
1,200 seconds/rank, 1,230 seconds/child, 2,620 seconds/controller and 2,700 seconds
queue maximum. At most two children, 12 measured updates, two warmups and **zero
new held-out forward calls**. Worker artifacts stay below 2 GiB. The previous
1,694.204-second outer pair is a conservative cost reference, not a timing baseline.

Before dispatch, root must finish source/archive materialization, dashboard
publication, storage screens and other heavy host work. Check actual compute
owners and canonical leases; preserve graphics and unrelated GPU6 services.
Reserve GPUs0–5 across conditioning and both arms. The original candidate-first,
control-second order and file-specific warm-checkpoint conditioning are retained.
Keep other GPU jobs, browser sessions, archival hashes, storage writes and heavy
CPU analysis outside the measured interval. The quiet dashboard watcher must
defer through the full-six reservation. Record the actual quiet-window start/end
and any violation rather than infer isolation from a lease or low utilization.

Admit only by flipping preparation/manifest flags, adding the actual
`root_source_admission` review pin, and overlaying preparation plus review pins
onto the plan's source map. Keep every other prepared field unchanged. The final
manifest source map must be the admitted plan's map plus the admitted-plan SHA.
Do not alter a running worker's files. The preparation and independent held
validation check every actual bounded source SHA; no checkpoint, tensor export,
archive or framework was read/imported during preparation.

After actual closure, prepare a CPU reader bound to this new outer job and both
actual child receipts/launches/shared archive. The old readout's admission expects
fresh quality artifacts and the old job label; it cannot be silently reused.
Reuse its retained protocol/export helpers with an explicit new binding. Verify
all six source/runtime/lease/UUID/cap joins, exact original batch/initial adapter
identity, six optimizer steps, finite gradients, full adapter/Adam/export coverage
and matching denominators before reading timings. Audit root's quiet-window
evidence and compare only the fresh control/candidate intervals. Retain separate
loop, child, conditioning, outer-pair and board-energy scopes.

The original 44-task/23-repository, one-sided95%, 0.01-nat pilot requirement is
unchanged and already supported in the pinned old readout. Scoped implementation
pilot reuse needs actual source/protocol/represented-initialization/export joins;
no fresh pilot is claimed. Exact corresponding old exports provide sufficient
direct reuse evidence. Different floating-state hashes remain diagnostics and
do not establish wrong math or disqualify quality. If reuse is unresolved, first
inspect local source, initial state, batches, optimizer/RNG and the affected
operation on retained inputs. Record that cheap check's decision and cost before
running it. If terminal quality still needs evaluation, reuse unchanged initial
scores and propose only the necessary common-native terminal check with the
original policy; do not automatically repeat all held-out evaluations. No broader
quality, seed robustness, first-quality crossing or hardware limit is inferred.

Prepared proof: `sft31-row-only-cached6-isolated-perf-resume-20261009-source-proof-v1.json`.
Independent proof: `sft31-row-only-cached6-isolated-perf-resume-20261009-independent-held-validation-v1.json`.
The independent proof replayed whole-source inverses, verified 190 source pins,
preserved the original workload/quality/resource fields and rejected seven invalid
admission fixtures. Its temporary AP/review was synthetic CPU metadata only; it
does not grant root or GPU dispatch admission.
