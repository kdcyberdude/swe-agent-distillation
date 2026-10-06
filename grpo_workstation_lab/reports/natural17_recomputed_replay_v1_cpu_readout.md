# NATURAL17 nested-factory replay: CPU execution candidate

## Supplied package

[The new worker](../adapters/natural17_recomputed_replay_v1.py) selects [the nested factory binding](../adapters/qat_recomputed_replay_binding_v1.py) before the existing FSDP weight loader. The binding applies the original chunk factory, then the previously tested nested MLP and q/v/q-normalization wrappers. It checks exact nested class counts: q60, v50, q-norm60 and MLP60. Original rank32/alpha64 topology, tied head, attention/rotary selection and one-construction guard remain required.

[Executor](../orchestration/natural17_recomputed_replay_exec_v1.py), [monitor](../orchestration/natural17_recomputed_replay_monitor_v1.py), [manifest](../experiments/NATURAL17RECOMPUTEDREPLAY1/manifest.json) and [external control plan](../experiments/NATURAL17RECOMPUTEDREPLAY1/external_controls_plan.json) use a new artifact root and unit. They reuse the existing control loop with copied function globals. The new launch snapshot requires the actual new entry, candidate, binding and both nested component sources; the complete runtime archive binds all 43 source files. Original invocation, main/worker PIDs and start ticks, cgroup, manifest and journal-start proof remain required. Worker `rank` and `lora_rank` are separate fields.

The new monitor additionally rejects missing or incorrect nested checkpoint counts and a claimed backward qualification. Actual scoring requires no-gradient mode; selected wrappers therefore call their original formulas directly. The receipt says `no_grad; nested backward not exercised`. This replay does not select CPU activation offload or the serialized training schedule.

## Observed CPU evidence

[Ten integration/fault checks](../tests/test_natural17_recomputed_replay_v1.py) passed on the first attempt in 0.667 seconds. Eight existing checks run in a fresh namespace against the new candidate/modules/manifest; two additional checks cover strict nested types/scope receipts and new entry snapshots/single construction. They exercise:

- The actual new worker reaches the real 60-layer meta constructor and selects the nested modules before a deliberate weight-loader cutoff. CUDA, device/memory, NCCL and full checkpoint hashing are mocked; no real values are loaded. Factory and worker globals restore after the exception.
- All six scorer worker-rank fields survive, source snapshots are actual local file copies, and original-unit replacement/foreign stop, duplicate worker PIDs and changed start ticks reject.
- Source/factory/resource/numerical-control tampering and missing CUDA prerequisite reject. The prerequisite test mocks review to reach that guard; it creates no real approval.
- Fabricated full/prefix score and profiler receipts exercise raw vector consistency, dispatch fallback rejection, unchanged precision permission and successful/failed terminal classification. A prewritten pass with a failed unit rejects.
- Old chunk-only types, absent nested metadata, a false backward scope and a second construction reject.

Worker and system-Python monitor dry runs also exited 0. All 43 current source hashes match their archived initial copies. The [assessment](natural17_recomputed_replay_v1_cpu_candidate.json) records exact commands and limitations. No GPU unit, CUDA/FSDP model, actual policy-score measurement, backward or optimizer step ran for this package.

## Admission and next measurements

Candidate control digest is `4da2247555f9514a245bb56fa6f78c7b861cec88c91b1032d8c58bb6cbd0f946`. Independent prelaunch review must bind it with marker `APPROVED_NATURAL17RECOMPUTEDREPLAY1`. The worker also requires an actual hash-bound `GEMMATILEDKERNEL1` numerical/dispatch/forward/recompute/backward result on both GPU types and its independent terminal review. Those gates are currently absent.

The planned lease uses the six allocated GPUs, a fixed torchrun port29674, zero Docker slots, 16 CPU threads, 120+40 GiB host request, existing per-GPU allocator/reserve bounds and 900+90-second unit limits. The monitor retains 600-second loading and 120-second forward inactivity checks. Fresh parent resource admission and exact original-unit support controls precede execution. Current FP8 #14 occupies GPUs2/3/4 and prevents this six-GPU replay from overlapping.

An admitted replay must preserve all 183 original raw NATURAL17 action scores, three additional prefix forwards and the unchanged all-six-rank 0.02 mean/0.10 maximum nat gate. Passing this no-update replay would support a separate reviewed BF16 rank32 backward entry with explicit CPU offload and a justified schedule. Actual 32k/65k host/GPU/D2H/collective lifetimes and wall time, genuine K6 binary-verifier rollouts, update/export/synchronization/resume/pilot/held-out evaluation, complete controlled inference and actual 32768-input plus32768-output serving remain required.
