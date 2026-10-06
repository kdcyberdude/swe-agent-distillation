# ReSum transfer experiment: verified first cycle

Draft evidence snapshot: ROOT dispatch v56, 2026-10-04 17:01:53 UTC. This additive
report preserves the existing campaign status and earlier reports. The requested
six training iterations and elapsed-time target remain active.

## What is verified

| Requirement | Saved result | Scope |
|---|---|---|
| Actual 32,768 backward | Full 31B/rank32 model,16,384 input + 16,384 action tokens, all six ranks passed; finite adapter gradients, zero base gradients, unchanged base sentinels | Synthetic capacity check, zero optimizer steps |
| Genuine K6 training | TRAIN #5 `fastapi_14301`, seeds 2026100480..485; rewards `[1,1,0,1,0,0]` ; 144 original calls, 61,527 actions, 13 nonempty compaction intervals | Failed and successful rollouts retained; one actual update |
| Export and fresh resume | Published `native-p1`; all six adapter/AdamW/CPU-CUDA RNG states and first full-call scores restored exactly | Zero additional optimizer steps during restore |
| Updated native serving | Original 16-action qualification passed mean 5.56e-7/max 1.71e-6; all three PP workers' selected nonzero adapter bytes verified | Selected byte/geometry proof; no full resident-weight byte equivalence claim |

Sources: [actual32768 backward](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/actual_factory25_fullmodel32768_backward_verified_v1.json),
[strict first-cycle receipt](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/actual_strict_native_K6_update_export_sync_resume_cycle_v1.json).
The first-cycle receipt SHA is `5aaf608883fd2cebadec3284134eb505bd5fd36bf6f330506c49dc50c18d7ace`.

The first complete group's backward loop took 4,226.09 seconds; its fresh all-six
resume maximum was 519.75 seconds. These are distinct measured phases, not a
complete matched-cycle elapsed comparison. The capacity check's 567.77-second
forward/backward cycle is a different synthetic workload.

Serving also passed an actual single 5090 balanced 16,384-input + 16,384-output
capacity request with finite HTTP logprobs. Ignore-EOS forced the requested
length; this establishes capacity, not policy density or training quality.
See the [balanced serving result](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/SINGLE5090CAPACITYBALANCEDP1/capacity_result.json).

## Method and implementation limits

The target is the user's [ReSum paper](https://arxiv.org/pdf/2509.13313). This lab
implements its summarization and group-advantage method as a Gemma/SWE transfer
experiment. Original task plus committed frozen-compactor summary survives each
compaction. Environmental observations and compactor outputs are excluded from
the acting policy's loss. Each group's population-normalized final reward is
broadcast across its compaction intervals. Loss averages over nonempty intervals
and policy tokens, with the original clipped surrogate and separate strict
native-CURRENT/behavior gates: mean <= 0.02 and max <= 0.1. A genuine zero-variance
group advances the training iteration while retaining the same policy and actual
optimizer-update count; it creates no invented step or export.

The explicit tokenwise aggregation is this repository's operational
interpretation, not verified identity with an author training implementation.
See the [method completion map](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/resume_paper_algorithm_completion_map_v1.json)
and [source objective](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/resum_grpo_training_v1.py).

Factory25 uses native Marlin frozen-base forward with dense BF16 input VJP and
straight-through estimator semantics. Norm/attention input derivatives retain
the audited local Torch surrogates. Native values determine the objective's
forward value; custom-policy derivatives supply backward. Exact finite-precision
native backward is not claimed. Frozen base weights remain fixed; rank32 q/v
LoRA and the original AdamW update are trained. The full model/base SHA is
`1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20`.

Six small K6 groups on one software-patch task do not replicate the paper's
model, data, training scale or benchmark results. The user-imposed combined
32,768-token call/segment ceiling, 24-call episodes, 2,048 output and 8,192 compaction
threshold are preserved. An episode can continue across calls through compaction.

## Speed and parallel execution

The requested threshold is at least 50% less elapsed time on the same working
baseline workload. It is not yet verified. The first six-call CPU-cache diagnostic
reduced backward time 180.39→116.44 seconds, 35.45%, but its gradients differed;
that candidate is unqualified. Its failure remains preserved in the
[actual partial result](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/actual_BASE_sixcall_cache_partial_result_v1.json).
The strict repeated-baseline/control verdict and full 144-call cache comparison
remain required before any speed promotion.

Local head8 attention matched synthetic forward/dQ/dK/dV bytes at 2,053 and 32,768,
but used 52,495,360 additional peak bytes. Current full32k memory margin is too
small for blind integration. The reviewed additive backend therefore uses
head8 only for local GQA2 contexts <= 16,384, and retains original V8 for every longer,
global or other-GQA call. Actual selected-six-call fullmodel gradient/output/state
and perUUID VRAM proof under the same resolved COMMON backend remains pending.
Component results establish no whole-cycle speedup.

The v56 snapshot records three disjoint 5090 acting owners, one frozen 4090 PP3
compactor, and independent CPU review/staging alongside rollout work. The second
group's original launch failed before any model HTTP call because `model_path`
was absent. Six errors and zero assigned rewards were preserved. An independently
reviewed argv fallback allowed a fresh infrastructure retry with the same fixed
seeds 490..495; no reward-conditioned retry occurred. At that snapshot, one of six
campaign groups and one actual optimizer update were complete.
See [ROOT v56](/home/kd/Desktop/proj/gemma_swe/workstation_campaign/current_parallel_dispatch_v56.json).

## Quality and completion

Quality improvement remains unmeasured. The fixed internal paired plan selects
validation #63 `fastapi_14360` and #1 `rich_3471`, seeds 2026100600/601, BASE/final
arms: eight attempts across two incident clusters. Both arms retain equal 24-call,
2400-second budgets, actual 8 GiB Docker caps, and a 9,900-second collector/remaining
owner window. Actual final-six completion, final export/resume, both native
qualifications and matched serving geometry/hardware remain mandatory.
The [393-pin successor review](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/paired_internal_validation_model_path_v1_independent_source_review.json)
passed CPU source checks; it admits no quality result.

Historical development and base-model exposure remain unresolved. Metadata
selection excludes the concrete TRAIN #69/validation #30 shared-issue lineage
from any generalization claim; actual optimizer data is #5. The selected pair is
eligible only within the disclosed internal protocol. The full partition family
is not claimed clean, and two clusters cannot establish external generalization.

Completion requires all 36 original fresh rollouts across six iterations, honest
zero-variance/update counts, exact final export/resume/native synchronization,
the actual matched elapsed target, and the paired evaluation with all failures
retained. This draft claims the verified first training cycle only.
