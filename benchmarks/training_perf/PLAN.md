# Active optimization plan

Updated: 11 October 2026, 21:55 IST. The goal is active and incomplete.

## Current priority and success criteria

Establish all four original training recipes under the **32,768 combined-token
cap** before further speed tuning. Each baseline needs at least600 continuous
measurement seconds, including waits, useful MFU, actual DRAM/PCIe counters,
board energy and time graphs.
Natural documents/episodes need not pad to32K; padding and independent short
segments do not enlarge useful work. Preserve masks, original rewards, actual
behavior q, clipped GRPO objective, zero-variance skips and genuine Adam updates.
GRPO measurements include complete actor–learner cycles, with phase times separate.

Then target at least25% useful MFU over600 productive seconds on each recipe,
with appropriate numerical and training-quality evidence, before extending to
hours. Optimize measured bottlenecks; a flat graph does not prove a hardware limit.
Earlier8K small-SFT and<=2K large-SFT cohorts remain separate retained evidence.
Do not compound their gains or substitute inference operation timings for GRPO.

## Baseline evidence and next decisions

| Recipe | Sustained32K-cap baseline | Next dependency |
| --- | --- | --- |
| Small SFT | **17 genuine updates /607.237s /6.451% useful MFU /5398.4 input tokens/s /2372.55W six boards**. DRAM≥2381.39GB/s,≥28.350% nominal; minimum counter coverage99.9981%. | Numerical and pilot/broader quality held. Native attention dominates the short4090 trace; do not tune until all four baselines are established. |
| Large SFT | **3 genuine updates /676.362s /11.704% useful MFU /855.3 input tokens/s /2530.47W six boards**. DRAM≥3519.37GB/s,≥41.897% nominal; minimum counter coverage99.9964%. | Numerical and pilot/broader quality held. Backward≈181s/update, forward≈44s; GPU gradient sync≈15ms. Raw gathers and FP32 attention/replays remain hypotheses, not proved removable time. |
| Small GRPO | **No qualified complete-cycle result yet.** Actual32140-token selected-score/unit VJP fits GPU2:100 finite gradients; allocator18.45GiB live/19.73GiB reserved. No reward or Adam was fabricated. | Connect resident FP32 tiled learner to original K6/task order and actor reload. Synthetic operation references pass; retained1530-token full-policy comparison fails declared gates. Ablation isolates MLP score drift; attention-only scores are exact but gradients differ≤3.203%. Absolute accuracy remains unknown. |
| Large GRPO | **No qualified complete-cycle result yet.** Original BF16-softcap selected-head unit VJP fits all six cards with220 finite gradients and unchanged agreeing adapters;0 Adam/0 cycles. | Complete original task/cycle integration, actual rewards/update/reload and counters; inference component results remain separate. |

Both SFT baselines use the same six natural documents,32078–32212 tokens,
with original supervised loss and direct GPU gradient reduction on GPUs0–5.
The small recipe needs frozen native MLP chunks to fit; the large recipe uses
native W4/BF16 forward, represented BF16 input VJP and FP32 tiled attention with
native storage retirement. Every arithmetic qualification hold stays visible.
Board energy sums each rank's slightly different measured endpoints; excludes
CPU/RAM/PSU. Counter bytes have near-complete coverage but unknown edge bytes,
so displayed whole-loop bandwidth is an explicit lower bound, not an exact average.
Device counters include observed graphics owners; PCIe endpoint traffic does not
identify cable payload or distinguish host from peer traffic by itself.

Useful MFU excludes checkpoint replay, packing, padding and communication. The
six-card dense BF16/FP32-accumulation nominal reference is1124.1TF/s; DRAM nominal
reference8400GB/s. PCIeGen4x16 encoding capacity31.507692GB/s/card/direction is an
endpoint reference, not a proven fabric ceiling. GPU busy percentage is separate.

Small-GRPO actual TRAIN29 rewards are allzero: preserve the original skip.
The next canonical original TRAIN task is#31 fastapi_9425, selected without reading
its outcomes. Its published snapshot now matches the primary upstream Git tree.
Original grader/reference validation passes in12.789s on the accepted image; a relative Docker path error
in v1 is retained and v2 corrects only the output-path resolution. Captured local/global
attention operands/incoming also pass independent FP32 references with zero outliers
and maximum relative L2≈0.171%; this does not qualify all35 layers or whole-model quality.
Large GRPO original selected-head/unit VJP capacity v2 passed all six cards in239.17s, with no q/rewards/Adam fabricated. v1 retained a copied queue-identity rejection. The next fresh canonical task is#8 requests_7505 after retaining task7 incomplete capture; no missing reward is invented. Private integration corrects replicated-gradient clip norm and keeps export/reload forwards inside resident storage scopes.

Small GRPO task31 originalK6 integration has independent source review, current
full-content hashes and passive100ms counter checks. Actual actor/learner
allocation is GPUs0+2 (374.7TF/s), under exclusive reservation of GPUs0–5;
report its allocation separately from six-card SFT. The first run stopped at
the inherited120-second collector deadline. The360-second retry preserved the
same8 requests,512 generation tokens,30-second tools and seeds: attempt0
closed naturally with reward0 in131.168s. Attempt1 stopped at an extra guard
after its actual patch caused a Python SyntaxError. The unchanged original
grader rechecked that exact retained patch in6.299s: resolvedFalse, pytest exit2.
A narrow CPU classifier confirms an agent-introduced source syntax failure
against the passing reference/image control; genuine infrastructure failures
remain unknown. Resume must preserve each row's actual actor epoch/PID and
reuse completed work. An assembled group with scheduling gaps cannot qualify
a continuous ten-minute cycle trajectory. The independently reviewed307-source
continuation v4 closed in720.808s at21:07:28 IST: it kept the original logical
cycle and actual old actor identities, collected only seeds2–5 and installed
actual epoch validation in both parent and learner phases. All six actual
rewards are zero; the original rule skipped backward/Adam, then completed the
audit, adapter reload and fresh optimizer/RNG restore. The audit has a0.975
maximum action-logprob discrepancy versus the declared0.1 correspondence
limit; numerical/pilot/broader qualification remain held. No genuine learner
update or continuous full-cycle baseline is claimed. Prepare the next canonical
TRAIN task#40 rich_3468, with original seeds/objective and a fresh complete group.
Counter setup pauses learner before framework work and finalizes before ownership
cleanup. Whole-policy arithmetic remains provisional. Original file export/fresh
reload remains a measured cycle dependency; no directP2P reload qualification
is asserted.

Large task8 original actor/summary collection is prepared under an exclusive
six-card reservation: original21 CPU roles plus shared passive observers,
total26 CPU/152GiB/3600s. The first parent stopped before any service because
the benchmark virtualenv interpreter lacks required pidfd functions. Preserve
that failure and use the original system interpreter with the pinned pure
Python NVML binding. Source-review rejected an in-place v2 edit before dispatch.
v3 started original services but its recorder exceeded the compiled3300s limit.
v4 corrected the duration/single-UUID environment, then counter0 failed at
cuInit with131MB RSS under the original controller's inherited hard4GiB
address-space limit. Services drained cleanly; no episode/seed/reward was consumed.
The isolated six-recorder preflight passed in16.377s body/18.970s job with
unlimited outer address space and all six actual leases/closures. It did not
perform an isolated causal comparison or any training. v5 is now dispatched
with an outer recorder supervisor and the original4GiB collector child,
keeping actual leases/ownership and measurement gaps explicit. Collection
has0 Adam/0 full cycles; actual K6/CURRENT closure and genuine resident learner
update remain required. The original full-service collection closed cleanly at21:38:58 IST in1712.872s.
Actual seeds0–2 earned rewards1/0/0,42 acting calls and37,939 actions; no
compactions. The original service lifetime margin stopped before seed3 without
creating an outcome. All six passive counters finalized; coverage92.11–92.23%,
whole-parent DRAM≥463.315GB/s (≥5.52% of8400GB/s), six-board mean442.91W,
measured energy756,913.914J. Collection has0 Adam and0 complete cycles.
The actual CPU observer audit passed in1.145s with all original owner/episode
and numeric-epoch gates. The first CURRENT chunk reader retained a missing
nested-receipt route failure before output; fix that source route to the actual
six-card receipt, never manufacture a four-card queue receipt. Continue only
original pending seeds3–5 after exact native CURRENT/prefix closure.

## Execution order and resource discipline

1. Close and retain SFT counter/optimizer evidence → verify immutable timestamps,
   actual Adam counts and independent finite payload scans. **Done operationally.**
2. Qualify the GRPO capacity bindings at affected operations and retained inputs;
   prepare original task/actor/learner admission while cheap checks run.
3. Dispatch bounded genuine small-GRPO and large-GRPO cycles with explicit original
   tasks/seeds, phase accounting and counters; move past real zero-variance groups
   in canonical TRAIN order. No invented rewards, repeated consumed groups or fakeq.
   Fresh small task40 now runs under the exclusive six-card lease, actual actors/learner
   on0+2: independent328-source review passed, original task reset/grader passed,
   and the exact prior zero-step optimizer/RNG/consumed-group state carries once.
   Collect all six fresh original seeds; task31 actor rows are never reused.
4. Close>=600s trajectories and update the same four graphs. Keep missing evidence
   unknown; then revise the optimization plan from measured bottlenecks.

The root coordinates all heavy work. Physical GPUs0,1,5 are5090;2,3,4 are4090;
GPU6 and unrelated services remain excluded. Training comparisons reserve GPUs0–5.
Use queue leases and live owners;0% utilization does not release a card. Freeze
running sources, retain failures/controls and prepare the next bounded job before
an allocation ends. Productive tensors/gradient transfers stay on GPU/P2P.
CPU metadata/readout46, browser/server47, task preparation45, bounded grader43–44.
No uncontrolled performance overlap; temporary idle cards currently wait for
original GRPO cycle integration and qualification, not an availability inference.

Use default sub-agent settings. Two default sub-agents independently prepare the large continuation and review the small cycle/FLOP ledger. The small reviewer also checks the six new primary papers and pinned Unsloth default notebooks on CPU44. A third spawn reached the host thread limit; do not resume Astra agents or change configuration. Root coordinates dispatch and source integration.

## Local graphs and receipts

[Open baseline graphs](http://127.0.0.1:8878/benchmarks/results/training_perf/baseline_32k.html)
with four panels,12 plots and a shared actual IST date/time axis. Points link to
retained evidence; browser checks cover all panels, spacing, hover, links and mobile.
Refresh quietly after completed experiments/qualification decisions, using receipts
only. No training reruns for charts or chat GPU telemetry/notifications.

[Small readout](research/baseline32k-small-sft-readout-v3.json),
[large readout](research/baseline32k-large-sft-readout-v1.json),
[small endpoint scan](research/baseline32k-small-sft-endpoint-readout-v3.json),
[large endpoint scan](research/baseline32k-large-sft-endpoint-readout-v1.json),
[all experiment receipts](../results/training_perf/gpu_queue/jobs/).
Closed GRPO collection/skip bandwidth and power graphs now render separately
from still-unknown training MFU. All four panels/12 plots and14 distinct point
evidence links were verified in a GPU-disabled browser.

Research is parallel with the baseline critical path. Unsloth notebook source is
pinned to8daba2b3ee978ac22c3573f1ff1728683a1a6e3e; default dataset/model/loss
comparability and actual convergence evidence are checked before a reference run.
The user is choosing whether Unsloth is a separate cohort or the main baseline.
Default: retain original SWE/QAT cohorts and use separate Unsloth references.
The Stanford H100/NVLink interpreter-megakernel and AMD MI350 Fleet scheduling
ideas need hardware/workload adaptation; published gains do not apply directly
to our mixed4090/5090 PCIe hardware. Harness evolution/context management and
Korean vocabulary pruning are different interventions; they cannot count as
unchanged-objective hardware utilization improvements.

Historical source snapshots, failures and numerical controls remain immutable.
Commit owned changes only; preserve foreign edits and retained payloads.
