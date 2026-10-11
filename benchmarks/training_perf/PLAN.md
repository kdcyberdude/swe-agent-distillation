# Active optimization plan

Updated: 12 October 2026, 02:55 IST. The goal is active and incomplete.

## Current priority and success criteria

The updated goal covers six recipes: small/large SFT, small/large vLLM inference,
and small/large GRPO, under the **32,768 combined-token cap**. Establish a
reproducible baseline, profile the dominant bottleneck, rank concrete changes,
implement and qualify them, then repeat. Sustained validation needs a continuous
600-second interval after warm-up, including communication and waits, useful MFU,
actual DRAM/PCIe counters, board energy, per-GPU and aggregate time graphs.
Natural documents/episodes need not pad to32K; padding and independent short
segments do not enlarge useful work. Preserve masks, original rewards, actual
behavior q, clipped GRPO objective, zero-variance skips and genuine Adam updates.
GRPO measurements include complete actor–learner cycles, with phase times separate.

Progress through10%,15%,20%,25% useful MFU. A milestone requires every recipe to
meet the target over the full600 seconds **and each of ten one-minute windows**,
with appropriate numerical and behavior/quality evidence. Existing SFT averages
alone do not prove the new per-minute requirement. Inference includes prefill
and decode; GRPO includes rollout generation, rewards and learner updates.
Extend validated gains to hours. A flat graph does not prove a hardware limit.
Earlier8K small-SFT and<=2K large-SFT cohorts remain separate retained evidence.
Do not compound their gains or substitute inference operation timings for GRPO.

## Baseline evidence and next decisions

| Recipe | Sustained32K-cap baseline | Next dependency |
| --- | --- | --- |
| Small SFT | **17 genuine updates /607.237s /6.451% useful MFU /5398.4 input tokens/s /2372.55W six boards**. DRAM≥2381.39GB/s,≥28.350% nominal; minimum counter coverage99.9981%. | Numerical and pilot/broader quality held. Native attention dominates the short4090 trace; the exact600-second/per-minute milestone remains unverified. |
| Large SFT | **3 genuine updates /676.362s /11.704% useful MFU /855.3 input tokens/s /2530.47W six boards**. DRAM≥3519.37GB/s,≥41.897% nominal; minimum counter coverage99.9964%. | Numerical and pilot/broader quality held. Backward≈181s/update, forward≈44s; GPU gradient sync≈15ms. Raw gathers and FP32 attention/replays remain hypotheses, not proved removable time. |
| Small vLLM inference | No independently qualified continuous600-second prefill+decode baseline with ten one-minute MFU windows yet. Existing inference components and actual rollout receipts remain retained. | Bind useful query/head/attention FLOPs to actual scheduler rows and an explicit allocation; preserve32K combined cap, precision, sampling and concurrency. |
| Large vLLM inference | No independently qualified continuous600-second prefill+decode baseline with ten one-minute MFU windows yet. Current single-row actor and header-derived roofline remain separate component evidence. | Quantify prefill/decode, actual cache reuse, concurrency, launch/wait time and per-GPU imbalance before selecting persistent/fused scheduling changes. |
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
update or continuous full-cycle baseline is claimed. The fresh canonical
TRAIN task#40 rich_3468 closed at22:04:50 IST:878.950s job/875.550s parent,
all six new original attempts and48 acting calls/15,317 action tokens.
All rewards were zero, so original backward/Adam remained skipped. Prior
zero-step optimizer/RNG/consumed state carried exactly once; no old group retrained.
Actual correspondence mean0.01605 passes0.02, maximum0.67674 exceeds0.1.
Keep numerical/pilot/broader qualification held. Current-job DRAM≥94.819GB/s
(≥3.386% of actual two-card2800GB/s reference), board energy182,937.219J/
mean209.756W; counter coverageGPU0 91.57%,GPU2 5.02%, missing bytes unknown.
The next canonical TRAIN task#43 rich_3675 passed original snapshot, upstream
tree and reference/empty-patch grader controls. Independent348-source review
and exact prior zero-step state carry passed. Actual v6 startup failed after
43.878s before its first original episode: the task wrapper omitted the native
snapshot UPSTREAM field and exposed the wrong SOURCE. Retain the failure and
repair the wrapper append-only; execute the actual collector metadata path on
CPU before fresh admission. No task43 outcome or seed was consumed by v6.
The repaired binder v2 passes the actual original collector callback path.
Independent review caught and then verified a restored transitive binder-v1
source pin before dispatch. Metadata8 retains implementation7 unchanged;
fresh root admission and all-six leases passed. Task43 v8 closed with exit0 at
23:31:18 IST after884.287s; the original zero-variance rule skipped Adam.
Actual48 calls/14,634 actions have mean score error0.01642, maximum0.61221
against the unchanged0.02/0.1 limits: numerical and quality qualification remain
held. Next canonical TRAIN#46 requests_7309 passed the original reset and
reference/empty-control grader;#44 validation and#45 test were skipped without
reading outcomes. The next binder and exact31+40+43 zero-step state carry are
frozen and reviewed across379 source pins. Task46 v9 stopped during startup
after2.041s: root issued its authority about635 seconds before dispatch, exceeding
the unchanged60-second initial freshness limit despite an open3660-second total
validity. No episode was reached. Retain this failure; prepare append-only
metadata10 and mint fresh authority immediately before an available dispatch.
Never pre-admit a queued job that will wait beyond its initial freshness limit.
Metadata10 reuses the exact frozen9 actor/learner/launcher. Root independently
hashed all390 published pins, issued authority immediately before enqueue, and
observed live startup about22 seconds later. The actual parent passed initial
admission and entered the original episodes under an exclusive all-six lease.
No task46 result or genuine optimizer update is claimed before closure.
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
nested-receipt route failure before output. The append-only route correction
passed all six actual chunk exports and three native joins; original stable-epoch
assembly and independent source review preserve the paid0–2 prefix exactly.
Epoch1 continuation v6 was dispatched with fresh leases and484-source review,
but its wrapper rejected the original --capacity child argument during startup;
no seed3–5 was consumed. Retain that closed failure. Prepare an append-only
argument-routing repair and a fresh exclusive admission; never reroll paid0–2
or manufacture a four-card queue receipt. The original CLI repair passed CPU
checks and v7 closed cleanly at22:38:45 IST in1203.734s. Original seeds3+4 earned
rewards0/0,26 calls/27,247 actions; the unchanged service lifetime margin held
seed5 without an outcome. Actual observer audit passed in1.123s; all four CURRENT
chunks and two native joins passed. Original stable-epoch assembly retains
five attempts across two real service epochs:68 calls/65,186 actions,
rewards1/0/0/0/0, only seed5 pending. v8 is now dispatched for seed5 only, with
fresh all-six leases and the exact imported controller/parent source closure.
It closed at23:13:06 IST after1358.867s. The actual original seed5 completed
with reward1,60 calls/28,209 actions and no compactions. All six earned rewards
are now1/0/0/0/0/1; no completed attempt will be rerun. Queue exit1 records only
GPU2 counter-finalization failure. Original rollout provenance/closure review
must preserve the failed measurement as unknown, without inventing outer success.
The specific failed-observer-only reader8 passed actual CPU audit, eight
original CURRENT chunks and native join; no missing counter closure was fabricated.
Original complete-K6 assembly and handoff passed in2.087s/200.5MB RSS:
128 calls/93,395 actions, all six original rewards and three actual service epochs.
Scheduling gaps prevent a continuous whole-cycle qualification from this assembly.
The first-segment cost PREP was materialized, but fresh admission rejected one
obsolete unused ancestor worker-v1 source pin. No GPU job was dispatched.
The unused worker-v1 source matches its original committed bytes; the inherited
hash had no supporting source lineage. Append-only worker/controller/root2 paths
correct that one pin without changing executable arithmetic. Independent CPU
review and334-source admission passed. Diagnostic v2 failed at startup in2.041s:
its wrapper omitted the controller's public require helper; no GPU work ran.
Append-only worker/controller/root3 restores the complete enumerated interface.
Its CPU proof exercises the actual original controller to the lease boundary;
fresh admission passed. The all-six v3 diagnostic closed in14.082s before model
construction when the actual learner rejected the handoff's older evaluation
contract reference. The producer must bind evaluation_contract_v2.json, then
execute the complete original verify_preparation path on CPU before fresh cost4
admission. Exact earned rollouts are retained and reused; no episode is rerun.
This diagnostic measures selected-call cost/parity only, with no Adam or complete
cycle qualification. Failures and preparation receipts remain retained.

The corrected contract-v2 handoff passes the complete original preparation and
rollout checks on all128 calls/93,395 actions, reusing the exact retained bytes.
Cost4 then reached model construction but stopped in22.355s on the diagnostic's
serial-schedule assertion. Source inspection establishes that the actual inherited
v25 learner already aliases v11.parallel_segment_schedule:128 calls run in22
waves, with up to six real calls and only final nativeT2 padding. The prior
serial-fixture parallel candidate is inapplicable and must not be deployed.
Its CPU proof does not prove an optimization of this active binding. Correct
the observer's per-wave metadata and test the actual first parallel wave, with
the same full-K6 normalization and one GPU AVG, before extrapolating cycle cost.
GPUs0–5 are currently free by leases/owners; dispatch waits for that corrected
bounded diagnostic. Small task46's complete held controller and379 source pins
are ready for independent root admission as the next useful cycle. GPU6 remains
excluded. No milestone or physics limit is claimed. The independent six-recipe
receipt audit records exact600-second, ten-window and inference/learner gaps.

## Execution order and resource discipline

1. Close and retain SFT counter/optimizer evidence → verify immutable timestamps,
   actual Adam counts and independent finite payload scans. **Done operationally.**
2. Qualify the GRPO capacity bindings at affected operations and retained inputs;
   prepare original task/actor/learner admission while cheap checks run.
3. Dispatch bounded genuine small-GRPO and large-GRPO cycles with explicit original
   tasks/seeds, phase accounting and counters; move past real zero-variance groups
   in canonical TRAIN order. No invented rewards, repeated consumed groups or fakeq.
   Fresh small task40 closed under the exclusive six-card lease, actual actors/learner
   on0+2: independent328-source review passed, original task reset/grader passed,
   and the exact prior zero-step optimizer/RNG/consumed-group state carried once.
   All six fresh original seeds earned zero; task31 actor rows were never reused.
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
The user confirmed separate Unsloth baselines. Retain original SWE/QAT cohorts
and prepare separate32768-cap references using the pinned default datasets.
The existing environment lacks the required training libraries and has notebook
version conflicts; resolve a separate environment without changing pinned runners.
Local E2B payload matches the pinned repository but loader metadata differs.
Published Unsloth/Zoo2026.10.3 and FineTome dataset revision/schema are pinned.
The official31B four-bit mapper points to a19.082GB prequantized repository,
so a second62.55GB BF16 copy is unnecessary. Loader/kernel ABI qualification,
the isolated dependency lock and adapted31B GRPO script remain dependencies.
Pinned notebook Transformers5.5 conflicts with inherited vLLM0.30; default
fast_inference=False references must use a separate environment.
No Unsloth run or convergence result is claimed.
The isolated metadata-only lock now resolves101 exact hashed packages, excluding
vLLM. Header-only selection proves2.974GB of wheels; installation and ABI remain
unqualified. Enforce a separate12GiB install budget and preserve existing pinned
environments. The compatibility PREP's rounded nanosecond stats are unusable for
identity; exact native-Python stat joins in the lock manifest match retained proofs.
The Stanford H100/NVLink interpreter-megakernel and AMD MI350 Fleet scheduling
ideas need hardware/workload adaptation; published gains do not apply directly
to our mixed4090/5090 PCIe hardware. Harness evolution/context management and
Korean vocabulary pruning are different interventions; they cannot count as
unchanged-objective hardware utilization improvements.

The large acting-only phase and deliberately one-real-call diagnostic have a
conditional209.5/1124.1=18.637% compute ceiling on the six-card reference before
overhead; this does not apply to the active parallel learner or prove a hardware
limit. Its actual inherited schedule already processes up to six genuine calls
per wave. Measure full wave costs, length imbalance, forward/backward and native
selected-head density before choosing load balancing, attention/kernel fusion or
transport changes. The prior serial-fixture candidate is retained as rejected for
this binding; no purported6x schedule gain is earned. The learner4 timing observer
keeps actual host brackets without extra synchronization, but its flat-index
descriptions need an append-only correction for the actual parallel wave indices.
The first genuine K6 update remains held for full-group cost/density admission.
The header-derived decode roofline separates actor-only from whole-cycle MFU:
single-row weight streaming has low arithmetic intensity, so kernel fusion alone
cannot promise25%. Cache/KV reuse and traffic uncertainty prevent a global
hardware-limit claim. Keep the learner and inference hypotheses separate.
See [primary-paper hypotheses](research/baseline32k-paper-hypotheses-20261011.md)
and [separate Unsloth readiness](research/baseline32k-unsloth-reference-readiness-v1.json).

Historical source snapshots, failures and numerical controls remain immutable.
Commit owned changes only; preserve foreign edits and retained payloads.

The actual first-native-parallel-wave cost5 diagnostic stopped after21.926s
before its first policy forward. All six failure ledgers identify the original
no-grad parity audit entering eval mode inside a storage binding that accepts
only training mode. This is a setup failure, not a measured compute bottleneck
or a numerical rejection. Prepare a narrow append-only binding for that original
eval audit, execute its actual context manager on CPU, and preserve all native
training/math/q gates. Completed original Task8 episodes remain immutable.
Both failures are retained in
[setup failure readout](research/baseline32k-grpo-setup-failure-readout-20261012-v1.json).
The two default agents now own these independent startup repairs; root owns
fresh admission and controlled GPU dispatch. Inference600 observer preparation
resumes after the small admission route is ready. Existing inference30s/64-row
profiling excludes prefill and cannot be stretched into a600-second baseline.
Cost6 reached the real score comparison and failed the unchanged mean0.02/max0.10
limits on all six ranks; it ran no backward or optimizer step. The longest-context
wave21 remains held. The actor's native-IR standalone RMS path differs from the
learner's native CUDA norm; test this specific arithmetic seam before interpreting
the correspondence failure as a derivative error.
Norm8 stopped after21.871s at an input-requires-grad guard during the original
no-grad audit. Actual CPU Torch proves a flagged input/view can exist without
constructing a backward graph. Prepare append-only9 that preserves the no-grad
requirement and zero backward/AVG/Adam, changing only that incorrect flag guard.
No numerical improvement or full-body equivalence is inferred from norm8.

Small10 retained five paid Task46 attempts before its collector rejected the
fifth candidate's indentation error. An unchanged native grader on that exact
patch/image/tests now returns exit4, resolvedFalse and failed-candidate reward0.
The first grader invocation failed before grading because its512MiB address-space
limit blocked Docker's Go runtime; the32GiB virtual-address retry retained the
same4GiB Docker RAM bound and finished in4.059s. Validate the original trajectory,
density, actor identity and source joins before promoting prefix0–4; collect only
undispatched attempt5. Preserve unknown whole-cycle time across the scheduling gap.

The two SFT timing adapters now have exact native source inverses and independent
CPU reviews. Observation overflow preserves native work and marks capture unknown.
They still need common post-warmup clock ingress, runtime capacity/overhead checks
and actual counters/quality joins. Broad host bounds can produce zero minute lower
bounds; that means insufficient timing evidence, not a hardware limit.

Norm9 reached the actual six-call comparison in30.036s and still failed all six
max-error gates. Outliers above0.1 fell from45 to34, but some ranks worsened and
the dominant rank1 first action remained1.7426 apart. This is no qualified gain.
The actual sampled token100, position1610 and independent CURRENT raw-head score
agree within6e-7; captured actor hidden values were not saved. Test M<=128 versus
M1 and a bounded FP32 reference on identical actual learner hidden states before
attributing the mismatch to the body/cache. No norm variants or relaxed gates.

The actual small prefix producer validated40 earned density calls in0.925s,
preserving all five old actor identities/rows and native failed rewards. Prefix
reuse is qualified; the six-attempt group, learner and whole-cycle measurements
are not. Prepare the exact only-index5 continuation with original carry-once
guards and an explicit unknown joined whole-cycle time. Keep Unsloth references
separate as confirmed by the user; no installation or training result is claimed.

The retained natural32K large SFT run's rank0 measured-update means are44.288s
forward,181.051s backward,0.01429s gradient AVG and225.447s per update. Perfect
gradient AVG saves only0.00634% of that observed update; prioritize backward
attention fusion and redundant replay. Current useful MFU11.704% implies about
105.55s/update for25% average at the same useful work/1124.1TF/s reference, a
2.136x throughput requirement. These are bounds derived from the measured,
still-unqualified baseline, not a promised gain or consistent-minute result.
Removing one inner replay also needs genuine reversed-layer completion witnesses:
the original raw-owner cursor rejects retirement with four VJPs but no recorded
layer completion. Preserve all120 gathers, VJPs and drains; no fabricated visits.

Current dispatch plan (2026-10-12 01:50 IST): the large SFT capture capacity
screen passed with native reset warmup and one real measured update on all six
GPUs. Actual all-rank common-clock coverage is226.147s; all15 forward/VJP/replay
groups, selected-head chunks,220 gradients,240 gathers and cleanup passed.
However, completion envelopes span entire44s forward/181s backward phases;
they cannot prove each minute's useful MFU. Hold full600 dispatch until tighter
device timestamps are qualified. Prepare a minimal event timestamp observer,
a fused global-attention dK/dV operation screen and the retained-prefix GRPO
body diagnostic on separate CPU cores. Root coordinates fresh admission and
exclusive allocation follows prepared work and live lease evidence; GPU6
remains excluded. No new
MFU, overhead or quality promotion is earned by the capacity result. See
[capacity evidence](research/baseline32k-large-SFT600-observer-capacity-readout-v1.json).

Small11 completed the original Task46 six-attempt group with47 calls/17,070
actions and six zero rewards. The original zero-variance skip restored/exported
state with zero optimizer updates. Old0–4 identities were reused unchanged;
only5 was newly collected. Current-job249.115s excludes the earlier failed
parent/regrade/scheduling gap, so whole-cycle time/MFU remain unknown. Canonical
next TRAIN task is#47 requests_7328; prepare only after joining actual46 state.
See [Task46 result](research/baseline32k-small-grpo-task46-cycle11-readout-v1.json).

Large HEAD10 repeated control6 M128 scores exactly on all1,658 retained actions.
M1 changed scores by at most0.0000803; the six prescribed worst-action M1 raw
logits equal the FP32-dot reference rounded to BF16. This cannot explain the
rank1 first-action1.7453 mismatch, and all six original q gates remain failed.
Next: reproduce the retained native actor scalar on the fixed1610-token prefix,
then compare its actual pre-head BF16 hidden state. This is a separately labeled
diagnostic, not an earned rollout or learner update. No head/norm variants or
relaxed gates. See [HEAD10 evidence](research/baseline32k-large-grpo-common-hidden-head-readout-v1.json).

The detached body diagnostic's first two attempts failed during setup, before
any token score/hidden witness:16.318s for an overlong Unix socket path and
103.077s for native callback serialization. The third attempt closed successfully
at02:12:29 IST in97.617s. Its cold-cache native score is−0.228931 versus the paid
behavior score−0.205571:0.023361 apart, exceeding the declared0.0001 historical
reproduction limit. Native versus learner final-hidden relativeL2 is0.491831;
historical actor hidden is unknown. It has zero backward/Adam/full cycles and
earns no training qualification. The prepared v4 changes only warm-prefix/cache
correspondence: reset, exact paid1240-token prefix with one discarded unforced
token, then the same1610-token target. Actual computed/scheduled tokens are
required; historical cache hits are not inferred. See
[root readout](research/baseline32k-large-grpo-native-body-replay-independent-readout-v3.json).

The first45-second event timestamp probe stopped after3.638s because actual
CUDA context startup added391MiB on4090/504MiB on5090, above its256MiB allowance.
No clock qualification was earned. A bounded append-only1024MiB context allowance
and cleanup repair are being prepared with identical event-only C arithmetic.
The native SFT fixture capture is now running on all0–5, with its original
warmup/reset/one real update and600-second ceiling. It captures two real global
dK/dV contraction fixtures outside performance qualification. The fused kernel
remains default off until matched represented-BF16 operands, an FP32 reference
and operation timings earn promotion. It replaces32 serial dK/dV matrix calls
per global query/KV group without gradient atomics; whole-training gain is unknown.
Next dispatch: short event-clock retry, then the ready native-body counterfactual
or attention numerical screen as earned fixtures and source reviews permit.
Keep useful independent CPU preparation running; do not pre-admit waiting jobs.

The user confirmed the official Unsloth defaults as a separate reference cohort.
Retain the existing32K SWE/QAT cohorts and their quality holds. Isolated package
installation remains held on enforceable disk bounds; the native environment
and ongoing pinned jobs are unchanged.

Latest closed decisions: BODY5 reproduced the original CURRENT score exactly
and the entire BF16 sampler row hash, with actual0 warm/1216 target cached tokens
and final computed1216/scheduled394. Behavior differs only5.96e-7. This explains
the0.02336 cold-native delta, not the1.7453 learner mismatch. Native/learner
final-hidden relativeL2 remains0.495544; prepare first-layer correspondence on
the original full1646 learner row and the matching native1610 prefix.
The attention capture closed after484.011s with a PM0 finalization timestamp
failure. All six native reset/warmup/Adam/raw drains and240 gathers completed,
and the changed adapter agrees. A narrow failed-observer readout qualifies
only provenance of969,008,128B real BF16 operands; failed outer/PM/parent
teardown/timing remain visible. Root independently streamed all12 operands.
The first numerical screen stopped in5.008s before JIT because the first tile
failed its nonzero-gradient requirement. Actual bit statistics show the full
tile is outside the supervised mask and has exactly zero incoming/dS; the tail
contains all47 supervised rows and nonzero gradients. Reuse the same12 operands:
full as an explicit zero-gradient regression, tail as the required meaningful
VJP case, with unchanged candidate and declared FP32 comparison tolerances.
The event-clock retry closed after8.154s. All192 events joined the actual
devices, sources and inherited leases; all six strict timestamp checks failed.
Cleanup completed. Do not widen tolerances retrospectively or claim a clock
qualification: normalized timestamp uncertainty needs primary-source review.
Next dispatch is the attention numerical screen; prepare first-layer native
correspondence and learner hooks on disjoint CPU cores while it runs. Freshly
admit each bounded GPU job only when its inputs, sources and decision are ready.

The retained attention numerical retry completed in8.115s. On the genuine
supervised tail, the original global dK/dV contraction took20.649ms versus
5.189ms fused:3.9794× provisional operation gain over three paired repeats.
Both native and candidate meet the declared finite/FP32 diagnostic limits,
with no coordinate or row outliers. The full tile is an exact masked-zero
regression, not a general-gradient qualification. Actual cubins have255
registers and160/264B stack; measured spill traffic/occupancy remain unknown.
Next: reuse the real historical1924-token complete Q/K/V/incoming fixture for
whole-attention FW/VJP accuracy, separately from the32K performance cohort;
prepare two small launch-only alternatives against the same earned32K planes.
Native first-layer correspondence is running with early auxiliary outputs
and a fresh bounded cache. Require original q/full sampler/finalhidden/cache
calibration before layer attribution; passive learner hooks retain the full
original1646-token row. No new training MFU/quality milestone is claimed.
