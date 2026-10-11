# Active optimization plan

Updated: 12 October 2026, 03:19 IST. The goal is active and incomplete.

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
| Large GRPO | **No qualified complete-cycle result yet.** Original BF16-softcap selected-head unit VJP fits all six cards with220 finite gradients and unchanged agreeing adapters;0 Adam/0 cycles. | Passive native layer0 K/V observation reproduces the earned rollout. Compare the original full learner row before resuming score-qualified cycles; inference component results remain separate. |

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

## Current decisions and critical path

1. **Large SFT arithmetic and performance.** The fused global dK/dV contraction
   passes the retained nonzero32K operation screen and takes5.189ms versus
   20.649ms native (3.9794×, three paired repeats). The masked full tile is an
   exact-zero regression. Smaller launch tiles were about3×/1.5× slower;
   retain the original64×64/eight-warp candidate, default off.
   The complete historical1924-token FW/VJP screen failed unchanged native and
   fused Y/gQ coordinate limits (15/88 outliers); all exact-zero rows pass.
   Steady whole-VJP timing was stopped. Check the shared outliers with sparse
   CPU higher-precision diagnostics on identical retained inputs before changing
   arithmetic. No new full-attention,32K training or quality qualification.
2. **Ten-minute measurement.** The actual one-update observer capacity run
   completed native work but cannot prove minute-by-minute useful FLOPs. All
   six strict CUPTI timestamp checks failed. Prepare a short loaded event-query
   overhead screen: actual NOT_READY-before / firstSUCCESS-after host bounds,
   with missing/error/straddling work unknown. No tolerance relaxation or
   interpolated completion times. Full600 verification stays held until this
   observer is checked under load and bound to the unchanged training streams.
3. **Large GRPO correspondence.** The auxiliary-output diagnostic changed the
   original score by0.025623 and was rejected for layer attribution. The passive
   existing-cache check then completed in36.243s: exact original q/full sampler/
   finalhidden/cache reproduction, actual1216 computed+394 scheduled tokens,
   one16KiB layer0 K/V row at actualslot3161. Next: compare post-normalization/
   RoPE K/V with the original full1646-token learner row, preserving the original
   score rejection and objective. No shortened row, manufactured reward/update,
   or inference-component substitution for a complete GRPO cycle.
4. **Small GRPO continuation.** Task46 completed all six original attempts with
   zero rewards, so Adam was correctly skipped. Its current job249.115s excludes
   the earlier failure/regrade/scheduling gap; whole logical-cycle time/MFU is
   unknown. The next canonical TRAIN task is#47 requests_7328. Snapshot/grader,
   exact carried-state and bounded worker/source admission remain prerequisites.
5. **Separate Unsloth reference.** The user confirmed official default notebooks
   and datasets as a separate cohort. Keep their default1024/8192 SFT and4096
   GRPO contexts separate from32K adaptations and native SWE/QAT. No official
   large31B GRPO notebook was found; any adaptation must be labeled. The isolated
   package lock is prepared; installation needs an enforceable aggregate disk
   bound. Do not change the native vLLM environment or download the19GB model
   into the current low-headroom filesystem.

## Evidence and next verification

- [SFT operation result](research/baseline32k-large-attention-fused-op-numerical-readout-v2.json)
  and [rejected launch alternatives](research/baseline32k-large-attention-fused-tuning-actual-readout-v1.json).
- [Whole-attention accuracy hold](research/baseline32k-large-attention-fused-op-integration-readout-v1.json);
  historical1924 numerical cohort, separate from current32K performance.
- [Rejected auxiliary observer](research/baseline32k-large-grpo-native-first-layer-readout-v4.json)
  and [calibrated passive K/V witness](research/baseline32k-large-grpo-native-KV-readout-v1.json).
- [Strict event-clock failure](research/baseline32k-SFT600-cupti-event-actual-readout-v2.json)
  and [conservative completion design](research/baseline32k-SFT600-event-envelope-design-v1.json).
- [Small task46 closure](research/baseline32k-small-grpo-task46-cycle11-readout-v1.json).

## Resource and execution rules

Root coordinates fresh admission and dispatch through gpu_queue.py. Every GPU
job has a decision, pinned imports/inputs, retained failures, exclusive all0–5
leases, explicit active UUIDs, memory and wall limits. GPU6 and unrelated services
stay excluded. Owned cards are unavailable even at0% utilization. Check owners,
leases, queue and disk headroom at normal dispatch/completion decisions. Keep the
next bounded job ready before analysing a closure when independent work permits.

CPU preparation is disjoint: root46, large-GRPO45, SFT integration/reference44,
independent observer review43; dashboard47. Do not edit a running worker's imports,
mutate paid compile caches, or compare competing GPU jobs. Retain8GiB disk
headroom. Proposed reserves are not enforceable aggregate disk quotas.

Qualification progresses through operation semantics/finite checks, numerical
accuracy and targeted training screens, then matched pilot/broader quality and
time/energy to equivalent quality. Exact hashes diagnose repeatability; they do
not qualify arithmetic-changing training. Reuse represented operands/oracles,
stop slower candidates, and never turn missing evidence into zero or a limit.

The [local dashboard](http://127.0.0.1:8878/benchmarks/results/training_perf/baseline_32k.html)
and machine-readable data refresh quietly after completed experiments and
qualification decisions. Keep its four panels minimal. Do not launch training
for dashboard data, enable chat telemetry or alter notification services.
Earlier iteration history is retained in experiment receipts and Git commits;
this file contains only the current plan. The optimization goal is incomplete.
