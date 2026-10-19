# Measurement readiness audit, v8

No GPU jobs, model/runtime imports, containers, profiling or heavy processes were
started. This audit reuses closed evidence and selects existing public request
indices; it does not generate prompts, answers, tests or verifier content.

## What is already valid

The full-quality-qualified original31B QAT serial PP6 baseline has a real600s
post-readiness window, all-six-GPU DRAM/PCIe/power coverage and zero preemptions.
It completed49 calls,735,794 recomputed prompt tokens and20,572 generated tokens.
Useful output throughput was34.2867tokens/s; prefill7019.54tokens/s;
decode48.265tokens/s. Board power averaged1442.57W, integrated energy865541.75J.
This remains a valid native baseline; do not rerun its unchanged actor workload.

Its useful-matrix MFU is7.4605–7.7021%, computed as accepted-target matrix FLOPs
(5.0318e16–5.1948e16) divided by600seconds×sum(209.5,209.5,165.2,165.2,165.2,209.5)
TFLOPs/s×1e12. These are dense BF16/FP32-accumulate reference rates for original
QAT model arithmetic, not an inferred physical INT4 utilization or board busy
percentage. Cached/scalar/rejected work is excluded; partial requests are bounded.
Qwen needs its existing separate precision-normalized/GDN reference bounds.

Recomputed actual qualified31B timing:
- Provider union547.630s (91.27% of the interval).
- Prefill request-counter sum104.821s; decode request-counter sum425.215s.
- Tokenization/dispatch union0.921s; outside-provider residual51.450s.

The serial policy makes decode the largest measured phase. Communication is
inside those model phases, so this evidence does not distinguish decode compute,
GPU communication or host launch bottlenecks. The100Hz hardware controller uses
`--trace=none`; DRAM and PCIe bandwidth cannot independently provide communication
critical-path duration. A model/scheduler execution timeline is still required.
The residual includes tools/setup/grading/retention and is not all tool waiting.

Qwen's original FP8/xhigh/MTP4 quality-engine short comparison already passed
162 measured responses plus3 warmups and96 actual numerical bindings, with
6.1–6.7% gains and equal aggregate MTP proposal/acceptance/position counts. This
is selected-kernel evidence, not full persistent decoding, full quality or a
600s final comparison. Aggregate counts do not supply per-request proposal,
verification or recurrent-state rollback traces. Reuse these successful checks
when their sources/configuration are unchanged.

## Coverage that is missing or rejected

Actual qualified31B prompts: only19/50 starts (38%) were20K–26K. Existing18-turn
replays: E2B/31B7/18 (38.9%), Qwen9/18 (50%). None is predominantly in that range.
Qualified31B APC is off and all recorded cached tokens are zero. Observed prompt
length drops near25K show dynamic histories, but length drops alone do not prove
which compaction policy or summary path ran. The configured threshold24576 is
preserved; compaction event/schema coverage needs explicit audit.

E2B's existing APC-on control failed unchanged token gates (6 cold/12 warm
mismatches). Do not repeat or promote that unchanged policy. Its uncached sticky
six-replica72-response screen passed and gave4.90x aggregate independent-request
throughput; this is not individual latency, generic HTTP batching, full quality
or a new MPK result.31B concurrency2 failed its frozen gate; its apparent raw
wall-time improvement is not a matched gain. Original serial policy remains.

No inspected retained final controller establishes actual request cancellation,
resumption, cache/state rollback or post-cancellation memory ownership for the
new MPK implementation. Adapter CPU state tests cannot replace those operations.
E2B native/API quality divergence and all other failed gates remain binding.

## Minimum next matched cohort

Use the existing model-specific source-pinned public replay files and select
sessions0,2,3,4, each turns0,1,2. This yields12 requests:7/12 long for E2B/31B,
9/12 long for Qwen, plus realistic shorter requests and a26K–27K tail. All source
trajectory hashes and canonical one-based task IDs were checked. No token or
message content was copied into this audit; exact token hashes and indices are
in coverage_v1.json. Different tokenizers/templates remain model-specific.

Run a new candidate's short correctness cohort first under its unchanged frozen
quality policy, natural stopping and remaining-context cap. This does not
replace any full corpus. Do not reuse historical fixed128/ignore-EOS speed
figures as natural-generation gains. Keep the32,768 combined ceiling and24576
compactor; the replay itself does not execute compaction or live tools.

After correctness/full-quality gates pass, seal one matched native/candidate
600s pair for this new workload and actual final configuration. Pair every
request's tokens, settings, cache state, output work and stopping; retain partial
window work and report common completed-cohort latency plus useful throughput
bounds. A fresh native window is justified by this changed long cohort; the
older qualified actor run is not its matched speed denominator. APC-off is the
initial qualified cache condition. Prefix-on or concurrency changes need their
own new correctness evidence; no repeated unchanged failed experiment.

A replay600s gain must be labelled a serving-replay gain. Claims about actual
closed-loop tool end-to-end time still require the real actor window with actual
tool events, original settings and unchanged quality. Different actor trajectories
cannot establish a kernel speedup. Preserve the existing actor evidence rather
than silently relabelling replay delays as measured tool execution.

Before serving claims, add short real cancellation/resubmission and growing
history tests with explicit native request IDs, abort acknowledgement, GPU
quiescence, epoch/pointer ownership and unchanged prompt/policy checks. Actual
model/tool outputs may become subsequent history; reference/verifier answers
must never enter prompts. For Qwen retain xhigh, trained MTP4, original FP8,
FP32 recurrent state and BF16 KV through all tests.

`next_matched_cohort_spec_v1.json` records the concrete selection, gates and
measurement requirements. It is not an admitted GPU job: the coordinator must
first seal exact sources/image/UUIDs/resources/command/timeout and confirm
exclusive GPUs0–5, excluding6. All final windows are exactly600s after readiness.
