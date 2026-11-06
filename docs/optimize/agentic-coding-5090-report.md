# Single RTX 5090 agentic-coding optimization

This is the receipt for the original four-configuration pass. Its retained reference was 32/12 actors. The later user-directed throughput defaults and verified GPU/CPU handoff are described in [the follow-up report](agentic-coding-5090-pipeline.md); the original batching control is preserved in `single_gpu_reference_tuning.json`. Statements about retained defaults below refer to the original pass.

The fastest measured configuration completed the two full public-train cohorts in **19.16 minutes after serving readiness**, versus **25.21 minutes** for the frozen reference (24.0% less time, 1.32× throughput). It was **not promoted**: E4B had seven ungraded attempts versus two. The reusable configuration remains 32 E2B agents, 12 E4B agents, 64 maximum sequences and an 8,192-token scheduler budget.

These are local public-train measurements, not certified private competition accuracy. All 129 canonical tasks were attempted once per model in every complete comparison, with original checkpoints, no adapters and no fine-tuning.

## Required objectives and retained result

No tuning change was retained. The stored reference therefore remains the final reference snapshot; this identity is not a newly measured speedup.
- Combined cohorts: reference 1,512.59 s → retained reference 1,512.59 s; applied change 0 s (0%). Target ≤1,008.39 s is unmet. Fastest observed alternative: 1,149.79 s, a 362.80 s (23.99%) reduction; rejected by the combined quality gate.
- E2B cohort: reference 576.28 s → retained reference 576.28 s; applied change 0 s (0%). Target ≤384.19 s is unmet. Fastest observed alternative: 428.00 s, a 148.28 s (25.73%) reduction; rejected by the combined quality gate.
- E4B cohort: reference 936.31 s → retained reference 936.31 s; applied change 0 s (0%). Target ≤624.20 s is unmet. Fastest observed alternative: 721.79 s, a 214.51 s (22.91%) reduction; rejected by the combined quality gate.

## Complete comparisons

- Reference, 32/12 agents, seq64: E2B 576.28 s, 3 resolved, 101 graded; E4B 936.31 s, 8 resolved, 127 graded. Combined 1,512.59 s.
- Experiment 001, runtime-history order with reference density: censored after E2B exceeded the predeclared 587.81 s non-regression bound. 128 tasks had completed; all 129 partial/complete episode records were retained. E4B was not launched. No accuracy or speed claim is made from the partial cohort.
- Experiment 002, 64/24 agents, seq128: E2B 633.61 s, 3 resolved, 108 graded; E4B 789.39 s, 9 resolved, 123 graded. Combined 1,423.00 s. Rejected: E4B ungraded count rose from 2 to 6; E2B was also slower.
- Experiment 003, 32/24 agents, seq64: E2B 658.81 s, 5 resolved, 104 graded; E4B 848.27 s, 9 resolved, 122 graded. Combined 1,507.08 s. Rejected: E4B ungraded count rose to 7.
- Experiment 004, 128/48 agents, seq128: E2B 428.00 s, 5 resolved, 104 graded; E4B 721.79 s, 10 resolved, 122 graded. Combined 1,149.79 s. Rejected: E4B ungraded count was 7 (6 context/no-patch outcomes and one additional verification without a nonnegative test exit code).

The fourth controller took 1,467.67 s (24.46 minutes) including cold startup, model switches, cleanup and readout. Its task intervals total 1,149.79 s; the remaining 317.88 s is non-task overhead, not a separately measured compilation-only cost.

## Token throughput, MFU, power and bandwidth

- E2B, experiment 004: 5/129 raw resolved (3.88%); 104 graded. Generated output 2,257 tokens/s and uncached input 5,674 tokens/s over the full cohort. Useful matrix MFU 18.78%; sampled mean board power 313.23 W; mean GPU busy 77.55%; observed device energy 0.0371 kWh, excluding startup.
- E4B, experiment 004: 10/129 raw resolved (7.75%); 122 graded. Generated output 1,145 tokens/s and uncached input 6,194 tokens/s over the full cohort. Useful matrix MFU 31.61%; sampled mean board power 382.38 W; mean GPU busy 87.85%; observed device energy 0.0764 kWh, excluding startup.

The token rates above use the entire task interval, including tools, grading and waits. They are not isolated prefill-kernel or decode-only rates. MFU counts useful dense-equivalent matrix operations against a fixed 209.5-TFLOP/s BF16 reference, using exact per-request cache usage. Cached queries, padding and scheduler recomputation are not counted as useful work. Power and GPU busy are separate diagnostics.

The original API responses omitted per-request cache details. Complete native counters support conservative reference MFU bounds of 12.37–18.17% for E2B and 16.17–21.22% for E4B. Missing cache usage is never treated as zero. The later runs enabled usage details and have exact per-request accounting. Changes in uncached prefill work and request trajectories also affect MFU; it is not an accuracy measure.

Read-only 60-second locating samples in experiment 004:
- E2B: Tensor Active 32.43%, SMs Active 82.13%, DRAM reads 669.16 GB/s and writes 76.82 GB/s; 100% counter coverage.
- E4B: Tensor Active 49.26%, SMs Active 86.99%, DRAM reads 553.00 GB/s and writes 74.02 GB/s; 99.964% counter coverage.

These loaded windows mix real prefill and decode. Tensor Active is not MFU. They are not sustained 600-second qualifications or matched windows against other profiles. The separate reference E4B 600-second capture remains retained. **50% useful MFU was not achieved.**

## Opportunity versus result

No change was retained, so there is no confirmed retained contribution to add up. The pre-dispatch forecasts remain in the experiment log.

- Runtime ordering: a fixed-service E2B projection suggested a conditional reduction from about 569 s FIFO to 373 s with longest tasks first. The real run was censored after a previously short task (#82, `fastapi_14953`) became a long agent loop. The assumed fixed service times did not hold.
- Additional batch density: benefit was initially unknown; low hardware tensor activity and KV headroom justified a full-cohort test. Experiment 002 generated 90% of its E2B tokens by about 293 s versus 356 s in the reference, but its final tail grew and full E2B completion regressed. Bulk progress did not establish an end-to-end gain.
- Model-specific E4B density: the pre-dispatch conditional forecast was about 147 s saved on E4B if the experiment-002 result persisted and quality passed. Experiment 003 saved only 88.03 s against the same frozen reference, with failed quality; this did not confirm the forecast.
- Near-cohort admission: the forecast named roughly 240 s of observed E2B grading tail and 188 s in a separate E4B example as opportunities, explicitly not additive predicted savings. Experiment 004 saved 148.28 s E2B and 214.51 s E4B against the original reference. The combined setting still failed its quality gate.

A useful standalone E2B component comparison is experiment 003 → 004: 658.81 s → 428.00 s (35.0% less time), with the same 5 resolved / 104 graded, and 16.660 → 16.841 PFLOP useful matrix work (about 1.1% more). E4B runs later in separate containers, so it was not executing during these E2B intervals. This observation supports an E2B-only follow-up, but it is not a confirmed integrated profile and does not authorize promoting the rejected combined configuration.

## Evidence quality and accuracy limitations

- The original 32-agent E2B settings took 576.28 s initially and 658.81 s on a fresh repeat, a 14.3% difference. Temperature is 0.2; agent trajectories and tool/grading waits vary. The selection protocol used one complete sample per configuration and a 10% relative comparison threshold, not a statistical confidence bound.
- Every complete attempt passed canonical-cohort, source/provenance, actor-isolation, context and generation-contract checks. Actual organizer-library CPU regressions passed 104 tests with one fixture-dependent skip; the new readout/ordering/FLOP checks passed. No math, precision or kernel implementation was changed during this pass.
- All 129 supplied-reference positive controls were run privately: 74 passed and 55 failed. Verified issues include missing `inline_snapshot` (28 controls) and `dirty_equals` (9, overlapping), skipped test-dependency provisioning in subprocess mode, and a representative Requests control failing with network unreachable. Other reference failures remain incompletely diagnosed. These failures prevent treating the raw resolved counts as clean model accuracy.
- An offline dependency-resolution dry run made no package changes. It found the provided test-wheel set lacks a compatible `greenlet` build required by HTTPBin under this runtime. A complete repair needs an approved compatible dependency or matching reference environment, then controls before rerunning accuracy.
- Summary and task labels use the actual `pytest_exit_code` field. An ad-hoc status query and density dashboard labels initially used the wrong field; those labels were corrected and their totals independently matched to the validated readouts. The measurement results and decisions always used the correct field.
- No holdout was configured: selection and reporting use the same public cohort. No unseen-task generalization claim is made. Report-only case regressions/new resolutions are preserved in `case_deltas.json`.
- No independent final original-to-winner confirmation was run because every combined candidate failed a gate or was censored. The retained defaults are unchanged. Candidate gains are unconfirmed and are not deployed defaults.

## Fixed contract and resource limits

Original Gemma-4 E2B/E4B QAT W4A16 checkpoints; BF16 activations/KV; no fine-tuning/adapters. Official mini-SWE declarative ADK profile, temperature 0.2, top-p 0.95, maximum output 16,384, configured thinking budget 4,096. Context is 32,768 combined input/reasoning/output/summary tokens. The executable organizer compactor uses trigger 14,336, interval 15, overlap 2, retained events 5. There is no separate summary allowance.

Agent cap 180 minutes/task, 100 tool calls and 500 model turns; 210-minute outer task safety bound. Native vLLM 0.30.0, Torch 2.13.0+cu130 and Transformers 5.17.0 differ from the organizer notebook's vLLM 0.19.1 reference and private hardware. The comparison controller is bounded to 2,400 seconds and can preserve a censored optimization attempt before its agent cap.

One RTX 5090, UUID `GPU-1738707b-dfa6-96df-839a-a291d4272011`; default 600 W board limit unchanged. UUID leases/current-owner checks; GPU6 excluded. Docker network disabled, 24 CPUs, 128 GiB RAM, four workspace setups, 64 GiB scratch margin. Reference/verifier inputs stay private from acting model UIDs. Only concurrency, sequence limits and runtime-history ordering changed in measured configurations; the scheduler token budget remained 8,192.

## Remaining work

1. An E2B-only integrated profile retaining conservative E4B settings is worth validating, based on the matched-count E2B observation. It is an unmeasured combination and needs fresh full confirmation; testing a fifth configuration requires extending the four-configuration approval.
2. Repair test-environment provisioning and 32K request-budget handling before relying on model accuracy. The standard compaction interval can leave a prompt too large for a requested 16K output; the native server correctly rejects it. Neither caller budgeting nor dependencies were changed in this frozen pass.
3. Measured idle periods after `submit_patch` support separating CPU grading from GPU serving for a production queue. Keep other real evaluation jobs available during those waits. No code for that redesign was added here.
4. Cold startup/non-task overhead was about 5.30 minutes in the fastest run. Persistent model/version-keyed compile caches or a warm serving lifecycle are potential future improvements; their benefit has not been measured and is not implemented in this launcher.

## Accounting and reproducibility

- Stop: four-configuration cap; 107.03 active minutes, within three active hours / six wall hours. Kept 0; degenerate 3; censored 1; not selected 0; inconclusive 0; deferred 0; experiment errors 0; timeouts 0.
- Optimization pass: 903 model-task attempts, of which 902 completed and one was interrupted. Including the frozen baseline: 1,161 attempts / 1,160 completed; still only 129 unique canonical tasks. Reference controls are separate CPU jobs.
- Judge cost $0; external model/API cost $0. These are exact absence-of-paid-call facts, not a local electricity dollar estimate. Device-energy samples are reported separately.
- All model calls, trajectories, generated patches, grading summaries, frozen sources, failed attempts, counter rows and counter metadata are retained. Weights, private reference patches, runtime workspaces and caches remain outside Git.
- Source and evidence branch: `codex/optimize-agentic-5090`; preparation commit `644bd5f3cce`. No push or pull request was created.

Tracked evidence: [`comparison_summary.json`](../../benchmarks/inference_records/performance/agentic_coding_5090_20261106/comparison_summary.json), [`experiment-log.yaml`](../../benchmarks/inference_records/performance/agentic_coding_5090_20261106/experiment-log.yaml), [`spec.yaml`](../../benchmarks/inference_records/performance/agentic_coding_5090_20261106/spec.yaml), [`case_deltas.json`](../../benchmarks/inference_records/performance/agentic_coding_5090_20261106/case_deltas.json), and the exact rejected [`128/48 tuning profile`](../../benchmarks/inference_records/performance/agentic_coding_5090_20261106/exp-004/tuning.json).

Durable state: `/alex/gemma_swe_artifacts/ce-optimize/agentic-coding-5090/`. The full raw run outputs remain on the artifact disk. The app dashboard is `/home/kd/.cursor/projects/home-kd-Desktop-proj-gemma-swe/canvases/agentic-coding-baseline.canvas.tsx`.
