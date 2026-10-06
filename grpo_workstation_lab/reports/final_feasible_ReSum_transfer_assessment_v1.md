# Final feasible ReSum transfer assessment

**The bounded assessment is complete. A compliant learned ReSum policy is not qualified. The original ten-hour deadline was missed.**

The workstation passed actual 32,768-token backward and a genuine six-rollout update/export/fresh-resume cycle. The present training recipe fails strict actor/learner policy agreement and factual summary fidelity. The working fallback is the untrained checkpoint with 32,768 combined tokens and recent-history retention.

## Verified engineering results

| Check | Actual result | Measured time |
|---|---|---:|
| Full-model backward, all six GPUs |16,384 prompt +16,384 action tokens; finite adapter gradients; frozen base unchanged |567.77s |
| Current actor balanced serving |16,384 input +16,384 output; all selected HTTP/native scores joined |408.27s |
| Genuine K6 update/export |130 calls /44,754 actions; exactly 1 AdamW step; rank 32 BF16 adapter |76.06min backward |
| Fresh all-six resume |Exact AdamW step 1 and CPU/CUDA RNG; zero further updates; 216 first-segment action scores bitwise equal |581.18s |

Full32k backward peaked at 145.73 GiB host cgroup memory. Native Marlin and norm forwards use local dense/Torch gradient surrogates; an exact finite-precision native derivative is unproved. Eight neutral serving requests verified 48 selected adapter A/B comparisons; this does not prove every resident weight or learner density.

Engineering export: [adapter_model.safetensors](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/K6ENGINEERINGUPDATE26B/updated/adapter_model.safetensors). Its immutable file SHA256 is `d973c2b1af64377420cc32a5f4b78279ecedb6683f283101ecc1e55ecb78d886`. Keep it as a development artifact; improved task quality is unproved.

## Fixed controlled comparison

All 18 original cells reached terminal states across six task triplets on the same three 4090 actor, with matching reset receipts and rotated arm order. These historically exposed tasks comprise five current TRAIN tasks and one VALIDATION task; no unseen TEST was opened. Failures remain in the denominator.

| Canonical task | Role | append262k | recent32k | summary32k |
|---|---|---|---|---|
|#3 rich_3043 |train |resolved |resolved |resolved |
|#4 fastapi_14873 |train |resolved |resolved |resolved |
|#8 requests_7505 |train |resolved |resolved |resolved |
|#19 rich_4070 |train |unresolved |unresolved |unresolved |
|#30 fastapi_14459 |validation |resolved |unresolved |unresolved |
|#2 rich_3676 |train |resolved |resolved |resolved |

### Descriptive quality/cost tradeoff

| Arm | Resolved /6 | Episode minutes | HTTP prompt tokens | HTTP output tokens | Compactions | Competition32k ceiling |
|---|---:|---:|---:|---:|---:|---|
|append262k |5/6 |89.26 |4,566,312 |146,071 |0 |No |
|recent32k |4/6 |84.17 |3,907,501 |140,675 |0 |Observed requests within ceiling |
|summary32k |4/6 |79.84 |3,357,036 |138,233 |4 |Observed requests within ceiling |

Prompt/output totals include every captured compactor request. This is a descriptive tradeoff table; a reliable learned-policy Pareto set is not established. Task #30 fastapi_14459 resolved with append262k in 58 agent calls; both 32k arms remained unresolved after 60. The larger append allowance is research-only and the difference does not prove a causal context effect. Uncompacted summary arms provide no summary-mechanism evidence.

Identical seeds do not keep sampled trajectories paired after prompts diverge. Raw tool stdout/stderr ordering on#3 and function-address strings on#4 produced variation before compaction. The sample is small, fixed and nonrandom;18 cells are six tasks, with no population, causal or learning-gain claim.

## Genuine compaction and remaining scientific gates

Six independently reset TRAIN attempts on #19 rich_4070 produced rewards `[0, 0, 0, 1, 0, 0]`: 1/6 resolved, 15 committed summaries, 768 agent calls / 229,372 action tokens, plus 30 frozen-compactor calls (798 HTTP requests total). Collection wall time was 114.99 minutes. Exact all-six CPU recovery and 284,994 source/native/action pins bound every ordinary call and 551 postcompaction calls / 150,211 actions.

The original collector recorded six capture ERRORs because its samplerV1 rejected HTTP tool-call responses with native LENGTH termination. Unchanged reviewed samplerV2 recovered original saved evidence on CPU without rerunning GPUs; the original errors remain. Public verifier rewards are separately preserved. Actor-visible tool stdout is clipped to the first/last 5,000 characters when over 10,000; elided stdout is outside the source coverage.

**Policy agreement fails:** historical 130-call / 44,754-action mean absolute log-probability error 0.00679944 passes the 0.02 mean limit, but maximum 4.661242 exceeds 0.10; 834 actions exceed that maximum limit. The old updated group had zero compactions. The new all-six ordinary and postcompaction learner scores were not evaluated; structural capture joins do not supply that numerical proof.

**Summary fidelity fails:** actual summaries sometimes turn attempted or textually inspected edits into Completed/Verified claims, omit destructive rewrite/restoration failures, or describe current file state from unexecuted script comments. Other summaries retained genuine failed checks. These findings disqualify faithful training signal; they do not establish that a summary caused any task failure.

Two fixed VALIDATION task pairs comparing base and the engineering update resolved 0/4 at 24 agent steps, with zero compactions. They demonstrate no heldout success improvement. Historical 24-cell smoke outcomes and the incomplete 60/288 broader sweep remain contextual evidence: hardware/load/trajectory confounds and zero completed three-arm triplets in the latter prevent a paired-gain conclusion.

## Time, parallelism and stop decision

Measured expensive dependencies explain much of the elapsed work: one actual 32k forward/backward took 9.46 minutes, the K6 update backward took 76.06 minutes, and the six long TRAIN episodes took 114.99 minutes. Each episode depends on the previous model response and tool result. Separate 5090 collection and 4090 comparisons ran concurrently; this does not establish a whole-campaign utilization percentage.

Controlled panel controller walls were P1: 52.37min, P2: 106.50min, P3: 96.53min; these are sequential panels and overlap other work. Whole-campaign GPU duty cycle, currency cost and energy were not measured.

### Saved GPU utilization snapshots

| Recording | Recorded UTC window | Samples | 5090[0,1,5] point mean % | 4090[2,3,4] point mean % |
|---|---|---:|---:|---:|
|parallel_continuation_after_engineering27_RAM_GPU_v4.jsonl |2026-10-03T05:18:31.903293+00:00 to 2026-10-03T06:44:55.166768+00:00 |173 |62.22 |74.34 |
|parallel_continuation_after_engineering27_RAM_GPU_v5.jsonl |2026-10-03T06:44:13.860463+00:00 to 2026-10-03T07:23:54.701280+00:00 |80 |54.11 |90.28 |
|parallel_continuation_after_engineering27_RAM_GPU_v6.jsonl |2026-10-03T07:24:15.715092+00:00 to 2026-10-03T08:21:04.938471+00:00 |114 |0.01 |86.56 |

These are arithmetic means of instantaneous utilization points within each saved recording. They do not measure whole-campaign duty cycle, useful-work efficiency or GPU energy. Recording windows may overlap; do not combine their means as independent campaign samples.

A complete extra 551-call postcompaction replay was not dispatched. Saved planning scenarios estimate 2.99–6.10 hours for one candidate and 12.08 hours for two full arms. These use different measured backend/world-size anchors and are neither calibrated bounds nor fresh candidate26 timings. Such a replay cannot remove the confirmed summary defect, so the final stop decision admits no further optimizer or GPU diagnostic.

## Recommendation and reproducibility

Use the untrained base with an explicit 32768 combined ceiling, dynamic output reservation (`min(requested_output, 32768 - actual_prompt_tokens)`) and recent-history retention. The observed recent32k requests and current balanced serving boundary are verified. No compliant learned policy is recommended. Future positive qualification requires faithful summaries, complete ordinary/postcompaction behavior-policy agreement, selected-math full32k backward and strict-gated update/export/fresh resume, then prespecified heldout quality/cost evidence.

Suggested basic launcher: `/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python /home/kd/Desktop/proj/gemma_swe/benchmarks/serve_model.py gemma-4-31b-it-qat-w4a16-ct --max-model-len 32768 --gpus 0,1,5 --parallel 3 --parallel-mode pp --gpu-memory-utilization 0.75 --max-num-seqs 1 --language-model-only --raw-logprobs`. This existing CLI was inspected, but this basic command was not newly GPU-qualified; the verified lab actor includes additional pinned native norm/compile controls. The generic launcher's default is 262144, so the explicit 32768 override is essential. Recent-history retention and output reservation are runner settings, not established by this server command alone.

This is a Gemma/SWE transfer, not a literal paper reproduction. The paper uses K8, learning rate 2e-6, batch 64 and 4 epochs, with a 32k whole-rollout budget; this local engineering cycle uses K6, rank 32 and learning rate 1e-5 with 32k per-call segments. See the [primary paper](https://arxiv.org/html/2509.13313#A4.SS2).

Exact owned services, workers, containers, temporary directories, runtime amendments and leases are closed according to [the final cleanup proof](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/root_all_owned_campaign_terminal_cleanup_v1.json). Unrelated GPU6 is preserved. The original deadline `2026-10-03T02:04:35.983840Z` was missed; it was not reset.

Evidence:

- [Machine-readable final assessment](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/final_feasible_ReSum_transfer_assessment_v1.json) includes pinned bounded summaries, all 18 outcomes and scope limits.
- [Independent all18 CPU assessment](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/controlled_resum_4090_completed_panels_independent_CPU_assessment_v1.json) includes actual HTTP/context/reset joins and per-arm cost.
- [All6 source-backed summary fidelity assessment](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/summary_fidelity_train_K6_all6_terminal_independent_CPU_assessment_v1.json) preserves factual failures.
- [Actual-count measured-cost decision](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/recovered_TRAIN_K6_actual_count_replay_cost_decision_CPU_v1.json) separates timing observations from unexecuted scenarios.

- [Saved GPU snapshot readout](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/final_parallel_GPU_snapshot_CPU_readout_v1.json) gives recording windows and point-sample statistics.

CPU recomputation, without new GPU work or file writes: `/usr/bin/python3 /home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/final_feasible_ReSum_transfer_assessment_v1.py --controlled-sha 2eede4fb1bcdb995746a9260a7c7fa441f628a9fd14bd98c8a57abd03079edf7 --cleanup-sha 93ba3f1939ed8f37a91dbc8f611887e6ec8d7ecdd4bb0e4c3624ca2871b82e64 --utilization-sha 6623c844a871027158354eb3b270522e5bb5152b8c3f46d3bbc35d594f39c913`. Append `--write-reports` only in a fresh output version; the current outputs are create-only. Full source closures were already verified and are not exhaustively rehashed by this assembler.
