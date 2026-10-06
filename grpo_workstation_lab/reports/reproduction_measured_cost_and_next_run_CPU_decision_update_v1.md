# Measured evidence and next bounded run

The engineering milestone is verified: one genuine K6 update over 130 calls and 44,754 actions, export, and fresh six-rank zero-step resume. The original ten-hour target was missed. Strict actor/learner parity remains false, the input VJP is a declared surrogate for finite precision native forward, and the training trajectories contain zero compactions. Full reproduction is not established.

## Actual bounded results

- Controlled #3 rich_3043 and #4 fastapi_14873: six complete, resolved runs on the same warm 4090 actor; 52.375 minutes wall, 202 agent calls, 2,569,552 prompt tokens and 85,108 generated tokens. Both summary arms had zero compactions.
- Two counterbalanced base/updated pairs on #1 rich_3471 and #78 fastapi_14616: four complete 24-call attempts, zero resolved tasks and zero compactions; 1,168.422 seconds summed episode time. This small pilot establishes neither learning improvement nor equivalence.
- Validation #61 fastapi_14349 naturally submitted after 24 calls/429.055 seconds and resolved, with zero compactions. Its original metadata-reader failure is preserved; the additive CPU recovery does not create summary evidence.

## Costs and sampled activity

The saved engineering update monitor spans about 106 minutes including load and initial audit, with sampled mean utilization between 55.8% and 72.0% across all six GPUs and peaks of 100%. Fresh restore spans about 9.9 minutes, with sampled means 14.3%–22.3%. Observed host peaks were 73.628 GiB and 14.005 GiB. These are run-specific samples, not exact active GPU time, energy, monetary cost, or a whole-campaign utilization measure. Detailed timelines and hashes are linked in the JSON.

## Largest useful next scope

Use the current frozen incident-family TRAIN assignment for #19 rich_4070. The legacy benchmark split excludes it as a development task; this caveat remains explicit. Root chose six independent neutral resets, 128 steps, 32,768 combined tokens, output cap 2,048, unchanged trigger 24,576, and 1,800 seconds per attempt/11,400 seconds per group. Keep every failure, timeout, early finish and zero-compaction episode. Optimizer admission stays false. Historical QAT runs had actual compactions, but different caps and sampling prevent a guaranteed current duration or outcome.

Finish the prespecified controlled inference order in parallel, using measured cost before each conditional panel. Only actual accepted summaries justify the pending source-fidelity and full post-compaction action replay. Repeating the completed uncompressed engineering cycle does not resolve this gap. Preserve the .02 mean/.10 maximum gates and the distinction between engineering and canonical policy qualification. No fundamental hardware or mathematical infeasibility claim follows from the current failures.

Evidence: [machine-readable decision and all source hashes](reproduction_measured_cost_and_next_run_CPU_decision_update_v1.json). Paper scope: [Appendix D.2](https://arxiv.org/html/2509.13313#A4.SS2).
