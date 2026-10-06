# Measured reproduction decision

**One genuine K6 engineering update, export and fresh resume is verified. The full reproduction goal is not established, and the original ten-hour deadline was missed.**

## Verified engineering milestone

- Full-model 32768 combined tokens (16384 prompt + 16384 actions) completed forward/backward on all six GPUs, with finite adapter gradients, no frozen-base gradients and unchanged sentinels. Maximum cycle: 567.8s; measured host peak: 145.73GiB. [actual_factory25_fullmodel32768_backward_verified_v1.json](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/actual_factory25_fullmodel32768_backward_verified_v1.json)
- Six genuine rollouts, 130 segments and 44754 action tokens completed one optimizer update across 22 rounds. Maximum measured full backward duration: 4563.5s. Export was checked, and all six fresh restore workers verified saved optimizer step 1, exact CPU/CUDA RNG and exported-versus-restored first-segment scores, with zero additional optimizer steps. Maximum measured fresh restore duration: 581.2s. The score comparison covers original trajectory 0/segment 0; it is not an audit of all 130 updated-policy segments. [actual_genuine_K6_engineering27_update_export_verified_v1.json](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/actual_genuine_K6_engineering27_update_export_verified_v1.json), [actual_genuine_K6_engineering27_cycle_verified_v1.json](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/actual_genuine_K6_engineering27_cycle_verified_v1.json)
- Strict actor/learner parity remains **failed**: mean absolute drift 0.00679944, maximum 4.66124249, against fixed 0.02/0.10 limits. Raw behavior probabilities/rewards were retained; 86 actions clipped and 0 saturated the log-ratio clamp. This is an engineering cycle, not a matched-policy qualification. [actual_genuine_K6_engineering27_initial_raw_action_audit_verified_v1.json](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/actual_genuine_K6_engineering27_initial_raw_action_audit_verified_v1.json)

## Deadline, compute and limitations

At 02:17:46 UTC, all 22 backward rounds had completed but the published update and restore directory were still absent, after the original 02:04:35.98 UTC deadline. The root runtime-only amendment preserved the full 130-segment objective and source, extended 5500s to 7800s, and did not rewrite the deadline or record user extension approval. The earlier 26A serializer failure remains failed evidence. [genuine_K6_engineering26A_serialization_failure_verified_v1.json](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/genuine_K6_engineering26A_serialization_failure_verified_v1.json)

The JSON records saved update/restore launch and sampled terminal intervals, cgroup RAM peaks and all-six-GPU sampled utilization when present. These are measured samples, not whole-campaign GPU duty or monetary cost. Native forward operations use the audited dense/local Torch VJP surrogates; exact finiteprecision backend derivatives are unproved.

The current K6 group had **zero compactions**, all 130 ReSum indices 0. Thus this cycle does not validate post-compaction learning. Neutral serving status: actual_neutral_serving_verified_only; paired quality pilots remain deferred, with no quality result inferred.

## Existing inference evidence

The complete 24-episode smoke resolved 7/8 append, 4/8 recent and 5/8 summary episodes. Only five summary tasks actually compacted. Hardware assignment, trajectories and concurrent load confound comparisons. The broader 288-episode plan has 60 completed original episodes and zero complete three-arm task/seed triplets; partial arm rates are not paired efficacy estimates. Summary-fidelity failures remain unresolved. Token totals, episode-duration sums and scoped utilization observations are retained in the linked inventory and final JSON. [reproduction_evidence_inventory_CPU_v1.json](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/reproduction_evidence_inventory_CPU_v1.json)

## Decision

Treat the completed cycle as a useful engineering milestone. Strict policy parity, faithful summaries, post-compaction K6 learning and statistical quality gains still need evidence. Literal paper reproduction is not established: this Gemma/SWE K6/rank 32/LR 1e-5 transfer differs from the paper's group 8/batch 64/LR 2e-6/four-epoch and whole-rollout budget. [Primary paper, Appendix D.2](https://arxiv.org/html/2509.13313#A4.SS2).

Retain the verified artifacts and failed gates. Further work should target these remaining gaps; do not report a reproduction or learning-gain pass from this engineering cycle.
