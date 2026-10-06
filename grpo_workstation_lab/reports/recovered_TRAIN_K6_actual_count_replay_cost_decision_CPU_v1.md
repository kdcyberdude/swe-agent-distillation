# Actual TRAIN K6 cost and stop decision

**Recommendation: hardware engineering is feasible; the current recipe remains unqualified for compliant training.** Root declined another optimizer and the optional candidate 26 replay. Full 32k backward and a genuine K6 update/export/fresh resume are verified. The original ten-hour deadline was missed. This conclusion concerns the current software recipe and establishes no hardware-independent impossibility. [Root decision](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/root_final_scientific_stop_decision_v1.json).

## Complete six-attempt evidence

For **#19 rich_4070** (current TRAIN; legacy development exposure), rewards are **[0,0,0,1,0,0]**. Population reward variance is **0.138888889**: a training signal exists. Strict policy and fidelity gates determine the stop decision.

| Attempt | Seed | Reward | Compactions | Post calls | Post actions |
|---:|---:|---:|---:|---:|---:|
| 0 | 2026100310 | 0 | 4 | 100 | 44,501 |
| 1 | 2026100311 | 0 | 2 | 107 | 24,685 |
| 2 | 2026100312 | 0 | 2 | 94 | 16,027 |
| 3 | 2026100313 | 1 | 2 | 93 | 27,878 |
| 4 | 2026100314 | 0 | 3 | 91 | 27,057 |
| 5 | 2026100315 | 0 | 2 | 66 | 10,063 |

The six original rollouts contain **15 compactions, 768 agent calls / 229,372 actions, and 30 frozen nonlearning compactor calls**. The postcompaction subset contains **551 calls / 150,211 actions**: combined-length sum **7,284,632**, squared-length sum **116,091,234,468**, **1,494** chunks of at most 128 head actions, maximum combined length **25,017**. [Actual evidence](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/long32k_train_K6_all6_actual_recovered_postcompaction_evidence_v1.json), SHA256 `fe99ab0095c481b4f80f465dde1b2106d68f41a0808a97053076c4f84bfd53df`.

All six original capture `ERROR` rows remain preserved. Separate CPU recovery rejoined the original native/token/probability/PP/source records; no rollout was rerun or dropped. The all-six bind took **477.229 seconds**, validating 284,994 source pins once. This report recounts the sealed evidence without repeating that graph verification. [CPU binding receipt](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/long32k_train_K6_all6_CPU_binding_parent_actual_terminal_v1.json).

## Planning estimates for a replay that was declined

| Complete all-six postcompaction scenario | Hours |
|---|---:|
| Older same-5090 world3 no-grad reference | 2.99 |
| Current factory 25 proxy: one complete candidate + one load | 6.10 |
| Current proxy + at most one attribution + two CPU rejoins/cleanup | 6.41 |
| Inherited two complete arms + one load | 12.08 |
| Chosen doubled-work uncertainty allowance | 12.47 |

The current reference measured **96.8497 seconds** forward, **0.7406 seconds** head/loss, and **402.7906 seconds** load/setup at 32,768 tokens / 16,384 actions on mixed world6 GPUs with autograd. It scales forward by `max(sum(S)/32768, sum(S²)/32768²)` and head by the maximum action/chunk ratio. The older world3 reference measured **263.6228 seconds** for 24 calls after **177.1319 seconds** load; its call/context/action/chunk counts scale separately. Exact formulas and source digests are in the JSON.

**These are scenarios, not guaranteed timing bounds or confidence intervals.** Candidate 26 was never timed; world size, arithmetic, autograd, cache/repacking, per-call setup, IO and source validation differ. No fixed 3,600-second fit or runtime admission is claimed. Conditional on the first original postcompaction call failing, two-arm scoring/setup models **199–421 seconds**, before full CPU rejoins/cleanup. Its failure probability and position are unknown; an early pass cannot qualify the other 550 calls.

## Scientific limits and disposition

- Historical actor93/factory 25 scores fail the unchanged strict maximum gate: **4.66124** versus **0.10**; 834 of 44,754 actions exceed it. This is historical evidence, not a candidate 26 measurement. [Independent audit](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/current_32k_K6_policy_fidelity_recommendation_gate_independent_CPU_audit_v1.json).
- Actual summaries contain unsupported completed/verified edit claims and omitted rewrite risks. Structural continuation joins pass; semantic fidelity remains unqualified. No summary-caused task failure is asserted. [All-six factual assessment](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/summary_fidelity_train_K6_all6_terminal_independent_CPU_assessment_v1.json).
- The fixed validation pilot resolved **0/4** (two base, two updated), with zero compactions. It establishes no learning gain. [Validation pilot](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/quality_warm_actor_pilot1_independent_CPU_outcomes_v1.json).
- Native input derivatives remain Torch surrogates; candidate 26 has no fresh numerical or full 32k backward qualification.

Minimum additional GPU runs needed for this limited negative recommendation: **0**. Keep the verified engineering artifacts and the untrained competition-32k baseline as the working fallback. All 551 postcompaction calls remain numerically unscored. This CPU report grants **no GPU budget or optimizer admission**. Root closed the TRAIN collector and 5090 actor; the fixed 4090 comparison continues separately.

[Machine-readable counts, formulas and proof digests](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/recovered_TRAIN_K6_actual_count_replay_cost_decision_CPU_v1.json), SHA256 `f45308325e69e19944db90d973ab78c06f995ab932e590aa47713b1f5d1db610`.
