# Measured reproduction decision — draft

Evidence snapshot: 2026-10-03T00:04:44.839485+00:00. This inventory uses existing original artifacts only. The parent will append the actual engineering update, restore and pilot results. [Pinned inventory](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/reproduction_evidence_inventory_CPU_v1.json) (SHA256 `6eabe7d1a36a7342e198cd76d81ae4242d02d44b1041c7f56656cbbd4326ac68`).

## What has actually passed

- **Serving:** one request completed on a server configured for 32,768 tokens, with 16,384 input + 16,384 generated tokens, three native pipeline-stage receipts and stable selected service evidence: **320.10 seconds**. This qualifies that exact split, not arbitrary splits or task quality. [Serving qualification](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/qatservicev8_resum32kcombined5_independent_terminal_qualification_v1.json).
- **Backward:** current factory25 completed an actual 32,768-token forward/backward on all six GPUs with the full 31B model and rank-32 adapters. Adapter gradients were finite, base gradients absent and base sentinels unchanged. Maximum cycle: **567.77 seconds**; loading plus total: **970.36 seconds**; measured cgroup peak: **145.73 GiB**. Zero optimizer steps in this capacity test. Its fixed-base input and norm VJPs remain finite-precision surrogates. [Capacity result](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/actual_factory25_fullmodel32768_backward_verified_v1.json).
- **Genuine data:** task #5 `fastapi_14301`, six fresh actor93 trajectories, rewards [1,1,0,1,1,1], **130 segments / 44,754 sampled actions**, maximum 15,951 combined tokens. All six episodes have **zero compactions**; all 130 ReSum segment indices are zero. This supplies genuine mixed-reward K6 data, but does not exercise post-compaction learning. [Collection proof](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/actual_fresh_matched_cast_K6_collection_and_CPU_preparation_v1.json).

## Inference and summary quality

| Original comparison | Append 262k | Recent 32k | ReSum 32k | Scope |
| --- | ---: | ---: | ---: | --- |
| Completed eight-task, seed-42 smoke | 7/8 | 4/8 | 5/8 | 24 terminal episodes |
| Five smoke tasks with compaction | 4/5 | 1/5 | 2/5 | 10 summaries |
| Incomplete 48-task extension | 14/21 | 7/20 | 12/19 | Different partial task/seed sets; **zero complete triplets** |

These are grader outcomes, not submission counts. The smoke's short arms respected the 32,768-token input-plus-output reservation; its independent audit checked 1,147 agent requests and ten summary requests. The larger run planned 288 episodes but has 60 completed originals and four historical running snapshots. Its recorded completed short-arm requests also respect 32,768. No 64k result is used to infer 32k quality. GPU assignment confounds the smoke's recent/summary comparison, and the extension's partial rates are not comparable efficacy estimates. [Smoke assessment](/home/kd/Desktop/proj/gemma_swe/benchmarks/results/resum/resum-smoke-v3/scientific_assessment.md).

Summary evidence is mixed: one smoke summary was truncated into an unfinished rewrite; later audits found omitted failed commands, timeouts or zero-exit shell diagnostics. An explicit failure-ledger replay preserved a failed command that an instruction-only replay omitted; these were summary-only requests. Four later native-32k httpx summaries supported factual continuity, yet subsequent unsummarized edits caused an unresolved grader failure. This supports bounded continuity and records concrete failures; it does not establish a repair-accuracy gain. [Native-32k fidelity assessment](/home/kd/Desktop/proj/gemma_swe/benchmarks/results/resum/resum-native32k-graded-quality-v2-httpx/independent_assessment.md).

## Measured cost and utilization

The smoke used agent prompt/completion totals: append **5,611,844 / 157,433**, recent **6,578,050 / 181,297**, summary **4,835,010 / 194,142**, plus **224,893 / 6,550** summary prompt/completion tokens. Summed episode durations were 4,475.7 / 6,258.8 / 6,071.7 seconds; summaries occupied 263.9 cumulative seconds within the summary episodes. Different trajectories, call counts, hardware and concurrent load prevent a controlled efficiency conclusion.

Original episode intervals show peaks of four concurrent episodes per GPU group and 1,825.9 seconds with both groups active. Active episodes do not measure GPU kernel occupancy. One serving observation showed 5090 utilization of 91/90/87% and idle 4090s; it does not measure whole-campaign duty. No energy, currency cost or validated larger-training ETA is available.

## Current decision and unfinished claims

**Canonical actor/learner parity remains false:** the latest actual 191-action eager comparison's C-norm arm had mean error 0.007218 and maximum **0.309474**, with two actions above 0.1. The fixed 0.02/0.10 gate remains unchanged. Engineering26 is an actual running, separately labelled K6 cycle; **a verified step/export/resume is still pending** at this snapshot. Its honest finite backend-drift audit cannot qualify strict policy identity. [Parity result](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/actual_eager191_three_norm_arms_verified_v1.json).

Complete that bounded cycle, measure update/restore cost, then evaluate the prespecified held-out base/updated pilot. The cycle verifies genuine K6 multi-call objective execution, engineering, export and resume; it does **not** verify post-compaction ReSum training or literal paper reproduction. General ReSum suitability remains unestablished. The incomplete broad comparison, absent post-compaction examples and unverified strict parity remain explicit limits. Expansion needs a measured quality/cost decision. Observed failed configurations are not hardware-independent infeasibility proofs.

The [paper's reported RL setup](https://arxiv.org/html/2509.13313#A4.SS2) uses group size 8, batch size 64, learning rate 2e-6, four epochs and a 32,768-token total rollout budget (4,096 prompt + 28,672 responses). Gemma/SWE/K6/rank32/LR1e-5 with a 32,768 combined **single-call** ceiling is a transfer experiment. No reproduction of the paper's model, data, training scale or web-search accuracy is claimed. No current author-release availability claim is made.
