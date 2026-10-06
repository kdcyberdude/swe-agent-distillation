# Reproduction decision draft — pending actual cycle

Observed **2026-10-03 01:49:00 UTC**. This draft is ready for the parent's terminal evidence; it does not declare the requested cycle complete.

## Verified now

- Full-model **32768 combined tokens** (16384 prompt + 16384 actions) completed forward and backward on all six GPUs. Adapter gradients were finite; frozen base gradients remained absent and sentinels unchanged. Maximum cycle 567.8s; measured host peak 145.73GiB. This test made zero optimizer steps.
- Six genuine rollouts supplied **130 segments and 44754 action tokens**, rewards [1,1,0,1,1,1]. All raw action audit receipts closed before optimization. Mean absolute actor/learner drift was 0.00679944; maximum 4.66124249. The fixed mean 0.02/max 0.10 strict gate **failed**.
- The separate engineering objective preserves true behavior log-probabilities, normalized rewards, PPO clipping 0.2, learning rate 1e-5 and the exact 22-round schedule. Initial ratios clipped 86/44754 actions (0.1922%); no ±20 log-ratio clamp saturation. These diagnostics do not imply the current policy is identical to the behavior policy.

## Actual cycle at this observation

The retry completed **13/22 backward rounds on all six ranks**. No optimizer step, published export, fresh restore or postupdate serving/quality result is yet verified. The earlier 26A attempt failed while serializing its initial audit, before any gradient or update; it is preserved as failed evidence.

Measured timing fits estimate another 29.0–29.3minutes of backward work from the observation, before a planning allowance of 10–12 minutes for export, restore and cleanup. These are uncertain estimates, not bounds or a success forecast. The original 5500-second manifest bound ends around 02:04:36 UTC; actual RuntimeMax amendments were not inspected by this CPU report.

## Interpretation after terminal evidence

If the parent verifies exactly one genuine update, export and fresh all-six-rank resume, the valid conclusion is **one completed engineering cycle**. Keep strict matched-policy qualification false. The current group has **zero compactions** and all 130 segments have ReSum index 0, so it does not establish post-compaction ReSum training. Native forward operations use the audited dense/local Torch VJP surrogates; exact finite precision backend derivatives are unproved.

If update or restore remains unfinished at the deadline, report its actual stage and retain the cycle as incomplete. Do not substitute capacity, CPU checks, predictions or an engineering label for a terminal cycle receipt.

## Existing inference evidence and decision

The controlled 24-episode smoke test resolved 7/8 append, 4/8 recent, 5/8 summary episodes. Only five summary tasks actually compacted. Hardware assignment, trajectories and incomplete broader 288-episode selection prevent a statistical quality conclusion; the broader artifact set has zero complete three-arm task/seed triplets. Summary fidelity failures remain material.

Prioritize finishing and verifying the actual cycle before quality pilots. Preserve the small inference results as scoped observations. Strict policy parity, robust summary fidelity, post-compaction K6 learning and literal paper reproduction remain unverified, regardless of engineering-cycle success. The current Gemma/SWE/K6/rank32/LR1e-5 transfer differs from the paper's group 8/batch 64/LR 2e-6/four-epoch setting.

Evidence links: [readiness packet](reproduction_final_report_readiness_CPU_v3.json), [original inventory](reproduction_evidence_inventory_CPU_v1.json), [preserved final skeleton](reproduction_final_decision_skeleton_CPU_v2.json), [actual 32768 proof](actual_factory25_fullmodel32768_backward_verified_v1.json), [actual genuine action audit](actual_genuine_K6_engineering27_initial_raw_action_audit_verified_v1.json).
