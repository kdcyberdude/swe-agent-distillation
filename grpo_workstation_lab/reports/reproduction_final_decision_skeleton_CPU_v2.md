# Reproduction decision — finalization skeleton

Snapshot: 2026-10-03T00:31:54.251720+00:00. **This is not a completed reproduction report.** [Pinned evidence inventory](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/reproduction_evidence_inventory_CPU_v1.json) and [status skeleton](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/reproduction_final_decision_skeleton_CPU_v2.json). Parent fills the pending fields only from actual terminal receipts.

## Verified results

| Evidence | Observed result | Limit |
| --- | --- | --- |
| Native 32k serving | 16,384 input + 16,384 output; 320.10 seconds; three PP receipts | One split/request, not repair quality |
| Current full-model 32k backward | All six GPUs passed; rank 32; cycle 567.77s, loading plus total 970.36s, host peak 145.73GiB | Synthetic gradients; zero optimizer steps |
| Original three-arm smoke | Append 7/8, recent 4/8, ReSum 5/8; 24 complete episodes | One seed, small sample, recent/summary GPU assignment confounded |
| Broader planned comparison | 60/288 complete; zero full matched triplets | No paired aggregate quality estimate |
| Genuine current K6 data | Rewards [1,1,0,1,1,1]; 130 segments / 44,754 real sampled actions | Single task #5; zero compactions |
| Latest strict actor/learner gate | C-norm mean 0.007218, max 0.309474 on 191 fresh sampled actions | Fixed0.02 / 0.10 gate failed |

Summary audits support some factual continuity and document omitted/truncated/error-masking summaries. Neither good nor bad isolated examples establish a general ReSum accuracy effect. Actual overlapping episodes are scheduling evidence, not whole-campaign GPU duty. No energy/currency cost or validated larger-training ETA has been measured.

## Original engineering attempt and pending retry

`K6ENGINEERINGUPDATE26A` failed **before gradients** at `audit_rollout_parity:134`: inherited `json` was a `SimpleNamespace` with `dumps` but no `dump`. Root reported all 22 forward-audit rounds computed; all six audit files are zero-byte, so no committed full-action audit, optimizer step, export or resume is credited. [Original failure log](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/K6ENGINEERINGUPDATE26A/unit.log). Preserve this failed history. Root and the designated author own the smallest serializer fix and new retry namespace.

**Pending:** actual retry launch/result; finite/nonzero gradients and frozen base; exactly one optimizer step; exported adapter identity; all-six zero-step restore with optimizer step1, CPU/CUDA RNG, adapter and sampled-score checks; measured update/restore time and memory. No actual pass is implied by this skeleton.

If those checks pass, describe a **genuine K6 multi-call engineering update/export/resume**, with exact behavior data and the unchanged clipped objective. The native forward and retained dense/local-Torch VJPs are finite-precision surrogates; exact actor derivatives and matched-policy identity remain unproved. This group's zero compactions preclude a post-compaction ReSum training claim.

## Deadline and optional validation

Prioritize the verified cycle. Frozen quality pairs comprise #1 `rich_3471` (base→updated) and #78 `fastapi_14616` (updated→base), run concurrently on disjoint GPU groups but sequentially within each pair. Actual parent manifests allow **1,500 seconds per episode / 3,600 seconds per pair lease**, despite 900 in the CPU candidates. Thus a complete pair cannot be guaranteed in a 10–20 minute post-restore window. [Exact timing/source analysis](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/postupdate26_prespecified_validation_timing_CPU_v1.json).

If time permits, four short neutral requests can establish actual all-three-PP selected adapter/transport evidence after restore. They do not establish task improvement. Count quality only for complete prespecified same-hardware/seed/config arms with real grader outcomes and capture joins. Otherwise record the pilot as omitted or incomplete; do not shrink the budget or substitute tasks after seeing results. Existing A-path serving packets require a separately authorized retry-export binding.

## Recommendation and scope

Largest currently justified work: finish one bounded genuine engineering cycle and its exact restore; record a pilot only if it genuinely fits. Do not expand training on the present evidence. Strict numerical identity, compressed-context learning and statistical repair-quality improvement remain unverified. Earlier failed configurations are not fundamental hardware-infeasibility proofs.

The [paper setup](https://arxiv.org/html/2509.13313#A4.SS2) uses group size 8, batch size 64, LR 2e-6, four epochs and a 32k total rollout budget. Gemma/SWE/K6/rank 32/LR1e-5 under a 32,768-token single-call ceiling is a transfer, not literal model/data/scale/web-search reproduction. If the retry does not finish by the deadline, state that the requested verified cycle remains incomplete.
