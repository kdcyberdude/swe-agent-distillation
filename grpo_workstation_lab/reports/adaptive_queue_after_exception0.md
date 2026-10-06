# Adaptive queue after the captured 1,025-token forward exception

Planning snapshot: 2026-09-28 21:53 UTC. This report admits no job. The parent owns all GPU and Docker leases; the independent reviewer owns correctness gates.

## Evidence that changed the queue

Q0A1025EXCEPTION0 failed before a full forward. Its 4090 ranks hit the **configured 19-GiB PyTorch allocator cap** during layer-7 FSDP all-gather, with a 222-MiB request and 3.87 GiB physical free. The exact-unit monitor captured the exception and stopped only the owned job. This is a localized immediate cause, not evidence that a larger cap or the remaining 53 layers fit. The independent outcome audit is `reports/q0a1025exception0_outcome_review.md`.

The prior same-engine cached real-task first action advanced 17 decode steps but produced no response within its useful budget; its 9-to-14-step sample was 0.049 step/s. It was deliberately cost-pruned, not scored as a task failure (`reports/sameengfirstaction3_outcome_audit.md`). The vLLM first action completed, but its exact 183-token learner replay failed the frozen per-rank maximum score-error gate, so it cannot yet supply a behavior policy for an update (`reports/apv3firstreplay0_outcome_review.md`).

Measured recent reserved cost from `reports/recent_lease_resource_summary.json`: SAMEENGCACHESERVE1 held 831.07 seconds and Q0A1025EXCEPTION0 held 460.98 seconds, each on three 5090s plus three 4090s. Together that is **3,876.14 reserved GPU-seconds of each type**. Five-second sampled VRAM peaks are not the allocator failure peak.

## Next serial GPU decision

1. **Q0A1025CKPT1, conditional:** one 900-second, exclusive GPUs 0–5, zero-swap, forward-only retry at 1,025 IDs. Keep the 21/19-GiB allocator caps and all previous model/math/mask/reference checks. Enable the existing nonreentrant text-model gradient checkpointing and attest the observed model state. Require frozen source/manifest/control-plan hashes, independent prelaunch PASS, current free-VRAM reserve, five-second telemetry, exact-unit 30-second one-shot stack signal, 120-second rank-local stop, 900-second hard stop and physical-free reserve check. A pass requires six full 60-layer, finite, mask/reference-qualified receipts; otherwise preserve the first failure. No backward or optimizer follows automatically.
2. **If forward passes:** independently review a separate checkpointed 1,025-token backward with finite nonzero q/v LoRA gradients, unchanged frozen-base sentinels and a fresh memory/stop budget. Then revisit the frozen v3 vLLM action-score parity outlier diagnostic on exact task #5 IDs. A real K=6 update remains gated on both a safe natural-context backward and full prospective behavior-policy parity/provenance.
3. **If forward fails:** diagnose one new first failure. A separately frozen 20.5-GiB 4090 cap-sensitivity probe is a possible one-factor arm only if physical reserve and projected later-layer growth justify it; the projection at the old failure point leaves only about 2.37 GiB free, so a pass at layer 7 is not a fit result. Do not repeat the same 900-second load without a discriminating factor.

CPU work may inspect saved score outliers and prepare the frozen exact-ID trace while a GPU lease runs. No concurrent lab GPU job uses the six cards. The six-attempt real task group, learning pilot, 65,536-token one-call gate, live compaction, and cross-engine ranking remain closed until their stated correctness gates pass. Treat failed arms and reserved wall time as costs in the registry.
