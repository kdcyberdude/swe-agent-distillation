# Reviewed tiled CUDA probe v2

Historical prelaunch evidence, 2026-10-01. **The approved attempt later ran once and failed its Q/K gradient gate.** [Actual failure readout](gemma_tiled_kernel_probe_v2_cuda_failure_v1.md) and [independent terminal audit](gemma_tiled_kernel_probe_v2_independent_terminal_failure_review_v1.md) supersede this prelaunch-only status. One 5090 case is measured; no passing prerequisite or model admission follows.

The [v1 review](gemma_tiled_kernel_probe_v1_independent_prelaunch_review.md) reproduced two admission defects: an approval marker did not bind the complete code/control digest, and worker ownership did not check the effective cgroup/resource limits. V1 remains blocked and unchanged. The new v2 worker and parent require the exact twelve-source candidate/review map, original PID/start/invocation/cgroup, complete lease/launcher/source archive, and effective CPU/RAM/swap/runtime limits before importing Torch. Numerical arithmetic and tolerances are unchanged.

## Evidence

- [Machine record](gemma_tiled_kernel_probe_v2_cpu_candidate.json), [frozen candidate](../experiments/GEMMATILEDKERNEL2/candidate_manifest.json), [execution manifest](../experiments/GEMMATILEDKERNEL2/manifest.json).
- [Independent review](gemma_tiled_kernel_probe_v2_independent_prelaunch_review.md) and [machine approval](gemma_tiled_kernel_probe_v2_independent_prelaunch_review.json).
- Candidate SHA256: `9f93326afd7b1d313d17451f738395893b1931cb52383532feb390a9dce65834`; control: `14cd6f061ba233c8d5d4ccd1839fccdb58a6b8cf3d8c8706fa6f4b59d10ed5cf`.
- Author six unique CPU checks pass after one corrected missing argument affected three checks; initial sources/failures and affected repeats are preserved. Independent reviewer reran six checks, fifteen additional ownership/admission faults, fifteen unchanged algorithm/integration checks and the dry run. Synthetic process/unit/cgroup fixtures establish no live CUDA evidence.

## Actual attempt and remaining scope

The approved parent reserves physical GPU0 (5090) and GPU2 (4090), two CPU threads, 2 GiB estimated host use plus 32 GiB reserve, no ports or Docker, and 300+90-second unit bounds. Its two cases on each card use lengths 1025/1027 and dimensions 512/256, preserving causal/sliding offsets and raw Q/K/V gradient references. All four tensor archives, numeric differences and efficient forward/recompute/backward dispatcher counts must pass and remain hash-bound.

Original FP8 task #18 overlaps GPU2. Preserve that reviewed job through its terminal verifier/cleanup, reconcile and audit it, then honor the user's ReSum priority before admitting #19. Perform fresh parent admission and invoke the reviewed v2 launcher once. A failure requires preserving and adjudicating that attempt. Obtain an independent terminal review binding the actual manifest/result/tensor hashes before full-model use.

This screen loads no model weights and performs no optimizer update. It cannot qualify natural-policy parity, FSDP, CPU activation transfers, full-model backward, 32k/65k fit, training time or task quality. Those remain later measured gates.
