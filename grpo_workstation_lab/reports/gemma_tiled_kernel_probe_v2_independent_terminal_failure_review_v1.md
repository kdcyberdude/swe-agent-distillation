# Tiled CUDA kernel2 independent terminal failure audit

**Classification: controlled tiled CUDA numerical failure. Passing prerequisite approval is withheld.**

Completed 2026-10-01T11:34:19.324944+00:00. One original prelaunch-reviewed attempt executed the first full-attention case on physicalGPU0/RTX5090 and failed the unchanged Q/K gradient gate. No approval marker is issued; this report cannot satisfy the replay/training prerequisite. No implementation, old artifact, unit or lease was mutated and no GPU work was launched by the reviewer.

## Exact invocation and evidence

- Runtime manifest SHA256: `ac517a1dc5d4bedd428cabc3fe2fca6cf60b18aa9ccaad5af5179075d51420ed`.
- Candidate manifest SHA256: `9f93326afd7b1d313d17451f738395893b1931cb52383532feb390a9dce65834`.
- Control SHA256: `14cd6f061ba233c8d5d4ccd1839fccdb58a6b8cf3d8c8706fa6f4b59d10ed5cf`.
- Raw tensor SHA256: `41c2587bed041251008f7f611e1c2f62e43542ecae438b37152f32189ef9161f`.
- Raw case SHA256: `5a8360dbd7ef843f3c685a71946f02776f2b95b47162e43ba5df8344fe930718`.
- Parent terminal summary SHA256: `7a404b308417d48427ee4caf49ad388e5fdead4a278e5973ccda26b38f82c3aa`.
- Original PID/start: `165260 / 1618923`; invocation: `b959eae7c16643ebbf7b1b06ffe3d11e`.

All12 live and complete parent archive source pins, the launcher's direct source/manifest archive, the exact prelaunch review link, original main/start/case identities and every parent terminal artifact hash were independently verified. The original unit's active receipt binds2 CPU/34GiB/no swap/300+90seconds/control-group/no restart to the exact user app.slice cgroup. `start.json` follows the pinned worker's actual source/ownership/effective cgroup handshake. The [complete machine audit](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/gemma_tiled_kernel_probe_v2_independent_terminal_failure_review_v1.json) (SHA256 `f15a89c2773a7e2b811493901b5684a6fc8f65f46d0d035a19a765bc404231b4`) includes all source, tensor, identity, cleanup and evidence hashes.

## Measured primitive failure

The measured geometry is length1025, dimension512,32 query heads,4 KV heads, full causal attention, scale1.0, seed2026093030. [Raw inputs/output/gradients](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/GEMMATILEDKERNEL2/gpu_0_full_offset_tail.pt) contain13 finite CPU-exported tensors with the exact expected shapes/dtypes. The reviewer regenerated Q/K/V/upstream and dense causal mask from the pinned seed exactly. CPU rechecking reproduced the saved differences and failed gate; maxima agree exactly, with float32 CPU/GPU mean-reduction differences below1e-7. That bound is an audit concordance check and does not alter acceptance tolerances. The full reference attention computation was not rerun.

| Quantity | Saved mean absolute difference | Saved maximum | Frozen mean / maximum limit | Outcome |
| --- | ---: | ---: | --- | --- |
| Output | 0.00006216914334800094 | 0.03125 | 0.01 / 0.05 | pass |
| Q gradient | 0.014276104047894478 | 1.0 | 0.05 / 0.5 | fail |
| K gradient | 0.05222513526678085 | 1.0 | 0.05 / 0.5 | fail |
| V gradient | 0.0027641006745398045 | 0.125 | 0.05 / 0.5 | pass |

The pinned candidate scope and saved trace show4 actual efficient forward calls, including recomputation, and2 efficient backward calls for two query tiles, with no prohibited fallback. CUDA allocated peak was951340544 bytes; free memory before export was31828213760 bytes. These are primitive-case observations.

Only this first case emitted a complete tensor/score receipt. No sliding or RTX4090 case-start receipt exists; the final `result.json` is absent. The preserved `failure.json` and original log name the numerical-screen failure. No model weights or optimizer ran.

## Independent terminal and cost audit

A fresh [read-only terminal observation](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/GEMMATILEDKERNEL2/independent_terminal_review_20261001/fresh_terminal_observation.json) and [fresh original-invocation journal](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/GEMMATILEDKERNEL2/independent_terminal_review_20261001/fresh_terminal_journal.jsonl) show exactly one start and one original exit1 on the same boot. The current unit remains `failed / exit-code / ExecMainStatus1 / MainPID0`, with the original invocation ID and no restarts. Original PID and cgroup are absent; both selectedGPU0/2 compute lists are clear; the exact matching scheduler lease has ended and no active kernel2 job remains. Journal swap peak is0.

- Original unit active duration:5.243562 seconds.
- Scheduler reservation duration through reconciliation:188.649460 seconds per selected GPU.
- Reserved cost:188.649460 RTX5090 GPU-seconds +188.649460 RTX4090 GPU-seconds =377.298920 total.
- Journal CPU time:4.254398 seconds.

The4.254398 CPU seconds and returned12029952-byte systemd memory peak are recorded as returned. The latter is not asserted to capture the full host/CUDA peak. No continuous GPU utilization telemetry or full-model/training duration is claimed.

## Decision limits

This failure blocks current backend model admission and the typed BF16 replay prerequisite, even if the separate source67 monitor-interpreter finding is repaired. It does not establish universal workstation infeasibility. Preserve the rejected source12 attempt/source67/source58, investigate the raw discrepancies, and obtain separate review/admission for any separately versioned arithmetic correction. No automatic retry, threshold relaxation, policy parity, actual32k/65k, genuineK6, GRPO, optimizer or distributed resume qualification follows.
