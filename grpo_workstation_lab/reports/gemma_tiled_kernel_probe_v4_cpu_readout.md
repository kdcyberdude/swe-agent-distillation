# FP32-work tiled attention candidate and corrected ownership

Current status: withdrawn_prelaunch_approval_missing_numerical_globals_no_GPU_attempt. Separate [kernel6 correction](gemma_tiled_kernel_probe_v6_cpu_readout.md) is pending exact-byte review. Historical candidate/tests remain unchanged.

Observed 2026-10-01. **Frozen source17 candidate pending independent prelaunch review; no kernel4 GPU attempt.**

[Actual kernel2](gemma_tiled_kernel_probe_v2_cuda_failure_v1.md) passed efficient CUDA dispatch/output but failed fixed Q/K gradient gates on its first 5090 case. [Independent terminal audit](gemma_tiled_kernel_probe_v2_independent_terminal_failure_review_v1.md) confirms seeded raw tensor provenance, metrics and cleanup. Its failure is retained without changing tolerances or inferring universal infeasibility.

The separate algorithm v2 keeps BF16 model Q/K/V inputs and output while computing attention with FP32 work. Unrepeated K/V convert once before query tiling; query-tile/grouped-head gradients accumulate FP32 before returning to the original input dtype. Each original 1024-token query tile recomputes repeated KV/mask/efficient SDPA. Original causal/sliding positions, no-dropout geometry, input/output layout and stateful backend opt-in are preserved. The rounding explanation is a hypothesis, not an established cause. FP32 work increases memory and has no measured full-model fit/time.

## Evidence

- [Machine record](gemma_tiled_kernel_probe_v4_cpu_candidate.json), [candidate](../experiments/GEMMATILEDKERNEL4/candidate_manifest.json), complete read-only source17 archive.
- Candidate SHA256 `9e80b6db475306d0a6d6d8a3ea72b07875b82fadd4393ea8df58b4d0eee1daf9`; control `476011ddbe57269d19cb41df65b2a8d4a4356c83e45b662d005c5eb735e3a005`.
- Two CPU algorithm checks pass with four FP32/BF16 × full/sliding cases at length1027 using a CPU math substitute and a full FP32-work reference. They establish that scope, not native efficient CUDA or agreement with the original native BF16 reference.
- Kernel3's [source review](gemma_tiled_kernel_probe_v3_independent_prelaunch_review_v1.md) reproduced helpers still querying the kernel2 unit/command. It has no GPU attempt or approval. Its source17 archive, initial Path-error fixture and rejected review remain.
- Kernel4 rebinds the actual unit, process and launcher-argv helper bytecode to its own constants. Three current CPU checks pass on first attempt. The new regression invokes actual helpers through the complete ownership function on synthetic `/proc`/unit/lease records, verifies the queried service and accepts only the new command/start identity. Dry run passes. No actual units/GPUs are exercised by tests.

## Actual qualification and full goal

The new GPU probe changes only the backend import in the original numerical run. Original seeded BF16 inputs, upstream, forced whole-sequence math SDPA BF16 reference, two cases on both GPU0/2, output/gradient tolerances and efficient forward/recompute/backward count gates are unchanged. Source/review/original PID/start/invocation/cgroup/lease/archives/effective bounds and create-only parent admission retain the reviewed controls. It requests two CPU threads, 2+32 GiB host planning memory, no ports/Docker and 300+90-second bounds.

After exact independent prelaunch review, perform one fresh bounded parent attempt and independently review raw all-four-case results/cleanup. Preserve and adjudicate a failure. No tolerance change or automatic retry. If successful, supply a new source-bound BF16 factory/learner/replay selecting this changed backend and repair the separately rejected monitor interpreter. The current source58/source90 learner still selects the older backend and cannot be qualified by relabeling its sources.

Actual BF16 model parity, genuine K6 rewards, target32768 backward/update/export/server synchronization/distributed resume, pilot/held-out quality, justified largest local run, full controlled inference and actual32768 input+32768 output remain required. A tensor primitive does not complete them.
