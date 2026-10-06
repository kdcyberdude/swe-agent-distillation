# Kernel4 FP32-work independent prelaunch review

**Decision: approved for at most one fresh bounded tensor attempt under the exact frozen controls.** Bugbot found no remaining actionable prelaunch defect in this candidate. Fresh parent resource admission and actual original runtime ownership are required. This review grants no GPU lease or launch authority and establishes no CUDA support, numerical, memory, model, policy or training qualification.

Approval marker: **APPROVED_GEMMATILEDKERNEL4**.
Observed UTC: 2026-10-01T11:56:46.764961+00:00. Repository: `/home/kd/Desktop/proj/gemma_swe`. Review mode: previously established natural-language fallback for the untracked lab.

## Exact candidate and corrected ownership

- Candidate SHA256: `9e80b6db475306d0a6d6d8a3ea72b07875b82fadd4393ea8df58b4d0eee1daf9`. Mutable and frozen candidates are byte-identical.
- Control SHA256: `476011ddbe57269d19cb41df65b2a8d4a4356c83e45b662d005c5eb735e3a005`.
- Original kernel2 numerical failure summary: `7a404b308417d48427ee4caf49ad388e5fdead4a278e5973ccda26b38f82c3aa`.
- Machine review: [gemma_tiled_kernel_probe_v4_independent_prelaunch_review_v1.json](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/gemma_tiled_kernel_probe_v4_independent_prelaunch_review_v1.json).

All 17 live/candidate archive pins, the unchanged original 12 live/parent archive pins and the rejected kernel3 source/archive/review bytes were independently checked before and after CPU checks. No actual kernel4 admission or attempt exists at publication. The FP32-work algorithm and its test are exactly the previously inspected source2 bytes; kernel4 separately replaces the worker/launcher/control test. Rejected kernel3 is preserved and receives no retroactive approval.

The v3 defect was independently reproduced: inherited helpers queried kernel2 and required its command. Kernel4 rebinds `unit_fields`, `process_identity` and `launch_argv` against its own globals alongside `owned_lease`, `run` and `save`. Independent checks invoke the actual helpers and complete owned-lease routine: the systemd command selects kernel4, its exact process command/start passes, and the old kernel2 command fails. The actual parent transaction, complete source archive and create-only admission/original identity publication also pass on a temporary filesystem with systemd and lease effects stubbed; the actual worker handshake accepts that published result. Repeated admission is rejected without a second mocked lease call.

## Numerical and experiment scope

Unrepeated KV is converted to FP32 once outside all query tiles. Queries convert to FP32 within the efficient tile kernel; grouped-head and query-tile gradients accumulate in FP32 before returning to BF16 model inputs. Outputs cast back to the original query dtype. Original 1024-query chunks, causal/sliding global offsets, non-reentrant recomputation, geometry/mask/dropout guards and Gemma output layout are preserved. This arithmetic is a hypothesis for the observed discrepancy; its cause is not established.

The GPU numerical run bytecode and constants remain the original probe's; only the backend import name selects source2. Q/K/V generation and CPU seeds, upstream values, native BF16 forced-math SDPA reference, dense masks, raw tensor export and dispatcher gates are unchanged. The real comparison still uses native BF16 math output/gradients. No primitive or policy tolerance is relaxed.

| Frozen case on each selected GPU | Length | Query / KV heads | Dimension | Window | Query tiles |
| --- | ---: | --- | ---: | --- | --- |
| full_offset_tail | 1025 | 32 / 4 | 512 | full causal | 1024 + 1 |
| sliding_offset_unaligned | 1027 | 32 / 16 | 256 | 1024 | 1024 + 3 |

Four actual cases are required: these two cases on physical GPU0 / RTX5090 and physical GPU2 / RTX4090. Output mean / maximum absolute limits are 0.01 / 0.05; every Q/K/V gradient mean / maximum limit is 0.05 / 0.5. Candidate profiling must show efficient forward, checkpoint recomputation and backward with no prohibited fallback. A failure remains an attempt requiring preserved evidence and adjudication; there is no automatic retry or hidden case substitution.

## Independent CPU evidence

Five focused tests pass in 0.284 seconds: three new controls/helper tests and two unchanged algorithm tests, including four dtype/window subcases. The actual new ownership regression was inspected and run, and the exact virtual-environment worker dry run passes. [Exact commands and complete stdout](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/GEMMATILEDKERNEL4/independent_prelaunch_review_v1/checks_command_results.json) are preserved.

The [supplemental independent checks](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/GEMMATILEDKERNEL4/independent_prelaunch_review_v1/ownership_parent_and_binding_checks_v2_stdout.txt) accept the new full ownership fixture and actual parent publication/worker handshake, and reject 24 mutations: six exact-review fields, five source/precision/output-dtype/gate/failure-provenance fields, eleven original unit identity/effective bounds, the old process command and repeated parent admission. All six runtime functions' globals point to the new worker dictionary; parent `probe` selects the new module. Original numerical bytecode/constants and scientific gates match.

The supplemental reviewer script initially lacked the repository package import path. Its first script, traceback and command result remain immutable; only that affected script was repeated after adding the path. Candidate/source bytes were unchanged. The successful [affected-script command result](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/GEMMATILEDKERNEL4/independent_prelaunch_review_v1/ownership_parent_and_binding_checks_v2_command_result.json) preserves the correction and output. No candidate implementation was repaired by this reviewer.

CPU algorithm checks substitute math kernels and use a full FP32-work reference with the same final dtype cast; they do not measure native efficient CUDA or the native BF16 GPU comparator. Ownership, systemd, process, cgroup and lease fixtures are synthetic. The actual file archive and atomic publication execute in temporary directories. No GPU, model, actual unit or real lease was launched or mutated.

## Frozen resource envelope and residual gates

At most one fresh parent admission/attempt is eligible after fresh reconciliation and exclusive resources: physical GPU0/2 with exact UUIDs; PCI order and `CUDA_VISIBLE_DEVICES=0,2`; 2 CPU threads; 2 GiB host peak estimate plus 32 GiB reserve / 34 GiB effective cap; no swap; 300 seconds runtime plus 90 seconds stop; control-group kill; no restart; no ports or Docker; 2 GiB allocator cap, 3 GiB GPU peak estimate and 2 GiB GPU reserve; 100 GiB disk reserve and 1 GiB output budget. The parent also repeats its 66 GiB available-memory and 101 GiB disk checks, and the pinned lease launcher repeats resource/conflict checks under its lock. These are inspected bounds, not measured memory fit.

Actual FP32 efficient support, output/gradient accuracy and memory cost remain unqualified. FP32 work increases memory. Before any downstream backend prerequisite is granted, require all four real raw tensor/numerical/dispatcher cases, exact original PID/start/invocation/cgroup/source/effective-bound identities, terminal process/cgroup/GPU cleanup and a separate independent CUDA terminal audit. A failed or interrupted attempt must be preserved and adjudicated.

No full model, natural policy parity, actual target-length backward, GRPO, genuine K6, optimizer/update/export/synchronization/distributed resume, held-out quality, or 32768 input plus 32768 generated output qualification follows. The current primitive route has no autocast context; external autocast contexts are outside this reviewed scope.

## Complete source17 pins

| Source path | SHA256 |
| --- | --- |
| `benchmarks/.venv/lib/python3.12/site-packages/transformers/integrations/sdpa_attention.py` | `53c7229daca9ade4c5df874194448938c1edc925abbc71809f9750dd66381e6f` |
| `benchmarks/.venv/lib/python3.12/site-packages/transformers/masking_utils.py` | `50a737f63d8c778a5597fa34ac139049af921f44958205e3e1c29fe2bae77254` |
| `grpo_workstation_lab/adapters/gemma_efficient_kernel_probe_v1.py` | `967cc011f3049e1f3bff5d1a9bf357cffeb3b5ad89e40e5be0c3c6313534f7e7` |
| `grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v1.py` | `e71f0a3825be5498ad269e29b99db3d20176676080c50c3fea3e2ca62bcdfc62` |
| `grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v2.py` | `29db18c05aaad86e7e4836ac93a514fdf05ee74d64d7b0322ebffbfbc9081289` |
| `grpo_workstation_lab/adapters/gemma_tiled_kernel_probe_v1.py` | `48ad0e2ab0b2d8d7effb192d685156ad9c664bddf3551d191144f5feafb5d4bb` |
| `grpo_workstation_lab/adapters/gemma_tiled_kernel_probe_v2.py` | `8e0395672c29a13ea080ee5a2571df2a450132845d86001d739673e9bad0d8b3` |
| `grpo_workstation_lab/adapters/gemma_tiled_kernel_probe_v4.py` | `a16896cbef0f5fe51e1a9aaa7a10ea9c82f7215baf31f7d64b01218c578c332c` |
| `grpo_workstation_lab/orchestration/gemma_tiled_kernel_launch_v2.py` | `01961c7a4a23b75a6c8745f34c08ff7dfc0c3dcab8c14ee96f6ee6c0bd7fc72d` |
| `grpo_workstation_lab/orchestration/gemma_tiled_kernel_launch_v4.py` | `ef010b9a6f42aeb69cbe6a9424038c9597671be3127fde198f02b213f26f0d89` |
| `grpo_workstation_lab/orchestration/lease_run.py` | `0881acc8a8cc318af54db35d693a2aacb05180ec9928511b00cb381afc51c307` |
| `grpo_workstation_lab/reports/gemma_tiled_efficient_training_v1_cpu_candidate.json` | `24c0e73974dd1947d953415ed5a49ae4a611b4b2f75bd69c2b6bb32bf4404330` |
| `grpo_workstation_lab/tests/test_gemma_tiled_efficient_training_v2.py` | `4c73feff4329705c7b9d1fb3a27e67190e67e4b65336e970dc439698befb1298` |
| `grpo_workstation_lab/tests/test_gemma_tiled_kernel_probe_v1.py` | `c6ddb5ae5a69ba8e4c77fd03247a388b7e9c5c4420708b839fae33d036c552db` |
| `grpo_workstation_lab/tests/test_gemma_tiled_kernel_probe_v2.py` | `72813ec4ed536a4d31fe7906852cdf56dbcd7e5d36158f8c3b2ffaa53b9cd2b2` |
| `grpo_workstation_lab/tests/test_gemma_tiled_kernel_probe_v4.py` | `e874179d5cb7915af5671fb3412000b4f90dc937b09d9952b6dfbc8ec28c9b90` |
| `models/gemma-4-31b-it-qat-w4a16-ct/config.json` | `b100d85e571c25b688e82919d819253063a1defb0e6cee3b9b1c1fbad99bd0c2` |
