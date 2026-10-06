# Kernel4 independent prelaunch withdrawal

Decision: **REJECTED**. No execution approval is supplied.

| Severity | Location (file:line) | Finding |
|---|---|---|
| P1 | grpo_workstation_lab/adapters/gemma_tiled_kernel_probe_v4.py:65 | Frozen numerical run omits uuid, SimpleNamespace, metrics and shutil globals |

The previous independent approval is withdrawn and superseded by this rejected decision. Its helper/parent CPU checks did not exercise the numerical run far enough and were insufficient for approval. Do not admit this candidate.

At adapter line 65, cloning the original numerical run into the controls module dictionary loses `uuid`, `SimpleNamespace`, `metrics`, and `shutil` from the original run globals. The actual frozen run, with ownership and CUDA property calls mocked and all writes confined to a temporary root, raises `NameError: name 'uuid' is not defined` before tensor allocation. This deterministically blocks its first device identity check.

Reviewer evidence incident: the initial CPU reproduction retained the actual writer and created a synthetic three-field `start.json` in the Kernel4 directory. No unit, lease, GPU initialization or tensor allocation occurred. That reviewer-created file was preserved under the evidence directory and removed only from the runtime location; its exact hash and relocation record are retained. The next captured reproduction hit that existing synthetic file and failed with FileExistsError; that failed command and stdout remain. A new reproduction uses a temporary output directory and confirms the missing-global defect. The real Kernel4 `start.json` is absent.

All 17 live and archived source pins, the frozen candidate/control digest, and the original 12 live/parent-archive source pins remain unchanged. No actual admission or attempt exists. Old approval JSON/MD remain untouched as historical evidence and must not be used for admission.

Candidate SHA256: `9e80b6db475306d0a6d6d8a3ea72b07875b82fadd4393ea8df58b4d0eee1daf9`. Control SHA256: `476011ddbe57269d19cb41df65b2a8d4a4356c83e45b662d005c5eb735e3a005`.

Evidence: `/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/GEMMATILEDKERNEL4/independent_prelaunch_review_v2`. Reviewed UTC: 2026-10-01T12:09:07.312424+00:00.

Superseded approval JSON SHA256: `4a36f3442994dc2d681abe56a3b2bdc8b7f15b435fa5452e831b9f78aecb5008`; MD SHA256: `7414f12cbb6c395c56a5f28782fb2c82288be21a55bae2712c05752825ddbbfd`.
