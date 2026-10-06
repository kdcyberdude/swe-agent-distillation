# Agentic-27B online FP8 block: one-task CPU candidate

**Status:** CPU candidate only; independent review and fresh parent resource admission required. No GPU, Docker, model service or task run was launched here. The [frozen CPU receipt](../experiments/AGENTICFP8BLOCKTASK1/cpu_candidate_receipt.json) is SHA256 `8f7b60bb821d5259d0f5383080d049872fdd40b46c335a6eab9a330b0d44a4e9`. The [adapter](../adapters/agentic_fp8_block_task_v1.py), [config](../configs/agentic_fp8_block_task_v1_proposal.json), and [candidate manifest](../experiments/AGENTICFP8BLOCKTASK1/candidate_manifest.json) are versioned; the last two are byte-identical until reviewed admission.

## Source-backed compatibility boundary

Installed vLLM 0.30.0 maps `--quantization fp8_per_block` to online dense-linear and MoE `kFp8Static128BlockSym`. Its online dispatch chooses `Fp8PerBlockOnlineLinearMethod`, which converts the exact local BF16 checkpoint's eligible linear weights into E4M3 with 128×128 weight scales during load and requests dynamic 1×128 activation groups. This is a distinct scale representation from TASK4's FP8 per-output-channel path. It does **not** reduce the stored 50.96-GiB BF16 tensor checkpoint; no copied or redownloaded weights are used.

The Qwen3.5 conditional-generation implementation passes the model quantization config into text attention, dense MLP and visual layers. Its GDN projections also receive it, including `in_proj_ba`; the installed GDN source comments that `ba_proj` does not support blockwise FP8. That is an unresolved model-specific risk, not proof of working coverage. The installed CUDA block-kernel registry has a Triton block path whose source-level `is_supported` accepts CUDA-like devices; Cutlass and Marlin routes also exist. Actual 4090 SM89 kernel selection, constructor compatibility, module coverage, VRAM and quality require a live PP3 load. Marlin, if selected, is recorded as a W8A16 runtime path rather than silently described as dynamic block W8A8.

The adapter fails before the task runner unless the vLLM log declares `fp8_per_block`, records a qualified selected block kernel, and lists **210/215/209** quantized modules on PP0/1/2 including GDN `in_proj_ba` and vision merger modules. These counts are the matched TASK4 per-channel module inventory and a prospective coverage gate, not an observed block result. A load/coverage failure is a useful terminal diagnostic and must not be counted as a task failure or a 24-task rate.

## Matched single-task execution contract

The candidate keeps the exact `models/agentic-27b` checkpoint revision `2173ae2effcf4237ac75bb802ad150fba2e447f2`, vLLM PP3 on physical RTX4090 GPUs 2/3/4, `qwen3_xml` tool parser, `qwen3` reasoning parser, thinking template, and port 8036. It reuses the existing mini-SWE runner, canonical task #9 `fastapi_14492`, reset, Docker sandbox and verifier. Like the verified [per-channel TASK4 result](agentic_fp8_task4_independent_terminal_review.md), it has no step cap, 65,536 output-token limit per model call and no sampling overrides. A 900-second episode deadline is a safety cutoff; the service lease request is 1,500 seconds plus 90 seconds stop. One Docker slot and owned-container cleanup are retained.

The proposed per-GPU peak estimate is 21.5 GiB with 2 GiB reserve; this is **not** a block measurement. TASK4's sampled per-channel peaks were 18,743/19,111/21,141 MiB. Fresh parent admission must recheck free GPU memory, shared leases, port, host RAM, disk and other work before launch. The runner records task/verifier provenance and exact selected runtime kernel. This one diagnostic is insufficient for a pass-rate claim or quantization ranking.

## CPU evidence

- `CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest openscience_workstation_lab.tests.test_agentic_fp8_block_task_v1 -q` passed four tests: source/runner/manifest contract, source drift rejection, runtime kernel/module-coverage gate with negative cases, and matched budget.
- `CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python openscience_workstation_lab/adapters/agentic_fp8_block_task_v1.py --dry-run` passed; it resolved the exact block server argv, local runner and resource request without starting them.

The next decision is an independent source and ownership review. If approved, the parent may run this one bounded load/task diagnostic on clear 4090s. A successful verified #9 result should be paired with per-channel and BF16 under comparable budgets before promoting block FP8 to the 24-task cohort. A kernel or GDN incompatibility should close this exact arm without altering the checkpoint or silently changing quantization.
