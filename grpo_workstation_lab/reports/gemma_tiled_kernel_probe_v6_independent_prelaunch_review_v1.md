# Kernel6 independent exact-source prelaunch review

Decision: **APPROVED for source/control prelaunch only**.

Marker: `APPROVED_GEMMATILEDKERNEL6`.

Candidate SHA256: `4ace84146a769c20063e3568e5e0e26587a10725af0a4bbceadd8029db7c3d15`. Control SHA256: `226a44fc245d0ef70e9846dbc883cb7eede45540148e8edb8354a7692ff38101`. All 17 live and candidate-archive pins and all original 12 live/parent-archive pins match before and after CPU checks. Rejected Kernel3/4/5 sources and reviews remain unchanged; Kernel4's prior approval is withdrawn by its separate v2 report.

## Reviewed change

The separate algorithm preserves BF16 Q/K/V model inputs and BF16 output, converts unrepeated K/V once to FP32 outside all query tiles, and performs query conversion, grouped-head repetition, masking and efficient SDPA within each non-reentrant checkpoint. This is a numerical hypothesis prompted by Kernel2's retained Q/K gradient failures. FP32 work increases memory; no root cause or fit is established.

The numerical probe retains the original run bytecode and constants; only the backend import name changes to algorithm v2. Original CPU seeds, raw tensors/upstream, 1024 query tiles, cases, forced native BF16 MATH-SDPA CUDA reference, GPU0/2 UUIDs and efficient dispatch gates are unchanged. Output mean/max gates remain **0.01 / 0.05**; every Q/K/V gradient mean/max gate remains **0.05 / 0.5**. The synthetic CPU math reference uses the new FP32 work and therefore supplies no native BF16 CUDA qualification.

Kernel6 assigns the versioned create-only writer before taking the numerical globals snapshot. The actual run binds its own validation, ownership, output root, manifest and writer while retaining the missing numerical helpers from the original run. Actual helper invocation checks the new service and command. The cloned parent binds the new probe and retains create-only source/admission/original identity publication and single-attempt prevention.

## CPU evidence

- Seven focused tests passed in 0.478 seconds: two algorithm tests with four dtype/window subcases and five control tests. The exact worker dry run passed.
- Independent helper/parent checks passed with 24 rejected faults covering review decision/version/digest/source maps, source/precision/output/gate/provenance, original unit bounds, old command and repeated parent admission. Only external system/unit/lease effects were mocked; parent publication and worker handshake used temporary files.
- An additional independent check invoked the **actual numerical run** with real validation, full ownership and actual versioned writers. Temporary fixtures and mocked device/property queries reached the deliberate interruption at the first tensor allocation. Actual temporary start/case-start receipts bind PID/start/invocation/manifest/control/GPU; duplicate creation rejects. Every required LOAD_GLOBAL resolves; all numerical bytecode/constants are preserved except the backend import name. CUDA was never initialized and no GPU tensors or checkpoint values were loaded.
- Original Kernel2 terminal failure provenance remains SHA256 `7a404b308417d48427ee4caf49ad388e5fdead4a278e5973ccda26b38f82c3aa`. Its actual start and source archive remain unchanged. No passing Kernel2 terminal marker exists.

## Allowed scope and remaining gates

This review makes **at most one fresh bounded physical GPU0/2 tensor attempt eligible after fresh exclusive parent resource admission**. It grants no GPU lease or launch authority. Request and effective checks retain CPU2, host estimate2GiB plus reserve32GiB (MemoryMax34GiB), no swap, runtime300 plus stop90 seconds, no restart, control-group kill, no ports/Docker, and 2GiB per-device allocator fraction. The parent repeats fresh host/disk checks and the pinned launcher repeats resource/conflict checks under its lock. Actual original PID/start/invocation/cgroup/source/archive and effective bounds must pass before CUDA.

Actual FP32 efficient CUDA support, numerical agreement, recomputation/backward trace and memory use remain **unqualified**. All four original numerical cases on both selected GPU types, raw tensor hashes, terminal original-invocation cleanup and independent outcome adjudication remain required. Preserve and adjudicate any failure or interruption; no automatic retry or tolerance change is permitted. The current numerical probe executes outside autocast; external autocast contexts are outside this scope.

No full-model, policy parity, 32k/65k context/backward, GRPO/K6, optimizer/update/export/sync/resume, target training, or held-out quality approval follows from this CPU review.

Evidence directory: `/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/GEMMATILEDKERNEL6/independent_prelaunch_review_v1`. Reviewed UTC: 2026-10-01T12:14:36.889211+00:00.
