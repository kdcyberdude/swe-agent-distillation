# Kernel5 independent prelaunch rejection

Decision: **REJECTED**. No execution approval is supplied.

| Severity | Location (file:line) | Finding |
|---|---|---|
| P1 | grpo_workstation_lab/adapters/gemma_tiled_kernel_probe_v5.py:65 | Merged numerical globals capture the old Kernel2 save writer |

This candidate is rejected. At adapter line 65, the merged run globals capture `controls.save`; assigning the versioned `save` on the next line does not update that copied dictionary. The actual `run.__globals__["save"]` is the Kernel2 writer, whose output root is GEMMATILEDKERNEL2, while the module writer points to GEMMATILEDKERNEL5.

The independent CPU reproduction invokes both actual writer codes with their output roots temporarily replaced. The captured run writer creates a file only in the old-scope temporary root; the module writer creates a file only in its own temporary root. Duplicate create-only publication correctly rejects. No real Kernel2 or Kernel5 runtime file is written, and the actual Kernel2 start hash is unchanged. A real attempt would fail on Kernel2's existing `start.json` before measurement; if absent, it would misroute receipts. The provided numerical cutoff test replaced `save` with a lambda and therefore masked this defect.

All 17 live and archived source pins, frozen candidate/control digest and original 12 live/parent-archive pins match. No actual admission or attempt exists. The numerical algorithm, native BF16 reference, primitive tolerances and resource bounds are unchanged; this review supplies no CUDA or model qualification.

Candidate SHA256: `248bb7abf17a7bcf023bfae7f40fadbed63852dd5564f4c5249a8f8d6f225907`. Control SHA256: `dde618ba600f6a733c7742da68548ceaeaaf477e55070fb138c89ee158b48ec7`.

Evidence: `/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/GEMMATILEDKERNEL5/independent_prelaunch_review_v1`. Reviewed UTC: 2026-10-01T12:09:07.312424+00:00.
