# V7 first combined-token caller v3 independent review

**Decision: REJECTED pending the direct output-writer source pin.** One P2 exact-source regression; no HTTP, GPU, unit or Docker operation ran.

| Severity | Location (file:line) | Finding |
| --- | --- | --- |
| P2 | `adapters/resum32k_combined_probe_v3.py:15` | Imported publication helper is missing from the73-entry source map, so its artifact-publication behavior can drift without detection. |

Candidate `3685eccb6b2f99ba5ae624f997052abc6a96626592d48797dc1f7f677acba337` has all73 listed live/archive hashes matching; six tests and planned dry run pass. The caller delta, identical16k input, count/stream/budget controls and dynamic original V7 owner/promotion/resident/source guards were inspected. V7 service qualification is a separate review.

`gemma_tiled_kernel_launch_v2.publish` writes original identity, request, result and failure artifacts; prior COMBINED2 explicitly pinned that file. The current file still matches its prior approved digest. An independent CPU test leaves all files unchanged and makes the actual source-check digest function report a simulated changed writer digest if requested. `checked_manifest` passes without ever checking the writer. [Reproduction](../experiments/RESUM32KCOMBINED3_INDEPENDENT_CPU_REVIEW1/output_writer_omission_repro_v1.stdout) and [exact73-source decision](resum32k_combined_probe_v3_independent_prelaunch_review_v1.json) are preserved. Add and archive the missing direct runtime dependency in a separately frozen caller version.
