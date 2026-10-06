# BF16 recomputed no-update replay v2 independent prelaunch review

**Decision: rejected. No approval marker or execution authority.**

| Severity | Location | Finding |
| --- | --- | --- |
| P1 | [exec_v2.py:63](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/orchestration/natural17_bf16_recomputed_replay_exec_v2.py:63) | Cloning the old main retains its attention-v1 registration-callback identity predicate. `binding.prior` still holds v1's callback while the new executor scope selects v2, so it always raises `Imported factory bindings differ` before ownership, snapshots or workers. |

## Exact defect reproduction

The failing inherited predicate is [chunked executor line85](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/orchestration/natural17_chunked_replay_exec_v1.py:85). I exercised actual `executor.main()` against the frozen manifest, replacing only unissued admission validation with actual source validation. Rotary/class/chunk-size checks are true; the attention registration-callback check is false. The exact ValueError was observed with **zero subprocess calls, no CUDA initialization and no runtime files**. The original reproduction JSON incorrectly labels the new clone anchor line24; its preserved metadata erratum records the correct line63 and scope line21. The failing old bytecode line85 is accurate.

The existing pending-review test stops before this imported-factory gate, and meta worker fixtures invoke workers directly. Their passes do not detect this deterministic parent executor failure. A separate corrected version must validate the actual new selected backend/dispatch while retaining original topology, ownership, resources, snapshots, prerequisite and child controls; replay2 remains frozen and unadmitted.

## Source and CPU evidence

Package SHA `f924ed2559c4ad50307815da135d1a4aadb4dc57f86d757059da1611cb5b041f`; candidate manifest SHA `54ec3a202f64557630ee970371f6713f14ac3e24054ee23285671b572e7c50e3`; exact control SHA `08450e2b50d60dcf96f7444cad9bd8c30e0a945026c0b26d30e31ec4d2d544ba`; external plan SHA `8dc323f3bf0be924414d1b35c227e91878b9d1c583fa3f63394bb9377a052fb0`. All **79 live/candidate-archive pins**, all **65 learner live/separate learner-archive pins**, and the original source58 live map match. Original source58 record SHA `aa1f7743835dfe72cc8fd0fd2157b7031f9c4782ee1e18b9f79ed61d0d03b940` is unchanged.

Nine replay CPU checks, three learner CPU checks and both exact-interpreter dry runs pass on independent execution. Actual six-rank meta factories reach the mocked typed BF16 loader with q60/v50/qNorm60/MLP60 and tied head. Synthetic scores/owners/terminal receipts exercise raw score/source/PID/start/invocation/dispatch/factory/dtype/formula checks, all183 actions plus1/2/92 prefix vectors, and unchanged **0.02 mean /0.10 max** actor tolerances separately at prefixes. Cached loader/scorer/factory bindings restore on exception. The monitor plan now requires the Torch venv Python and rejects the old interpreter program; its actual planned dry run passes.

All audited cloned-function global names resolve. Learner3 numerical helper bytecode is the same as old v1 except its explicit validation/CLI wrapper; its actual update globals select the new BF16 factory and metadata serializer. Original BF16 LoRA formula and typed loader functions are unchanged. The learner's 32768 boundary and rejection of65536 pass CPU fixtures. This is no training/backward/update qualification.

The repository-local AST closure checks181 import edges. Two unpinned lazy imports are outside this no-update route: old `resum_training.train`'s optional post-update capture and obsolete efficient probe `run`. Neither is called by this replay/Kernel6 validation. Universal third-party package closure is not claimed.

## Actual primitive prerequisite and resources

Actual passing Kernel6 manifest SHA `5869505a7c6c073f08df9eddb48c15739b02fd46485e9be38026ed365e4f6a6a`, result SHA `06459bd44e64d2f2e707b7f1152248465c224bcc0043be925e76363d3691166b`, parent terminal SHA `17f08aaea28f2f64e2e5f680db11c74aa27a5c8983f228201346bc29c3d6053b` and independent terminal MD SHA `e5ad26cea1d1f7fcbdc8bbd830cc2d4865c764bd6c083df6c643d1af74b2047f` remain bound. All17 live/candidate/parent source pins and all four raw tensor hashes match. Its approved fixed primitive evidence is available; it does not prove full-model BF16 parity or memory fit.

The proposed main is **16 CPU /160GiB**, plus two support threads/2GiB, totaling **18 CPU /162GiB**, with all six GPUs, port29679, zero Docker, 900+90 main bounds and no automatic retry. Exact main cgroup/effective limits are checked in source. Reservations and support caps are planning quantities, with no parent admission observed or issued by this review. Fresh exclusive admission would require completed exact original service/native cleanup and current resource checks, after a separately reviewed correction.

No GPU/model/HTTP/unit/Docker/lease operations or implementation edits occurred. All old sources/candidates/failed attempts remain preserved. Reviewer commands passed; the initial read-only inferred plan-path error is recorded. [Machine-readable review](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/natural17_bf16_recomputed_replay_v2_independent_prelaunch_review_v1.json) — SHA `fa22813e593a89994064707686b2801cd00556bc2f2a8d81c11a6772bac3a82a` — binds source maps, commands, reproduction, metadata erratum and all evidence hashes.
