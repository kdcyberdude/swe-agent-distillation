# Serial BF16 execution v4: capture provenance correction

Observed 2026-10-01. **Frozen source90 candidate independently passes source/control review. No execution or GPU admission.**

The [source76 review](qat_recomputed_serial_execution_v2_independent_source_review.md) reproduced actor sampler/alias acceptance and missing exported runner metadata. Source84 corrected those, but its [review](qat_recomputed_serial_execution_v3_independent_source_review.md) reproduced summary requests with the wrong task/base/precision/served alias being accepted. Every older source package and immutable review remains preserved.

V4 preserves the corrected source58 numerical learner/export path. New producer v3 checks every accepted/rejected incremental chunk and legacy summary record against the canonical collection task, original result rollout ID, frozen-base policy/version/checkpoint, base name/served alias and quantized precision. Actor captures retain paired raw neutral sampler, integer seed, alias/response model and output-budget checks. The new parent/worker/control routes this producer and reconstructs the complete proof before execution; the explicit summary provenance version is part of the control digest.

## Evidence

- [Machine record](qat_recomputed_serial_execution_v4_cpu_candidate.json), [source58 learner](qat_recomputed_serial_update_v2_cpu_candidate.json), [frozen source90 candidate](../experiments/RECOMPUTEDSERIALGPU5/candidate_manifest.json).
- Candidate SHA256: `574845dba0e01ee3ffd8f566e216444ecec4a1a294420af045b23d1e93605091`; control: `bcbe7d79aa4c032c16eee9b13b5eadbf31fd8f479c195451b1b3bf746360d6c1`.
- Three unique new CPU checks pass. They exercise actual incremental reconstruction with a resumed actor, original ordered source/prompt/event chain and one rejected summary retry; all 28 request-kind/identity mutations reject. Parent/worker/control retain the unchanged learner and admission path. The actual unbound parent dry run passes.
- [Independent source review](qat_recomputed_serial_execution_v4_independent_source_review.md) and [machine decision](qat_recomputed_serial_execution_v4_independent_source_review.json) bind all 90 live/archive pins, unchanged source58, candidate SHA and control digest. Five focused checks and 26 additional independent checks pass. No actionable bug remains in that reviewed source scope; input-bound execution approval is explicitly withheld.
- The initial positive fixture changed rollout ID without its chunk/event IDs. That one failure, initial 90-source archive and raw stdout remain; only the affected positive check was repeated after fixture correction. Parent packaging also preserved its separate top-level `artifact_root` lookup error, corrected to the existing nested resource field. Neither was a GPU or numerical failure.
- Records, verifier/server metadata and checkpoint/archive bytes/HEAD are fabricated CPU fixtures. No genuine episodes or task rewards are claimed.

## Remaining execution gates

Independent source approval can assess this package but cannot authorize future input/prerequisite-bound controls. The draft has no genuine preparation, bound rollout hashes, resource review or execution review. Source58 uses rank32/alpha64 BF16 adapters, explicit CPU activation storage and the serialized six-rank schedule. Its synthetic CPU lifetime/resume evidence remains narrower than real transfers/collectives/training.

After prioritized reviewed tiled CUDA and the distinct typed BF16 natural-policy replay, collect six genuine task episodes with raw selected-token probabilities and frozen summaries. Rebind and independently review their exact preparation/runtime/prerequisite controls. Qualify 32768 backward before an optimizer admission; measure memory, transfers, collectives and duration. Then validate update/export/reload/serving synchronization and actual six-rank checkpoint continuation, pilot and held-out quality. Full controlled 262k append versus 32k recent/summary inference, justified largest local training, and an actual 32768-input plus 32768-output call remain required.
