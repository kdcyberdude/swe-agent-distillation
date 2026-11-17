# Local 75% compaction and three-epoch E4B training launch

November7,2026 IST snapshot. Local inference defaults to24,576/32,768 tokens and the dynamic remaining-output guard. Explicit competition mode keeps the public14,336 trigger. Native ADK observes the last reported prompt count; exact-precall rebuild and arbitrarily oversized-tool recovery are not implemented by this default change.

The final corpus has2,385 training traces/25,088 windows and300 external validation traces/3,058 windows. Three epochs use the exact CT base, rank32/alpha32, all seven text projections, AdamW8bit at2e-5 and effective batch4. The repository-disjoint validation boundary excludes all129 protected tasks and their four repositories. Original32K capacity and exact optimizer/adapter continuation passed before this pass.

The qualified layout is microbatch1. The covered600-second post-warmup interval measured3250.33 processed training tokens/s,28.4603% estimated useful matrix MFU,491.10W average board power and294660.24J board energy. The45% target was not reached. All ten minute windows are retained; only whole contained optimizer updates earn work, with the full wall interval in the denominator. DRAM byte bandwidth is unavailable; NVML memory activity is not bandwidth. This is the best tested batch layout, not a hardware ceiling or completed training-quality result.

The earlier zero-update full-training launch was stopped before SGD for this bounded optimization pass. Its partial validation, source, logs, telemetry and failed launcher receipt remain preserved. The slower microbatch4 screen was gracefully interrupted after matching real work; it retained its checkpoint and validation. Neither larger batch completed the32-update numerical comparison. Superseded dispatcher/admission versions remain as evidence; only v2 qualification and v8 full-cycle controllers are active.

The full three-epoch v8 run is active. Full validation precedes SGD and follows each epoch; select the lowest external epoch-end task-mean NLL, with an earlier-epoch tie break. Keep all epoch checkpoints. Matched baseline/trained129-task competition evaluations follow selection. Training loss does not establish task accuracy. Local inference and competition exports remain distinct.

TensorBoard: http://127.0.0.1:6006 ; streams `three-epoch-v4` and `three-epoch-v4-performance`. Full-training performance is measured separately after its own first five updates and600seconds; batch-probe performance is not relabeled as full-run performance.

`retention_manifest.json` records byte hashes and original paths. `verification.json` records checks and scope. `review/` contains the bounded native review and focused fix verification, including the original reproduced failures. No weights, token datasets, reference fixes, verifier internals or credentials are included. Full training remains active; this directory is a dated launch snapshot.
