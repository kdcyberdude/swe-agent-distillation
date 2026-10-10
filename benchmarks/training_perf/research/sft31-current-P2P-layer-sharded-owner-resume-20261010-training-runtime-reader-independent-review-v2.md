# Independent V2 runtime-reader HOLD

The actual V2 worker proof records `rendered_training_source_sha256`; the effective reader still accesses `proof['executed_training_source_sha256']`. Evaluating that actual scalar predicate against the pinned V2 proof reproduces KeyError. The value itself matches the unchanged ec78 training source recorded in the plan.

The three namespace changes, full source inverse, helper signatures, default-off main and source pins passed before this concrete schema mismatch. Preserve V2; use a minimal immutable successor correcting the proof field and explicitly joining it to the plan field. Existing lease, counter, cleanup and qualification evidence is reused.

No actual close, admission, GPU, framework, tensor, trace or source-archive pass occurred. Fit, numerical/quality/performance,25% MFU and sustained qualification remain held.

[Machine-readable review](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-P2P-layer-sharded-owner-resume-20261010-training-runtime-reader-independent-review-v2.json)
