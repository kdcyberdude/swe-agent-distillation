# Packager dry run, 2026-11-26 (stand-in adapter, scripted model)

`pack_submission.py` packed `profiles/opd-e4b` with the OPD stand-in adapter
`/alex/gemma_swe_artifacts/opd/async-3/checkpoints/latest/adapter` (update 10, rank 32). The archive bytes
(sha256 in `SHA256SUMS`, 257,654,147 bytes) remain at `/alex/gemma_swe_artifacts/kaggle_submission_20261126/final-standin/`.
Adapter weights are not copied here.

`dry-run` then ran the organizer notebook's scoring flow on the extracted ZIP with the official `swegemma 0.2.11`
Evaluator (subprocess sandbox), on two public tasks (`httpx_3672`, `requests_6592`). A scripted stand-in replaced
vLLM: it looks around, runs 16 no-op commands while reporting long prompts so the host compactor fires, writes a
marker file and submits. All 7 checks passed. Every solving and compaction call requested model `opd`. The tasks
are unresolved by design. This is not an accuracy result. Nothing was submitted to Kaggle.

`evaluator/` holds the official Evaluator's `results_dir` (logs and ATIF traces), renamed because `results/` is
ignored by `.gitignore`.
