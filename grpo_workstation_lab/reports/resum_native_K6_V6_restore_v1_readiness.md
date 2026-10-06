# Additive V6 fresh all-six restore

CPU source staging only. No GPU, HTTP, service, lease, Docker, or launch was performed.

Entry: `orchestration/launch_resum_native_K6_restore_parent_v3.py`.
Worker: `adapters/resum_native_K6_restore_only_v2.py`.
Candidate: `reports/resum_native_K6_V6_restore_v1_CPU_candidate.json`.

Required independent review kind:
`resum_native_K6_V6_restore_v1_independent_source_review`, status `pass`,
`independent_review: true`, exact candidate `source_sha256`, and
`reviewed_packet: {path, sha256}` referring to this candidate. This new review,
the unchanged V6 review, first actual cycle, current model receipt, exact approved
original update admission, full native audit, and all six state hashes are checked
before any CUDA initialization.

ROOT launch interface (fill every value with an actual immutable artifact):

```text
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
uv run --no-project --python benchmarks/.venv/bin/python \
grpo_workstation_lab/orchestration/launch_resum_native_K6_restore_parent_v3.py \
--execute --id RESUMNATIVEK6RESTOREV6FINAL1 \
--parent-packet-sha ACTUAL_CANDIDATE_SHA \
--update ACTUAL_PUBLISHED_V6_EXPORT_DIRECTORY \
--restore-review ACTUAL_INDEPENDENT_RESTORE_REVIEW --restore-review-sha ACTUAL_REVIEW_SHA \
--V6-review grpo_workstation_lab/reports/PP1_three_actor_K6_v1_independent_source_review.json \
--V6-review-sha 7156f7c4889b629d4aacba15151bd4d0a6f68c40500a10871aace3b0ee3ddbb2 \
--first-cycle ACTUAL_FIRST_CYCLE_RECEIPT --first-cycle-sha ACTUAL_FIRST_CYCLE_SHA
```

The parent creates a fresh six-rank worker on GPUs 0..5 with the original 192 GiB
host bound, 24 CPU threads, zero Docker slots, and 1800-second ceiling. Port 29803
is additive; original port 29799 is unchanged. ROOT must reconcile actual owners,
leases, free resources, and the fresh ID before execution.

The runtime applies zero optimizer steps. It reloads the actual rank-32 BF16 q/v
adapter and all six AdamW/CPU-CUDA RNG states. Actual update count may be 1..6;
the latest consumed group's first original full call is evaluated before and after
deliberate adapter perturbation and fresh restore. Exact selected scores, adapter
bytes, complete optimizer summary and step count, RNG states, and frozen-base
sentinels must pass on all six ranks. Every original successful and failed call in
the export's group remains in the saved native audit, with separate mean <= .02
and max <= .1 gates.

This worker admits actual V6 exports only. Existing V4/V5 checkpoint migration
mechanics in the learner remain unchanged. If all later iterations have genuinely
zero variance and the final checkpoint is the identical already-restored V4 p1
checkpoint, reuse the immutable actual original RESTORE1 receipt; no new export
or extra restore is implied.

Seven focused CPU checks pass, including real tiny BF16 two-step AdamW states on
all six ranks and missing/corrupt rank-state refusals. Tiny CPU checks do not
establish 31B CUDA restore, full model capacity, native backward equivalence,
speed, six completed training iterations, or heldout quality. Actual V6 export,
independent review and all-six runtime receipts remain pending.

Preserved failures: the first import exposed an inherited namespace alias
collision; the first CPU test run exposed two fixture issues. The additive alias
and fixture paths/expected exception were corrected; immutable originals were
not changed. See the preserved failure JSON/log and final focused CPU log.
