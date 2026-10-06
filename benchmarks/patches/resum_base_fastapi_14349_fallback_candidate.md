# Unapplied #61 BF16 base-policy fallback

Candidate patch: `resum_base_fastapi_14349_fallback_candidate.patch` (SHA256
`078c73ba82e814df53cd8ea721c69cfb696f4fa4e5b3ad67c8a587e9581`).
It is based on current `benchmarks/resum_collect.py` SHA256
`071e5b95f146b2e06bc12b59ddaa1654ad385496b3b145bc440c4ae11ee18178`
and `benchmarks/resum_training.py` SHA256
`713db91af3091e278d29a1e49cbbacfea8d8699e189e97ad1d548561295521ad`.
The live sources and active #129 collection were not changed.

## Scope and gate

The patch adds one collector batch, `base-fastapi-14349`, and adds the same
task to the trainer's frozen training allowlist. The new batch selects only
canonical #61 `fastapi_14349` from `benchmarks/task_ids.json` and
`resum_task_splits.json`; it is outside validation and training smoke. It uses
seeds 42–45, policy version `base`, the unadapted BF16 server, and the existing
server configuration, checkpoint digest, grader, and exact-token gates. The
existing `base`, `update-1`, and `base-rich-4079` selections remain unchanged.
The task was predeclared in `benchmarks/resum_experiment_plan.md` using
historical prompt length metadata, not BF16 rewards. Its BF16 reward mix and
actual compaction count remain unknown.

Use this candidate only after all four #129 rollouts finish and their prepared
group is validated. If #129 has homogeneous terminal rewards, #61 is the next
training-only collection candidate; an informative training diagnostic still
requires four exact rollouts with mixed rewards and an observed accepted
compaction. Do not claim that criterion from task selection alone. A one-task
diagnostic adapter must be discarded; a four-task update starts afresh from
the original BF16 base.

## Application and collection

After the running #129 collector has exited, freeze and inspect its manifest,
prepared records, and grader results. Stop/disable its service before changing
the two source files, because their hashes are part of the collection manifest.
Verify the source hashes above, then apply the patch with `git apply --check`
followed by `git apply`. Do not rerun an older source-frozen controller after
application.

Start a fresh **unadapted** BF16 server with the same base checkpoint and
`resum_base_campaign.server_command()` profile. Preserve its timestamped
startup configuration and log under the new isolated output root. Normalize
the new configuration by dropping only `started_at` and compare it byte-for-byte
with the original normalized
`benchmarks/results/resum/training_collection/base/server_config.json`.
Pass that original normalized file to the collector only after the comparison
passes. The collector saves its SHA256 in the new manifest; it also saves the
original BF16 checkpoint digest and refuses adapter-enabled serving. Confirm
the live `/v1/models` endpoint names the base model.

```sh
benchmarks/agent-env/bin/python benchmarks/resum_collect.py plan \
  --batch base-fastapi-14349 \
  --output-root benchmarks/results/resum/training_collection_fastapi_14349 \
  --server-config benchmarks/results/resum/training_collection/base/server_config.json

benchmarks/agent-env/bin/python benchmarks/resum_collect.py collect \
  --batch base-fastapi-14349 \
  --output-root benchmarks/results/resum/training_collection_fastapi_14349 \
  --base-url BF16_SERVER_URL \
  --server-config benchmarks/results/resum/training_collection/base/server_config.json

benchmarks/agent-env/bin/python benchmarks/resum_collect.py prepare \
  --batch base-fastapi-14349 \
  --output-root benchmarks/results/resum/training_collection_fastapi_14349 \
  --server-config benchmarks/results/resum/training_collection/base/server_config.json \
  --output benchmarks/results/resum/training_collection_fastapi_14349/base-fastapi-14349/prepared_rollouts.json
```

The `plan` command is read-only. `collect` creates a new manifest and four
isolated run directories; `prepare` validates all four episode captures before
joining exact prompt/completion token IDs and logprobs to grader rewards.
Inspect the resulting group for four seeds, one base checkpoint digest and
server configuration, mixed rewards, and an accepted compaction. The current
`resum_real_train_launch_plan.py` supports the #129 fallback only: update and
test that preflight separately if #61 is chosen for an actual training
diagnostic. Do not bypass its source, provenance, parity, and hardware gates.

## CPU verification

`git apply --check` passed. `pytest -q
benchmarks/patches/test_resum_base_fastapi_14349_fallback_candidate.py
benchmarks/tests/test_resum_collect.py` passed (12 tests). Tests apply the
patch to temporary copies and exercise canonical split membership, four seeds,
isolation, base-policy capture, adapter server rejection, and exact-token
preparation including a mismatched token rejection. No live service, source,
result, or split file was changed, and no GPU rollout was started.
