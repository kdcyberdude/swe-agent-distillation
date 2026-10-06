# Unapplied #129 BF16 base-policy extension

Patch: `resum_base_rich_4079_extension_candidate.patch`

Patch SHA256: `df1fe56c2721fb5253988e5ce9697839ba32d72cf76d8ce2be6acd0e77bd0e73`

**Stacked route:** The standalone patch conflicts with
`resum_train_step_one_task_diagnostic_candidate.patch` at the trainer allowlist.
For the intended diagnostic + zero-advantage sequence, apply these four patches
in this exact order instead:

1. `resum_train_step_one_task_diagnostic_candidate.patch`
2. `resum_train_step_skip_zero_advantage_candidate.patch`
3. `resum_base_rich_4079_collect_candidate.patch` (SHA256 `74e94631e656018e683a38da602ae0c6befe3df69bf8d6e54451d60f6503a7e5`)
4. `resum_train_step_rich_4079_stacked_candidate.patch` (SHA256 `82b7e78267cd8661700d209cdf2e9f93ee61dafea0d3503241ad8613984f8014`)

The collector patch is isolated, so it may be reviewed separately. The stacked
trainer patch is based on the trainer after the first two patches. This order
was applied without fuzz or rejects to a clean temporary copy, compiled, and
checked with `test_resum_rich_4079_stacked_candidate.py`. Do not apply the
standalone patch on top of this stack; that would duplicate the #129 changes.

Source SHA256 before application:

- `benchmarks/resum_collect.py`: `5ca18384e46b51264ddb8a7afee253fb940b80033658642add3799b0df04ba7d`
- `benchmarks/resum_training.py`: `b19f10d4da1818cac906b89b5da9df3cac9cc8c5e77c07762f7f85a7179b05bd`

This patch is **review-only**. Apply it only after the ongoing 16-rollout BF16
base campaign has completed and its prepared output and frozen manifests have
been verified. It changes the collector and trainer source hashes that the
running campaign has frozen. Do not rerun the old controller against its frozen
manifest after applying it. The patch does not touch the QAT service, split
file, existing collection manifest, or any rollout data.

The new collector batch name is `base-rich-4079`. It selects only #129
`rich_4079` from the existing training split, with seeds 42–45. Its run
directories and manifest live under a distinct batch directory. The actual
policy version remains `base`; the server must serve the unadapted BF16
checkpoint, and all existing exact-capture, grader, seed, checkpoint, and
server-config checks still run. The `base` and `update-1` task selections and
their command settings are unchanged.

Use a new output root and prepared JSON path when collection is authorized:

After the original controller exits, disable its user service before applying
the collector patch. Start a fresh unadapted BF16 server on GPUs 0,1,5 with the
same `resum_base_campaign.server_command()` profile. Preserve that new server's
startup log and full timestamped configuration under the isolated fallback
batch. Before passing the original normalized `base/server_config.json` to the
collector, compare it with the new server configuration after removing only
`started_at`; they must match exactly. The old controller cannot be relaunched
after its frozen source hash changes, and an old configuration file alone does
not prove the new server used the same profile.

```sh
benchmarks/agent-env/bin/python benchmarks/resum_collect.py plan \
  --batch base-rich-4079 \
  --output-root benchmarks/results/resum/training_collection_rich_4079 \
  --server-config PATH_TO_EXISTING_BF16_SERVER_CONFIG

benchmarks/agent-env/bin/python benchmarks/resum_collect.py collect \
  --batch base-rich-4079 \
  --output-root benchmarks/results/resum/training_collection_rich_4079 \
  --base-url BF16_SERVER_URL \
  --server-config PATH_TO_EXISTING_BF16_SERVER_CONFIG

benchmarks/agent-env/bin/python benchmarks/resum_collect.py prepare \
  --batch base-rich-4079 \
  --output-root benchmarks/results/resum/training_collection_rich_4079 \
  --server-config PATH_TO_EXISTING_BF16_SERVER_CONFIG \
  --output benchmarks/results/resum/training_collection_rich_4079/base-rich-4079/prepared_rollouts.json
```

`train-step` still requires exactly four task groups with four rollouts each.
Its allowlist adds only #129 from the predeclared training split. A future
training input must combine this new four-rollout group with three existing
base-policy groups, preserving one BF16 checkpoint digest and policy version.
The patch does not choose or merge those groups, run training, or infer a
learning outcome. A homogeneous reward group contributes zero advantage, and
the update still requires at least one mixed-reward group.

CPU checks: `git apply --check` and
`pytest -q benchmarks/patches/test_resum_base_rich_4079_extension_candidate.py benchmarks/tests/test_resum_collect.py`
passed (12 tests). The candidate tests copy the exact source to a temporary
directory, apply the patch there, and exercise split membership, distinct
paths, BF16 server gating, exact capture rejection, and preparation policy
version. No GPU work or live collection was run.
