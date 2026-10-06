# Inactive first real train diagnostic

After the frozen 16-rollout BF16 base campaign is complete, stop and disable
`gemma-swe-resum-base-rollouts.service`. Its `Restart=on-failure` setting makes
disabling important before changing the trainer source. Verify the campaign's
prepared JSON and controller manifest before applying the staged one-task,
skip-zero-advantage, parity-coverage, and post-update HF capture patches in
that order. The planner pins the resulting
trainer SHA256; it does not apply patches or launch a process.

If none of the four original task groups has both mixed rewards and an
exercised compaction, use the predeclared #129 `rich_4079` fallback. Complete
the isolated `base-rich-4079` BF16 collection using the collector extension
patch, and use its canonical prepared JSON. The fallback trainer stack is
one-task, skip-zero-advantage, `resum_train_step_rich_4079_stacked_candidate`,
parity-coverage, then post-update HF capture. The collector extension patch is
separate. The planner pins both resulting source hashes and the two extension
patch hashes. It checks all 16 original jobs first, then checks the fallback
manifest, its four #129 seed jobs and grader outcomes, original BF16 serving
config, and a distinct mixed-reward group with compaction. Do not rerun the
original controller after applying either extension patch.

Choose one complete four-rollout, mixed-reward task group from the base batch
that includes a real ReSum compaction. Save those four original JSON records
unchanged as a **new** diagnostic input file, then create a fresh output parent.
Run the preflight from the repository root:

```sh
uv run --no-project --python benchmarks/.venv/bin/python python benchmarks/patches/resum_real_train_launch_plan.py \
  --rollouts /absolute/path/to/four-real-rollouts.json \
  --output /absolute/path/to/new-output-parent/one-task-diagnostic
```

For the fallback only:

```sh
uv run --no-project --python benchmarks/.venv/bin/python python benchmarks/patches/resum_real_train_launch_plan.py \
  --fallback-rich-4079 \
  --rollouts /home/kd/Desktop/proj/gemma_swe/benchmarks/results/resum/training_collection_rich_4079/base-rich-4079/prepared_rollouts.json \
  --output /absolute/path/to/new-output-parent/rich-4079-diagnostic
```

The script reads the campaign completion and frozen provenance, validates the
input through `resum_training.load_rollouts`, hashes the actual BF16 base,
checks trainer/patch/helper hashes (including `resum_adapter_parity.py`), host availability, and physical GPUs
0,1,5. It requires the selected GPUs to have no compute process, including a
BF16 serving process. It prints a `systemd-run --user` command with a 224 GiB
memory cap, no swap, 24-hour runtime limit, and three 5090 ranks. Review and
run that command separately. The command includes `--capture-post-update-hf`
and writes `hf_post_update_capture.json` with the diagnostic adapter. Its new adapter is diagnostic only; discard it
and restart any full four-task update from the BF16 base.

The prior v3 synthetic 32k probe showed optimizer/export feasibility under a
224 GiB cap. It did not test real rollout parity, every segment length or
schedule, or wall time. This diagnostic still gates on old-logprob parity,
finite loss and gradients, and per-segment host/GPU headroom in the trainer.
