# Staged #129 top_k=0 real train diagnostic

The fresh BF16 batch is `benchmarks/results/resum/training_collection_rich_4079_topk0_v1/base-rich-4079`. The older `training_collection_rich_4079/base-rich-4079` batch used the model's top_k=64 setting and is excluded by the planner's fixed input directory and server evidence checks. This plan does not launch a process.

Wait for all four seed results (42–45) to report `status: complete` with a Boolean held-out grader outcome, and for the fresh batch's `prepared_rollouts.json` to exist. The planner regenerates the prepared records from each exact captured request/response/logprob and compares them with that file. It also requires mixed rewards and at least one accepted ReSum compaction. A homogeneous or uncompacted batch remains ineligible.

The read-only preflight command is:

```sh
uv run --no-project --python benchmarks/.venv/bin/python -- \
  benchmarks/patches/resum_real_train_topk0_129_plan.py \
  --output /home/kd/Desktop/proj/gemma_swe/benchmarks/results/resum/train_step_topk0_129_diag_v1
```

It pins the current trainer SHA256 `09a7985c4034309116c53cead0fef7378fa3d4500ba41422133e5d4bf7de4fb7`, collection sources, split, BF16 checkpoint, server configuration and launch provenance. It checks the startup log's effective `top_k: 0` and the four seed snapshots. The existing one-task guard checks the production rollout loader, original BF16 checkpoint, mixed rewards, compaction, 32768-token segment bound, host memory, and idle physical 5090 GPUs 0, 1 and 5. The printed `systemd-run` command uses rank 32, three ranks, 224 GiB memory cap, no swap, a 24-hour cap, and post-update HF capture. Its output basename is reserved for this fresh batch and must not already exist.

Review the printed command before any separate launch decision. The adapter and HF capture are diagnostic artifacts only. The current fresh batch is incomplete: seed 42 and 43 results were still running, 44 and 45 results were absent, and `prepared_rollouts.json` was absent when this plan was staged.
