# Unapplied #61 real-train planner extension

`resum_real_train_launch_plan_fastapi_14349_candidate.patch` extends only
`benchmarks/patches/resum_real_train_launch_plan.py`. It is separate from the
unapplied #61 collector/trainer source patch
`resum_base_fastapi_14349_fallback_candidate.patch`. Neither patch has been
applied to its target.

The `--fallback-fastapi-14349` path prints a command only after the original
16-job controller is complete and its service is stopped and disabled; all 16
prepared records exist and no original task has both mixed rewards and an
accepted compaction; the isolated #129 collection has four matching graded
seeds and homogeneous rewards; and #61 is canonical task 61, distinct from
training smoke and validation. It then requires #61's canonical four graded
seeds 42–45, matching prepared records, mixed rewards, and an accepted
compaction. The manifest must match the frozen BF16 checkpoint, normalized
server config, split digest, and the exact collector/trainer hashes resulting
from the separate #61 source patch. Existing #129 and original paths retain
their prior gates. Host and free physical 5090 checks still run before the
bounded rank-32 `systemd-run` command is printed; the planner never runs it.

After the #61 source patch and this planner patch are reviewed and applied,
the intended read-only preflight is:

```sh
uv run --no-project --python benchmarks/.venv/bin/python python benchmarks/patches/resum_real_train_launch_plan.py \
  --fallback-fastapi-14349 \
  --rollouts /home/kd/Desktop/proj/gemma_swe/benchmarks/results/resum/training_collection_fastapi_14349/base-fastapi-14349/prepared_rollouts.json \
  --output /absolute/path/to/new-output-parent/fastapi-14349-diagnostic
```

The #61 reward mix and compaction have not been observed yet. This candidate
does not authorize collection or training. Its CPU tests apply both patches
only to temporary copies, then check hashes, sequence gates, provenance,
compaction, and the bounded printed command.
