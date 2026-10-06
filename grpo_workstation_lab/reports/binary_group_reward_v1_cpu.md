# Primary binary group reward: CPU implementation

## Scope and measured result

`adapters/binary_group_reward_v1.py` implements the primary ReSum trajectory reward from the existing runner's `verification.resolved`: verified resolution = 1; completed task failure = 0. It accepts only `status=complete`, an actual Boolean grade, grader identity, and a consistent verifier outcome. The runner's `agent_patch_apply` failure and pytest exit 1 are task failures; `test_patch_apply`, non-1 pytest failure, missing grade, and incomplete episodes raise `ValueError` rather than becoming zero. The optional `adapters/graded_verifier_reward_v0.py` was inspected and is not imported, called, or changed. Its partial-test reward remains a separate experiment.

`score_group` requires six unique `rollout_id` values and one task instance, snapshot HEAD, policy version, policy checkpoint, and grader identity. It computes the population mean and standard deviation of the six binary episode rewards, returning one advantage per episode. Each segment repeats that episode's advantage and receives weight `segment_action_count / (6 * episode_action_count)`. Thus each episode's segment weights sum to 1/6. A tied all-fail or all-success group records `zero_variance=true`, all advantages zero, and `update_allowed=false`.

Measured CPU command:

```text
/home/kd/anaconda3/bin/python -m pytest -q grpo_workstation_lab/tests/test_binary_group_reward_v1.py grpo_workstation_lab/tests/test_graded_verifier_reward_v0.py
11 passed in 0.02s
```

Seven new tests exercise mixed population normalization, both zero-variance outcomes, missing and duplicate attempt IDs, incomplete and infrastructure grades, patch-apply task failure, segment weighting, and task/snapshot/policy/checkpoint/grader drift. The four optional-reward tests also pass. The primary helper source SHA256 is `4151d8d735bb72cb683c25b90e678651a6a006f4970fdd879ed28cb6c9ca6743`; test SHA256 is `efe171c88a771da0fc13af9f01a0e83ad5cb0587691c87a65363bbf7d070b143`. The unchanged optional adapter SHA256 is `1fc60f52df419fb2a84663c885104550221ff04e8227e645767110a294c282c8`.

## Integration limits and next selection

This CPU helper has no GPU, Docker, learner, optimizer, scheduler, or checkpoint side effects. Six distinct IDs and equal identity fields are necessary checks, not proof of independent resets or equivalent task states. Its `action_count` inputs must be derived from validated original action masks; the helper does not verify token capture, compaction, effective policy identity, or serving/learner log-probability parity. It does not attest that the actual QAT learner uses these weights, skips optimizer and scheduler on zero variance, or preserves the fixed model, rank 32, and 32,768-input plus 32,768-output gates. Those require separate integration and independent checks before a real update.

The predeclared task rule remains `configs/next_group_selection.json`: collect a fresh six-attempt train #5 (`fastapi_14301`) group from one policy and equivalent resets, and only if all six rewards/provenance checks pass with exactly zero variance, collect the fresh six-attempt train #6 (`rich_3882`) fallback. No task was launched by this CPU implementation.
