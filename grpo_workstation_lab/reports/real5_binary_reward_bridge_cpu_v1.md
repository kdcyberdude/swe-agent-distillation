# Real task #5 primary Boolean reward bridge: CPU result

**Scope:** read-only join for an already complete `group_real5_v1.json`. No GPU, Docker, service, runner, grader, optimizer, or shared configuration was changed. No completed real #5 group receipt exists under `experiments/` yet (`rg --files grpo_workstation_lab/experiments | rg 'group_real5_v1.json$'` returned no rows), so this is a CPU fixture result, not a real reward outcome or training admission.

## Files and fixed inputs

| File | SHA256 |
| --- | --- |
| `adapters/real5_binary_reward_bridge_v1.py` | `50001aa7f4e4ef520eb29433824e3725e74e3fecf0941350f4e6d33ed52f2263` |
| `tests/test_real5_binary_reward_bridge_v1.py` | `1aff7083c8094893504c6e6d28cebe5c04efee0d1a5f6ab116f335f1f5bf05f2` |
| `adapters/binary_group_reward_v1.py` | `4151d8d735bb72cb683c25b90e678651a6a006f4970fdd879ed28cb6c9ca6743` |
| `adapters/prepare_qat_rollouts.py` | `d8a01f36349e12bd0c87da017f08f1e6ee72f2c846e20a545cdbfe0c09087a16` |
| `adapters/group_rollout_real5_v1.py` | `5bc8f6987e99b8b5d70d0560aa0948cc46fe4e67c5e07fe5d967493007124f1a` |
| `configs/next_group_selection.json` | `d59c19f223d2b708d3889f2c2cf019787f2ccf93db34c960c9fa36cc80cc8e5b` |

The bridge reuses `group_rollout.validate_episode` to recheck each actual runner result and exact call/response capture. It reuses `prepare_qat_rollouts.segments_from_capture` for original-context action masks, behavior log probabilities, and compaction chronology. It passes counted action-mask tokens to `binary_group_reward_v1.score_group`. That helper strictly accepts the runner's completed `verification.resolved` Boolean: 1 for verified resolution, 0 for adjudicated task failure, and no score for an incomplete or infrastructure-ambiguous result. Rewards are population-normalized within exactly six attempts. Every original action segment gets its trajectory's advantage, and its weight is its action count divided by six times that trajectory's total action count. The output hashes the receipt and source files plus each exact training segment; no raw token arrays or verifier patches are emitted. If rewards tie, `update_allowed=false` and `next_action=skip_optimizer_scheduler_policy_version`.

The bridge checks the predeclared #5 task, exact six seeds/order, no retry, complete group and attempts, canonical runner command, per-attempt service and Docker cleanup receipts, immutable service binding, matching captured runner receipt, current selection and server config hashes, and one common task/snapshot/policy/checkpoint/grader tuple through `score_group`. It is read-only: `python grpo_workstation_lab/adapters/real5_binary_reward_bridge_v1.py --group /absolute/path/to/group_real5_v1.json` prints JSON and does not launch or update anything. The CLI command is **prospective**, since no qualifying group receipt exists.

## Verification

`/home/kd/anaconda3/bin/python -m pytest -q grpo_workstation_lab/tests/test_real5_binary_reward_bridge_v1.py grpo_workstation_lab/tests/test_binary_group_reward_v1.py grpo_workstation_lab/tests/test_group_rollout_real5_v1.py grpo_workstation_lab/tests/test_prepare_qat_rollouts.py` → **30 passed in 4.02 s**. `/home/kd/anaconda3/bin/python -m py_compile` on the new adapter and test passed. New fixtures exercise a mixed 2/6 success group, exact 1:2 segment action weighting within one episode, tied six-failure skip, missing/reordered attempts, checkpoint drift, ambiguous verifier failure, changed or nonfinite captured scores, and cleanup/service drift. The test substitutes only the expensive `validate_episode` runner recheck; it exercises the real `segments_from_capture` parser and real binary reward helper.

## Remaining gates

- The group controller has not produced a real #5 K=6 receipt. The bridge cannot prove historical controller source bytes, resident loaded weight bytes, actual clean resets, or live worker identity merely from recorded strings. Those need the separately reviewed live witnesses and independent outcome audit.
- The current `prepare_qat_rollouts.collect` expects the older `group.json` schema, so the new `group_real5_v1.json` still needs a distinct versioned prepared-rollout writer or adapter and a hash-exact comparison to these `segment_receipts` before learner use. This bridge does **not** change that historical preparer.
- `qat_full_update.py` does not consume this bridge result. It currently computes reward/advantages from a separate prepared-rollout file and performs a zero-variance check there. The actual no-step behavior, segment denominators, checkpoint/resume, and primary reward equality must be independently tested against a real group before any optimizer admission.
- The first group is deliberately capped at 30,720 input + 2,048 output tokens per call. It does not qualify the 32,768 input + 32,768 output requirement. The optional partial-test reward was neither imported nor used.
