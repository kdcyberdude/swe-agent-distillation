# Real #5 binary learner handoff v1: CPU implementation report

## Scope and observed result

`adapters/real5_binary_learner_handoff_v1.py` is a read-only CPU adapter for a future completed `group_real5_v1.json`. It invokes the existing public binary bridge, checks every source hash before and after recapturing original pre-action agent segments, and copies those exact `input_ids`, `action_mask`, `old_logprobs`, and `resum_segment_index` values into `resum_training.Rollout` schema. Each segment's canonical hash and action count must match the bridge receipt. It checks that the learner's six-reward population normalization gives the same advantage as the binary bridge, and that every segment has that episode advantage with per-action denominator `6 * original_episode_action_count`.

The optional `--output-dir` creates a fresh `prepared_rollouts.json` plus `prepared_rollouts_provenance.json` with no overwrite. **The proof always has `learner_compatible=false`, `optimizer_admission=false`, and optimizer/scheduler/policy-version step flags false.** The existing `qat_full_update.verify_preparation` therefore refuses it. Equal six rewards retain a zero-variance baseline and cannot advance state. No live group exists, so this adapter has not run on actual task outcomes.

The saved model SHA is checked against `inventory/model_safetensors.sha256`, which the parent previously rehashed. This dry run does not itself rehash the 23-GB model or prove resident effective weights. It does not import or use `graded_verifier_reward_v0.py`.

## Schema and exact blocker

`prepare_qat_rollouts.segments_from_capture` already emits the learner's original pre-action segment fields. `qat_full_update.validate_rollouts` accepts exactly six QAT rollouts, one task, and bounds every segment to **8,192 tokens** and the group to 256 segments. The selected #5 actor allows up to 30,720 input plus 2,048 output tokens; a valid capture can exceed the learner's current 8,192-token bound. The handoff records the longest length and marks `learner_short_context_shape_ok=false`, preserving all tokens. It does not segment or truncate a call. `qat_full_update.episode_segment_loss` uses `compaction_action_count=rollout.action_count` and `compaction_count=6`, so its current denominator matches the requested equal-original-episode mean over action tokens; this is source arithmetic, not a passed real update.

Minimal later integration: independently qualify resident serving identity, raw selected-score learner parity, original-context natural backward and memory at the captured lengths; then version a learner whose length and provenance admission checks match the real capture and permit `learner_compatible=true` only after those gates. A valid mixed-reward #5 group and separate optimizer/resume/evaluation evidence are still needed. Do not set the current dry-run proof flag to true as a shortcut.

## Reproduction evidence

- Command: `timeout 90s /home/kd/anaconda3/bin/python -m pytest -q grpo_workstation_lab/tests/test_real5_binary_learner_handoff_v1.py`
- Result: `14 passed in 0.11s` (six new handoff cases plus eight imported binary-bridge fixture cases). Tests cover original token arrays and compaction index, binary rewards and learner advantages, no-update proof rejection by existing updater, zero variance, source mutation, over-8,192 preservation, and saved model-digest mismatch.
- New implementation SHA256: `d59955bd253409eb7bb6eab19170718cdc82c477a55413759d3fc61e98fe507f`
- New test SHA256: `320a3de564cdf1730ca676c4c7593b685d5e417ffaf87394a05ec61e4443f6d3`
- Inspected source SHA256: binary bridge `50001aa7f4e4ef520eb29433824e3725e74e3fecf0941350f4e6d33ed52f2263`, capture preparer `d8a01f36349e12bd0c87da017f08f1e6ee72f2c846e20a545cdbfe0c09087a16`, current QAT updater `6c112634f99ad43850d48bd6156d6db87d99e20d0bd4baad060c3cbb3abf9bdc`.

No GPU, Docker, systemd, learner update, policy version change, or experiment queue mutation occurred in this implementation task.
