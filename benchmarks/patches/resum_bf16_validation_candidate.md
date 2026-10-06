# BF16 heldout validation candidate

This is an inactive, CPU-only plan/audit helper. It never starts serving or
episodes and does not edit the frozen training or collection sources. The
candidate is in `resum_bf16_validation_candidate.py`.

## Design

- Use all 12 reserved `validation` tasks from `resum_task_splits.json`, each
  with seeds 46 and 47. Both arms receive the same task/seed, for 24 pairs
  and 48 episodes. Task numbers are verified against the one-based canonical
  `task_ids.json` index. No validation episode enters training input.
- Serve the same `gemma-4-31b-it` BF16 checkpoint in both arms at an actual
  `--max-model-len 32768`. Base serving has no LoRA; adapter serving loads the
  exported rank-32, alpha-64 adapter. The helper checks BF16 shard bytes,
  adapter tensor identity and file checksum, vLLM version, and common serving
  argv. Keep identical GPUs and concurrency where practical, and record
  any hardware differences when discussing time or cost.
- Both arms use the frozen `run_one.py` mini-SWE summary path: context 32768,
  output 8192, temperature 1, top-p 1, 60 steps, 300-second tool timeout,
  default compaction threshold 24576, summary cap 2048. The adapter's summary
  calls explicitly use the frozen base alias. Exact call capture and context
  request files provide provenance. The grader is the existing `run_one.py`
  grader; the audit requires one grader version/image across all episodes.
- The plan records source, split, task-index, server-config, base-checkpoint,
  and adapter hashes. Save plan output to a new immutable manifest under a
  new results directory before running any commands. Never point the plan
  at existing training collection results.
- Audit returns paired resolution counts and an absolute rate difference only
  when all 48 completed episodes pass provenance checks. Each task/seed pair
  includes both arms' accepted summary counts, agent prompt/completion tokens,
  separate summary input/output tokens, and episode wall seconds. It also
  groups pairs by whether both arms, neither arm, or only one arm compacted,
  listing the canonical task numbers and instance IDs in each group. These
  are descriptive results; 24 pairs do not establish a quality gain.

## Review and launch handoff

After the trained adapter is exported, review the exact checkpoint and
training state, choose two separately served BF16 server configs, and call
`plan --help` for the required paths, URLs, and digests. The plan prints an
`argv` list per episode. Save the JSON, review those commands and both live
server identities, then schedule them externally with isolated output dirs.
There is no retry or force flag in this candidate; preserve any partial
attempt and decide explicitly how to rerun it. Run `audit <manifest.json>`
only after both arms finish. The emitted audit JSON is an input to the
primary scientific assessment, not that assessment itself.

The plan deliberately waits for a real exported adapter and server configs.
It cannot be executed meaningfully against a synthetic probe adapter or an
untrained placeholder.
