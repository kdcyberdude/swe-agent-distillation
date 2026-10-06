# Trusted R0SMOKE rollout preparation

Observed 2026-09-28. The CPU-only converter is
`grpo_workstation_lab/adapters/prepare_qat_rollouts.py`. It reads the original
`experiments/R0SMOKE/group/group.json` **without changing it** and requires
the separately saved `readjudication.json` to be complete and bound to the
original group's SHA256. The original group is `incomplete` because its old
validator compared the prepared snapshot HEAD to the upstream base commit;
the re-adjudication compares it to the archived prepared snapshot HEAD.

The converter re-runs `group_rollout.validate_episode` for each of six
distinct, sequentially seeded attempt directories. It checks the frozen
train split, canonical task number #104 `rich_3067`, snapshot bytes and HEAD,
actual 23 GB local QAT safetensors digest, archived server configuration and
`/models` response, identical policy and grader identities, exact prompt and
response token IDs, selected log probabilities, and sampler `top_k=0`.
`result.json`'s `verification.resolved` is the sole reward source. It never
reads or emits reference/test patches. Each segment contains the original
pre-action prompt followed by its completion; only the completion receives a
true action mask. Accepted frozen summaries increment the segment interval;
rejected summaries do not. The original context request and call files remain
in place and their hashes are bound in provenance.

Command executed:

```bash
/usr/bin/python3 grpo_workstation_lab/adapters/prepare_qat_rollouts.py \
  --group-dir grpo_workstation_lab/experiments/R0SMOKE/group \
  --source-sha256 1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20
```

It wrote `group/prepared_rollouts.json` and
`group/prepared_rollouts_provenance.json` using temporary files and atomic
renames. Provenance hashes 57 source files, includes the converter source,
source model, split, grader, policy checkpoint, objective proposal, and the
output JSON SHA256. It marks `learner_compatible=false`: the archived server
argv, load log, and `/models` response establish the serving configuration
and root path, but cannot cryptographically attest the bytes loaded by vLLM.
Learner/server raw log-prob parity remains mandatory.

The six derived grader-resolved rewards are `[0, 0, 0, 0, 0, 0]`; each attempt
has two captured agent segments. This is a valid **evaluation/interface**
record, with zero reward variance, and cannot give an informative GRPO update.
`qat_full_update.py` now requires the adjacent provenance file, recomputes
every source and output hash immediately before loading, and refuses this
record. An explicit admission check returned:
`Preparation is an evaluation record only; learner/server source identity gate remains`.
When that gate is later resolved, the independent zero-variance check still
refuses an informative update. A detached JSON file cannot bypass either gate.

CPU test command `/usr/bin/python3 grpo_workstation_lab/tests/test_prepare_qat_rollouts.py`
passed. It checks completion-only masking, accepted versus rejected summary
indexing, prompt mismatch rejection, and incomplete chronology rejection.
`benchmarks/.venv/bin/python -m py_compile` passed for both converter and
updater. No Docker, GPU, verifier rerun, or package install was used.

Limitations: this smoke used at most two agent steps and a 1,024-token output
cap. It does not establish model/server raw-probability semantics, long-context
behavior, compaction correctness under actual summary events, update/resume,
or safe remediation. The reward is only `grader resolved`, as specified by the
frozen evaluation contract.
