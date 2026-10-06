# Incremental-compaction rollout preparation

Implemented 2026-09-28 in `adapters/prepare_qat_rollouts.py`. This work was
CPU-only. It reads the new default-off exact-context trace described in
`reports/incremental_compaction.md`; it did not launch a model, GPU, Docker
container, or verifier.

The converter now handles `summary_chunk` and `summary_chunk_rejected` records
alongside the existing single-summary and no-summary traces. It requires the
frozen-base summary policy, model and checkpoint identity; exact token-ID list
and reported input count; ≤32,768 input, ≤32,768 requested output, and ≤65,536
combined tokens per summary request. It checks the saved prompt contains the
exact original task, prior accepted summary, source digest, ordered chunk
header and text, and that a retry carries the fixed retry instruction.
Accepted chunks must have contiguous indices and character
offsets; a rejected attempt can be retried only for the identical chunk.
Every accepted/rejected request must match its ordered event, including input
and output usage and duration. A sequence advances the compaction interval
only after a final `mode=incremental` commit whose source hash, complete
character coverage, chunk count, aggregate usage, duration, and summary match
the accepted chunks. The reconstructed source JSON must contain every
original message index in order, and each message must match the corresponding
entry in the archived `trajectory.json`. That trajectory is now included in
the preparation source hashes. Missing/reordered/truncated chunks, a failed
retry, absent final commit, mixed compactor identity, and extra events fail
closed.

After independent review, the converter additionally enforces source cursor
continuity from message index 2 across every incremental compaction, and
requires the next actor request to contain exactly the archived original
system/task messages and committed summary copy, with `full_message_count`
equal to the committed source end. A commit without a subsequent actor call
is rejected. This closes injected original-task/previous-summary prompt,
omitted source slice, and stale post-compaction summary cases found in
`reports/qat_compaction_converter_review.md`.
The independent rereview found that a legacy summary event could still be
mixed into an incremental trace. Pure incremental traces now reject every
`summary` or `summary_rejected` request; pure legacy and no-summary traces
retain separate `legacy` and `none` provenance labels. A regression recreates
the appended legacy request/commit and verifies rejection.

For training segments, only original agent completion IDs receive true action
masks and old selected-token log probabilities. Prompt tokens—including tool
outputs and all copied summary text—stay masked. The segment index increments
once per committed compaction, regardless of its chunk or retry count. The
provenance output records per-rollout source/summary hashes, source bounds,
chunk and retry counts, aggregate token usage, and time. The existing updater
continues to divide segment loss by the original episode's total action-token
count and K=6; adding chunks does not grant an episode extra weight.

CPU evidence:

```text
benchmarks/.venv/bin/python grpo_workstation_lab/tests/test_prepare_qat_rollouts.py
Ran 5 tests — OK
benchmarks/.venv/bin/python -m py_compile grpo_workstation_lab/adapters/prepare_qat_rollouts.py
exit 0
/usr/bin/python3 grpo_workstation_lab/adapters/prepare_qat_rollouts.py \
  --group-dir grpo_workstation_lab/experiments/R0SMOKE/group \
  --source-sha256 1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20 \
  --check-only
{"rollouts": 6, "rewards": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "informative_update": false, "written": false}
```

The synthetic test starts with a single 32,768-input plus 32,768-output
agent call, then sends a >33,000-character assistant/tool interaction through
two ordered summary chunks with one rejected retry and a final commit before
the next action. It verifies masks, a single compaction increment, token/cost
accounting, and refusal of changed offsets/hashes, missing retries or commits,
changed trajectory tool output, mixed summary policy, token-count mismatch,
an oversized actor call, injected compactor prompt, stale next-actor summary,
skipped source cursor, dangling commit, and a mixed legacy summary/commit.
The previous single-summary/no-summary test still
passes. R0SMOKE is a real no-summary regression check; its original group and
prepared artifacts were not modified.

**Remaining semantic-fidelity gap:** byte-complete transport into the frozen
summary prompt does not prove the model retained failed commands, edits, test
state, or unresolved work in its short summary. Nor does a saved token-ID list
alone independently prove the server's tokenizer produced those IDs from the
saved prompt. The accepted event's summary is not independently linked to
the raw compactor response body, finish reason, and usage object. A live
source-versus-summary audit, exact-token server round-trip, and response-body
capture are required before using a compacted trajectory as a strict
qualified learning example. This converter continues to mark learner
compatibility false until the separate QAT policy parity and serving identity
gates pass.

The historical R0SMOKE preparation proof hashes the converter's **old** source.
The new source will therefore fail that proof's strict code-hash check. The
historical files remain intact; any new preparation should use a new
experiment ID and its own immutable proof.
