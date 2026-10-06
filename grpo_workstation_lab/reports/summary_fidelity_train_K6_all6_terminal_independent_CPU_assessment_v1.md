# Six-attempt summary fidelity assessment

Task **#19 rich_4070** is TRAIN under evaluation_contract_v2 and was **development_excluded** under the legacy split. This is a training-source diagnostic, not heldout quality evidence.

## Actual outcomes

All six independently reset fixed seeds completed128 acting calls. Original collector ERROR and failure counts remain for every attempt; CPU rejoins preserve them.

| Attempt | Seed | Public reward | Collector | Calls | Action tokens | Commits / accepted chunks | Runner wall (s) |
|---|---:|---:|---|---:|---:|---:|---:|
| 00 | 2026100310 | 0 | ERROR | 128 | 60,910 | 4 / 8 | 1749.05 |
| 01 | 2026100311 | 0 | ERROR | 128 | 31,269 | 2 / 4 | 926.85 |
| 02 | 2026100312 | 0 | ERROR | 128 | 28,239 | 2 / 4 | 871.13 |
| 03 | 2026100313 | 1 | ERROR | 128 | 39,443 | 2 / 4 | 1139.12 |
| 04 | 2026100314 | 0 | ERROR | 128 | 40,040 | 3 / 6 | 1206.83 |
| 05 | 2026100315 | 0 | ERROR | 128 | 29,471 | 2 / 4 | 957.53 |

Totals: **768 acting calls, 229,372 action tokens, 15 committed summaries, 30 accepted intermediate chunks, 798 actual HTTP requests** including frozen compactor calls. Acting cost: 10,557,531 prompt / 229,372 output / 105,389 reasoning tokens. Compactor cost: 617,939 input / 20,965 output tokens, 622.95s. Summed episode runner wall 6850.51s excludes actor startup and group overhead.

Attempt03(seed2026100313) has actual public result.verification.resolved=True and reward1, despite LimitsExceeded and original collector ERROR. This public task outcome is separate from intermediate summary claims and capture status; it neither erases capture errors nor establishes faithful summaries, density equivalence, or a learning/population benefit.

## Source coverage and factual findings

All six complete raw trajectories pass the shared projection2 source/mapping validation. Every committed indexed source/chunk/hash matches, and every committed summary reaches the next saved actual agent HTTP call. All six CPU recovery receipts rejoin saved HTTP/native/all3PP evidence. Accepted chunk outputs are not counted as committed summaries. These structural checks do not establish actor/learner density equivalence.

Actual source/commit/next-call coverage is verified, but these summaries are not qualified as faithful training signal. Some convert attempted/textually inspected edits into Verified/Completed claims, omit destructive failures/restores, or describe file facts from unexecuted script comments. Other summaries accurately preserve failed checks and open repairs; those successes do not erase the concrete defects.

- Attempt00 commit01: destructive missing-EOF/backtick failures and truncated source were presented with completion/verification framing.
- Attempt01 commit02: logging verification exceeded textual checks; missing-EOF writes/restores and unverified runtime behavior remained.
- Attempt02 commit01: claimed current file state was drawn from unexecuted script comments.
- Later summaries also retain real failed test suites, repair obligations, or correctly distinguish import success from a failed runtime call. No automatic semantic pass is assigned.

All15 summary texts were inspected. Manual comparisons cover targeted claims and source-visible failures; exhaustive entailment of every statement is not claimed. No causal attribution of task failures is made from these six attempts.

Actual observation template clips command stdout of10000+ characters to first5000 and last5000, with an elided-character count. Source exactness covers this actor-visible content; omitted stdout remains outside the evidence.

## Admission

Semantic fidelity, canonical matched-policy qualification, density equivalence, optimizer admission, and learning-gain claims remain **false/unqualified**. The genuine postcompaction all-action factory25 learner gate is still pending. No policy/controller/trajectory, GPU, HTTP, Docker, service, or lease changes were made by this assessment. Existing checks/reviews were reused; no new tests were run.

The immutable attempt04 terminal receipt has a null exit_status lookup; this report reads the actual result.exit.exit_status=LimitsExceeded without modifying that receipt.

Full scalar facts, hashes, all15 chronology records, six raw projection receipts, six capture recoveries, and manual source receipts: [JSON assessment](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/summary_fidelity_train_K6_all6_terminal_independent_CPU_assessment_v1.json).
