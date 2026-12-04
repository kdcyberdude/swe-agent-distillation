# What wins from here (2026-11-27)

Deadline: 2026-12-02 23:59 UTC. Our Kaggle account has **no submissions yet**.
Sources: our runs in `/alex/gemma_swe_artifacts/external_eval_runs` and
`/alex/gemma_swe_artifacts/opd`, and the forum/notebook survey in
`benchmarks/official_adk/kaggle_insights.md` (packager worktree).

## 1. The real target

| | Leaderboard |
|---|---|
| Best public score, any model | 0.24 = 14 of 58 tasks. Every such entry is 31B on one public recipe. |
| The same recipe re-run 10 times | averages 10 of 58 (0.17). 0.24 is a lucky draw; one draw varies by about ±1.5 tasks. |
| A 0.29 that once existed | removed by the hosts as a metric bug. |
| Best public E4B | 0.05–0.08 (3–5 of 58), from several teams. |

Nobody among 6,738 teams has 30%, with any model. The small-model prize ($10,000)
goes to the best E2B/E4B entry among a team's two finals. For E4B, winning means
about **0.10–0.12**, not 0.30.

## 2. Where base E4B stands (our measurements)

Official ADK harness, no adapter, 138 local tasks (85 train + 53 external):

- One attempt solves **10–13%**. It uses about 12 model calls and 75 seconds.
- 210 external attempts split as: solved 10%, right file but wrong fix 48%,
  wrong file 27%, no source edit 15%.
- Four attempts per task (two prompts × two settings) with a perfect picker:
  19% external, 27% train. About three quarters of tasks are never solved in
  four tries. Picking by file agreement between attempts gains only 2.7 points.

E4B does not run out of budget. It submits a wrong fix quickly and confidently.
That is missing understanding of the code, not missing agent habits.

## 3. Why the training failed

All five runs made the student worse than its starting point:

| Run | Method | Result |
|---|---|---|
| r8, r9, r10 | on-policy teacher scoring | r10: 11/49 → 0/28 on the same tasks |
| r11 | SFT on teacher solves, large steps | garbage output after one update |
| r12 | gentle SFT on teacher solves | 6/29 → 9/32 → 3/32 → 1/32, while loss fell 0.66 → 0.50 |

Three other teams report the same for 31B→E4B distillation: the adapter explores
like the teacher, hits the call cap and lands no patch.

The cause is structural. The teacher's actions rest on understanding the student
does not have. A LoRA trained on about 100 teacher episodes copies the visible
habit (read and explore more) and not the knowledge behind it, so the student
loses the one thing it did well: committing an edit. Loss falls because the
habit is easy to copy.

Published successes with this kind of training used 5,000–50,000 verified
trajectories and thousands of GPU-hours on 14–32B models. We are 10–50 times
short on data and five days from the deadline.

## 4. The training method that fits this problem

Train on the student's **own graded passes**, not on the teacher:

1. Run base E4B several times on each task of the 2,471-task pool.
2. Keep only attempts the grader passes (shortest per task).
3. Fine-tune on those, re-measure on held-out tasks, repeat.

Why this one: the reward is the real pass/fail and not a teacher's opinion; the
targets are things the student can already do; and it turns "solves it in one of
four tries" into "solves it on the first try". Its ceiling is the best-of-four
number above (about 20–27% locally). One round needs about 10,000 attempts,
roughly 6–8 hours on both GPUs.

This is a side bet. It ships only if the adapter beats base by more than 3 tasks
over paired repeated runs on held-out tasks. It must not delay a submission.

## 5. Plan

1. **Submit base E4B with no adapter now.** Turnaround is 20–40 hours with one
   pending submission at a time, so at most three scored submissions remain. The
   first one also proves our packaging on the real scorer.
2. **Budgets:** 4-minute task cap, 40 tool calls, 80 turns, 240 s command timeout.
   Worst case is 10.2 hours. A run over 12 hours scores nothing at all.
3. **Use both final selections for E4B.** Two independent draws, the better one
   counts. Worth about one task for no effort.
4. **GPUs run paired repeat evaluations** (15 minutes per 138 tasks) of small,
   safe changes:
   - never finish without a source edit (15% of attempts);
   - a second attempt inside the same 4-minute cap when the first leaves no patch
     or fails its own check, with file agreement as the picker;
   - Pi prompt versus the c136 prompt.
   A change ships only if it wins by more than 3 tasks over at least four paired
   repeats and fits the time. Other teams' structural E4B experiments scored
   lower, so the bar stays high.
5. **Main leaderboard:** only 31B competes there. The public recipe is a lottery
   ticket shared by about 2,000 teams. Not worth a slot unless one is spare.

Honest expectation: base E4B lands around 0.05–0.10. The changes in step 4 could
add 2–4 points locally. Nothing here reaches 0.30.

| Submit (UTC) | What |
|---|---|
| Nov 27–28 | base E4B, no adapter |
| Nov 29 | improved E4B if it passed the gate, otherwise the other prompt |
| Dec 1 | last slot; may not be scored before the deadline |

## 6. Running now

r12 is stopped and disabled. Both GPUs run base E4B, four attempts per task, on
the 138 tasks with two prompts under the competition budget (5 minutes, 40
calls). Output: `external_e4b_rep_*` and `train_e4b_rep_*` in
`/alex/gemma_swe_artifacts/external_eval_runs`. This gives the same-prompt
best-of-four number, data for the picker, and the prompt for the first submission.
