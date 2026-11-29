# On-policy distillation: Inkling-2-Mini → Gemma 4 E4B (LoRA)

The student (E4B + LoRA) runs fresh attempts at training tasks in the same ADK harness the teacher uses.
The frozen teacher scores every turn the student wrote, on the context the student saw. One optimizer
update follows each group of eight attempts. The loss needs no grading result.

**Status (2026-11-25): verified on CPU and on both RTX 5090s with the real models**, including two
30-minute runs of the asynchronous layout with per-second GPU logging (see
[Measured throughput](#measured-throughput)). No sustained run has been started.

## Files

| File | Role |
| --- | --- |
| `run.py` | The two loops: rollout waves and teacher scoring on one GPU, updates on the other; adapter publication, checkpoints |
| `trainer.py` | Learner process on the learner GPU (packed INT4 E4B base + LoRA, AdamW) |
| `records.py` | Recorded model calls → teacher-scored training sequences |
| `align.py` | Student turn ↔ teacher rendering alignment |
| `loss.py` | The objective |
| `offpolicy.py` | Teacher trajectories → student-rendered off-policy sequences for `--lmbda` |
| `teacher.py` | Teacher prompt rendering and forced-text scoring over SGLang `/generate` |
| `test_opd.py` | Deterministic CPU tests |
| `pipeline_test.py`, `stub_servers.py` | CPU run of the whole loop through the real harness with stand-in servers |
| `external.py`, `task_env/` | Validated tasks from other repositories: growing order, own actor per task from its archived image, preflight and runtime skips; the validator that admits them ([EXTERNAL_TASKS.md](EXTERNAL_TASKS.md)) |
| `eval_e4b.py` | The external evaluation (`official_adk/inkling_rollouts.py`) with E4B, optionally with an adapter, as the agent |
| `../systemd/gemma-swe-opd@.service`, `../systemd/gemma-swe-opd-tensorboard.service` | Run as a service that resumes after reboot; TensorBoard on port 6007 |
| `report.py` | Throughput and per-GPU utilization, power and memory per phase, from a run's `events.jsonl`, `waves.jsonl` and `gpu.csv` |

## Models and settings actually used

| | |
| --- | --- |
| Student base | `google/gemma-4-E4B-it-qat-w4a16-ct` revision `6cd26aaa2357fb2bad8c51699a7558a4d1a965bb`, at `/alex/gemma_swe_artifacts/models/gemma-4-e4b-it-qat-w4a16-ct` (INT4 weights, BF16 activations) |
| Student training load | Unsloth `FastModel`, the published INT4 weights kept packed (no NF4 requantization), BF16 compute |
| Student serving | vLLM 0.30.0 (`gemma-swe-adk-perf:0.30.0-split-v1`), same checkpoint, LoRA loaded at run time; KV cache size given explicitly (`--student-kv-gib`, default 8 GiB); started for each wave and stopped before the teacher starts |
| Teacher | `Inkling-2-Mini` at `/alex/gemma_swe_artifacts/models/Inkling-2-Mini` (BF16), SGLang image `lmsysorg/sglang:inkling-2-mini`, no speculative decoding (scoring only); started for each wave without CUDA-graph capture or warm-up (ready in about 40 s instead of 3 minutes, same scoring speed) |
| LoRA | rank 32, alpha 32, dropout 0, on q/k/v/o and gate/up/down of all 42 text decoder layers (69,763,072 parameters); embeddings, head, vision and audio untouched |
| Optimizer | `torch.optim.AdamW`, lr `2e-5` constant, no warmup or decay, betas (0.9, 0.999), eps 1e-8, weight decay 0, gradient-norm clip 1.0 |
| Sampling | temperature 1.0, top-p 1.0, top-k off, min-p 0, no penalties; server started with `--generation-config vllm` so the checkpoint's own top-k 64 / top-p 0.95 defaults do not apply; `--logprobs-mode raw_logprobs`. The harness's compaction request sends no temperature, so it gets that server default (1.0); a call with any other temperature or filter is excluded as `filtered_sampling` |
| Harness | `pi` profile (plus `--system-prompt` / `--overlay-dir`), 32,768 context, compaction at 14,336, 8,192 output cap, 200 tool calls, 60 minutes, training actor image `gemma-swe-train-env:20261123-v3` with task libraries hidden |
| Thinking | Off for the student (`--thinking-budget 0`), teacher template rendered at `--reasoning-effort 0.0`: the same setting the Inkling harness runs with |
| Group | 8 distinct tasks, one rollout each, one update per group, each group used once; a group may be sampled by an adapter up to a few updates older than the one it trains (`policy_lag`) |
| Task pool | The 57 `optimize` tasks of `training_env_20261123/prompt_split.json`. The 53 `held_out` tasks of the 110-task pool are refused unless `--include-held-out` is given |

`run/identity.json` records hashes of every config, tokenizer and template file and the three image IDs; a
resume refuses to continue if they changed. `run/launches.jsonl` records source hashes, options and the
agent YAML of every launch.

## The loop

Two loops run side by side.

**Rollout GPU** (`--rollout-gpu`), one wave at a time:

1. The student server starts with the newest adapter (version 0 is a fresh LoRA with B = 0, served through
   the same LoRA path as every later version) and must report that adapter's path.
2. The sampler draws `--wave-groups` (default 3) groups of 8 distinct tasks: shuffled passes over the pool,
   state saved with every checkpoint, tasks added to the pool file join the pass under way.
3. All rollouts of the wave run at once, each in its own workspace. An attempt is ready as soon as its
   agent returns; grading continues on CPU in the background and only feeds `episodes.jsonl`.
4. The student server sleeps (weights to host memory, 0.4 s), the teacher takes the card, scores each
   rollout (one rollout at a time, its calls in order, so the prefix cache covers about 80% of the tokens;
   scoring eight at once evicted each other's cache and took seven times longer), and releases its memory
   again. With `--resident 1` (default) both servers stay up between waves: teacher release 10 s and resume
   4 s with the same log-probabilities, against about 2 minutes for each fresh start (measured); `0`
   starts and removes both every wave.
5. The groups join the learner's queue. The next wave starts once at most `--wave-ahead` (default 2)
   groups are still waiting.

**Learner GPU** (`--learner-gpu`), without pause: for the oldest waiting group, accumulate the gradient
over its sequences, take one step, write adapter *k+1* (picked up by the next wave) and a full checkpoint.
`policy_lag` is the number of updates between the adapter that sampled the group and the one trained;
the importance ratio in the loss accounts for it. The server-against-learner log-probability guard
(`--max-behavior-gap`) is applied when the lag is 0. `--wave-groups 1 --wave-ahead 0` gives the
synchronous loop: no lag, slower.

**Helper learner** (`--helper 1`, default): while the rollout GPU's servers sleep, a second learner
process runs there and computes part of each update (`--helper-share`, by episode file size) with the
weights the main learner holds. Its unnormalized gradient sums and statistics are added to the main
learner's before the one optimizer step, so the update is the same as one learner computing it all
(`test_a_group_split_between_main_and_helper_learners_equals_one_learner`). It is stopped (after its part
of the current update) before every wave and evaluation and started again after; `helper_episodes` in
`events.jsonl` counts the episodes it took. If it fails, the main learner computes that part itself.
`--helper-share` is only the first split: the helper's adapter load and its part are queued together so
both learners start at once, and after each shared update the split moves half way to the one at which
both would have finished together (measured bytes per second, kept in the checkpoint; `helper_share` and
`accumulate_seconds` in `events.jsonl`). A fixed 50/50 split left the learner GPU idle 10–40 s per
shared update while the helper finished.

With `--curriculum 1`, a task whose prompt alone overflows the student's context (no tool call made) is
parked without a result: it neither counts against its stage nor comes back before the next unlock.

(vLLM's in-place LoRA reload is not used: it left the server at 19 instead of 141 tokens/s per stream.)

Unsuccessful and budget-cut attempts are trained on. A call is left out only when its record cannot be
trained on correctly; every reason is counted per update in `events.jsonl` (`excluded_calls`):
`missing_token_ids`, `logprob_count`, `filtered_sampling`, `truncated_turn` (cut by the output limit),
`parse_mismatch`, `unsorted_tool_args`, `text_after_tool_call`, `tool_call_syntax`, `tool_args_syntax`,
`teacher_render_mismatch`, `teacher_context_overflow`, and a few internal consistency checks.

## Data layout (`/alex/gemma_swe_artifacts/opd/RUN/`)

| Path | Content |
| --- | --- |
| `tasks.json` | Task manifest: id, repository, base commit, statement hash, actor image, first update it was offered |
| `actor/episodes/TASK__gNNNNNN_x/` | One attempt: every request and full response with the server's prompt and output token IDs and sampled-token log-probabilities (`provider_logprobs.jsonl[.gz]`), ADK events with tool results and compaction events, trajectory, patch, grading result |
| `groups/gNNNNNN/group.json` | Sampling adapter (`policy_update`), tasks, sampler state before the draw, per-episode alignment statistics, the step's diagnostics |
| `groups/gNNNNNN/examples/*.json` | What was trained on: token sequences, supervised regions, behaviour log-probabilities, span assignment, teacher span log-probabilities, span weights |
| `adapters/vNNNNNN/` | Served adapter and its predecessor |
| `checkpoints/update-NNNNNN/` | Adapter, optimizer state, update counter, RNG and sampler state, recipe, file hashes. Written after every update (about 1.5 s, so no background writer is needed); `latest` points at the newest; one per `--keep-minutes` (default 60) is kept, the others are replaced by the next one (marked `transient`) |
| `events.jsonl`, `waves.jsonl`, `status.json`, `episodes.jsonl` | One row per update / per rollout wave / current state / one row per graded attempt |
| `evals.jsonl`, `evals/RUN_eval_uNNNNNN_PID/` | External evaluations of the adapter during the run (below); records also in `benchmarks/inference_records/` |
| `../tensorboard/RUN/` | TensorBoard scalars: every number of `events.jsonl` (`update/…`), rollout waves (`wave/…`), training rollouts solved among the last 48 graded (`rollouts/…`), evaluations (`eval/…`) |

## Evaluation during the run

Every `--eval-every` updates (default 50, about 2.5 hours; 0 turns it off) the rollout GPU evaluates the
newest adapter on the 53 external tasks with `eval_e4b.py`: Gemma's recommended sampling (temperature 1.0,
top-p 0.95, top-k 64), thinking off, the same system prompt as training (`--system-prompt`), one attempt per
task, `--eval-concurrency` (default 24) at once on the CPUs after the training actor's. It runs only when
the rollout GPU would otherwise wait for the learner (enough groups already queued), so the learner keeps
training from the queue; about 13 minutes each (11 for the tasks, 2 to start the server). The update-0
baselines were measured outside the run with the same settings: `external_e4b_t1_pi` 5/53 (default
prompt), `external_e4b_t1_c136tool` 6/53 (c136 with the tool-call fix). One attempt per task on 53 tasks
moves by about ±4 tasks by chance alone.

Rollouts are training output and stay on the artifact disk; they are not copied into
`benchmarks/inference_records/`.

## Context and masks

- The student's training input is the server's own `prompt_token_ids` followed by the generated
  `token_ids`; nothing is decoded and re-tokenized.
- When a call's prompt starts with an earlier call's prompt plus output, both share one sequence with two
  supervised regions. History that reappears in a later prompt is context there, never a second target.
  After compaction (or whenever the re-rendered history differs from what was generated) a new sequence
  starts with the prompt the student really saw.
- Only generated tokens are supervised, including the generated stop token. System, user and tool-result
  tokens are never targets. A compaction summary written by the student is supervised under its own
  summarization request.
- The teacher sees the request's messages and tools rendered with its own chat template, then the
  student's turn. Nothing later than the turn is in its input. Only the student touches the repository.

## The cross-tokenizer loss

1. **What is compared.** The turn is cut into units that mean the same on both sides: text units
   (reasoning, reply text, tool name, argument keys, string argument values; character *k* is the same
   character on both sides, JSON escapes on the teacher side count as one character) and structural atoms
   (`<|tool_call>call:` ↔ `<|message_model|>`, `{` ↔ `<|content_invoke_tool_json|>{"name":"…","args":{"`,
   `<|tool_response>` ↔ `<|content_model_end_sampling|>`, …). A *span* is the smallest run of units whose
   two ends are token boundaries in both tokenizations.
2. **Aggregation.** A span's log-probability under a model is the sum of that model's log-probabilities
   of its own tokens in the span: the probability the model gives that exact text there.
3. **Assignment.** Every generated student token is in exactly one span and receives the span's weight.
4. **Importance weight.** Per span: `ratio = exp(log p_current(span) − log p_behaviour(span))`.
5. **Loss.** `A = stop_gradient(log q(span) − log p_current(span))`, `loss = −ratio · A`, summed over the
   group's spans and divided by the group's number of supervised student tokens. Gradients are
   accumulated as an unnormalized sum and divided once at the update.
6. **Edge handling.** Leading and trailing whitespace around reasoning/reply text and all control tokens
   sit in atoms. Tokens that end inside a UTF-8 character merge with the token that completes it. A span
   with more than 64 tokens on either side gets weight 0 and is counted (`masked_span_tokens`). The
   teacher's rendering produced from the units must equal its chat template's output exactly, or the turn
   is excluded.

With a shared tokenizer every span is one token and this is SWE-OPD's printed sampled-token loss
(Eq. 5) with its token-mean normalization (Eq. 3). Summed over all possible samples the gradient is exactly
that of the reverse KL of the span distribution (tested by enumeration).

Differences from the papers, on purpose:

- Span log-probabilities are **summed** (GOLD's product), not averaged as SWE-OPD's offline
  cross-tokenizer variant reportedly does. The sum is a likelihood ratio for the same text; separate
  averages are not.
- The importance ratio is not hard-clipped. Outside `[0.8, 1.2]` the weight is the clipped ratio and the
  gradient keeps flowing (truncated importance sampling); inside it is the differentiable ratio. SWE-OPD's
  public code could not be checked for its clip. With fresh groups the ratio is 1 up to backend numerics.
- No advantage normalization, no teacher takeover, no top-k distribution loss; a reward only with `--reward-weight` (below).

### Recipe options against looping (off by default; on in `e4b-inkling-r2`)

Run `e4b-inkling-r1` (pure token-mean OPD, 200-call budget) lowered its loss from 0.40 to 0.17 over 39
updates while its eval went from 2/53 solved (base) to 0/46, with 41 of 46 episodes repeating one
command until the 200-call budget. A token mean lets long looping episodes carry most of the gradient,
repeated text is cheap for the teacher to predict, and nothing in the signal rewards submitting.

- `--episode-weighting 1`: every span weight of an episode is multiplied by
  `mean episode tokens of the group / its tokens`, so the group loss is the mean of per-episode token means
  (the denominator, the group's supervised tokens, is unchanged).
- `--reward-weight β`: the episode's test result is a reward, `R = 1` solved, else `0` (an earlier `−1` for
  running out of tool calls made giving up early pay: r4 learned to submit empty patches), and `β · (R − mean R of the group)` is added to every token's advantage
  (it enters through the stored teacher log-probability, so `teacher_logp_per_token` and
  `aligned_score_gap_per_token` include it). The group waits for its episodes' verification before scoring.
- `--reward-calls F --reward-floor m` (from `e4b-r25-reward`): with `--reward-weight`, a solved episode is worth
  `max(m, 1 − F × (calls − teacher calls) / teacher calls)`, where teacher calls are the fewest the teacher needed for
  that task; a failure stays `0` at any length, so stopping early never pays. Measured before it: in `e4b-r23-short`
  the per-task budget of 2 × teacher calls (at least 30) cut 64–67% of practice episodes from update 20 on, and
  solves fell to 0 of 48; the reward prefers short solves without a cap that turns a long episode into a failure.
- `--budget-start N --budget-growth g`: a training episode of adapter `u` may make
  `min(max_tool_calls, N + g·u)` tool calls (written to the episode's `config_override.json`, which
  `fork_worker.py` merges into the harness settings). Evaluation keeps the full budget.
- `--curriculum 1` with a staged order file (`stage` 1 tiny … 4 large per row, e.g.
  `opd_tasks_20261125/v2/train_order_curriculum.jsonl`, rebuilt in place by atomic rename and re-read before
  each group, so newly validated tasks join their stage without a restart): training starts on stage 1. The
  next stage unlocks when the newest `--curriculum-window` (64) graded episodes of the active stage are at
  least `--curriculum-promote` (0.3) solved. From then on a group is `--curriculum-share` (60%) active stage
  and the rest replayed from earlier stages in turn; within a stage the least-drawn task comes first, and a
  group keeps its repositories distinct while it can. TensorBoard: `curriculum/active_stage`,
  `curriculum/stageN_solve_rate`, `curriculum/stageN_tool_calls`; unlocks also go to `curriculum.jsonl`.
  A task is parked after two episodes that ran out of tool calls (or hit the repeated-call stop) or three
  failures in a row, and returns with a fresh history when the next stage unlocks; a task solved three times
  in a row is retired and comes back only as replay (`curriculum/stageN_parked`, `_retired`).
- `--stop-repeats N`: in training episodes the N-th identical tool call in a row (same tool and arguments)
  ends the episode through the harness's own tool-call budget stop, so it counts as a budget stop (unsolved; it also counts toward parking);
  `runtime.py` wraps the tools keeping their schemas, and the episode notes `repeat_stop.json`.
- `--repeat-penalty P` (on at 1.0 from `e4b-inkling-r6`): a turn whose tool calls only repeat earlier calls
  with no file-changing call in between (`records.wasted_calls`: any non-read tool, or a shell command that
  can write, clears what was seen) gets advantage −P per token instead of the teacher's score. Repeated
  text is the cheapest text for a teacher to predict, so the plain signal favours it: in r1 and r5 the
  student learned to rerun one `git grep`/`git status` until its budget ran out while the loss fell.
  Such calls were 1.6% of r5's calls at its first policy and 31% at update 21, with solves 11/32 → 0/32.
  `wasted_calls` per episode is in the scored rows.
- `--fail-weight W` (0.3 from `e4b-inkling-r7`): an unsolved episode's spans count W times (with
  `--episode-weighting`, on top of the per-episode scale). r4, r5 and r6 all started from the same healthy
  adapter and all declined once most training attempts failed: r6's stage-1 solves rose 4/32 → 12/32 in nine
  updates, then fell to 0–2 of 12 once stage 2 (3–10% solved) filled 60% of the groups, with tool calls,
  budget hits, empty patches and repeats rising together. On a failed attempt the teacher grades the
  student's own wandering one step at a time, which teaches its exploratory style without its competence.
  r7 therefore also replays more of the solvable stage (`--curriculum-share 0.4`), gives the outcome more
  weight (`--reward-weight 0.3`), doubles the repeat penalty, and keeps the call budget tight (40 + 0.25
  per update): r6's 75-call budget took mean calls from 36 to 64 at once, with repeat stops 6 → 13 of 32.
- `--lmbda L --offpolicy DIR --offpolicy-episodes K` (from `e4b-inkling-r9-mix`): GKD's mixture,
  `L · L_on + (1 − L) · L_off`, with `L` the on-policy share (the Hugging Face GOLD write-up's `lmbda`; 1 is
  plain OPD). `L_off` is the negative log-likelihood of the teacher's own turns in `K` teacher episodes per update,
  each episode weighted 1 in total (sequence-level KD: across tokenizers the teacher's full distribution on its
  own tokens is not available). `offpolicy.py` renders each recorded teacher call with the student's template as
  the student server does (checked: 176/176 student prompts reproduced token for token), drops reasoning, uses the
  student's tool declarations and keeps only resolved, `trusted` episodes of a `trace_quarantine.py` report.
  Why: in r6–r8 plain OPD never raised training solves for this weak student (13–22%, then a fall); on a failing
  prefix the teacher's per-token scores teach its style, not how to finish. The teacher's own solved trajectories
  show whole successful episodes in the same harness. Episodes are drawn once per epoch in a seeded order
  (`state['offpolicy_cursor']`); the off-policy pass runs on the main learner while the helper takes its share.
- `--teacher-generate N --teacher-overlay DIR` (from `e4b-inkling-r9-mix`): the off-policy set grows during the
  run. N teacher episodes on training tasks (first those the student draws next; never the eval tasks; at most
  `--teacher-attempts` per task, none once the teacher solved it) run in their own task actors (`opd-tgen-*`)
  with the teacher's harness (`submission-teacher`: model name, parsers, the overlay's prompt) and call the
  resident teacher. Why: the rollout GPU waited for the learner about half of each cycle (wave ~8 min, two
  updates ~18 min). The gate opens after a wave's scoring and closes before the next wave or an evaluation:
  the episodes are `docker pause`d, the teacher finishes their running requests (abort after 120 s) and releases
  the card. A resolved episode with no `trace_quarantine.py` reason is rendered by `offpolicy.py` into
  `offpolicy-live/` and trained in the next update (`state['offpolicy_fresh']`), then in the seeded order.
  Every episode is logged in `teacher_episodes.jsonl`. It replaces the helper learner (both need the card).
  Paused time counts against `--teacher-task-minutes` (default 240).
- `--curriculum 2 --budget-teacher-factor F` (from `e4b-inkling-r10-mastery`): train only on tasks the teacher
  solved with a trusted trace (the static off-policy set plus `--teacher-generate` solves, read live). The 12
  easiest (fewest teacher tool calls) are active; each group attempts every active task, so a task repeats until the
  student solves it twice in a row, then the next easiest joins. 12 failed attempts park a task; each group also
  replays 2 mastered tasks and attempts 2 held-out tasks (a fixed 20% of verified tasks by hash: graded, never
  trained on, their teacher solutions never used). The off-policy term prefers the teacher's solutions of the
  group's own tasks. A task's tool-call budget is F x the teacher's calls (at least `--budget-floor`). Why: r8 and
  r9 trained each task once, on a pool where the teacher itself solves only ~60%; their solve rate could not show
  learning and failing tasks gave no path to copy. `mastery.json` lists teacher vs student calls per task.
  Teacher generation then verifies the easiest stages first.
- `--lmbda 0 --offpolicy-steps S --offpolicy-passes P --wave-minutes M` (from `e4b-inkling-r11-sft`): supervised
  training on the teacher's solved episodes only. Each update is S optimizer steps of `--offpolicy-episodes`
  teacher episodes (new solves first, then seeded epochs; held-out tasks never; an episode at most P times). Student
  rollouts are not scored by the teacher or trained on: they are the measurement (mastery.json: trained tasks and
  held-out tasks), a wave every M minutes; the rollout GPU's other time goes to teacher generation. Why: r8, r9
  and r10 all got worse from their first policy within 10-20 updates whatever the mix (r10, same 12 tasks repeated:
  11/49 solved at policy 0, 0/28 by policy 11). The trajectories show the cause: edit calls fell from 17% to 3% of
  calls, shell errors rose from 8 to 19 per episode and half the episodes never submit. Scoring the student's own
  turns with the teacher rewards reading (always plausible to the teacher) and punishes committing an edit the
  teacher would have written differently.
- `--corrections 1 --corrections-per-episode K --corrections-weight W` (teacher corrections, DAgger; not yet run
  on a GPU): scoring tells the student "less of this", never "this instead". After a wave's scoring, with the
  teacher still up, each student episode of a training task gives up to K (default 4) of its model calls, spread
  evenly over the calls that used a tool and never call 0 (the mandated setup turn; `offpolicy.pick_calls`). For
  each, `Teacher.complete` sends the request the student saw (its messages and tools, unchanged) to the teacher's
  chat API: temperature 1, top-p 1 and `--reasoning-effort` as in the `--teacher-generate` harness, at most 2,048
  new tokens, 4 episodes at a time. `offpolicy.correction` renders the reply as a student turn (as
  `offpolicy.build_episode` does: teacher reasoning dropped) after the student's own prompt: the history keeps the
  student's `reasoning_content`, with which the rendering is the recorded `prompt_token_ids` token for token (50
  of 50 calls of 5 r16 episodes; 20 of 50 without it). Counters `prompt_recorded` / `prompt_rendered` say how
  often it was. Skipped with a reason: `teacher_error`, `cut_off` (output limit), `empty_turn`, `bad_arguments`,
  `not_an_extension`, `over_context`. One sequence per correction, one target turn; an episode's corrections
  weigh 1 in total. They are saved with the teacher's replies in `groups/gNNNNNN/corrections/<episode>.json`,
  and `group.json` gets `corrections` (requested, built, skipped by reason, target tokens, the share whose tool
  name / exact arguments differ from the call the student made there, per-episode rows).
  The update trains them with their own group through `accumulate_offpolicy`:
  `lmbda · L_on + W · NLL per episode` (the trainer's `--off-coefficient W` replaces `1 − lmbda`, which is 0 at
  `--lmbda 1`; W defaults to 1). `--lmbda 1`: the on-policy loss plus the corrections. `--lmbda 0`: corrections
  only; the rollouts are not scored and are sampled as `--lmbda 0` samples them (top-p 0.95, top-k 64,
  `--student-temperature`). With `--offpolicy` and `--lmbda` below 1, picked teacher episodes join the same
  supervised term. Held-out (`--mastery-holdout`) and `--eval-tasks` tasks are never corrected. The teacher
  server then starts with its chat parsers and 8 more request slots. A correction's target keeps the teacher's
  thinking (a target without it trains the student to call tools without thinking, the r14/r15 failure).
- `--note-free 1` (from `e4b-r22-all`): a teacher turn that calls a tool without a note gives no loss on the token
  that opens the call (`offpolicy.OPENER`), in teacher episodes and corrections. The two models differ here: the
  teacher writes no note before 39% of its calls (3,215 of 8,264 targets in `verified7`), the student before 6%.
  With a loss on that token the student is trained to skip its own note: 94% -> 90% of its calls with a note and
  mean note length 1,006 -> 638 characters in r22's first three updates. The token that ends a note
  (`offpolicy.NOTE_CLOSE`, and a newline right before it) gives no loss either: the teacher's notes are short
  (median 317 characters, the student's 534) and that token says where to stop thinking. Everything else the
  teacher wrote stays a target. `offpolicy.py --note-free` builds a directory the same way.
- `--teacher-max-calls N` (from `e4b-r23-short`): only teacher episodes of at most N model calls are
  cross-entropy targets; longer ones still mark their task as teacher-solved and set its call budget. The student
  solves 52% of its episodes of at most 15 calls and 7-9% of those over 30 (r18 groups 30-44: 50 of 96 and 5 of
  58; r22: 10 of 19 and 2 of 29). With all of `verified7` as targets (36 calls per episode on average) r22's
  episodes over 30 calls went from 20% to 38% in six updates and to 30 of 36 in the held-out test (2 solved),
  with the solve rate inside each length band unchanged.
- `--ladder-start N --ladder-step S --ladder-gate G --ladder-window W --ladder-baseline ...` (from `e4b-r23-short`,
  update 8 on): easiest first, for the student's tasks and the teacher's text alike. The ladder holds the N
  teacher-solved tasks the teacher solved in the fewest tool calls (ties included); the student is given only
  those, and a teacher episode is a cross-entropy target only when it took no more calls than the hardest of
  them. Every update adds S tasks while the gate is open: the newest W graded student episodes solved at least G
  times what the baseline expects for their tasks (`run.ladder_open`; the update event's `ladder` field has the
  size, the ceiling in calls and the gate's numbers). The teacher's call count is the task's difficulty for the
  student: of 553 episodes at r18's level it solved 57% where the teacher needed at most 10 calls, 40% at 11-15,
  29% at 16-20, 16% at 21-45 and 12% above (the default baseline). r22 gave all 268 teacher episodes as targets
  from its first update: 60% of that text came from tasks the student solves at most 16% of the time.
- `--own-replay N --own-max-calls M --own-buffer DIR` (from `e4b-r24-own`): an update's own passes
  (`--own-episodes`) are filled up with earlier graded passes of the student, this run's and those listed in
  `DIR/index.jsonl` (other runs' `offpolicy-live` rows of kind `own`), each at most N times, the least used and
  one per task first (`run.replay_pick`); a pass of more than M model calls is no target, new or replayed. A
  new pass alone is used once, 3 to 8 episodes per update, while every teacher signal lengthens episodes (the
  teacher's scores in r18: 18.9 -> 24.5 calls from update 34 to 43; light teacher text on top in r23: 23 -> 35
  in five updates, first test 31.5 calls per episode against base 10.3).
- `--teacher-weight W --own-weight W --own-episodes N --teacher-thinking 1` (with `--lmbda 1`, from
  `e4b-r19-mix`): three supervised sources beside the on-policy loss, each with its own coefficient:
  `lmbda · L_on + corrections_weight · NLL(corrections) + teacher_weight · NLL(teacher's solved episodes) +
  own_weight · NLL(student's own graded passes)`. Every NLL is the mean over the source's episodes of the
  episode's mean per target token, so all four terms are in nats per token. Teacher episodes
  (`--offpolicy-episodes` an update, those of the group's own tasks first) are rendered with the teacher's
  reasoning kept in history and targets (`offpolicy.build_episode(thinking=True)`; `--teacher-thinking 1` does
  the same for this run's `--teacher-generate` solves, and `offpolicy.py --thinking` for a built directory). The
  own-pass term (needs `--own-solves 1`) is the policy gradient of the solve reward with no baseline: a graded
  pass, as the token IDs the server recorded, is made more likely once; a failure is left alone. With
  `--skip-first-call 1` the mandated setup turn carries no weight in either. The update event's
  `offpolicy.sources` lists each source's `nll_per_token`, `grad_norm` (what it adds to the update) and episodes;
  `grad_norm_on` and `grad_norm_off` are the two parts as they enter the update. Coefficients were set from
  those norms, not from the NLL values. Checked and not used: a reward for matching the teacher's tool-call
  count or order; on 707 graded r18 episodes, within a task, the closer episode is the solved one in 45% (count)
  and 47-54% (order) of solved/failed pairs.
- `--free-tool-choice edit_file --teacher-shell-edits 0 --corrections-note TEXT` (from `e4b-r20-mix`). Found by
  reading r19's first update: the teacher changes files through `run_command` scripts (845 such calls against 30
  `edit_file` calls in 120 solved episodes), and its score for the student's choice of `edit_file` is -11.2 nats
  on average (329 calls of r18/r19; `run_command` -0.5), the strongest systematic "no" in the on-policy loss. The
  student solves with `edit_file`: 24-37% of its episodes that edit with `edit_file` only, 1 of 25 with shell
  edits only (r14, r16, r18); in r14 `edit_file` fell 25.5% -> 17.3% of calls and shell edits rose 1.7% -> 8.1%.
  `--free-tool-choice` puts no on-policy loss on the choice of the named tools (arguments stay scored);
  `--teacher-shell-edits 0` makes a teacher turn that writes a file through `run_command` teach its thinking only
  (`offpolicy.SHELL_EDIT`; corrections, this run's teacher solves, `offpolicy.py --no-shell-edits`; set
  `verified6`); `--corrections-note` adds a line to the system prompt of the teacher's copy of a corrections
  request (asked to use `edit_file`, the teacher made 0 shell edits and 1 `edit_file` call in 16 states against
  2 shell edits without it; at 14 of those 16 states, where the student made its first edit, the teacher read
  more code instead).
- `--idle-training 1 --replay-limit N` (from `e4b-r19-mix`): the learner GPU does not wait for the rollout GPU.
  Measured on r18: the learner card was idle 18% of the run, almost all of it during held-out evaluations
  (45 minutes each on the rollout card) and the first wave. With no scored group ready for 30 s the learner
  repeats the newest trained group not yet repeated N times (same loss and sources; the on-policy part under the
  importance ratio against the policy that sampled it), or, with none, trains on 2 x `--offpolicy-episodes`
  teacher solves alone. Each is an update with `replay` set in its event (`group` or `teacher`); a scored group
  that arrives always goes first; the task order, task counts and group counter move only on first passes.
- `--own-solves 1 --student-temperature T --eval-rollouts R` (with `--lmbda 0`, from `e4b-r13-own`): each graded
  pass of the student's own becomes a supervised episode, as the token IDs its server recorded
  (`offpolicy.build_own_episode`: nothing is rendered again; a turn cut off at the output limit is not a target).
  Tasks held out by hash (`--mastery-holdout`) and quarantined traces never join. A step needs a full batch of
  `--offpolicy-episodes`; shorter picks wait for more solves. `own_solves.jsonl` lists every pass and whether it
  joined. The `--eval-every` evaluation then runs the run's own `submission-source` (tools, prompt, temperature,
  budgets) R times per task. Give the student's harness with `--overlay-dir`. Why: r12 (gentle supervised training
  on teacher solves) fell from 6/29 solved to 1/32 in 15 steps, and the records show what went wrong:
  - The student was trained and measured inside the teacher's c136 protocol (an 827-token setup block as the
    first call, a wrapper prefix on every command, probe scripts). Base E4B solves 4/152 episodes (2.6%) when it
    copies the block exactly and 30/179 (17%) when it does not; on the same tasks 3.4% against 19.5%. Every
    teacher episode teaches the protocol.
  - 69% of the teacher's target tokens are in turns longer than 200 tokens (heredoc probes, multi-command
    scripts). The trained student writes long outputs it cannot sustain: at temperature 1, 22 of 32 episodes had
    an output that ran to the 8,192-token limit; at temperature 0.2, 8 of 16 still did, and even the starting
    adapter repeated one identical call ten or more times in 22 of 26 episodes. Lower temperature is not a fix.
  - Teacher contexts declare 200 calls and 60 minutes; the student ran under 30-80 calls and 20 minutes.
  - Not the cause: target rendering (the first call's 827 target tokens are identical to the student's own) and
    serving (learner and server agree on log-probabilities).
- `--teacher-model PATH` (default `models/Inkling-2-Mini`): another Inkling-2-Mini checkpoint with the same
  tokenizer and chat template, served by the same SGLang image (from `e4b-inkling-r8-ckpt200`: the merged
  pi-harness checkpoint 200, which needs fewer tool calls). It is recorded in `config.json` and `identity.json`.
- `--ppo-clip 1` (on from `e4b-inkling-r7`): the PPO minimum instead of truncated importance weights, as
  SWE-OPD's sampled-token loss: a span whose ratio is already past `[0.8, 1.2]` in the direction its
  advantage pushes gets no gradient. With groups up to four updates old, the truncated form kept pushing
  spans the policy had already moved.
- `--brake 1` (on from `e4b-inkling-r6`): the run watches its own training solves per policy. When the two
  newest policies with at least `--brake-episodes` (24) graded episodes both solve less than `--brake-ratio`
  (0.5) times the best earlier policy at the same curriculum stage (best at least `--brake-minimum`, 0.15),
  the learner restores the newest kept checkpoint at or before the best policy of any stage before the two (weights and
  optimizer; r6's first rollback used the best stage-2 policy, which was already past the turn),
  halves `--lr` (floor `--brake-min-lr`), publishes it as a new update, and discards groups sampled before
  it. `rollbacks.jsonl` and `event: rollback` / `event: discarded` in `events.jsonl` record it. On r5's
  numbers it would have rolled back at policy 13 (11/32 at policy 5, then 2/32 and 0/32).
- `--eval-tasks LIST.json`: the in-run evaluation runs only these task ids.

The logged `aligned_score_gap_per_token` is the mean of `log q(span) − log p(span)` per supervised
student token. It is an aligned score gap under the student's own samples, not a KL estimate with error
bars, and not a measure of solve rate.

## Diagnostics in `events.jsonl`

`loss`, `aligned_score_gap_per_token`, `teacher_logp_per_token`, `student_logp_per_token`, `entropy`,
`grad_norm` (before clipping), `adapter_step_norm`, `lr`, `supervised_tokens`, `spans`,
`multi_token_spans`, `masked_span_tokens`, `advantage_min/max`, `ratio_min/max`, `ratio_clipped_spans`,
`behavior_logp_gap_mean/max` (server sampling log-probability vs learner log-probability of the same
tokens before the update), `calls`, `aligned_calls`, `excluded_calls`, `repeated_calls`,
`generated_tokens`, `context_tokens`, `tool_call_turns`, `train_peak_gib`, `seconds` per phase,
`group`, `policy_update`, `policy_lag`,
`probe_kl_per_token` (with `--probe DIR`, a directory of `groups/gNNNNNN/examples` from another run started
from the same adapter, evaluated every `--probe-every` updates; also `probe.jsonl`). `gpu.csv` holds one
line per GPU per second: time, UUID, utilization, memory, power.

`behavior_logp_gap_mean` is also a guard when `policy_lag` is 0: above `--max-behavior-gap` the update is
refused and the run stops, because the server and the learner then disagree about the policy (wrong
adapter, wrong context or a backend problem). With a lag it also measures how far the policy moved.

## Measured throughput

Run `/alex/gemma_swe_artifacts/opd/async-3` (2026-11-25): default settings (waves of 3 groups, 2 groups
ahead), ten updates in 37 minutes. Steady state, updates 3 to 10 (`report.py RUN 3 10`):

| | Learner GPU (GPU 1, 550 W limit) | Rollout GPU (GPU 0, 425 W limit) |
| --- | --- | --- |
| Holds | The learner | Student server while generating, then the teacher while scoring |
| Overall | 82% of the time training, 97% utilization and 420 W while training; 23.0 GiB peak | 36% utilization, 137 W; 31.1 GiB peak (teacher) |
| Phases | train 142 s, probe 6 s, publish and checkpoint 1 s, waiting for a group 24 s per update | generate 233 s, teacher start 54 s, score 46 s per wave of 24 rollouts; idle 39% |

| | |
| --- | --- |
| Updates | 173 s each: 20.8 updates and 167 rollouts per hour (synchronous loop, `perf-3`: 14.7 and 117) |
| Student training | 3,369 context tokens/s (283 supervised tokens/s), 0.84 M supervised tokens per hour |
| Student generation | 484 generated tokens/s over the generate phase, server restart included; 864 in the first wave, whose server was already up |
| Teacher scoring | 5,800 tokens and 2.5 s per rollout |
| Policy lag | 2 to 4 updates. Spans whose importance ratio left [0.8, 1.2] (no gradient): 68 to 84 of ~37,000 at lag 0 to 2 in the first updates, 238 to 883 (0.6% to 2.2%) at lag 2 to 4 in updates 7 to 10 |
| Probe (fixed examples, never trained on) | 0.5064 at update 0, 0.4520 at update 10 |
| Calls trained on (`async-2`) | 850 of 911 (93%) |

**Bottleneck: the learner.** It trains 97% of the time it is busy and waits only when a wave is late. The
rollout GPU needs about 110 s per group against the learner's 142 s, so it idles 39% of the time. A faster
student server would therefore not speed up training now; a faster learner would, up to about 30% before
the rollout GPU becomes the limit.

Tried and not kept:

- Bigger training batches (`--batch-tokens`, off by default). Measured on one real group of 460,377 tokens:
  one sequence per pass 3,515 tokens/s at 19.0 GiB; batches of 24,000 padded tokens 3,343 tokens/s at
  22.1 GiB; 36,000 tokens 3,347 tokens/s at 28.2 GiB. The card is already compute-bound.
- Computing shared context once per rollout as a prefix tree (`--pack-tokens`, off by default). It cuts the
  training input 2.5 to 3.1 times and matches the plain computation (startup check `tree_gate`), but the
  training stack's fast sliding-window attention only handles plain causal masks; with tree masks the
  backward pass is about ten times slower. This is the largest remaining lever on the learner.
- Scoring several rollouts at once on the teacher: seven times slower (prefix cache evictions).

## Commands

All from the repository root. GPU UUIDs: `GPU-1738707b-dfa6-96df-839a-a291d4272011` and
`GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4`. Both must have no compute owner; the run takes the UUID leases.

CPU tests:

```sh
PYTHONPATH=/alex/gemma_swe_artifacts/e4b_compaction_sft_20261106/deps:/alex/gemma_swe_artifacts/e4b_distillation_20261106/deps \
  uv run --no-project --python benchmarks/.venv/bin/python --with pytest python -m pytest benchmarks/opd -q
benchmarks/.venv/bin/python benchmarks/opd/pipeline_test.py     # ~10 minutes, Docker, no GPU
benchmarks/.venv/bin/python benchmarks/opd/pipeline_test.py --teacher   # --teacher-generate through the gate
```

GPU smoke (two tasks per group, two updates, then one resumed update; about 15 minutes):

```sh
benchmarks/.venv/bin/python benchmarks/opd/run.py start --run /alex/gemma_swe_artifacts/opd/gpu-smoke-NAME \
  --learner-gpu GPU-1738707b-dfa6-96df-839a-a291d4272011 --rollout-gpu GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4 \
  --group-size 2 --max-updates 2 --compaction-tokens 6000
benchmarks/.venv/bin/python benchmarks/opd/run.py resume --run /alex/gemma_swe_artifacts/opd/gpu-smoke-NAME --max-updates 3
```

Sustained run, as a user service that resumes from the latest checkpoint after a reboot or a crash
(retries every 2 minutes, for example while a GPU is still busy). Create the run once, then enable it:

```sh
E=/alex/gemma_swe_artifacts/opd_tasks_20261125
benchmarks/.venv/bin/python benchmarks/opd/run.py create --run /alex/gemma_swe_artifacts/opd/e4b-inkling-r1 \
  --learner-gpu GPU-1738707b-dfa6-96df-839a-a291d4272011 --rollout-gpu GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4 \
  --system-prompt /alex/gemma_swe_artifacts/external_eval_runs/overlays/c136_e4b_tool/prompts/system.md \
  --pool $E/pool_110.json --include-held-out 1 --task-source $E/env/tasks --task-status $E/env/status.jsonl \
  --train-order $E/v2/train_order.jsonl --grow 1 --cpu-start 0 --cpu-count 24
ln -sf $PWD/benchmarks/systemd/gemma-swe-opd@.service $PWD/benchmarks/systemd/gemma-swe-opd-tensorboard.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now gemma-swe-opd@e4b-inkling-r1 gemma-swe-opd-tensorboard
```

Log: `/alex/gemma_swe_artifacts/opd/e4b-inkling-r1.log`. TensorBoard: http://localhost:6007. Stop
(finishes the current update first) and resume by hand:

```sh
systemctl --user stop gemma-swe-opd@e4b-inkling-r1      # stays stopped until started again
systemctl --user start gemma-swe-opd@e4b-inkling-r1     # resumes from the latest checkpoint
systemctl --user disable gemma-swe-opd@e4b-inkling-r1   # no automatic start after a reboot
```

Without the service, `run.py start` runs at once and `run.py resume --run DIR` continues; a lock file keeps
the service and a manual resume from running the same run twice. GPU 1 (550 W) gets the learner, the steady
full load. Use `--system-prompt`, not `--overlay-dir`, for a harness prompt: an overlay's `agent.yaml`
would replace the untruncated training sampling.

Resume reads the saved options; any option given again overrides it (`--lr`, `--group-size`,
`--wave-groups`, `--wave-ahead`, `--eval-every`). Groups already scored (`groups/gNNNNNN/scored.json`)
are trained first; groups collected but not scored are set aside (`groups/gNNNNNN-aborted-*`) and their
tasks drawn again. A task skipped because its worker exited without a result gets one more try in each
launch (that was an actor fault before: a warm actor's fork server ended after 100 minutes).

External actors join `opd-blackhole` (internal, 1022 addresses; created when missing): `train-blackhole`
has 64, fewer than the actors of a 6-group wave plus the warm ones.

With `--grow 1` the run trains on the 110 pool tasks plus every task the background validator marks ok,
in the order of `--train-order` (new tasks first, then rounds over all). Before each wave it re-reads the
status, task and order files (only when their size or time changed); a separate thread loads the images of
the next tasks from their `/alex` archives, so the learner never waits for them. A task whose environment
fails is skipped (`skipped.jsonl`) and replaced. Details: [EXTERNAL_TASKS.md](EXTERNAL_TASKS.md).
`task_counts.json` (and `task_counts` in every checkpoint, so it survives restarts) counts the attempts
trained per task.

Without `--train-order`, the task pool file (`--pool`, a JSON list or a `--pool-key` entry of an object) is read again before every
wave, so tasks can be added or removed while the run goes on: new tasks join the current pass of the
sampler, removed ones are no longer drawn. Each new task must be in `data/tasks.jsonl` with its snapshot and
work in the actor image. An unreadable or invalid pool file keeps the previous pool (logged as
`pool_unchanged`). A task from a repository the actor did not hide at its start ends the run after the
current update with exit code 75; the service restarts it with that library hidden.

## What is verified

CPU, deterministic (`test_opd.py`): loss equals the printed sampled-token form; expected gradient equals
the reverse-KL gradient for single tokens and for multi-token spans; clipping; detached teacher; gradient
accumulation over uneven sequences equals the group objective; only generated regions are supervised and
later tokens cannot leak; base frozen, LoRA updated, constant rate; checkpoint/resume is bit-exact; head
path equals model logits; sampler balance and resume; prefix chaining and compaction splits; alignment on
the real tokenizers for code with tabs, quotes, Unicode, numbers, empty arguments, two calls, thinking,
plain replies; named exclusion reasons; teacher context is causal.

CPU, real data: the teacher rendering reproduces the server's prompt token count and the teacher's own
generated tokens on recorded Inkling calls (differences only where the model chose a non-canonical
tokenization). 1,314 of 1,328 recorded turns aligned; 96% of 386K student tokens are one-token spans, the
largest span is 5 student tokens.

CPU, whole loop (`pipeline_test.py`, last passed 2026-11-25 18:38 on the asynchronous loop): the real ADK
harness and training actor image, three tasks, groups of two, scripted student turns in real Gemma syntax,
tiny random models for both servers and the learner. Two synchronous updates, stop, resume, three more
with waves of two groups collected ahead (lags 1 and 2). Result: all
78 recorded calls aligned and trained on, including the 30 compaction summaries the harness
requested; each rollout edited its repository, saw the tool result and produced a patch; the largest
difference between the server's sampling log-probability and the learner's log-probability of the same
token was 1e-6 (so contexts are rebuilt exactly and the server holds the adapter the learner just
trained); resume continued from update 2 with the saved optimizer, sampler and constant rate.

GPU, real models (2026-11-25, runs `/alex/gemma_swe_artifacts/opd/gpu-smoke-4` and `gpu-smoke-8`):

| | Groups of 2 (`gpu-smoke-4`) | Groups of 8 (`gpu-smoke-8`) |
| --- | --- | --- |
| Updates | 2, stop, resume, 1 more (optimizer, sampler and rate restored; head check 0.0 on both launches) | 2 |
| Calls aligned and trained on | 57 of 70 (22 of 23 after the bare channel-close fix below) | 177 of 187 |
| Compaction summaries | 15, supervised | not counted |
| Server vs learner log-probability, same tokens | mean 0.008 to 0.017 nats/token, largest 0.39 | mean 0.012 to 0.015, largest 0.50 |
| Importance ratio per span | 0.71 to 1.47; 6 to 21 of ~7,500 spans clipped | 0.61 to 1.60; 60 to 71 of ~35,000 clipped |
| Learner peak memory | 16.5 GiB | 19.4 GiB (student server asleep: 1.4 GiB left on the card) |
| Student card while generating | 27 GiB (server 15.8 + learner 11.0) | same |
| Time per update | 84 s after the reload fix | 206 to 236 s: collect 84, teacher scoring tail 2 to 3, train 117 to 149, publish and checkpoint 2 |
| Training speed | 2,100 to 3,450 context tokens/s | 3,200 to 3,500 |
| Graded attempts | 1 of 6 resolved | 2 of 16 resolved |

Found and fixed on the GPU:

- The vLLM image starts with an empty `CUDA_VISIBLE_DEVICES`; the student server now sets it.
- vLLM's memory fraction cannot be used next to the resident learner; the KV cache size is explicit.
- vLLM's in-place LoRA reload slowed generation seven-fold (base and adapter alike) until the adapter was
  unloaded and loaded again. Publication now unloads and loads. Checked separately that this really
  switches weights: the same greedy probe gives identical log-probabilities for the same adapter after a
  swap back (difference 0.00003 or less) and different ones for the other adapter (0.046) and the base (0.07).
- With thinking off, E4B often writes prose, then the channel-close token, then the tool call; the server
  reports that prose as reasoning. These turns (12 of 47 in the first two updates) are now aligned as
  reasoning turns instead of being excluded.
- SGLang returns no log-probability for the token at `logprob_start_len`; scoring starts one token early.

Remaining exclusions in the group-of-eight run (10 of 187 calls): tool arguments written out of key order
(5), malformed tool arguments (4), text after a tool call (1). They are counted, not trained on.

Not verified:

- Anything about learning: five updates say nothing about whether solve rate improves. The loss and the
  score gap moving in a few updates is not evidence either.
- Long runs: memory growth and behaviour after many sleep/wake cycles. Disk, measured over two updates:
  about 12 MB of records per update and 0.55 to 0.8 GB per kept checkpoint (one per hour by default, about
  20 updates), so roughly 4 to 5 GB per 100 updates.
- A sequence too long for the learner's memory is skipped and counted (`oom_sequence_tokens`); none occurred.
- Whether training on rollouts 2 to 4 updates old learns as well per update as the synchronous loop. The
  clipped-span count grows with lag and as the adapter moves further from zero; watch `ratio_clipped_spans`
  and lower `--wave-ahead` if it climbs past a few percent.
- `--max-behavior-gap` stays at 0.1 nats per token, about six times the measured mean.
