# On-policy distillation: Inkling-2-Mini → Gemma 4 E4B (LoRA)

The student (E4B + LoRA) runs fresh attempts at training tasks in the same ADK harness the teacher uses.
The frozen teacher scores every turn the student wrote, on the context the student saw. One optimizer
update follows each group of eight attempts. The loss needs no grading result.

**Status (2026-11-25): verified on CPU and on both RTX 5090s with the real models**, including a 29-minute
run of six updates with per-second GPU logging (see [Measured throughput](#measured-throughput)). No
sustained run has been started.

## Files

| File | Role |
| --- | --- |
| `run.py` | The loop: servers, rollout groups, teacher scoring, update, adapter publication, checkpoints |
| `trainer.py` | Learner process on the student GPU (packed INT4 E4B base + LoRA, AdamW) |
| `records.py` | Recorded model calls → teacher-scored training sequences |
| `align.py` | Student turn ↔ teacher rendering alignment |
| `loss.py` | The objective |
| `teacher.py` | Teacher prompt rendering and forced-text scoring over SGLang `/generate` |
| `external.py` | External tasks: ordered sampler, startup preflight, per-task actors, runtime skips |
| `task_env/` | External task environments: validator, image builder, runtime bundle, actor entry point |
| `test_opd.py` | Deterministic CPU tests |
| `pipeline_test.py`, `stub_servers.py` | CPU run of the whole loop through the real harness with stand-in servers |
| `report.py` | Throughput and per-GPU utilization, power and memory per phase, from a run's `events.jsonl` and `gpu.csv` |

## Models and settings actually used

| | |
| --- | --- |
| Student base | `google/gemma-4-E4B-it-qat-w4a16-ct` revision `6cd26aaa2357fb2bad8c51699a7558a4d1a965bb`, at `/alex/gemma_swe_artifacts/models/gemma-4-e4b-it-qat-w4a16-ct` (INT4 weights, BF16 activations) |
| Student training load | Unsloth `FastModel`, the published INT4 weights kept packed (no NF4 requantization), BF16 compute |
| Student serving | vLLM 0.30.0 (`gemma-swe-adk-perf:0.30.0-split-v1`), same checkpoint, LoRA loaded at run time; KV cache size given explicitly (`--student-kv-gib`, default 4 GiB = 193,606 tokens) because the learner stays resident on the same card |
| Teacher | `Inkling-2-Mini` at `/alex/gemma_swe_artifacts/models/Inkling-2-Mini` (BF16), SGLang image `lmsysorg/sglang:inkling-2-mini`, no speculative decoding (scoring only) |
| LoRA | rank 32, alpha 32, dropout 0, on q/k/v/o and gate/up/down of all 42 text decoder layers (69,763,072 parameters); embeddings, head, vision and audio untouched |
| Optimizer | `torch.optim.AdamW`, lr `2e-5` constant, no warmup or decay, betas (0.9, 0.999), eps 1e-8, weight decay 0, gradient-norm clip 1.0 |
| Sampling | temperature 1.0, top-p 1.0, top-k off, min-p 0, no penalties; server started with `--generation-config vllm` so the checkpoint's own top-k 64 / top-p 0.95 defaults do not apply; `--logprobs-mode raw_logprobs`. The harness's compaction request sends no temperature, so it gets that server default (1.0); a call with any other temperature or filter is excluded as `filtered_sampling` |
| Harness | `pi` profile (plus `--system-prompt` / `--overlay-dir`), 32,768 context, compaction at 14,336, 8,192 output cap, 200 tool calls, 60 minutes, training actor image `gemma-swe-train-env:20261123-v3` with task libraries hidden |
| Thinking | Off for the student (`--thinking-budget 0`), teacher template rendered at `--reasoning-effort 0.0`: the same setting the Inkling harness runs with |
| Group | 8 distinct tasks, one rollout each, one update per group, each group used once |
| Task pool | The 57 `optimize` tasks of `training_env_20261123/prompt_split.json`. The 53 `held_out` tasks of the 110-task pool are refused unless `--include-held-out` is given |

`run/identity.json` records hashes of every config, tokenizer and template file and the three image IDs; a
resume refuses to continue if they changed. `run/launches.jsonl` records source hashes, options and the
agent YAML of every launch.

## The loop

1. The student server holds adapter version *k* (version 0 is a fresh LoRA with B = 0, served through the
   same LoRA path as every later version).
2. The sampler draws 8 distinct tasks: shuffled passes over the pool, state saved in every checkpoint,
   tasks added to the pool file join the pass under way.
3. Each task gets one rollout in its own workspace. An attempt is ready as soon as its agent returns;
   grading continues on CPU in the background and only feeds `episodes.jsonl`.
4. Each rollout is scored by the teacher (rollouts in parallel, calls of one rollout in order so the
   teacher's prefix cache is reused).
5. The student server is put to sleep (frees the GPU), the learner accumulates gradients over the group's
   sequences and takes one step.
6. Adapter *k+1* is written, the server wakes, unloads the old adapter, loads the new one under the same
   name, drops its prefix cache, and must report the new adapter path. A full checkpoint is written.
   (vLLM's in-place reload is not used: it left the server at 19 instead of 141 tokens/s per stream.)

Unsuccessful and budget-cut attempts are trained on. A call is left out only when its record cannot be
trained on correctly; every reason is counted per update in `events.jsonl` (`excluded_calls`):
`missing_token_ids`, `logprob_count`, `filtered_sampling`, `truncated_turn` (cut by the output limit),
`parse_mismatch`, `unsorted_tool_args`, `text_after_tool_call`, `tool_call_syntax`, `tool_args_syntax`,
`teacher_render_mismatch`, `teacher_context_overflow`, and a few internal consistency checks.

## Data layout (`/alex/gemma_swe_artifacts/opd/RUN/`)

| Path | Content |
| --- | --- |
| `tasks.json` | Task manifest: id, repository, base commit, statement hash, actor image, first update it was offered |
| `actor/episodes/TASK__uNNNNNN_x/` | One attempt: every request and full response with the server's prompt and output token IDs and sampled-token log-probabilities (`provider_logprobs.jsonl[.gz]`), ADK events with tool results and compaction events, trajectory, patch, grading result |
| `groups/gNNNNNN/group.json` | Policy version, tasks, sampler state before the draw, per-episode alignment statistics, the step's diagnostics |
| `groups/gNNNNNN/examples/*.json` | What was trained on: token sequences, supervised regions, behaviour log-probabilities, span assignment, teacher span log-probabilities, span weights |
| `adapters/vNNNNNN/` | Served adapter and its predecessor |
| `checkpoints/update-NNNNNN/` | Adapter, optimizer state, update counter, RNG and sampler state, recipe, file hashes. `latest` points at the newest; every `--checkpoint-every`-th (default 10) is kept |
| `events.jsonl`, `status.json`, `episodes.jsonl` | One row per update / current state / one row per graded attempt |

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
- No advantage normalization, no reward, no teacher takeover, no top-k distribution loss.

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
`probe_kl_per_token` (with `--probe DIR`, a directory of `groups/gNNNNNN/examples` from another run started
from the same adapter, evaluated every `--probe-every` updates; also `probe.jsonl`). `gpu.csv` holds one
line per GPU per second: time, UUID, utilization, memory, power.

`behavior_logp_gap_mean` is also a guard: above `--max-behavior-gap` the update is refused and the run
stops, because the server and the learner then disagree about the policy (wrong adapter, wrong context
or a backend problem).

## Measured throughput

Run `/alex/gemma_swe_artifacts/opd/perf-3` (2026-11-25): default settings, groups of 8, six updates in
28.8 minutes, the fixed probe evaluated after every update. `report.py RUN` prints this from any run.

| | Student GPU (GPU 1, 550 W limit) | Teacher GPU (GPU 0, 425 W limit) |
| --- | --- | --- |
| Holds | vLLM student server and the learner | SGLang teacher |
| Overall | 93% utilization, 405 W, 27.1 GiB peak | 5% utilization, 53 W, 31.4 GiB (18 GiB weights, rest cache pool) |
| Collect phase (98 s per update) | 92%, 266 W, 27.0 GiB | 12%, 97 W |
| Train phase (143 s per update) | 95%, 479 W, 21.0 GiB mean, learner peak 21.3 GiB | 0% |

| | |
| --- | --- |
| Student generation | 459 generated tokens/s over the collect phase, 8 rollouts in parallel, 110 model calls and 45,000 generated tokens per update |
| Student training | 3,437 context tokens/s (264 supervised tokens/s) |
| Teacher scoring | 42,500 tokens per update, done as each rollout finishes; 2.2 s left after the last rollout |
| Update time | 245 s without the probe (288 s with it every update): 14.7 updates and 117 rollouts per hour |
| Calls trained on | 616 of 660 |
| Probe (fixed examples from another run, never trained on; importance-weighted reverse-KL estimate per token) | 0.5064, 0.5050, 0.5047, 0.5028, 0.4996, 0.4944, 0.4882 after updates 0 to 6 |
| Graded attempts | 5 of 48 resolved |

Why the teacher GPU is nearly idle: the teacher only scores what the student wrote, one forward pass per
student call, about two seconds of work per update. Student generation or training cannot move to that
card because no two of the three models fit on one 32 GiB card while both work: teacher 20.5 GiB at its
smallest, student server 12.8 to 15.8 GiB, learner 11 GiB idle and up to 21.3 GiB training. That is also
why the student server sleeps while the learner trains. A third GPU (24 GiB is enough for the student
server) would let rollouts for the next update run during training.

Tried and not kept:

- Bigger training batches (`--batch-tokens`, off by default). Measured on one real group of 460,377 tokens:
  one sequence per pass 3,515 tokens/s at 19.0 GiB; batches of 24,000 padded tokens 3,343 tokens/s at
  22.1 GiB; 36,000 tokens 3,347 tokens/s at 28.2 GiB. The card is already compute-bound.
- Computing shared context once per rollout as a prefix tree (`--pack-tokens`, off by default). It cuts the
  training input 2.5 to 3.1 times and matches the plain computation (startup check `tree_gate`), but the
  training stack's fast sliding-window attention only handles plain causal masks; with tree masks the
  backward pass is about ten times slower.
- vLLM's LoRA path costs 35% per stream (141 against 219 tokens/s on the base model). Serving merged
  weights instead would need 6 GiB more next to the resident learner and does not fit.

Rollout time is model time (tool calls are under 5% of it) and the server has spare capacity at 8 parallel
rollouts: more rollouts per update (`--group-size`) cost little collection time, but training time grows in
proportion, so rollouts per hour rise about 20% at 16 while updates per hour halve.

## Commands

All from the repository root. GPU UUIDs: `GPU-1738707b-dfa6-96df-839a-a291d4272011` and
`GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4`. Both must have no compute owner; the run takes the UUID leases.

CPU tests:

```sh
PYTHONPATH=/alex/gemma_swe_artifacts/e4b_compaction_sft_20261106/deps:/alex/gemma_swe_artifacts/e4b_distillation_20261106/deps \
  uv run --no-project --python benchmarks/.venv/bin/python --with pytest python -m pytest benchmarks/opd -q
benchmarks/.venv/bin/python benchmarks/opd/pipeline_test.py     # ~10 minutes, Docker, no GPU
```

GPU smoke (two tasks per group, two updates, then one resumed update; about 15 minutes):

```sh
benchmarks/.venv/bin/python benchmarks/opd/run.py start --run /alex/gemma_swe_artifacts/opd/gpu-smoke-NAME \
  --student-gpu GPU-1738707b-dfa6-96df-839a-a291d4272011 --teacher-gpu GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4 \
  --group-size 2 --max-updates 2 --compaction-tokens 6000
benchmarks/.venv/bin/python benchmarks/opd/run.py resume --run /alex/gemma_swe_artifacts/opd/gpu-smoke-NAME --max-updates 3
```

Sustained run:

```sh
nohup benchmarks/.venv/bin/python benchmarks/opd/run.py start --run /alex/gemma_swe_artifacts/opd/e4b-inkling-r1 \
  --student-gpu GPU-1738707b-dfa6-96df-839a-a291d4272011 --teacher-gpu GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4 \
  >> /alex/gemma_swe_artifacts/opd/e4b-inkling-r1.log 2>&1 &
```

Add `--system-prompt FILE` and/or `--overlay-dir DIR` for the optimized harness. Stop with `kill -INT`
(finishes the current update first). Resume:

```sh
nohup benchmarks/.venv/bin/python benchmarks/opd/run.py resume --run /alex/gemma_swe_artifacts/opd/e4b-inkling-r1 \
  >> /alex/gemma_swe_artifacts/opd/e4b-inkling-r1.log 2>&1 &
```

Resume reads the saved options; any option given again overrides it (`--pool` to add tasks, `--lr`,
`--group-size`). An interrupted group is set aside and collected again with the same tasks and adapter.

### External tasks and a fixed training order (`external.py`, `task_env/`)

Validate external tasks first (no GPU; at most `--workers` containers of 2 CPUs / 8 GiB on `--cpus`, no
network; resumable, one row per attempt in `/alex/gemma_swe_artifacts/opd_tasks_20261125/env/status.jsonl`):

```sh
python3 benchmarks/opd/task_env/bundle.py            # once: the ADK runtime bundle mounted into task images
python3 benchmarks/opd/task_env/build_rows.py --pool /alex/gemma_swe_artifacts/opd_tasks_20261125/v2/work/pool.jsonl  # anaconda pyarrow fails: use the external_eval venv
python3 benchmarks/opd/task_env/validate.py --order /alex/gemma_swe_artifacts/opd_tasks_20261125/v2/work/train_order_preview.jsonl \
  --images /alex/gemma_swe_artifacts/opd_tasks_20261125/v2/candidates.jsonl --recipes published_image openswe_dockerfile none \
  --retry --after-batch 'python3 -I /alex/gemma_swe_artifacts/opd_tasks_20261125/v2/order.py'
```

Published images are pulled; OpenSWE Dockerfiles and tasks without a recipe are built by
`task_env/build_env.py` (shared `openswe-python-X.Y` bases; recipe-less tasks derive the training actor
image). Every validated image is archived on /alex (`env/images/`: zstd layers stored once each by digest,
plus `<task>.json`, indexed in `index.jsonl`); training and inference load it from there and never pull, so
they need no network. Up to `--keep-gib` of validated images also stay on `/` as a hot set. Concurrent pulls
are read from `env/pull_workers` (change it while the validator runs); `env/bandwidth.jsonl` logs MB/s.

Train on them in order:

```sh
benchmarks/.venv/bin/python benchmarks/opd/run.py start --run /alex/gemma_swe_artifacts/opd/NAME ... \
  --task-source /alex/gemma_swe_artifacts/opd_tasks_20261125/env/tasks \
  --train-order /alex/gemma_swe_artifacts/opd_tasks_20261125/v2/train_order.jsonl [--train-order-2 FILE]
```

`--task-status` (default the file above), `--task-runtime`, `--task-cpus 2`, `--task-memory-gib 8` and
`--image-floor-gib 250` tune the per-task actors. Groups are taken in file order (epoch 2 on uses
`--train-order-2` when given); resume continues at the saved position. At startup every task of the order is
checked; those that cannot run are written to `RUN/skipped.jsonl` and named in a WARNING. A task whose
environment fails during collection (image load, container start, actor not ready) is skipped with a WARNING
(`stage: runtime` in `skipped.jsonl`) and replaced by the next task of the order. Images of the next tasks
are loaded from their archives in the background, and images the run loaded are removed once no longer
needed.

Inference and evaluation on the same tasks (`benchmarks/official_adk/inkling_rollouts.py`): add
`--task-source /alex/gemma_swe_artifacts/opd_tasks_20261125/env/tasks --task-status
/alex/gemma_swe_artifacts/opd_tasks_20261125/env/status.jsonl [--task-order FILE]`; each validated task runs in
its own actor as above (without `--task-status`, `--task-source` keeps its meaning: a task directory run in
the shared actor). CPU smoke of that path (no GPU, `stub_model.py` scripts the model):

```sh
taskset -c 40-47 python3 benchmarks/official_adk/inkling_rollouts.py --stub-model --network opd-smoke-net \
  --output /alex/gemma_swe_artifacts/opd_tasks_20261125/smoke/NAME --task-source .../env/tasks \
  --task-status .../env/status.jsonl \
  --task-order ORDER --rollouts 1 --concurrency 2 --cpu-count 4 --task-minutes 10
```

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

CPU, whole loop (`pipeline_test.py`, last run `/alex/gemma_swe_artifacts/opd/pipeline-test-20261125T145028`): the real ADK harness
and training actor image, three tasks, groups of two, scripted student turns in real Gemma syntax, tiny
random models for both servers and the learner. Two updates, stop, resume, third update. Result: all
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
  about 12 MB of records per update and 0.55 GB per kept checkpoint (every 10th by default), so roughly
  7 GB per 100 updates.
- A sequence too long for the learner's memory is skipped and counted (`oom_sequence_tokens`); none occurred.
- The teacher GPU is nearly idle (scoring takes seconds per group) and the student GPU alternates between
  generating and training. Collecting the next group on the teacher's card while the learner trains would
  raise utilization but makes rollouts one adapter version stale; not implemented.
- `--max-behavior-gap` stays at 0.1 nats per token, about six times the measured mean.
