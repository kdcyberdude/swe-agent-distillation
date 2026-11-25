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
| `teacher.py` | Teacher prompt rendering and forced-text scoring over SGLang `/generate` |
| `external.py` | External tasks: ordered sampler, startup preflight, per-task actors, runtime skips |
| `task_env/` | External task environments: validator, image builder, runtime bundle, actor entry point |
| `test_opd.py` | Deterministic CPU tests |
| `pipeline_test.py`, `stub_servers.py` | CPU run of the whole loop through the real harness with stand-in servers |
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
4. The student server is stopped, the teacher starts on the same card, scores each rollout (one rollout
   at a time, its calls in order, so the prefix cache covers about 80% of the tokens; scoring eight at once
   evicted each other's cache and took seven times longer), and is stopped.
5. The groups join the learner's queue. The next wave starts once at most `--wave-ahead` (default 2)
   groups are still waiting.

**Learner GPU** (`--learner-gpu`), without pause: for the oldest waiting group, accumulate the gradient
over its sequences, take one step, write adapter *k+1* (picked up by the next wave) and a full checkpoint.
`policy_lag` is the number of updates between the adapter that sampled the group and the one trained;
the importance ratio in the loss accounts for it. The server-against-learner log-probability guard
(`--max-behavior-gap`) is applied when the lag is 0. `--wave-groups 1 --wave-ahead 0` gives the
synchronous loop: no lag, slower.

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
| `checkpoints/update-NNNNNN/` | Adapter, optimizer state, update counter, RNG and sampler state, recipe, file hashes. `latest` points at the newest; every `--checkpoint-every`-th (default 10) is kept |
| `events.jsonl`, `waves.jsonl`, `status.json`, `episodes.jsonl` | One row per update / per rollout wave / current state / one row per graded attempt |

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
```

GPU smoke (two tasks per group, two updates, then one resumed update; about 15 minutes):

```sh
benchmarks/.venv/bin/python benchmarks/opd/run.py start --run /alex/gemma_swe_artifacts/opd/gpu-smoke-NAME \
  --learner-gpu GPU-1738707b-dfa6-96df-839a-a291d4272011 --rollout-gpu GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4 \
  --group-size 2 --max-updates 2 --compaction-tokens 6000
benchmarks/.venv/bin/python benchmarks/opd/run.py resume --run /alex/gemma_swe_artifacts/opd/gpu-smoke-NAME --max-updates 3
```

Sustained run:

```sh
nohup benchmarks/.venv/bin/python benchmarks/opd/run.py start --run /alex/gemma_swe_artifacts/opd/e4b-inkling-r1 \
  --learner-gpu GPU-1738707b-dfa6-96df-839a-a291d4272011 --rollout-gpu GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4 \
  >> /alex/gemma_swe_artifacts/opd/e4b-inkling-r1.log 2>&1 &
```

GPU 1 (550 W) gets the learner, the steady full load. Add `--system-prompt FILE` and/or `--overlay-dir DIR`
for the optimized harness. Stop with `kill -INT` (finishes the current update first). Resume:

```sh
nohup benchmarks/.venv/bin/python benchmarks/opd/run.py resume --run /alex/gemma_swe_artifacts/opd/e4b-inkling-r1 \
  >> /alex/gemma_swe_artifacts/opd/e4b-inkling-r1.log 2>&1 &
```

Resume reads the saved options; any option given again overrides it (`--pool` to add tasks, `--lr`,
`--group-size`, `--wave-groups`, `--wave-ahead`). Groups collected but not yet trained are set aside
(`groups/gNNNNNN-aborted-*`) and their tasks drawn again from the saved sampler state.

### External tasks and a fixed training order (`external.py`, `task_env/`)

Validate external tasks first (no GPU; at most `--workers` containers of 2 CPUs / 8 GiB on `--cpus`, no
network; resumable, one row per attempt in `/alex/gemma_swe_artifacts/opd_tasks_20261125/env/status.jsonl`):

```sh
python3 benchmarks/opd/task_env/bundle.py            # once: the ADK runtime bundle mounted into task images
python3 benchmarks/opd/task_env/build_rows.py --pool /alex/gemma_swe_artifacts/opd_tasks_20261125/v2/work/pool.jsonl  # anaconda pyarrow fails: use the external_eval venv
python3 benchmarks/opd/task_env/validate.py --order /alex/gemma_swe_artifacts/opd_tasks_20261125/v2/work/train_order_preview.jsonl \
  --images /alex/gemma_swe_artifacts/opd_tasks_20261125/v2/candidates.jsonl --recipes published_image openswe_dockerfile \
  --retry --after-batch 'python3 -I /alex/gemma_swe_artifacts/opd_tasks_20261125/v2/order.py'
```

Environments are used the official way only. A task with a published image (SWE-rebench, V2, SWE-Gym) is
checked on that image as published; an OpenSWE task on its Dockerfile, built by `task_env/build_env.py`
unmodified on OpenSWE's `openswe-python-X.Y` base (a Dockerfile that needs Alibaba's internal mirror fails as
published and is skipped). Nothing is cleaned or fixed per task: a task that fails a check is skipped with
its reason and never checked again; only infrastructure failures are retried (three times, with backoff; a
Docker Hub rate limit waits, builds go on). Earlier ok tasks stay ok; a task that failed only on an environment
made here earlier (`rebench_rebuild`, `training_env_derived`) is checked on its published image. Tasks are taken
by the order file's relevance (A, B, then C) and order position; relevance-C tasks are not started while
`/alex` is within `--alex-c-margin-gib` (60) of `--alex-floor-gib` (`progress.log` says so).
Every validated image is archived on /alex (`env/images/`: zstd layers stored once each by digest,
plus `<task>.json`, indexed in `index.jsonl`); training and inference load it from there and never pull, so
they need no network. Up to `--keep-gib` of validated images also stay on `/` as a hot set. Concurrent pulls
are read from `env/pull_workers` (change it while the validator runs); `env/bandwidth.jsonl` logs MB/s.
Builds and pulls are independent queues: builds (`--build-workers`) and checks share the CPU pairs of
`--cpus`, a pulled image is checked as soon as it arrives, and images of one repository are pulled back to
back.

Network failures of git, pip, apt or a pull (DNS, connection, timeouts) are retried with backoff
(`env/infra_errors.jsonl`) and never become a task's status; at start the validator appends a `requeued` row
for each earlier such failure, which clears the task for `latest_status` and `v2/order.py`. Work pauses while
`/` or `/alex` is below `--floor-gib` / `--alex-floor-gib` (`env/pauses.jsonl`). `--lent-cpus 0-23` (inside
`--cpus 0-47`) uses those CPUs only while no owner container (`inkling-actors-*`, `opd-actors-*`,
`opd-student*`, `e4b-eval-*`) runs (`env/cpus.jsonl`); `--per-pair 3` lets three builds or checks share a CPU
pair. Builds and checks run at the lowest CPU weight (`--cpu-shares 2`; run the validator under `nice -n 19`), so
the owner's work keeps priority on shared CPUs. Docker daemon errors count as infrastructure failures too.
Builds pass the standard `http_proxy` build args
(not stored in the image) to `opd-apt-cache` (apt-cacher-ng, `172.17.0.1:3142`, cache in `env/apt_cache`; image
from `env/build/aptcache/Dockerfile`). `env/progress.log` gets one line every 30 minutes (ok, failed_final,
pending_recheck, infra_retry, not_started, rate, rx, ETA). The validator never stops for a fix: each check
mounts the task_env that `env/task_env_current` points to when it starts (repoint the symlink to a new pinned
snapshot to hot-patch the checker), and task ids appended to `env/recheck.txt` join the running queues within a
minute. A background evictor removes archived validated images this validator pulled or built from `/` (latest
in the order first) whenever free space nears `--floor-gib` + 40 GiB.

Leak checks, per task, before the control and reference runs (`entry.py validate`; `leak_scan` in the status
row): only the expected mounts, read-only; the workspace's git history ends at the base commit (no other refs,
tags, reflogs or unreachable objects); no DNS or route out; after pip/uv caches are cleared, a root-side scan
of the container outside the workspace finds no copy of the task's own package (site-packages, vendored,
wheels, sdists, eggs, other `.git`) and no file holding the fix's distinctive added lines (gold and test patch
lines absent from the base tree and the problem statement). Detection only: a task with such a copy is skipped
(`own_package_copy`), never cleaned. Actors for training and inference mount only their own task's data with
the gold patch blanked, and refuse to run when `entry.py netcheck` finds network access.

Admission pipeline 2 (`pipeline: 2` in status rows): the task interpreter is the
first with pytest and venv among a repository `.venv`, the image's `PATH` and the conda `testbed` env, preferring
one that imports the task's own package; the actor probe runs on it (Python 3.5+). Files the image's build
generated in its checkout (setuptools_scm `_version.py`, in-place extensions, generated parsers, egg-info) are
copied into the workspace snapshot, untracked and listed in `.git/info/exclude`, so they never enter a diff. Tasks
admitted earlier with a cleaned own-package copy (`sanitized` in the row) are cleaned the same way by their
actors (from `leak_scan.tops`); new tasks are not cleaned. The reference check lists every failing test
(`checks.reference.failed`), not only FAIL_TO_PASS/PASS_TO_PASS ones.

Two graders (owner's rule, 2026-11-26): a task is ok when the competition verifier admits it (`grader:
competition`) or, when that fails, when the dataset's own official check does (`grader: dataset`;
`competition_reason` keeps why the verifier refused). The dataset check runs in fresh snapshot copies, without
network, from `env/tasks/grader/dataset.jsonl` (`build_rows.py --dataset-grader`): SWE-rebench v1/leaderboard and
SWE-Gym run `test_cmd` over the test patch's files (SWE-bench-fork; SWE-Gym's per-repository command) and V2 its
`test_cmd` list, parsed with `parse_log_pytest`; the reference must pass every FAIL_TO_PASS and PASS_TO_PASS test
and the empty patch must fail at least one FAIL_TO_PASS. OpenSWE runs its `eval_script`: exit 0 with the reference,
non-zero without it, and a script that applies the reference itself is rejected. The actor check and the leak scan
are the same for both; a task without pytest is checked by the dataset path only, and one whose environment has no
Python 3 with venv (Python 2) is skipped as `actor_unsupported`. Status rows carry `grader` and `test_cmd`; the
in-actor episode grade is always the competition verifier's, so for `grader: dataset` tasks it is not a solve signal.

Calibration ceiling: `task_env/calibrate.py --sample 40 --out $ENV/calibration/NAME` runs random published-image
tasks in their unmodified images with only the dataset's `install_config.test_cmd` over the test patch's files
(test patch and reference fix applied, no network); the share whose FAIL_TO_PASS and PASS_TO_PASS tests all pass
is the ceiling for the pipeline above. `--pipeline` also checks each unmodified image through `validate.py`'s check
(no status row), which separates the official verifier's stricter rules from the environment: it runs the
whole test files and fails on any failing test there, writes its own `pytest.ini` (`-p no:anyio`; a
repository's `pyproject.toml`/`setup.cfg` pytest settings such as `asyncio_mode` no longer apply), and matches
required tests by function name, so a same-named test skipped or failing elsewhere counts against it.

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
needed. With `--grow 1` the list may grow while the run trains (the validator appends to the order with
`task_env/grow_order.py`): see `EXTERNAL_TASKS.md`.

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
  about 12 MB of records per update and 0.55 GB per kept checkpoint (every 10th by default), so roughly
  7 GB per 100 updates.
- A sequence too long for the learner's memory is skipped and counted (`oom_sequence_tokens`); none occurred.
- Whether training on rollouts 2 to 4 updates old learns as well per update as the synchronous loop. The
  clipped-span count grows with lag and as the adapter moves further from zero; watch `ratio_clipped_spans`
  and lower `--wave-ahead` if it climbs past a few percent.
- `--max-behavior-gap` stays at 0.1 nats per token, about six times the measured mean.
