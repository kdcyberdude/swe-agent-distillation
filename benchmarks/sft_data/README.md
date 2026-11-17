# External SFT data

The replacement reasoning-preserving corpus follows the
[competition SFT contract](competition_contract.md), dated November 8, 2026.
Its v5 conversion/native replay supersedes the omitted-reasoning and sampled-action
recipes described below. Historical outputs and pinned workers remain unchanged.

The [November 9 launch guide](../../docs/explainers/e4b-training-launch-2026-11-09.md)
records the active full rebuild, dataset checks, and exact fresh-start/resume
commands for the new two-epoch E4B run.

Prepare external software-engineering traces for Gemma while holding all 129 IDs in [`task_ids.json`](../task_ids.json) out of this SFT effort. The older `resum_task_splits.json` belongs to a separate experiment; do not import its protected tasks, rollouts, patches, or summaries into this corpus.

## Admission and supervision

- `admission.py` checks IDs, repository aliases, issue/PR numbers, commits, exact issue/title/patch matches, and protected prompt content. Split by whole repository and deduplicate overlapping source tasks before sampling.
- `build_seed.py` pins NVIDIA Open-SWE-Traces shards and requires successful Python traces with usable per-repository licenses. Published resolution labels have not been independently regraded locally; keep provenance review before expanding sources.
- `audit_similarity.py` adds a lexical near-duplicate screen against protected issue text. This is not proof against paraphrases or copied code fragments.
- `prepare_windows.py` uses the local Gemma tokenizer/template. Each row's `loss_start` marks the final assistant message target, including its tool call. Set earlier labels to `-100`; prior assistant/tool history is conditioning, not additional supervised targets.
- Preserve exact token/mask/source hashes and the recorded dropped-history count. Teacher reasoning fields and reference fixes are not copied into SFT rows.
- `sample_epoch.py` accepts optional feedback only from the external validation split, bound to its SHA-256. Protected evaluation outcomes must not drive this adaptive training loop.

The [evaluation taxonomy](../eval_129_taxonomy.md) and [dataset inventory](../training_dataset_inventory.md) are optional coverage/source references. Taxonomy labels derived from reference metadata are aggregate planning aids, not admissible task-level training inputs.

## Rebuild

Run from the repository root. Builders with inline dependencies use `uv`; tokenizer preparation uses the existing benchmark environment. Downloaded traces, large JSONL files, and their reports stay under ignored `data/sft_seed/`. The seed builder may download its pinned source shards.

```sh
uv run --no-project benchmarks/sft_data/build_seed.py --output data/sft_seed
uv run --no-project benchmarks/sft_data/audit_similarity.py \
  --train data/sft_seed/train.jsonl --validation data/sft_seed/validation.jsonl \
  --report data/sft_seed/near_duplicate_report.json
uv run --no-project python benchmarks/sft_data/sample_epoch.py \
  --train data/sft_seed/train.jsonl --validation data/sft_seed/validation.jsonl \
  --output data/sft_seed/epoch_000.jsonl --report data/sft_seed/epoch_000_report.json
uv run --no-project --python benchmarks/.venv/bin/python python benchmarks/sft_data/prepare_windows.py \
  --input data/sft_seed/epoch_000.jsonl --output data/sft_seed/epoch_000_windows.jsonl \
  --report data/sft_seed/epoch_000_windows_report.json
uv run --no-project --python benchmarks/.venv/bin/python python benchmarks/sft_data/prepare_windows.py \
  --input data/sft_seed/validation.jsonl --output data/sft_seed/validation_windows.jsonl \
  --report data/sft_seed/validation_windows_report.json
```

Inspect the generated reports for source revisions, admitted/rejected counts, split identity, token lengths, hashes, and mask checks. Historical category-pilot reports and source screens remain local records; their old counts do not describe a newly rebuilt corpus.

## Train and evaluate

Use the [training-performance entrypoints](../training_perf/README.md) for SFT. `resum_training.py` is segmented GRPO and does not implement this SFT supervision contract. Validate on external held-out tasks; teacher-forced NLL is an early diagnostic, not proof of agent task improvement.

Freeze checkpoint, prompt, harness, decoding, and sampling policy before the protected 129-task evaluation. Repeated selection against those outcomes turns the holdout into development data even without gradient exposure. Report strict grader results separately from environment-exclusion results.

## E4B ADK distillation

`build_adk_distillation.py` prepares a separate, pinned NVIDIA mini-SWE-agent corpus from **Qwen3.8-Flash-Next, xhigh**. `e4b_distillation_source.json` fixes the revision and both shard hashes. The builder requires published successful Python trajectories, permissive repository licenses, unambiguous single Bash actions and an exact terminal submission marker. It excludes all protected repositories, deduplicates source tasks and splits by repository. Reference/model-patch metadata is projected out of the Parquet reader. Publisher success labels are not locally replayed verification.

`adk_distillation.py` maps Bash actions to `run_command`, `/testbed` paths to `/workspace`, and the terminal marker to `submit_patch`. Historical observations remain teacher conditioning, not invented ADK responses. Unsupported protocols are rejected. Teacher reasoning fields are omitted. This teaches action behavior; it does not teach the other native file tools merely because their schemas are available.

`prepare_adk_windows.py` uses the exact E4B tokenizer and task-free declarations of the six official tools. It keeps complete prefixes, rejects windows over 32,768 combined tokens and records exact masks/hashes. Targets can use the remaining combined context; the historical 8,192-target cap has been removed. It never drops history to manufacture a fitting example. These complete-prefix windows do not reproduce the host compactor's summaries.

The `adk-native-prefix-v2` serialization uses the actual inference generation prefix. After a tool result, it supervises an empty thought-channel closure before the action rather than inserting teacher reasoning. The trainer rejects earlier serialization. This mode is opt-in in the shared window helper; the older corpus workflow keeps its existing behavior.

Example preparation, with new artifact directories and the benchmark Python environment:

```sh
uv run --no-project --python /home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python \
  --with pyarrow==22.0.0 --with huggingface-hub==1.33.0 \
  python benchmarks/sft_data/build_adk_distillation.py \
  --repository-root /home/kd/Desktop/proj/gemma_swe \
  --system-prompt benchmarks/official_adk/profiles/e4b-skills/validated-workflow/prompts/system.md \
  --cache /alex/gemma_swe_artifacts/NEW/hf-cache \
  --output /alex/gemma_swe_artifacts/NEW/corpus
uv run --no-project --python /home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python \
  python benchmarks/sft_data/prepare_adk_windows.py \
  --repository-root /home/kd/Desktop/proj/gemma_swe \
  --corpus /alex/gemma_swe_artifacts/NEW/corpus \
  --tokenizer /alex/gemma_swe_artifacts/models/gemma-4-e4b-it-qat-w4a16-ct \
  --tools /alex/gemma_swe_artifacts/e4b_distillation_20261106/adk-tools.json \
  --output /alex/gemma_swe_artifacts/NEW/windows
```

The repository root supplied to preparation must contain the canonical index and local task file. Tool declarations must come from a generic official-tool fixture, not a protected task request. Run the existing lexical similarity audit as an additional holdout screen. Use [`e4b_distill.py`](../training_perf/e4b_distill.py) only through the UUID-leased launcher; it dequantizes the exact CT checkpoint to a frozen BF16 training base and exports a standard rank32 PEFT adapter. The original CT model remains the serving base. The [research and measured pilot report](../../docs/optimize/e4b-distillation-research.md) distinguishes short training, long-context fit, serving compatibility and task accuracy.

```sh
uv run --no-project --python benchmarks/.venv/bin/python --with pytest python -m pytest benchmarks/sft_data
```

## Multi-teacher actions with E4B compaction

This supersedes the first-source, complete-prefix pilot above. `e4b_multiteacher_sources.json` pins fifteen public Parquet files from NVIDIA Open-SWE-Traces, mini-coder and the JetBrains GPT-5.2/GPT-5-mini router. `build_multiteacher.py` downloads missing files without credentials, verifies bytes/hashes, projects out reference/model-patch columns, admits only publisher-successful episodes with at most200 actions, and samples by task family and teacher. It holds out every canonical task and its entire repository, deduplicates tasks and splits external validation by repository. Publisher success is not local verification of a converted trajectory. MIT dataset licenses for mini-coder/JetBrains do not certify each underlying repository's license.

`build_curriculum.py` selects from a larger candidate census while preserving its repository split. Nine target families receive90% of the desired task mixture and general repair10%; teacher counts are balanced within each family. Scarce families cap out at available unique tasks, with explicit shortfalls in `report.json`. Coverage of broad families does not certify matching all29 subsystems, APIs or difficulty levels. The current expanded selection contains2,400 training and300 validation tasks;31.7% of training tasks remain general repair because targeted sources are scarce. Rerun the lexical similarity audit on every selected corpus.

`mini-bash-to-adk-v4` strips recognized source harness instructions, maps known workspace roots, preserves recorded observations and clears source-specific submission narration. NVIDIA's legacy `patch.txt` artifact is removed by a status-preserving wrapper around the last shell action before native submission. The cleanup action is included among the selected supervision targets. The converter rejects issues where `patch.txt` itself is the task, rather than guessing. No public command executes during conversion or replay.

```sh
uv run --no-project --python /path/to/benchmark/python --with pyarrow==22.0.0 --with huggingface-hub \
  python benchmarks/sft_data/build_multiteacher.py \
  --manifest benchmarks/sft_data/e4b_multiteacher_sources.json \
  --downloads /alex/gemma_swe_artifacts/NEW/downloads \
  --repository-root /path/to/data-and-canonical-index-checkout \
  --system-prompt benchmarks/official_adk/profiles/e4b-skills/competition-context/prompts/system.md \
  --output /alex/gemma_swe_artifacts/NEW/corpus --max-tasks 2400
```

`replay_adk_compaction.py` uses the actual organizer ADK Runner, event selection and summary prompt: trigger14,336, interval15, overlap2, retention5. Historical actions are forced; tool calls return their recorded observations. Only summary calls use inference. **Serve the original E4B QAT model for this preparation; the trained E4B adapter must also perform compaction during evaluation.** Summary requests match the compiled profile's thinking16,384 setting and omit an output cap. Offline E4B target generation adds factuality guidance; the student window retains only the unchanged native prompt. This distills the guided E4B behavior into the adapter rather than changing the deployment compactor. Stronger models supply the recorded coding actions, not runtime assistance.

Native ADK exposes text parts to the summarizer, omitting tool-call/result payloads. Where its selected input is exactly the preceding summary with no new text, the offline target carries that summary forward unchanged; this target is labeled separately from a generated summary. Requests for missing history, incomplete generations and oversized input/target pairs quarantine the episode. This is a causal training target policy, not a replacement deployment compactor. Neither natural completion nor these checks establish factual summary accuracy.

The20-taskv9 screen passed exact task/summary retention but caught a false claim that a patch had been submitted while the visible narration only planned submission. Thev10 screen exposed additional erased pending checks. Both were rejected before full replay or SGD. Offline guidance now states that compaction precedes `submit_patch` and requires a final active `Pending action:` field. Validation rejects missing/none/done handoffs and obvious positive agent/patch submission claims, while allowing negated/future statements and ordinary HTTP-request submissions. An invalid target receives one corrective retry with the same E4B; persistent failures quarantine the episode. Every rejected response and retry remains in provider logs. These bounded lexical checks do not certify every factual claim or replace the local summary screen.

```sh
# In the pinned organizer environment, with an exclusively leased local E4B server:
python benchmarks/sft_data/replay_adk_compaction.py \
  --corpus /alex/gemma_swe_artifacts/NEW/corpus --tokenizer /path/to/original-e4b \
  --tools /path/to/task-free-official-tool-declarations.json \
  --repository-root /path/to/data-and-canonical-index-checkout \
  --output /alex/gemma_swe_artifacts/NEW/replay/shard-0 \
  --model gemma-4-e4b-it-qat-w4a16-ct --url http://127.0.0.1:8000 \
  --shard-count 4 --shard-index 0 --concurrency 8 --summary-thinking
```

Run all four shard indexes against the same source-pinned corpus/server. Each episode retains native events, exact template tokens/masks, complete/quarantined receipts, and summary requests/responses. Restarting identical configuration resumes completed receipts; interrupted partial evidence stays quarantined. Nothing is truncated or silently dropped to fit. Each `adk-compaction-native-v4` window is at most32,768 combined tokens and supervises one action or summary, including a continuation after every compaction. A single oversized observation can still exceed the native host's window; this pipeline does not claim every source trajectory is convertible.

The organizer stores the original issue in session state as `problem_description`. Both current context profiles inject `{problem_description}` and optional `{hints?}` into the persistent instruction on every actor request, through native ADK interpolation. Replay seeds that same state and checks the rendered actor prefix contains the original task and latest summary after compaction. Every saved action records `actor_context`; the trainer rejects earlier serializations and missing retention flags. Native CPU tests use the real organizer Runner over repeated compactions, with literal braces in the task and recent tool-result markers. A separate actual-compiler check verifies optional hints. Oldv3 continuations already contained summaries in arrays of text parts; the change adds verbatim task retention rather than repairing absent summaries.

[`e4b_compaction_lora.py`](../training_perf/e4b_compaction_lora.py) trains only complete replay episodes. It retains exact published CT INT4 weights with Unsloth's packed loader, rank32/alpha32 on all seven text projections, AdamW8bit, LR2e-5, weight decay0.001, warmup5, linear decay, effective batch4, microbatch1 and three epochs. This follows the Unsloth E4B text notebook with the user's rank override, its recommended lower learning rate for long runs, and native32K masked windows. Each epoch visits every admitted window exactly once; batches do not cross epoch boundaries and the scheduler spans all three epochs. Only target tokens contribute to the objective; accumulation is weighted by target count. Checkpoints contain adapter, optimizer, RNG and source/data/recipe hashes. `--stop-after-steps` supports a bounded continuation check without changing the planned scheduler. Run through the UUID lease launcher and retain external validation, capacity and serving qualification before a full task comparison. The first measured short run is implementation evidence, not an accuracy result.

The learner selects deterministic training kernels and sets its cuBLAS workspace policy before loading the model; independently started controls otherwise diverged before resume. `--full-validation` evaluates every external validation window before training and at each epoch boundary. `--validation-interval 500 --checkpoint-steps 500` adds a fixed family/kind panel and intermediate checkpoints; epoch checkpoints are always saved. Panel selection prioritizes distinct tasks; reports include token-weighted and task-mean NLL, family, action/summary, and action compaction-depth slices. The active controller predeclares lowest external epoch-end task-mean NLL for checkpoint selection, with earlier-epoch tie breaking. Keep all three epoch checkpoints. These are teacher-forced diagnostics, not executed task accuracy. Keep the protected129 out of checkpoint and data-mixture selection.

`--tensorboard-dir /alex/gemma_swe_artifacts/RUN/tensorboard/three-epoch` writes flushed training loss, learning rate, gradient norm, processed-token speed, memory and held-out slice losses. Serve the common log directory locally with TensorBoard. Pipeline QA metrics are labeled separately and must not be presented as optimizer updates.
