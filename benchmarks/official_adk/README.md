# Official ADK reference and local time benchmarks

The preserved `organizer.ipynb` and `organizer-kernel-metadata.json` come from the [organizer's Getting Started notebook](https://www.kaggle.com/code/ryanholbrook/getting-started-gemma-4-developer-agent), downloaded on 2026-10-15. `source-lock.json` records source hashes, all 41 wheel filenames/versions, and four inspected wheel hashes.

Every agent profile runs through the organizer's ADK/compiler/evaluator packages. The competition launcher does not dispatch to standalone Mini-SWE, Live-SWE, Codex, Claude Code or Pi. **It remains a local benchmark with different hardware and timing from private competition evaluation.** The complete public file listing (524 files) did not contain the guide's `scripts/inference.py` or `scripts/metric.py`; the separate evaluation dataset returned HTTP 403. Neither the hidden tasks nor exact private scoring environment can be certified here.

## What can be submitted

The official `HARNESS_README.md` section 2 requires a declarative ADK agent, not a custom Python agent entrypoint. Agent instructions, registered tool selection, supported ADK workflows, skills, generation settings and permitted LoRA adapters can change. The host's additional task prompt, tool implementations, model-call loop and `App` compactor are outside that submission contract.

`--agent-profile` selects an ADK configuration:

| Profile | ADK configuration |
| --- | --- |
| `pi` (default) | One `LlmAgent` with pi's default coding-agent system prompt, `read_file`, `run_command`, `edit_file`, `write_file` and `submit_patch`; no adapters or subagents |
| `starter` | Organizer's sample agent, including its tools, analyzer and dummy adapters |
| `mini-swe` | One `LlmAgent`, a shell-focused repair prompt, `run_command` and `submit_patch`; no adapters or subagents |
| `custom` | Your declarative agent directory supplied with `--submission-dir` |

The `pi` profile adapts the default system prompt of [pi's coding agent](https://github.com/badlogic/pi-mono/blob/780bf31fcaeb252fa9b68df3964c735eae75bde3/packages/coding-agent/src/core/system-prompt.ts) (preamble, tool snippets and tool guidelines) to the host's ADK tools, plus ADK rules for `/workspace`, separate shells and `submit_patch`. Its prompt is [profiles/pi/system.md](profiles/pi/system.md). It does not run pi itself. pi's own compaction (a structured Goal/Progress/Next Steps checkpoint keeping about 20K recent tokens) cannot be submitted: context compaction is configured on the host `App`, so this profile uses the same organizer compactor and default prompt as every other profile. Generation settings and budgets match `mini-swe`.

Both profiles set `max_output_tokens: 8192` rather than the host default of 16,384. The scorer's vLLM 0.19.1 rejects any request whose prompt exceeds `32768 - max_output_tokens` ("This model's maximum context length is 32768 tokens. However, you requested 16384 output tokens…"). It only clamps the output dynamically when no limit is sent, and the host always sends one. With 16,384, 15/45 and 13/45 E4B holdout episodes hit that rejection; the 8,192 candidate runs had none. Across 441 Inkling episodes under the same compaction, 8,192 left 0.5% of episodes with an over-long prompt and 2.3% with one truncated reply.

The `mini-swe` profile adapts the inspect/reproduce/edit/verify workflow from [Mini-SWE's pinned benchmark prompt](https://github.com/SWE-agent/mini-swe-agent/blob/04d809ceab9df28f9adaed044884180159172930/src/minisweagent/config/benchmarks/swebench.yaml). It uses `/workspace`, native ADK function calls, offline dependencies and `submit_patch`. It does not import Mini-SWE, execute Markdown command blocks or use Mini-SWE's local context manager. Its prompt is [profiles/mini-swe/system.md](profiles/mini-swe/system.md); you may edit it or supply your own ADK submission. This is an adaptation, not an upstream Mini-SWE integration or a claim of equivalent task performance.

## Run locally

The default cohort is **all 129 tasks in local `data/tasks.jsonl` order**, preserving canonical numbers from `benchmarks/task_ids.json`. The default whole-run budget is **60 minutes**. One model uses physical GPUs **0–5**, with **TP=2 × PP=3**; GPU6 is excluded. Tasks run sequentially until the deadline or the cohort is exhausted.

From the repository root, prepare a new bundle:

```sh
uv run --no-project benchmarks/official_adk/prepare.py --local \
  --agent-profile mini-swe --no-competition-settings \
  --context-length 32768 --compaction-tokens 24576 \
  --max-tool-calls 200 --max-turns 800 \
  --output /alex/gemma_swe_artifacts/adk-mini-swe-31b-24k
```

Preparation writes files without starting inference. Run the prepared bundle with any runtime overrides:

```sh
bash /alex/gemma_swe_artifacts/adk-mini-swe-31b-24k/run-local.sh \
  --agent-profile mini-swe --minutes 60 \
  --model gemma-4-31b-it-qat-w4a16-ct \
  --context-length 32768 --compaction-tokens 24576 \
  --max-tool-calls 200 --max-turns 800 --no-competition-settings
```

Select a different ADK configuration with the same runtime and grader:

```sh
bash /alex/gemma_swe_artifacts/adk-mini-swe-31b-24k/run-local.sh --agent-profile starter
bash /alex/gemma_swe_artifacts/adk-mini-swe-31b-24k/run-local.sh \
  --agent-profile custom --submission-dir /absolute/path/to/agent
bash /alex/gemma_swe_artifacts/adk-mini-swe-31b-24k/run-local.sh --help
bash /alex/gemma_swe_artifacts/adk-mini-swe-31b-24k/run-local.sh --dry-run
```

Each invocation creates a new `runs/TIMESTAMP-ID/` directory. Earlier runs are retained. The launcher downloads the organizer wheelhouse if needed, builds an isolated vLLM 0.19.1 image, and launches the server. It does not modify existing Python environments or downloaded models/data. It needs Docker with NVIDIA support, configured Kaggle access, and GPUs0–5 allocated to the workload.

The server listens only through a localhost-published port. ADK evaluates inside the serving container with the official subprocess sandbox. Model/data/submission inputs are mounted read-only. This local arrangement differs from the offline Kaggle reference container.

## Submission archive

Preparation writes `pi-submission/` and `mini-swe-submission/`. With `--agent-profile pi` (the default) or `mini-swe`, it also writes that profile's `submission.zip`. The ZIP has `agent.yaml`, `eval_config.yaml` and `prompts/system.md` at their submission-relative paths. Submit that archive through the competition's submission flow; it contains the agent, not this benchmark controller or task predictions. Preparation does not upload it.

Each actual run also validates its copied submission with the official validator and writes `runs/TIMESTAMP-ID/submission.zip` before serving. This version includes runtime generation overrides and the per-task operational budgets actually used, and is the archive to retain if those were changed. Whole-benchmark minutes, physical GPU allocation, local compaction overrides and the output-budget guard are not agent submission settings and are excluded. A custom `--submission-dir` takes precedence over the built-in profile and is reported as `custom`.

## Submission packager

`pack_submission.py` turns a declarative submission directory plus an optional PEFT LoRA into the Kaggle
`submission.zip`. It never submits. The owner uploads the archive; see the
[submission-day checklist](SUBMISSION_DAY.md). Kaggle takes the ZIP as a direct file upload: `agent.yaml` at the
archive root and adapters under `adapters/<name>/`. No Kaggle Model or Dataset upload is involved. Forum and
notebook evidence is in [kaggle_insights.md](kaggle_insights.md).

It needs the pinned organizer wheels. Build a CPU environment once, from the verified organizer wheelhouse:

```sh
A=/alex/gemma_swe_artifacts/kaggle_submission_20261126 W=/alex/gemma_swe_artifacts/opd_tasks_20261125/env/runtime/wheelhouse
UV_CACHE_DIR=$A/uv-cache uv venv --python 3.12 $A/cpu-env
UV_CACHE_DIR=$A/uv-cache uv pip install --python $A/cpu-env/bin/python $W/google_adk-1.36.1-*.whl \
  $W/google_genai-2.11.0-*.whl $W/adk_submission-0.2.13-*.whl $W/adk_eval_core-0.1.0-*.whl \
  $W/safetensors-0.8.0-*.whl $W/tokenizers-0.22.2-*.whl pytest
UV_CACHE_DIR=$A/uv-cache uv pip install --python $A/cpu-env/bin/python --no-deps $W/swegemma-0.2.11-*.whl
UV_CACHE_DIR=$A/uv-cache uv pip install --python $A/cpu-env/bin/python litellm pandas pyarrow networkx docker \
  cachetools python-dotenv rich numpy pyyaml
```

| Command | What it does |
| --- | --- |
| `pack DIR --adapter PEFT_DIR:NAME --base-model BASE --output NEW_DIR` | Stages a clean copy. It copies only `adapter_config.json` and `adapter_model.safetensors`, and replaces the local `base_model_name_or_path` with the public model id. It runs preflight, writes a deterministic ZIP, checks it, then repeats preflight on the extracted archive. It writes `manifest.json` and `SHA256SUMS`. Any FAIL leaves no `submission.zip`. |
| `verify ZIP` | Runs the same preflight on the exact bytes of an existing archive, and checks the archive against its `manifest.json`. |
| `dry-run ZIP --tasks ID... --output NEW_DIR` | Follows the organizer notebook's scoring flow on the extracted ZIP: model and adapter discovery, `VllmServer` command and model registry, official `Evaluator` (subprocess sandbox), compaction settings, and `submission.parquet`. A scripted OpenAI-compatible stand-in replaces vLLM. It looks around and runs 16 no-op commands while reporting long prompts, so the host compactor fires. Then it writes one marker file and submits. The run tests plumbing and routing, not accuracy: every solving and summary call must name the adapter. It never sees reference fixes. |

Preflight checks, each reported as PASS, WARN or FAIL:

- **Layout:** exactly one root config; no symlinks or hidden files; allowed extensions; under 3 GiB;
  `adk_submission.validate_directory`.
- **`eval_config.yaml`:** present; only the keys the scorer reads; explicit positive numbers (`null` crashes, an
  omitted key means unlimited).
- **Time:** tasks run one at a time, and passing 12 h fails the whole submission. So `startup + 120 × (max_time_minutes + setup)`
  must be ≤ 11 h. `--accept-time-risk` turns this into a WARN.
- **Skills:** kebab-case names that match their frontmatter.
- **Compile:** a single allowed model, the scorer's `VllmServer` command, and official `compile_submission` with
  all nine harness tool names and the scorer's adapter resolver. Every agent routes to the base model or an
  adapter, and every shipped adapter is used.
- **Generation:** `max_output_tokens` ≤ 8192 and no `thinking_level` with LoRA. Both are WARNs.
- **Adapter:** PEFT LoRA with r in vLLM's ranks (≤ 128; above 64 is a WARN, since the host has only confirmed
  up to 64). No bias, `modules_to_save` or DoRA. Keys must map to vLLM 0.19.1 Gemma4 language-model
  q/k/v/o/gate/up/down. A/B shapes must match the base checkpoint's (packed int4) weights. Values must be finite,
  and B must be non-zero, so the adapter is trained.
- **Content:** no lines from the public reference fixes or test patches; no verifier vocabulary
  (`FAIL_TO_PASS`, `test_patch`, …); no emails or API keys.
- **Training match (`--training-config`):** `max_output_tokens` and thinking budget match the OPD run.
- **ZIP:** CRCs; relative POSIX paths; members byte-identical to the staged files; files-only entries; root config
  at the top. Layout matches the last locally evaluated archive. No Kaggle-scored archive exists yet: the account
  has no submissions.

`profiles/opd-e4b/` is the submission directory matching the OPD training harness:

- the `pi` prompt and tools;
- temperature 1, top-p 1, thinking off, 8,192 output tokens;
- `adapter: opd`;
- a 4-minute task cap that fits the 12 h run.

Regression tests (CPU, about 10 s):

```sh
/alex/gemma_swe_artifacts/kaggle_submission_20261126/cpu-env/bin/python -m pytest -q -p no:cacheprovider \
  benchmarks/tests/test_pack_submission.py
```

## Time accounting and results

The clock starts **after model readiness**. Wheel downloads, image build, model startup, and final server shutdown are excluded. Per-task environment setup, agent inference, grading, and record retention are included. `--task-minutes` caps a single task; the remaining whole-run time always takes precedence.

At the deadline, no new task starts. The active worker is interrupted, with a bounded cleanup grace period. Existing traces, model-call records, patches and logs are retained. A result observed after the deadline receives no completion/resolution credit, even if its late verifier succeeds. Stopping early after all tasks finish uses the actual elapsed time for rates; tasks are not repeated to fill the clock.

`summary.json` reports eligible/attempted/completed/resolved tasks, errors, interruptions, measured minutes, **completed per minute**, and **resolved per minute**. `progress.jsonl` contains per-task outcomes. `episodes/INSTANCE/` contains task evidence; `config.json`, `server_config.json`, and `server.log` preserve serving/settings provenance. Completed and partial episode records are also copied through the existing retention helper into `benchmarks/inference_records/`, including final benchmark summaries. Include those records in commits and requested pushes.

Every profile uses the official `swegemma 0.2.11` evaluator. The report names the ADK profile and whether organizer context settings were selected. Per-task timeout including setup/verification is a local benchmark wrapper, rather than a claim about private competition scheduling.

## Parameters

Parameters can be set during `prepare.py --local` or overridden on `run-local.sh`. Unsupported standalone harnesses are rejected.

| Option | Default / meaning |
| --- | --- |
| `--harness` | Fixed to `adk`; retained for explicit commands |
| `--agent-profile` | `pi` (default), `starter`, `mini-swe` or `custom`; all run inside ADK |
| `--model`, `--model-dir` | 31B QAT; directory defaults to `models/MODEL` |
| `--submission-dir` | Your custom declarative ADK agent directory |
| `--minutes` | 60 minutes for the whole benchmark |
| `--task-minutes` | 60 wall minutes per task, including setup and grading |
| `--context-length` / `--context` | 32,768 served tokens |
| `--competition-settings` / `--no-competition-settings` | Organizer context settings and original model client / experimental local overrides; default: organizer settings |
| `--compaction-tokens` / `--compaction-length` | **14,336** with organizer context settings; locally **24,576** at32K, otherwise floor(80% of context) above32K; explicit values take precedence |
| `--compaction-interval` | ADK: **15** |
| `--compaction-overlap` | ADK: **2** |
| `--compaction-retain-events` | ADK: **5** recent events |
| `--no-compaction` | Local experiment only; incompatible with organizer context settings |
| `--max-output-tokens`, `--temperature`, `--top-p`, `--seed` | Agent generation overrides; otherwise submission values |
| `--thinking-budget` | ADK only; otherwise submission/official generation defaults |
| `--max-tool-calls` | Local default: **200** per task |
| `--max-turns` | Local default: **800** model turns per task |
| `--command-timeout` | **300 seconds** for shell commands |
| `--verification-timeout` | ADK verifier: **300 seconds** |
| `--tensor-parallel`, `--pipeline-parallel`, `--data-parallel` | **2**, **3**, **1**; product must be six and model head counts must fit TP. E2B uses1/1/6 because it shares KV across layers; task affinity preserves cache reuse. |
| `--gpu-memory-utilization` | **0.90** |
| `--port` | **8000** |
| `--cpu-threads`, `--memory-gib` | Serving/ADK container limits: **16**, **64 GiB** |
| `--startup-timeout` | **1,200 seconds**, excluded from benchmark time |
| `--tool-call-parser`, `--reasoning-parser` | Model profile; `gemma4` for Gemma 4 |

For other models, download the weights first or supply `--model-dir`. Existing serving profiles provide parser names; unregistered models require `--tool-call-parser`. Model aliases are local identifiers, not proof of checkpoint identity. A custom ADK submission must declare the selected model. Switching the starter to another model removes its 31B-shaped dummy adapters. With the default 31B starter, those dummy adapters remain; that run does not represent a trained submission.

The local `Qwen3.8-27B-FP8` ADK registry sends `xhigh` through the final HTTP request, enables thinking and preserves prior reasoning for tool continuations and compaction. Its Mini-SWE profile uses the original thinking sampling policy (temperature1, top-p0.95, top-k20) and removes the inherited Gemma4,096-token thinking default. Output and context limits still apply. Gemma generation defaults are unchanged. Earlier medium runs remain separate controls.

**Our local budget defaults are 200 tool calls, 60 minutes and 800 model turns per task.** The published host defaults are 100 calls and 500 turns; those are operational defaults, not a 500-turn ceiling. ADK accepts an explicit 800-turn budget. The separate compiler limit of 500 iterations for any `LoopAgent` remains unchanged. Local benchmark options and these defaults govern operational budgets, rather than the input submission's `eval_config.yaml`. Explicit CLI generation overrides apply to all compiled LLM agent YAMLs in the copied submission. The input submission is preserved. Official compiler constraints still limit ADK output/thinking budgets to 32,768 tokens.

The approved local **24,576-token** trigger remains an experimental default and has not been benchmarked for task quality. Submission-representative context handling, **`--competition-settings`**, is the default: 32,768 context, 14,336 trigger, interval 15, overlap 2, retention 5, and no custom output-budget guard. Conflicting host overrides and models outside the four permitted Gemma 4 QAT variants are rejected. These settings do not imply identical hardware or private evaluation scheduling.

The single-GPU runner now also defaults to local24,576-token compaction (75% of32,768) with the remaining-context output guard. `--competition-settings` explicitly restores the public14,336 trigger. `skill_accuracy.py evaluate` and the fixed-control `measure_single_gpu.py` select that mode explicitly so matched competition campaigns retain their host contract. Frozen running sources and previous results keep their recorded settings. The native trigger observes the last reported prompt count; an oversized new observation can still exceed the context before the next call, so this default is not an overflow-recovery guarantee.

For local adaptive experiments, use `--no-competition-settings --adaptive-compaction
--compaction-tokens 24000 --context-length 32768`. The monitor checks actual summary
input/output tokens and natural completion, then lowers the trigger by1,000 after
a context rejection or truncated/oversized summary. Concurrent failures from the
same old trigger cause one step. Learned state persists per model/context under
`/alex/gemma_swe_artifacts/adk_context_monitor/`; `--compaction-state-dir` selects
another shared directory. Every active ADK worker refreshes the trigger before
checking for compaction. `compaction_monitor.jsonl` retains successes, failures
and threshold changes; missing summary coverage is not a successful stability
test. The QAT performance runner starts directly at12 concurrent requests perGPU
for the10-minute ADK window; it performs no separate batch-size sweep.

With **`--no-competition-settings`**, local ADK requests, including summary calls, are tokenized by vLLM with their messages, tools and chat-template options. The runner limits output to the smaller of an explicit allowance and the remaining shared context. An absent allowance permits the entire remainder; no fixed output reservation or extra headroom is subtracted. It records decisions in `llm_requests.jsonl` and refuses a prompt leaving no output tokens. The official compactor runs automatically at its configured trigger; this guard does not replace it or guarantee recovery from a single oversized observation.

ADK context caching retains `min_tokens=2048`, `ttl_seconds=1800`, `cache_intervals=10`. ADK compaction uses the official implementation and default prompt unchanged. The trigger is configurable in this local host wrapper; a competition submission cannot set these host `App` settings through agent YAML. The higher trigger and per-request output guard are local overrides of the reference configuration.

The `mini-swe` ADK profile uses the same host compactor as `starter` and `custom`. Its repair prompt is submitted agent configuration; its compaction prompt is still the host default below.

`--list-tasks` previews all selected local IDs without a model or GPU allocation. `--limit N` remains an optional preparation-only debugging cohort filter; the default is the complete dataset. A prepared task-file hash prevents silent cohort changes.

## Default ADK compaction prompt

```text
The following is a conversation history between a user and an AI agent. Please summarize the conversation, focusing on key information and decisions made, as well as any unresolved questions or tasks. The summary should be concise and capture the essence of the interaction.\n\n{conversation_history}
```

The separator shown reflects the escaped source in the inspected organizer wheel. The wrapper does not replace this prompt or impose a custom ADK summary-length cap. The published reference and these CPU checks do not establish task-quality preservation or guarantee that every trajectory avoids context overflow.

## Preserve the public Kaggle reference

Without `--local`, preparation still produces the organizer notebook with only the 31B model selection and provenance checks changed. It retains the original **two-task** demo, submitted budget settings, adapters, compaction and verification code:

```sh
uv run --no-project benchmarks/official_adk/prepare.py \
  --owner YOUR_KAGGLE_USERNAME \
  --output /alex/gemma_swe_artifacts/official-adk-31b-reference
kaggle kernels push -p /alex/gemma_swe_artifacts/official-adk-31b-reference --accelerator NvidiaL4
```

This requests the organizer's pinned reference image, offline mounts and four L4 GPUs. Image/accelerator permission and availability depend on Kaggle. It starts a private notebook job, not a leaderboard submission. Execute the original installation cell only in that dedicated environment; it force-reinstalls packages. The other 37 wheel bytes and competition data are not content-hash frozen by this lock, and the notebook image is not a verified private scoring image.

## CPU verification

```sh
UV_CACHE_DIR=/tmp/gemma-swe-official-adk-test-cache \
  uv run --no-project --with pytest python -m pytest -q \
  benchmarks/tests/test_official_adk_reference.py \
  benchmarks/tests/test_official_adk_benchmark.py \
  benchmarks/tests/test_official_adk_runtime.py
```

The runtime integration tests run when the actual organizer ADK/compiler/evaluator packages are installed; otherwise they skip. They construct official agents, server commands and evaluator configs with fixture model responses, without GPU inference. These checks do not validate the Docker build, GPU serving, hidden-task scoring or compaction quality.

## Finite evaluation on one RTX 5090

`single_gpu.py` runs the full published cohort once per selected original E2B/E4B QAT checkpoint. It takes an exclusive UUID lease, checks live compute owners and lab registration, and runs each model with continuous batching and isolated ADK task processes. The throughput defaults are 128 E2B / 48 E4B actors, 128 maximum sequences and 8,192 scheduler tokens. One model occupies the GPU at a time; CPU grading can overlap model loading. Runtime sources, the task-file hash, canonical IDs, actual submissions, model calls, patches and grading receipts are retained.

These throughput defaults follow the request to maximize useful GPU work. They are **not an accuracy-qualified winner** from the original four-configuration pass: the fresh handoff sample resolved 6/129 E2B and 7/129 E4B tasks, with 102/120 graded, and failed the original E4B raw-resolution/ungraded gates. The local scorer also fails 55 supplied-reference controls. Sampling and batching change trajectories, so no quality-preservation claim is made. See [measurements and limitations](../../docs/optimize/agentic-coding-5090-pipeline.md). `single_gpu_reference_tuning.json` preserves the original 32/12, seq64 batching control. For the original admission behavior, also pass `--no-overlap-grading`.

```sh
uv run --no-project --python benchmarks/.venv/bin/python python \
  benchmarks/official_adk/single_gpu.py \
  --repository-root /absolute/path/to/gemma_swe \
  --output /alex/gemma_swe_artifacts/unique-evaluation-name \
  --gpu-uuid GPU-YOUR-ALLOWED-5090-UUID --models e2b e4b \
  --task-minutes 180
```

The served context is 32,768 combined input/output tokens. The declarative Mini-SWE ADK profile, organizer compactor, generation defaults, 100 tool calls and 500 model turns remain fixed. The requested 180 minutes measures agent time; a separate 210-minute safety limit includes setup and verification. No adapter is loaded. This uses the pinned organizer evaluation core and the prebuilt native vLLM 0.30.0 split image; it is a local public-train evaluation with different hardware/runtime from private scoring.

The runner disables the Docker network, keeps task/reference inputs and verifier packages private, and runs model shell commands under per-task UIDs. Immutable snapshots and offline wheels are shared read-only; workspaces remain private. Serving and actor CPU affinity are separate. Defaults bound the container to 24 CPU cores and 128 GiB RAM, with four concurrent workspace setups and a 64 GiB scratch margin.

`--e2b-concurrency`, `--e4b-concurrency`, `--max-num-seqs`, `--max-num-batched-tokens` and `--setup-slots` control batching and admission. `--history PREVIOUS/progress.jsonl` orders the same complete cohort by median observed task runtime, longest first; it ignores outcomes and preserves canonical numbers. These are performance controls, and a change needs a measured full-cohort comparison before promotion.

By default, `--overlap-grading` admits a waiting task when an official actor finishes generating its patch, even if that patch is still being verified. Concurrency limits active actors; completed actors keep their independent verifier processes. The complete cohort bounds the total number of processes, and the existing container CPU/RAM and workspace setup limits still apply. `--no-overlap-grading` reproduces admission that holds each slot through verification. Atomic `actor_finished.json` receipts record the official actor return boundary without changing its output or verification. `inference_finished.json` marks release of every actor slot. The readout reports inference elapsed time and the remaining grading tail alongside the original complete-evaluation MFU and throughput.

With both models in one invocation, the runner stops a finished model's vLLM process after every actor has returned, verifies that CUDA owners are gone, and starts loading the next model while the earlier CPU verifiers finish. The serving container stays alive for those verifiers. Under the default 24-CPU/128-GiB campaign limit, active model work gets 20 CPUs/96 GiB; earlier-model grading gets four separate CPUs/32 GiB while the next model runs. The last model keeps its CPU/RAM cap until grading ends. Remaining CPU grades do not hold the GPU lease after all model servers drain. `gpu_released.json`, `grading_resources.json`, `timing.json` and the campaign completion receipt preserve this handoff. A single-model invocation also releases the GPU early. Model windows can overlap in CPU grading: use campaign `wall_seconds` for total elapsed time instead of summing model durations. Cold startup is included in that campaign clock. GPU telemetry ends at model release, so sampled power describes that serving window rather than the remaining CPU-only interval.

`single_gpu_readout.py` validates a closed cohort and reports wall time, resolved tasks, context rejections, native token counts, cache-aware useful matrix MFU and observed power. It rejects incomplete or inconsistent evidence. If per-request cache details are missing, complete aggregate native counters provide conservative attention-work bounds; missing details are never interpreted as zero cache hits. GPU busy and power are separate diagnostics. A short finite cohort does not establish a sustained 600-second MFU milestone.

## Installed-library shortcut: block and trace quarantine

The actor image contains newer released copies of each task's own library (site-packages, dist-packages, pip and
botocore vendored copies, the wheel folder). They already contain the fix a task asks for. An agent that reads them
copies the answer; an agent whose Python imports them tests the wrong code. Both make the episode worthless as
evidence or training data, and the trick cannot work on the hidden test set, whose repositories are private.

- **Block:** `inkling_rollouts.py --cloak-task-libraries` (off by default). `actor_isolation.cloak_libraries` gives
  every copy of a task library its own Unix group and removes access for everyone else. Each agent process gets the
  groups of every library except its own task's, so `rich` is unreadable in a `rich` task while FastAPI's use of it
  elsewhere still works. Wheels move to `/private-input/wheels`. `actor_isolation.json` records
  `task_library_copies_hidden`; the episode probe fails closed if a copy stays readable. Known cost: `pip` cannot
  start for the agent in `rich` and `requests` tasks, because pip vendors both.
- **Detect:** `trace_quarantine.py PROGRESS_JSONL OUTPUT_JSON [--ungradable IDS] [--free-pass IDS]` marks every
  episode `trusted` or not, with reasons, and gives each task a status. Run it on every new set of traces. With the
  block on, any `installed_library_*` flag is a bug to investigate.

The retained campaign's manifest and usage rules are in `benchmarks/inference_records/campaign/QUARANTINE.md`.

```sh
UV_CACHE_DIR=/tmp/gemma-swe-official-adk-test-cache \
  uv run --no-project --with pytest python -m pytest -q benchmarks/tests/test_trace_quarantine.py
```

## E4B category-skill experiments

`skill_accuracy.py` materializes declarative E4B submissions and measures them with
the same official runner. The frozen `skill_eval/` split contains 84 development
and 45 held-out tasks, selected from public titles/repositories without reading
answers or prior outcomes. Canonical numbers stay unchanged. These are public
training tasks with previous aggregate measurements, not a new hidden benchmark.

Preparation does not start inference:

```sh
uv run --no-project benchmarks/official_adk/skill_accuracy.py prepare \
  --variant skills --output /alex/gemma_swe_artifacts/NEW-UNUSED-submission
```

The seed has five native ADK skills: API schema/validation, API lifecycle,
terminal rendering, HTTP clients and repository automation/docs. ADK exposes
their metadata; E4B chooses and calls `load_skill`. Only the requested skill's
instructions enter its context. The workflow/skills variants also select the
host's existing `read_file`, `edit_file`, `write_file` and `get_status` tools;
their implementations remain unchanged. `reference` reproduces the Mini-SWE
prompt with 16K output allowance, `compact` changes only that allowance to 8K,
and `workflow` tests the shared instructions/file tools without category skills.
All retain the 32K combined context, 4K thinking allowance, 180-minute agent cap,
100 tool calls and 500 turns. No adapter or fine-tuning is used.

`single_gpu.py --submission-dir PATH --models e4b` snapshots a custom declarative
submission before starting. `--task-selection JSON` filters by canonical numbers;
omitting it still evaluates all 129 tasks. Every selected task remains in the raw
accuracy denominator, including errors and ungraded attempts. An explicit
`--records-root` controls both campaign receipts and retained episode evidence,
even when `--repository-root` points to another checkout's data/lab state.

The evaluation CLI is bounded and retains the original runner's cleanup:

```sh
uv run --no-project --python /path/to/existing/runner/python python \
  benchmarks/official_adk/skill_accuracy.py evaluate \
  --run /alex/gemma_swe_artifacts/NEW-UNUSED-run \
  --submission /alex/gemma_swe_artifacts/NEW-UNUSED-submission \
  --split benchmarks/official_adk/skill_eval/split.json --partition development \
  --repository /path/to/data-and-lab-checkout --gpu-uuid GPU-ALLOWED-5090-UUID \
  --image IMMUTABLE-QUALIFIED-IMAGE-ID \
  --scoring-mask /path/to/frozen/scoring-mask.json \
  --output /alex/gemma_swe_artifacts/NEW-UNUSED-metrics.json
```

`--partition holdout` measures only the held-out tasks; `all` measures the complete
cohort. The readout rejects a cohort differing from the frozen requested partition.
It reports raw resolution and, when a scoring mask is supplied, a separate
regression-test resolution rate on tasks where reference code passes and
unchanged code fails. The mask is evaluator-side metadata, never agent context;
the underlying competition verifier and all-task raw score are unchanged.
Skills must not learn from held-out trajectories or private reference/verifier
contents. Category tables and paired task regressions accompany each result.

The local scoring environment requires qualification separately from the agent.
See [the skill experiment](../../docs/optimize/e4b-category-skills.md) and
[dependency-control results](../../docs/optimize/e4b-grading-environment.md).
The completed comparison accepts a
[workflow profile](profiles/e4b-skills/README.md): two fresh held-out samples
resolve 2/37 qualified tasks each, versus 1/37 each for the original submission.
The five-skill variants do not beat that workflow. The complete tested source and
evaluated ZIP are linked from the profile README; use its explicit
`--submission-dir` with `--models e4b`. The seed returned by `prepare --variant
skills` remains experimental. See the
[final measurements](../../docs/optimize/e4b-category-skills-report.md) for the
small-sample limits, all-task coverage and performance tradeoffs.

`measure_single_gpu.py` runs both models with only the knobs in `single_gpu_tuning.json`, compares exact prompt/generation settings with a frozen baseline, and checks completed cases, quality and context limits. It has a 2,400-second experiment bound and cleans only its own labeled containers. Tuning samples and baseline accuracy remain separate runs.
