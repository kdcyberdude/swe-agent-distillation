# Local model and agent exploration

This directory evaluates public Gemma 4 Developer Agent tasks with local models and agent harnesses. The active experiment uses 48 fixed tasks: first Gemma QAT across all five harnesses, then all six models on the selected harness. The earlier 129-task full matrix remains in the cache but is no longer the automatic run. Episodes save their trajectories, patches, verification logs, token usage, and available configuration metadata under the ignored `benchmarks/results/` directory.

Mini-SWE-agent, live-SWE-agent, and Pi allow up to 65,536 output tokens per model response so a single unfinished reply cannot occupy the entire context. Agents may make unlimited responses and tool calls. The first cached Gemma QAT and Qwen mini/live runs started before this per-response setting was added; their recorded configuration shows the difference.

The model and data files are also ignored by Git. Start with the [repository overview](../README.md) to download the Kaggle task data and QAT Gemma model.

## Models and hardware

| Model ID | Source | GPUs | Requested context |
| --- | --- | --- | ---: |
| `gemma-4-31b-it-qat-w4a16-ct` | Kaggle model version 2 | Both groups during harness screen | 262,144 |
| `gemma-4-31b-it` | `google/gemma-4-31b-it` | GPUs 0–5, BF16, text only after harness selection | 262,144 |
| `qwen3.8-27b` | `Qwen/Qwen3.8-27B` | GPUs 0–5, BF16, text only, no weight offload, MTP disabled for focused tasks | 262,144 |
| `muse-glimmer-30b` | `meta-models/Muse-Glimmer-30B` | Either group, BF16, text only; GPUs 2,3,4,6 on the 4090 group | 131,072 |
| `agentic-27b` | `opencsg/Agentic-27B` | Either group after harness selection | 262,144 |
| `orcasaq-2-27b` | `orcarouter/OrcaSAQ-2-27B` | Either group after harness selection | 262,144 |

Both GPU groups serve Gemma QAT during the harness screen and pull unfinished episodes from the same task list. After the winner is chosen, Qwen runs on the six Gen4 x16 GPUs, leaving the Gen4 x8 GPU 6 free. The other models run concurrently on the two groups, one model at a time per group, with pending episodes balanced between them. Muse uses text-only serving on either group; its 4090 placement remains GPUs 2,3,4,6 at pipeline parallel size 4 and GPU memory utilization 0.97. On the 4090 group, OrcaSAQ retains that four-GPU placement for speed, and Agentic retains its existing four-GPU placement. Once the comparison queue is empty and both groups have shut down their model servers, Gemma BF16 runs on GPUs 0–5 at a 262,144-token context with eight episode workers. `focused_runs.py` overrides the default GPU assignment and context in `serve_model.py`; `serve_model.py` uses pipeline parallelism and records its actual arguments and GPU inventory in `results/<model>/server_config_gpus_*.json`. The earlier BF16 startup on three RTX 5090s had only 6.4 GiB available for KV cache, below the 11.36 GiB needed for one 262,144-token request. The selected six-GPU text-only layout has a measured KV pool above one full-context request; see the [serving tuning report](gpu_serving_tuning.md).

Each group runs up to eight concurrent episodes, matching its server's eight request slots. vLLM schedules requests within available KV cache, so the number actively generating at any instant can be lower.

## Installation

From the repository root, use `uv` for the Python environments:

```bash
uv venv benchmarks/.venv
uv pip install --python benchmarks/.venv/bin/python vllm==0.30.0
uv venv benchmarks/proxy-env
uv pip install --python benchmarks/proxy-env/bin/python 'litellm[proxy]==1.102.1'
git clone https://github.com/SWE-agent/mini-swe-agent benchmarks/vendor/mini-swe-agent
git -C benchmarks/vendor/mini-swe-agent checkout 04d809ceab9df28f9adaed044884180159172930
git clone https://github.com/OpenAutoCoder/live-swe-agent benchmarks/vendor/live-swe-agent
git -C benchmarks/vendor/live-swe-agent checkout 8d7dd8634580d1e09320b4c27d70380bc9ae74a8
uv venv benchmarks/agent-env
uv pip install --python benchmarks/agent-env/bin/python -e benchmarks/vendor/mini-swe-agent
uv run --no-project python benchmarks/setup_sandbox.py
```

Install the Codex and Claude Code CLIs locally; these runs use Codex CLI 0.156.1 and Claude Code 2.1.281. `run_one.py` mounts only their executables into isolated task containers; it does not mount host configuration, tokens, or API keys. Pi uses Node 22.23.3 at `benchmarks/cache/node/node-v22.23.3-linux-x64` and the `@earendil-works/pi-coding-agent@0.87.1` npm package installed under `benchmarks/cache/npm`. The proxy and Pi use the literal `local-placeholder` as a local-only client credential.
Claude Code's WebFetch and WebSearch tools are disabled for runs started after this setting was added. Earlier cached traces retain the tools available at their start and should be interpreted separately. CLI containers use host networking to reach the local model proxies, so shell commands can still reach external sites; the prompt tells agents the task environment is offline, but network isolation is not enforced for those harnesses.

Download the five public Hugging Face models anonymously and resume partial downloads with:

```bash
uv run --no-project --with huggingface-hub --with httpx python benchmarks/download_models.py
```

The downloader pins exact revisions and does not use a Hugging Face token. The Kaggle QAT model is downloaded using the command in the root README.

OrcaSAQ uses EXL3 weights. The pinned `OrcaSAQ2-kernel` vLLM plugin and an exllamav3 CUDA wheel matching the installed PyTorch 2.13/CUDA 13 runtime are required in `benchmarks/.venv`; the upstream model card's plain vLLM command is insufficient for this environment. The plugin checkout is pinned to `7ddffb12c00c24b8bc6b1164723c04ac490a91bc`. The installed wheel is `exllamav3-1.5.1+cu132.torch2.13.0-cp312-cp312-linux_x86_64.whl` from the [exllamav3 v1.5.1 release](https://github.com/turboderp-org/exllamav3/releases/tag/v1.5.1), verified against SHA-256 `9e66609144ad7103d2abbd6f55957d925b8911e06a65a35a82c0b3cd10fffa8b`. Its model files are pinned by the downloader.

## Calibrate, serve, run, analyze

First check that a task's provided reference patch passes in the local grader:

```bash
uv run --no-project python benchmarks/calibrate_grader.py --all --workers 4
```

Start the QAT model and its Anthropic-compatible local proxy in separate terminals:

```bash
benchmarks/.venv/bin/python benchmarks/serve_model.py gemma-4-31b-it-qat-w4a16-ct --port 8000
benchmarks/proxy-env/bin/python benchmarks/serve_proxy.py gemma-4-31b-it-qat-w4a16-ct --vllm-url http://127.0.0.1:8000/v1 --port 4000
```

After the model responds at `/v1/models`, run a single task through a harness and inspect its `result.json` and logs. Then resume all 129 tasks through all five harnesses with four concurrent tasks:

```bash
benchmarks/agent-env/bin/python benchmarks/run_one.py --model gemma-4-31b-it-qat-w4a16-ct --harness mini-swe-agent --instance rich_3468 --base-url http://127.0.0.1:8000/v1
benchmarks/agent-env/bin/python benchmarks/run_batch.py --model gemma-4-31b-it-qat-w4a16-ct --base-url http://127.0.0.1:8000/v1 --anthropic-url http://127.0.0.1:4000 --context 262144 --workers 4
uv run --no-project python benchmarks/analyze.py
```

For another model, start its server on a separate port, start a matching local proxy on a separate port, and substitute the model ID, ports, and effective context in the batch command. `run_batch.py` skips completed cached runs and retries interrupted ones.
Before a retry replaces any partial result or trace, `run_one.py` copies the prior attempt's logs, result metadata, and workspace patch into `prior_attempts/` under that task's result directory.
It writes a `running` result record at startup, so interrupted jobs retain their model, harness, context, version, and process metadata.
Codex runs that issue the same `# I will call the tool.` no-op command 100 times in succession are stopped as observed tool loops; `intervention.json` records that decision, and the runner still grades the current patch and saves token usage.

Every harness now routes model requests through a per-task telemetry proxy. Its `llm_requests.jsonl` appends a `model_call_started` event before forwarding each request, a progress event every 30 seconds while it is waiting or streaming, and a completion or failure event with duration, response timing, token usage, finish reason, and the safe generation parameters sent by the harness. Request and response contents and credentials are not copied into this telemetry file. `result.json` includes a `model_call_telemetry` summary; timed-out tasks retain the latest call state there as well. When the shared model adapter receives the local correlation header, its `parent_call_id` links that adapter's rewritten-parameter record back to the task's `call_id`. The harness `trajectory.json` and `events.jsonl` remain the detailed agent traces.

The earlier Qwen3.8-27B run used four RTX 4090s at `--gpu-memory-utilization 0.94` without MTP. A later three-RTX-5090 setup used MTP with 3 GiB of weight offload per GPU, but its PCIe traffic limited throughput. The focused long-task retries use GPUs 0–5, pipeline parallel size 6, partition `15,15,9,9,8,8`, no weight offload, full 262,144-token context, and text-only serving. MTP is disabled for these retries because draft acceptance fell to zero during sustained long generation; the default MTP setting in `serve_model.py` remains available for shorter workloads. The final pipeline stage runs on an RTX 5090, and Qwen uses Triton/FLA GDN prefill to support the mixed 5090/4090 pipeline. Its vLLM reasoning parser accepts `xhigh`. Pi's `max` level is mapped to `xhigh` in its local model configuration; Claude Code's `high` requests are mapped to `xhigh` by the local adapter. The adapter also combines later system messages into one leading system message for Qwen's strict chat template:

```bash
benchmarks/.venv/bin/python benchmarks/serve_model.py qwen3.8-27b --port 8001 --gpus 0,1,2,3,4,5 --parallel 6 --max-model-len 262144 --gpu-memory-utilization 0.90 --language-model-only --disable-mtp --gdn-prefill-backend triton --pp-layer-partition 15,15,9,9,8,8
benchmarks/agent-env/bin/python benchmarks/telemetry_proxy.py --upstream http://127.0.0.1:8001/v1 --port 8005 --output benchmarks/results/qwen3.8-27b/alias_requests.jsonl --map-high-to-xhigh --normalize-system-messages
benchmarks/proxy-env/bin/python benchmarks/serve_proxy.py qwen3.8-27b --vllm-url http://127.0.0.1:8005/v1 --port 4001
```

The first Qwen batch used five concurrent tasks. KV cache use approached 100% and vLLM began preempting requests, so the older full-matrix continuation uses four concurrent tasks. The focused controller permits up to eight episodes, with vLLM scheduling within available KV cache. Earlier attempts retain their original server logs and run metadata. The [serving tuning report](gpu_serving_tuning.md) records the six- and seven-GPU measurements behind this choice.

Gemma BF16's selected text-only layout also keeps the full 262,144-token context on GPUs 0–5, with pipeline parallel size 6, GPU memory utilization 0.90, and partition `12,12,9,9,9,9` ([measured trial](results/serving_tuning/20260926T173958Z/gemma6_moderate_text/summary.json)):

```bash
benchmarks/.venv/bin/python benchmarks/serve_model.py gemma-4-31b-it --port 8002 --gpus 0,1,2,3,4,5 --parallel 6 --max-model-len 262144 --gpu-memory-utilization 0.90 --language-model-only --pp-layer-partition 12,12,9,9,9,9
```

For Qwen, use `http://127.0.0.1:8005/v1` as `run_batch.py --base-url`. The Qwen adapter log records which requests were rewritten. This translation is part of the harness configuration and can affect results; account for it when comparing models.

## Focused comparison and restart

`focused_tasks.json` preserves the original 24 tasks and adds 24 more selected without looking at agent outcomes. The 48 tasks span 20 FastAPI, 18 Rich, 9 Requests, and 1 HTTPX task. No unused strictly calibrated HTTPX task was available; the added set uses 10 FastAPI, 9 Rich, and all 5 remaining eligible Requests tasks. The selector spreads tasks across reference-patch size tiers and favors different issue text and changed paths. All 48 passed strict reference-patch calibration. Large patches over 600 changed lines are excluded to keep the experiment bounded. The reference patch is only selection metadata and is not shown to an agent. `benchmarks/agent-env/bin/python benchmarks/select_focused_tasks.py` extends the existing 24-task manifest to 48 while preserving its original tasks.

Stage 1 runs Gemma QAT on each selected task with all five harnesses. Both GPU groups serve their own Gemma QAT copy. For a model shared by both groups, the controller snapshots unfinished episodes under a file lock and assigns alternating batches of up to each group's worker count, keeping the total task count even between groups (within one task when the pending count is odd). Each group can run up to eight episodes from its assigned queue at once. The assignment is saved under `results/focused_batches/` and reused after a restart. `focused_winner_48.json` records the original harness selection under the 90-minute cap; ties use a fixed harness order because elapsed time across the two GPU types is not comparable. Stage 2 runs four other models (BF16 Agentic-27B, Qwen3.8-27B, and Muse-Glimmer-30B, plus EXL3 OrcaSAQ-2-27B) on that same harness and those same tasks. The Gemma QAT winner results from stage 1 serve as its model comparison row. The current per-episode timeout is 240 minutes. The 4090 controller waits while Qwen uses six GPUs. After the shared model queue is empty and the 4090 group has completed its model shutdown, the 5090 controller runs all 48 Gemma BF16 episodes using six GPUs. Episodes have different runtimes, so a group can still wait for a slow episode at the end of a batch. Completed episodes are reused after a restart; interrupted episodes are retried. Reopened timeouts in the stage-1 harness screen are retried after Gemma BF16 without changing the frozen harness selection.

This set chooses a development harness and teacher model. Keep these task IDs out of any training set used to judge that choice, and reserve separate task IDs for the final evaluation of a fine-tuned Gemma adapter.

On this seven-GPU workstation, the enabled `gemma-swe.target` starts the model downloader and both GPU-group controllers when the user systemd manager starts. User lingering is enabled, so login is not required. The units in `benchmarks/systemd/` use this checkout's absolute paths; adjust those paths if moving the repository to another machine.

```bash
systemctl --user status gemma-swe.target gemma-swe-5090.service gemma-swe-4090.service
journalctl --user -u gemma-swe-5090.service -u gemma-swe-4090.service -f
benchmarks/agent-env/bin/python benchmarks/focused_progress.py
systemctl --user stop gemma-swe.target      # Pause the focused comparison
systemctl --user start gemma-swe.target     # Resume from cached results
```

After a restart, `focused_runs.py` reads the frozen task manifest and completed `result.json` files, restarts unfinished model servers, and reclaims interrupted episodes. Each task lock is held for the full episode and released automatically if a controller stops; a reclaimed task has its stale Docker containers removed before retrying. The winner file prevents a different harness being selected after a restart. The downloader resumes missing Hugging Face snapshots. The Kaggle QAT weights and task data must already be present locally.

`serve_model.py` fixes CUDA ordering to PCI bus IDs and checks that the selected CUDA devices match the intended physical GPUs before starting vLLM. Its `server_config.json` and timestamped snapshots record the resolved buses. For each newly started focused episode, the controller also copies the applied server configuration into that episode's `server_config.json` and records its SHA256 in `result.json`. Retries archive the previous result and its configuration together. Cached historical episodes keep their original metadata; missing serving provenance is unknown, not inferred from the latest global server config.

The controllers write `results/focused_controller_5090.json` and `results/focused_controller_4090.json`. Raw results stay under `benchmarks/results/`.

`focused_progress.py` shows stage counts, verified fixes, success rates among finished episodes, median input/output tokens for runs with recorded usage, the selected harness, two-hour GPU-group throughput, and a planning window. Once all six model rows finish, it prints their order by verified fixes on the 48 common tasks, sharing ranks on ties and showing wall time separately. The planning window combines both groups' measured completion rates and compares that projection with a rough schedule that includes the six-GPU Qwen and Gemma BF16 phases under the 240-minute episode limit. Model loading and retries can extend either estimate.

The older full-matrix controller (`continue_runs.py --resume`), progress command (`progress.py`), and finalizer (`finalize.py`) remain available for manual use. The focused target does not start the finalizer or publish results.

## Interpretation

The runner withholds each task's `patch` and `test_patch` from the agent, extracts its source patch, then applies that patch and the test patch in a fresh container. A task whose provided reference patch fails calibration is marked unvalidated in `analysis.csv`; its agent result cannot support a reliable accuracy claim. This local grader differs from Kaggle's competition evaluator in its offline dependency repair, compatible package pins, and enabled async tests. Those changes are recorded by `grader_version` and Docker image ID.

Five older snapshots have unrelated tests that fail under the current Python 3.13, pytest, HTTP test server, or date. The grader excludes those exact test names on `requests_6589`, `requests_6592`, `requests_6629`, `requests_6757`, and `rich_3472`; none of the excluded tests is changed by its task's `test_patch`. Each verification record lists the excluded tests. The analysis reports strict results separately from results using these exclusions.

`analysis.csv` contains all 3,225 model, harness, and task combinations, including missing runs. `analysis.md` summarizes completion, calibrated resolution, token use, context use, elapsed time, and failure reasons. Each result directory holds the raw event stream or mini-SWE-agent trajectory and the verification log for closer review. Mini and live SWE-agent results record each response's finish reason and how many reached the output limit; Pi records its reported stop reasons. Codex and Claude Code requests pass through local telemetry proxies to capture per-request input, output, and peak context; CLI whole-turn totals are retained separately as `cli_usage` when available. The local Claude Messages proxy does not report separate reasoning or cache-read tokens, so those fields are unknown rather than zero.
