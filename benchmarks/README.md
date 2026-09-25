# Local model and agent exploration

This directory runs the 129 public Gemma 4 Developer Agent tasks through five locally hosted models and five agent harnesses. It is a research setup with no API billing, no aggregate time or token cap, and each model's long context enabled where the GPU server supports it. Every run saves its raw trajectory, patch, verification log, token usage, and configuration metadata under the ignored `benchmarks/results/` directory.

Mini-SWE-agent, live-SWE-agent, and Pi allow up to 65,536 output tokens per model response so a single unfinished reply cannot occupy the entire context. Agents may make unlimited responses and tool calls. The first cached Gemma QAT and Qwen mini/live runs started before this per-response setting was added; their recorded configuration shows the difference.

The model and data files are also ignored by Git. Start with the [repository overview](../README.md) to download the Kaggle task data and QAT Gemma model.

## Models and hardware

| Model ID | Source | GPUs | Requested context |
| --- | --- | --- | ---: |
| `gemma-4-31b-it-qat-w4a16-ct` | Kaggle model version 2 | RTX 5090 indices 0, 1, 5 | 262,144 |
| `gemma-4-31b-it` | `google/gemma-4-31b-it` | RTX 5090 indices 0, 1, 5 after QAT | 262,144 |
| `qwen3.8-27b` | `Qwen/Qwen3.8-27B` | RTX 4090 group | 262,144 |
| `muse-glimmer-30b` | `meta-models/Muse-Glimmer-30B` | RTX 4090 group after Qwen | 131,072 |
| `agentic-27b` | `opencsg/Agentic-27B` | RTX 5090 group after Gemma BF16 | 262,144 |

The two GPU groups serve separate models concurrently. Models within a group run one at a time. `continue_runs.py` overrides the default GPU assignment in `serve_model.py` for Gemma BF16 and Agentic-27B. `serve_model.py` uses pipeline parallelism and records its actual arguments and GPU inventory in `results/<model>/server_config.json`. If the requested context does not fit, retry with `--max-model-len` and pass that effective value to `run_batch.py --context`; the result metadata must reflect the actual limit.

The larger BF16 models start with four concurrent tasks per GPU group. Their vLLM logs and KV-cache metrics should be checked after the smoke task to decide whether higher concurrency is safe.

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

Download the four public Hugging Face models anonymously and resume partial downloads with:

```bash
uv run --no-project --with huggingface-hub --with httpx python benchmarks/download_models.py
```

The downloader pins exact revisions and does not use a Hugging Face token. The Kaggle QAT model is downloaded using the command in the root README.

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

Qwen3.8-27B needed `--gpu-memory-utilization 0.94` to serve its full 262,144-token context on the four RTX 4090s. Its vLLM reasoning parser accepts `xhigh`. Pi's `max` level is mapped to `xhigh` in its local model configuration; Claude Code's `high` requests are mapped to `xhigh` by the local adapter. The adapter also combines later system messages into one leading system message for Qwen's strict chat template:

```bash
benchmarks/.venv/bin/python benchmarks/serve_model.py qwen3.8-27b --port 8001 --gpu-memory-utilization 0.94
benchmarks/agent-env/bin/python benchmarks/telemetry_proxy.py --upstream http://127.0.0.1:8001/v1 --port 8005 --output benchmarks/results/qwen3.8-27b/alias_requests.jsonl --map-high-to-xhigh --normalize-system-messages
benchmarks/proxy-env/bin/python benchmarks/serve_proxy.py qwen3.8-27b --vllm-url http://127.0.0.1:8005/v1 --port 4001
```

The first Qwen batch used five concurrent tasks. KV cache use approached 100% and vLLM began preempting requests, so continuation uses four concurrent tasks. Earlier attempts retain their original server logs and run metadata.

Use `http://127.0.0.1:8005/v1` as `run_batch.py --base-url` for this model. The adapter log records which requests were rewritten. This translation is part of the harness configuration and can affect results; account for it when comparing models.

## Restart the complete exploration after reboot

On this seven-GPU workstation, the enabled `gemma-swe.target` starts the model downloader, both independent GPU-group controllers, and the finalizer when the user systemd manager starts. User lingering is enabled, so login is not required. The units in `benchmarks/systemd/` use this checkout's absolute paths; adjust those paths if moving the repository to another machine.

```bash
systemctl --user status gemma-swe.target gemma-swe-5090.service gemma-swe-4090.service gemma-swe-finalize.service
journalctl --user -u gemma-swe-5090.service -u gemma-swe-4090.service -f
systemctl --user stop gemma-swe.target      # Pause the entire exploration
systemctl --user start gemma-swe.target     # Resume from cached results
```

After a restart, `continue_runs.py --resume` checks all five models and all five harnesses against the saved `result.json` files for the 129 tasks. It clears any Docker task containers left by the previous controller in its own GPU group, starts the first unfinished model, skips completed runs, archives interrupted attempts before retrying, then proceeds through the remaining models in that group. The 5090 group handles Gemma QAT, Gemma BF16, and Agentic-27B; the 4090 group handles Qwen and Muse. Both groups run concurrently. A failure in one group restarts that service without stopping the other. Each new model must complete a five-harness smoke task before its full batch. The downloader resumes missing Hugging Face snapshots, and controllers wait for Docker, all seven GPUs, and their model files. The Kaggle QAT weights and task data must already be present locally.

`serve_model.py` fixes CUDA ordering to PCI bus IDs and checks that the selected CUDA devices match the intended physical GPUs before starting vLLM. Its `server_config.json` and timestamped snapshots record the resolved buses. This avoids a different GPU mapping after a reboot.

For a read-only check of the remaining model sequence, run `benchmarks/agent-env/bin/python benchmarks/continue_runs.py --group 5090 --resume --dry-run` and repeat with `--group 4090`. The controllers write `results/controller_5090.json` and `results/controller_4090.json`; the finalizer writes `results/finalizer_status.json`. Raw results stay under `benchmarks/results/`.

`finalize.py --wait` watches both controllers. Once all 3,225 result files are complete, it refreshes usage from saved traces, builds `analysis.csv`, `analysis.md`, and a comparative `final_report.md`, then commits those three files under `reports/` and pushes `main` to Bitbucket through the configured Git credential helper. A failed publish is retried by systemd. `finalize.py` without `--wait` checks the current state once.

## Interpretation

The runner withholds each task's `patch` and `test_patch` from the agent, extracts its source patch, then applies that patch and the test patch in a fresh container. A task whose provided reference patch fails calibration is marked unvalidated in `analysis.csv`; its agent result cannot support a reliable accuracy claim. This local grader differs from Kaggle's competition evaluator in its offline dependency repair, compatible package pins, and enabled async tests. Those changes are recorded by `grader_version` and Docker image ID.

Five older snapshots have unrelated tests that fail under the current Python 3.13, pytest, HTTP test server, or date. The grader excludes those exact test names on `requests_6589`, `requests_6592`, `requests_6629`, `requests_6757`, and `rich_3472`; none of the excluded tests is changed by its task's `test_patch`. Each verification record lists the excluded tests. The analysis reports strict results separately from results using these exclusions.

`analysis.csv` contains all 3,225 model, harness, and task combinations, including missing runs. `analysis.md` summarizes completion, calibrated resolution, token use, context use, elapsed time, and failure reasons. Each result directory holds the raw event stream or mini-SWE-agent trajectory and the verification log for closer review. Mini and live SWE-agent results record each response's finish reason and how many reached the output limit; Pi records its reported stop reasons. Codex and Claude Code requests pass through local telemetry proxies to capture per-request input, output, and peak context; CLI whole-turn totals are retained separately as `cli_usage` when available. The local Claude Messages proxy does not report separate reasoning or cache-read tokens, so those fields are unknown rather than zero.
