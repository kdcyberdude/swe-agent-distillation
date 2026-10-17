# Local agent evaluation

For competition work, use the [ADK-only workflow](official_adk/README.md). It prepares Gemma 4 31B on Kaggle's four L4 GPUs or locally on GPUs0–5 with `--local`. Select `--agent-profile mini-swe` for a Bash-focused agent implemented as declarative ADK configuration, `starter` for the organizer baseline, or provide your own YAML agent. Every profile uses the official evaluator. No standalone agent harness is dispatched by the competition launcher.

The time-budgeted launcher defaults to all 129 tasks and accepts runtime overrides for minutes, model, agent generation and local context experiments. Use `--competition-settings` for organizer context/compaction behavior; the approved 24,576-token local override remains available separately. Preparation with the `mini-swe` profile also creates a declarative `submission.zip`.

## Historical standalone experiments

The runners below preserve earlier local experiments with different runtimes and a separate grader. They are outside the supported competition submission workflow.

Run public Gemma SWE tasks with local model servers and mini-SWE-agent, live-SWE-agent, Codex, Claude Code, or Pi. `run_one.py` runs and grades one episode; `run_batch.py` resumes a selected batch; `analyze.py` summarizes retained results. Runtime outputs live under `benchmarks/results/` on `/alex`; durable inference records are copied into the Git-trackable `benchmarks/inference_records/` directory.

Completed, failed, cached, and timed-out episodes automatically retain byte-exact trajectories, CLI events and session JSONL, request telemetry, context/training-call records, generated patches, serving metadata, and grading logs. Retried partial attempts are retained before replacement. Each snapshot has file hashes, source provenance, and the canonical task number; changed snapshots are kept separately. Files larger than 64 MiB are retained as ordered chunks listed in `stored_paths`; concatenate those chunks to recover the original bytes. Workspaces, credentials, model files, and reference/verifier patches are excluded. Keep these record copies out of acting agents' workspaces and treat them as retained evaluation evidence, not training data.

To retain an existing episode and include record copies in a commit:

```sh
uv run --no-project --python benchmarks/.venv/bin/python python benchmarks/retain_inference.py benchmarks/results/MODEL/HARNESS/INSTANCE
git add benchmarks/inference_records
```

Adding files to this directory does not itself commit or push them. Include the records when committing benchmark work and when a push is requested. Do not delete them during runtime-artifact cleanup.

## Prerequisites

Download the competition data/model as described in the [root README](../README.md), including `data/HARNESS_README.md`. Docker must be available. Existing workstation environments can be reused; the original pinned harness setup is:

```sh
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

Coordinate installations and sandbox builds before changing a shared active environment. Codex/Claude Code need their local CLI executables. Pi additionally expects Node 22.23.3 under `benchmarks/cache/node/node-v22.23.3-linux-x64` and `@earendil-works/pi-coding-agent@0.87.1` under `benchmarks/cache/npm`. Those optional tools are not installed by the commands above.

`download_models.py` lists and pins the optional local model checkpoints. OrcaSAQ requires its EXL3 vLLM plugin and a CUDA/PyTorch-compatible exllamav3 wheel; installing plain vLLM alone does not enable that model. Inspect the model-specific checks in `serve_model.py` before selecting it.

## Calibrate and run

First verify the chosen task's reference patch using the local grader:

```sh
uv run --no-project python benchmarks/calibrate_grader.py --instance rich_3468
```

Check live owners and leases before model/Docker work. GPU6 is excluded. Server defaults include historical hardware layouts; pass the assigned GPUs and effective context explicitly. For an allocated three-card QAT server, run:

```sh
uv run --no-project --python benchmarks/.venv/bin/python python benchmarks/serve_model.py \
  gemma-4-31b-it-qat-w4a16-ct --port 8000 --gpus 0,1,5 --parallel 3 --max-model-len 32768
```

After `/v1/models` responds, run one episode with a matching context limit:

```sh
uv run --no-project --python benchmarks/agent-env/bin/python python benchmarks/run_one.py \
  --model gemma-4-31b-it-qat-w4a16-ct --harness mini-swe-agent --instance rich_3468 \
  --base-url http://127.0.0.1:8000/v1 --context 32768
uv run --no-project python benchmarks/analyze.py
```

Claude Code also needs the local Messages proxy in a separate allocated process:

```sh
uv run --no-project --python benchmarks/proxy-env/bin/python python benchmarks/serve_proxy.py \
  gemma-4-31b-it-qat-w4a16-ct --vllm-url http://127.0.0.1:8000/v1 --port 4000
```

For a batch, use `run_batch.py` with the same model, URLs, and `--context`, explicit `--harnesses`/`--instances`, and a worker count fitting the allocation. It reuses completed results and retries interrupted ones. `run_one.py` archives replaced partial attempts under each result directory's `prior_attempts/`. Use `--help` for generation, compaction, timeout, and provenance options.

## Classic campaign controls

`focused_tasks.json`, `focused_runs.py`, and `focused_progress.py` retain the classic 48-task harness/model comparison. `continue_runs.py`, `progress.py`, and `finalize.py` retain the older full-matrix workflow. These are manual legacy entrypoints; their presence does not mean a campaign or service is active.

The focused campaign is complete, with mini-SWE-agent selected. Its durable completion record is `focused_campaign_48.json`, outside the disposable results tree. The controller checks that record before model/GPU work and exits for the completed campaign even if the results are missing. Missing, invalid, or mismatched campaign state refuses a launch. Completion state does not replace the original scores or trajectories. The legacy target has no login-start installation rule.

The units in `systemd/` use checkout-specific paths and historical GPU assignments. Reconcile their placements and leases before starting them. Inspect existing units and focused results with:

```sh
systemctl --user status gemma-swe.target gemma-swe-5090.service gemma-swe-4090.service
uv run --no-project --python benchmarks/agent-env/bin/python python benchmarks/focused_progress.py
```

For an explicitly assigned new focused campaign, prepare a matching `active` campaign record before starting its units. `systemctl --user start gemma-swe.target` resumes that active campaign; `systemctl --user stop gemma-swe.target` stops its units. The 5090 controller records durable completion only after both groups and the final BF16 comparison finish. Reconcile unit ownership and hardware assignments before either action.

Frozen harness-selection outcomes and task cohorts belong to their original experiment. Keep development-selection tasks separate from any later training/held-out protocol used to judge the selected policy.

## Interpretation and checks

The runner withholds task reference fixes and verifier patches from the acting model, then grades its patch in a fresh container. Inspect `grader_version`, excluded-test records, Docker image identity, and server/config provenance before comparing outcomes. Report strict results separately from results using environment exclusions; the local grader is not identical to Kaggle's evaluator.

`llm_requests.jsonl` records per-call timing, usage, and safe generation parameters; agent trajectories contain the detailed episode. Missing tokens, reasoning/cache fields, or serving provenance remain unknown. CLI task containers use host networking, so offline prompts do not enforce network isolation.

```sh
uv run --no-project --python benchmarks/.venv/bin/python --with pytest python -m pytest benchmarks/tests
```

The [training performance tools](training_perf/README.md) and [external SFT data workflow](sft_data/README.md) have separate contracts and CPU suites.
