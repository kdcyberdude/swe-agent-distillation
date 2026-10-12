# Gemma SWE

Local tools for adapting Gemma into a software engineering agent for [Google's Gemma 4 Developer Agent Competition](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview). The [official rules](https://www.kaggle.com/competitions/gemma-4-developer-agent/rules) and downloaded `data/HARNESS_README.md` define the submission and evaluator contract.

## Start with the workflow you need

| Work | Entry point |
| --- | --- |
| Run and grade local agent tasks | [Benchmark setup and commands](benchmarks/README.md) |
| Prepare external SFT data | [Data admission and rebuilding](benchmarks/sft_data/README.md) |
| Train/profile small and large Gemma | [Training performance tools](benchmarks/training_perf/README.md) |
| Inspect canonical task numbers and task metadata | `benchmarks/task_ids.json`, `benchmarks/task_atlas/build.py` |
| Measure workstation hardware | [GPU setup tools](benchmarks/gpu_setup/README.md) |
| Work on the retained QAT training runtime | [GRPO lab contract](grpo_workstation_lab/AGENTS.md) |
| Inspect optional local harness/quantization experiments | [OpenScience lab contract](openscience_workstation_lab/AGENTS.md) |

## Local prerequisites

Run commands from this repository's root. The existing workstation environments are `benchmarks/.venv` for model/training work, `benchmarks/agent-env` for harnesses, and `benchmarks/proxy-env` for the Claude-compatible proxy. New installations are described in the benchmark README; reconcile shared resources before starting model or Docker jobs.

Competition assets and model weights are excluded from Git. Configure the Kaggle CLI, accept the competition rules, then download the data and the pinned QAT model version:

```sh
mkdir -p data
kaggle competitions download gemma-4-developer-agent -p data
unzip data/gemma-4-developer-agent.zip -d data
mkdir -p models/gemma-4-31b-it-qat-w4a16-ct
kaggle models instances versions download \
  google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2 \
  -p models/gemma-4-31b-it-qat-w4a16-ct --untar
```

The local evaluator also needs the snapshots, wheels, and sandbox files from that download. SFT preparation needs its documented external corpus and local tokenizer checkpoints.

## Tests

```sh
uv run --no-project --python benchmarks/.venv/bin/python --with pytest python -m pytest
uv run --no-project --python benchmarks/.venv/bin/python --with pytest python -m pytest benchmarks/tests
```

Root `pytest.ini` selects the maintained training-performance and SFT-data CPU suites by default. `benchmarks/tests` is the separate classic harness suite. Run the relevant suite for a change; historical experiment directories are excluded from default collection.

## Repository and artifact policy

Git contains maintained entrypoints, their runtime dependencies, durable contracts, and focused regressions. Generated results, source snapshots, versioned experiment proposals, and dispatch histories stay local and ignored. Inspect receipts and live owners for current state; old Markdown status entries do not establish an active job.

The pre-cleanup tracked tree is preserved at `0bb4a909127`. Recover a historical file with `git show 0bb4a909127:relative/path`. Cleanup preserves local artifact bytes; a fresh clone does not include those artifacts.
