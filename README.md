# Gemma SWE

Local tools for adapting Gemma into a software engineering agent for [Google's Gemma 4 Developer Agent Competition](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview). The [official rules](https://www.kaggle.com/competitions/gemma-4-developer-agent/rules) and downloaded `data/HARNESS_README.md` define the submission and evaluator contract.

## Supported submission models

The organizer announcement shared by the user on 2026-10-16 lists these supported [Gemma 4 variants](https://www.kaggle.com/models/google/gemma-4/other/):

- `gemma-4-31b-it-qat-w4a16-ct`
- `gemma-4-12b-it-qat-w4a16-ct`
- `gemma-4-e4b-it-qat-w4a16-ct`
- `gemma-4-e2b-it-qat-w4a16-ct`

Every agent and subagent within a submission must use the same variant; different LoRA adapters are allowed. `ParallelAgent` supports concurrent LLM calls, while tool calls still execute sequentially.

For future model selection, benchmark whether smaller variants improve task success within the inference budget through more reasoning turns or concurrent calls. Also consider faster LoRA experiments on consumer GPUs and more specialized adapters with a smaller storage footprint. The announcement reports L4×4 availability in interactive notebooks. These are options to evaluate, not measured improvements for this repository.

## Start with the workflow you need

| Work | Entry point |
| --- | --- |
| Run and grade local agent tasks | [Benchmark setup and commands](benchmarks/README.md) |
| Prepare external SFT data | [Data admission and rebuilding](benchmarks/sft_data/README.md) |
| Train/profile small and large Gemma | [Training performance tools](benchmarks/training_perf/README.md) |
| Distill Inkling-2-Mini into E4B from the student's own rollouts | [On-policy distillation](benchmarks/opd/README.md) |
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

Generated experiment outputs belong on `/alex/gemma_swe_artifacts/`. On this workstation, `benchmarks/results/`, `grpo_workstation_lab/experiments/`, and `openscience_workstation_lab/experiments/` point to directories there through local symlinks, so existing launch commands retain their paths. Put explicit output directories and per-run caches on `/alex` as well. Downloaded models, datasets, and working environments stay intact.

Disposable historical experiment artifacts were cleared on 2026-10-13. Their source code is preserved in Git, including the code-only archive at `benchmarks/code_backup/20261013/experiment-code.tar.gz` and its manifest. Extract the archive into a recovery directory to inspect the original paths; it contains source files, not weights or training states. Historical result references may require a fresh experiment.

## Tests

```sh
uv run --no-project --python benchmarks/.venv/bin/python --with pytest python -m pytest
uv run --no-project --python benchmarks/.venv/bin/python --with pytest python -m pytest benchmarks/tests
```

Root `pytest.ini` selects the maintained training-performance and SFT-data CPU suites by default. `benchmarks/tests` is the separate classic harness suite. Run the relevant suite for a change; historical experiment directories are excluded from default collection.

## Repository and artifact policy

Git contains maintained entrypoints, their runtime dependencies, durable contracts, focused regressions, and benchmark inference evidence under `benchmarks/inference_records/`. Runtime results, source snapshots, versioned experiment proposals, and dispatch histories stay local and ignored. Inference records are durable copies and must be included in commits and requested pushes. Inspect receipts and live owners for current state; old Markdown status entries do not establish an active job.

The pre-cleanup tracked tree is preserved at `0bb4a909127`. Recover a historical file with `git show 0bb4a909127:relative/path`. Cleanup preserves local artifact bytes; a fresh clone does not include those artifacts.
