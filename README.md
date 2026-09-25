# Gemma 4 Developer Agent Competition

This repository is a local workspace for [Google's Gemma 4 Developer Agent Competition](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview). The goal is to post-train Gemma 4 into an autonomous software engineering agent that can navigate Python repositories and produce patches for real bug reports and feature requests. Kaggle also runs an [optional research paper track](https://www.kaggle.com/competitions/gemma-4-developer-agent-paper).

## Competition at a glance

| Item | Details |
| --- | --- |
| Task | Resolve Python repository issues with an agent using the required Gemma 4 base model. |
| Public development set | 129 tasks from FastAPI, Rich, Requests, and HTTPX, with repository snapshots, code graphs, node embeddings, and offline dependency wheels. |
| Evaluation | A patch passes an issue when its validation tests pass. The overall score is the percentage of resolved issues. |
| Agent submission | `submission.zip` with `agent.yaml` at its root; prompts, tools, skills, and PEFT LoRA adapters are optional. |
| Base model | [`gemma-4-31b-it-qat-w4a16-ct`](https://www.kaggle.com/models/google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct), currently the only variant permitted for agents and subagents. |
| Time budget | 12 hours across all evaluation tasks, including sandbox setup. |
| Prizes | $65,000 for the agent competition and $35,000 for the optional paper award. |

**Key dates (11:59 p.m. UTC):** November 12, 2026 for the optional paper; November 25, 2026 to enter and merge teams; December 2, 2026 for the final agent submission. Check the [official timeline](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview/timeline) for updates.

## Local data and model

The competition assets are intentionally excluded from Git. Kaggle lists approximately 22.4 GB of competition files and 23.3 GB for the required model version. Leave additional space for the download archives and extraction.

1. Install the [Kaggle CLI](https://github.com/Kaggle/kaggle-cli), configure your Kaggle credentials, and accept the competition rules on Kaggle.
2. From this repository's root, download and extract the public development data:

   ```bash
   mkdir -p data
   kaggle competitions download gemma-4-developer-agent -p data
   unzip data/gemma-4-developer-agent.zip -d data
   ```

3. Download the exact model version used for this workspace:

   ```bash
   mkdir -p models/gemma-4-31b-it-qat-w4a16-ct
   kaggle models instances versions download \
     google/gemma-4/other/gemma-4-31b-it-qat-w4a16-ct/2 \
     -p models/gemma-4-31b-it-qat-w4a16-ct --untar
   ```

The main data files are `data/tasks.jsonl`, `data/snapshots/`, `data/graphs/`, `data/embeddings/`, `data/wheels/`, `data/docker/`, `data/sandbox/`, `data/sample_submission/`, and `data/HARNESS_README.md`. The task records include the issue text, base commit, reference fix, and test patch for local development. The hidden test set replaces these public tasks during scoring; do not include reference fixes or tests in an agent submission. The model weights are in `models/gemma-4-31b-it-qat-w4a16-ct/`.

## Agent submission

Build a declarative [Google ADK Agent Config](https://adk.dev/agents/config/) with `agent.yaml` at the root of `submission.zip`. The archive can include prompts, subagent YAML, skill directories, and `.safetensors` PEFT LoRA adapters. The permitted tools and sandbox rules are documented on Kaggle's [evaluation](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview/evaluation) and [model and harness rules](https://www.kaggle.com/competitions/gemma-4-developer-agent/overview/model-selection-budget-and-harness-rules) pages. Start with `data/sample_submission/` and read `data/HARNESS_README.md` for the local evaluator and exact submission schema.

The Kaggle overview, [data description](https://www.kaggle.com/competitions/gemma-4-developer-agent/data), and [rules](https://www.kaggle.com/competitions/gemma-4-developer-agent/rules) are the authoritative references if requirements change.

## Local model and harness exploration

The [benchmark setup](benchmarks/README.md) runs all 129 public tasks with five locally hosted models and five agent harnesses, saving traces, patches, token usage, and grader outcomes in the local `benchmarks/results/` cache. Its enabled systemd target resumes the complete exploration after a restart, including both GPU groups, missing model downloads, and final report generation. The models and raw results are excluded from Git because of their size. Once all 3,225 runs finish, the [completion script](benchmarks/finalize.py) writes the comparative report and full result table to `reports/` and pushes that report snapshot to Bitbucket.
