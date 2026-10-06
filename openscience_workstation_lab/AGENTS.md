# OpenScience workstation lab

Read project-root `AGENTS.md`, `workstation_campaign/GOALS.md`, `workstation_campaign/STATUS.md`, this lab's `GOAL.md`, and `STATUS.md` before editing. The canonical task index is `benchmarks/task_ids.json` and is one-based. Preserve all existing benchmark results and uncommitted work.

Keep new harness adapters, configs, logs, reports, and state under this directory. Reuse the existing task runner, grader, task manifest, and local model checkpoints through narrow adapters. Do not expose verifier patches or hidden tests to an acting model.

Only `/root` authorizes GPU, Docker, model serving, heavy profiling, installs that affect the active environment, and shared resource leases. Subagents own only assigned files; discovery work may use CPU/source inspection and a pinned isolated shallow clone when explicitly assigned. No paid provider, model redownload, system change, unrelated process stop, or GPU 6 use.

Record source revisions, actual commands, model/checkpoint/quantization provenance, seeds, reset/grader identity, pass/fail, timeouts, resource telemetry, and terminal cleanup. Distinguish observed outcomes, estimates, and proposed configurations.
