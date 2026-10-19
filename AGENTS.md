# Working in this repository

- `benchmarks/task_ids.json` is the canonical, one-based task index: #21 is `fastapi_5077`. Use these numbers in reports and show instance IDs when useful. Never renumber or reuse an ID. `benchmarks/task_atlas/build.py` appends new IDs; experiment selections only filter visibility.
- Use `git ls-files` to inventory maintained files. Data, models, results, and historical experiments remain local and ignored; avoid broad searches through them.
- Benchmark inference evidence is preserved in Git under `benchmarks/inference_records/`: include trajectories, CLI events/sessions, model-call records, generated patches, and grading summaries in commits and requested pushes. Preserve partial attempts and failures; never delete these records as disposable experiment output. Runtime workspaces, caches, credentials, weights, and reference/verifier patches remain excluded.
- Historical directories use source allowlists in `.gitignore`. When promoting a maintained module, update its directory's allowlist and retain its runtime dependencies and relevant regression tests.
- Read the relevant README and nested `AGENTS.md` for the files you change. Historical PLAN/STATUS files are receipts, not current instructions.
- Preserve live workers' imported sources and pinned snapshots. Keep retained inputs, failures, controls, checkpoints, and result bytes intact.
- Never expose reference fixes or verifier internals to an acting model. External SFT has its own stricter holdout contract in `benchmarks/sft_data/README.md`.

# Shared workstation

- Store generated training/evaluation outputs, checkpoints, traces, and per-run caches on `/alex/gemma_swe_artifacts/`. Repository result/experiment paths use local symlinks to that disk. Keep downloaded `models/` and `data/` intact; commit code before user-authorized cleanup of disposable experiment artifacts.
- The primary agent coordinates GPU, Docker, serving, and heavy profiling after checking live owners, lab leases, CPU/RAM, disk, and ports. Assign bounded jobs with specific GPU UUIDs and resource limits.
- Physical GPU6 and unrelated services are excluded. Controlled six-GPU comparisons reserve GPUs0–5 without competing experiments. Owned or leased cards remain unavailable at low utilization.
- When developing mega kernels for the 3× RTX 5090 + 3× RTX 4090 setup, explore assigning more useful data and compute to the 5090s based on measured compute speed, memory bandwidth, and available VRAM, while preserving the global batch and correctly weighted training objective; validate any MFU improvement end to end, including communication and synchronization costs.
- Check `benchmarks/training_perf/gpu_queue.py status` at GPU admission and completion. Prepare useful bounded successors while work runs; release finished leases promptly. Respect paused/completed workloads.
- Keep availability monitoring local and quiet. Do not enable `gemma-swe-gpu-queue-notify.service` or deliver GPU telemetry into chat.

# Verification

- Run the relevant CPU regression suite first; use the commands in the scoped README. Budget process/distributed tests and avoid duplicate successful checks without a new reason.
- Training and arithmetic changes follow `benchmarks/training_perf/AGENTS.md`. Preserve each workload's objective and distinguish numerical, performance, and training-quality evidence.
