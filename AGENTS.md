# Task references

- `benchmarks/task_ids.json` is the canonical, one-based task index. `#21` means the 21st instance ID in that file (`fastapi_5077`).
- Use this index for task numbers in the atlas, reports, and conversations. Show the original instance ID alongside the number when useful.
- Never renumber or reuse an existing number. `benchmarks/task_atlas/build.py` appends newly imported task IDs to the index. Experiment selections only filter which tasks are visible; they do not define task numbers.

# Parallel benchmark work

- The primary agent coordinates training/profiling GPU allocations after checking live processes and lab leases. Delegate independent research and implementation concurrently with explicit file ownership; assign GPU jobs specific UUIDs, memory limits and bounded lifetimes.
- Keep physical GPU6 and unrelated services out of training experiments. Concurrent isolated GPU probes may use disjoint leased cards; full six-GPU training comparisons reserve GPUs0–5 and exclude competing GPU experiments.
- Keep a running worker's imported implementation files stable. Retain matched inputs, source snapshots, failures and controls; account for shared CPU, RAM, storage, PCIe and thermal contention before attributing speed changes.
- Keep the next bounded experiment ready before a GPU job ends. Release finished leases promptly, run independent analysis on CPU alongside subsequent experiments, and state any dependency that requires idle GPUs.
- Use `benchmarks/training_perf/gpu_queue.py` for local availability status and prepared bounded experiments. Check its status at normal GPU work decisions. Keep monitoring quiet: the user disabled GPU event delivery into chat, so do not enable `gemma-swe-gpu-queue-notify.service` or inject GPU telemetry into Codex turns. Enqueue only useful ready jobs with pinned sources, a decision, and resource/time limits; reserve all GPUs0–5 for controlled performance comparisons. Owned or leased cards remain unavailable even at 0% utilization. Pause dispatch when this goal is paused or complete.

# Optimization qualification

- Optimize in this order: current E2B SFT milestone, Gemma 4 31B QAT SFT, E2B GRPO, Gemma 4 31B QAT GRPO. Prepare independent later stages concurrently; preserve each workload's objective and include the whole GRPO cycle in performance/quality measurements.
- Follow the global staged verification budget: separate implementation repeatability, numerical accuracy and training quality. Exact hashes are diagnostics; floating-point or final-state differences alone do not disqualify an arithmetic-changing candidate.
- Screen affected operations on retained representative inputs first. Compare native and candidate against a higher-precision reference with identical represented BF16 inputs and incoming gradients; set tolerances before evaluation and inspect forward/backward errors and significant outliers separately.
- Reserve longer matched training and held-out quality checks for proposed best configurations or accumulated milestones. Record the decision and bounded resource cost before an expensive evaluation; reuse fixtures/reference results and avoid repeating successful checks without a reason.
- Keep provisional performance visible separately from numerical and training-quality qualification. In distributed failures, locate the first local divergence from a common checkpoint; all-rank reduced-gradient differences do not prove independent failures on every GPU. Compare time and energy to equivalent quality as qualification advances.
