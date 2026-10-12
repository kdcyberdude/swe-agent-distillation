# Workstation hardware measurement

Bounded hardware, communication, and training diagnostics for physical GPUs0–5. GPU6 and unrelated services are excluded. UUID mappings in `run.py` are workstation-specific; verify live inventory/topology and ownership before running them on another host.

## Entry points

| File | Purpose |
| --- | --- |
| `run.py` | Record hardware/communication baselines, source identity, and owned telemetry |
| `summarize.py`, `summarize_communication.py` | Summarize retained matching-source measurements |
| `run_training.py`, `run_current.py`, `run_eight_capture.py` | Explicit training diagnostic/replay entrypoints |
| `run_deep_current_capture.py`, `summarize_deep_current.py` | Scoped tracing and retained-trace analysis |
| `flops.py`, `host_memory.py`, `pcie_health.py`, `../training_perf/telemetry.py` | Accounting and observation helpers |

Run from the repository root after the primary agent assigns resources. Use a unique create-only label; inspect the chosen command's source/options before dispatch:

```sh
uv run --no-project --python benchmarks/.venv/bin/python python benchmarks/gpu_setup/run.py --label NEW_LABEL --repeats 3
uv run --no-project --python benchmarks/.venv/bin/python python benchmarks/gpu_setup/summarize.py benchmarks/results/gpu_setup/NEW_LABEL
uv run --no-project --python benchmarks/.venv/bin/python python benchmarks/gpu_setup/summarize_communication.py benchmarks/results/gpu_setup/NEW_LABEL
```

Check `benchmarks/training_perf/gpu_queue.py status`, live compute owners, and shared leases before GPU work. Isolate performance comparisons, budget host resources, and preserve running imports/source pins. The measurement scripts do not replace central resource coordination.

## Evidence

Inventory, source snapshots, telemetry, traces, and results live under the local ignored `benchmarks/results/gpu_setup/` tree. Historical driver/replay reports remain there or in local lab receipts; they are not included in a fresh clone. Inspect current boot/driver evidence rather than copying historical hardware-state claims.

Distinguish peer-access capability, remote-memory correctness, synthetic transfer rates, and the path used by actual training. Traces are diagnostics, not unprofiled speed comparisons. Compare identical sources/workloads and report full measured scope, numerical/state checks, and contention.

Driver switching/preparation helpers are retained for explicitly assigned system work. Hardware measurement and repository cleanup do not authorize driver or global NCCL changes.
