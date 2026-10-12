# Training performance

Tools for small/large Gemma SFT and GRPO on GPUs0–5. GPU6 is excluded.
The optimization goal remains active; measured hardware peaks are references,
not proof that a workload has reached its limit.

## Progress

See the [active optimization plan](PLAN.md) for priorities, owners and the next decisions.
Use the [shared research links and reading guide](research/README.md) to find
the user-provided papers, repositories and tutorials across sessions.

[Open the four-recipe dashboard](http://127.0.0.1:8878/benchmarks/results/training_perf/improvement_timeline.html).
It shows MFU, memory/PCIe bandwidth and GPU board power over actual IST time.
Hover or click points for scope and evidence. Complete-cycle GRPO results stay
unknown until genuine learner updates and the whole cycle are qualified.

## Files

| Location | Purpose |
| --- | --- |
| `run.py`, `sft.py`, `prepare.py` | Training entry points and workload preparation |
| `gpu_queue.py` | Lease-aware admission and bounded experiment dispatch |
| `references.json`, `energy.py`, `counter_windows.py` | Hardware references and measurement accounting |
| `improvement_timeline.py`, `simple_hardware_overview.py` | Quiet dashboard generation |
| `test_*.py`, `pytest.ini` | Focused CPU regression suite |
| `research/` | Versioned experiments and retained local evidence |
| `../results/training_perf/` | Generated results, receipts, dashboards and live state |

See [dashboard operation and validation](improvement_timeline_README.md) and
[historical experiment notes](EXPERIMENT_HISTORY.md) when those details are needed.

## Queue

```sh
benchmarks/.venv/bin/python benchmarks/training_perf/gpu_queue.py status
benchmarks/.venv/bin/python benchmarks/training_perf/gpu_queue.py enqueue manifest.json
```

Check owners and leases before dispatch. Controlled comparisons reserve GPUs0–5;
low utilization does not release an owned card. Preserve running source pins and
retained failures. GPU monitoring and dashboard refresh stay local and quiet;
the chat notifier remains disabled.

## Tests and maintenance

Run the focused suite with `python -m pytest benchmarks/training_perf`
from an interpreter containing the existing benchmark dependencies and pytest.
The configuration excludes retained research workspaces from collection and
keeps every harness regression. Tests use CPU tensors, mocked GPU sensing and
temporary leases; budget CPU/RAM before running the distributed/process cases.

Use small, focused commits for implementation and cleanup. Save a checkpoint
before moving or deleting code, keep results out of commits, and preserve any
file referenced by active leases or retained evidence. Remove a test only when
its behavior is demonstrably covered elsewhere; keep the coverage evidence.
Current status belongs in the dashboard/receipts, not an expanding README.
