# Training performance

Tools for small/large Gemma SFT, complete-cycle GRPO experiments, and measurement on physical GPUs0–5. Read the scoped [training contract](AGENTS.md) for numerical/quality qualification. GPU6 is excluded.

## Maintained entrypoints

| Location | Purpose |
| --- | --- |
| `prepare.py`, `prepare_varying.py` | Freeze admitted external SFT fixtures with exact tokenizer and target-mask checks |
| `sft.py` | Small/large SFT runs, profiling, and optional adapter/quality readouts |
| `run.py` | Bounded launch wrapper with source snapshots, GPU leases, and telemetry |
| `gpu_queue.py` | Lease-aware admission and prepared bounded experiment dispatch |
| `references.json`, `energy.py`, `counter_windows.py` | Hardware references, energy, and measurement accounting |
| `baseline_32k.py`, `improvement_timeline.py`, `simple_hardware_overview.py` | Build local evidence dashboards |
| `research/README.md` | Durable user-provided paper/repository/tutorial index |

The 31B SFT path depends on the retained QAT factory v25/native-linear v4 import chain in `grpo_workstation_lab/adapters/`; older imported versions are dependencies. GRPO runs use source-pinned cycle controllers and queue manifests rather than a universal training CLI. Do not infer training quality or a qualified 32K baseline from an entrypoint's presence.

## Queue and inputs

```sh
uv run --no-project --python benchmarks/.venv/bin/python python benchmarks/training_perf/gpu_queue.py status
uv run --no-project --python benchmarks/.venv/bin/python python benchmarks/training_perf/gpu_queue.py enqueue manifest.json
```

Consult live owners and lab leases at admission/completion. Prepared jobs need pinned sources, a decision, and CPU/GPU/RAM/time/output bounds. Controlled performance comparisons reserve all GPUs0–5; disjoint diagnostic probes do not establish isolated timing. Monitoring stays local and quiet.

`prepare.py --context short` and `--context 8k` create bounded diagnostic fixtures from existing admitted `data/sft_seed/` windows and local tokenizers. They do not create a 32K workload. Use the [SFT data workflow](../sft_data/README.md) for admission/rebuilding, then inspect `sft.py --help` for the selected workload's explicit options.

## Evidence and dashboards

Receipts, queue state, dashboards, and source snapshots live in the ignored `benchmarks/results/training_perf/` tree. Historical research proposals/readouts and PLAN/STATUS/history logs remain local; fresh clones contain maintained runtime dependencies and the durable research index, not those old artifacts. Read actual receipts for state and scope.

See [dashboard operation](improvement_timeline_README.md) to build or inspect retained measurements. Missing evidence stays unknown; separate provisional performance, numerical qualification, and training quality.

## CPU checks

```sh
uv run --no-project --python benchmarks/.venv/bin/python --with pytest python -m pytest benchmarks/training_perf
```

Root `pytest.ini` also includes `benchmarks/sft_data` in the default CPU suite and excludes archived research/results. Tests use retained fixtures, CPU tensors, mocked GPU sensing, and temporary leases; bound math threads and account for process/distributed cases. Run relevant checks for a change and reuse successful unchanged evidence.
