# Training performance

Tools for small/large Gemma SFT, complete-cycle GRPO experiments, and measurement on physical GPUs0–5. Read the scoped [training contract](AGENTS.md) for numerical/quality qualification. GPU6 is excluded.

## Maintained entrypoints

| Location | Purpose |
| --- | --- |
| `prepare.py`, `prepare_varying.py` | Freeze admitted external SFT fixtures with exact tokenizer and target-mask checks |
| `sft.py` | Small/large SFT runs, profiling, and optional adapter/quality readouts |
| `small_sft_run.py`, `small_sft_*attention*.py`, `small_sft_mlp_replay.py`, `small_sft_rmsnorm.py` | Resident E2B natural-32K SFT; opt-in optimized/global-cache7 recipe sustains41.45% useful MFU, with every minute above40%; see [usage and qualification](small_sft_README.md) |
| `small_sft_readout.py` | Validate closed small-SFT600 evidence, common-window counters/energy, and matched held-out checkpoint provenance |
| `small_sft_mixed_run.py`, `small_sft_mixed_readout.py` | Opt-in E2B FP16 frozen MLP/BF16 state: sustains 50.64% BF16-reference MFU with every minute above 50%, versus 38.90% precision-normalized efficiency; see [arithmetic, quality and whole-job evidence](small_sft_README.md) |
| `small_sft_bf16_balanced_run.py`, `small_sft_bf16_balanced_readout.py`, `small_sft_bf16_balanced_job_readout.py` | BF16/F32 E2B natural32K/rank32 SFT: **50.72% useful MFU over600s**, every minute above50%, both matched17 NLL seeds pass; cold job115.77s versus132.23s with10.56–10.63% less six-board energy. See [runtime and qualification](small_sft_README.md). |
| `run.py` | Bounded launch wrapper with source snapshots, GPU leases, and telemetry |
| `gpu_queue.py` | Lease-aware admission and prepared bounded experiment dispatch |
| `large_sft_run.py`, `large_sft_attention.py` | Queued natural-32K large SFT experiments with original or opt-in fused attention |
| `large_sft_attention_probe.py`, `large_sft_quality.py`, `large_sft_readout.py` | Attention oracle checks, common-native held-out scoring, and closed-run MFU/energy accounting |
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

`large_sft_run.py --plan PLAN --output OUTPUT` runs only through the queue with an explicit source-pinned plan. It preserves the six natural documents, QAT checkpoint, rank32 LoRA, original masked loss and AdamW. Pilot plans request a fixed number of genuine updates; sustained plans require at least600 post-warmup seconds. Optional held-out scoring runs after measurement and state export. `large_sft_readout.py --closed JOB --output REPORT` validates retained sources and reports conservative event and cumulative-energy bounds. Fused attention changes arithmetic and remains opt-in until its operation, training-quality and sustained-performance evidence is assessed separately.

`prepare.py --context short` and `--context 8k` create bounded diagnostic fixtures from existing admitted `data/sft_seed/` windows and local tokenizers. They do not create a 32K workload. Use the [SFT data workflow](../sft_data/README.md) for admission/rebuilding, then inspect `sft.py --help` for the selected workload's explicit options.

## Evidence and dashboards

Receipts, queue state, dashboards, and source snapshots live in the ignored `benchmarks/results/training_perf/` tree. Historical research proposals/readouts and PLAN/STATUS/history logs remain local; fresh clones contain maintained runtime dependencies and the durable research index, not those old artifacts. Read actual receipts for state and scope.

On this workstation, `benchmarks/results/` is a local symlink into `/alex/gemma_swe_artifacts/benchmarks/results/`. The queue and bounded launcher default temporary files and TorchInductor/Triton/CUDA caches to each run directory, preserving explicitly configured environment paths. Use `/alex/gemma_swe_artifacts/` for explicit training outputs and per-run caches. Historical disposable outputs were cleared on 2026-10-13; preserve downloaded models/datasets and rebuild any retired control needed by a new experiment.

See [dashboard operation](improvement_timeline_README.md) to build or inspect retained measurements. Missing evidence stays unknown; separate provisional performance, numerical qualification, and training quality.

## CPU checks

```sh
uv run --no-project --python benchmarks/.venv/bin/python --with pytest python -m pytest benchmarks/training_perf
```

Root `pytest.ini` also includes `benchmarks/sft_data` in the default CPU suite and excludes archived research/results. Tests use retained fixtures, CPU tensors, mocked GPU sensing, and temporary leases; bound math threads and account for process/distributed cases. Run relevant checks for a change and reuse successful unchanged evidence.
