# Local performance dashboards

`improvement_timeline.py` builds `benchmarks/results/training_perf/improvement_timeline.html`, its detailed view, and JSON from retained metadata. `baseline_32k.py` builds the separate 32K baseline view. Outputs and the evidence they link are local ignored artifacts.

## Reading a result

- Compare the same workload, cohort, allocation, objective, metric, and qualification tier. Preparation timestamps and file modification times do not date experiments.
- Keep provisional performance, numerical accuracy, pilot learning, and broader quality separate. Generation-only and learner-only measurements do not qualify complete-cycle GRPO; zero-variance skips are not optimizer updates.
- Useful MFU is estimated useful model FLOPs divided by the stated hardware reference. GPU utilization and flat plots do not prove a hardware limit. Board energy excludes CPU, RAM, PSU, and cooling.
- Missing measurements, clocks, coverage, and unmatched quality endpoints remain unknown. Blank scheduling intervals do not establish GPU availability.

## Build and refresh

Run a one-shot build on an allocated CPU with bounded math threads and memory:

```sh
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  timeout 120s prlimit --as=1073741824 \
  uv run --no-project --python /usr/bin/python3 python benchmarks/training_perf/improvement_timeline.py
```

Open the generated HTML through the existing local server when available. The simple view uses actual IST time, shared zoom, and evidence links; a fresh clone without receipts cannot reconstruct prior measurements.

`improvement_timeline_sources.json` is the source catalog. The builder reads bounded metadata and hashes evidence; it does not load model tensors, query GPUs, launch experiments, or promote a best configuration.

For an assigned background watcher, use `--watch --interval 60` with a bounded CPU/RAM allocation and a recorded PID/source receipt. It stays quiet, defers refresh during controlled comparisons, and respects pause/completion. Python changes require restarting that owned watcher because it imports code once; catalog changes are read on refresh. Do not install a chat notifier.

The displayed snapshot time records refresh delay. The served simple view polls local JSON once a minute while visible; an offline HTML file is a snapshot. Check source values, qualification, timestamps, and evidence links after changing catalog/rendering code.
