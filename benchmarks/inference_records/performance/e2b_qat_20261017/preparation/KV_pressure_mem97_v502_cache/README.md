# Closed memory97 native pressure observations

An independent streaming audit reproduces all 48 per-rank/interval/field
statistics from the original closed native metric bytes. It checks the original
metric/window/measurement/receipt hashes, monotonic cumulative preemption
counters, terminal exit zero and the original invalid useful-work ledger.
The [reproduction](independent_reproduction.json) brackets all four preemption
counter rises within the 120-second measured interval after 480 seconds warm-up.

| Rank | GPU | Mean measured running requests | Mean / max measured KV usage | Measured preemptions |
| --- | --- | ---: | ---: | ---: |
| 0 | 5090 | 110.95 | 47.45% / 58.26% | 0 |
| 1 | 5090 | 113.12 | 53.52% / 63.73% | 0 |
| 2 | 4090 | 118.01 | 92.93% / 99.59% | 1 |
| 3 | 4090 | 117.26 | 95.99% / 99.95% | 3 |
| 4 | 4090 | 112.90 | 87.66% / 98.23% | 0 |
| 5 | 5090 | 100.71 | 44.19% / 50.19% | 0 |

Rank3's first observed increase is bracketed by campaign seconds
488.287–489.488; rank2's by 509.776–510.904. Later rank3 increases are bracketed
by 550.093–551.260 and 572.441–573.638. These are roughly 1.1–1.2-second scrape
brackets, not exact scheduler-event times or exact peak-at-preemption values.
Neither all preemptions during warm-up nor a host descriptor shortage explains
this closed trial's invalid measured ledger. Its recorded worker admitted
soft NOFILE4096, and the original native preemption/work guards remain binding.

The observed imbalance supports investigating per-rank scheduling and memory
pressure. It does not establish causality, a safe concurrency cap or an optimal
allocation, nor show that moving the fixed task cohort between ranks preserves
quality. Native engine initialization constructs its executor and initializes
KV caches before constructing the scheduler; a scheduler-only token-budget
override would not reproduce a smaller startup/profile memory allocation.
The captured native source for that ordering is in
[the pool audit](../native_KV_pool_v555/core.py).

No run setting, model arithmetic, input, actor lane, sampling policy, quality
margin or acceptance gate changes. The current-control five-second profiler is
already prepared by another session and remains the preferred next diagnostic
if the corrected graph screen supplies no valid >50% candidate. This analysis
adds no GPU job. See [original readout](native_counter_readout.json) and
[reproduction source](../audit_KV_pressure_mem97_v502_cache.py).

Reproduce on one idle-priority CPU outside the running worker's CPU0–25 set:

```sh
env UV_CACHE_DIR=/tmp/gemma-swe-resume-uv CUDA_VISIBLE_DEVICES= \
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
  taskset -c 26 chrt --idle 0 ionice -c 3 \
  uv run --no-project --python benchmarks/.venv/bin/python python -B \
  benchmarks/inference_records/performance/e2b_qat_20261017/preparation/audit_KV_pressure_mem97_v502_cache.py
```

The output uses exclusive creation to preserve the original reproduction.
