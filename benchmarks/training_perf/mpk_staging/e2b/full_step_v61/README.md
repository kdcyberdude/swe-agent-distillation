# Worker and scheduler geometry diagnostic

V61 preserves V60's original native requests, stock worker, fresh native target,
621-checkpoint-tensor checks, 15 exact KV handoff checks, model arithmetic. It changes64workers/4local schedulers to160/32, below the
source maximum160workers. Four schedulers share each scheduler block. The
admitted factory requires actual SM headroom before construction and records
the actual device properties. V60 had a qualified15.20ms profiled event span
and15.53ms mean launch/sync upper bound, with20.86ms debug wall steps; a CPU
check improvement alone cannot resolve this bottleneck. This bounded geometry
screen precedes attention arithmetic changes. It retains every per-token tensor inspection and validation.
The overlap check sorts intervals and caches their ends instead of comparing
every pair. CPU cases compare the new scan with the original quadratic predicate
on 1,500 deterministic cases, including containment and touching endpoints.

The original compiled GPU profiling pointer and events remain unchanged. The
wrapper suppresses Python auto-export during launch, synchronizes the existing
stream, closes the host timing bound, retains the raw first buffer, then uses
the pinned original CSV/Perfetto exporters. This excludes export from the 32-bit
timestamp-wrap bound. The old failed trace receipt is preserved. A CPU test
verifies this order and profiler restoration on success and launch failure.

The same first-mismatch or greater-than4x early slowdown guard remains. Eight
subsequent steps additionally record host launch/synchronization upper bounds.
No model quality or final performance claim follows from this diagnostic.

Bounds:9 native controls,2 diagnostic tokens,1 prefill token,at most511 model
steps;Docker8CPU/32GiB/450s,parent480s,queue10CPU/40GiB/540s,GPU1 UUID only.
GPU6 and unrelated leases remain excluded. GPU profiling remains enabled.

```sh
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python benchmarks/.venv/bin/python python -B -m unittest discover -s benchmarks/training_perf/mpk_staging/e2b/full_step_v61 -p 'test_*.py' -v
```
