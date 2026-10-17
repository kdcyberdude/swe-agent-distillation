# CPU validation cost and narrow launch timing diagnostic

V60 preserves V59's original native requests, stock worker, fresh native target,
621-checkpoint-tensor checks, 15 exact KV handoff checks, model arithmetic and
64-worker geometry. It retains every per-token tensor inspection and validation.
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
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python benchmarks/.venv/bin/python python -B -m unittest discover -s benchmarks/training_perf/mpk_staging/e2b/full_step_v60 -p 'test_*.py' -v
```
