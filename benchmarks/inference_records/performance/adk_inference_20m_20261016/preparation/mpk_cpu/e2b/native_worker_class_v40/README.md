# Native worker-class control

V39's no-observer phase reproduced all nine V37 responses exactly, including
377 tokens instead of the original335. It initialized no capture buffers or
hooks, and its allocation-only successor did not run. Buffers/copies are therefore
not required for the observed mismatch; they are not established as its cause.

This control reuses the exact earlier state-control worker and its four frozen
dependencies. The first fresh process uses automatic native worker selection;
the second changes only `worker_cls` to an empty subclass of that same native
Worker. Neither adds execution methods, allocations, observer hooks or pre-request
identity RPCs. Both retain the old post-response state RPC, including registered
tensor hashes and actual runtime settings. A CPU AST check proves that class
selection is the worker's only change. State reports remain diagnostic evidence.

The original335 target must pass after the first nine responses before the
second process starts. Failed/partial attempts remain retained. This does not
replace the original reference, excuse prior full-prefix mismatches, or qualify
quality, Mirage arithmetic, model decoding or speed. Maximum18 responses,
GPU1 only, two sequential270-second Docker phases at8CPU/32GiB, one700-second
queue lease at10CPU/40GiB. No automatic GPU successor.

```sh
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python benchmarks/.venv/bin/python python -B -m unittest discover -s benchmarks/training_perf/mpk_staging/e2b/native_worker_class_v40 -p 'test_*.py' -v
```
