# Native binary reader correction

V34 stopped during warm-up before producing responses because Torch launchers
omit `.bin` when `store_cubin=False`. Its failed run and independent closure
remain retained. V36 was withdrawn before execution: the installed static loader
clears both `cubin_path` and `cubin_raw` after loading.

V37 changes only the metadata reader in the frozen V34 diagnostic. It binds the
winning compile result to the actual launcher by config identity and kernel
identity in the launcher's globals. Ordinary launchers expose `bin.asm['cubin']`.
Static launchers bind the kernel's `run` method; the reader recovers a cleared
path with the installed loader's hash/name rule and reads the private cache.
The reader never mutates, loads, compiles, or launches the original kernel.

The CPU probe uses both actual pinned Torch launcher builders and the actual
Python static `load_kernel` body. A fixture replaces the C loader; there is no
real GPU kernel or CUDA context. It reproduces the cleared post-load path,
checks the original binary digest and seven rejected bindings, and reports zero
CUDA calls. The earlier path-recovery failure and fixture-cleanup failure are
retained with their exact sources. Four independent closure tests reject stale
and foreign attempts and retain terminal failures.

Run closure tests with:

```sh
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python benchmarks/.venv/bin/python python -B -m unittest discover -s benchmarks/training_perf/mpk_staging/e2b/native_boundary_v37 -p 'test_*.py' -v
```

The queue diagnostic preserves V34's observer, native worker, arithmetic,
original B6/B1/B1/B1 history, seeds, caps, exact 335-token target and required
334 CUDA-graph copy replays. Eleven installed image-source hashes are checked.
It remains bounded to GPU1, 600 seconds inside Docker and 700 seconds in the
queue. Run `audit.py` only after the exact V37 terminal receipt exists. This
stage cannot qualify Mirage arithmetic, a model step, quality or speed, and
admits no automatic GPU successor.
