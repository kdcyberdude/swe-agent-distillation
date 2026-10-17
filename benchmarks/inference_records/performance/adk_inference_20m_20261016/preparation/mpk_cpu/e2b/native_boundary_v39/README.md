# Native observer allocation isolation

V37 completed nine native responses but changed the original335-token target to
377 tokens. The earlier state-only control reproduced335. This bounded control
separates observer initialization from graph hooks/copy nodes before admitting
any further Mirage operation or model work.

Both fresh processes use the same custom worker class, original BF16 checkpoint,
private compiler-cache seed, native B6/B1/B1/B1 history, engine42/request seedNone,
natural512 cap,32K configuration and pinned image. The first process skips all
observer initialization. Only if its target exactly reproduces the original335
tokens does the second process allocate the same25 CUDA buffers (116,888 bytes)
and perform the original arm/reset, returning before installing any code-loader
hook. No capture tensors are exported. Hook identity, module markers, callback
counts and device copy counters must show no observation activity.

Each process has a270-second Docker limit,8 CPU/32GiB bounds and the original
GPU1 UUID. Both run sequentially under one700-second,10 CPU/40GiB queue lease.
This is a diagnostic with at most18 responses; no full-quality, performance,
numerical or Mirage promotion and no automatic GPU successor.

Run CPU source/gate/control-flow regressions before admission:

```sh
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python benchmarks/.venv/bin/python python -B -m unittest discover -s benchmarks/training_perf/mpk_staging/e2b/native_boundary_v39 -p 'test_*.py' -v
```

The copied native controller/observer preserve the original arithmetic and
sampling. Changes are limited to the two phases, disabling hook installation,
the shortened bounds and allocation metadata. Independent CPU closure requires
the exact V39 terminal receipt and retains failures and partial attempts.
