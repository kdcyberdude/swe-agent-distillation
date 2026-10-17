# Actual captured compiled GELU operation screen

This worker prepares a two-operation ONEPASS screen using the sealed mode10
runtime33. It accepts actual retained layer0/15 native gate/up and GELU outputs
only after an independent original335 capture audit passes. It checks the source
and dependency manifests before device imports. No GPU run is admitted yet.

Each candidate output must match actual native BF16 bits and an independent
FP64 formula on the represented BF16 inputs, with unchanged relative-L2 `.01`
and maximum-error/RMS `.1` limits. Both task125 operations must appear in a
paired raw profiler trace. All input/output/profiler owners survive completion
of both persistent streams. Outputs begin as NaN to expose unwritten elements.
The worker has no model or timing qualification and generates no tokens.

The two real operation registrations and whole worker already compile for
SM89/SM120 in runtime33. This screen attaches real inputs and output buffers;
the CPU-only symbolic generated bindings remain excluded from execution.
The actual Torch tensor attachment methods also retain all four CPU fixture
owners and emit both tasks; that graph's complete SM120 host bindings compile
without CUDA. Its CPU-address bindings are explicitly excluded from execution.

Run the four focused numerical/admission regressions with:

```sh
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python benchmarks/.venv/bin/python python -B -m unittest discover -s benchmarks/training_perf/mpk_staging/e2b/compiled_gelu_v38 -p 'test_*.py' -v
```
