# Captured GELU with BF16 rounding accounted for

V51 retains V46's capture provenance, GPU operation and sealed runtime33.
It follows the user's request to resolve the conflicting numerical gate by
reading Mirage's paper. The paper separates mathematical equivalence and
floating-point stability; it does not prescribe our numeric tolerances.
The recorded interpretation is in the preparation `numerical_policy.json`.

Exact retained native BF16 bits and raw FP64 relative-L2 <= .01 remain required.
For each FP64 reference element r, the unavoidable BF16 error is
abs(round_BF16(r) - r). The independent outlier gate requires
max(max(abs(candidate - r) - unavoidable_error, 0)) / RMS(r) <= .1.
Raw error, minimum rounding error and excess error are reported separately.
This is a declared change from V46's impossible absolute gate, not a claim
that its old failure passed. A wrong native fixture still fails independent
reference checks. Native mismatch is always rejected.

Run CPU regressions before any bounded GPU operation screen:

```sh
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python benchmarks/.venv/bin/python python -B -m unittest discover -s benchmarks/training_perf/mpk_staging/e2b/compiled_gelu_rounding_v51 -p 'test_*.py' -v
```

This operation screen does not establish model quality, serving correctness
or a ten-minute performance gain. Earlier versions and failures remain sealed.
