# Complete model with grouped same-tree attention

V67 connects the independently closed V65 four-position attention callback via
sealed runtime66. Exactly one of893 runtime files differs from original33.
V65 candidate is BF16-exact to the old callback/captured outputs on actual
local/global/shared fixtures, passes native vLLM and independent scalar-FP64
checks, and has1.7x local/1.21x global short operation gains. V66 compiles the
entire unchanged task graph for both architectures with zero spills and99600
shared bytes. These prerequisites do not establish a complete model gain.

All V60 per-token tensor/storage checks,64worker/4scheduler geometry, native
stock worker/fresh reference/621 tensor/15 exact KV handoff checks remain.
Stop at first reference-token difference or >4x debug slowdown after8 steps.
Bounds:9 controls+2head tokens+1prefill+at most511 model steps;Docker8CPU32GiB
450s,parent480s,queue10CPU40GiB540s,GPU1only,GPU6excluded. No full quality,
serving,resident loop or600s promotion follows from a short successful screen.

```sh
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python benchmarks/.venv/bin/python python -B -m unittest discover -s benchmarks/training_perf/mpk_staging/e2b/full_step_v67 -p 'test_*.py' -v
```
