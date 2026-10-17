# Actual represented attention fixture capture

V62 retains V60 model arithmetic, native request policy and64worker/4scheduler
geometry. It attaches six owned BF16 outputs for Q/RoPE and attention at layers
0,4,15, covering local/global and shared-KV reads. All buffers join alias/shape/
precision validation. After the first completed model step, Q, valid contiguous
K/V and current callback output are copied to an external tensor payload. This
is actual MPK query/current-token KV plus independently verified native-prefill
KV, not a capture of native attention's original query. Native backend options
are recorded from the live original implementation. Every source remains pinned.

This provides represented inputs for separate native-vLLM/current/candidate/FP64
attention checks before admitting a synchronization change. It preserves the
first-prefix mismatch and >4x slow-debug guard; no quality/speed promotion.
Bounds:9native controls+2head tokens+1prefill token+at most511 model steps,
Docker8CPU32GiB450s,parent480s,queue10CPU40GiB540s,GPU1only,GPU6excluded.

```sh
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python benchmarks/.venv/bin/python python -B -m unittest discover -s benchmarks/training_perf/mpk_staging/e2b/full_step_v62 -p 'test_*.py' -v
```
