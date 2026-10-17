# Fresh native reference and actual full-model diagnostic

V59 uses the stock native worker with the original frozen nine-request warming
history, precision, caps and seeds. V56-V58 show historical text can vary before
Mirage executes. Historical differences remain diagnostics. The current process
produces a fresh native B1 reference on original public inputs. All621 original
loaded checkpoint tensor bytes must match. Full quality and final600s gates stay open.

V51 already independently qualified the compiled GELU on actual inputs. This
reuses that evidence and removes fixed334/445 activation recapture. Native cap2/
cap1 must match the fresh target prefix. All15 KV owners must equal their actual
native physical pages. Live tensors feed the V52 graph and sealed runtime33;
V54 independently closes precise SM89/120 full-worker resources. Original native
None/empty suppression semantics and greedy sampling remain. First real logits
and full-model raw traces are retained. Stop at the first fresh-reference token
difference or greater-than4x slowdown after8 steps excluding first trace export.
No model-quality or speed promotion follows from diagnostic success.

Bounds:9 native controls,2 diagnostic tokens,1 prefill token,at most511 model
steps;Docker8CPU/32GiB/450s,parent480s,queue10CPU/40GiB/540s,GPU1 UUID only.
GPU6 and unrelated leases remain excluded. Resident progression, serving quality
and matched600s MFU/bandwidth/power/prefill/decode comparison remain unqualified.

```sh
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python benchmarks/.venv/bin/python python -B -m unittest discover -s benchmarks/training_perf/mpk_staging/e2b/full_step_v59 -p 'test_*.py' -v
```
