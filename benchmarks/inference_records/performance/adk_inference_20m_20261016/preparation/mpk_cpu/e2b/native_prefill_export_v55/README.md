# Native V2 prefill export through host metadata preparation

The pinned V2 runner calls `model_state.prepare_attn` before FULL graph replay
and stores actual attention metadata by layer name. Python attention `forward`
is bypassed during FULL replay, so the V18 forward hook cannot establish export
coverage. V55 retains the unchanged host preparer's actual return object, then
copies KV only after the completed cap1 request in the explicit export RPC.
It leaves attention implementations, graph replay and model arithmetic intact.

Export requires the same original GPU1, compiled BF1632K/24K, MP0, no-prefix-cache
configuration and15 Triton KV owners. State metadata now binds independently
closed V45. Padded query metadata is accepted only when exactly one row matches
the completed public prompt length. Each owner's physical pages come from its
actual metadata; reads preserve the native cache's physical strides. Cleanup
restores the preparer on success and failure. Live tensors remain in process.

CPU tests exercise real export methods with explicit opaque fixtures. They do
not allocate CUDA, load weights, or establish native first-token equality,
cache values, full-model output, quality or speed. The native V2 source ABI
probe is retained separately; no GPU run has used this adapter yet.

```sh
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python benchmarks/.venv/bin/python python -B -m unittest discover -s benchmarks/training_perf/mpk_staging/e2b/native_prefill_export_v55 -p 'test_*.py' -v
```
