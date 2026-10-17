# Native capture through the state-control flow

V40's automatic and empty-subclass workers both reproduce the original335-token
target, with identical621 registered model tensors/settings. Other batch outputs
differ, so neither is full-prefix or quality qualification. V39's no-observer
run already reproduced all nine V37 responses, including its377-token target;
capture allocations/copies are not necessary to reproduce that failure.

This bounded attempt attaches the unchanged V37 observer, native worker, binary
reader and eight-wrapper inventory to V40's state-controller flow. Its only
worker changes select that native worker, arm before the last B1 call, and export
after all nine replies and the original335 gate pass. It adds no identity RPC
before the first request. Sampling, original prompts/history, cache seed, native
math and334 replay/position/epoch checks are unchanged. A CPU AST comparison
checks the original worker after removing only those explicit capture additions.
The existing post-response state RPC remains after capture. This tests the
combined request-flow correction; it does not isolate or prove a root cause.

Maximum9 responses, GPU1 only, Docker8CPU/32GiB/270s and queue10CPU/40GiB/400s.
No Mirage operation or automatic GPU successor. Real input tensors remain on
the artifact disk; metadata, logs and failures are retained in inference records.
An accepted capture still requires independent closure and native-BF16/FP64
operation checks before any persistent-model or speed claim.

```sh
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python benchmarks/.venv/bin/python python -B -m unittest discover -s benchmarks/training_perf/mpk_staging/e2b/native_state_capture_v41 -p 'test_*.py' -v
```
