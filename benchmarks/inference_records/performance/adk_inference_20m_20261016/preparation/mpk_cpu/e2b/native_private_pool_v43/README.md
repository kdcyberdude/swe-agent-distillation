# Native capture with a private observer allocation pool

Both V42 forwarding/import-only controls reproduce original335 with identical
registered model tensors. V41's default-pool observer still reproduces all nine
V37/V39 responses, including377, and stops before export. These results do not
prove the cause of the mismatch. All original failures remain binding.

This attempt changes only the allocation scope around V41's original25 observer
buffers (116888 bytes). Capture owns one torch.cuda.MemPool; the original
allocation block runs inside torch.cuda.use_mem_pool, then the original native
pool is restored before compilation/capture/execution. The pool stays owned for
the entire capture lifetime. All native math, wrapper source/IR, binary reader,
copy/arm/take behavior and state-controller sampling/history remain unchanged.
CPU AST and allocation fixtures check that scope and ownership without CUDA.
The installed Torch2.13 source supplies this API; newer2.14 side-pool capture
features are not assumed. These buffers are allocated before graph capture.

Require original335 before exporting six real materialized BF16 boundaries,
then334 device replays, epoch1, final consumed position and independent closure.
This tests possible allocation interference; it does not establish a root cause
or qualify Mirage operations/model/quality/speed. Tensor bytes stay on the
artifact disk. Maximum9 responses, GPU1 only, Docker8CPU/32GiB/270s and
queue10CPU/40GiB/400s. No automatic GPU successor.

```sh
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python benchmarks/.venv/bin/python python -B -m unittest discover -s benchmarks/training_perf/mpk_staging/e2b/native_private_pool_v43 -p 'test_*.py' -v
```
