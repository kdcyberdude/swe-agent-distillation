# Native previous-snapshot capture

V43's private pool preserves original335 but its unfiltered capture ends at
335 observations/position446, one beyond required useful334/445. V44's new
position-filtered kernel changes the native target417 and remains rejected.

This attempt retains V43's original Torch copies and private pool, and adds
previous value/count/epoch/position buffers. Before each original copy it copies
those current values to previous storage. After original335 passes, export
requires both actual current335/epoch1/446 and separately stored previous334/
epoch1/445. It exports the latter with both records. No count is decremented,
relabelled or synthesized. Native math/IR/cubins/history/sampling remain unchanged.
All49 buffers (233768 bytes) remain owned in the private pool. No new custom
CUDA kernel is introduced into native execution.

Independent closure checks all621 registered tensors, original configuration,
precision, seeds, native bits, six finite BF16 boundaries and334 replay metadata.
The explicit capture worker and auto-sized KV block count are the only allowed
runtime-setting differences: private observer memory can reduce capacity while
the configured .8 memory policy stays unchanged. Require enough actual capacity
for six full32K requests and report both block counts. This allowance is declared
before admission; it is not serving/performance equivalence or a relaxation of
the original335/334/native-BF16/FP64 gates. All other settings must match.

CPU tests check previous/current selection, negative metadata, unchanged native
observer code outside explicit storage/take, private-pool ownership and receipt
binding. Maximum9 responses, GPU1 only, Docker8CPU/32GiB/270s and queue10CPU/
40GiB/400s. No Mirage/numerical/model/fullquality/speed claim or automatic GPU
successor. Tensor payloads stay on the artifact disk.

```sh
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python benchmarks/.venv/bin/python python -B -m unittest discover -s benchmarks/training_perf/mpk_staging/e2b/native_previous_copy_v45 -p 'test_*.py' -v
```
