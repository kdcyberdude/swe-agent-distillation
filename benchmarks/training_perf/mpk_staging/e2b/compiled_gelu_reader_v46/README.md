# Verified native activation reader

This reader adapts the existing two-operation mode10 worker to the independently
closed V45 previous-snapshot format. It reads retained outputs/bindings and the
hash-bound external activation payload on the artifact disk. Tensor bytes are
never copied into inference records. It requires original335, six boundaries,
334/445 useful snapshots, the separate335/446 observation and621 registered
model tensors. Metadata and payload hashes are checked before tensor loading.

The GPU operation and numerical comparison functions are AST-identical to V38.
The .01 relative-L2/.1 maximum-error-over-RMS limits and exact native BF16 bits
remain unchanged. Full validation rejects the actual failed native layer0 floor
before device modules or any GPU launch. No operation or ten-minute run is
admitted. The user's numerical-policy question remains pending; this is reader
and admission-guard preparation only.

The existing sealed runtime33 resource and Torch attachment proofs remain valid
for unchanged GPU code. They do not prove operation execution or performance.

```sh
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python benchmarks/.venv/bin/python python -B -m unittest discover -s benchmarks/training_perf/mpk_staging/e2b/compiled_gelu_reader_v46 -p 'test_*.py' -v
```
