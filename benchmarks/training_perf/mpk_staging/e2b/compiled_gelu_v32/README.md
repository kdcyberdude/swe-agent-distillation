# Compiled-native GELU candidate

The eight original cached native wrappers convert the GELU result to FP32 and
multiply by the original BF16 up value before the final BF16 store. Their IR
comments still describe an intermediate BF16 conversion. Use the emitted kernel
as the compiled-reference contract. Existing mode6 materializes that conversion;
its implementation and all pinned stages remain intact.

Mode10 preserves the FP32 intermediate, uses the original polynomial FMA, and
requires libdevice tanh without fast math. The prepared patch adds only the
6144/12288-wide E2B cases to the actual Python/C++ registrar and device callback.
Five CPU checks pass, including original-source dtype inspection, a represented
rounding counterexample, original mode6 preservation, and rejection before graph
mutation. The callback compiles for SM89 and SM120 in the pinned CUDA13.0 image.
These are CPU build results; no GPU or model result is claimed.

The isolated `compiled_gelu_runtime_v33` now links the real registrar and emits
both mode10 operations through the actual C++ graph generator. Its builder sets
the precise compiler flag only after valid mode10 inputs; two additional CPU
checks prove the actual compiler command preserves other modes and removes fast
math for this graph. The complete persistent worker compiles in the pinned image
for SM89/SM120. Each worker's static plus configured dynamic shared memory is
99,512 bytes, below the101,376-byte limit; all reported spills are zero. These
resource checks do not establish runtime occupancy or numerical correctness.

Run the checks with the repository CPU environment:

```sh
uv run --no-project --python benchmarks/.venv/bin/python python -B -m unittest discover -s benchmarks/training_perf/mpk_staging/e2b/compiled_gelu_v32 -p 'test_*.py' -v
```

Before GPU admission, require the unchanged native335 observation control and
bind the actual captured MLP outputs to their original layers. Actual native
BF16 bit equality and the unchanged FP64 limits remain mandatory. The rounding
fixture is a formula-level example, not actual GPU evidence. Full-model
norm/RoPE fusion and quality remain open.
