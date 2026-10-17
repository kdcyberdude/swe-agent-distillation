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

Run the checks with the repository CPU environment:

```sh
uv run --no-project --python benchmarks/.venv/bin/python python -B -m unittest discover -s benchmarks/training_perf/mpk_staging/e2b/compiled_gelu_v32 -p 'test_*.py' -v
```

Before GPU admission, require the unchanged native335 observation control, bind
the actual captured MLP outputs/weights to their original layers, plumb the
no-fast-math policy into an isolated runtime, rebuild its registrar, and retain
real graph/worker compilation. Actual native BF16 bit equality and the unchanged
FP64 limits remain mandatory. The rounding fixture is a formula-level example,
not actual GPU evidence. Full-model norm/RoPE fusion and quality remain open.
