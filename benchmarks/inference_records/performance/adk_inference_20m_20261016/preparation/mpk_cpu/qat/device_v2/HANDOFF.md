# Original-QAT device tile: CPU build milestone

`mpk_staging/qat/device_v2/qat_tile.cuh` now contains a **device-callable**
M1×N64×K128 packed-QAT projection callback. It compiles for SM89 andSM120 using
the exact native Marlin BF16×BF16→FP32 `mma` helper. Five stdlib fragment-map,
packed-word/group and BF16 weight-staging tests pass. No GPU execution or tensor
payload export has occurred; this is not numerical/quality qualification.

The callback reads original checkpoint-layout packedI32[N,16] and original
BF16scale[N,4]. It decodes unsigned nibbles minus8 to exact BF16 signed integers,
multiplies original BF16 scales with `__hmul2` (BF16-rounded weights), and feeds
eight consecutive native m16n8k16 BF16/FP32 MMA operations into FP32 accumulators,
then stores BF16 outputs. It never creates a dense serving weight matrix. Four
warps cover64 columns in two8-column subtiles each; inactive padded model rows
are zero and never counted as useful work. There are no CTA/global barriers.

This establishes an executable local group-dequant/MMA path, **not equivalence
to a full native Marlin projection**. Original Marlin repacking, scheduling,
split-K workspace/global reductions, tile order and full-model integration remain
separate contracts. Numerical gates stay .01 relativeL2 and .1 maxAbs/referenceRMS
against original represented input/weight/scale FP64; native BF16-bit diagnostics,
frozen output/logprob and full functional quality remain unchanged. Existing
layer35 BF16 representation-floor failure remains binding and is not retried.

Exact source resolution: installed wheel `_version.py` reports `gced6857af`.
The obsolete source path `csrc/quantization/marlin` returns404 because Marlin
moved to `csrc/libtorch_stable/quantization/marlin`. The exact40-character commit
is `ced6857afa0ea7b2e3f0846a62e1394e90f15607`; it is available. No source capability
blocker is inferred from the resolved404. `native_source_manifest_v1.json`
records exact upstream source URLs/hashes. Additional `core/scalar_type.hpp`
and build-source provenance are included in the final handoff manifest.

Native staging source evidence: `dequant.h:174–198` converts offset8 INT4 to
BF16; `marlin_template.h:104–113,1072–1073` applies original grouped scales via
BF16 `__hmul2` before MMA; `marlin_mma.h:68–77` emits
`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`. These are source facts,
not a claim that our new callback was numerically tested on GPUs.

The first CPU build failed both architectures because a native constexpr
ScalarType `.id()` call was used directly from device template arguments.
Exact failed callback/harness/compiler bytes are preserved in `compile_sources_v1/`
and `compile_v1.json`. A surgical namespace constexpr preserves the same ID and
removes that call site. `compile_v2.json` records both successful builds:
44 registers, zero stack/spills, zero barriers on both targets. Both use explicit
architecture flags, C++17, one compiler thread, core31, <=2GiB/process and a
30-second total slot. No CUDA runtime initialization, Torch import or kernel
launch occurs. Native CMake obtains Torch COMMON_NVCC_FLAGS, which includes
`--expt-relaxed-constexpr`; our build passes without adding that flag. It also
does not add fast-math or change arithmetic precision. Full original wheel build
flags are not reconstructed solely from release CMake; image/binary binding is
still required for a GPU admission.

No Task126 registry callback was installed in live MPK sources and no GPU job is
requested yet. The compiled wrapper is a standalone compile harness, not a
persistent scheduler launch or trace. Next CPU input-export request is bounded:
core31, one process, <=1GiB RAM/30s, CUDA_VISIBLE_DEVICES empty. Trusted retained
layer15 input `capture/common/layer15.pt`, SHA
`7def67b57219551e2c7e0172ae54876ab3a7ae4fb00878765df4df73205e5f2d`, contains
BF16[1,21504]; copy first128 represented values only. Read original safetensors
payload by bounded byte ranges for two N64×K128 tiles (rows0–63 and64–127),
each4KiB packed plus512B scales. Activation is256B. Do not load full weights.
Export exact input hashes/header/source provenance and retain original data.

After that CPU gate, integrate immutable Task126 dispatch into a private staging
snapshot and prepare actual native-Marlin tile control plus FP64/bit gates and
two-task persistent trace. Only then can a GPU request specify its exact command,
UUIDs, numerical/trace gates, outputs and decision rules. A successful tile trace
would prove a representative persistent subgraph, never complete 31B decoding
or a persistent vLLM serving pipeline.
