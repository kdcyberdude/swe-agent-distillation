# Native Marlin launch-family operation screen

This investigation follows the closed V319 current-configuration profile:
Marlin accounts for41.48–50.44% of summed named-kernel time. The separate CUDA
graph spans remain unattributed, so this fraction is not a whole-job speedup
bound. V39 already rejects slower Triton and a blanket decoded-weight cache;
V273's Humming candidate fails fixed accuracy limits. Those controls are reused.

The captured official sources are the exact installed vLLM commit
`ced6857afa0ea7b2e3f0846a62e1394e90f15607`. Git-blob checks pass; both installed
Python wrappers match upstream byte-for-byte. See the adjacent
[source capture](../marlin_dispatch_source_v336/capture.json),
[dispatcher](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/csrc/libtorch_stable/quantization/marlin/marlin.cu)
and [compiled kernel families](https://github.com/vllm-project/vllm/blob/ced6857afa0ea7b2e3f0846a62e1394e90f15607/csrc/libtorch_stable/quantization/marlin/generate_kernels.py).
The default dispatcher chooses its first valid layout. Its public forced-tile
branch fixes256threads and cannot select the two compiled128-thread families.

A small host adapter calls the existing exported kernel selector and validator,
then launches those compiled kernels. It builds no CUDA kernel and keeps the
stream, BF16 operands, W4/group32 weights, non-atomic accumulation and FP32
reduction. The M64/K64/N128 control uses one CTA per SM; the M48/K64/N128
candidate uses two, with128threads each. Their source-derived shared-memory
requirements are52,224 and43,008bytes. The candidate must pass the native
configuration validator and actual CUDA occupancy of at least two resident
CTAs. Its row partition handles the native kernel's floor division, including
the32-row tails at M128/8192. These layouts change arithmetic grouping and
require the original accuracy gates.
The native ABI path must first reproduce every public-native BF16 output word.
Every graph output word must match its own eager operation; full outputs must
be finite. Actual64-row/all-column FP64 and candidate/native limits are unchanged.

CPU338 compiles the adapter, then exits1
at03:42:41UTC after4.94seconds because loading the GPU library needs
`libcuda.so.1`, deliberately absent from the CPU-only container. The original
failure, compiler outputs and ten source pins are retained. Corrected CPU340
checks native export names without loading that library and keeps dynamic ABI
and native-output proof mandatory on GPU. Its eleven-pin build passes
at04:02:01UTC after4.88seconds;21files and all source pins are retained.
Four focused CPU regressions pass for the refined occupancy layout. The approved
CPU342 retry completes at05:07:58UTC after5.67seconds. All20actual C++ partition
cases cover every row and tail; native exports and the null-input guard pass
without CUDA initialization. Its22pins and31retained files are preserved.

V341 is prepared only after actual CPU342 success. It reuses the original six
matrices at M128/8192 and the original FP64 references.
Each architecture gets one canonical GPU0/2 lease,4CPUs,24GiB queue/22GiB Docker,
12GiB GPU and420seconds including cleanup. Ten rotated warm/256MiB-evicted
samples cover eager and actual CUDA graph execution. A CPU graph fixture passes;
The bounded controller
diff adds only a read-only adapter mount, with an exact inverse source proof.

Both49-pin GPU0/2 jobs complete with exit0 at05:13:37/05:13:31UTC after
37.92/31.46seconds. Every native ABI output word, full-output finite check,
graph/eager word comparison, actual residency guard and original FP64 limit
passes in all12cases on each architecture.

CPU344 completes at05:15:15UTC after10.87seconds. It retains both terminal
outcomes before rederiving all sampled errors and timing medians in the pinned
CPU-only image. All49queue pins and52runtime inputs per architecture verify;
its own59source pins and worker receipts are also retained. FP64 reference
tensor bytes stay on the artifact disk. The pre-enqueue input-count guard
failure is preserved in [its receipt](enqueue_guard_failure_v345.json).

| M8192 graph native/candidate ratio, all six matrices and both cache states |5090 |4090 |
| --- | --- | --- |
| M64/one CTA |0.855–0.895 |0.908–0.952 |
| M48/two CTAs |0.881–0.944 |0.934–0.989 |

Every ratio is below1: both families are slower than native. Neither satisfies
the predeclared10% graph-gain criterion. This branch is rejected without further
geometry or full-model trials. ADK MFU, sustained600seconds and task accuracy
receive no qualification from these operation results.
