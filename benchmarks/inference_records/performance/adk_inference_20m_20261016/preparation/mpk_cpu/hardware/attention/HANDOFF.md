# Dedicated E2B attention: CPU-ready device code and staged registration

Original checkpoint/source contract was read directly: BF16 Q/K/V, eight Q heads and one KV head, scale1.0; sliding head256 attends `[max(0,p-511),p]`, full head512 attends `[0,p]`. Current decode position must remain0..32767. Compaction does not reset positions inside a live imported cache. Layers0–14 own/write caches; shared layers15–34 read owner13(sliding)/14(full), never overwrite them. NativeQ/K normalization, RoPE and V normalization are separate prior tasks.

## Implemented

- `mpk_staging/hardware/gemma_attention/gemma4_attention.cuh`: actual128-thread persistent-task callback, stable two-pass FP32 softmax, FP32 QK and value accumulation, finalBF16 output. AllKV pointers are const. Separate compiled `owner_store<D>` copies originalBF16 ownerK/V without conversion. These functions are device tasks, not a host generation loop.
- `registration.patch`: unapplied MPK wiring for task124 `gemma4_attention`, host shape/dtype/layout/partition guards that surviveNDEBUG, generated callback, graph-task registration, runtime trace name, device header and Pythonbuilder. Explicit onehead/CTA input/output slices, replicated scalarint64 position and original contiguousK/V. No pointer reinterpretation of native pagedKV. `git apply --check` passes against pinned working checkout.
- `compile.cu`: four real instantiated device entrypoints (sliding/full attention and owner256/512). BothSM89/120 compile in authorized bounded CPU runs, ~0.9seconds each, exact flags/objecthashes in `compile_v1.json`. No runtime/device query or launch.
- Four CPU contract tests pass against the actual checkpoint, endpoints511/512/24576/32767, originalsharedowners, scale1 analytic golden and forbiddengeometry. Two actual stagedbuilder geometries plus two noncontiguouscache rejection-before-mutation cases pass in `builder_CPU_v1.json`.

## Numerical/performance limitations

This is a simple correctness-bringup lowering. It recomputesQK twice and performs serial token loops; no speedup is claimed or expected before profiling. FP32 reduction order and softmax implementation differ from the native backend. NativeBF16 and originalFP64 numerical gates, output/token/functional checks remain unchanged and **have not executed**. CPU fixtures validate contracts/golden geometry, not GPU arithmetic. No quality promotion, persistent GPU trace, full model decoding, vLLM integration or final600second result exists for this task.

## Remaining runtime dependencies before GPU admission

1. Compile stagedC++ registration against exact pinned hostheaders; applypatchonly to coordinator-owned versioned snapshot, neverlivecheckout. CPUcompilation approval requested, notstarted.
2. Integrate norm/RoPE primitive tasks122/123 from E2B owner, preserving originalBF16 boundaries/cache.
3. Register separate ownerKVstoretask125 or provide a verified native cache import including currentownerK/V. The device callback compiles but its owner task has not yet been wired to the persistent scheduler. Shared reader dependency must name the correct owner write, with no cache alias races.
4. Import actual nativeprefill pagedKV into declared contiguous32K caches, preserving position/GQA/stride/validlength; no genericpaged ABI substitution. Then construct real norm→RoPE→ownerstore→attention dependency chain using actualoriginal inputs.
5. Coordinator prepares numerical controls and a GPUtrace demonstrating worker/scheduler persistence. Exact GPUrequest is deliberately not admitted while these dependencies remain open.

Proposed first architecture controls: physical2SM89 UUID `GPU-ef79a5da-b848-4f9d-0757-fef2c475b445`, physical0SM120 UUID `GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4`, neverGPU6. Coordinator alone chooses queueadmission/resources after immutablechain/sources/commands are ready. Wrongmath/frozenoutput failure stops and retains evidence; clearly slower task is rejected for performancepromotion; a numerical/tracepass proves only this persistent subgraph, not complete decoding. Artifactobjects/logs are `/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_cpu_hardware_v1/gemma_attention*`; no running compiler/container or lease remains.
