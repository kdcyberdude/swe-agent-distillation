This conditional calibration uses actual native q58 firstchunk gO[1,1024,8192] and W[8192,5376] with the unchanged original BF16 reshape.matmul. Each call represents90,194,313,216 FLOPs. Same-input replay to retained native gI is checked with the old regression budget; no independent reference or FP64 contraction is added.

Two warmups precede three regular cuBLAS batches targeting about1s each, capped2048 calls/batch. CUDA events measure batch stream elapsed; host enqueue, completion and wait are separate. Events may include dispatch gaps, which remain unattributed without kernel tracing/common-clock evidence. No CUDA graph or new kernel.

Report perbatch TFLOPs/s and a shape-local fraction of nominal165.2TFLOPs/s BF16. This is neither full-training useful MFU nor a measured hardware ceiling.115,867,648 logical operand/output bytes percall describe semantic traffic, not measured DRAM bandwidth; cache reuse/reloads/workspace stay unknown. NVML clock/temp/power/energy snapshots remain local and scoped; unsupported fields unknown.

GPU3SM89 only; host2GiB, allocator1GiB, board increment2GiB, worker45s, queue60s, scalar report512KiB. Only retained q58W/gO/gI are materialized at runtime. FlagsFalse5 are source-contract evidence; replayCUBLASNone is unchanged, actual capture value unknown. Reviewed primary/secondary cleanup and flag restoration are retained.

Default off pending independent source review and real root admission. Root MF must use {output}, with actual expanded job/worker checked before dispatch. Raw-only counterpart capture remains priority. No token speedup, numerical/quality promotion, sustainable two-hour or physics-limit conclusion follows from this short shape reference.
