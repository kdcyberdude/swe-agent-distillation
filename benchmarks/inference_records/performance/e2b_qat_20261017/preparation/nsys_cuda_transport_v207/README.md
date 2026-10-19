# Native-container CUDA trace transport

V207 passes a bounded physical-GPU0 transport proof in the pinned ADK image.
It uses no model or task data. The selected 5090 UUID is verified in the actual
SQLite export; the graph interval spans 0.9731 seconds within a one-second
capture. The 1024×1024 BF16 result is finite and equals 1024, with 76,547,072
maximum allocated CUDA bytes. This is a transport check, not a numerical or
performance qualification of the model.

The report contains 58,957 graph activity records and 60,809 runtime API
records. CUDA graph activity covers an entire graph span, including any
internal gaps; it is not matrix-compute utilization. The
[validation](trace_validation.json) records actual clocks, API names, device
identity and the target result. The native application finishes after the
profiler returns. Raw reports stay on `/alex`, with SHA256 and byte counts in
[the raw manifest](../../runs_nsys_transport_v207/raw_manifest.json).

The CPU preflights found two real setup failures, both retained. V201 could
not write the host-owned report directory after dropping Docker capabilities.
V202 corrected ownership but showed that the duration-limited CLI returns
before its application finishes, despite `--wait=primary`. Letting that CLI
be the container's primary process would stop the application when the
container exits. The V203 supervisor keeps the application alive through
completion; its four-second CPU target finishes after a one-second capture.
V204 then stops before CUDA allocation because the pinned image defaults to
an empty `CUDA_VISIBLE_DEVICES`. V207 explicitly exposes the admitted UUID.
No failed attempt is relabeled as a pass.

The capture traces CUDA only, at graph granularity, without CPU sampling,
context switches, Python sampling, shapes, stacks or environment export.
It uses `cudaProfilerApi`, `--capture-range-end=stop`, `--kill=none` and a
duration bound. Fork-before-exec tracing remains disabled. The full model
diagnostic separately reserves GPUs0–5 and increases only the capture to
five seconds.

The gap reader uses the actual export schema. Process-scoped correlation
keys preserve the complete serialized process identity using NVIDIA's
`0xFFFFFFFFFF000000` mask; reusing a correlation ID in another process cannot
create a match. See the installed `cuda_kern_exec_trace.py` report and NVIDIA's
[post-collection analysis guide](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html).
CPU regressions cover overlapping graph/copy spans, cross-process ID reuse,
ambiguous joins, invalid clock pairs and negative activity duration. Their
three tests pass; the two container-admission tests also pass. A separate
CPU readout of this actual export closes successfully as V208, with100%
activity/API joins and zero invalid clock pairs.
