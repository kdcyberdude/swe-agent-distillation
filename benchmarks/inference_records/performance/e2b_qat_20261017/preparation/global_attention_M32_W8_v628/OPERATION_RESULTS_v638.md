# M32 eight-warp prefill operation rejected on speed

Both GPU probes exit0, followed by the independent CPU closure exiting0 after
22.065seconds. All four original cases pass on each architecture under the
unchanged represented-BF16/full-valid-key FP64 numerical limits. Every full
output is finite, and each backend's own graph/eager output words agree.
The closure rederives saved outputs/errors and all ten-sample timing medians.
Original GPU source pins63 and CPU source pins66 pass independent retention.

|Architecture|Large prefill case|M32 control /eight-warp graph,evicted|Warm|
|---|---|---:|---:|
|SM120 /5090|Four31K contexts,q2048|0.924288|0.922449|
|SM120 /5090|Eight31K contexts,q1024|0.905468|0.904925|
|SM89 /4090|Four31K contexts,q2048|0.963183|0.963629|
|SM89 /4090|Eight31K contexts,q1024|0.957339|0.958342|

All ratios are below1. The candidate takes about8–11% longer on SM120 and
4% longer on SM89. It fails the original requirement of at least1.10 gain in
both cache states and both large shapes on an architecture. No model trial
or serving integration follows. The successful numerical result does not
override the speed failure.

The kernel body, represented BF16 data and FP32 MMA are unchanged. Only the
native M32/K32 host binding uses eight warps instead of four. Both offline
targets fit98304 bytes of shared memory. Fit and extra warps did not predict
performance; achieved occupancy or stalls were not measured by this probe.

`closed_operations_v634.json` and `complete_operation_retention.json` preserve
the decisions. Original tensors remain on Alex; independent readback verifies
eight raw artifact hashes. All GPU receipts/logs/pinned sources and the
67-file CPU terminal archive remain retained. The source checkpoint before
admission is `a2ea0d2ebd6320376ea446ba8005360b86c14083`.

This operation result supplies no whole-serving MFU, power/bandwidth, task
quality or sustained600-second qualification. The uniform128 native MTP2
control remains the best independently audited unprofiled MFU screen.
