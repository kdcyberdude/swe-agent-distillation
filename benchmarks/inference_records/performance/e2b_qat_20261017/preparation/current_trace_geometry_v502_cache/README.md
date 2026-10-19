# Actual native launch geometry in the closed current-control trace

The [read-only audit](launch_geometry.json) hashes the original31,657,984-byte
SQLite capture and uses its exact recorded5.000227576s interval. All six GPU
UUIDs and SM counts reconcile with process-scoped CUDA-device metadata. Summed
named-kernel duration and every original top-kernel count/duration reproduce
the independently closed [trace inventory](../native_P16384_nsys5_fd_v546/trace_preview_v502_cache.json).
No new GPU work, profiler hook or serving/source change occurs.

Every observed Marlin and attention grid contains at least one block per
physical SM. The dominant Marlin specialization uses a170-block grid on the
three5090s and128blocks on the three4090s, with256threads,255registers/thread
and101,376reserved dynamic shared bytes. That exact geometry contributes
95.12–98.64% of Marlin's summed named time. The pinned native dispatcher sets
`blocks = sms * exec_cfg.blocks_per_sm` and launches with its selected shared
allocation; this is a persistent grid, not a count of one independent tile per
request. The captured grids do not support a claim that those kernels leave
5090SMs without a block merely because actor count is128.

The dominant large-grid attention specialization uses128threads,
255registers/thread and100,608reserved shared bytes. The actual metadata reports
102,400shared bytes/SM on both architectures. These reservations permit at most
one such block per SM. This is a resource bound, not measured occupancy or a
speedup estimate. Prior Marlin two-CTA/alternative-tile operations were slower
than native under the unchanged numerical gates; that evidence remains binding.

The local-memory fields deserve care: dominant entries report0bytes/thread
while the total reservation field is nonzero. The audit deliberately preserves
both raw fields. NVIDIA's [Nsight Systems SQLite schema](https://docs.nvidia.com/nsight-systems/AnalysisGuide/#sqlite-schema-reference)
describes them as reserved memory, and [CUPTI's kernel record](https://docs.nvidia.com/cupti/api/structCUpti__ActivityKernel9.html)
also describes reservations and deprecates the older32-bit total field. Neither
is a measurement of spill traffic. No spill-bandwidth conclusion follows here.

This weakens a small-grid justification for reallocating actor lanes. Changing
per-rank lane counts would also change per-task replication weights under the
current fixed task buckets, even if global768 remained constant. The older
192/64layout's17.44–17.45% result belongs to a different pre-MTP/P8192source and
host cohort; it neither qualifies nor rules out a modern heterogeneous layout.
No allocation change is admitted from these observations.

Attention and projection implementation costs remain the measured priorities.
The separate near32K value-column-split attention operation requires its original
independent FP64 and timing closure before any model/serving follow-up. No
arithmetic, quality limit or existing negative operation result is bypassed.

This is one five-second P16384diagnostic. Name categories and actual launch
geometry cannot recover per-request query shapes or label target/draft/prefill/
decode phases inside graph spans. Kernel sums and graph/activity unions remain
separate. There is no new MFU, hardware ceiling, causal speedup, uniform32K,
600s/all-ten-minute or zero-loss quality qualification.
