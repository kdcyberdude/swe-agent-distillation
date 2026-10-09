# Held current-layout update6 CPU attribution

The successful diagnostic closed at 2026-10-09 12:29:19.148751 UTC (17:59:19.148751 IST). All six scalar companions and seven-row warmup/reset/six-update trajectories are retained. The raw traces total 2,050,453,646 bytes; this preparation has not read their payloads.

This reader owns only retained CPU attribution. It cannot qualify a new performance best, numerical accuracy, fresh pilot quality, broader quality or a hardware limit. The qualified immutable-layout candidate remains the separate v2 performance readout. Its useful MFU uses useful model-equivalent FLOPs divided by nominal dense BF16 capacity; no measured DRAM or PCIe utilization is available here. The historical forced 10× whole-job time interpretation is superseded.

## Admission and cost

Files use the prefix `sft31-current-layout-retained-profile-readout-resume-20261009-` in this directory:

- `reader-v1.py`: default off; refuses execution without the exact admitted CPU plan.
- `preparation-v1.json`: immutable held plan, 11 small source pins, 59 closed small metadata pins, exact six raw-trace stat identities and primitive rank metadata.
- `manifest-preparation-v1.json`: held CPU job envelope; root owns admission and dispatch.
- `source-proof-v1.json`: tiny fake stream/source/clock/prefetch/cache tests and actual closed small metadata joins.

Root can create `admitted-plan-v1.json` by copying the preparation and changing only `default_off` to false and `dispatch_allowed` to true. All other fields are protected by the reader. Pin this admitted plan and the held preparation in the root CPU launch/source closure; retain a CPU launch and completion/failure receipt. The held manifest is a preparation envelope, not an admitted job or a claim that CPU44 is available. Ensure the actual launch is bound to CPU44 rather than relying on a queue's automatic core assignment.

The admitted command is the repository Python interpreter running `reader-v1.py --run --plan <absolute admitted-plan-v1.json>`, under CPU44 and `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`. No framework is imported. Address space is capped at 1 GiB; reader alarm180s, outer envelope220s. No GPU allocation is needed. Raw trace size is capped at512 MiB per rank and identity is checked before/after the scan. Trace hashes are produced in the same streaming pass, with no separate 2 GB prehash. The inherited parser bounds its chunk to1 MiB, incomplete event to16 MiB, footer to1 MiB and raw event count to2,000,000 per rank. Each source/metadata file read or hashed here is at most4 MiB.

The previous six-rank retained scan cost164.3s for about2.1 GB and stayed below1 GiB. That makes180s a reasonable, tight diagnostic limit, not a runtime promise. Each completed rank is persisted before the next rank starts. On timeout or parser/coverage failure, retain partial outputs and the CPU failure receipt, then diagnose on CPU. Do not rerun the six-update GPU job merely to repair a report. Current raw events are needed because the old retained profile precedes the240-layout cache and lacked scalar companions and CPU clock anchors; source/metadata alone cannot resolve current interval/correlation costs.

## What the joins prove

The reader requires the exact current diagnostic AP `9f1ff43bd2c33fa9c8091014e5bf90d323e091b251520d62fd6e8e07f6b1a8af` and MF `6a8eafa79d65e9cfdcadec4ce5a3507e9b8cb6e606d93537293e24aedde79a60`, actual job/launch/executed-plan/child closure, common boot, rank PID and selected GPU identity. It joins each startup/runtime ancestor witness to seven exclusive held leases and the actual source closure. It requires the earned row initializer receipt and pinned whole-source inverse proof; the legacy control-mode Boolean is not used as source evidence.

The pure inherited cache predicate requires all240 layouts, exact16,535,715,840-byte residency, unchanged immutable versions, no new collectives/streams/synchronizations/repack arithmetic, original method restoration and release after final export. These are the current actual cache receipts, not an inference from the observed SFT SHA: the pre-cache observer shares that SFT text SHA.

All trace source calls must match every companion ordinal, rank/update, label, class, name and source phase. The companion supplies actual scalar input shape/stride/dtype/device, native layer/group dimensions and FSDP module/state properties. Final adapter/Adam metadata is present, but tensor payloads are not read or qualified.

## Clock and causal limits

The one-pass parser retains actual JSON header/footer metadata. Where an integer `baseTimeNanoseconds` or `baseTimeNs` exists, the reader reports its exact field and value, adds it to trace microseconds, and reports observed complete-update UTC/IST placement against actual before/after CPU realtime/monotonic brackets. Missing baseTime stays unknown. The CPU offset brackets are preserved separately because clocks may slew. JSON floating-point timestamp precision is explicitly unqualified; decimal-string conversion introduces less than1 ns truncation. CPU anchors and baseTime do not establish per-GPU clock calibration. Cross-rank GPU critical path and arrival-cause claims remain unqualified without that evidence.

GPU compute/NCCL/copy/busy/idle results are interval unions inside the one complete update, not additive kernel sums or GPU availability. Native prepare and input layout are nested; do not sum them or call either duration removable. Unique launch correlation and same-thread annotation containment provide direct source coverage. A narrow ancestor seam retains enclosing FSDP `_backward_prefetch` when the nearest leaf is `unshard`; this reports observed source-bound NCCL concurrency, not a scheduler qualification or predicted gain. Missing/ambiguous launches, indirect callbacks and autograd ownership remain unknown. Any copy bytes describe recorded memcpy events, not PCIe wire bytes. NCCL residency is not measured communication bandwidth.

Expected outputs are six `rank<N>-result-v1.json` files and an aggregate `result-v1.json`, with source/clock/coverage limits and CPU cost. Root should use exposed waits and coverage to select the next bounded causal intervention; do not promote throughput or quality from this passive capture.
