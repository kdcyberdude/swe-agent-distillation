# Validated measurement-window CUDA node diagnostic

The GPU controller exited 0 after 880.254667 seconds. The independent CPU audit
exited 0 after 49.596062 seconds. It verifies all 1,087 GPU source pins, 21
hardware artifacts, original MTP2 witnesses/native bindings and useful work,
with no campaign preemptions, context failures or task errors.

The single capture begins 22.179358 seconds into the predeclared 120-second
measurement after 480 seconds of warmup. Its duration is 5.000219 seconds and
the independent monotonic/realtime clock join differs by 541 ns. The request
was issued 20.002960 seconds after measurement start. The new recorded-window
trigger, native preload/fork globals and source binding pass the original
capture-inside-measurement and captured-work checks. Optional supervisor
shutdown receipts are reported honestly; profiler/controller exit 0 is required.

Attention represents 35.19–46.62% and Marlin 40.68–52.83% of summed named kernel
duration across the six cards. These sums include graph interiors and can
overlap. They do not establish recoverable wall time, CPU gaps, target/draft
roles or an unprofiled speedup. The smaller M16/K16 full-value attention test
remains rejected on both architectures by its original speed gate. The separate
q3 study requires mixed/zero-query metadata checks and a combined model witness
before any serving proposal; do not duplicate or bypass those prepared gates.

APC is enabled on all six observed engines. The diagnostic's interior token
hit rate is 47.13%; unprofiled MTP2 and MTP4 controls observe 41.82% and 46.52%
respectively. Different trajectories/cache reuse prohibit interpreting the
MFU difference as a causal practical speedup. APC stays enabled; cached prefix
tokens remain excluded from executed useful FLOPs. See the separate
`prefix_cache_tracking_v616` native-counter readouts and user requirement.

All 1,617 completed/partial attempts, 3,234 snapshots and 35,020 payloads
(1,634,268,251 bytes) passed SHA256/length checks. The complete 40,285-file
scope is byte-verified in commit 62eaec8ad86ff13174604668ef1befedf36a11dc.
The rejected earlier warmup trace and its failed audit also remain preserved
and byte-verified separately. Raw traces/tensors/caches stay on Alex.

This is diagnostic evidence. The best unprofiled short MFU screen remains
48.6593–48.9479%, with separate prefill/generation, board power/energy and
DRAM/PCIe observations. Continuous 600 seconds with all ten minute bounds
above 50%, useful full-32K occupancy, zero-loss task quality and equivalent-
quality whole-job time/energy remain unqualified.
