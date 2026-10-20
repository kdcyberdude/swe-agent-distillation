# Current MTP2 host-launch and resource diagnosis

The unchanged process-scoped Nsight gap reader completes on CPU in5.024s.
Four CPU regressions pass. Independent closure verifies all8source pins,
the exact120,299,520-byte database SHA, five-second measurement-window clocks,
six physical UUIDs and every activity union against the original validated
node inventory. The full13-file CPU archive is retained.

|Physical GPU|Recorded activity union,%capture|Pre-API-start gap,ms|%capture|
|---|---:|---:|---:|
|0 /5090|90.568|276.166|5.523|
|1 /5090|83.469|442.738|8.854|
|2 /4090|95.293|97.548|1.951|
|3 /4090|90.232|69.821|1.396|
|4 /4090|92.712|248.178|4.963|
|5 /5090|82.490|608.149|12.162|

All recorded activities have unambiguous process-scoped runtime matches;
no invalid launch-clock pairs occur. Kernel/copy/memset spans are included,
graph-internal gaps receive no late-host attribution, and leading/trailing
edges are excluded from gaps. Activity-free time before the next matching
API begins is a diagnostic interval. It does not distinguish CPU computation,
scheduling, I/O, profiler overhead or intentional dependencies and is not
recoverable time, an achievable speedup or whole-window MFU.

The separate byte-bound unprofiled best-screen host readout in
`../current_MTP2_host_pressure_v644/readout.json` conserves the original
118.237s/60interior observations and23.0796average cgroup CPU cores. The16
tracked serving processes use3.8084cores; the remaining19.2712includes actors
and all other cgroup processes. Mean anonymous/file/kernel memory is
130.45/54.70/6.05GiB, with403memory.maxevents and6,041,438direct page reclaims.
Original full memory/io PSI is0.359/1.304%wall. These observations concern a
different unprofiled trajectory and do not causally explain the profile gaps.

The current control uses actor nice0. An earlier native-only nice5 diagnostic
observed20.15%MFU versus22.08%in its historical control, with different dynamic
histories. It is preserved and supplies no current MTP2 speed forecast. No
priority/affinity change is proposed here.

Existing independently audited scheduler counts show only16of6,991fully
contained steps at the32768aggregate token cap. Two4090ranks never reach it.
These are scheduler slots, not measured pending demand or physical padding.
A larger aggregate token cap is therefore lower priority than the pending
q3 model investigation and one bounded host-memory screen.

The original204GiB Docker proposal was not queued: three exact blocked host
task-CLI fixtures measure private-dirty pages scaling to5.48GiB at768lanes,
already above its4GiB outside-container margin. The estimate is not a measured
768-client peak. Its frozen sources and rejection remain. The201GiB successor
retains7GiB outside Docker in the unchanged208GiBqueue/26CPU reservation.
All helper/model/serving bytes and original runtime guards remain fixed.

No new performance or quality configuration is qualified by these diagnostics.
The best audited unprofiled short screen remains48.6593–48.9479%MFU. The
sustained>50%, final no-lower-benchmark-score plus numerical qualification,
actual useful32K coverage and equivalent-quality whole-job requirements remain.
