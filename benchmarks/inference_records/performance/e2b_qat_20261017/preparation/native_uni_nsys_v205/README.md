# Loaded native CUDA trace and corrected interval readout

V205 completes successfully after480s warmup and120s measurement, with
**19.2053–19.2336% useful MFU**,31,651.95 uncached prefill tokens/s,
11,180.49 sampled output tokens/s and4,828.59 completed-call output tokens/s.
Mean six-board power is2,136.53W/256.38kJ; same-window DRAM read/write total
2,253.66/280.81GB/s. There are77 measured summaries and zero task/context
errors. The [closed audit](closed_audit.json) verifies338 source pins,
21 hardware artifacts, six raw Nsight artifacts and1,330 attempts in2,660
retained snapshots. Actor stderr is included in the closure snapshots.
This diagnostic does not improve on the unprofiled V19021.76–21.90% screen;
different trajectories and profiler effects prevent a causal comparison.

The five-second capture starts40.0936s into measurement; the start-profile
HTTP reply returns at40.2457s. The existing525s timer starts before collector
setup. Nsight is injected from model startup, so a five-second capture does
not imply zero profiler overhead outside that interval. The supervised native
process remains active after the profiler returns; remaining task/provider
work finishes before the normal container shutdown. Raw reports stay on
`/alex`, with an independent SHA manifest in the retained run record.

The first V209 reader incorrectly included135,515 historical graph records
from before the capture, creating394–509s activity spans and invalid gap
fractions. Its original JSON and closed audit remain intact. The
[interval correction](nsys_interval_correction_v214.json) supersedes only
those CUDA activity/gap fields. The [corrected readout](nsys_gap_readout_corrected_v214.json)
selects the actual5.000122783s capture interval and retains85,067 current
kernel/graph/copy records. All match their process-scoped launch API; no
invalid clock pairs occur. Four CPU tests cover joins, ambiguity, duration
and historical/capture-edge selection.

| GPU | Board | Activity union / short span | Pre-API gap / short span |
| --- | --- | ---: | ---: |
| 0 | 5090 | 63.71% | 34.65% |
| 1 | 5090 | 65.63% | 32.82% |
| 2 | 4090 | 80.46% | 18.98% |
| 3 | 4090 | 69.31% | 29.75% |
| 4 | 4090 | 73.33% | 24.76% |
| 5 | 5090 | 58.88% | 39.24% |

Graph spans include internal graph gaps; activity union is not matrix-compute
utilization. These4.64–4.87s per-device spans exclude capture edges. Pre-API
gaps do not distinguish CPU computation, scheduling, I/O or dependencies and
do not predict an achievable MFU gain.

The [per-GPU work audit](per_gpu_work_v215.json) streams the six original
scheduler ledgers after SHA verification. Its summed MFU/prefill/sampled work
exactly reproduces the original aggregate measurement. The following values
cover the full120s window, separately from the short trace above.

| GPU | Useful MFU lower | Prefill tokens/s | Sampled tokens/s | Mean W | DRAM read GB/s | DRAM write GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 18.72% | 5684.00 | 2069.08 | 392.95 | 405.57 | 43.55 |
| 1 | 16.67% | 4496.88 | 2187.37 | 422.52 | 472.70 | 41.06 |
| 2 | 21.24% | 5285.49 | 1767.55 | 303.94 | 356.16 | 59.97 |
| 3 | 22.06% | 5766.16 | 1564.67 | 336.16 | 331.92 | 38.09 |
| 4 | 20.33% | 5039.88 | 1680.67 | 319.13 | 331.93 | 57.43 |
| 5 | 17.48% | 5379.54 | 1911.14 | 361.83 | 355.38 | 40.71 |

Replica task/prefix histories differ. These rates are not a causal comparison
of architectures or a reason to change global concurrency without a new screen.

Docker memory peaks at180.56GiB, with no cgroup-limit or OOM events. The
measured host interval still has3.02million directly scanned pages and I/O
pressure of27.76% some/4.97% full. A separate3.57s warm-up PSS inventory,
completed216s before measurement, distinguishes shared actor memory from
serving memory and file cache; it does not attribute allocation causes.

Plain native FULL mode is rejected: its5090 cold128 greedy output differs
at token index58, while the other seven cases match;4090 matches eight.
Both V211 witnesses also fail actual-dispatch coverage because their old V1
hook is unused in V2. Those failures and sources are retained. The next
candidate preserves every original uniform-decode FULL descriptor and its
priority, promoting only the mixed fallback to native general FULL capture.
V217 and V223 retain5090 cold mismatches despite their structural graph
preservation. V226 records changed native cold controls on both architectures
and no new mixed FULL dispatch in those cold calls. Its joint gate still fails;
V230 independently repeats the unchanged native controls before further
admission. V231 will align useful work to this same five-second capture for a
conditional fixed-work gap scenario; it is not a hard performance bound. No
candidate is promoted. Task accuracy and sustained600s/all-ten-minutes above50% remain
unqualified.

The [V235 aligned useful-work audit](same_capture_work_v235.json) uses the actual
5.000122783s capture interval. Its independent campaign and Nsight monotonic/UTC
clock anchors agree within551ns. The original120s per-rank totals conserve
exactly. Short-interval useful MFU is18.3076–18.9534%. Compressing each rank by
its internal pre-API gaps, with work/kernels/distribution held fixed, gives a
conditional25.8344–26.6429% scenario. This is not an achievable gain or hard
performance bound. Large-prefill steps contribute45.6–83.7% of contained useful
work per rank; small-prefill steps<=256 contribute0–1.14%, with0–3 such steps.
These are work/count classes, not observed graph-mode duration categories.
The V231 zero-slot reader failure remains intact; V235 fixes filtering order
before accessing work fields and passes the unchanged conservation gates.
