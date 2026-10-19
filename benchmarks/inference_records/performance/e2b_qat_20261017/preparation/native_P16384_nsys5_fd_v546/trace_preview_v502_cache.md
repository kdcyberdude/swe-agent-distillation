# Current-control trace observations

The queue-owned GPU job finishes with exit0/no timeout in866.886s. Its original
120-second post-warm-up ledger is valid with zero invalid observations and no
measured context/task errors. The profiled partial boundary readout is
44.8705–45.4066% useful MFU,89,213.02uncached prefill tokens/s and15,602.68sampled
tokens/s. Six-board mean power is2851.31W and measured energy342,157.17J;
same-window aggregate DRAM read/write is1794.65/626.46GB/s. These are diagnostic
measurements with profiler effects included, without a speedup or new-best claim.

The finalized5.000228-second trace begins6.940586s into the measured interval.
All six expected UUIDs and recorded clock joins pass preflight; clock error is
661ns. Every in-capture CUDA activity joins its process-scoped launch API, with
zero invalid launch-clock pairs. Existing readers clip activity at actual
capture edges and exclude historical activity.

| GPU | Activity union / observed span | Late submission / span | Marlin / named sums | Attention / named sums |
| --- | ---: | ---: | ---: | ---: |
| 0 | 94.27% | 5.23% | 47.65% | 41.24% |
| 1 | 94.06% | 5.56% | 47.78% | 37.87% |
| 2 | 92.32% | 6.86% | 48.77% | 35.78% |
| 3 | 90.67% | 8.31% | 47.43% | 35.83% |
| 4 | 94.29% | 5.33% | 51.86% | 33.88% |
| 5 | 94.40% | 5.30% | 50.41% | 38.07% |

Activity includes whole graph spans, copies and memsets. It is not useful matrix
compute or MFU. Named sums can overlap, and graph spans include internal gaps
and unnamed kernels; their durations must not be added as compute time. A
five-second observation does not bound removable overhead over600seconds.

The dominant named entries are the native256-thread Marlin family and
`kernel_unified_attention`. Attention's kernel name alone does not distinguish
target/draft, prefill/verification or the selected custom/native policy. The
next useful operator investigation needs actual mixed-query shape/dispatch
evidence before a new attention geometry is selected. The previous
[Marlin launch](../marlin_launch_v337/README.md) and
[bulk-copy](../marlin_bulk_v380/README.md) branches failed their original gain
criteria; this trace does not justify repeating those candidates.

The separate [native admission proof](../native_admission_v502_cache/README.md)
shows a possible headroom control for the observed KV-pressure failures. It
does not establish a throughput gain or zero-preemption guarantee. No runtime
flag or numerical/quality tolerance changes.

The [current draft-position counters](acceptance_positions_preview_v502_cache.json)
also conserve native accepted-token totals across all four positions on every
rank. First-position acceptance per attempt ranges72.24–77.84%; fourth-position
acceptance ranges39.77–51.96%. Positions3and4 supply27.33–31.03% of the native
one-plus-accepted totals. These counters precede stop/length/cancellation
trimming and receive no useful-MFU credit. A first-two subset does not predict
the speed or quality of an actual two-draft run. The source already supports
native two/four-draft accounting, and Gemma4 already uses fused drafting;
changing depth would require a matched current-policy cost comparison. No
depth change or extra GPU job follows from this readout. See
[counter-readout source](../audit_current_acceptance_positions_v502_cache.py).

See [read-only preview](trace_preview_v502_cache.json),
[preview source](../audit_current_trace_preview_v502_cache.py),
[capture preflight](trace_preflight_v502_cache.json) and
[combined CPU closure job](CPU_readout_job_v502_cache.json). The combined
source/hardware/fresh captured-work/attempt-retention closure completes with
exit0/no timeout in28.335s. It verifies871GPU source pins,21hardware artifacts,
six Nsight artifacts and valid captured useful work. The original preview's
gap report and first12named-kernel inventory entries per GPU match the closed
outputs exactly; see [reconciliation](preview_closure_reconciliation_v502_cache.json).
The5-second useful-MFU bounds are44.79–58.57%; boundary uncertainty spans50%
and supplies no positive milestone claim. Mean host use is23.14cores with
179.86GiB maximum memory; measured I/O some/full pressure is4.46%/1.92%.

The context audit retains15,474completed model calls, four reaching31K and
maximum32,512combined tokens. In the measured window,2,153contained completed
calls have median7,926, p95 15,035 and maximum29,690combined tokens, with none
at31K. This is a32K ceiling and dynamic ADK work, without uniform full32K
occupancy qualification.
The best valid unprofiled short screen remains45.18–45.64%;600seconds/all ten
minutes above50%, useful full32K occupancy and zero-loss quality remain open.
