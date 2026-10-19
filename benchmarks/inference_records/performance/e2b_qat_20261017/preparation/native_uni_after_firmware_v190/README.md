# Native uni executor: bounded post-firmware screen

V190 closes cleanly with the supported single-process executor, original
QAT/BF16/nativeV2/local2D, DP6/API6/B128/P8192/setup8, original actor settings,
32K ceiling and the exact V182 initial16K compaction state. Only executor
backend, private paths and API port change. Both use480s warmup plus120s measured.

| Measurement | Native mp V182 | Native uni V190 |
| --- | ---: | ---: |
| Useful observed-step MFU |21.2835–21.3862% |21.7611–21.8988% |
| All-step uncached prefill tokens/s |33330.88 |36519.08 |
| Sampled output tokens/s |13512.11 |11859.91 |
| Output from completed calls tokens/s |5609.40 |4853.80 |
| Mean six-board power |2354.47W |2256.78W |
| Measured summaries |74 |83 |
| Measured task/context failures |0/0 |0/0 |
| Host CPU cores |23.30 |20.55 |
| Peak container RAM |172.27GiB |188.00GiB |
| I/O some-pressure |11.33% |29.76% |

Dynamic tool/request/cache histories differ. These observations do not prove a
causal fixed-work speedup, equivalent-quality time/energy gain or a hardware
ceiling. Uni remains unpromoted. All309 source pins and21 raw hardware
artifacts verify;1405 completed/partial attempts remain in2810 snapshots.
Six startup engine policies retain original global attention; no separate
multiprocessing workers exist, and all six ledger ranks are present.

Native model controls match all five mp/uni cases on5090 and the four greedy
cases on4090. The4090 sampled case differs at token20; its failed exact-output
witness is preserved. An independent native mp repeat also differs from the
first mp at token20 and exactly matches uni. This demonstrates native sampled
variation on that input, not task-quality non-inferiority. No quality budget is
relaxed. The earlier V36 functional proxy analysis remains inconclusive at zero
loss; it does not qualify ADK task accuracy.

The uni interval reaches its188GiB cap, with about112.95GiB anonymous and
69.54GiB file memory at peak, and13.21million directly scanned pages. The
selected actor memory sample shows substantial sharing with its preload parent;
that parent already disables/freezes GC before forking. A separate actual SDK
probe finds full-file task loading costs about8ms and retains only1.12MiB,
so no task-cache implementation follows that weak hypothesis.

V193 repeats the same uni workload with a bounded native Torch trace, capped
100 iterations after5 delayed iterations. Its profiled interval is diagnostic
and must not replace this unprofiled measurement. It closes with zero
context/task errors and six raw traces; the queued V196 CPU closure/readout
will identify kernels and host gaps. No source, model, evidence or cache was
deleted. Sustained600s/all-ten-minute >50% MFU and task-quality preservation
remain unqualified.

[Closed audit](closed_audit.json), [startup mechanism](startup_audit.json),
[native repeat](../../runs_executor_repeat_sm89_v189/closed_audit.json),
[profile recipe](../native_uni_profile_v193/admission_decision.json).
