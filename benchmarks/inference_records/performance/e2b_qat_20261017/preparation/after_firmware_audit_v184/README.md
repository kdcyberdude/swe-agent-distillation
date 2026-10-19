# Post-firmware native and M32 serving screens

Both jobs closed successfully at the process level. The native control has a
valid short measurement; M32 has one measured context/task failure and remains
unpromoted. Neither is a600-second sustained measurement or a task-quality proof.

| Same120-second window definition | Native V182 | M32 V183 |
| --- | ---: | ---: |
| Useful observed-step MFU |21.2835–21.3862% |21.3835–21.4555% |
| Uncached prefill, all observed steps |33330.88tokens/s |35551.74tokens/s |
| Sampled output, including ongoing calls |13512.11tokens/s |11603.85tokens/s |
| Output from completed calls |5609.40tokens/s |5040.85tokens/s |
| Mean six-board power |2354.47W |2241.08W |
| Board energy |282.54kJ |268.93kJ |
| Aggregate DRAM read/write |2967.54/250.87GB/s |2607.23/273.49GB/s |
| Completed compactions |74 |88 |
| Measured task/context failures |0/0 |1/1 |
| Retained completed/partial attempts |1449 |1399 |
| Retained snapshots, original/archive addresses |2898 |2798 |

Both preserve original QAT weights/BF16, nativeV2, DP6/API6, B128/P8192,
24 shared CPUs,188GiB, setup8,480s warmup, original actors/sampling/tools,
32K ceiling and identical initial learned16K compaction-state bytes. M32
changes only the qualified guarded global-prefill query tile. All274/307
source pins and21 hardware artifacts per run verify. Six final M32 policy
headers verify. Warmup-only nonblocking CPU samples end before measurement;
no measured-window profiler is enabled. Actual trajectories/cache histories
vary, and the error backs the candidate's threshold down to15K. These are
screen observations, not a causal fixed-input M32 speedup.

The failure is canonical task #17 (`requests_7205`), rank0/lane53. Its next
actor prompt tokenizes to34199 tokens and exceeds the32768 ceiling. The
existing context guard rejects it and lowers the learned threshold from16K
to15K. This demonstrates a context-budget failure; it does not establish
an attention arithmetic fault. Its complete/partial records are retained.
The candidate's failure is included in qualification, never subtracted from MFU.

The native first-offered audit verifies all768 lanes offered inference by
measurement start, although sampled running requests average46–77 per replica
and waiting queues are nearly empty. First-offered coverage does not prove
continuous supply. Measured container CPU is23.30 cores, with4.82 attributed
to the recorded serving processes. No CPU quota throttling or OOM is observed;
sampled I/O some-pressure is11.33%. These overlapping counters are not
independent latency terms and cannot be subtracted from the wall denominator.

Four bounded warmup Python attachments in V187 collect two serving profiles
and two actor profiles with zero active samples. The serving profiles spend
most active Python samples in shared-memory waits and `sched_yield`; this is
not a CPU-cycle attribution or proof of avoidable latency. A separate short
snapshot also observes installer/test work, and it misses processes born or
exited between boundaries. The first V185 attempt could not write its output
files; V186 captured a short-lived installer before another selected process
exited. All partial samples, logs, sources and corrected V187 output remain.

The pinned vLLM source supports `UniProcExecutor` with async scheduling and
maps local DP ranks to their intended GPU. V188 therefore compares separate
native mp/uni engines on one retained12120-token actor input. All five cases
match on5090; all four greedy cases match on4090 but the sampled case differs
at token20. The4090 uni result exactly matches the independent V181 native
uni witness. Both V188 results and the failed4090 receipt are retained;
V189 checks native mp repeatability before any full DP6 executor trial.
This sampled mismatch alone is not evidence of task-accuracy loss, and the
original exact-output witness is not relabeled a pass.

The native log was not copied by runtime shutdown. The original root-owned
0600 files remain intact; the audit recovers them through a read-only,
one-file Docker mount and independently verifies SHA256. Initial audit path
and image-entrypoint errors are retained. No task evidence, failures, runtime
workspaces, model weights, caches or controls were deleted.

Both SSDs remain live through these runs after the failing SSD's authorized
firmware update. This does not prove a durable electrical or firmware fix.
Performance work continues under the user's explicit authorization.

Machine-readable results: [comparison](comparison.json),
[native audit](../native_after_firmware_v182/closed_audit.json),
[M32 audit](../prefill_after_firmware_v183/closed_audit.json).
