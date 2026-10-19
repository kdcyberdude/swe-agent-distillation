# Native Gemma4 fast prefill with native MTP4

V374 adds matched eager timing after compatibility passes. Both jobs exit0:
197.23seconds on5090 and159.75seconds on4090. V375 retains both entire queues
and independently audits138source pins per job and final native/candidate/native
outputs. [V376](timing_audit_v376.json) independently recomputes24group
repetitions per architecture, with one discarded warm-up and three measured
samples per phase/group. All repeated output IDs, stops and cache work match.
Cold groups reset the prefix cache each time; cached groups follow the final
cold group. No benchmark answer or test is mounted into the acting model.

| Card | Cold-group wall speedup vs two native controls | Native cold128 prefill | Fast cold128 prefill | Cached-group wall speedup |
| --- | --- | --- | --- | --- |
| RTX5090 | 1.134–1.147× | 370–371ms | 157ms | 1.008–1.014× |
| RTX4090 | 1.241–1.351× | 509–512ms | 208ms | 1.030–1.042× |

Prefill/decode intervals use native per-request monotonic timestamps; requests
can overlap. Cold-group total generation is148tokens and uncached prompt work
is12,288tokens, including cache sharing among the four original requests.
Cached-group output is128tokens with56uncached prompt tokens. Wall-normalized
prompt/output rates include both phases. This small eager workload cannot
predict production B128/graphs/DP6 or full32K performance. No same-window
energy/DRAM counters or new useful-work ledger is used. Speed gains from
skipping work must not be presented as an MFU gain. Full task accuracy and
continuous600seconds/all-ten-minute >50% MFU remain open.

The17targeted CPU regressions for constructor/launch/comparison, cache resets,
warm-up exclusion, two native controls, failed-sample retention, cache-work
fairness and incomplete evidence pass in0.27seconds. No unchanged successful
suite is repeated after the GPU checks.

V371 passes the bounded compatibility diagnostic, finishing on19October at
07:22:18UTC on5090 (175.27seconds) and07:21:46UTC on4090 (140.26seconds).
The [V372 independent audit](closed_audit_v372.json) verifies all131source pins
per architecture, all15responses, native repetition and candidate output/stop
equality. Both architectures execute three real prefill selections with
12,344input rows and6selected/padded cross-decoder rows. Other forwards with
no selection metadata are excluded from these row counters. There is no
latency or throughput measurement in this witness.

Each architecture uses three sequential native/fast/native eager engines,
the original five long-input/natural-stop controls and seed42, QAT target,
BF16 activations/cache/assistant, native MTP4 standard verification and M32
prefill. Only `kv_sharing_fast_prefill` differs between phases. Each job has
one explicit GPU UUID (physical0 or2),4CPUs,22GiB container/24GiB queue RAM,
380seconds child/420seconds whole, no actor workspaces, and fresh Alex caches.
Native output repeatability is assessed separately from candidate token/stop
equality. Cache-hit identity is descriptive. These inputs exceed8K; the32K
ceiling does not establish full32K occupancy.

The private configuration overlayV366 permits only the original target and
its native-normalized assistant configuration. Actual native HF override
changes the assistant type to `gemma4_mtp`, removes its four shared-layer
declarations, and clamps its context to32K. The native proposer then assigns
external target K/V sharing. The installed config and model/proposer/verifier
bodies remain unchanged. The strict committed-work observer is omitted equally
in all phases and continues to reject fast-prefill in serving runs.

V368 exits1 after137.07seconds on5090 and108.10seconds on4090. Both complete
their five native-before controls. During candidate autotuning the new observer
compares `num_logits_indices=None` with an integer after native forward returns,
causing a TypeError. Both entire queues, partial phases, source snapshots and
logs are [retained and independently audited](closed_audit_v369.json).
There are no candidate responses or native-after phases from those attempts.

CPU370 adds the exact nullable warm-up case to the real-image CPU367 fixture,
checks selected-row counts and native forwarding/failure propagation, and
passes in12.21seconds without initializing CUDA. CPU367's successful queue is
also retained. The V371 preparation proves its observer differs from the V368
snapshot by exactly one nullable-count guard. All131source pins per job bind
the original controls, private overlay, passed CPU evidence and run source.
The unchanged12 constructor/comparison/Docker-argv regressions are reused.

No numerical/FP64, task accuracy, whole-serving speed, power/bandwidth, DP6/graphs, committed
useful-work or sustained MFU qualification follows from these diagnostics.
Skipped prefix computations must never receive executed useful-work credit.
A full ADK run is not an automatic successor. The unchanged accuracy gate and
continuous600second/all-ten-minute >50% MFU goal remain open.
