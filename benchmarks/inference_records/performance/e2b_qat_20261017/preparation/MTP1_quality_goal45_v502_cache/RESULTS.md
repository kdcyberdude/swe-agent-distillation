# Native one-draft model passes the original frozen quality rule

Both full-corpus controllers and independent CPU audits exit 0. The candidate
retains the original 1,501 requests, physical routing, greedy seed 42,
512/1024/128 output caps, 32,768 combined-token ceiling, checkpoint and grading.
Actual APC readback passes on all six engines.

| Benchmark | Original floor | MTP1 | Fresh native diagnostic |
| --- | ---: | ---: | ---: |
| GSM8K | 1088/1319 | 1096/1319 | 1086/1319 |
| HumanEval | 115/164 | 120/164 | 115/164 |
| Retrieval | 18/18 | 18/18 | 18/18 |

MTP1 passes the user-selected per-benchmark frozen-score rule with no positive
loss margin. Original paired population non-inferiority remains inconclusive;
this does not establish zero population loss or ADK task accuracy. The fresh
native diagnostic never lowers or replaces the original reference.

Four native counter snapshots independently bound each complete child
controller, including setup, serving, generation, host grading, cleanup and
record export. MTP1 takes 227.257 seconds and 103,302.811–103,306.999 J across
the six boards. The native diagnostic takes 439.541 seconds and
495,363.743–495,390.765 J. Host energy, parent imports and queue waiting are
excluded. Because the native diagnostic misses the original GSM8K floor, the
observed ratios do not qualify an equivalent-quality saving.

The same native-one serving configuration previously measured
45.3033–45.6424% useful native-step MFU over 120 seconds after 480 seconds of
warmup. Its second minute lower bound is 44.7512%, so that screen does not
establish sustained >45%. Its native-step prefill/sampled rates are
90,690.14/15,383.43 tokens/s, with 2,761.86 W board power and aggregate
2,194.47/526.05 GB/s DRAM read/write over that same short window.

The new qualification freezes this configuration for 600 continuous measured
seconds after 480 seconds of warmup. It requires the unchanged useful-work,
source, APC, hardware, context/task-error and zero-preemption checks, plus MFU
lower bounds strictly above 45% over the entire interval and every one of its
ten minutes. Runtime helpers, model arithmetic and serving flags are unchanged;
only duration and fresh namespaces differ. Actual short-screen prompts span
851–29,232 tokens; the context ceiling is not uniform useful 32K occupancy.

Complete generation/audit/source/APC/step/energy evidence is retained with
byte-reconstructable parts for large raw files. Git identity verification and
the sustained result are recorded separately. No sustained milestone is
claimed by this quality receipt.
