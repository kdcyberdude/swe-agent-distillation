# Precision-preserving Marlin bulk-copy experiment

The tested bulk-copy branch is rejected. GPU387 exits0 after30.39seconds;
CPU388 independently rederives all36FP64 comparisons,24candidate/native
comparisons and every timing median in4.99seconds. All82GPU source pins,
original input/reference bytes and sample hashes verify. Its own98CPU pins
and queue files are retained. The [final decision](final_decision_v389.json)
admits no further geometry sweep or model trial.

The prototype retains native signedW4/group32 dequantization, BF16 inputs,
FP32 MMA, scale copies and non-atomic FP32 reduction. Only the B transport
and completion mechanism change: each64×256tile uses four2KiB bulk copies
instead of per-thread16-byte copies. All12full outputs match the separately
compiled original-copy control word-for-word, and every graph result matches
its own eager operation. Public-native word identity is descriptive because
compilation and launch partition can differ; all three providers pass the
unchanged original represented-input FP64 and native-RMS limits.

| M8192 graph timing ratios, six original matrices and both cache states | Range |
| --- | --- |
| Public native / bulk | 0.842–1.000 |
| Compiled original-copy control / bulk | 0.971–0.990 |

No tested large-row geometry gains10% over either control. Bulk is about1–3%
slower than the matched compiled control. This rejects this implementation;
it does not establish a general TMA hardware limit. There is no whole-model,
32K occupancy, ADK throughput, power/bandwidth, task-quality or MFU claim.

CPU preparation proves12,288original packed-vector addresses across24boundary
slices and abstract issue/wait/tail ordering for192pipeline lengths. An exact
inverse source proof and [patch](transport.patch) isolate all changes from the
pinned native header. These proofs alone do not establish GPU synchronization;
the actual all-output-word GPU comparison provides separate execution evidence.
Only physicalGPU0/RTX5090 runs; no4090orGPU6work is admitted. The operation
has140seconds child/180seconds whole,4CPU,22GiB container/24GiB queue RAM,
12GiB GPU budget, no actor workspaces and all caches/outputs onAlex.

CPU381–384 retain four build failures: output-directory UID mismatch, a missing
native constexpr flag, mixed system13.0compiler/pip13.4headers, and a missing
unversioned runtime linker alias. CPU386 passes in7.65seconds using the matching
installed13.4compiler/headers/runtime and a private linker alias. No package or
installed source changes. Both emitted specializations use BF16/FP32 MMA; no
fast math or reduced accumulation is enabled. Partial compiler outputs remain
onAlex with hashes; original sources and failure logs remain in the records.
Three focused host/graph CPU regressions pass. No unchanged GPU controls or
successful test suites are repeated.
