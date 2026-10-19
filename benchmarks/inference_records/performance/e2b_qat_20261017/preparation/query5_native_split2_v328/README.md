# Native five-query two-segment operation

Both architecture jobs completed on19October at02:53:26UTC after26.27/25.47s.
They follow four new CPU regressions and two actual-controller/Docker-argv
replays with execution explicitly mocked. Unchanged previous tests were reused.
All nine GPU numerical cases pass on both architectures, with bit differences
reported rather than treated as accuracy failures. Peak reserved memory is
8.2129GiB. CPU329 independently rederives all original FP64 metrics and timing
medians, exiting0 at02:58:25UTC after25.30s. Its44source pins and49queue/source/
worker files are retained. Raw FP64 references remain on the artifact disk.

Graph warm/evicted native-over-candidate ratios on5090 are1.400/1.394 for64
contexts,1.468/1.458 for80 and1.073/1.074 for128. These offer no material gain
over the simpler V315 two-dimensional M32 tile. On4090, ratios are1.058/1.084,
0.935/0.936 and0.962/0.941:80and128contexts regress. No split2 serving trial
is admitted. Both attempts, numerical success and negative timing outcomes
remain retained.

The pinned native kernel already resolves multiple query rows and stores
per-query FP32 segment outputs. Only its host dispatch excludes query lengths
above one. This candidate retains the kernel and reducer, selecting native3D
for global512/max-query5, M32/four warps, two KV segments and a32-key tile.
The FP32 reduction grouping changes; the original BF16/FP64 tolerances apply.
Original q1/2/3/4, local and longer-query paths remain guarded. Two segments
for640 queries fit the original128-request/16-segment buffer capacity, checked
before launch. A targeted CPU regression caught selection of the nested TD
tile assignment; the corrected top-level selection passes all four controls.

Unlike the old single-query16/4/8/32-segment screen, this operation tests the
five-query MTP geometry. Unlike FlashInfer FA2 planning, it adds no device-to-
host sequence-length transfer or CPU planner. V315's M32-only operation gains
and its4090 regression remain retained. No blanket serving switch follows.

The original nine-case workload is preserved: q1/2/3/4 controls,64/80/128
physically distinct31K five-query contexts, NaN unused slots, ragged causal/
page boundaries and finite negative scores. Same represented BF16 inputs,
all-valid-KV CPU FP64, RMS0.0078125, maximum excess0.0625 and candidate/native
RMS0.015625 precede ten alternating warm/256MiB-evicted eager/graph timings.
Timing includes the final segment reduction. Bit equality is diagnostic.

Each diagnostic requests physicalGPU0 or2,4CPU,22GiB Docker/24GiB queue RAM,
380seconds child/420seconds whole job. GPU6 is excluded and current owners
take precedence. Both jobs pin25 local sources; external capture/control
hashes remain runtime inputs, separate from queue-local source pins.
The first preparation stopped before fixtures or GPU admission on an
accidentally renamed historical proof path. Its source, contract and metadata
are preserved in `rejected_preparation/`; the accepted contract has a fresh
filename and the correct original V315 proof pointer.

The completed CPU329 closure ran only after both GPU
attempts were terminal, retaining both outcomes before rederiving the original
FP64 errors and timing medians. It reuses the successful CPU316 numerical
implementation, omits the already-retained unrelated CPU313 side-audit, and
retains early missing-output failures without qualifying them. It requests
1CPU/5GiB/900seconds, inner CPU1/4GiB/300seconds and no GPU. Numerical operation,
full-model behavior, ADK performance and task quality remain separate gates.
